"""--dcp-replicate-q-proj on gfx950: q_b of every head and the indexer's wq_b are one buffer.

The decode step runs both through one GEMM. The names must stay views of that GEMM's weight:
after load, and after an online weight update, which writes through the names only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization import unquant_hip
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.model_executor import model_runner
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
    _model_load_weights_direct,
)
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

RANKS, RANK = 4, 2
Q_B, WQ_B, LATENT = 6, 5, 16


class _Linear(torch.nn.Module):
    def __init__(self, rows, dtype=torch.bfloat16, bias=None):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(rows, LATENT).to(dtype), requires_grad=False
        )
        self.bias = bias
        self.quant_method = UnquantizedLinearMethod()


class _Indexer(torch.nn.Module):
    def __init__(self, **wq_b):
        super().__init__()
        self.wq_b = _Linear(WQ_B, **wq_b)
        self.rocm_nope_prologue = SimpleNamespace(applies=lambda *a, **k: True)
        self.fp4_index_k, self.use_gfx950_fused_indexer = True, False


class _Attention(torch.nn.Module, forward_mla_rocm.DeepseekMLARocmForwardMixin):
    supports_dcp_replicated_q_proj = has_q_b_proj = True

    def __init__(self, indexer):
        super().__init__()
        self.q_b_proj, self.indexer = _Linear(Q_B), indexer
        self.w_kc = torch.ones(1, 2, 2, dtype=torch.bfloat16)
        self.w_vc = self.w_kc.clone()
        self.w_scale, self.dcp_q_b_wq_b_weight = 1.0, None


class _Group:
    world_size, rank_in_group = RANKS, RANK

    def all_gather(self, x, dim):
        """Rank r holds this rank's rows + r - RANK."""
        return torch.cat([x + (r - RANK) for r in range(RANKS)], dim=dim)


def _replicate(model, gfx95=True):
    with (
        mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", gfx95),
        mock.patch.object(
            model_runner, "get_parallel", lambda: SimpleNamespace(dcp_group=_Group())
        ),
    ):
        model_runner.ModelRunner._prepare_replicated_q_proj(
            SimpleNamespace(model=model)
        )


def _load(indexer, gfx95=True):
    model = torch.nn.Module()
    model.attn = _Attention(indexer)
    before = [p.data.clone() for p in model.parameters()]
    _replicate(model, gfx95)
    for old, new in zip(before, model.parameters(), strict=True):
        assert torch.equal(old, new.data), "loading changed a weight"
    return model


def _decode_weight(attn, rows=8):
    q = torch.zeros(rows, LATENT, dtype=torch.bfloat16)
    with (
        mock.patch.object(forward_mla_rocm, "_use_aiter_gfx95", True),
        mock.patch.object(unquant_hip, "a16w16_is_tuned", lambda *a: True),
        mock.patch.object(
            forward_mla_rocm, "is_in_tc_piecewise_cuda_graph", lambda: False
        ),
    ):
        return attn._get_dcp_q_b_wq_b_weight(q, q, None)


class TestOneBuffer(CustomTestCase):
    def assert_views(self, attn):
        """Both names, and this rank's own q_b, are rows of the GEMM's weight."""
        merged = attn.dcp_q_b_wq_b_weight
        self.assertEqual(merged.shape, (RANKS * Q_B + WQ_B, LATENT))
        for name, view, row in (
            ("q_b of every head", attn.q_b_proj_qrep_weight, 0),
            ("this rank's q_b", attn.q_b_proj.weight, RANK * Q_B),
            ("wq_b", attn.indexer.wq_b.weight, RANKS * Q_B),
        ):
            with self.subTest(name):
                self.assertEqual(view.data_ptr(), merged[row:].data_ptr())
                self.assertTrue(torch.equal(view, merged[row : row + len(view)]))

    def test_the_names_are_views_after_load(self):
        attn = _load(_Indexer()).attn
        self.assert_views(attn)
        self.assertIs(_decode_weight(attn), attn.dcp_q_b_wq_b_weight)

    def test_a_weight_update_through_the_names_reaches_the_gemm(self):
        model = _load(_Indexer())
        attn = model.attn
        address = attn.dcp_q_b_wq_b_weight.data_ptr()
        new = {
            "attn.q_b_proj.weight": torch.full((Q_B, LATENT), 3.0),
            "attn.indexer.wq_b.weight": torch.full((WQ_B, LATENT), 7.0),
        }
        _model_load_weights_direct(model, [(k, v.bfloat16()) for k, v in new.items()])
        self.assert_views(attn)
        merged = _decode_weight(attn)
        # a captured graph reads this address
        self.assertEqual(merged.data_ptr(), address)
        own = merged[RANK * Q_B : (RANK + 1) * Q_B]
        self.assertTrue((own == 3).all() and (merged[RANKS * Q_B :] == 7).all())

    def test_no_second_copy_is_kept(self):
        attn = _load(_Indexer()).attn
        tensors = [attn.q_b_proj_qrep_weight, attn.q_b_proj.weight.data]
        tensors += [attn.indexer.wq_b.weight.data, attn.dcp_q_b_wq_b_weight]
        storages = {t.untyped_storage().data_ptr() for t in tensors}
        self.assertEqual(len(storages), 1)
        numel = attn.dcp_q_b_wq_b_weight.untyped_storage().nbytes() // 2
        self.assertEqual(numel, (RANKS * Q_B + WQ_B) * LATENT)


class TestOnlineUpdate(CustomTestCase):
    """The replicas of the other ranks' heads are gathered once, at startup. An update writes
    this rank's weights only, so the full-head decode would mix old and new heads."""

    def test_an_update_leaves_the_other_ranks_heads_old(self):
        """Why updates are refused: once this fails, the refusal can go."""
        model = _load(_Indexer())
        attn = model.attn
        heads = attn.q_b_proj_qrep_weight.clone()
        _model_load_weights_direct(
            model, [("attn.q_b_proj.weight", torch.full((Q_B, LATENT), 3.0))]
        )
        changed = (attn.q_b_proj_qrep_weight != heads).any(1).nonzero().flatten()
        own = torch.arange(RANK * Q_B, (RANK + 1) * Q_B)
        self.assertTrue(torch.equal(changed, own))

    def test_the_deepseek_and_glm_post_load_code_leaves_w_kc_and_w_vc_old(self):
        """Their own code absorbs the new kv_b_proj; the copies of all heads keep the old one."""
        heads, nope, v = 3, 4, 2
        for arch, gfx95 in (
            ("DeepseekV32ForCausalLM", False),
            ("GlmMoeDsaForCausalLM", False),
            ("GlmMoeDsaForCausalLM", True),  # one fp8 scale per tensor
        ):
            with (
                self.subTest(arch, gfx95=gfx95),
                mock.patch.object(deepseek_weight_loader, "_use_aiter_gfx95", gfx95),
            ):
                model = torch.nn.Module()
                model.attn = attn = _Attention(_Indexer())
                attn.kv_b_proj = _Linear(heads * (nope + v))
                attn.qk_nope_head_dim, attn.v_head_dim = nope, v
                attn.w_kc = attn.w_vc = None
                owner = SimpleNamespace(
                    config=SimpleNamespace(architectures=[arch], num_hidden_layers=1),
                    quant_config=None,
                    model=SimpleNamespace(
                        layers=[SimpleNamespace(self_attn=attn)],
                        start_layer=0,
                        end_layer=1,
                    ),
                )
                absorb = deepseek_weight_loader.DeepseekV2WeightLoaderMixin
                absorb.post_load_weights(owner)
                _replicate(model)
                names = ("w_kc", "w_vc", "w_kc_qrep", "w_vc_qrep")
                old = {n: getattr(attn, n).clone() for n in names}
                self.assertEqual(old["w_vc_qrep"].shape[0], RANKS * heads)
                attn.kv_b_proj.weight.data.copy_(
                    torch.randn_like(attn.kv_b_proj.weight)
                )
                absorb.post_load_weights(
                    owner, weight_names=["model.layers.0.self_attn.kv_b_proj.weight"]
                )
                for n in names:
                    same = torch.equal(getattr(attn, n), old[n])
                    self.assertEqual(same, n.endswith("_qrep"), n)

    def test_an_update_is_refused_before_it_writes(self):
        model = _load(_Indexer())
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *a, **k: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        with mock.patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            ok, why = updater.update_weights_from_tensor(
                [("attn.q_b_proj.weight", torch.full((Q_B, LATENT), 3.0))],
                load_format="direct",
            )
        self.assertFalse(ok)
        self.assertIn("--no-dcp-replicate-q-proj", why)
        for name, value in model.named_parameters():
            self.assertTrue(torch.equal(value, before[name]), name)


class TestDeclines(CustomTestCase):
    def test_a_layer_without_the_shared_gemm_keeps_its_weights(self):
        other = _Indexer()
        other.rocm_nope_prologue = None
        for name, indexer, gfx95 in (
            ("another GPU", _Indexer(), False),
            ("no indexer", None, True),
            ("an indexer without the NoPE prologue", other, True),
            ("an fp32 wq_b", _Indexer(dtype=torch.float32), True),
            ("a wq_b with a bias", _Indexer(bias=torch.zeros(WQ_B)), True),
        ):
            with self.subTest(name):
                address = indexer and indexer.wq_b.weight.data_ptr()
                attn = _load(indexer, gfx95).attn
                self.assertIsNone(attn.dcp_q_b_wq_b_weight)
                self.assertEqual(len(attn.q_b_proj_qrep_weight), RANKS * Q_B)
                self.assertEqual(
                    attn.q_b_proj.weight.data_ptr(),
                    attn.q_b_proj_qrep_weight[RANK * Q_B :].data_ptr(),
                )
                if indexer is not None:
                    self.assertEqual(indexer.wq_b.weight.data_ptr(), address)
                    self.assertIsNone(_decode_weight(attn))

    def test_a_lora_wrapped_projection_runs_its_own_gemm(self):
        attn = _load(_Indexer()).attn
        wrapped = object.__new__(BaseLayerWithLoRA)
        torch.nn.Module.__init__(wrapped)
        attn.indexer.wq_b = wrapped
        self.assertIsNone(_decode_weight(attn))


if __name__ == "__main__":
    unittest.main()

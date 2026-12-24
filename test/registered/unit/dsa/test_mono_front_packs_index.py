"""A monokernel projection front that also stores the FP4 index front's keys and KV rows:
where SGLang sends it, and that the indexer then launches nothing of its own."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows
from sglang.srt.layers.attention.dsa import dsa_indexer_hip, indexer_prologue_hip
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_common import attention_backend_handler
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla_rocm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROWS = 8


def _prologue():
    prologue = indexer_prologue_hip.RocmNoPEPrologue(mono_k_norm=False, fp4_index_k=True)
    prologue.fused_index_prep = False
    return prologue


def _forward(prologue, pre, mla_rows):
    launched = []
    with (
        patch.object(dsa_indexer_hip, "fuse_index_k_norm", return_value=False),
        patch.object(dsa_indexer_hip, "fp4_index_front_static_ok", return_value=True),
        patch.object(dsa_indexer_hip, "fuse_fp4_index_front", return_value=True),
        patch.object(
            dsa_indexer_hip,
            "fp4_index_front_prenorm",
            side_effect=lambda **kw: launched.append(kw) or ("query", "weights"),
        ),
    ):
        got = prologue.forward(
            SimpleNamespace(_mono_pre=pre),
            x=None,
            q_lora=None,
            forward_batch=SimpleNamespace(),
            layer_id=3,
            act_quant=None,
            mla_rows=mla_rows,
        )
    return got, launched


def _pre(**more):
    return {n: torch.zeros(ROWS, w) for n, w in (("k", 128), ("w", 32), ("q", 4096))} | more


def _rows():
    return Fp8DsMlaRows(k_nope=torch.zeros(ROWS, 512), k_rope=torch.zeros(ROWS, 64))


def test_packed_query_is_taken_and_nothing_launched():
    packed = tuple(torch.zeros(s) for s in ((ROWS, 32, 64), (ROWS, 1, 4, 16, 4), (ROWS, 32, 1)))
    pre, rows = _pre(packed=packed), _rows()
    (query, weights), launched = _forward(_prologue(), pre, rows)
    assert query.payload is packed[0] and query.scale is packed[1] and weights is packed[2]
    assert rows.stored and not launched
    assert "packed" not in pre  # how the plugin sees that it was taken


def test_unpacked_front_keeps_sglangs_launch():
    pre, rows = _pre(), _rows()
    got, launched = _forward(_prologue(), pre, rows)
    assert got == ("query", "weights") and len(launched) == 1
    assert launched[0]["query"] is pre["q"] and launched[0]["mla_rows"] is rows


@pytest.mark.parametrize(
    "dcp, fuses, store, taken",
    [
        (1, True, ("kv", True, 1, 0), True),
        (8, True, ("kv", True, 1, 0), False),
        (1, False, ("kv", True, 1, 0), False),
        (1, True, None, False),
        (1, True, ("kv", False, 1, 0), False),
        (1, True, ("kv", True, 8, 0), False),
    ],
)
def test_targets_only_where_the_whole_launch_would_run(dcp, fuses, store, taken):
    loc = torch.arange(1, ROWS + 1)
    norm = SimpleNamespace(weight=torch.ones(128), bias=torch.zeros(128))
    pool = SimpleNamespace(get_index_k_fp4_buffers=lambda i: (f"payload{i}", f"scale{i}"))
    with (
        patch("sglang.srt.layers.attention.dsa.dsa_indexer._index_k_dcp", return_value=(dcp, 0)),
        patch("sglang.srt.model_executor.forward_context.get_token_to_kv_pool", return_value=pool),
        patch.object(dsa_indexer_hip, "fuse_fp4_index_front", return_value=fuses),
        patch.object(dsa_indexer_hip, "_fp8_ds_mla_layer_buffer", return_value=store),
    ):
        got = dsa_indexer_hip.fp4_index_front_targets(
            indexer=SimpleNamespace(k_norm=norm),
            forward_batch=SimpleNamespace(out_cache_loc=loc),
            layer_id=3,
            mla_rows=_rows(),
        )
    if not taken:
        assert got is None
        return
    assert got["loc"] is loc and got["k_nw"] is norm.weight and got["k_nb"] is norm.bias
    assert (got["k_payload"], got["k_scale"], got["kv"]) == ("payload3", "scale3", "kv")


def _new_layer(backend="dsa"):
    """An MLA attention as its constructor leaves it: current_attention_backend is None until
    the layer's own forward has dispatched, which is after a monokernel's front."""
    attn = deepseek_v2.DeepseekV2AttentionMLA.__new__(deepseek_v2.DeepseekV2AttentionMLA)
    torch.nn.Module.__init__(attn)
    indexer = Indexer.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.fp4_index_k = True
    indexer.rocm_nope_prologue = _prologue()
    attn.indexer, attn.current_attention_backend = indexer, None
    attn.save_kv_cache, attn.rotary_emb, attn.use_dsa = True, None, True
    attn.num_local_heads, attn.qk_head_dim, attn.kv_lora_rank, attn.layer_id = 12, 192, 512, 3
    attn.use_deep_gemm_bmm = attn.rocm_fused_decode_mla = False
    attn.w_kc_qrep = attn.q_b_proj_qrep_weight = None
    attn.attn_mqa, attn.backend_name = object(), backend
    return attn


def _targets(attn):
    loc = torch.arange(1, ROWS + 1)
    batch = SimpleNamespace(out_cache_loc=loc, forward_mode=ForwardMode.TARGET_VERIFY)
    backend = SimpleNamespace(
        prefill_attention_backend_str=attn.backend_name,
        decode_attention_backend_str=attn.backend_name,
        use_mha=False,
    )
    backend.resolve = lambda mode: backend
    pre = {
        "q": torch.zeros(ROWS, 12 * 192),
        "k_nope": torch.zeros(ROWS, 512),
        "latent": torch.zeros(ROWS, 576),
    }
    with (
        patch.object(deepseek_v2, "get_attn_backend", return_value=backend),
        patch.object(attention_backend_handler, "get_attn_backend", return_value=backend),
        patch.object(deepseek_v2, "attention_backends", return_value=(attn.backend_name,) * 2),
        patch.object(
            deepseek_v2, "get_spec", return_value=SimpleNamespace(speculative_attention_mode="prefill")
        ),
        patch.object(deepseek_v2, "resolve_rocm_forward_method", side_effect=_as_on_rocm),
        patch.object(forward_mla_rocm, "_use_aiter_gfx95", True),
        patch.object(type(attn), "is_dcp_q_replicate_phase", return_value=False),
        patch.object(type(attn), "is_dcp_mla_decode_phase", return_value=False),
        patch.object(KVWriteLoc, "for_layer", return_value=KVWriteLoc(loc=loc, full_loc=None)),
        patch.object(indexer_prologue_hip, "is_cp_active", return_value=False),
        patch.object(dsa_indexer_hip, "fp4_index_front_targets", side_effect=lambda **kw: kw),
    ):
        return forward_mla_rocm.mono_front_targets(attn=attn, forward_batch=batch, pre=pre)


def _as_on_rocm(method):
    return deepseek_v2.AttnForwardMethod.MLA_ROCM if method.name == "MLA" else method


def test_targets_in_a_layers_first_forward():
    got = _targets(_new_layer())
    assert got is not None and got["layer_id"] == 3 and got["mla_rows"].k_nope.shape == (ROWS, 512)


def test_no_targets_for_another_backend_whatever_the_last_forward_used():
    attn = _new_layer(backend="aiter")
    attn.current_attention_backend = "dsa"
    assert _targets(attn) is None

"""Kimi-K3 ROCm DCP push-A2A + LSE runtime: comm preallocation and per-head-dim dispatch."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.communication import dcp_a2a_lse_hip
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
    DeepseekMLARocmForwardMixin,
)
from sglang.srt.models.kimi_k3_amd import moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _MlaLayer(DeepseekMLARocmForwardMixin):
    def __init__(self, o_proj_quant_method):
        self.o_proj = SimpleNamespace(quant_method=o_proj_quant_method)
        self.v_head_dim = 128
        self.kv_lora_rank = 512
        self.num_local_heads = 12
        # w_vc_qrep is gathered only after the KV pool is sized.
        self.w_vc_qrep = None

    def _dcp_project_before_merge(self) -> bool:
        return self.w_vc_qrep is not None


class TestDcpPushA2aPrealloc(CustomTestCase):
    def _head_dims(self, *, dcp_replicate_q_proj: bool, lora_opti: bool = False):
        unquantized = object.__new__(UnquantizedLinearMethod)
        layers = [
            SimpleNamespace(self_attn=_MlaLayer(unquantized)),
            SimpleNamespace(self_attn=_MlaLayer(object())),
        ]
        model = SimpleNamespace(layers=layers, start_layer=0, end_layer=2)
        parallel = SimpleNamespace(
            attn_dcp_size=8,
            dcp_comm_backend="a2a",
            dcp_group=SimpleNamespace(world_size=8),
            dcp_replicate_q_proj=dcp_replicate_q_proj,
        )
        head_dims = []
        with (
            mock.patch.object(moe, "get_parallel", return_value=parallel),
            mock.patch.object(
                dcp_a2a_lse_hip,
                "init_dcp_ll_comm_hip",
                side_effect=lambda group, **kw: head_dims.append(kw["head_dim"]),
            ),
            envs.SGLANG_EXPERIMENTAL_LORA_OPTI.override(lora_opti),
        ):
            moe._init_dcp_ll_comm_for_model(model)
        return head_dims

    def test_q_replicate_preallocates_the_projected_head_dim_per_layer(self):
        """Under --dcp-replicate-q-proj an unquantized o_proj exchanges v_head_dim rows,
        a quantized one kv_lora_rank rows; every MLA layer must get its own dim before
        the KV pool is sized, or the forward allocates a communicator lazily."""
        self.assertEqual(self._head_dims(dcp_replicate_q_proj=True), [128, 512])
        self.assertEqual(
            self._head_dims(dcp_replicate_q_proj=True, lora_opti=True), [512, 512]
        )
        self.assertEqual(self._head_dims(dcp_replicate_q_proj=False), [512, 512])


class TestDcpPushA2aDispatch(CustomTestCase):
    def _takes_fused_path(self, rows: int, head_dim: int) -> bool:
        group = SimpleNamespace(world_size=8)
        init = mock.Mock(return_value="comm")
        with (
            mock.patch.object(dcp_a2a_lse_hip, "init_dcp_ll_comm_hip", init),
            mock.patch.object(
                dcp_a2a_lse_hip, "can_run_dcp_a2a_lse_hip", return_value=True
            ),
            mock.patch.object(dcp_a2a_lse_hip, "dcp_a2a_lse_hip", return_value="out"),
        ):
            out = dcp_a2a_lse_hip.maybe_dcp_a2a_lse_reduce_hip(
                torch.empty(rows, 96, head_dim), torch.empty(rows, 96), group
            )
        if out is None:
            init.assert_not_called()
        return out == "out"

    def test_d512_batches_above_32_rows_keep_the_rccl_fallback(self):
        """At D=512 the fused path loses to the RCCL all-to-all above 32 rows (0.78x at
        96); D=128 keeps it up to 192. A fallback must not touch the communicator."""
        for rows, head_dim, fused in (
            (32, 512, True),
            (33, 512, False),
            (192, 128, True),
            (193, 128, False),
        ):
            with self.subTest(rows=rows, head_dim=head_dim):
                self.assertEqual(self._takes_fused_path(rows, head_dim), fused)


if __name__ == "__main__":
    unittest.main()

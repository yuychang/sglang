"""CPU unit tests for the gates of the gfx950 FP4 DSA indexer's decode / verify fusions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestFuseFp4IndexFrontGate(CustomTestCase):
    def test_excludes_layer_split_pool_direct_and_wrapped(self):
        """fuse_fp4_index_front rejects LayerSplitDSATokenToKVPool directly or inside
        HybridLinearKVPool, and rejects plain LayerNorm (requires Fp32LayerNormHip)."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.layernorm import LayerNorm
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.model_executor.forward_mode import ForwardMode

        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6)
        indexer = SimpleNamespace(
            fp4_index_k=True,
            skip_rope=True,
            bf16_head_gate=True,
            head_dim=128,
            block_size=128,
            k_norm=kn,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        direct_split = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        direct_split.index_page_size = 64

        wrapped_split = HybridLinearKVPool.__new__(HybridLinearKVPool)
        wrapped_split.full_kv_pool = direct_split
        wrapped_split.page_size = 64

        plain_pool = SimpleNamespace(index_page_size=64)

        with (
            patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer._index_k_dcp",
                return_value=(1, 0),
            ),
            patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False),
        ):
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=plain_pool,
            ):
                self.assertTrue(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
                indexer_plain_ln = SimpleNamespace(
                    **{
                        **indexer.__dict__,
                        "k_norm": LayerNorm(128, dtype=torch.float32),
                    }
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(indexer_plain_ln, fb)
                )
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=direct_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=wrapped_split,
            ):
                self.assertFalse(dsa_indexer_hip.fuse_fp4_index_front(indexer, fb))
            with (
                patch(
                    "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                    return_value=plain_pool,
                ),
                patch(
                    "sglang.kernels.ops.attention.fla.layernorm_gated.calc_rows_per_block",
                    side_effect=lambda m, _dev: 1 if m <= 512 else 2,
                ),
            ):
                self.assertTrue(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=512, device=torch.device("cuda", 0)
                    )
                )
                self.assertFalse(
                    dsa_indexer_hip.fuse_fp4_index_front(
                        indexer, fb, num_rows=576, device=torch.device("cuda", 0)
                    )
                )


if __name__ == "__main__":
    unittest.main()

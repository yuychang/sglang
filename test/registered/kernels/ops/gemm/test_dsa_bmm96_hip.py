"""Numerical, strided-input, graph-replay, and rejection tests for gfx950 dsa_bmm96_hip."""

import unittest

import torch

from sglang.kernels.ops.gemm.dsa_bmm96_hip import (
    MAX_TOKENS,
    NUM_HEADS,
    can_use_bmm96,
    dsa_bmm96_wkc,
    dsa_bmm96_wvc,
    preload_dsa_bmm96_hip,
    tile_bmm96_weight,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_gfx95_supported(), "ROCm gfx95 only")
class TestDsaBmm96Hip(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        preload_dsa_bmm96_hip()

    def setUp(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        self.gen = gen
        self.w_vc = (
            torch.randn(NUM_HEADS, 512, 128, device="cuda", generator=gen) * 0.05
        ).to(torch.bfloat16)
        self.w_vc_tiled = tile_bmm96_weight(self.w_vc)
        self.w_kc = (
            torch.randn(NUM_HEADS, 128, 512, device="cuda", generator=gen) * 0.05
        ).to(torch.bfloat16)
        self.w_kc_tiled = tile_bmm96_weight(self.w_kc)
        self.assertIsNotNone(self.w_vc_tiled)
        self.assertIsNotNone(self.w_kc_tiled)

    def test_wvc_and_wkc_match_fp32_and_expose_unwritten(self):
        for m in (1, 8, 16, 24):
            a_vc = torch.randn(
                m, NUM_HEADS, 512, device="cuda", generator=self.gen
            ).to(torch.bfloat16)
            out_vc = torch.full(
                (m, NUM_HEADS, 128), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            dsa_bmm96_wvc(a_vc, self.w_vc_tiled, out_vc)
            ref_vc = torch.einsum(
                "mhk,hkn->mhn", a_vc.float(), self.w_vc.float()
            ).to(torch.bfloat16)
            self.assertFalse(torch.isnan(out_vc).any())
            torch.testing.assert_close(out_vc, ref_vc, atol=2e-2, rtol=2e-2)

            # Strided q_nope view matching merged [q_b_proj_qrep | indexer.wq_b] layout.
            merged = torch.randn(m, 22528, device="cuda", generator=self.gen).to(
                torch.bfloat16
            )
            q_nope = merged[:, :18432].unflatten(-1, (NUM_HEADS, 192))[..., :128]
            self.assertTrue(can_use_bmm96(q_nope, self.w_kc_tiled, k_dim=128))
            out_kc = torch.full(
                (m, NUM_HEADS, 512), float("nan"), device="cuda", dtype=torch.bfloat16
            )
            dsa_bmm96_wkc(q_nope, self.w_kc_tiled, out_kc)
            ref_kc = torch.einsum(
                "mhk,hkn->mhn", q_nope.float(), self.w_kc.float()
            ).to(torch.bfloat16)
            self.assertFalse(torch.isnan(out_kc).any())
            torch.testing.assert_close(out_kc, ref_kc, atol=2e-2, rtol=2e-2)

    def test_hip_graph_replay_matches_eager(self):
        m = 24
        a_vc = torch.randn(m, NUM_HEADS, 512, device="cuda", generator=self.gen).to(
            torch.bfloat16
        )
        eager_vc = torch.empty(m, NUM_HEADS, 128, device="cuda", dtype=torch.bfloat16)
        graph_vc = torch.full_like(eager_vc, float("nan"))
        dsa_bmm96_wvc(a_vc, self.w_vc_tiled, eager_vc)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsa_bmm96_wvc(a_vc, self.w_vc_tiled, graph_vc)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(graph_vc, eager_vc))

    def test_can_use_bmm96_negative_branches(self):
        valid = torch.empty(8, NUM_HEADS, 128, device="cuda", dtype=torch.bfloat16)
        self.assertTrue(can_use_bmm96(valid, self.w_kc_tiled, k_dim=128))
        self.assertFalse(can_use_bmm96(valid, None, k_dim=128))
        self.assertFalse(can_use_bmm96(valid, self.w_kc_tiled, k_dim=512))
        self.assertFalse(
            can_use_bmm96(
                torch.empty(
                    MAX_TOKENS + 1, NUM_HEADS, 128, device="cuda", dtype=torch.bfloat16
                ),
                self.w_kc_tiled,
                k_dim=128,
            )
        )
        unaligned = torch.empty(8, NUM_HEADS, 130, device="cuda", dtype=torch.bfloat16)[
            ..., :128
        ]
        self.assertFalse(can_use_bmm96(unaligned, self.w_kc_tiled, k_dim=128))
        self.assertIsNone(
            tile_bmm96_weight(
                torch.empty(NUM_HEADS, 64, 64, device="cuda", dtype=torch.bfloat16)
            )
        )


if __name__ == "__main__":
    unittest.main()

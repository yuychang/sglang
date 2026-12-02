"""CPU unit tests for the gates of the gfx950 FP4 DSA indexer's decode / verify fusions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _lanes(workspace, scored=False):
    """Fp4TopkLanes whose current stream has ``workspace`` (None: capturing on a
    stream that has none yet)."""
    return SimpleNamespace(max_cols=512, scored=scored, workspace=lambda: workspace)


class TestFuseFp4IndexFrontGate(CustomTestCase):
    def test_excludes_layer_split_pool_direct_and_wrapped(self):
        """fuse_fp4_index_front rejects LayerSplitDSATokenToKVPool directly or inside
        HybridLinearKVPool, plain LayerNorm (requires Fp32LayerNormHip), and head
        counts outside the front's 16-head groups of at most 64."""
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
            n_heads=32,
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
                for heads, taken in ((16, True), (64, True), (24, False), (80, False)):
                    other = SimpleNamespace(**{**indexer.__dict__, "n_heads": heads})
                    self.assertEqual(
                        dsa_indexer_hip.fuse_fp4_index_front(other, fb), taken, heads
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


class TestFp4DecodeTopkGate(CustomTestCase):
    def test_fp4_topk_lanes_only_for_fp4_index_k_on_one_dcp_rank(self):
        """fp4_decode_topk serves only the FP4 indexer's DCP1 decode / verify, so its
        workspaces, allocated before the pools are sized, are not built elsewhere."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.runtime_context import get_parallel

        config = SimpleNamespace(max_position_embeddings=4096)
        for fp4_index_k, dcp_size, reaches_hardware_check in (
            (True, 1, True),
            (True, 2, False),
            (False, 1, False),
        ):
            indexer = SimpleNamespace(fp4_index_k=fp4_index_k, index_topk=2048)
            with (
                get_parallel().override(attn_dcp_size=dcp_size),
                patch(
                    "sglang.srt.layers.attention.dsa.gfx950_fused_indexer.supported_hardware",
                    return_value=False,
                ) as hardware,
            ):
                self.assertIsNone(dsa_indexer_hip.fp4_topk_lanes(indexer, config))
            self.assertEqual(hardware.called, reaches_hardware_check)

    def test_fp4_decode_topk_runs_only_in_place_of_the_legacy_fused_kernel(self):
        """The gfx950 top-k reads page_table_1 row r for logits row r and
        returns transformed slots: what the legacy fused PAGED transform returns
        for decode and verify, whose cu_seqlens_q is an arange, and nothing else
        (draft-extend rows, unfused or v2 top-k, oversized batches)."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        rows, width = 8, 256
        workspace = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=torch.zeros(16, 1, dtype=torch.int32),
            cursor=torch.zeros(16, 32, dtype=torch.int32),
            cand_idx=torch.zeros(16, 512, dtype=torch.int32),
            cand_val=torch.zeros(16, 512),
        )
        indexer = SimpleNamespace(_fp4_topk=_lanes(workspace))
        logits = torch.zeros(rows, width)
        row_ends = torch.full((rows,), width, dtype=torch.int32)
        page_table_1 = torch.zeros(rows, width, dtype=torch.int32)

        def meta(**changes):
            fields = dict(
                force_unfused_topk=False,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
                get_page_table_1=lambda: page_table_1,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def batch(mode):
            return SimpleNamespace(forward_mode=mode)

        calls = []

        def fake_topk(*args):
            calls.append(args)
            return "slots"

        decode = batch(ForwardMode.DECODE)
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.topk.topk_from_logits",
                side_effect=fake_topk,
            ),
        ):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                self.assertEqual(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, batch(mode), meta(), logits, row_ends
                    ),
                    "slots",
                )
            # slots through page_table_1, keys only below the lengths the scorer wrote
            self.assertIs(calls[0][2], page_table_1)
            self.assertIs(calls[0][1], row_ends)
            declined = [
                (batch(ForwardMode.DRAFT_EXTEND_V2), meta(), logits),
                (batch(ForwardMode.EXTEND), meta(), logits),
                (decode, meta(force_unfused_topk=True), logits),
                (
                    decode,
                    meta(topk_transform_method=TopkTransformMethod.RAGGED),
                    logits,
                ),
                (decode, meta(topk_backend=DSATopKBackend.FLASHINFER), logits),
                (decode, meta(get_page_table_1=lambda: None), logits),
                (decode, meta(get_page_table_1=lambda: page_table_1[:4]), logits),
                (decode, meta(), torch.zeros(17, width)),
                (decode, meta(), torch.zeros(rows, 1024)),
            ]
            for fb, md, lg in declined:
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(indexer, fb, md, lg, row_ends)
                )
            with envs.SGLANG_DSA_FUSE_TOPK.override(False):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, decode, meta(), logits, row_ends
                    )
                )
            with envs.SGLANG_OPT_USE_TOPK_V2.override(True):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        indexer, decode, meta(), logits, row_ends
                    )
                )
            for lanes in (None, _lanes(None)):
                self.assertIsNone(
                    dsa_indexer_hip.fp4_decode_topk(
                        SimpleNamespace(_fp4_topk=lanes),
                        decode,
                        meta(),
                        logits,
                        row_ends,
                    )
                )
        self.assertEqual(len(calls), 2)

    def test_fp4_decode_scored_topk_takes_only_8_row_verify_requests(self):
        """The gfx950 FP4 scorer stands in for FlyDSL's logits and the gfx950
        top-k for one or two 8-row verify requests of 32 heads on fp32 weights,
        where nothing rewrites the logits after scoring (its histogram counts
        them as scored)."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        width = 256
        workspace = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=torch.zeros(16, 1, dtype=torch.int32),
            cursor=torch.zeros(16, 32, dtype=torch.int32),
            cand_idx=torch.zeros(16, 512, dtype=torch.int32),
            cand_val=torch.zeros(16, 512),
            scored_ghist=torch.zeros(16, 1, dtype=torch.int32),
        )
        page_table_1 = torch.zeros(16, width, dtype=torch.int32)
        buffers = (torch.zeros(1), torch.zeros(1))

        def indexer(**changes):
            fields = dict(
                _fp4_topk=_lanes(workspace, scored=True),
                num_init_tokens=0,
                num_local_tokens=0,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def meta(**changes):
            fields = dict(
                force_unfused_topk=False,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
                get_page_table_1=lambda: page_table_1,
            )
            fields.update(changes)
            return SimpleNamespace(**fields)

        def run(
            idx,
            mode,
            seqs,
            rows_per_seq=8,
            md=None,
            dtype=torch.float32,
            heads=32,
            weight_heads=None,
        ):
            rows = seqs * rows_per_seq
            query = fp4_index_hip.Fp4IndexQuery(
                payload=torch.zeros(rows, heads, 64, dtype=torch.uint8),
                scale=torch.zeros(rows, 1, 4, 16, 4, dtype=torch.uint8),
            )
            return dsa_indexer_hip.fp4_decode_scored_topk(
                idx,
                SimpleNamespace(forward_mode=mode),
                md if md is not None else meta(),
                query,
                torch.zeros(rows, weight_heads or heads, dtype=dtype),
                buffers,
                torch.zeros(seqs, 4, dtype=torch.int32),
                torch.arange(0, rows + 1, rows_per_seq, dtype=torch.int32),
                torch.full((rows,), width, dtype=torch.int32),
                width,
            )

        calls = []

        def fake_topk(*args):
            calls.append(args)
            return "slots"

        verify = ForwardMode.TARGET_VERIFY
        bare = dsa_indexer_hip.Fp4TopkWorkspace(
            ghist=workspace.ghist,
            cursor=workspace.cursor,
            cand_idx=workspace.cand_idx,
            cand_val=workspace.cand_val,
        )
        with (
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch(
                "sglang.kernels.ops.attention.dsa.hip_gfx950.fp4_logits.fp4_paged_mqa_topk",
                side_effect=fake_topk,
            ),
        ):
            for seqs in (1, 2):
                self.assertEqual(run(indexer(), verify, seqs), "slots")
            # FlyDSL's scorer inputs, then the top-k's page_table_1 and scratch
            args = calls[-1]
            self.assertIs(args[2], buffers[0])
            self.assertIs(args[3], buffers[1])
            self.assertEqual(args[7], width)
            self.assertIs(args[8], page_table_1)
            self.assertIs(args[9], workspace.scored_ghist)
            self.assertIs(args[10], workspace.cursor)
            declined = [
                dict(idx=indexer(_fp4_topk=None), mode=verify, seqs=1),
                dict(idx=indexer(_fp4_topk=_lanes(bare)), mode=verify, seqs=1),
                # capturing on a stream with no workspace yet
                dict(
                    idx=indexer(_fp4_topk=_lanes(None, scored=True)),
                    mode=verify,
                    seqs=1,
                ),
                dict(idx=indexer(num_init_tokens=1), mode=verify, seqs=1),
                dict(idx=indexer(num_local_tokens=1), mode=verify, seqs=1),
                # decode's one row a request, and verify batches it was not measured on
                dict(idx=indexer(), mode=ForwardMode.DECODE, seqs=8, rows_per_seq=1),
                dict(idx=indexer(), mode=verify, seqs=1, rows_per_seq=4),
                dict(idx=indexer(), mode=verify, seqs=3),
                dict(idx=indexer(), mode=verify, seqs=1, dtype=torch.bfloat16),
                # head counts the 32-head scorer rejects go to FlyDSL
                dict(idx=indexer(), mode=verify, seqs=1, heads=16),
                dict(idx=indexer(), mode=verify, seqs=2, heads=48),
                dict(idx=indexer(), mode=verify, seqs=1, heads=64),
                dict(idx=indexer(), mode=verify, seqs=1, weight_heads=64),
                dict(idx=indexer(), mode=ForwardMode.DRAFT_EXTEND_V2, seqs=1),
                dict(
                    idx=indexer(), mode=verify, seqs=1, md=meta(force_unfused_topk=True)
                ),
            ]
            for case in declined:
                self.assertIsNone(run(**case), case)
        self.assertEqual(len(calls), 2)

    def test_gfx950_topk_entry_points_refuse_other_devices(self):
        """The kernel registry lists them as HIP, all it can say, so each entry
        point refuses another device before it builds or launches anything."""
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import (
            fp4_logits,
            loader,
            topk,
        )

        x = torch.zeros(8, 4)
        for hip in (None, SimpleNamespace(gcn_arch="gfx942")):
            with (
                patch.object(
                    loader, "current_arch", return_value=SimpleNamespace(hip=hip)
                ),
                patch.object(loader, "topk_module") as topk_module,
                patch.object(loader, "fp4_logits_module") as fp4_logits_module,
            ):
                with self.assertRaisesRegex(RuntimeError, "gfx950-only"):
                    topk.topk_from_logits(x, x, x, x, x, x, x, 64)
                with self.assertRaisesRegex(RuntimeError, "gfx950-only"):
                    fp4_logits.fp4_paged_mqa_topk(
                        SimpleNamespace(shape=(8,)), x, x, x, x, x, x, 4, x, x, x, x, x
                    )
            topk_module.assert_not_called()
            fp4_logits_module.assert_not_called()

    def test_fp4_topk_lanes_give_each_stream_its_own_workspace(self):
        """No two streams share a workspace: the reserved ones go to the first
        two streams to launch (capturing or not), a third gets its own, and a
        stream capturing without one gets none, so it takes the legacy top-k."""
        from sglang.srt.layers.attention.dsa import dsa_indexer_hip

        eager, graphs, made = object(), object(), []

        def new_workspace(device, max_cols, scored):
            made.append((device, max_cols, scored))
            return object()

        lanes = dsa_indexer_hip.Fp4TopkLanes(
            device=3, max_cols=512, scored=True, reserved=[eager, graphs]
        )
        current = [(1, False)]
        with (
            patch.object(
                dsa_indexer_hip, "_current_stream", side_effect=lambda d: current[0]
            ),
            patch.object(
                dsa_indexer_hip, "_new_fp4_topk_workspace", side_effect=new_workspace
            ),
        ):
            self.assertIs(lanes.workspace(), eager)
            current[0] = (2, True)
            self.assertIs(lanes.workspace(), graphs)
            # every graph captured on a stream launches with its workspace
            self.assertIs(lanes.workspace(), graphs)
            # a zero fill captured now would only run at replay
            current[0] = (3, True)
            self.assertIsNone(lanes.workspace())
            self.assertEqual(made, [])
            current[0] = (3, False)
            third = lanes.workspace()
            self.assertEqual(made, [(3, 512, True)])
            current[0] = (3, True)
            self.assertIs(lanes.workspace(), third)
            current[0] = (1, False)
            self.assertIs(lanes.workspace(), eager)
        self.assertEqual(len({id(eager), id(graphs), id(third)}), 3)
        self.assertEqual(len(made), 1)


if __name__ == "__main__":
    unittest.main()

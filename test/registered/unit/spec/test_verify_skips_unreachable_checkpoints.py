"""A verify gathers no mamba checkpoint slots when no request can reach a checkpoint:
its commit would write none of them (every tracking step is -1)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative import spec_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PAGE, DRAFT = 4, 3


class TestVerifySkipsUnreachableCheckpoints(CustomTestCase):
    def _batch(self, *, context_len, seq_lens=(5,)):
        return SimpleNamespace(
            tree_cache=SimpleNamespace(page_size=PAGE),
            model_config=SimpleNamespace(context_len=context_len),
            token_to_kv_pool_allocator=SimpleNamespace(
                state=SimpleNamespace(tracks_decode_state=True)
            ),
            has_bidir_reqs=False,
            mamba_lazy_spec_track_positions_cpu=[0] * len(seq_lens),
            reqs=[None] * len(seq_lens),
            seq_lens=torch.tensor(seq_lens),
            mamba_track_indices="stale",
            mamba_track_mask="stale",
            mamba_track_seqlens="stale",
            mamba_prefill_track_mask_cpu="stale",
            mamba_track_seqlens_cpu="stale",
        )

    def _patched(self, interval):
        mamba = SimpleNamespace(
            enable_mamba_extra_buffer=True,
            enable_mamba_extra_buffer_lazy=True,
            mamba_track_interval=interval,
        )
        return (
            patch.object(
                spec_utils, "get_exec", return_value=SimpleNamespace(mamba=mamba)
            ),
            patch.object(spec_utils, "mamba_track_grid", return_value=interval),
            patch.object(
                spec_utils, "max_speculative_num_draft_tokens", return_value=DRAFT
            ),
        )

    def _prepare(self, *, interval, context_len, switch):
        batch = self._batch(context_len=context_len)

        def gather(b, positions):
            b.mamba_track_indices = "slots"

        a, b, c = self._patched(interval)
        with (
            a,
            b,
            c,
            envs.SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA.override(switch),
            patch.object(spec_utils, "_VERIFY_TRACK_INDICES", None),
            patch.object(
                spec_utils, "set_mamba_track_indices_from_reqs", side_effect=gather
            ),
        ):
            spec_utils.prepare_mamba_track_for_verify(batch)
        for name in (
            "mamba_track_mask",
            "mamba_track_seqlens",
            "mamba_prefill_track_mask_cpu",
            "mamba_track_seqlens_cpu",
        ):
            self.assertIsNone(getattr(batch, name), name)
        return batch.mamba_track_indices

    def test_only_an_unreachable_checkpoint_is_skipped(self):
        far, near = dict(interval=64, context_len=57), dict(interval=64, context_len=58)
        self.assertIsNone(self._prepare(**far, switch=True))
        self.assertEqual(self._prepare(**near, switch=True), "slots")
        self.assertEqual(self._prepare(**far, switch=False), "slots")

    def test_a_skipped_commit_would_have_written_nothing(self):
        """Every length and acceptance a request can have: the step the commit would store
        a checkpoint at is -1 wherever the slots are skipped, and is not everywhere else."""
        interval, crossed = 64, {}
        for context_len in (40, 57, 58, 64, 200):
            a, b, c = self._patched(interval)
            seen = False
            with a, b, c:
                for accept in range(1, DRAFT + 2):
                    pre = torch.arange(1, context_len + 2 * DRAFT - accept + 1)
                    batch = self._batch(context_len=context_len)
                    batch.seq_lens = pre
                    n = pre.shape[0]
                    index = torch.arange(n * (DRAFT + 1)).view(n, DRAFT + 1)
                    _, steps = spec_utils._verify_commit_step_indices(
                        batch=batch,
                        accept_index=index,
                        accept_lens=torch.full((n,), accept),
                        draft_token_num=DRAFT + 1,
                    )
                    seen |= bool((steps >= 0).any())
                crossed[context_len] = seen
                self.assertEqual(
                    seen,
                    spec_utils._decode_checkpoint_in_reach(
                        track_grid=interval,
                        context_len=context_len,
                        max_draft_tokens=DRAFT,
                    ),
                    context_len,
                )
        self.assertEqual(set(crossed.values()), {True, False})


if __name__ == "__main__":
    unittest.main()

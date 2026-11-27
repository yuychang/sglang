import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _resolve_dflash_draft_kv_ring
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_rows_per_req,
    draft_kv_ring_unsupported_reason,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
SWITCH = envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING
SWA_MLA_DRAFT = {
    "num_hidden_layers": 5,
    "dflash_config": {"attention_mode": "mla"},
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 1024,
}


@contextlib.contextmanager
def _switch(value=None):
    with SWITCH.override(True if value is None else value):
        if value is None:
            SWITCH.clear()
        yield


def _args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        speculative_draft_attention_backend="cutedsl_mla",
        dcp_size=8,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


class TestResolveDraftKVRing(CustomTestCase):
    def _resolve(self, args, draft_cfg=SWA_MLA_DRAFT) -> bool:
        """``draft_cfg=None``: the decision must not load the draft config."""
        load = patch(
            f"{HOOK_MODULE}._load_draft_hf_config",
            return_value=draft_cfg,
            side_effect=None if draft_cfg else AssertionError("draft config loaded"),
        )
        with load:
            _resolve_dflash_draft_kv_ring(args)
        return resolution_result(args, "speculative_dflash_draft_kv_ring")

    def test_on_by_default_for_a_sliding_mla_draft(self):
        for backend in ("cutedsl_mla", "trtllm_mla"):
            with self.subTest(backend=backend), _switch():
                args = _args(speculative_draft_attention_backend=backend)
                self.assertTrue(self._resolve(args))

    def test_on_under_pd_over_mooncake(self):
        with _switch():
            args = _args(
                disaggregation_mode="decode", disaggregation_transfer_backend="mooncake"
            )
            self.assertTrue(self._resolve(args))

    def test_off_by_launch_flags_without_loading_the_draft(self):
        cases = {
            "prefill over nixl": _args(
                disaggregation_mode="prefill", disaggregation_transfer_backend="nixl"
            ),
            "decode host receive": _args(
                disaggregation_mode="decode",
                disaggregation_decode_host_receive_threshold=0.5,
            ),
            "unified": _args(enable_unified_memory=True),
            "flashinfer": _args(speculative_draft_attention_backend="flashinfer"),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self.assertFalse(self._resolve(args, draft_cfg=None))

    def test_off_for_drafts_it_does_not_fit(self):
        cases = {
            "mixed": dict(
                SWA_MLA_DRAFT,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
            ),
            "not mla": dict(SWA_MLA_DRAFT, dflash_config={}),
        }
        for name, draft_cfg in cases.items():
            with self.subTest(name), _switch():
                self.assertFalse(self._resolve(_args(), draft_cfg=draft_cfg))

    def test_on_for_rocm_triton_under_dcp(self):
        # ROCm's triton reads the draft's rows by position under DCP.
        with _switch(), override_platform(is_hip=True):
            args = _args(speculative_draft_attention_backend="triton")
            self.assertTrue(self._resolve(args))

    def test_off_under_dcp_when_the_draft_does_not_run_dcp(self):
        # Ascend drafts run without DCP, so their rows are not DCP-collapsed.
        with (
            _switch(),
            patch("sglang.srt.configs.model_config.is_npu", return_value=True),
        ):
            self.assertFalse(self._resolve(_args(dcp_size=8)))
            self.assertTrue(self._resolve(_args(dcp_size=1)))

    def test_explicit_on_where_not_served_is_an_error(self):
        with _switch(True), self.assertRaises(ValueError):
            args = _args(
                disaggregation_mode="prefill", disaggregation_transfer_backend="nixl"
            )
            self._resolve(args, draft_cfg=None)

    def test_explicit_off_is_kept(self):
        with _switch(False):
            self.assertFalse(self._resolve(_args(), draft_cfg=None))


WINDOW_LEFT = 1023
BLOCK = 8
_NO_MEM_POOL = SimpleNamespace(maybe_get_custom_mem_pool=lambda: None)


def _ring(dcp, req_to_token_rows=4, dcp_rank=0, pool=_NO_MEM_POOL):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=req_to_token_rows,
        device="cpu",
        window_left=WINDOW_LEFT,
        dcp_rank=dcp_rank,
        pool=pool,
    )


class TestDraftKVRingLayout(CustomTestCase):
    def test_window_and_block_never_share_a_row(self):
        for dcp in (1, 8):
            with self.subTest(dcp=dcp):
                ring = _ring(dcp)
                p = 123457
                # The block's rows and every row a query in that block can read.
                keys = torch.arange(p - WINDOW_LEFT, p + BLOCK)
                locs = ring.locs(torch.full_like(keys, 2), keys)
                self.assertEqual(locs.unique().numel(), keys.numel())

    def test_extend_keeps_only_the_readable_tail(self):
        ring = _ring(8)
        lens = torch.tensor([3000, 40])
        prefix = torch.tensor([0, 100])
        positions = torch.cat(
            [torch.arange(int(a), int(a + n)) for a, n in zip(prefix, lens)]
        )
        locs = ring.extend_locs(
            req_pool_indices=torch.tensor([1, 2]),
            positions=positions,
            extend_lens=lens,
            seq_ends=prefix + lens,
        )
        first, second = locs[:3000], locs[3000:]
        kept = first != 0
        self.assertEqual(int(kept.sum()), ring.span)
        self.assertTrue(bool(kept[-ring.span :].all()))
        self.assertEqual(first[kept].unique().numel(), ring.span)
        self.assertTrue(bool((second != 0).all()))

    def test_the_floor_resets_when_the_slot_is_allocated_again(self):
        pool = ReqToTokenPool(
            size=3, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        ring = _ring(1)
        slot = pool.alloc_rows(1)[0]
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot))
        ring.record_floors([req], [100], pool.req_generation)
        ring.record_floors([req], [3000], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 100)
        # The same request gets the same slot back, as after a retraction.
        pool.free_rows([slot])
        self.assertEqual(pool.alloc_rows(1), [slot])
        ring.record_floors([req], [5], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 5)


class TestDraftKVRingPDTransfer(CustomTestCase):
    def _received(self, prefill_dcp, decode_dcp, seq_len):
        received = {}
        for rank in range(decode_dcp):
            src_rank = rank if prefill_dcp == decode_dcp else 0
            prefill = _ring(prefill_dcp, req_to_token_rows=8, dcp_rank=src_rank)
            decode = _ring(decode_dcp, req_to_token_rows=8, dcp_rank=rank)
            src, dst = draft_kv_ring_row_pairs(
                prefill.transfer_rows(3, seq_len).tolist(),
                decode.transfer_rows(5, seq_len).tolist(),
            )
            first = max(0, seq_len - WINDOW_LEFT - 1)
            positions = [p for p in range(first, seq_len) if p % decode_dcp == rank]
            received[rank] = (positions, src, dst, prefill, decode)
        return received

    def test_each_decode_rank_gets_the_window_positions_it_owns(self):
        for prefill_dcp, decode_dcp in ((1, 8), (8, 8)):
            for seq_len in (5, WINDOW_LEFT + 1, 5000):
                with self.subTest(prefill=prefill_dcp, decode=decode_dcp, L=seq_len):
                    received = self._received(prefill_dcp, decode_dcp, seq_len)
                    for positions, src, dst, prefill, decode in received.values():
                        pos = torch.tensor(positions, dtype=torch.int64)
                        # The rows each side's own locs give those positions.
                        self.assertEqual(
                            src,
                            (
                                prefill.locs(torch.full_like(pos, 3), pos)
                                // prefill_dcp
                            ).tolist(),
                        )
                        self.assertEqual(
                            dst,
                            (
                                decode.locs(torch.full_like(pos, 5), pos) // decode_dcp
                            ).tolist(),
                        )

    def test_buffer_infos_address_one_ring_row_per_item(self):
        page_size = 64
        pool = SimpleNamespace(
            page_size=page_size,
            maybe_get_custom_mem_pool=lambda: None,
            get_contiguous_buf_infos=lambda: (
                [1000, 2000],
                [page_size * 576 * 10, page_size * 576 * 10],
                [page_size * 576, page_size * 576],
            ),
        )
        ring = _ring(8, pool=pool)
        self.assertEqual(
            ring.ring_buf_infos(),
            ([1000, 2000], [page_size * 5760] * 2, [576, 576]),
        )
        ptrs, lens, item_lens = ring.floor_buf_infos()
        self.assertEqual(ptrs, [ring.min_pos.data_ptr()])
        self.assertEqual((lens, item_lens), ([4 * 4], [4]))


class TestSpeculatorsDSparkConfig(CustomTestCase):
    def test_aux_stream_config_honors_launch_json_overrides(self):
        """The capture stream must match the draft configuration's launch overrides."""
        from sglang.srt.models import kimi_k3

        owner = SimpleNamespace(model=SimpleNamespace(carries_bank_slices=False))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3",
                        "dflash_config": {"aux_hidden_stream": "attn_res"},
                    }
                )
            )
            with get_context().override_server_args(
                speculative_algorithm="DSPARK",
                speculative_draft_model_path=directory,
                trust_remote_code=False,
                json_model_override_args=json.dumps(
                    {"dflash_config": {"aux_hidden_stream": "prefix"}}
                ),
            ):
                kimi_k3.KimiK3LinearForCausalLM.set_dspark_layers_to_capture(owner, [3])
        self.assertEqual(owner.model.dspark_aux_hidden_stream, "prefix")
        self.assertEqual(owner.model.dspark_layers_to_capture, [3])

    def test_aux_stream_config_never_executes_untrusted_remote_code(self):
        """An untrusted draft config must fail without executing checkpoint code."""
        from sglang.srt.models import kimi_k3

        owner = SimpleNamespace(model=SimpleNamespace(carries_bank_slices=False))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "untrusted_draft",
                        "auto_map": {
                            "AutoConfig": "configuration_untrusted.UntrustedConfig"
                        },
                    }
                )
            )
            Path(directory, "configuration_untrusted.py").write_text(
                'raise AssertionError("Untrusted draft code executed")\n'
            )
            with (
                get_context().override_server_args(
                    speculative_algorithm="DSPARK",
                    speculative_draft_model_path=directory,
                    trust_remote_code=False,
                ),
                self.assertRaises(ValueError),
            ):
                kimi_k3.KimiK3LinearForCausalLM.set_dspark_layers_to_capture(owner, [3])

    def test_speculators_dspark_config_flattens_layer_ids_and_aux_stream(self):
        from sglang.srt.configs.speculators_dspark import (
            try_load_speculators_dspark_config,
        )
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_aux_hidden_stream,
        )

        raw = {
            "architectures": ["DSparkDraftModel"],
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
            "block_size": 7,
            "markov_rank": 512,
            "markov_head_type": "vanilla",
            "mask_token_id": 163839,
            "sample_from_anchor": True,
            "sliding_window_non_causal": False,
            "transformer_layer_config": {
                "model_type": "qwen3",
                "hidden_size": 7168,
                "intermediate_size": 14336,
                "num_hidden_layers": 5,
                "num_attention_heads": 96,
                "num_key_value_heads": 16,
                "head_dim": 64,
                "layer_types": ["sliding_attention"] * 5,
                "sliding_window": 2048,
                "vocab_size": 163840,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(raw))
            cfg = try_load_speculators_dspark_config(tmp, revision=None)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.architectures, ["DSparkDraftModel"])
        self.assertEqual(cfg.sliding_window, 2048)
        self.assertTrue(cfg.is_causal)
        self.assertEqual(cfg.dflash_config["target_layer_ids"], [75, 79, 83, 87, 91])
        self.assertEqual(get_dflash_aux_hidden_stream(cfg), "prefix")

    def _load(self, layer_config, **top):
        from sglang.srt.configs.speculators_dspark import (
            try_load_speculators_dspark_config,
        )

        raw = {
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [2, 4],
            "mask_token_id": 7,
            "transformer_layer_config": layer_config,
            **top,
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(raw))
            return try_load_speculators_dspark_config(tmp, revision=None)

    def test_speculators_dspark_causality_follows_the_layer_types(self):
        """One is_causal must describe every draft layer; disagreeing layer types
        are refused instead of being forced causal."""
        llama = {
            "model_type": "llama",
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
        }
        full = {**llama, "layer_types": ["full_attention"] * 2}
        mixed = {**llama, "layer_types": ["sliding_attention", "full_attention"]}
        self.assertFalse(self._load(full).is_causal)
        self.assertTrue(self._load(full, full_attention_causal=True).is_causal)
        self.assertTrue(self._load(mixed, full_attention_causal=True).is_causal)
        self.assertFalse(self._load(mixed, sliding_window_non_causal=True).is_causal)
        with self.assertRaisesRegex(ValueError, "mixes causal and non-causal"):
            self._load(mixed)

    def test_speculators_dspark_embedding_tap_is_rejected(self):
        """aux_hidden_state_layer_ids count from 1; 0 (the embeddings) has no layer."""
        llama = {"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4}
        with self.assertRaisesRegex(ValueError, "count layers from 1"):
            self._load(llama, aux_hidden_state_layer_ids=[0, 4])

    def test_parser_hands_the_prefix_stream_to_the_kimi_capture(self):
        """A speculators DSpark checkpoint parsed by SGLang must make Kimi-K3 capture
        the prefix stream, end to end from the config parser to the capture setter."""
        from sglang.srt.hf_transformers.config import HfModelConfigParser
        from sglang.srt.models import kimi_k3

        raw = {
            "speculators_model_type": "dspark",
            "aux_hidden_state_layer_ids": [2, 4],
            "mask_token_id": 7,
            "transformer_layer_config": {
                "model_type": "llama",
                "hidden_size": 64,
                "num_attention_heads": 4,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps(raw))
            cfg = HfModelConfigParser().parse(tmp, trust_remote_code=False)
            self.assertEqual(cfg.dflash_config["aux_hidden_stream"], "prefix")
            causal_lm = SimpleNamespace(
                model=SimpleNamespace(carries_bank_slices=False)
            )
            with get_context().override_server_args(
                speculative_algorithm="DSPARK",
                speculative_draft_model_path=tmp,
                trust_remote_code=False,
            ):
                kimi_k3.KimiK3LinearForCausalLM.set_dspark_layers_to_capture(
                    causal_lm, [1, 3]
                )
        self.assertEqual(causal_lm.model.dspark_aux_hidden_stream, "prefix")
        self.assertEqual(causal_lm.model.dspark_layers_to_capture, [1, 3])

    def test_speculators_dspark_config_follows_the_layer_backbone(self):
        """The flattened config is the backbone's HF config class, not a fixed one."""
        cfg = self._load(
            {"model_type": "llama", "hidden_size": 64, "num_attention_heads": 4}
        )
        self.assertEqual(cfg.model_type, "llama")
        self.assertEqual(cfg.dflash_config["target_layer_ids"], [1, 3])

    def test_speculators_dspark_config_without_layer_model_type_is_rejected(self):
        for layer_config in (
            {"hidden_size": 64},
            {"model_type": "", "hidden_size": 64},
        ):
            with self.subTest(layer_config=layer_config):
                with self.assertRaisesRegex(
                    ValueError, "transformer_layer_config.model_type"
                ):
                    self._load(layer_config)

    def test_unknown_aux_hidden_stream_is_rejected(self):
        from sglang.srt.speculative.dflash_utils import get_dflash_aux_hidden_stream

        cfg = SimpleNamespace(dflash_config={"aux_hidden_stream": "prefixx"})
        with self.assertRaisesRegex(ValueError, "aux_hidden_stream"):
            get_dflash_aux_hidden_stream(cfg)


class TestDSparkGqaDraftKVRingRocm(CustomTestCase):
    def test_gqa_ring_pool_page_size_is_not_widened_by_target_dcp(self):
        """A private GQA ring must use the page width charged by its target."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        configurator = object.__new__(KVCacheConfigurator)
        configurator.is_draft_worker = True
        configurator.use_mla_backend = False
        configurator.model_config = SimpleNamespace(hf_config=self._gqa_config())
        for ring_enabled, expected_scale in ((False, 8), (True, 1)):
            with (
                self.subTest(ring_enabled=ring_enabled),
                get_context().override_server_args(
                    tp_size=8,
                    dcp_size=8,
                    page_size=16,
                    speculative_dflash_draft_kv_ring=ring_enabled,
                ),
                get_parallel().override(attn_dcp_size=8),
            ):
                self.assertEqual(configurator.loc_space_scale, expected_scale)
                self.assertEqual(configurator.pool_page_size, 16 * expected_scale)

    def test_gqa_ring_holds_the_whole_window_under_target_dcp(self):
        """A GQA draft keeps every position on every rank: its ring must hold the
        window and a verify block at any target DCP, or window reads alias."""
        from sglang.srt.speculative.dspark_components.dspark_draft_ring_hip import (
            build_dspark_draft_kv_ring,
        )

        window, block = 2048, 8
        with (
            get_context().override_server_args(
                tp_size=8,
                dcp_size=8,
                page_size=64,
                speculative_num_draft_tokens=block,
            ),
            get_parallel().override(attn_dcp_size=8, attn_dcp_rank=3),
        ):
            ring = build_dspark_draft_kv_ring(
                draft_hf_config=self._gqa_config(),
                draft_pool=SimpleNamespace(
                    maybe_get_custom_mem_pool=lambda: None, size=0
                ),
                req_to_token_rows=4,
                device=torch.device("cpu"),
                log_rank_zero=False,
            )
        self.assertEqual((ring.dcp_size, ring.dcp_rank), (1, 0))
        seq_len = 3 * ring.rows_per_req + 17
        positions = torch.arange(seq_len - window, seq_len + block)
        locs = ring.locs(torch.full_like(positions, 2), positions)
        self.assertEqual(locs.unique().numel(), positions.numel())

    def _gqa_config(self):
        return SimpleNamespace(
            layer_types=["sliding_attention"] * 5,
            sliding_window=2048,
            num_hidden_layers=5,
            dflash_config={
                "mask_token_id": 163839,
                "target_layer_ids": [75, 79, 83, 87, 91],
                "aux_hidden_stream": "prefix",
            },
        )

    def _reason(self, **overrides):
        cfg = self._gqa_config()
        kwargs = dict(
            draft_backend="triton",
            dcp_size=8,
            is_cuda=False,
            is_hip=True,
            is_dspark=True,
        )
        kwargs.update(overrides)
        return draft_kv_ring_unsupported_reason(lambda: cfg, **kwargs)

    def test_rocm_triton_gqa_dspark_ring_is_allowed(self):
        self.assertIsNone(self._reason())

    def test_dspark_ring_is_rejected_off_rocm_triton(self):
        """The DSpark ring only has a ROCm Triton reader; other platforms and draft
        backends must not fall through to the DFLASH ring paths."""
        for overrides in (
            dict(is_cuda=True, is_hip=False),
            dict(is_cuda=False, is_hip=False),
            dict(draft_backend="fa3"),
            dict(draft_backend="flashinfer"),
            # CUDA's MHA ring backends would admit this GQA sliding-window draft.
            dict(is_cuda=True, is_hip=False, draft_backend="fa4", dcp_size=1),
            dict(is_cuda=True, is_hip=False, draft_backend="trtllm_mha", dcp_size=1),
            dict(disaggregation_mode="prefill"),
        ):
            with self.subTest(**overrides):
                self.assertIsNotNone(self._reason(**overrides))

    def test_dspark_ring_needs_static_ragged_verify(self):
        """Compact and cap-accept verify inject draft KV by pool ids, not ring rows."""
        for mode in ("compact", "cap-accept"):
            with self.subTest(mode=mode), envs.SGLANG_RAGGED_VERIFY_MODE.override(mode):
                self.assertIn("SGLANG_RAGGED_VERIFY_MODE", self._reason())


if __name__ == "__main__":
    unittest.main()

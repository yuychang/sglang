"""Which prefills take the MXFP4 filter top-k, decided on the metadata the DSA backend
itself builds for a server whose DCP ranks shard the index keys, and for one without DCP."""

import dataclasses
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsa import prefill_filter_topk_fp4_hip
from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexKeys
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DSAMetadata,
)
from sglang.srt.layers.dcp import layout
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

TOPK, CONTEXT, WORLD, RANK = 2048, 20_000, 8, 3


class _Query:
    """MXFP4 queries on an indexed device; row r holds the value r."""

    device = torch.device("cpu", 0)

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), 32, 64)

    def __getitem__(self, rows):
        return _Query(self.rows[rows])


def _server_metadata(shards: bool, rows: int) -> DSAIndexerMetadata:
    required = {
        f.name: None
        for f in dataclasses.fields(DSAMetadata)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    keys = CONTEXT + rows
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.arange(CONTEXT + 1, keys + 1, dtype=torch.int32)
    required |= dict(
        real_page_table=torch.zeros((1, 1), dtype=torch.int32),
        dsa_seqlens_expanded=ends,
        dsa_extend_seq_lens_list=[rows],
        topk_indices_offset=starts,
        indexer_k_start_end=(starts, ends),
        indexer_k_start_cpu=starts,
        indexer_seq_lens=torch.tensor([keys]),
        indexer_seq_lens_cpu=torch.tensor([keys]),
        token_to_batch_idx=torch.zeros(rows, dtype=torch.int32),
    )
    backend = object.__new__(DeepseekSparseAttnBackend)
    vars(backend).update(
        forward_metadata=DSAMetadata(**required),
        use_fused_topk=True,
        hisparse_coordinator=None,
        dsa_topk_backend=DSATopKBackend.SGL_KERNEL,
        dsa_packed_extend_topk=True,
        dsa_kv_cache_store_fp8=True,
        dsa_prefill_impl="triton_sparse_mla",
        dsa_shards_index_k=shards,
        attn_dcp_size=WORLD if shards else 1,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    return backend.get_indexer_metadata(0, batch)


def _prefill(monkeypatch, shards: bool, rows: int):
    """The rows the filter and the dense scorer got, whether the keys were staged, and
    the top-k of a prefill of ``rows`` tokens after CONTEXT others."""
    seen = SimpleNamespace(filtered=[], scored=[], staged=[])

    def gather_keys(layer_id, metadata, tables, seq_lens, stage=True):
        seen.staged.append(stage)
        keys = int(seq_lens.sum())
        if stage:
            return Fp4IndexKeys(torch.empty(0), torch.empty(0), keys)
        return torch.empty((keys, 68), dtype=torch.uint8)

    def filter_topk(q, weights, scale, kv_rows, ks, ke, topk, out, offsets=None):
        assert kv_rows.shape == (CONTEXT + rows, 68)
        seen.filtered += q.rows
        out[:] = torch.tensor(q.rows, dtype=torch.int32)[:, None]

    def dense_logits(indexer, q, weights, kv, *_, **__):
        assert isinstance(kv, Fp4IndexKeys)
        seen.scored += q.rows
        return torch.zeros((len(q.rows), 1)).expand(-1, kv.num_keys)

    monkeypatch.setattr(
        prefill_filter_topk_fp4_hip, "prefill_filter_topk_fp4", filter_topk
    )
    monkeypatch.setattr(dsa_indexer_hip, "fp4_dcp_gather_index_k", gather_keys)
    monkeypatch.setattr(dsa_indexer_hip, "ragged_mqa_logits", dense_logits)
    monkeypatch.setattr(layout, "_dsa_shards_index_k", shards)
    monkeypatch.setattr(dsa_indexer_hip, "_is_gfx95", True)
    monkeypatch.setattr(dsa_indexer, "dsa_indexer_hip", dsa_indexer_hip, raising=False)
    for flag in ("_is_hip", "_use_aiter_preshuffle", "_is_gfx95_supported"):
        monkeypatch.setattr(dsa_indexer, flag, True)
    monkeypatch.setattr(dsa_indexer, "_use_aiter_gfx95", True)
    monkeypatch.setattr(dsa_indexer, "is_cp_active", lambda batch: False)
    monkeypatch.setattr(dsa_indexer, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(envs.SGLANG_ROCM_DSA_FP4_FILTER_TOPK, "get", lambda: True)
    monkeypatch.setattr(
        DSAIndexerMetadata,
        "topk_transform",
        lambda self, logits, topk, **_: torch.zeros(
            (len(logits), topk), dtype=torch.int32
        ),
    )
    group = SimpleNamespace(
        world_size=WORLD,
        rank_in_group=RANK,
        all_gather_into_tensor=lambda out, mine: None,
    )
    parallel = SimpleNamespace(
        attn_tp_group=group, attn_dcp_size=WORLD if shards else 1
    )
    for module in (dsa_indexer, layout):
        monkeypatch.setattr(module, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        dsa_indexer,
        "get_token_to_kv_pool",
        lambda: SimpleNamespace(index_page_size=64),
    )
    indexer = object.__new__(dsa_indexer.Indexer)
    torch.nn.Module.__init__(indexer)
    vars(indexer).update(
        fp4_index_k=True,
        n_heads=32,
        head_dim=128,
        index_topk=TOPK,
        softmax_scale=128**-0.5,
        num_init_tokens=0,
        num_local_tokens=0,
        linear_gate=None,
        sampled_prefill_topk=None,
        dsa_enable_prefill_cp=False,
        logits_with_pp_recv=False,
        tp_split_min_rows=64,
        _get_mqa_logits_budget_bytes=lambda device: 2 << 30,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=torch.tensor([CONTEXT + rows]),
        extend_seq_lens_cpu=[rows],
    )
    indexer._get_topk_ragged(
        batch,
        0,
        _Query(list(range(rows))),
        torch.zeros((rows, 32, 1)),
        _server_metadata(shards, rows),
    )
    return seen


def test_sharded_prefill_filters_this_ranks_rows(monkeypatch):
    """The backend reports dcp_size 1 when the index keys are sharded, so a gate on that
    field turned the filter away on every server it was written for."""
    seen = _prefill(monkeypatch, shards=True, rows=800)
    assert seen.staged == [False] and not seen.scored
    assert seen.filtered == list(range(seen.filtered[0], seen.filtered[-1] + 1))
    assert 90 < len(seen.filtered) < 110 and 290 < seen.filtered[0] < 310


def test_prefill_too_short_to_split_filters_every_row(monkeypatch):
    """Under 64 rows nothing is split across the ranks: the batch must still not reach
    the dense scorer, which cannot read the unstaged keys the filter asked for."""
    seen = _prefill(monkeypatch, shards=True, rows=40)
    assert seen.staged == [False] and not seen.scored
    assert seen.filtered == list(range(40))


def test_prefill_without_dcp_keeps_the_dense_scorer(monkeypatch):
    """Without DCP the keys always come staged, which the filter cannot read."""
    seen = _prefill(monkeypatch, shards=False, rows=40)
    assert seen.staged == [True] and not seen.filtered
    assert seen.scored == list(range(40))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

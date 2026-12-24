"""A monokernel projection front that also stores the FP4 index front's keys and KV rows:
where SGLang sends it, and that the indexer then launches nothing of its own."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows
from sglang.srt.layers.attention.dsa import dsa_indexer_hip, indexer_prologue_hip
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

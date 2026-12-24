"""CPU test of the switch that moves Kimi-K3.1's prefill GEMMs from AITER's table to hipBLASLt on gfx950."""

import sys

import pytest

from sglang.srt.layers.quantization import unquant_hip
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROWS = (1, 144, 145, 512, 513, 1024, 1025, 2047, 2048, 12288)


def _routes(shape):
    return [unquant_hip.prefer_hipblaslt(m, *shape) for m in ROWS]


def test_the_switch_adds_its_rows_and_is_read_at_every_call(monkeypatch):
    """One process serves prefill graphs of both routes, so the switch must act on the next call, off must be the
    route without it, and a shape with rows of its own must keep them."""
    own, other = (7168, 1536), (3584, 7168)
    monkeypatch.setattr(unquant_hip, "_is_gfx95", True)
    monkeypatch.setattr(unquant_hip, "k31_prefill_on_hipblaslt", False)
    before = _routes(own), _routes(other)
    assert before == ([129 <= m <= 512 for m in ROWS], [False] * len(ROWS))
    ranges = ((145, 1024), (2048, 1 << 30))
    monkeypatch.setattr(
        unquant_hip, "_K31_PREFILL_ROWS", dict.fromkeys((own, other), ranges)
    )
    assert (_routes(own), _routes(other)) == before
    monkeypatch.setattr(unquant_hip, "k31_prefill_on_hipblaslt", True)
    moved = [145 <= m <= 1024 or m >= 2048 for m in ROWS]
    assert _routes(other) == moved
    assert _routes(own) == [a or b for a, b in zip(before[0], moved)]


def test_prefill_graphs_keep_the_table(monkeypatch):
    """hipBLASLt in the captured prefill makes the graphs' pool 1 GiB larger; large prefills run outside them."""
    shape = (3584, 7168)
    monkeypatch.setattr(unquant_hip, "_is_gfx95", True)
    monkeypatch.setattr(unquant_hip, "k31_prefill_on_hipblaslt", False)
    before = _routes(shape)
    monkeypatch.setattr(unquant_hip, "k31_prefill_on_hipblaslt", True)
    assert _routes(shape) != before
    with enable_breakable_cuda_graph():
        assert _routes(shape) == before
    assert _routes(shape) != before


def test_the_rows_leave_decode_alone_and_do_not_overlap():
    """Decode reaches 144 rows, and its graphs share the process with the prefill's."""
    for shape, ranges in unquant_hip._K31_PREFILL_ROWS.items():
        assert ranges[0][0] > 144, shape
        assert all(first <= last for first, last in ranges), shape
        assert all(a[1] < b[0] for a, b in zip(ranges, ranges[1:])), shape


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

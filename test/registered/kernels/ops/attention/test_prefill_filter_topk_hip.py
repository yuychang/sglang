"""gfx950 DSA prefill filter top-k: the positions of the dense path (FlyDSL fp8_mqa_logits
+ top-k), without the logits matrix."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsa import prefill_filter_topk_hip as filter_topk
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: gfx950-only kernel, bit-exact against AITER FlyDSL fp8_mqa_logits.
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

TOPK = 2048
FP8 = torch.float8_e4m3fn

pytestmark = pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")


def _inputs(rows: int, keys: int, seed: int, distinct_keys: int = 0):
    """Random fp8 q / index K, signed head weights, positive key scales. With
    ``distinct_keys`` the key rows repeat, so every score has that many copies."""
    gen = torch.Generator().manual_seed(seed)
    q = (torch.randn(rows, 32, 128, generator=gen) * 0.5).to(FP8)
    num = distinct_keys or keys
    kv = (torch.randn(num, 128, generator=gen) * 0.5).to(FP8)
    scale = torch.rand(num, generator=gen) * 0.05 + 0.01
    if distinct_keys:
        pick = torch.arange(keys) % distinct_keys
        kv, scale = kv[pick], scale[pick]
    weights = torch.randn(rows, 32, generator=gen) * 0.05
    return q.cuda(), weights.cuda(), kv.cuda().contiguous(), scale.cuda().contiguous()


def _windows(rows: int, keys: int, shape: str):
    if shape == "causal":
        # one request: row i sees the cached prefix and the new tokens up to itself
        ke = keys - rows + 1 + torch.arange(rows)
        ks = torch.zeros(rows, dtype=torch.long)
    else:
        # two requests in one batch, the second one's keys after the first one's
        half, split = rows // 2, keys // 2 + 37
        ks = torch.cat([torch.zeros(half), torch.full((rows - half,), split)]).long()
        ke = torch.cat(
            [
                split - half + 1 + torch.arange(half),
                keys - (rows - half) + 1 + torch.arange(rows - half),
            ]
        )
    return ks.to(torch.int32).cuda(), ke.to(torch.int32).cuda()


def _dense_logits(q, weights, kv, scale, ks, ke, variant=None):
    from aiter.ops.flydsl import flydsl_fp8_mqa_logits

    logits = flydsl_fp8_mqa_logits(
        q, kv, scale, weights, ks, ke, clean_logits=False, variant=variant
    )
    col = torch.arange(kv.shape[0], device=q.device)[None, :]
    return logits, (col >= ks[:, None]) & (col < ke[:, None])


def _reference(logits, window, ks):
    """Per row: positions by (score descending, position ascending), and the scores."""
    masked = torch.where(window, logits, torch.full_like(logits, float("-inf")))
    scores, order = torch.sort(masked, dim=1, descending=True, stable=True)
    return order[:, :TOPK] - ks[:, None], scores


def _run(q, weights, kv, scale, ks, ke, offsets=None, **kwargs):
    out = torch.full((q.shape[0], TOPK), -7, dtype=torch.int32, device=q.device)
    filter_topk.prefill_filter_topk(
        q, weights, kv, scale, ks, ke, TOPK, out, offsets, **kwargs
    )
    return out


@pytest.mark.parametrize("variant", filter_topk._FLYDSL_VARIANTS)
@pytest.mark.parametrize("rows_per_wave", [2, 4])
@pytest.mark.parametrize("shape", ["causal", "two-requests"])
def test_scores_are_bitwise_flydsl(variant, rows_per_wave, shape):
    """The filter compares the scores the dense path ranks: every in-window score
    equals FlyDSL fp8_mqa_logits bit for bit, on each variant FlyDSL picks for 32
    heads (stride 1 writes them all out)."""
    rows, keys = 203, 9001
    q, weights, kv, scale = _inputs(rows, keys, seed=1)
    ks, ke = _windows(rows, keys, shape)
    logits, window = _dense_logits(q, weights, kv, scale, ks, ke, variant=variant)
    mine = torch.full(
        (rows, -(-keys // 32) * 32), float("nan"), dtype=torch.float32, device="cuda"
    )
    filter_topk._score_module(rows_per_wave).sample(
        q, kv, scale, weights, ks, ke, mine, 1, 3
    )
    mine = mine[:, :keys]
    assert torch.equal(mine.view(torch.int32)[window], logits.view(torch.int32)[window])
    # nothing is written outside a row's window
    assert bool(mine[~window].isnan().all())


@pytest.mark.parametrize("shape", ["causal", "two-requests"])
@pytest.mark.parametrize(
    "rows,keys,splits",
    # the last shape is not streaming (keys <= 2 * rows): FlyDSL picks r2_w4 there
    [(301, 40000, None), (64, 150001, 16), (130, 70000, 1), (4200, 8400, None)],
)
def test_selects_the_dense_path_topk(shape, rows, keys, splits):
    """The selected positions are exactly the top-2048 of the dense logits, plus the
    row's output offset."""
    q, weights, kv, scale = _inputs(rows, keys, seed=rows)
    ks, ke = _windows(rows, keys, shape)
    logits, window = _dense_logits(q, weights, kv, scale, ks, ke)
    want, _ = _reference(logits, window, ks)
    offsets = (torch.arange(rows, dtype=torch.int32) * 5 - 11).cuda()
    out = _run(q, weights, kv, scale, ks, ke, offsets, splits=splits)
    got = (out - offsets[:, None]).long().sort(dim=1).values
    assert torch.equal(got, want.sort(dim=1).values)


def test_equal_scores_resolve_to_the_lowest_positions():
    """Every score has 16 copies, so the k-th place falls inside a run of equal
    scores: the copies at the lowest positions are selected, and the selected scores
    are those of the top-k the dense path runs (_topk_transform_v2_ragged)."""
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        _topk_transform_v2_ragged,
    )

    rows, keys = 96, 65536
    q, weights, kv, scale = _inputs(rows, keys, seed=7, distinct_keys=keys // 16)
    ks, ke = _windows(rows, keys, "causal")
    logits, window = _dense_logits(q, weights, kv, scale, ks, ke)
    want, scores = _reference(logits, window, ks)
    assert int((scores[:, TOPK - 1] == scores[:, TOPK]).sum()) > rows // 2
    out = _run(q, weights, kv, scale, ks, ke)
    assert torch.equal(out.long().sort(dim=1).values, want.sort(dim=1).values)

    # v2 masks a few columns ahead of each window in place: give it its own copy
    dense = _topk_transform_v2_ragged(logits.clone(), ke - ks, TOPK, ks, ks)
    picked = torch.gather(logits, 1, out.long() + ks[:, None]).sort(dim=1).values
    dense_picked = torch.gather(logits, 1, dense.long())
    assert torch.equal(picked, dense_picked.sort(dim=1).values)


def test_rows_past_the_slab_are_repaired():
    """One key repeated: every score of a row is equal, so every key reaches the
    threshold and no slab holds them. The select redoes the row and still picks the
    lowest positions."""
    rows, keys = 9, 40000
    q, weights, kv, scale = _inputs(rows, keys, seed=3, distinct_keys=1)
    ks, ke = _windows(rows, keys, "causal")
    out = _run(q, weights, kv, scale, ks, ke)
    want = torch.arange(TOPK, device="cuda").expand(rows, TOPK)
    assert torch.equal(out.long().sort(dim=1).values, want)


@pytest.mark.parametrize("threshold", [float("inf"), float("-inf")])
def test_rows_the_threshold_fails_are_repaired(threshold):
    """With a threshold no key reaches (no candidates) or every key reaches (a slab
    overflow) the select redoes every row, which is exact on its own."""
    rows, keys = 70, 30011
    q, weights, kv, scale = _inputs(rows, keys, seed=5)
    ks, ke = _windows(rows, keys, "two-requests")
    logits, window = _dense_logits(q, weights, kv, scale, ks, ke)
    want, _ = _reference(logits, window, ks)
    offsets = torch.full((rows,), 3, dtype=torch.int32, device="cuda")

    thr = torch.full((rows,), threshold, dtype=torch.float32, device="cuda")
    cand = torch.empty((rows, filter_topk.SLAB), dtype=torch.int64, device="cuda")
    cnt = torch.zeros((rows,), dtype=torch.int32, device="cuda")
    out = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    filter_topk._score_module(4).filter(
        q, kv, scale, weights, ks, ke, thr, cand, cnt, 5
    )
    filter_topk._select_module().select(
        q, kv, scale, weights, ks, ke, cand, cnt, offsets, out
    )
    assert torch.equal((out - 3).long().sort(dim=1).values, want.sort(dim=1).values)


def test_short_rows_keep_every_key():
    """Rows of at most 2048 keys select all of them, -1 after; the longer rows of
    the same call are unaffected."""
    lengths = [1, 700, TOPK - 1, TOPK, TOPK + 1, 5000, 30000]
    rows, keys = len(lengths), 30000
    q, weights, kv, scale = _inputs(rows, keys, seed=11)
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    logits, window = _dense_logits(q, weights, kv, scale, ks, ke)
    want, scores = _reference(logits, window, ks)
    want = torch.where(scores[:, :TOPK] == float("-inf"), -1, want)
    out = _run(q, weights, kv, scale, ks, ke)
    assert torch.equal(out.long().sort(dim=1).values, want.sort(dim=1).values)


def test_short_rows_get_an_infinite_threshold():
    """A row of at most top-k keys gets an +inf threshold, so the filter appends none
    of its keys and the select hands it every key; longer rows get a finite one."""
    lengths = [1, 700, TOPK, TOPK + 1, 30000]
    rows, keys = len(lengths), 30000
    q, weights, kv, scale = _inputs(rows, keys, seed=13)
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    slots = -(-keys // filter_topk.SAMPLE_STRIDE)
    sample = torch.empty((rows, -(-slots // 32) * 32), device="cuda")
    filter_topk._score_module(4).sample(
        q, kv, scale, weights, ks, ke, sample, filter_topk.SAMPLE_STRIDE, 1
    )
    thr = torch.empty(rows, device="cuda")
    cnt = torch.full((rows,), 9, dtype=torch.int32, device="cuda")
    filter_topk._select_module().threshold(
        sample,
        ks,
        ke,
        thr,
        cnt,
        keys,
        filter_topk.SAMPLE_STRIDE,
        TOPK,
        filter_topk.SIGMAS,
    )
    short = torch.tensor(lengths, device="cuda") <= TOPK
    assert bool((thr[short] == float("inf")).all())
    # the 30000-key row's sample is large enough for a finite threshold
    assert bool((thr[~short] < float("inf")).all()) and bool(thr[-1].isfinite())
    cand = torch.empty((rows, filter_topk.SLAB), dtype=torch.int64, device="cuda")
    filter_topk._score_module(4).filter(
        q, kv, scale, weights, ks, ke, thr, cand, cnt, 3
    )
    assert bool((cnt[short] == 0).all())


def test_workspace_bytes_per_row_is_what_a_call_allocates(monkeypatch):
    """filter_topk_max_rows sizes a chunk by workspace_bytes_per_row: it must be the
    bytes prefill_filter_topk allocates for each row."""
    allocated = []
    empty = torch.empty

    def _recording_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        allocated.append(t.numel() * t.element_size())
        return t

    rows, keys = 37, 20011
    q, weights, kv, scale = _inputs(rows, keys, seed=17)
    ks, ke = _windows(rows, keys, "causal")
    out = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")
    filter_topk.build()
    monkeypatch.setattr(filter_topk.torch, "empty", _recording_empty)
    filter_topk.prefill_filter_topk(q, weights, kv, scale, ks, ke, TOPK, out)
    monkeypatch.undo()
    assert sum(allocated) == rows * filter_topk.workspace_bytes_per_row(keys)


def test_mixed_batch_gate_and_chunk_rows():
    """The gate takes a batch whose rows see >= 16K keys on average, even with a
    short request in it, if the rank's rows score >= 26M (row, key) pairs (20M from
    1024 rows); the
    filter's chunks are sized by its own workspace, not by a [rows, keys] logits row
    it never allocates."""
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    indexer = SimpleNamespace(_filter_topk=True)
    metadata = SimpleNamespace(
        topk_backend=SimpleNamespace(is_sgl_kernel=lambda: True),
        force_unfused_topk=False,
        topk_transform_method=TopkTransformMethod.RAGGED,
    )

    def usable(seq_lens, extend_lens):
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor(seq_lens), extend_seq_lens_cpu=extend_lens
        )
        rows, n_kv = sum(extend_lens), sum(seq_lens)
        return dsa_indexer_hip.filter_topk_usable(indexer, metadata, batch, rows, n_kv)

    # a new 300-token request next to a 32K extend onto a 1.1M-token prefix
    assert usable([300, 1_100_000], [300, 32_768])
    assert not usable([300, 9_000], [300, 4_096])
    assert not usable([0], [0])
    # an extend onto 16K cached keys: dense for 1088 new rows, the filter for 4096
    assert not usable([16_384 + 1_088], [1_088])
    assert usable([16_384 + 4_096], [4_096])
    # 1088 new rows over 20K cached keys keep the filter (1.07x) under the 512-row cutoff
    assert usable([20_480 + 1_088], [1_088])
    # 512 new rows: dense at 49K cached keys (0.95x), the filter at 64K
    assert not usable([49_152 + 512], [512])
    assert usable([65_536 + 512], [512])
    # the gathered index K repeats a shared prefix per request: 32 x 512K is past MAX_KEYS
    assert usable([1 << 19] * 31, [1024] * 31)
    assert not usable([1 << 19] * 32, [1024] * 32)

    budget, n_kv, rows = 2 << 30, 1_100_000, 32_768
    filter_rows = dsa_indexer_hip.filter_topk_max_rows(budget, n_kv, rows)
    assert filter_rows * filter_topk.workspace_bytes_per_row(n_kv) <= budget
    # a 32K extend onto 1.1M keys under 2 GiB: 3 passes over the index K (68 dense)
    assert -(-rows // filter_rows) == 3


def test_fuse_topk_opt_out_skips_the_build(monkeypatch):
    """With SGLANG_DSA_FUSE_TOPK=0 every batch declines the filter, so a matching
    indexer must not take it at load, where taking it compiles the JIT modules."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

    indexer = SimpleNamespace(
        fp4_index_k=False,
        n_heads=filter_topk.NUM_HEADS,
        head_dim=filter_topk.HEAD_DIM,
        index_topk=filter_topk.TOPK,
        num_init_tokens=0,
        num_local_tokens=0,
    )
    assert dsa_indexer_hip._filter_topk_supported(indexer)
    monkeypatch.setattr(envs.SGLANG_DSA_FUSE_TOPK, "get", lambda: False)
    assert not dsa_indexer_hip._filter_topk_supported(indexer)


@pytest.mark.parametrize(
    "switch, shards, builds", ((True, True, 1), (False, True, 0), (True, False, 0))
)
def test_fp4_filter_is_built_at_load(monkeypatch, switch, shards, builds):
    """A DCP server that starts with the FP4 filter on has compiled it before the first
    long prefill, which would otherwise wait for the compiler."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_fp4_hip
    from sglang.srt import runtime_context
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip, indexer_prologue_hip
    from sglang.srt.layers.dcp import layout

    built = []
    monkeypatch.setattr(prefill_filter_topk_fp4_hip, "build", lambda: built.append(1))
    monkeypatch.setattr(envs.SGLANG_ROCM_DSA_FP4_FILTER_TOPK, "get", lambda: switch)
    monkeypatch.setattr(
        runtime_context,
        "get_exec",
        lambda: SimpleNamespace(kernel=SimpleNamespace(enable_dsa_fp4_indexer=True)),
    )
    monkeypatch.setattr(layout, "_dsa_shards_index_k", shards)
    monkeypatch.setattr(
        layout,
        "get_parallel",
        lambda: SimpleNamespace(attn_dcp_size=8 if shards else 1),
    )
    monkeypatch.setattr(
        indexer_prologue_hip, "make_rocm_nope_prologue", lambda indexer: object()
    )
    monkeypatch.setattr(dsa_indexer_hip, "fp4_topk_lanes", lambda indexer, config: None)
    monkeypatch.setattr(dsa_indexer_hip, "_prefill_mqa_logits_fn", lambda: None)
    indexer = SimpleNamespace(
        apply_hadamard=False,
        n_heads=filter_topk.NUM_HEADS,
        head_dim=filter_topk.HEAD_DIM,
        index_topk=filter_topk.TOPK,
        num_init_tokens=0,
        num_local_tokens=0,
    )
    dsa_indexer_hip.init_indexer_hip(indexer, config=None)
    assert len(built) == builds


def test_launchers_take_max_keys():
    """The gate passes at most MAX_KEYS index K rows: the launchers must take that
    many and refuse one more."""
    rows = 1
    q, weights, _, _ = _inputs(rows, 1, seed=19)
    kv = torch.zeros((filter_topk.MAX_KEYS + 1, 128), dtype=FP8, device="cuda")
    scale = torch.ones(filter_topk.MAX_KEYS + 1, device="cuda")
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.full((rows,), 10, dtype=torch.int32, device="cuda")
    keys = filter_topk.MAX_KEYS
    out = _run(q, weights, kv[:keys], scale[:keys], ks, ke)
    assert out[0, :10].sort().values.tolist() == list(range(10))
    with pytest.raises(RuntimeError, match="kv must hold"):
        _run(q, weights, kv, scale, ks, ke)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# e2m1 code -> value; bit 3 is the sign
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_FP4_WEIGHT_SCALE = 128**-0.5


def _fp4_inputs(rows: int, keys: int, seed: int, distinct_keys: int = 0):
    """Random MXFP4 queries [rows, 32 heads] and 68-byte keys, signed bf16 head weights."""
    from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery

    gen = torch.Generator().manual_seed(seed)
    u8 = dict(dtype=torch.uint8, generator=gen)
    num = distinct_keys or keys
    kv = torch.cat(
        [
            torch.randint(0, 256, (num, 64), **u8),
            torch.randint(120, 126, (num, 4), **u8),
        ],
        dim=1,
    )
    if distinct_keys:
        kv = kv[torch.arange(keys) % distinct_keys]
    payload = torch.randint(0, 256, (rows, 32, 64), **u8)
    scale = torch.randint(120, 126, (rows, 1, 4, 16, 4), **u8)
    weights = (torch.randn(rows, 32, generator=gen) * 0.05).bfloat16()
    query = Fp4IndexQuery(payload.cuda(), scale.cuda())
    return query, weights.cuda(), kv.cuda().contiguous()


def _fp4_values(codes, exps):
    lut = torch.tensor(_E2M1 + [-v for v in _E2M1], dtype=torch.float64, device="cuda")
    nibbles = torch.stack([codes.long() & 15, codes.long() >> 4], -1).flatten(-2)
    scale = torch.exp2(exps.double() - 127).repeat_interleave(32, -1)
    return lut[nibbles] * scale


def _fp4_reference_scores(query, weights, kv):
    """fp64 scores of every (row, key) pair from the decoded MXFP4 values."""
    heads = torch.arange(32, device="cuda")
    q_exps = query.scale[:, 0][:, :, heads % 16, heads // 16].transpose(1, 2)
    q = _fp4_values(query.payload, q_exps)
    k = _fp4_values(kv[:, :64], kv[:, 64:])
    dots = torch.relu(torch.einsum("rhd,kd->rhk", q, k))
    return torch.einsum("rhk,rh->rk", dots, weights.double()) * _FP4_WEIGHT_SCALE


def _run_fp4(query, weights, kv, ks, ke, offsets=None, **kwargs):
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_fp4_hip as fp4

    out = torch.full((query.shape[0], TOPK), -7, dtype=torch.int32, device="cuda")
    fp4.prefill_filter_topk_fp4(
        query, weights, _FP4_WEIGHT_SCALE, kv, ks, ke, TOPK, out, offsets, **kwargs
    )
    return out


def _fp4_scores(query, weights, kv, ks, ke):
    """The scores the filter ranks, and each row's window."""
    from sglang.kernels.ops.attention.dsa import prefill_filter_topk_fp4_hip as fp4

    scores = fp4.score_all_fp4(query, weights, _FP4_WEIGHT_SCALE, kv, ks, ke)
    scores = scores[:, : kv.shape[0]]
    col = torch.arange(kv.shape[0], device="cuda")[None, :]
    return scores, (col >= ks[:, None]) & (col < ke[:, None])


@pytest.mark.parametrize("shape", ["causal", "two-requests"])
def test_fp4_scores_match_the_decoded_values(shape):
    """Head, chunk or scale mix-ups in the 68-byte key and MXFP4 query layouts change the
    scores; nothing is scored outside a row's window."""
    rows, keys = 67, 3001
    query, weights, kv = _fp4_inputs(rows, keys, seed=21)
    ks, ke = _windows(rows, keys, shape)
    scores, window = _fp4_scores(query, weights, kv, ks, ke)
    ref = _fp4_reference_scores(query, weights, kv)
    # signed weights cancel: bound the error by the row's largest score
    tol = 1e-5 * ref.abs().amax(1, keepdim=True)
    assert bool(((scores.double() - ref).abs() <= tol)[window].all())
    assert bool(scores[~window].isnan().all())


@pytest.mark.parametrize("shape", ["causal", "two-requests"])
@pytest.mark.parametrize(
    "rows,keys", [(301, 40000), (64, 150001), (1536, 20011), (9, 2600)]
)
def test_fp4_selects_the_exact_topk(shape, rows, keys):
    """The positions of each row's 2048 largest scores, equal scores by lowest position,
    plus the row's output offset."""
    query, weights, kv = _fp4_inputs(rows, keys, seed=rows)
    ks, ke = _windows(rows, keys, shape)
    scores, window = _fp4_scores(query, weights, kv, ks, ke)
    want, ranked = _reference(scores, window, ks)
    want = torch.where(ranked[:, :TOPK] == float("-inf"), -1, want)
    offsets = (torch.arange(rows, dtype=torch.int32) * 5 + 11).cuda()
    out = _run_fp4(query, weights, kv, ks, ke, offsets)
    got = torch.where(out < 0, out, out - offsets[:, None])
    assert torch.equal(got.long().sort(dim=1).values, want.sort(dim=1).values)


@pytest.mark.parametrize("distinct_keys", [1, 4096])
def test_fp4_tied_scores_resolve_to_the_lowest_positions(distinct_keys):
    """Repeated keys put the k-th place inside a run of equal scores; one distinct key
    overflows every slab, so the select redoes the row."""
    rows, keys = 40, 65536
    query, weights, kv = _fp4_inputs(rows, keys, seed=23, distinct_keys=distinct_keys)
    ks, ke = _windows(rows, keys, "causal")
    scores, window = _fp4_scores(query, weights, kv, ks, ke)
    want, _ = _reference(scores, window, ks)
    out = _run_fp4(query, weights, kv, ks, ke)
    assert torch.equal(out.long().sort(dim=1).values, want.sort(dim=1).values)


@pytest.mark.parametrize("sigmas", [-60.0, 60.0])
def test_fp4_rows_a_bad_threshold_fails_are_repaired(sigmas):
    """A threshold far too high leaves too few candidates and one far too low too many:
    the row is redone and the answer does not change."""
    rows, keys = 70, 90011
    query, weights, kv = _fp4_inputs(rows, keys, seed=29)
    ks, ke = _windows(rows, keys, "two-requests")
    scores, window = _fp4_scores(query, weights, kv, ks, ke)
    want, _ = _reference(scores, window, ks)
    out = _run_fp4(query, weights, kv, ks, ke, sigmas=sigmas)
    assert torch.equal(out.long().sort(dim=1).values, want.sort(dim=1).values)

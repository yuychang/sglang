"""SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA on a DSpark draft: a graph's replay leaves out the
verify metadata only where the captured graph ran the FlyDSL kernel in every layer, and
what it leaves out that kernel never touches."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention import dspark_draft_attn_flydsl as F
from sglang.srt.environ import envs
from sglang.srt.layers.attention import triton_draft_hip
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

LAYERS, ROWS, MAX_BS = 3, 7, 4
UNREAD = ("kv_indptr", "mask_indptr", "offsets")


class _Untouchable:
    """Any use of it fails."""

    def __getattr__(self, name):
        raise AssertionError(f"the kernel's launcher read .{name}")


def _backend(switch=True):
    b = TritonAttnBackend.__new__(TritonAttnBackend)
    b.use_verify_shared_kv, b.use_verify_splitkv = False, True
    b.verify_splitkv_fwd = lambda *a, **kw: True
    b.sliding_window_size, b.device = 2047, torch.device("cpu")
    b._use_dflash_draft_verify = b.verify_reads_window_kv_only = True
    b.mla_dcp_window_verify = b._verify_mask = None
    b.window_lengths = {"full": 2047}
    for name in ("qo_indptr", "kv_indptr", "mask_indptr"):
        setattr(b, name, torch.full((MAX_BS + 1,), -1, dtype=torch.int32))
    b.offsets = torch.full((MAX_BS,), -1, dtype=torch.int32)

    def rails(plan, bs, lens, rows, *, with_offsets, graph):
        b.rails_filled += 1
        if with_offsets:
            b.offsets[:bs] = lens

    b.rails_filled, b._window_rails = 0, rails
    b.use_mla, b.topk, b.dcp_size = False, 1, 1
    runner = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        model_config=SimpleNamespace(num_attention_layers=LAYERS),
    )
    with (
        patch.object(F, "flydsl_import_error", return_value=None),
        envs.SGLANG_OPT_DSPARK_DRAFT_FLYDSL_ATTN.override(True),
        envs.SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA.override(switch),
    ):
        triton_draft_hip.init_draft_backend(b, runner)
    return b


def _forward(b, bs, taken, capturing):
    """A draft forward: layer ``i``'s attention runs the FlyDSL kernel where ``taken[i]``."""
    qo = torch.arange(bs + 1, dtype=torch.int32) * ROWS
    with patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=capturing
    ):
        for yes in taken:
            with patch.object(F, "verify_gqa_draft_fwd_flydsl", return_value=yes):
                assert b.verify_mla_draft_fwd(*[None] * 6, qo, None, None)


def _replay(b, bs):
    """The buffers a replay of ``bs`` requests writes."""
    names = ("qo_indptr", *UNREAD)
    for n in names:
        getattr(b, n).fill_(-1)
    b.rails_filled = 0
    spec = SimpleNamespace(num_tokens_per_req=ROWS, custom_mask=None)
    lens = torch.arange(100, 100 + bs)
    b._update_target_verify_buffers(None, bs, lens, spec, torch.arange(bs))
    assert b.rails_filled == 1, "the window rail is read at every step"
    return {n for n in names if (getattr(b, n) != -1).any()}


@pytest.fixture(autouse=True)
def _real_kernel_entry():
    # the wrapper binds the entry at init: route it through the module, where a test sets it
    entry = lambda *a, **kw: F.verify_gqa_draft_fwd_flydsl(*a, **kw)  # noqa: E731
    real = triton_draft_hip._init_dspark_draft_flydsl_attn

    def init(backend, graphs):
        with patch.object(F, "verify_gqa_draft_fwd_flydsl", entry):
            real(backend, graphs)

    with patch.object(triton_draft_hip, "_init_dspark_draft_flydsl_attn", init):
        yield


def test_a_graph_of_the_kernel_alone_skips_the_rest():
    b = _backend()
    _forward(b, 2, [True] * LAYERS, capturing=False)  # its warm-up decides nothing
    assert _replay(b, 2) == {"qo_indptr", *UNREAD}
    _forward(b, 2, [True] * LAYERS, capturing=True)
    assert _replay(b, 2) == set()
    assert _replay(b, 1) == {"qo_indptr", *UNREAD}, "one request has no graph yet"


@pytest.mark.parametrize(
    "taken",
    [[True, False, True], [True, True], [True] * (LAYERS + 1), []],
    ids=["a layer fell back", "a layer took another path", "captured twice", "none"],
)
def test_any_other_reader_keeps_every_launch(taken):
    b = _backend()
    _forward(b, 2, taken, capturing=True)
    assert _replay(b, 2) == {"qo_indptr", *UNREAD}


def test_the_switch_off_keeps_every_launch():
    b = _backend(switch=False)
    _forward(b, 2, [True] * LAYERS, capturing=True)
    assert b.rail_only_graphs_hip is None
    assert _replay(b, 2) == {"qo_indptr", *UNREAD}


def test_the_graph_reads_the_same_block_offsets():
    """The graph's own qo_indptr holds what every step would have written."""
    b = _backend()
    for bs in range(MAX_BS, 0, -1):
        _replay(b, bs)
        got = b.rail_only_graphs_hip.qo_indptr(
            num_requests=bs, num_tokens_per_req=ROWS, like=b.qo_indptr
        )
        assert got.dtype == b.qo_indptr.dtype and got.is_contiguous()
        assert torch.equal(got, b.qo_indptr[: bs + 1])


def test_the_kernel_touches_nothing_that_is_skipped():
    q = torch.zeros(ROWS, 12, 64, dtype=torch.bfloat16)
    kv = torch.zeros(ROWS, 2, 64, dtype=torch.bfloat16)
    pool = torch.zeros(64, 2, 64, dtype=torch.bfloat16)
    launched = {}
    with (
        patch.object(F, "_launch", side_effect=lambda **kw: launched.update(kw)),
        patch.object(F, "_workspace", return_value=(q.device, 0)),
        patch.object(F, "_reserve_partials"),
        patch.dict(F._PARTIALS, {(q.device, 0): (torch.zeros(1 << 22),) * 2}),
        patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
    ):
        ran = F.verify_gqa_draft_fwd_flydsl(
            q, kv, kv, q.clone(), pool, pool,
            torch.tensor([0, ROWS], dtype=torch.int32),
            torch.tensor([0, 9], dtype=torch.int32),
            torch.arange(9), None, True, _Untouchable(), ROWS, 1.0, 1.0,
            sliding_window_size=2047, window_kv_offsets=_Untouchable(), bf16_dot=True,
        )  # fmt: skip
    assert ran, "the kernel took the block"
    assert not any(isinstance(v, _Untouchable) for v in launched.values())


@pytest.mark.parametrize("switch", [False, True])
def test_a_kda_commit_reads_the_rows_its_verify_wrote(switch):
    """The commit's source rows, handed over instead of counted out in a launch a step, are
    the same numbers, already int32: no conversion is launched for them either."""
    from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as kda
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import _prepare_src_rows
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
    from sglang.srt.layers.attention.linear import utils

    pool, steps = 6, torch.tensor([2, 0, 5, 1])
    with patch.object(utils, "max_verify_batch_size", return_value=pool + 2):
        rows = utils.build_verify_intermediate_state_indices(pool, "cpu")
    backend = SimpleNamespace(
        verify_intermediate_state_indices=rows,
        state_pool=SimpleNamespace(
            get_speculative_mamba2_params_all_layers=lambda: None,
            verify_scratch_by_request_unit=False,
            replayssm_is_mamba2=False,
            replayssm_is_kda=True,
            replayssm_request_ring=False,
        ),
        accept_count=None,
    )
    owner = SimpleNamespace(linear_attn_backend=backend)
    slots = SimpleNamespace(working=torch.arange(4), track=None, request_units=None)
    with (
        envs.SGLANG_OPT_SPEC_SKIP_UNREAD_METADATA.override(switch),
        patch.object(kda, "commit_kda_replayssm_after_verify") as commit,
    ):
        hybrid.HybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
            owner, steps, None, None, None, state_slots=slots
        )
    given = commit.call_args.kwargs["src_indices_raw"]
    counted = _prepare_src_rows(None, steps)
    assert torch.equal(_prepare_src_rows(given, steps), counted)
    if switch:
        assert _prepare_src_rows(given, steps).data_ptr() == rows.data_ptr()
    else:
        assert given is None

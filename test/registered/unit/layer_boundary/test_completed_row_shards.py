"""An attention output a monokernel plugin already completed on this rank's row shard:
the FFN read takes those rows and runs no reduce-scatter. The plugin may run o_proj
alone, or the whole attention on this rank's rows of the input."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.layer_boundary.residual import attn_bank_hip
from sglang.srt.models.kimi_k3_amd import moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

WORLD, RANK, HIDDEN, TOKENS = 4, 1, 3, 10


class _Group:
    world_size, rank_in_group = WORLD, RANK

    def __init__(self):
        self.reduced = 0

    def reduce_scatter_tensor(self, out, rows):
        self.reduced += 1
        out.copy_(rows[RANK * out.shape[0] :][: out.shape[0]])

    def all_gather_into_tensor(self, out, rows):
        out.copy_(rows.repeat(WORLD, 1))


class _Bank:
    def require(self):
        return self

    def forward(self, head, residual, proj, score_norm, norm, rows):
        assert rows == slice(3, 6)
        return head * 2, head


@pytest.fixture
def layer(monkeypatch):
    group = _Group()
    monkeypatch.setattr(
        attn_bank_hip, "get_parallel", lambda: SimpleNamespace(attn_tp_group=group)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    core = torch.arange(TOKENS * 2, dtype=torch.float32).view(TOKENS, 2)
    made = SimpleNamespace(
        group=group,
        self_attn=SimpleNamespace(forward_pre_o_proj=lambda **inputs: core),
        _row_shards=lambda tokens: True,
        _mono_rows=SimpleNamespace(
            takes=lambda tokens: tokens == TOKENS,
            o_proj=lambda heads: heads[3:6].sum(1, keepdim=True).expand(3, HIDDEN),
        ),
    )
    made.state = SimpleNamespace(
        bank=_Bank(),
        ffn_score_proj=None,
        ffn_score_norm=None,
        ffn_row_shard=attn_bank_hip.RowShardRead(
            takes=lambda tokens: True,
            completed_rows=lambda: made.__dict__.pop("_completed_rows", None),
        ),
    )
    return made


def _read(layer, output):
    return attn_bank_hip.reduce_scatter_rows_and_read_ffn_input(
        layer.state, output, None, None, None
    )


def test_the_read_takes_the_completed_rows_once(layer):
    output = moe.attend_completing_rows(layer, torch.zeros(TOKENS, HIDDEN))
    assert output.shape == (TOKENS, HIDDEN) and output.isnan().all()
    normed, written = _read(layer, output)
    want = torch.tensor([13.0, 17.0, 21.0])[:, None].expand(3, HIDDEN)
    assert torch.equal(written, want) and torch.equal(normed[3:6], want * 2)
    assert layer.group.reduced == 0
    _read(layer, torch.ones(TOKENS, HIDDEN))
    assert layer.group.reduced == 1


def test_rows_no_read_took_are_an_error(layer):
    moe.attend_completing_rows(layer, torch.zeros(TOKENS, HIDDEN))
    with pytest.raises(AssertionError, match="no FFN read"):
        moe.attend_completing_rows(layer, torch.zeros(TOKENS, HIDDEN))


def test_other_batches_keep_the_attention(layer, monkeypatch):
    ask = lambda tokens: moe.attend_completing_rows(layer, torch.zeros(tokens, HIDDEN))  # noqa: E731
    assert ask(TOKENS + 1) is None
    layer._row_shards = lambda tokens: False
    assert ask(TOKENS) is None
    layer._row_shards = lambda tokens: True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ask(TOKENS) is None
    monkeypatch.undo()
    del layer._mono_rows
    assert ask(TOKENS) is None


@pytest.fixture
def on_rows(layer, monkeypatch):
    """The layer with a plugin that runs the whole attention: it doubles its rows."""
    monkeypatch.setattr(moe, "row_shard", attn_bank_hip.row_shard, raising=False)
    gather = attn_bank_hip.gather_row_shards
    monkeypatch.setattr(moe, "gather_row_shards", gather, raising=False)
    parallel = SimpleNamespace(attn_tp_size=WORLD, attn_tp_rank=RANK)
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    monkeypatch.setenv("SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM", "1")
    layer.bank = SimpleNamespace(block_residual=torch.zeros(TOKENS, 1))
    layer.keep = partial(moe._keep_attn_rows, layer)
    layer._mono_rows = SimpleNamespace(
        takes=lambda tokens: tokens == TOKENS,
        takes_batch=lambda batch: batch == "prefill",
        attend=lambda rows, tokens, batch: rows * 2,
    )
    return layer


ROWS = torch.arange(9, dtype=torch.float32).view(3, HIDDEN)


def test_an_attention_on_row_shards_needs_no_gather(on_rows):
    given = attn_bank_hip.gather_stream_read(on_rows.bank, ROWS, on_rows.keep)
    assert given.shape == (TOKENS, HIDDEN) and given.isnan().all()
    _, output = moe.attend_on_rows(on_rows, given, "prefill")
    assert output.shape == (TOKENS, HIDDEN) and output.isnan().all()
    normed, written = _read(on_rows, output)
    assert torch.equal(written, ROWS * 2) and torch.equal(normed[3:6], ROWS * 4)
    assert on_rows.group.reduced == 0


def test_a_batch_the_plugin_declines_is_gathered_late(on_rows):
    given = attn_bank_hip.gather_stream_read(on_rows.bank, ROWS, on_rows.keep)
    every, output = moe.attend_on_rows(on_rows, given, "other")
    assert output is None and torch.equal(every, ROWS.repeat(WORLD, 1)[:TOKENS])
    assert "_attn_rows" not in on_rows.__dict__
    assert moe.attend_completing_rows(on_rows, every) is None


def test_a_stream_on_every_row_is_cut_to_this_ranks(on_rows):
    every = torch.arange(TOKENS * HIDDEN, dtype=torch.float32).view(TOKENS, HIDDEN)
    assert attn_bank_hip.gather_stream_read(on_rows.bank, every, on_rows.keep) is every
    _, output = moe.attend_on_rows(on_rows, every, "prefill")
    assert torch.equal(_read(on_rows, output)[1], every[3:6] * 2)


def test_a_plugin_for_o_proj_alone_leaves_the_gather(on_rows):
    del on_rows._mono_rows.attend
    given = attn_bank_hip.gather_stream_read(on_rows.bank, ROWS, on_rows.keep)
    assert torch.equal(given, ROWS.repeat(WORLD, 1)[:TOKENS])
    every, output = moe.attend_on_rows(on_rows, given, "prefill")
    assert every is given and output is None


if __name__ == "__main__":
    pytest.main([__file__])

"""An attention output a monokernel plugin already completed on this rank's row shard:
the FFN read takes those rows and runs no reduce-scatter."""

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


if __name__ == "__main__":
    pytest.main([__file__])

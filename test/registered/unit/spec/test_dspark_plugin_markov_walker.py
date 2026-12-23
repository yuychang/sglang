"""The folded draft sampler hands a monokernel plugin's walker the whole Markov block."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.dspark_components import dspark_draft_sampler as sampler_mod
from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GAMMA, MAX_BS, WIDTH, HIDDEN = 7, 4, 16, 8


class _Walker:
    vocab, gamma = WIDTH, GAMMA
    weight_error = "tiled copy"

    def __init__(self):
        self.calls = []

    def supports(self, bs):
        return bs <= 2

    def walk(self, **kwargs):
        self.calls.append(kwargs)
        bs = kwargs["base_logits"].shape[0]
        kwargs["tokens_out"].copy_(torch.arange(bs * GAMMA))
        return kwargs["tokens_out"].view(bs, GAMMA)


def _build(walker):
    asked = []

    def factory(**setup):
        asked.append(setup)
        return walker

    head = SimpleNamespace(
        step_logits_dtype=lambda dtype: dtype, _derived_weight_cache_error=None
    )
    model = SimpleNamespace(
        markov_head=head,
        confidence_head=None,
        sample_from_anchor=True,
        lm_head=SimpleNamespace(num_embeddings_per_partition=WIDTH),
        compute_base_logits=lambda hidden: (
            torch.zeros(hidden.shape[0], WIDTH, dtype=torch.bfloat16),
            hidden,
        ),
        _mono_markov_walker=factory,
    )
    sampler = sampler_mod.maybe_build_draft_sampler(
        draft_model=model,
        gamma=GAMMA,
        max_bs=MAX_BS,
        device="cpu",
        tp_rank=0,
        noise=DraftNoise(key=1, offset=torch.zeros(1, dtype=torch.int64)),
        greedy_draft=False,
        tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
        sampling_params_table=None,
        sharded_accept=True,
    )
    return sampler, asked


class TestPluginMarkovWalker(unittest.TestCase):
    def _block(self, sampler, bs):
        hidden = torch.zeros(bs * GAMMA, HIDDEN)
        anchor = torch.arange(bs * GAMMA).view(bs, GAMMA)[:, 0]
        return sampler._markov_block(hidden, hidden.view(bs, GAMMA, -1), anchor, bs)

    def test_the_walker_gets_the_block_and_keeps_the_shards_step_logits(self):
        walker = _Walker()
        sampler, asked = _build(walker)
        self.assertEqual(
            {k: asked[0][k] for k in ("gamma", "max_bs", "sharded_accept", "estimator")},
            dict(gamma=GAMMA, max_bs=MAX_BS, sharded_accept=True, estimator=False),
        )
        self.assertEqual(sampler.step_logits.shape, (MAX_BS, GAMMA, WIDTH))
        self.assertEqual(sampler.markov_head._derived_weight_cache_error, "tiled copy")
        tokens, _ = self._block(sampler, 2)
        (call,) = walker.calls
        self.assertEqual(call["base_logits"].shape, (2, GAMMA, WIDTH))
        self.assertEqual(call["corrected_out"].data_ptr(), sampler.step_logits.data_ptr())
        self.assertEqual(call["tokens_out"].data_ptr(), sampler.out.data_ptr())
        self.assertEqual(tokens.tolist(), torch.arange(14).view(2, GAMMA).tolist())

    def test_a_batch_or_a_setup_it_does_not_take_runs_the_stock_steps(self):
        for walker, bs in ((_Walker(), 3), (None, 1)):
            sampler, _ = _build(walker)
            stock = torch.ones(bs, GAMMA, dtype=torch.int64)
            with (
                mock.patch.object(
                    sampler_mod, "draft_markov_block", return_value=(stock, None)
                ) as steps,
                mock.patch("torch.cuda.is_current_stream_capturing", lambda: False),
            ):
                tokens, _ = self._block(sampler, bs)
            steps.assert_called_once()
            self.assertIs(tokens, stock)
            self.assertFalse(walker and walker.calls)


if __name__ == "__main__":
    unittest.main()

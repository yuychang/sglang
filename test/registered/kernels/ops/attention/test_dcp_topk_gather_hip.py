"""DCP8 top-2048 with the exchange inside the launch: bitwise equal, on every rank, to the
all-gather, dcp_global_slots_hip and localize-compact it replaces, eagerly and under
CUDA-graph replay."""

import multiprocessing
import socket
import time
import unittest
from typing import Optional

import torch
import torch.distributed as dist

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 8
PAGE = 64
SPAN = PAGE * WORLD_SIZE
# logits past a row's local length are undefined in production; this beats every real score
_GARBAGE = 1e30


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


class _Group:
    """What init_dcp_ll_comm_hip reads of a GroupCoordinator."""

    def __init__(self, rank: int):
        self.world_size = WORLD_SIZE
        self.cpu_group = dist.group.WORLD
        self.rank_in_group = rank

    def destroy(self) -> None:
        pass


def _batches(gen: torch.Generator) -> list[tuple[list[int], str, Optional[bool]]]:
    """(global row lengths, score kind, whether rows pull the full rows: None for either)."""
    topk, reg = 2048, 16 * 1024
    edges = [0, 1, 1000, topk, topk + 1, 8 * topk, 8 * topk + 1, 8 * reg, 8 * 17500]
    random_lens = torch.randint(0, 300_000, (48,), generator=gen).tolist()
    long_lens = [8 * topk + 1, 8 * reg, 8 * 17500, 8 * 40000]
    return [
        # interleaved positions spread the winners over the ranks: the cut-ahead keys decide
        (edges, "distinct", False),  # one block per row
        (edges + [8 * 40000, 8 * 9 * reg], "distinct", False),  # chunks + merge
        (random_lens, "ties", True),  # threshold ties are cut in thread order
        # one rank holds every winner, so its withheld keys reach the threshold
        (long_lens, "skewed", True),
        (
            [3000 + 37 * i for i in range(128)],
            "distinct",
            None,
        ),  # every block the buffer holds
    ]


def _scores(n: int, kind: str, gen: torch.Generator) -> torch.Tensor:
    if kind == "ties":
        return torch.randint(-40, 40, (n,), generator=gen).float() * 2**-3
    s = (torch.randperm(n, generator=gen).float() - n / 2) * 2**-8
    if kind == "skewed":
        s[::WORLD_SIZE] += n
    return s


def _rank_logits(scores, lens, rank: int, device) -> torch.Tensor:
    from sglang.srt.layers.dcp.layout import get_dcp_lens

    local = get_dcp_lens(lens, WORLD_SIZE, rank)
    logits = torch.full((len(scores), int(local.max()) + 64), _GARBAGE)
    for i, s in enumerate(scores):
        shard = s[rank::WORLD_SIZE]
        logits[i, : shard.numel()] = shard
    return logits.to(device), local.to(device)


def _reference(all_logits, lens, table, rank: int):
    """The unfused path on one device: every rank's local candidates, concatenated as the
    all-gather returns them, this rank's global slots, then localize-compact."""
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_global_slots_hip,
        dcp_local_candidates_hip,
    )

    gathered, own_positions = [], None
    for r, (logits, local) in enumerate(all_logits):
        scores, positions = dcp_local_candidates_hip(logits, local, WORLD_SIZE, r)
        gathered.append(scores)
        if r == rank:
            own_positions = positions
    rows = lens.shape[0]
    slots = torch.empty((rows, TOPK), dtype=torch.int32, device=lens.device)
    dcp_global_slots_hip(
        torch.cat(gathered), own_positions, lens, table, slots, SPAN, WORLD_SIZE, rank
    )
    own = slots >= 0
    # own slots keep their order and move to the front
    order = torch.argsort((~own).to(torch.int8), dim=1, stable=True)
    compact = torch.gather(slots, 1, order)
    compact = torch.where(compact >= 0, compact // WORLD_SIZE, -1)
    return compact, own.sum(dim=1).to(torch.int32)


def _fused(logits, local, lens, table, rank: int, comm):
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_local_candidates_hip,
        dcp_topk_gather_hip,
    )

    rows = lens.shape[0]
    scores, positions = dcp_local_candidates_hip(logits, local, WORLD_SIZE, rank)
    out = torch.empty((rows, TOPK), dtype=torch.int32, device=lens.device)
    out_len = torch.empty(rows, dtype=torch.int32, device=lens.device)
    dcp_topk_gather_hip(scores, positions, lens, table, out, out_len, SPAN, comm)
    return out, out_len


def _run(rank: int, port: int) -> None:
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        GATHER_MAX_ROWS,
        TOPK,
        supports_dcp_topk_gather_hip,
    )
    from sglang.srt.layers.attention.dsa.dcp_a2a_comm_hip import (
        destroy_all_dcp_ll_comms_hip,
        init_dcp_ll_comm_hip,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    group = _Group(rank)
    try:
        comm = init_dcp_ll_comm_hip(group, device)
        assert comm is not None
        for rows in (0, comm.topk_max_rows + 1):
            assert not supports_dcp_topk_gather_hip(
                rows, TOPK, WORLD_SIZE, comm, device
            )
        # every rank draws the same data
        gen = torch.Generator().manual_seed(7)
        for lengths, kind, full_rows in _batches(gen):
            rows = len(lengths)
            # the kernel serves up to comm.topk_max_rows; dispatch stops at GATHER_MAX_ROWS
            assert rows <= comm.topk_max_rows
            assert supports_dcp_topk_gather_hip(
                rows, TOPK, WORLD_SIZE, comm, device
            ) == (rows <= GATHER_MAX_ROWS)
            lens = torch.tensor(lengths, dtype=torch.int32)
            pages = -(-max(lengths) // SPAN)
            table = (
                torch.randperm(rows * pages, generator=gen)
                .view(rows, pages)
                .to(torch.int32)
                .to(device)
            )
            cases = []
            for _ in range(2):
                scores = [_scores(n, kind, gen) for n in lengths]
                all_logits = [
                    _rank_logits(scores, lens, r, device) for r in range(WORLD_SIZE)
                ]
                expected = _reference(all_logits, lens.to(device), table, rank)
                cases.append((all_logits[rank], expected))
            lens = lens.to(device)

            # consecutive launches alternate the two halves of the IPC buffer
            pulled_before = int(comm.topk_state[-1])
            for (logits, local), (want, want_len) in cases + cases[:1]:
                out, out_len = _fused(logits, local, lens, table, rank, comm)
                torch.cuda.synchronize()
                assert torch.equal(out_len, want_len), f"rank {rank} rows {rows}"
                assert torch.equal(out, want), f"rank {rank} rows {rows}"
            pulled = int(comm.topk_state[-1]) - pulled_before
            if full_rows is not None:
                assert (pulled > 0) == full_rows, (
                    f"rank {rank} {kind}: {pulled} full rows"
                )

            (logits, local), _ = cases[0]
            static_logits = torch.zeros_like(logits)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out, out_len = _fused(static_logits, local, lens, table, rank, comm)
            for (logits, _), (want, want_len) in cases + cases:
                static_logits.copy_(logits)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_len, want_len), f"rank {rank} rows {rows} graph"
                assert torch.equal(out, want), f"rank {rank} rows {rows} graph"
            dist.barrier()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


class TestDcpTopkGatherHip(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_matches_all_gather_global_slots_and_localize(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run, args=(rank, port))
            for rank in range(WORLD_SIZE)
        ]
        for process in processes:
            process.start()
        deadline = time.monotonic() + 900
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        if any(process.is_alive() for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.fail("dcp_topk_gather_hip test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")


if __name__ == "__main__":
    unittest.main()

"""DCP8 top-2048 on eight gfx950 GPUs: local step + AITER AG + global select + localize versus
the one launch. Compute-only excludes AG and is not the dispatch baseline.

    python test/manual/kernels/bench_dcp_topk_gather_hip.py [--rows 8,16,32] [--context 43520]
        [--score-step 0.000244]

--score-step rounds the scores to multiples of it, so threshold ties send rows to full-row pulls.

Cold L2: every layer reads a 1 GiB buffer before its work, and a flush-only graph is
subtracted, so small batches are not measured hot. A flush that writes would leave the caches
full of dirty lines, whose write-back the next kernel pays for. Results do not depend on it.
"""

import argparse
import socket
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

WORLD_SIZE = 8
PAGE = 64
SPAN = PAGE * WORLD_SIZE
LAYERS = 24
REPLAYS = 300
FLUSH_BYTES = 1 << 30


class _Group:
    def __init__(self, rank: int):
        self.world_size = WORLD_SIZE
        self.cpu_group = dist.group.WORLD
        self.rank_in_group = rank

    def destroy(self) -> None:
        pass


def _layer(rows: int, context: int, layer: int, score_step: float, device, rank: int):
    """One layer from one seed: global lengths, this rank's logits and lengths, and every
    rank's local candidate scores as the all-gather returns them."""
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import dcp_local_candidates_hip
    from sglang.srt.layers.dcp.layout import get_dcp_lens

    gen = torch.Generator(device=device).manual_seed(1000 * rows + layer)
    lens = torch.full((rows,), context, dtype=torch.int32, device=device)
    gathered, own = [], None
    for r in range(WORLD_SIZE):
        local = get_dcp_lens(lens, WORLD_SIZE, r)
        logits = torch.randn(
            rows, int(local.max()) + 64, generator=gen, device=device
        ).float()
        if score_step > 0:
            logits = torch.round(logits / score_step) * score_step
        gathered.append(dcp_local_candidates_hip(logits, local, WORLD_SIZE, r)[0])
        if r == rank:
            own = (logits, local.to(torch.int32))
    return lens, own, torch.cat(gathered)


def _time(graph, replays: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / replays / LAYERS * 1e6


def _run(
    rank: int,
    port: int,
    row_counts: list[int],
    context: int,
    replays: int,
    score_step: float,
) -> None:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_global_slots_hip,
        dcp_local_candidates_hip,
    )
    from sglang.kernels.ops.communication.dcp_topk_gather_hip import dcp_topk_gather_hip
    from sglang.srt.distributed.parallel_state import _aiter_capture_registered
    from sglang.srt.layers.attention.dsa.dcp_a2a_comm_hip import (
        destroy_all_dcp_ll_comms_hip,
        init_dcp_ll_comm_hip,
    )
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
        _localize_compact_kernel,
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
        # The top-k signal communicator's input pool is too small to stage the score rows.
        ag = CustomAllreduce(group.cpu_group, device, max_size=64 << 20)
        assert not ag.disabled
        flush = torch.zeros(FLUSH_BYTES // 4, dtype=torch.float32, device=device)
        for rows in row_counts:
            table = torch.arange(
                rows * (-(-context // SPAN)), dtype=torch.int32, device=device
            ).view(rows, -1)
            layers = [
                _layer(rows, context, i, score_step, device, rank)
                for i in range(LAYERS)
            ]
            lens = layers[0][0]

            assert ag.should_custom_ag(layers[0][2][:rows])

            def unfused(*, exchange=False, cold=False):
                for _, (logits, local), g in layers:
                    if cold:
                        flush.sum()
                    scores, positions = dcp_local_candidates_hip(
                        logits, local, WORLD_SIZE, rank
                    )
                    if exchange:
                        if (
                            torch.cuda.is_current_stream_capturing()
                            and _aiter_capture_registered(ag)
                        ):
                            g = ag.all_gather_reg(scores, dim=0)
                        else:
                            g = ag.all_gather_unreg(scores, dim=0)
                    slots = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
                    dcp_global_slots_hip(
                        g, positions, lens, table, slots, SPAN, WORLD_SIZE, rank
                    )
                    out = torch.empty_like(slots)
                    out_len = torch.empty(rows, dtype=torch.int32, device=device)
                    _localize_compact_kernel[(rows,)](
                        slots,
                        slots.stride(0),
                        out,
                        out.stride(0),
                        out_len,
                        WORLD_SIZE,
                        rank,
                        TOPK=TOPK,
                    )
                return out, out_len

            def fused(*, cold=False):
                for _, (logits, local), _ in layers:
                    if cold:
                        flush.sum()
                    out = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
                    out_len = torch.empty(rows, dtype=torch.int32, device=device)
                    dcp_topk_gather_hip(
                        logits, local, lens, table, out, out_len, SPAN, comm
                    )
                return out, out_len

            flush_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(flush_graph):
                for _ in layers:
                    flush.sum()
            _time(flush_graph, 20)

            times = []
            for name, body in (
                ("compute", lambda: unfused(cold=True)),
                ("current", lambda: unfused(exchange=True, cold=True)),
                ("fused", lambda: fused(cold=True)),
            ):
                body()
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                capture = ag.capture() if name == "current" else nullcontext()
                with capture, torch.cuda.graph(graph):
                    result = body()
                _time(graph, 20)
                if name == "compute":
                    expected = result
                else:
                    matches = [None] * WORLD_SIZE
                    dist.all_gather_object(
                        matches,
                        all(torch.equal(x, y) for x, y in zip(expected, result)),
                    )
                    assert all(matches), (name, rows, matches)
                pulled_before = int(comm.topk_state[-1])
                cold_times = [_time(graph, replays) for _ in range(3)]
                flush_times = [_time(flush_graph, replays) for _ in range(3)]
                times.append([c - f for c, f in zip(cold_times, flush_times)])
                full_rows = int(comm.topk_state[-1]) - pulled_before
            launches = 3 * replays * LAYERS * rows
            timings = [None] * WORLD_SIZE
            dist.all_gather_object(timings, times)
            if rank == 0:
                # Choose the repetition whose slowest rank finishes first.
                cells = []
                for path in range(len(times)):
                    trials = list(zip(*(t[path] for t in timings)))
                    best = min(trials, key=max)
                    cells.append(f"{best[0]:9.2f} /{max(best):7.2f}")
                print(
                    f"{rows:5d} {' '.join(cells)} {full_rows / launches:14.2%}",
                    flush=True,
                )
        ag.close()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="6,12,18,30,42,64,84,96,128,129,288,384")
    parser.add_argument("--context", type=int, default=43520)
    parser.add_argument("--replays", type=int, default=REPLAYS)
    parser.add_argument("--score-step", type=float, default=0.0)
    args = parser.parse_args()
    row_counts = [int(r) for r in args.rows.split(",")]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    print(
        f"context {args.context}, score step {args.score_step},"
        " us per layer (rank 0 / worst rank)"
    )
    print(
        f"{'rows':>5} {'no exchange':>18} {'with AITER AG':>18} {'one launch':>18}"
        f" {'full-row pulls':>15}"
    )
    torch.multiprocessing.spawn(
        _run,
        args=(port, row_counts, args.context, args.replays, args.score_step),
        nprocs=WORLD_SIZE,
    )


if __name__ == "__main__":
    main()

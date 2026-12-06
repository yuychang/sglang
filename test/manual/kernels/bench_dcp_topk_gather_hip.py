"""DCP8 top-2048 exchange on eight gfx950 GPUs: dcp_topk_gather_hip against the
dcp_global_slots_hip + localize-compact it replaces (the all-gather between them is not
timed here; take it from a served trace).

    python test/manual/kernels/bench_dcp_topk_gather_hip.py [--rows 8,16,32] [--context 43520]

Each rank replays one CUDA graph of LAYERS launches over LAYERS different inputs, so a
launch never finds its own scores in L2; the ranks replay in lockstep.
"""

import argparse
import multiprocessing
import socket
import time

import torch
import torch.distributed as dist

WORLD_SIZE = 8
PAGE = 64
SPAN = PAGE * WORLD_SIZE
LAYERS = 24
REPLAYS = 300


class _Group:
    def __init__(self, rank: int):
        self.world_size = WORLD_SIZE
        self.cpu_group = dist.group.WORLD
        self.rank_in_group = rank

    def destroy(self) -> None:
        pass


def _candidates(rows: int, context: int, layer: int, device):
    """Every rank's local candidates of one layer, built on this device from one seed."""
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import dcp_local_candidates_hip
    from sglang.srt.layers.dcp.layout import get_dcp_lens

    gen = torch.Generator(device=device).manual_seed(1000 * rows + layer)
    lens = torch.full((rows,), context, dtype=torch.int32, device=device)
    out = []
    for rank in range(WORLD_SIZE):
        local = get_dcp_lens(lens, WORLD_SIZE, rank)
        logits = torch.randn(
            rows, int(local.max()) + 64, generator=gen, device=device
        ).float()
        out.append(dcp_local_candidates_hip(logits, local, WORLD_SIZE, rank))
    return lens, out


def _time(graph, replays: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / replays / LAYERS * 1e6


def _run(rank: int, port: int, row_counts: list[int], context: int, queue) -> None:
    from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
        TOPK,
        dcp_global_slots_hip,
        dcp_topk_gather_hip,
    )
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
        for rows in row_counts:
            table = torch.arange(
                rows * (-(-context // SPAN)), dtype=torch.int32, device=device
            ).view(rows, -1)
            layers = [_candidates(rows, context, i, device) for i in range(LAYERS)]
            lens = layers[0][0]
            gathered = [torch.cat([s for s, _ in cand]) for _, cand in layers]
            own = [cand[rank] for _, cand in layers]

            def unfused():
                for g, (_, positions) in zip(gathered, own):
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

            def fused():
                for scores, positions in own:
                    out = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
                    out_len = torch.empty(rows, dtype=torch.int32, device=device)
                    dcp_topk_gather_hip(
                        scores, positions, lens, table, out, out_len, SPAN, comm
                    )

            times = {}
            for name, body in (("unfused", unfused), ("fused", fused)):
                body()
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    body()
                _time(graph, 20)
                pulled_before = int(comm.topk_state[2])
                times[name] = min(_time(graph, REPLAYS) for _ in range(3))
                full_rows = int(comm.topk_state[2]) - pulled_before
            launches = 3 * REPLAYS * LAYERS * rows
            queue.put((rank, rows, times["unfused"], times["fused"], full_rows / launches))
            dist.barrier()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="6,12,18,30,42,64,84,96,128")
    parser.add_argument("--context", type=int, default=43520)
    args = parser.parse_args()
    row_counts = [int(r) for r in args.rows.split(",")]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_run, args=(rank, port, row_counts, args.context, queue))
        for rank in range(WORLD_SIZE)
    ]
    for process in processes:
        process.start()
    results = [queue.get(timeout=1800) for _ in range(WORLD_SIZE * len(row_counts))]
    for process in processes:
        process.join(60)
    print(f"context {args.context}, us a launch (rank 0 / worst rank)")
    print(
        f"{'rows':>5} {'global+localize':>18} {'gather (one launch)':>22}"
        f" {'full-row pulls':>15}"
    )
    for rows in row_counts:
        mine = [r for r in results if r[1] == rows]
        r0 = next(r for r in mine if r[0] == 0)
        print(
            f"{rows:>5} {r0[2]:>9.1f} /{max(r[2] for r in mine):>6.1f}"
            f" {r0[3]:>13.1f} /{max(r[3] for r in mine):>6.1f}"
            f" {r0[4]:>14.1%}"
        )


if __name__ == "__main__":
    main()

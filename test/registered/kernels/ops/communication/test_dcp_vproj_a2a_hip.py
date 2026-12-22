"""DCP8 V projection, exchange, LSE combine and gate in one launch: the raw bytes of the separate
launches it replaces, eagerly and under CUDA-graph replay."""

import multiprocessing
import socket
import time
import unittest

import torch
import torch.distributed as dist

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 8
HEADS = 96
# launches back to back: consecutive ones alternate the halves of the inbox, and a rank may run one ahead
LAYERS = 8
# both orders of operations (the K-split projection ends at 24 rows), partial tiles and the row limit
ROWS = (1, 8, 17, 24, 25, 66, 96)
FRONT_DIM, GATE_START = 3808, 2272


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


def _fill(partials, lses, gates, rank: int, gen: torch.Generator) -> None:
    """New inputs in place: ranks without keys (LSE -inf, partial NaN), +inf and NaN LSE, a row no rank has."""
    for i, (x, lse, gate) in enumerate(zip(partials, lses, gates)):
        rows = x.shape[0]
        for t, scale in ((x, 1.0), (lse, 6.0 if i % 2 else 0.5), (gate, 3.0)):
            t.copy_(torch.randn(t.shape, generator=gen, device=t.device) * scale)
        absent = torch.rand(lse.shape, generator=gen, device=lse.device) < 0.3
        absent[i % rows] = True
        lse[absent] = float("-inf")
        x[absent] = float("nan")
        lse[(i + 1) % rows, rank] = float("inf")
        lse[(i + 2) % rows, (rank + 5) % HEADS] = float("nan")


def _separate(x, lse, weight, tiled, gate, comm):
    from sglang.kernels.ops.communication.dcp_a2a_hip import dcp_a2a_lse_reduce_hip
    from sglang.kernels.ops.gemm.dsa_bmm96_hip import can_use_bmm96, dsa_bmm96_wvc

    projected = x.new_empty(x.shape[0], HEADS, 128)
    if can_use_bmm96(x, tiled, k_dim=512):
        dsa_bmm96_wvc(x, tiled, projected)
    else:
        torch.bmm(x.transpose(0, 1), weight, out=projected.transpose(0, 1))
    return dcp_a2a_lse_reduce_hip(
        projected, lse, comm, is_lse_base_on_e=True, output_gate=gate
    )


def _run(rank: int, port: int) -> None:
    from sglang.kernels.ops.communication.dcp_vproj_a2a_hip import (
        MAX_ROWS,
        can_use_dcp_vproj_a2a,
        dcp_vproj_a2a_hip,
    )
    from sglang.kernels.ops.gemm.dsa_bmm96_hip import tile_bmm96_weight
    from sglang.srt.environ import envs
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

    def assert_same(got, want, what: str) -> None:
        for i, (a, b) in enumerate(zip(got, want)):
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), (
                f"rank {rank} launch {i} {what}"
            )

    try:
        with envs.SGLANG_ROCM_DCP_FUSED_TAIL.override(True):
            comm = init_dcp_ll_comm_hip(group, device)
        assert comm is not None and comm.vproj is not None
        gen = torch.Generator(device=device).manual_seed(100 + rank)
        weights = [
            (torch.randn(HEADS, 512, 128, generator=gen, device=device) / 16).bfloat16()
            for _ in range(LAYERS)
        ]
        tiled = [tile_bmm96_weight(w) for w in weights]
        too_many = torch.empty(
            MAX_ROWS + 1, HEADS, 512, dtype=torch.bfloat16, device=device
        )
        assert not can_use_dcp_vproj_a2a(too_many, too_many[..., 0].float(), tiled[0])
        for rows in ROWS:
            partials = [
                torch.empty(rows, HEADS, 512, dtype=torch.bfloat16, device=device)
                for _ in range(LAYERS)
            ]
            lses = [torch.empty(rows, HEADS, device=device) for _ in range(LAYERS)]
            fronts = [
                torch.empty(rows, FRONT_DIM, dtype=torch.bfloat16, device=device)
                for _ in range(LAYERS)
            ]
            gates = [front[:, GATE_START:] for front in fronts]

            def separate(gated: bool = True) -> list[torch.Tensor]:
                return [
                    _separate(x, lse, w, t, g if gated else None, comm)
                    for x, lse, w, t, g in zip(partials, lses, weights, tiled, gates)
                ]

            def fused(gated: bool = True) -> list[torch.Tensor]:
                return [
                    dcp_vproj_a2a_hip(
                        x, lse, t, comm, comm.vproj, output_gate=g if gated else None
                    )
                    for x, lse, t, g in zip(partials, lses, tiled, gates)
                ]

            _fill(partials, lses, gates, rank, gen)
            assert can_use_dcp_vproj_a2a(partials[0], lses[0], tiled[0])
            for gated in (True, False):
                assert_same(
                    fused(gated), separate(gated), f"rows {rows} gated {gated}"
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = fused()
            for _ in range(3):
                _fill(partials, lses, gates, rank, gen)
                want = separate()
                graph.replay()
                torch.cuda.synchronize()
                assert_same(replayed, want, f"rows {rows} graph")
            dist.barrier()
    finally:
        destroy_all_dcp_ll_comms_hip(group)
        dist.destroy_process_group()


class TestDcpVprojA2aHip(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_matches_the_separate_launches(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run, args=(rank, port))
            for rank in range(WORLD_SIZE)
        ]
        for process in processes:
            process.start()
        deadline = time.monotonic() + 600
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        if any(process.is_alive() for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.fail("dcp_vproj_a2a_hip test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")


if __name__ == "__main__":
    unittest.main()

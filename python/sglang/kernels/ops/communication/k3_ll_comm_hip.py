"""The communicator of Kimi-K3's TP8 LL collectives on gfx950 (csrc/kimi_k3/comm/ll_hip.cuh):
the attention-residual read's stream gather (attention/k3_attn_res_read_hip).

Its scratch is used for nothing else: one region and one row of flags per
collective. By default it is the meta buffer tail of a dedicated aiter
CustomAllreduce; a caller may bring other memory (LLComm).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

WORLD_SIZE: int = 8
# The largest graphed target verify (64 requests x 6 rows); must match kMaxRows.
MAX_ROWS: int = 384
# 2 epochs x world x rows x lines-per-row x 16 B (8 payload bytes a line); the kernel
# hardcodes the line count of the gather read's H / 8 bf16 slice
_GATHER_LINES_PER_ROW = 2 * 7168 // WORLD_SIZE // 8
SCRATCH_BYTES: int = 2 * WORLD_SIZE * MAX_ROWS * _GATHER_LINES_PER_ROW * 16


class LLComm(NamedTuple):
    # [WORLD_SIZE] int64 on the CPU: every rank's SCRATCH_BYTES as this process maps
    # them, uncached device memory that was zero when epochs was
    scratch: torch.Tensor
    rank: int
    # [MAX_ROWS] int32, zero at first: the rank-local flags of the gather rows
    epochs: torch.Tensor
    # what keeps the scratch mapped
    owner: object


@cache_once
def _aiter_scratch() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "kimi_k3_aiter_scratch",
        cuda_files=["kimi_k3/comm/aiter_scratch_hip.cuh"],
        cuda_wrappers=[("addresses", "k3_ll::AiterScratch::run")],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def create_ll_comm(cpu_group, device: torch.device) -> Optional[LLComm]:
    """Collective over ``cpu_group`` (a non-NCCL group): every rank calls it,
    outside graph capture."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    # aiter sizes the meta buffer as Signal + 2 * max_size.
    comm = CustomAllreduce(cpu_group, device, max_size=(SCRATCH_BYTES + 1) // 2)
    if comm.disabled or comm.world_size != WORLD_SIZE:
        return None
    # the model loader builds with the GPU as default device
    scratch = torch.empty(WORLD_SIZE, dtype=torch.int64, device="cpu")
    _aiter_scratch().addresses(comm._ptr, scratch)
    epochs = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
    return LLComm(scratch, comm.rank, epochs, comm)

"""DCP8 split merge, V projection, exchange and LSE combine in one launch (csrc/dsa/dcp_vproj_a2a_hip.cuh).

Bitwise ``sparse_mla_decode_gfx950``'s ``_merge_kernel`` (for split rows), then ``dsa_bmm96_wvc`` up to its
``MAX_TOKENS`` rows and ``torch.bmm`` past them, then ``dcp_a2a_lse_reduce_hip``, for 96 heads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.communication.dcp_a2a_hip import (
    WORLD_SIZE,
    DcpLLComm,
    prepare_fused_gate,
    run_on_validated_stream,
)
from sglang.kernels.ops.gemm.dsa_bmm96_hip import MAX_TOKENS, NUM_HEADS

if TYPE_CHECKING:
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from tvm_ffi.module import Module

# two blocks a head, each with its own launch epoch
NUM_BLOCKS: int = 2 * NUM_HEADS
_LOCAL_HEADS: int = NUM_HEADS // WORLD_SIZE
_HEAD_DIM: int = 128
MAX_ROWS: int = 96
MAX_SPLIT_ROWS: int = 32


class DcpVprojComm(NamedTuple):
    # its uncached meta buffer holds the inbox the peers push into
    comm: CustomAllreduce
    epochs: torch.Tensor


@cache_once
def _module() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "dsa_dcp_vproj_a2a_hip",
        cuda_files=["dsa/dcp_vproj_a2a_hip.cuh"],
        cuda_wrappers=[
            ("run", "dcp_vproj_a2a_hip::DcpVprojA2aKernel::run"),
            ("inbox_bytes", "dcp_vproj_a2a_hip::DcpVprojA2aKernel::inbox_bytes"),
        ],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
        extra_cuda_cflags=["-O3"],
    )


def preload_dcp_vproj_a2a_hip() -> None:
    """Compile and cache the JIT module outside HIP graph capture."""
    _module()


def create_dcp_vproj_comm(cpu_group, device: torch.device) -> Optional[DcpVprojComm]:
    """Collectively allocate the inboxes; None where the ranks cannot map each other's."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    with torch.cuda.device(device):
        # the meta buffer is a Signal, then more than 2 * max_size bytes
        comm = CustomAllreduce(cpu_group, device, max_size=_module().inbox_bytes())
        if comm.disabled or comm.world_size != WORLD_SIZE:
            return None
        epochs = torch.zeros(NUM_BLOCKS, dtype=torch.int32, device=device)
        return DcpVprojComm(comm=comm, epochs=epochs)


def can_use_dcp_vproj_a2a(
    partials: torch.Tensor,
    lse: torch.Tensor,
    w_vc_tiled: Optional[torch.Tensor],
    *,
    splits: int = 1,
) -> bool:
    """Coverage by shape and dtype, the same on every rank."""
    rows, rest = divmod(partials.shape[0], splits)
    return (
        w_vc_tiled is not None
        and rest == 0
        and 0 < rows <= (MAX_ROWS if splits == 1 else MAX_SPLIT_ROWS)
        and splits in (1, 2, 4, 8)
        and partials.shape[1:] == (NUM_HEADS, 512)
        and partials.dtype == (torch.bfloat16 if splits == 1 else torch.float32)
        and lse.dtype == torch.float32
        and lse.shape == partials.shape[:2]
    )


def dcp_vproj_a2a_hip(
    partials: torch.Tensor,
    lse: torch.Tensor,
    w_vc_tiled: torch.Tensor,
    ll_comm: DcpLLComm,
    comm: DcpVprojComm,
    *,
    splits: int = 1,
    is_lse_base_on_e: bool = True,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """This rank's [M, 12, 128] heads, gated if a gate is given.

    ``partials`` and ``lse``: the rank's bf16 [M, 96, 512] attention output and its [M, 96] LSE, or with
    ``splits`` > 1 the attention kernel's fp32 [M * splits, 96, 512] and [M * splits, 96] before the merge."""
    rows = partials.shape[0] // splits
    device = partials.device
    lse = lse.contiguous()
    out = torch.empty(
        (rows, _LOCAL_HEADS, _HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    gate = prepare_fused_gate(output_gate, rows, _LOCAL_HEADS, _HEAD_DIM, device)
    gate_span, gate_row_vecs = gate if gate is not None else (out.new_empty(0), 0)

    def _launch() -> None:
        _module().run(
            partials,
            w_vc_tiled,
            lse,
            out,
            gate_span,
            gate_row_vecs,
            int(comm.comm._ptr),
            comm.epochs,
            bool(is_lse_base_on_e),
            splits,
            # the order of operations of the kernel it stands in for
            4 if rows <= MAX_TOKENS else 1,
        )

    run_on_validated_stream(ll_comm, device, _launch)
    if output_gate is not None and gate is None:
        out = (out.flatten(1, 2) * torch.sigmoid(output_gate)).view_as(out)
    return out

"""The launches dcp_topk_gather_hip replaced (csrc/dsa/dcp_topk_separate): the rank's local
candidates, merged over their chunks, then the exchange and global select. Kept as the reference
arm of the served A/B, chosen by SGLANG_OPT_DCP_TOPK_ONE_LAUNCH=0; the outputs are the same bits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.dcp_topk_hip import (
    LOCAL_MIN_CHUNKS,
    TOPK,
    local_max_chunks,
)
from sglang.kernels.ops.communication.dcp_a2a_hip import (
    TOPK_DATA_BYTES,
    TOPK_DATA_OFFSET,
    WORLD_SIZE,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.dcp_a2a_hip import DcpLLComm


@cache_once
def _local_module(chunked: bool) -> Module:
    name = "DcpLocalCandidatesChunkedHip" if chunked else "DcpLocalCandidatesHip"
    return load_jit(
        "dcp_topk_separate_local_hip",
        "chunked" if chunked else "single",
        cuda_files=["dsa/dcp_topk_separate/dcp_topk_hip.cuh"],
        cuda_wrappers=[("run", f"{name}<16>::run")],
    )


@cache_once
def _gather_module() -> Module:
    from aiter.jit.core import AITER_CSRC_DIR

    return load_jit(
        "dcp_topk_separate_gather_hip",
        cuda_files=["dsa/dcp_topk_separate/dcp_topk_gather_hip.cuh"],
        cuda_wrappers=[("run", "DcpTopkGatherHip::run")],
        extra_include_paths=[f"{AITER_CSRC_DIR}/include"],
    )


def dcp_topk_separate_hip(
    logits: torch.Tensor,
    local_lens: torch.Tensor,
    global_lens: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    out_len: torch.Tensor,
    span: int,
    comm: DcpLLComm,
    rank: int,
) -> torch.Tensor:
    """dcp_topk_gather_hip's contract in two launches, or three when the logits are wide."""
    rows, device = local_lens.shape[0], logits.device
    local_lens = local_lens.to(torch.int32)
    scores = torch.empty((rows, TOPK), dtype=torch.float32, device=device)
    positions = torch.empty((rows, TOPK), dtype=torch.int32, device=device)
    chunks = local_max_chunks(logits.shape[1])
    if chunks > 1:
        chunk_scores = torch.empty(
            (rows, chunks, TOPK), dtype=torch.float32, device=device
        )
        _local_module(True).run(
            logits,
            local_lens,
            scores,
            positions,
            chunk_scores,
            torch.empty_like(chunk_scores, dtype=torch.int32),
            LOCAL_MIN_CHUNKS,
            WORLD_SIZE,
            rank,
        )
    else:
        _local_module(False).run(
            logits, local_lens, scores, positions, WORLD_SIZE, rank
        )
    _gather_module().run(
        scores,
        positions,
        global_lens,
        page_table,
        out,
        out_len,
        int(comm.comm._ptr),
        comm.data_ptrs,
        TOPK_DATA_OFFSET,
        TOPK_DATA_BYTES,
        comm.topk_state,
        span,
    )
    return out

"""gfx950 MFMA tiled batched GEMM for replicated-Q DCP8 MLA projections (H=96)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS: int = 24
NUM_HEADS: int = 96


@cache_once
def _module() -> Module:
    return load_jit(
        "dsa_bmm96_hip",
        cuda_files=["gemm/dsa_bmm96_hip.cuh"],
        cuda_wrappers=[
            ("run_wvc", "dsa_bmm96_hip::DsaBmm96Kernel::run_wvc"),
            ("run_wkc", "dsa_bmm96_hip::DsaBmm96Kernel::run_wkc"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def preload_dsa_bmm96_hip() -> None:
    """Compile and cache the JIT module outside CUDA/HIP graph capture."""
    _module()


def tile_bmm96_weight(w_hkn: torch.Tensor) -> Optional[torch.Tensor]:
    """Repack [96, K, N] bf16 into [96, N/16, K/32, 4, 16, 8] MFMA operand tiles."""
    if (
        not w_hkn.is_cuda
        or w_hkn.dtype != torch.bfloat16
        or w_hkn.ndim != 3
        or w_hkn.shape[0] != NUM_HEADS
    ):
        return None
    h, k, n = w_hkn.shape
    if (k, n) not in ((128, 512), (512, 128)):
        return None
    return (
        w_hkn.transpose(1, 2)
        .contiguous()
        .view(h, n // 16, 16, k // 32, 4, 8)
        .permute(0, 1, 3, 4, 2, 5)
        .contiguous()
    )


def can_use_bmm96(
    x: torch.Tensor,
    w_tiled: Optional[torch.Tensor],
    *,
    k_dim: int,
) -> bool:
    return (
        w_tiled is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and 0 < x.shape[0] <= MAX_TOKENS
        and x.shape[1] == NUM_HEADS
        and x.shape[2] == k_dim
        and x.stride(2) == 1
        and x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def dsa_bmm96_wvc(
    attn_output: torch.Tensor,
    w_vc_tiled: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    _module().run_wvc(attn_output, w_vc_tiled, out)
    return out


def dsa_bmm96_wkc(
    q_nope: torch.Tensor,
    w_kc_tiled: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    _module().run_wkc(q_nope, w_kc_tiled, out)
    return out

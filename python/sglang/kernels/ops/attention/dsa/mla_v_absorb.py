"""MLA's v absorb (``attn_output @ w_vc``, a head at a time) for a decode-sized
batch: one program a (head, 16-column block) over every token, fp32 accumulate,
bf16 out into [tokens, heads, v_head_dim] -- what ``torch.bmm`` writes there,
without hipBLASLt's tile for a 6-row problem. Optional fused output gate matches ``bf16(y * bf16(sigmoid(gate)))``
bit-for-bit on all non-NaN results (NaN payload canonicalization may differ).

``mla_reduce_v_absorb`` takes the split-K partials of ``triton_sparse_mla_fwd``
instead of its reduced output: the log2 split merge, the v absorb and the gate in
one launch."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

MAX_TOKENS = 64
# Rows the merged reduce serves: the Triton split-K plan's decode / verify batches.
REDUCE_MAX_TOKENS = 32


class MlaValueProjection(msgspec.Struct, kw_only=True):
    """A request to an attention backend to return ``latent @ weight`` (gated) in
    ``out`` instead of the latent; ``projected`` says whether it did."""

    weight: torch.Tensor  # [H, kv_lora_rank, v_head_dim] bf16, any strides
    out: torch.Tensor  # [T, H, v_head_dim] bf16, unit inner stride
    gate: Optional[torch.Tensor] = None  # raw [T, H * v_head_dim] bf16
    projected: bool = False


@triton.jit
def _gate_and_store(acc, GATE, Y, t, n, t_mask, h, sg_t, sy_t, sy_h, N, HAS_GATE):
    y = acc.to(tl.bfloat16)
    if HAS_GATE:
        g = tl.load(
            GATE + t[:, None] * sg_t + h * N + n[None, :],
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)
        s = tl.sigmoid(g).to(tl.bfloat16)
        y = (y.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Y + t[:, None] * sy_t + h * sy_h + n[None, :],
        y,
        mask=t_mask,
    )


@triton.jit
def _v_absorb_kernel(
    X,
    W,
    Y,
    GATE,
    T,
    sx_t,
    sx_h,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    nb = tl.program_id(1)
    t = tl.arange(0, BLOCK_T)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    t_mask = t[:, None] < T
    acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            X + t[:, None] * sx_t + h * sx_h + k[None, :],
            mask=t_mask,
            other=0.0,
        )
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n)
        acc = tl.dot(x, w, acc)
    _gate_and_store(acc, GATE, Y, t, n, t_mask, h, sg_t, sy_t, sy_h, N, HAS_GATE)


@triton.jit
def _reduce_v_absorb_kernel(
    LSE,
    ACC,
    W,
    Y,
    GATE,
    T,
    sw_h,
    sw_k,
    sw_n,
    sy_t,
    sy_h,
    sg_t,
    KV_SPLITS: tl.constexpr,
    ACTIVE_SPLITS: tl.constexpr,
    ACTIVE_SPLITS_POW2: tl.constexpr,
    H_PADDED: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    h = tl.program_id(0)
    nb = tl.program_id(1)
    t = tl.program_id(2) * BLOCK_T + tl.arange(0, BLOCK_T)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    s = tl.arange(0, ACTIVE_SPLITS_POW2)
    t_ok = t < T
    ts_mask = t_ok[:, None] & (s < ACTIVE_SPLITS)[None, :]
    ts_row = (t.to(tl.int64)[:, None] * KV_SPLITS + s[None, :]) * H_PADDED + h
    # The split weights as _sparse_mla_reduce_kernel forms them, a row of them a token.
    lse = tl.load(LSE + ts_row, mask=ts_mask, other=-3.4e38)
    lse_max = tl.max(lse, axis=1)
    w_sum = tl.sum(tl.exp2(lse - lse_max[:, None]), axis=1)
    scale = tl.exp2(
        lse - lse_max[:, None] - tl.log2(tl.maximum(w_sum, 1.0e-30))[:, None]
    )
    acc = tl.zeros((BLOCK_T, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            ACC + ts_row[:, :, None] * K + k[None, None, :],
            mask=ts_mask[:, :, None],
            other=0.0,
        ).to(tl.float32)
        # The reduce's bf16 output is the GEMM's operand.
        x = tl.sum(a * scale[:, :, None], axis=1).to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + h * sw_h + k[:, None] * sw_k + n[None, :] * sw_n).to(tl.float32)
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
    _gate_and_store(acc, GATE, Y, t, n, t_ok[:, None], h, sg_t, sy_t, sy_h, N, HAS_GATE)


def covered(attn_output: torch.Tensor, w_vc: torch.Tensor) -> bool:
    return (
        attn_output.dim() == 3
        and attn_output.dtype == torch.bfloat16
        and attn_output.stride(-1) == 1
        and 0 < attn_output.shape[0] <= MAX_TOKENS
        and w_vc.dtype == torch.bfloat16
        # a unit-stride K or N axis keeps the weight loads coalesced; DeepSeek-style
        # loaders keep w_vc as a transpose, with K unit-stride
        and (w_vc.stride(1) == 1 or w_vc.stride(2) == 1)
        and w_vc.shape[0] == attn_output.shape[1]
        and w_vc.shape[1] == attn_output.shape[2]
        and w_vc.shape[1] % 64 == 0
        and w_vc.shape[2] % 32 == 0
    )


def gate_covered(
    gate: Optional[torch.Tensor], tokens: int, heads: int, v_dim: int
) -> bool:
    return (
        gate is not None
        and gate.dtype == torch.bfloat16
        and gate.dim() == 2
        and gate.shape == (tokens, heads * v_dim)
        and gate.stride(-1) == 1
    )


def mla_v_absorb(
    attn_output: torch.Tensor,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """attn_output [T, H, K] bf16 (last dim contiguous), w_vc [H, K, N] bf16 (K or N
    unit-stride), out [T, H, N] bf16 (last dim contiguous), optional gate
    [T, H * N] bf16."""
    T, H, K = attn_output.shape
    N = w_vc.shape[2]
    has_gate = gate is not None
    if has_gate:
        assert gate_covered(gate, T, H, N)
    block_t = max(16, triton.next_power_of_2(T))
    block_k = 512 if K % 512 == 0 else 64
    gate_arg = gate if has_gate else out
    gate_stride = gate.stride(0) if has_gate else 0
    _v_absorb_kernel[(H, N // 16)](
        attn_output,
        w_vc,
        out,
        gate_arg,
        T,
        attn_output.stride(0),
        attn_output.stride(1),
        *w_vc.stride(),
        out.stride(0),
        out.stride(1),
        gate_stride,
        K=K,
        N=N,
        BLOCK_T=block_t,
        BLOCK_N=16,
        BLOCK_K=block_k,
        HAS_GATE=has_gate,
        num_warps=2,
    )
    return out


def reduce_covered(
    acc_partial: torch.Tensor, heads: int, w_vc: torch.Tensor, out: torch.Tensor
) -> bool:
    """Coverage of mla_reduce_v_absorb: contiguous bf16 [T, splits, H_padded, K]
    partials of 1..REDUCE_MAX_TOKENS rows and ``heads`` <= H_padded query heads,
    bf16 w_vc [heads, K, N] (any strides, N % 32 == 0), and a bf16 [T, heads, N]
    out with unit inner stride."""
    if acc_partial.dim() != 4 or w_vc.dim() != 3 or out.dim() != 3:
        return False
    T, _, h_padded, K = acc_partial.shape
    N = w_vc.shape[2]
    return (
        acc_partial.dtype == w_vc.dtype == out.dtype == torch.bfloat16
        and acc_partial.is_contiguous()
        and 0 < T <= REDUCE_MAX_TOKENS
        and heads <= h_padded
        and w_vc.shape[:2] == (heads, K)
        and K % 64 == 0
        and N % 32 == 0
        and out.shape == (T, heads, N)
        and out.stride(-1) == 1
    )


def _reduce_blocks(tokens: int, heads: int, n: int) -> tuple[int, int]:
    # (BLOCK_T, BLOCK_N): the most programs that still fit one wave of the GPU.
    for block_n in (32, 64):
        if heads * tokens * (n // block_n) <= 256:
            return 1, block_n
    return 2, 64


def mla_reduce_v_absorb(
    lse_partial: torch.Tensor,
    acc_partial: torch.Tensor,
    active_splits: int,
    w_vc: torch.Tensor,
    out: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``mla_v_absorb(reduce(lse_partial, acc_partial), w_vc, out, gate)`` in one
    launch, where reduce is _sparse_mla_reduce_kernel's log2 merge of the first
    ``active_splits`` splits rounded to bf16.

    lse_partial [T, splits, H_padded] fp32 (log2), acc_partial [T, splits,
    H_padded, K] bf16; the rest as for mla_v_absorb. Caller checks reduce_covered.
    The merge and the dot sum in their own orders, so a result can differ from
    the unfused pair in the last bf16 place.
    """
    T, kv_splits, h_padded, K = acc_partial.shape
    H, _, N = w_vc.shape
    has_gate = gate is not None
    if has_gate:
        assert gate_covered(gate, T, H, N)
    block_t, block_n = _reduce_blocks(T, H, N)
    _reduce_v_absorb_kernel[(H, N // block_n, triton.cdiv(T, block_t))](
        lse_partial,
        acc_partial,
        w_vc,
        out,
        gate if has_gate else out,
        T,
        *w_vc.stride(),
        out.stride(0),
        out.stride(1),
        gate.stride(0) if has_gate else 0,
        KV_SPLITS=kv_splits,
        ACTIVE_SPLITS=active_splits,
        ACTIVE_SPLITS_POW2=triton.next_power_of_2(active_splits),
        H_PADDED=h_padded,
        K=K,
        N=N,
        BLOCK_T=block_t,
        BLOCK_N=block_n,
        BLOCK_K=64,
        HAS_GATE=has_gate,
    )
    return out

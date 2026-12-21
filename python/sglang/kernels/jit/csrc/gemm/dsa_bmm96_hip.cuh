// gfx950 MFMA tiled batched GEMM for replicated-Q DCP8 MLA projections:
//   w_vc: [M, 96, 512] @ [96, 512, 128] -> [M, 96, 128] (split-K=4 across 4 waves/CTA)
//   w_kc: [M, 96, 128] @ [96, 128, 512] -> [M, 96, 512] (4 waves/CTA, 16 N cols/wave)
//
// Weights are pre-tiled at setup into [H=96, N/16, K/32, 4, 16, 8] bf16 so each
// 64-lane wave reads one contiguous 1 KiB block per MFMA 16x16x32 K-step.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

#ifndef USE_ROCM
#error "gemm/dsa_bmm96_hip.cuh is a gfx950 ROCm kernel"
#endif

namespace sglang {
namespace dsa_bmm96_hip {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using fp32x4 = float __attribute__((ext_vector_type(4)));

struct Params {
  const __hip_bfloat16* __restrict__ a;
  const __hip_bfloat16* __restrict__ w_tiled;
  __hip_bfloat16* __restrict__ out;
  int32_t m;
  int64_t stride_a_m;
  int64_t stride_a_h;
  int64_t stride_o_m;
  int64_t stride_o_h;
};

template <int kMTiles>
__global__ __launch_bounds__(256) void wvc_splitk4_kernel(const Params p) {
  static_assert(kMTiles >= 1 && kMTiles <= 2, "wvc_splitk4_kernel supports 1..2 M tiles");
  const int nb = blockIdx.x;          // 0..7 (16 N cols each -> 128)
  const int h = blockIdx.y;           // 0..95
  const int wave = threadIdx.x >> 6;  // 0..3 (K split: 128 K/wave)
  const int lane = threadIdx.x & 63;
  const int r16 = lane & 15;
  const int k_grp = lane >> 4;
  const int kb0 = wave * 4;

  const bf16x8* w_base =
      reinterpret_cast<const bf16x8*>(p.w_tiled) + (((static_cast<int64_t>(h) * 8 + nb) * 16 + kb0) * 64 + lane);
  const bf16x8 w0 = w_base[0 * 64];
  const bf16x8 w1 = w_base[1 * 64];
  const bf16x8 w2 = w_base[2 * 64];
  const bf16x8 w3 = w_base[3 * 64];

  fp32x4 acc[kMTiles];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int m_idx = mt * 16 + r16;
    bf16x8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
    bf16x8 a1 = a0;
    bf16x8 a2 = a0;
    bf16x8 a3 = a0;
    if (m_idx < p.m) {
      const __hip_bfloat16* ap = p.a + m_idx * p.stride_a_m + h * p.stride_a_h + kb0 * 32 + k_grp * 8;
      a0 = *reinterpret_cast<const bf16x8*>(ap + 0);
      a1 = *reinterpret_cast<const bf16x8*>(ap + 32);
      a2 = *reinterpret_cast<const bf16x8*>(ap + 64);
      a3 = *reinterpret_cast<const bf16x8*>(ap + 96);
    }
    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w0, a0, acc[mt], 0, 0, 0);
    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w1, a1, acc[mt], 0, 0, 0);
    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w2, a2, acc[mt], 0, 0, 0);
    acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w3, a3, acc[mt], 0, 0, 0);
  }

  __shared__ float smem[4][kMTiles][64][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      smem[wave][mt][lane][r] = acc[mt][r];
    }
  }
  __syncthreads();

  if (wave == 0) {
    const int n_base = nb * 16 + 4 * k_grp;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int m_out = mt * 16 + r16;
      if (m_out < p.m) {
        __hip_bfloat16* op = p.out + m_out * p.stride_o_m + h * p.stride_o_h + n_base;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float sum =
              smem[0][mt][lane][r] + smem[1][mt][lane][r] + smem[2][mt][lane][r] + smem[3][mt][lane][r];
          op[r] = __float2bfloat16(sum);
        }
      }
    }
  }
}

template <int kMTiles>
__global__ __launch_bounds__(256) void wkc_4wave_kernel(const Params p) {
  static_assert(kMTiles >= 1 && kMTiles <= 2, "wkc_4wave_kernel supports 1..2 M tiles");
  const int nb = blockIdx.x * 4 + (threadIdx.x >> 6);  // 0..31 (16 N cols each -> 512)
  const int h = blockIdx.y;                             // 0..95
  const int lane = threadIdx.x & 63;
  const int r16 = lane & 15;
  const int k_grp = lane >> 4;

  const bf16x8* w_base =
      reinterpret_cast<const bf16x8*>(p.w_tiled) + (((static_cast<int64_t>(h) * 32 + nb) * 4) * 64 + lane);
  const bf16x8 w0 = w_base[0 * 64];
  const bf16x8 w1 = w_base[1 * 64];
  const bf16x8 w2 = w_base[2 * 64];
  const bf16x8 w3 = w_base[3 * 64];

  const int n_base = nb * 16 + 4 * k_grp;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int m_idx = mt * 16 + r16;
    bf16x8 a0 = {0, 0, 0, 0, 0, 0, 0, 0};
    bf16x8 a1 = a0;
    bf16x8 a2 = a0;
    bf16x8 a3 = a0;
    if (m_idx < p.m) {
      const __hip_bfloat16* ap = p.a + m_idx * p.stride_a_m + h * p.stride_a_h + k_grp * 8;
      a0 = *reinterpret_cast<const bf16x8*>(ap + 0);
      a1 = *reinterpret_cast<const bf16x8*>(ap + 32);
      a2 = *reinterpret_cast<const bf16x8*>(ap + 64);
      a3 = *reinterpret_cast<const bf16x8*>(ap + 96);
    }
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w0, a0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w1, a1, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w2, a2, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w3, a3, acc, 0, 0, 0);
    if (m_idx < p.m) {
      __hip_bfloat16* op = p.out + m_idx * p.stride_o_m + h * p.stride_o_h + n_base;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        op[r] = __float2bfloat16(acc[r]);
      }
    }
  }
}

struct DsaBmm96Kernel {
  static void run_wvc(const tvm::ffi::TensorView a, const tvm::ffi::TensorView w_tiled, const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto SM = SymbolicSize{"SM"};
    auto SH = SymbolicSize{"SH"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA, kDLROCM>();
    TensorMatcher({M, 96, 512}).with_strides({SM, SH, 1}).with_dtype<__hip_bfloat16>().with_device(device).verify(a);
    TensorMatcher({96, 8, 16, 4, 16, 8}).with_dtype<__hip_bfloat16>().with_device(device).verify(w_tiled);
    TensorMatcher({M, 96, 128}).with_dtype<__hip_bfloat16>().with_device(device).verify(out);
    const auto m = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(m > 0 && m <= 32, "run_wvc requires 0 < M <= 32");
    RuntimeCheck(a.stride(2) == 1 && out.stride(2) == 1, "run_wvc requires unit inner stride");
    RuntimeCheck(a.stride(0) % 8 == 0 && a.stride(1) % 8 == 0, "run_wvc requires 16B-aligned a strides");
    RuntimeCheck(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0, "run_wvc requires 16B-aligned a");
    const Params params{
        .a = static_cast<const __hip_bfloat16*>(a.data_ptr()),
        .w_tiled = static_cast<const __hip_bfloat16*>(w_tiled.data_ptr()),
        .out = static_cast<__hip_bfloat16*>(out.data_ptr()),
        .m = m,
        .stride_a_m = a.stride(0),
        .stride_a_h = a.stride(1),
        .stride_o_m = out.stride(0),
        .stride_o_h = out.stride(1),
    };
    const dim3 grid(8, 96, 1);
    const dim3 block(256);
    if (m <= 16) {
      LaunchKernel(grid, block, device.unwrap())(wvc_splitk4_kernel<1>, params);
    } else {
      LaunchKernel(grid, block, device.unwrap())(wvc_splitk4_kernel<2>, params);
    }
  }

  static void run_wkc(const tvm::ffi::TensorView a, const tvm::ffi::TensorView w_tiled, const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto SM = SymbolicSize{"SM"};
    auto SH = SymbolicSize{"SH"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA, kDLROCM>();
    TensorMatcher({M, 96, 128}).with_strides({SM, SH, 1}).with_dtype<__hip_bfloat16>().with_device(device).verify(a);
    TensorMatcher({96, 32, 4, 4, 16, 8}).with_dtype<__hip_bfloat16>().with_device(device).verify(w_tiled);
    TensorMatcher({M, 96, 512}).with_dtype<__hip_bfloat16>().with_device(device).verify(out);
    const auto m = static_cast<int32_t>(M.unwrap());
    RuntimeCheck(m > 0 && m <= 32, "run_wkc requires 0 < M <= 32");
    RuntimeCheck(a.stride(2) == 1 && out.stride(2) == 1, "run_wkc requires unit inner stride");
    RuntimeCheck(a.stride(0) % 8 == 0 && a.stride(1) % 8 == 0, "run_wkc requires 16B-aligned a strides");
    RuntimeCheck(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0, "run_wkc requires 16B-aligned a");
    const Params params{
        .a = static_cast<const __hip_bfloat16*>(a.data_ptr()),
        .w_tiled = static_cast<const __hip_bfloat16*>(w_tiled.data_ptr()),
        .out = static_cast<__hip_bfloat16*>(out.data_ptr()),
        .m = m,
        .stride_a_m = a.stride(0),
        .stride_a_h = a.stride(1),
        .stride_o_m = out.stride(0),
        .stride_o_h = out.stride(1),
    };
    const dim3 grid(8, 96, 1);
    const dim3 block(256);
    if (m <= 16) {
      LaunchKernel(grid, block, device.unwrap())(wkc_4wave_kernel<1>, params);
    } else {
      LaunchKernel(grid, block, device.unwrap())(wkc_4wave_kernel<2>, params);
    }
  }
};

}  // namespace dsa_bmm96_hip
}  // namespace sglang

// DCP8 V projection, exchange and LSE combine of an MLA decode step in one launch (wave64, gfx950).
//
// Replaces dsa_bmm96_hip.cuh's wvc_splitk4_kernel and dcp_a2a_hip.cuh's dcp_a2a_lse_kernel, with their
// MFMA order, split-K order and rank order, so the output is theirs bit for bit.
//   1. Two blocks a head project the rank's partials, [M, 512] @ [512, 128], and store the result in the
//      head owner's uncached inbox (the own rank included) as kimi_k3/comm/ll_hip.cuh's flagged lines.
//   2. The last blocks then each poll one local head's lines from every rank, weight the partials by
//      their LSE, sum and gate them.
// No launch barrier, no wait for a store's acknowledgement, and no release or acquire at system scope:
// those write back or invalidate the whole L2.
// A block polls only after it has pushed, and the polling blocks have the highest indices: they are
// dispatched last, so the projections never wait for a free compute unit behind them.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include "../kimi_k3/comm/ll_hip.cuh"
#include "dcp_a2a_hip.cuh"

namespace sglang {
namespace dcp_vproj_a2a_hip {

using dcp_a2a_hip::float_to_bf16_rne;
using dcp_a2a_hip::kWave;
using dcp_a2a_hip::kWorld;

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using fp32x4 = float __attribute__((ext_vector_type(4)));

inline constexpr int kHeads = 96;
inline constexpr int kLocalHeads = kHeads / kWorld;
inline constexpr int kDim = 128;
inline constexpr int kSplitK = 4;
inline constexpr int kHalves = 2;                         // blocks a head
inline constexpr int kColTiles = kDim / 16;               // 16-column MFMA tiles a head
inline constexpr int kBlockTiles = kColTiles / kHalves;   // of them in one block
inline constexpr int kWaves = kBlockTiles * kSplitK;      // one wave per (column tile, K piece)
inline constexpr int kThreads = kWaves * kWave;
inline constexpr int kBlocks = kHeads * kHalves;
inline constexpr int kMaxRows = 32;
inline constexpr int kDataVecs = kDim / 8;                // uint4 a row of one head
inline constexpr int kLines = 4;                          // flagged lines a row of one column tile, 4 bf16 each

inline constexpr int kRowLines = kColTiles * kLines;       // a row of one head

static_assert(kThreads == 1024 && kRowLines * 4 == kDim && kRowLines <= kWave);

// A rank's inbox, a half for each launch parity: a rank one launch ahead writes the other half, and it
// cannot be two ahead because its own launch waits for every rank.
struct Inbox {
  // a wave's stores to [row][line] of its column tile are one contiguous run
  uint4 data[2][kLocalHeads][kWorld][kColTiles][kMaxRows][kLines];
  uint4 lse[2][kLocalHeads][kWorld][kMaxRows];
};

struct Params {
  const __hip_bfloat16* __restrict__ a;        // [M, kHeads, 512]
  const __hip_bfloat16* __restrict__ w_tiled;  // dsa_bmm96_hip.py's tile_bmm96_weight
  const float* __restrict__ lse;               // [M, kHeads]
  uint4* __restrict__ out;                     // [M, kLocalHeads, kDim / 8]
  const uint4* __restrict__ gate;              // optional [M, kLocalHeads * kDim / 8], rows gate_row_vecs apart
  int64_t gate_row_vecs;
  Inbox* inbox[kWorld];
  int32_t* __restrict__ epochs;  // [kBlocks], rank-local
  int64_t stride_a_m;
  int64_t stride_a_h;
  int32_t m;
  int32_t rank;
#ifdef DCP_VPROJ_A2A_STAMPS
  uint64_t* stamps;  // [kBlocks][kStamps], 100 MHz
#endif
};

#ifdef DCP_VPROJ_A2A_STAMPS
inline constexpr int kStamps = 6;
// after the stamps: a count, then {head, row, lane, step, seen flags y, w, wanted flag} records
inline constexpr int kMissWords = 7;
inline constexpr int kMaxMisses = 64;
#endif

// Wave 0's time at point i, in timeline builds.
SGL_DEVICE void stamp([[maybe_unused]] const Params& p, [[maybe_unused]] int i) {
#ifdef DCP_VPROJ_A2A_STAMPS
  if (threadIdx.x == 0) p.stamps[blockIdx.x * kStamps + i] = __builtin_amdgcn_s_memrealtime();
#endif
}

// The next three functions are dcp_a2a_lse_kernel's arithmetic, operation for operation, on four elements.

// Weights of the partials, exp(lse - max) over their sum, for ranks rank, rank + 1, ... (mod kWorld). Lane
// r < kWorld brings rank r's sanitized LSE, the other lanes -inf; every lane gets every weight.
template <bool kIsBaseE>
SGL_DEVICE void lse_weights(float lse_lane, int rank, float weights[kWorld]) {
  float lse_max = lse_lane;
  lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 1, kWave));
  lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 2, kWave));
  lse_max = fmaxf(lse_max, __shfl_xor(lse_max, 4, kWave));
  lse_max = __shfl(lse_max, 0, kWave);
  if (lse_max == -INFINITY) {
    lse_max = 0.0f;
  }
  const int lane = threadIdx.x % kWave;
  float w_lane = 0.0f;
  if (lane < kWorld && isfinite(lse_lane)) {
    const float centered = lse_lane - lse_max;
    w_lane = kIsBaseE ? expf(centered) : exp2f(centered);
  }
  float weight_sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    weight_sum += __shfl(w_lane, r, kWave);  // rank order: the sum's rounding depends on it
  }
  const float inv_denom = 1.0f / fmaxf(weight_sum, 1.0f);
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    weights[step] = __shfl(w_lane, (rank + step) & (kWorld - 1), kWave) * inv_denom;
  }
}

SGL_DEVICE void unpack_bf16x4(uint32_t w0, uint32_t w1, float out[4]) {
  out[0] = __uint_as_float(w0 << 16);
  out[1] = __uint_as_float(w0 & 0xFFFF0000u);
  out[2] = __uint_as_float(w1 << 16);
  out[3] = __uint_as_float(w1 & 0xFFFF0000u);
}

// bf16(sigmoid) of four gate elements.
SGL_DEVICE void gate_sigmoid(uint2 gate, float sv[4]) {
  float gvals[4];
  unpack_bf16x4(gate.x, gate.y, gvals);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float sig = 1.0f / (1.0f + expf(-gvals[k]));
    sv[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(sig)) << 16);
  }
}

// Weighted sum of the ranks' lines in lse_weights' order, times gate_sigmoid's sv. A zero weight skips its
// partial, so a rank with no key may hold NaN; the skip is a select, which keeps acc's bits and needs no branch.
template <bool kHasGate>
SGL_DEVICE uint2 combine_partials(const uint4 lines[kWorld], const float weights[kWorld], const float sv[4]) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    float vals[4];
    unpack_bf16x4(lines[step].x, lines[step].z, vals);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float next = fmaf(vals[k], weights[step], acc[k]);
      acc[k] = weights[step] != 0.0f ? next : acc[k];
    }
  }
  uint32_t half_word[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if constexpr (kHasGate) {
      acc[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(acc[k])) << 16) * sv[k];
    }
    half_word[k] = float_to_bf16_rne(acc[k]);
  }
  return make_uint2(half_word[0] | (half_word[1] << 16), half_word[2] | (half_word[3] << 16));
}

// ll_hip.cuh's lines, stored and polled at system scope. Its own nontemporal accesses carry no scope, so a poll
// may keep hitting an old copy of the line in the compute unit's L1 (seen when the unit had also stored the line).
SGL_DEVICE void push_line(uint4* dst, uint32_t d0, uint32_t d1, uint32_t flag) {
  const k3_ll::llx_v4u v = {d0, flag, d1, flag};
  // s_nop: the compiler does not see that the store still reads v
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" : : "v"(dst), "v"(v) : "memory");
}

// One poll of kWorld lines and an LSE line. One asm statement: the wait must come before any use or copy of the
// results, and the compiler does not track an asm's loads.
SGL_DEVICE void poll_lines(const uint4* const src[kWorld], const uint4* lse_src, uint4 lines[kWorld], uint4& lse_line) {
  k3_ll::llx_v4u v[kWorld], l;
  asm volatile(
      "global_load_dwordx4 %0, %9, off sc0 sc1\n\t"
      "global_load_dwordx4 %1, %10, off sc0 sc1\n\t"
      "global_load_dwordx4 %2, %11, off sc0 sc1\n\t"
      "global_load_dwordx4 %3, %12, off sc0 sc1\n\t"
      "global_load_dwordx4 %4, %13, off sc0 sc1\n\t"
      "global_load_dwordx4 %5, %14, off sc0 sc1\n\t"
      "global_load_dwordx4 %6, %15, off sc0 sc1\n\t"
      "global_load_dwordx4 %7, %16, off sc0 sc1\n\t"
      "global_load_dwordx4 %8, %17, off sc0 sc1\n\t"
      "s_waitcnt vmcnt(0)"
      : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6]), "=&v"(v[7]), "=&v"(l)
      : "v"(src[0]), "v"(src[1]), "v"(src[2]), "v"(src[3]), "v"(src[4]), "v"(src[5]), "v"(src[6]), "v"(src[7]),
        "v"(lse_src)
      : "memory");
#pragma unroll
  for (int i = 0; i < kWorld; ++i) {
    lines[i] = make_uint4(v[i][0], v[i][1], v[i][2], v[i][3]);
  }
  lse_line = make_uint4(l[0], l[1], l[2], l[3]);
}
static_assert(kWorld == 8);

template <int kMTiles>
struct Lds {
  float acc[kWaves][kMTiles][kWave][4];
};

// The block's column tiles of head h for every row, in the owner's inbox.
template <int kMTiles>
SGL_DEVICE void project_and_push(const Params& p, int h, int half, uint32_t flag, Lds<kMTiles>& lds) {
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int nb = half * kBlockTiles + wave / kSplitK;
  const int kb0 = (wave % kSplitK) * 4;
  const int r16 = lane & 15;
  const int k_grp = lane >> 4;

  const bf16x8* w_base =
      reinterpret_cast<const bf16x8*>(p.w_tiled) + (((static_cast<int64_t>(h) * kColTiles + nb) * 16 + kb0) * 64 + lane);
  const bf16x8 w0 = w_base[0 * 64];
  const bf16x8 w1 = w_base[1 * 64];
  const bf16x8 w2 = w_base[2 * 64];
  const bf16x8 w3 = w_base[3 * 64];

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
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
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w0, a0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w1, a1, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w2, a2, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w3, a3, acc, 0, 0, 0);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      lds.acc[wave][mt][lane][r] = acc[r];
    }
  }
  k3_ll::lds_barrier();
  stamp(p, 1);

  const int parity = static_cast<int>(flag & 1u);
  Inbox& box = *p.inbox[h / kLocalHeads];
  const int hl = h % kLocalHeads;
  if (wave % kSplitK == 0) {
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int m_out = mt * 16 + r16;
      if (m_out < p.m) {
        uint32_t half_word[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float sum = lds.acc[wave][mt][lane][r] + lds.acc[wave + 1][mt][lane][r] +
                            lds.acc[wave + 2][mt][lane][r] + lds.acc[wave + 3][mt][lane][r];
          const __hip_bfloat16 v = __float2bfloat16(sum);
          half_word[r] = reinterpret_cast<const uint16_t&>(v);
        }
        push_line(
            &box.data[parity][hl][p.rank][nb][m_out][k_grp],
            half_word[0] | (half_word[1] << 16),
            half_word[2] | (half_word[3] << 16),
            flag);
      }
    }
  } else if (half == 0 && wave == 1 && lane < p.m) {
    const uint32_t v = __float_as_uint(p.lse[static_cast<int64_t>(lane) * kHeads + h]);
    push_line(&box.lse[parity][hl][p.rank][lane], v, v, flag);
  }
}

#ifdef DCP_VPROJ_A2A_STAMPS
SGL_DEVICE void record_misses(
    const Params& p, int hl, int row, uint32_t flag, const uint4 lines[kWorld], uint4 lse_line) {
  uint64_t* log = p.stamps + kBlocks * kStamps;
  const auto put = [&](int step, uint4 a) {
    const uint64_t at = atomicAdd(reinterpret_cast<unsigned long long*>(log), 1ULL);
    if (at >= static_cast<uint64_t>(kMaxMisses)) return;
    uint64_t* w = log + 1 + at * kMissWords;
    w[0] = hl, w[1] = row, w[2] = threadIdx.x % kWave, w[3] = step, w[4] = a.y, w[5] = a.w, w[6] = flag;
  };
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    if (lines[step].y != flag || lines[step].w != flag) put(step, lines[step]);
  }
  if (lse_line.y != flag || lse_line.w != flag) put(-1, lse_line);
}
#endif

// Rows [row0, row0 + kRows) of local head hl, a row a wave, as soon as every rank's lines of the row are in.
template <int kRows, bool kIsBaseE, bool kHasGate>
SGL_DEVICE void combine_head(const Params& p, int hl, int row0, uint32_t flag) {
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int row = row0 + wave;
  if (wave >= kRows || row >= p.m) return;
  // a lane a line: elements 4 lane .. 4 lane + 3 of the head
  const int64_t col = static_cast<int64_t>(hl) * kRowLines + lane;
  float sv[4];
  if constexpr (kHasGate) {
    // read and evaluated here, while the lines are on their way
    if (lane < kRowLines) gate_sigmoid(reinterpret_cast<const uint2*>(p.gate + row * p.gate_row_vecs)[col], sv);
  }
  const int parity = static_cast<int>(flag & 1u);
  const Inbox& box = *p.inbox[p.rank];

  // The ranks are taken in combine_partials' order: indexing by the rank itself would move the lines to
  // scratch. Lane r < kWorld also takes rank r's LSE (every polling lane reads one, so that a poll is one batch).
  uint4 lines[kWorld];
  uint4 lse_line = make_uint4(0u, flag, 0u, flag);
#ifdef DCP_VPROJ_A2A_STAMPS
  constexpr uint64_t kWaitTimeoutTicks = 50000000ULL;
#else
  // 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
  constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;
#endif
  const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  const uint4* src[kWorld];
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    src[step] = &box.data[parity][hl][(p.rank + step) & (kWorld - 1)][lane / kLines][row][lane % kLines];
  }
  const uint4* lse_src = &box.lse[parity][hl][lane % kWorld][row];
  bool ready = lane >= kRowLines;
  while (!ready) {
    poll_lines(src, lse_src, lines, lse_line);
    uint32_t stale = (lse_line.y ^ flag) | (lse_line.w ^ flag);
#pragma unroll
    for (int step = 0; step < kWorld; ++step) {
      stale |= (lines[step].y ^ flag) | (lines[step].w ^ flag);
    }
    ready = stale == 0u;
    if (!ready && (__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) {
#ifdef DCP_VPROJ_A2A_STAMPS
      record_misses(p, hl, row, flag, lines, lse_line);
      break;
#else
      __builtin_trap();
#endif
    }
  }
  stamp(p, 3);

  float weights[kWorld];
  const float lse_lane = lane < kWorld ? dcp_a2a_hip::sanitize_lse(__uint_as_float(lse_line.x)) : -INFINITY;
  lse_weights<kIsBaseE>(lse_lane, p.rank, weights);
  if (lane < kRowLines) {
    reinterpret_cast<uint2*>(p.out)[static_cast<int64_t>(row) * kLocalHeads * kRowLines + col] =
        combine_partials<kHasGate>(lines, weights, sv);
  }
}

template <int kMTiles, bool kIsBaseE, bool kHasGate>
__global__ __launch_bounds__(kThreads) void vproj_a2a_kernel(const Params p) {
  static_assert(kMTiles * 16 <= kMaxRows);
  __shared__ Lds<kMTiles> lds;
  const int bid = blockIdx.x;
  const int h = bid / kHalves;
  const int half = bid % kHalves;
  const uint32_t flag = k3_ll::next_flag(p.epochs, bid);
  stamp(p, 0);

  project_and_push<kMTiles>(p, h, half, flag, lds);
  stamp(p, 2);

  // a few rows a block: polling is bound by the compute unit's address units
#ifdef DCP_VPROJ_A2A_COMBINE_ROWS
  constexpr int kCombineRows = DCP_VPROJ_A2A_COMBINE_ROWS;
#else
  constexpr int kCombineRows = 4 * kMTiles;
#endif
  constexpr int kCombineBlocks = kLocalHeads * (kMTiles * 16 / kCombineRows);
  static_assert(kCombineRows <= kWaves && kCombineBlocks <= dcp_a2a_hip::kBlocks);
  const int c = bid - (kBlocks - kCombineBlocks);
  if (c >= 0) {
    combine_head<kCombineRows, kIsBaseE, kHasGate>(p, c % kLocalHeads, (c / kLocalHeads) * kCombineRows, flag);
    stamp(p, 4);
  }
  if (threadIdx.x == 0) {
    p.epochs[bid] = static_cast<int32_t>(flag);
  }
  stamp(p, 5);
}

struct DcpVprojA2aKernel {
  static int64_t inbox_bytes() {
    return sizeof(Inbox);
  }

  template <int kMTiles, bool kIsBaseE>
  static void launch(const Params& params, DLDevice device) {
    const dim3 grid(kBlocks);
    const dim3 block(kThreads);
    if (params.gate != nullptr) {
      host::LaunchKernel(grid, block, device)(vproj_a2a_kernel<kMTiles, kIsBaseE, true>, params);
    } else {
      host::LaunchKernel(grid, block, device)(vproj_a2a_kernel<kMTiles, kIsBaseE, false>, params);
    }
  }

  // gate_span: the gate's bytes from its first row to its last, rows gate_row_vecs uint4 apart; empty for no gate.
  // The launch stream needs dcp_a2a_hip::kBlocks compute units (the caller's communicator checks its streams).
  static void
  run(const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView w_tiled,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView gate_span,
      int64_t gate_row_vecs,
      int64_t comm,
      const tvm::ffi::TensorView epochs,
#ifdef DCP_VPROJ_A2A_STAMPS
      const tvm::ffi::TensorView stamps,
#endif
      bool is_lse_base_on_e) {
    using namespace host;
    auto M = SymbolicSize{"M"};
    auto SM = SymbolicSize{"SM"};
    auto SH = SymbolicSize{"SH"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({M, kHeads, 512})  //
        .with_strides({SM, SH, 1})
        .with_dtype<__hip_bfloat16>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(a);
    TensorMatcher({kHeads, kColTiles, 16, 4, 16, 8})  //
        .with_dtype<__hip_bfloat16>()
        .with_device(device)
        .verify(w_tiled);
    TensorMatcher({M, kHeads})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(lse);
    TensorMatcher({M, kLocalHeads, kDim})  //
        .with_dtype<__hip_bfloat16>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    TensorMatcher({kBlocks})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(epochs);
    const int64_t m = M.unwrap();
    CHECK_HOST(m > 0 && m <= kMaxRows) << "rows must be in 1.." << kMaxRows << ", got " << m;
    const bool has_gate = gate_span.size(0) > 0;
    if (has_gate) {
      constexpr int64_t kRowVecs = kLocalHeads * kDataVecs;
      CHECK_HOST(gate_row_vecs >= kRowVecs) << "gate rows overlap";
      CHECK_HOST(gate_span.size(0) >= 8 * ((m - 1) * gate_row_vecs + kRowVecs)) << "gate_span is too short";
      CHECK_HOST(reinterpret_cast<uintptr_t>(gate_span.data_ptr()) % 16 == 0) << "gate must be 16B aligned";
    }
    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    CHECK_HOST(communicator->world_size_ == kWorld) << "needs 8 ranks";

    Params params{
        .a = static_cast<const __hip_bfloat16*>(a.data_ptr()),
        .w_tiled = static_cast<const __hip_bfloat16*>(w_tiled.data_ptr()),
        .lse = static_cast<const float*>(lse.data_ptr()),
        .out = static_cast<uint4*>(out.data_ptr()),
        .gate = has_gate ? static_cast<const uint4*>(gate_span.data_ptr()) : nullptr,
        .gate_row_vecs = gate_row_vecs,
        .inbox = {},
        .epochs = static_cast<int32_t*>(epochs.data_ptr()),
        .stride_a_m = SM.unwrap(),
        .stride_a_h = SH.unwrap(),
        .m = static_cast<int32_t>(m),
        .rank = communicator->rank_,
#ifdef DCP_VPROJ_A2A_STAMPS
        .stamps = static_cast<uint64_t*>(stamps.data_ptr()),
#endif
    };
    for (int i = 0; i < kWorld; ++i) {
      params.inbox[i] =
          reinterpret_cast<Inbox*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    const DLDevice dev = device.unwrap();
    if (m <= 16) {
      is_lse_base_on_e ? launch<1, true>(params, dev) : launch<1, false>(params, dev);
    } else {
      is_lse_base_on_e ? launch<2, true>(params, dev) : launch<2, false>(params, dev);
    }
  }
};

}  // namespace dcp_vproj_a2a_hip
}  // namespace sglang

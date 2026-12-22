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
using dcp_a2a_hip::pack_bf16x8;
using dcp_a2a_hip::unpack_bf16x8;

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

static_assert(kThreads == 1024 && kColTiles * kLines == 2 * kDataVecs);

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
// after the stamps: a count, then {head, row, lane, step, seen lo.y, lo.w, hi.y, hi.w, LSE flag, wanted flag} records
inline constexpr int kMissWords = 10;
inline constexpr int kMaxMisses = 64;
#endif

// Wave 0's time at point i, in timeline builds.
SGL_DEVICE void stamp([[maybe_unused]] const Params& p, [[maybe_unused]] int i) {
#ifdef DCP_VPROJ_A2A_STAMPS
  if (threadIdx.x == 0) p.stamps[blockIdx.x * kStamps + i] = __builtin_amdgcn_s_memrealtime();
#endif
}

// The next two functions are dcp_a2a_lse_kernel's arithmetic, operation for operation.
//
// Weights of the kWorld partials, exp(lse - max) over their sum. Lane r < kWorld brings rank r's
// sanitized LSE, the other lanes -inf; every lane gets every weight.
template <bool kIsBaseE>
SGL_DEVICE void lse_weights(float lse_lane, float weights[kWorld]) {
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
    const float wr = __shfl(w_lane, r, kWave);
    weights[r] = wr;
    weight_sum += wr;
  }
  const float inv_denom = 1.0f / fmaxf(weight_sum, 1.0f);
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    weights[r] *= inv_denom;
  }
}

// bf16(sigmoid) of eight gate elements.
SGL_DEVICE void gate_sigmoid(uint4 gate, float sv[8]) {
  float gvals[8];
  unpack_bf16x8(gate, gvals);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float sig = 1.0f / (1.0f + expf(-gvals[k]));
    sv[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(sig)) << 16);
  }
}

// Weighted sum of eight elements over the ranks in the order rank, rank + 1, ... (mod kWorld), times
// gate_sigmoid's sv. A zero weight skips its partial, so a rank with no key may hold NaN.
template <bool kHasGate>
SGL_DEVICE uint4 combine_partials(
    uint4 self_val, const uint4 rem[kWorld - 1], const float weights[kWorld], int rank, const float sv[8]) {
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  {
    const float wr = weights[rank];
    if (wr != 0.0f) {
      float vals[8];
      unpack_bf16x8(self_val, vals);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc[k] = fmaf(vals[k], wr, acc[k]);
      }
    }
  }
#pragma unroll
  for (int step = 1; step < kWorld; ++step) {
    const int r = (rank + step) & (kWorld - 1);
    const float wr = weights[r];
    if (wr != 0.0f) {
      float vals[8];
      unpack_bf16x8(rem[step - 1], vals);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        acc[k] = fmaf(vals[k], wr, acc[k]);
      }
    }
  }
  if constexpr (kHasGate) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float xv = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(acc[k])) << 16);
      acc[k] = xv * sv[k];
    }
  }
  return pack_bf16x8(acc);
}

// An ll_hip.cuh line stored at system scope. ll_store's nontemporal store is only used there for lines to
// other ranks; a block also sends its own rank lines that a block on another die polls while this one runs.
SGL_DEVICE void push_line(uint4* dst, uint32_t d0, uint32_t d1, uint32_t flag) {
#ifdef DCP_VPROJ_A2A_NT_STORE
  k3_ll::ll_store(dst, d0, d1, flag);
#else
  const k3_ll::llx_v4u v = {d0, flag, d1, flag};
  // s_nop: the compiler does not see that the store still reads v
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" : : "v"(dst), "v"(v) : "memory");
#endif
}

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
    const Params& p, int hl, int row, uint32_t flag, const uint4 lo[kWorld], const uint4 hi[kWorld], uint4 lse_line) {
  uint64_t* log = p.stamps + kBlocks * kStamps;
  const auto put = [&](int step, uint4 a, uint4 b) {
    const uint64_t at = atomicAdd(reinterpret_cast<unsigned long long*>(log), 1ULL);
    if (at >= static_cast<uint64_t>(kMaxMisses)) return;
    uint64_t* w = log + 1 + at * kMissWords;
    w[0] = hl, w[1] = row, w[2] = threadIdx.x % kWave, w[3] = step;
    w[4] = a.y, w[5] = a.w, w[6] = b.y, w[7] = b.w, w[8] = lse_line.y, w[9] = flag;
  };
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    if (!k3_ll::ll_ready(lo[step], hi[step], flag)) put(step, lo[step], hi[step]);
  }
  if (lse_line.y != flag || lse_line.w != flag) put(-1, lse_line, lse_line);
}
#endif

// Rows [row0, row0 + kRows) of local head hl, a row a wave, as soon as every rank's lines of the row are in.
template <int kRows, bool kIsBaseE, bool kHasGate>
SGL_DEVICE void combine_head(const Params& p, int hl, int row0, uint32_t flag) {
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int row = row0 + wave;
  if (wave >= kRows || row >= p.m) return;
  float sv[8];
  if constexpr (kHasGate) {
    // read and evaluated here, while the lines are on their way
    if (lane < kDataVecs) gate_sigmoid(p.gate[row * p.gate_row_vecs + hl * kDataVecs + lane], sv);
  }
  const int parity = static_cast<int>(flag & 1u);
  const Inbox& box = *p.inbox[p.rank];

  // Lane l < kDataVecs takes elements 8 l .. 8 l + 7 of every rank, lane r < kWorld rank r's LSE. The ranks
  // are taken in combine_partials' order: indexing by the rank itself would move the lines to scratch.
  uint4 lo[kWorld], hi[kWorld];
  uint4 lse_line = make_uint4(0u, flag, 0u, flag);
#ifdef DCP_VPROJ_A2A_STAMPS
  constexpr uint64_t kWaitTimeoutTicks = 200000000ULL;
#else
  // 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
  constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;
#endif
  const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  bool ready = lane >= kDataVecs;
  while (!ready) {
#pragma unroll
    for (int step = 0; step < kWorld; ++step) {
      const uint4* line = box.data[parity][hl][(p.rank + step) & (kWorld - 1)][lane >> 1][row] + (lane & 1) * 2;
      lo[step] = k3_ll::ll_load(line);
      hi[step] = k3_ll::ll_load(line + 1);
    }
    if (lane < kWorld) lse_line = k3_ll::ll_load(&box.lse[parity][hl][lane][row]);
    ready = lse_line.y == flag && lse_line.w == flag;
#pragma unroll
    for (int step = 0; step < kWorld; ++step) {
      ready = ready && k3_ll::ll_ready(lo[step], hi[step], flag);
    }
    if (!ready && (__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) {
#ifdef DCP_VPROJ_A2A_STAMPS
      record_misses(p, hl, row, flag, lo, hi, lse_line);
      break;
#else
      __builtin_trap();
#endif
    }
  }
  stamp(p, 3);

  float weights[kWorld];
  const float lse_lane =
      lane < kWorld ? dcp_a2a_hip::sanitize_lse(__uint_as_float(lse_line.x)) : -INFINITY;
  lse_weights<kIsBaseE>(lse_lane, weights);
  if (lane < kDataVecs) {
    const uint4 self_val = k3_ll::ll_payload(lo[0], hi[0]);
    uint4 rem[kWorld - 1];
#pragma unroll
    for (int step = 1; step < kWorld; ++step) {
      rem[step - 1] = k3_ll::ll_payload(lo[step], hi[step]);
    }
    p.out[(static_cast<int64_t>(row) * kLocalHeads + hl) * kDataVecs + lane] =
        combine_partials<kHasGate>(self_val, rem, weights, p.rank, sv);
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
  constexpr int kCombineRows = 4 * kMTiles;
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

// DCP8 V projection, exchange and LSE combine of an MLA decode step in one launch (wave64, gfx950), with the
// merge of split attention partials in front where the attention kernel split a row.
//
// Replaces, bit for bit, sparse_mla_decode_gfx950.py's _merge_kernel, the V projection (dsa_bmm96_hip.cuh's
// wvc_splitk4_kernel up to 24 rows, torch.bmm's GEMM past them) and dcp_a2a_hip.cuh's dcp_a2a_lse_kernel.
//   1. Two blocks a head merge the head's splits, project [M, 512] @ [512, 128] and store the result in the
//      head owner's uncached inbox (the own rank included).
//   2. When its stores are acknowledged, a block raises its flag at the owner. No barrier before the exchange.
//   3. The last blocks each wait for one local head's flags from every rank, weight its partials by their
//      LSE, sum and gate them.
// Every inbox access is at system scope. A nontemporal or plain load may keep hitting an old copy in the
// compute unit's L1, and a release or acquire fence would write back or invalidate the whole L2.
// A block waits only after it has pushed, and the waiting blocks have the highest indices: they are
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
inline constexpr int kIn = 512;
inline constexpr int kDim = 128;
inline constexpr int kKTiles = kIn / 32;                 // MFMA steps over K
inline constexpr int kHalves = 2;                        // blocks a head
inline constexpr int kColTiles = kDim / 16;              // 16-column MFMA tiles a head
inline constexpr int kBlockTiles = kColTiles / kHalves;  // of them in one block
inline constexpr int kWaves = 16;
inline constexpr int kThreads = kWaves * kWave;
inline constexpr int kBlocks = kHeads * kHalves;
inline constexpr int kMaxRows = 96;
inline constexpr int kMaxSplitRows = 32;                 // rows with a merge or a projection split over K
inline constexpr int kVals = 4;                          // elements a lane sends and combines, 8 bytes
inline constexpr int kRowLanes = kDim / kVals;
inline constexpr int kFlags = kWorld * kHalves;          // a head's
inline constexpr int kRowGroups = 5;                     // waiting blocks a local head
inline constexpr int kCombineBlocks = kLocalHeads * kRowGroups;

static_assert(kBlockTiles * 4 == kWaves && kRowLanes * 2 == kWave);
static_assert(kCombineBlocks <= dcp_a2a_hip::kBlocks);   // the compute units a launch stream is checked for
static_assert((kMaxRows + kRowGroups - 1) / kRowGroups * kRowLanes <= kThreads);

// A rank's inbox, a half for each launch parity: a rank one launch ahead writes the other half, and it
// cannot be two ahead because its own launch waits for every rank.
struct Inbox {
  // a wave's stores to [row][lane group] of its column tile are one contiguous run
  uint64_t data[2][kLocalHeads][kWorld][kColTiles][kMaxRows][16 / kVals];
  uint32_t lse[2][kLocalHeads][kWorld][kMaxRows];
  uint32_t flags[kLocalHeads][kFlags];  // [src rank * kHalves + half]
};

struct Params {
  const __hip_bfloat16* __restrict__ a;        // [M, kHeads, kIn]; unread when merging
  const float* __restrict__ partials;          // [M * splits, kHeads, kIn] when merging
  const __hip_bfloat16* __restrict__ w_tiled;  // dsa_bmm96_hip.py's tile_bmm96_weight
  const float* __restrict__ lse;               // [M, kHeads], or [M * splits, kHeads] when merging
  uint2* __restrict__ out;                     // [M, kLocalHeads, kRowLanes]
  const uint2* __restrict__ gate;              // optional [M, kLocalHeads * kRowLanes], rows gate_stride apart
  int64_t gate_stride;
  Inbox* inbox[kWorld];
  int32_t* __restrict__ epochs;  // [kBlocks], rank-local
  int64_t stride_a_m;
  int64_t stride_a_h;
  int32_t m;
  int32_t rank;
  bool base_e;
#ifdef DCP_VPROJ_A2A_STAMPS
  uint64_t* stamps;  // [kBlocks][kStamps], 100 MHz
#endif
};

#ifdef DCP_VPROJ_A2A_STAMPS
inline constexpr int kStamps = 6;
// after the stamps: a count, then {head, flag, 0, 0, seen, seen, wanted} records
inline constexpr int kMissWords = 7;
inline constexpr int kMaxMisses = 64;
#endif

// Wave 0's time at point i, in timeline builds.
SGL_DEVICE void stamp([[maybe_unused]] const Params& p, [[maybe_unused]] int i) {
#ifdef DCP_VPROJ_A2A_STAMPS
  if (threadIdx.x == 0) p.stamps[blockIdx.x * kStamps + i] = __builtin_amdgcn_s_memrealtime();
#endif
}

template <class T>
SGL_DEVICE void store_sys(T* dst, T v) {
  __hip_atomic_store(dst, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <class T>
SGL_DEVICE T load_sys(const T* src) {
  return __hip_atomic_load(src, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Waits for the acknowledgement of the wave's stores.
SGL_DEVICE void wait_stores() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0x0f70);  // vmcnt(0), other counters untouched
  asm volatile("" ::: "memory");
}

// ---- merge: _merge_kernel's arithmetic as Triton compiles it

template <int kSplits>
struct SplitWeights {
  float w[kSplits];
  float max;
  float denom;
};

template <int kSplits>
SGL_DEVICE SplitWeights<kSplits> split_weights(const Params& p, int row, int h) {
  SplitWeights<kSplits> r;
  float l[kSplits];
  r.max = -INFINITY;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const float v = p.lse[(static_cast<int64_t>(row) * kSplits + s) * kHeads + h];
    l[s] = v < -1e30f ? -INFINITY : v;
  }
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    r.max = __builtin_fmaxf(r.max, l[s]);
  }
  float sum[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    r.w[s] = l[s] == -INFINITY ? 0.0f : __builtin_exp2f((l[s] - r.max) * 0x1.715476p+0f);
    sum[s] = r.w[s];
  }
  // tl.sum's tree: splits kSplits / 2 apart first
#pragma unroll
  for (int d = kSplits / 2; d >= 1; d /= 2) {
#pragma unroll
    for (int s = 0; s < d; ++s) {
      sum[s] += sum[s + d];
    }
  }
  r.denom = sum[0];
  return r;
}

// Element-wise sum over the splits: a Triton thread holds every second split, pairs of them two apart.
template <int kSplits>
SGL_DEVICE float merge_value(const float v[kSplits], const SplitWeights<kSplits>& s) {
  // Triton keeps two splits' products apart; only the fused ones written below may be fused
#pragma clang fp contract(off)
  float part[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    if constexpr (kSplits == 2) {
      part[e] = s.w[e] * v[e];
    } else {
      const auto pair = [&](int i) {
        return fmaf(v[i], s.w[i], v[i + 2] * s.w[i + 2]);
      };
      part[e] = pair(e);
      if constexpr (kSplits == 8) part[e] += pair(e + 4);
    }
  }
  return s.denom > 0.0f ? (part[0] + part[1]) / s.denom : 0.0f;
}

// ---- projection

template <int kSplitK, int kSplits>
struct Lds {
  // the K pieces' accumulators, then the merged rows, bf16
  float acc[kSplitK > 1 ? kWaves : 1][kMaxSplitRows / 16][kWave][4];
  uint64_t x[kSplits > 1 ? kMaxSplitRows : 1][kIn / 4];
};

// The merged rows' K piece of this wave, into the block's LDS: the four waves of a K piece take every fourth row.
template <int kSplits, class L>
SGL_DEVICE void merge_rows(const Params& p, int h, L& lds) {
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int piece = (wave % 4) * (kIn / 4);
  for (int row = wave / 4 + (lane >> 4) * 4; row < p.m; row += 16) {
    const SplitWeights<kSplits> s = split_weights<kSplits>(p, row, h);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = piece + ((lane & 15) + 16 * j) * 4;
      float4 v[kSplits];
#pragma unroll
      for (int i = 0; i < kSplits; ++i) {
        const int64_t part = (static_cast<int64_t>(row) * kSplits + i) * kHeads + h;
        v[i] = *reinterpret_cast<const float4*>(p.partials + part * kIn + c);
      }
      uint32_t word[2] = {0u, 0u};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float parts[kSplits];
#pragma unroll
        for (int i = 0; i < kSplits; ++i) {
          parts[i] = (&v[i].x)[e];
        }
        word[e / 2] |= static_cast<uint32_t>(float_to_bf16_rne(merge_value<kSplits>(parts, s))) << (16 * (e % 2));
      }
      lds.x[row][c / 4] = word[0] | (static_cast<uint64_t>(word[1]) << 32);
    }
  }
}

// Four bf16 columns a lane of a 16-row tile, to the head owner's inbox.
SGL_DEVICE void push_tile(const Params& p, Inbox& box, int parity, int hl, int nb, int mt, const float v[4]) {
  const int lane = threadIdx.x % kWave;
  const int row = mt * 16 + (lane & 15);
  if (row >= p.m) return;
  uint64_t word = 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const __hip_bfloat16 b = __float2bfloat16(v[r]);
    word |= static_cast<uint64_t>(reinterpret_cast<const uint16_t&>(b)) << (16 * r);
  }
  store_sys(&box.data[parity][hl][p.rank][nb][row][lane >> 4], word);
}

template <int kSplitK, int kSplits, class L>
SGL_DEVICE void project_and_push(const Params& p, int h, int half, int parity, L& lds) {
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int nb = half * kBlockTiles + wave / 4;
  const int r16 = lane & 15;
  const int k_grp = lane >> 4;
  const int hl = h % kLocalHeads;
  const int tiles = (p.m + 15) / 16;
  Inbox& box = *p.inbox[h / kLocalHeads];
  const bf16x8* w = reinterpret_cast<const bf16x8*>(p.w_tiled) + ((static_cast<int64_t>(h) * kColTiles + nb) * kKTiles) * 64 + lane;

  // eight elements of row m_idx at K tile k
  const auto load_a = [&](int m_idx, int k) {
    bf16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
    if (m_idx < p.m) {
      if constexpr (kSplits > 1) {
        v = *reinterpret_cast<const bf16x8*>(&lds.x[m_idx][k * 8 + k_grp * 2]);
      } else {
        v = *reinterpret_cast<const bf16x8*>(p.a + m_idx * p.stride_a_m + h * p.stride_a_h + k * 32 + k_grp * 8);
      }
    }
    return v;
  };

  if constexpr (kSplitK == 4) {
    const int piece = wave % 4;
    bf16x8 wk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wk[i] = w[(piece * 4 + i) * 64];
    }
    if constexpr (kSplits > 1) {
      merge_rows<kSplits>(p, h, lds);
      k3_ll::lds_barrier();
    }
#pragma unroll
    for (int mt = 0; mt < kMaxSplitRows / 16; ++mt) {
      if (mt >= tiles) break;
      fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
      bf16x8 a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = load_a(mt * 16 + r16, piece * 4 + i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wk[i], a[i], acc, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        lds.acc[wave][mt][lane][r] = acc[r];
      }
    }
    k3_ll::lds_barrier();
    stamp(p, 1);
    if (piece == 0) {
      for (int mt = 0; mt < tiles; ++mt) {
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          v[r] = lds.acc[wave][mt][lane][r] + lds.acc[wave + 1][mt][lane][r] + lds.acc[wave + 2][mt][lane][r] +
                 lds.acc[wave + 3][mt][lane][r];
        }
        push_tile(p, box, parity, hl, nb, mt, v);
      }
    }
  } else {
    static_assert(kSplitK == 1);
    if constexpr (kSplits > 1) {
      merge_rows<kSplits>(p, h, lds);
      k3_ll::lds_barrier();
    }
    for (int mt = wave % 4; mt < tiles; mt += 4) {
      fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int k = 0; k < kKTiles; k += 4) {
        bf16x8 wk[4], a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wk[i] = w[(k + i) * 64];
          a[i] = load_a(mt * 16 + r16, k + i);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wk[i], a[i], acc, 0, 0, 0);
        }
      }
      const float v[4] = {acc[0], acc[1], acc[2], acc[3]};
      push_tile(p, box, parity, hl, nb, mt, v);
    }
    stamp(p, 1);
  }
  if (half == 0 && wave == 1) {
    for (int row = lane; row < p.m; row += kWave) {
      float v;
      if constexpr (kSplits > 1) {
        const SplitWeights<kSplits> s = split_weights<kSplits>(p, row, h);
        v = s.denom > 0.0f ? s.max + __builtin_logf(s.denom) : -INFINITY;
      } else {
        v = p.lse[static_cast<int64_t>(row) * kHeads + h];
      }
      store_sys(&box.lse[parity][hl][p.rank][row], __float_as_uint(v));
    }
  }
}

// ---- combine: dcp_a2a_lse_kernel's arithmetic, on four elements a lane

SGL_DEVICE void unpack_bf16x4(uint2 v, float out[4]) {
  out[0] = __uint_as_float(v.x << 16);
  out[1] = __uint_as_float(v.x & 0xFFFF0000u);
  out[2] = __uint_as_float(v.y << 16);
  out[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

// bf16(sigmoid) of four gate elements.
SGL_DEVICE void gate_sigmoid(uint2 gate, float sv[4]) {
  float g[4];
  unpack_bf16x4(gate, g);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float sig = 1.0f / (1.0f + expf(-g[k]));
    sv[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(sig)) << 16);
  }
}

// Weights exp(lse - max) over their sum, indexed by rank; the sum is in rank order.
SGL_DEVICE void lse_weights(const float lse[kWorld], bool base_e, float weights[kWorld]) {
  float top = -INFINITY;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    top = fmaxf(top, lse[r]);
  }
  if (top == -INFINITY) {
    top = 0.0f;
  }
  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const float centered = lse[r] - top;
    weights[r] = isfinite(lse[r]) ? (base_e ? expf(centered) : exp2f(centered)) : 0.0f;
    sum += weights[r];
  }
  const float inv = 1.0f / fmaxf(sum, 1.0f);
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    weights[r] *= inv;
  }
}

#ifdef DCP_VPROJ_A2A_STAMPS
SGL_DEVICE void record_miss(const Params& p, int hl, int i, uint32_t seen, uint32_t flag) {
  uint64_t* log = p.stamps + kBlocks * kStamps;
  const uint64_t at = atomicAdd(reinterpret_cast<unsigned long long*>(log), 1ULL);
  if (at >= static_cast<uint64_t>(kMaxMisses)) return;
  uint64_t* w = log + 1 + at * kMissWords;
  w[0] = hl, w[1] = i, w[2] = 0, w[3] = (i / kHalves - p.rank + kWorld) % kWorld, w[4] = seen, w[5] = seen, w[6] = flag;
}
#endif

// Rows [row0, row0 + rows) of local head hl, two a wave, once every rank's blocks have pushed the head.
template <bool kHasGate>
SGL_DEVICE void combine_head(const Params& p, int hl, int row0, int rows, uint32_t flag) {
  const int lane = threadIdx.x % kRowLanes;
  const int slot = threadIdx.x / kRowLanes;
  const int row = row0 + slot;
  const bool mine = slot < rows && row < p.m;
  const int64_t col = static_cast<int64_t>(hl) * kRowLanes + lane;
  float sv[4];
  if constexpr (kHasGate) {
    // read and evaluated here, while the partials are on their way
    if (mine) gate_sigmoid(p.gate[row * p.gate_stride + col], sv);
  }
  const int parity = static_cast<int>(flag & 1u);
  const Inbox& box = *p.inbox[p.rank];
  if (threadIdx.x < kFlags) {
#ifdef DCP_VPROJ_A2A_STAMPS
    constexpr uint64_t kWaitTimeoutTicks = 50000000ULL;
#else
    // 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
    constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;
#endif
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    uint32_t seen;
    while (static_cast<int32_t>((seen = load_sys(&box.flags[hl][threadIdx.x])) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) {
#ifdef DCP_VPROJ_A2A_STAMPS
        record_miss(p, hl, threadIdx.x, seen, flag);
        break;
#else
        __builtin_trap();
#endif
      }
    }
  }
  k3_ll::lds_barrier();
  stamp(p, 3);
  if (!mine) return;

  float lse[kWorld], weights[kWorld];
  uint64_t part[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    lse[r] = __uint_as_float(load_sys(&box.lse[parity][hl][r][row]));
  }
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    part[step] = load_sys(&box.data[parity][hl][(p.rank + step) & (kWorld - 1)][lane >> 2][row][lane & 3]);
  }
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    lse[r] = dcp_a2a_hip::sanitize_lse(lse[r]);
  }
  lse_weights(lse, p.base_e, weights);

  // In the order rank, rank + 1, ... A zero weight skips its partial, so a rank with no key may hold NaN; the
  // skip is a select, which keeps acc's bits and needs no branch.
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    float w = weights[0];
#pragma unroll
    for (int r = 1; r < kWorld; ++r) {
      w = ((p.rank + step) & (kWorld - 1)) == r ? weights[r] : w;
    }
    float v[4];
    unpack_bf16x4(make_uint2(static_cast<uint32_t>(part[step]), static_cast<uint32_t>(part[step] >> 32)), v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float next = fmaf(v[k], w, acc[k]);
      acc[k] = w != 0.0f ? next : acc[k];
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
  p.out[static_cast<int64_t>(row) * kLocalHeads * kRowLanes + col] =
      make_uint2(half_word[0] | (half_word[1] << 16), half_word[2] | (half_word[3] << 16));
}

template <int kSplitK, int kSplits, bool kHasGate>
__global__ __launch_bounds__(kThreads) void vproj_a2a_kernel(const Params p) {
  __shared__ Lds<kSplitK, kSplits> lds;
  const int bid = blockIdx.x;
  const int h = bid / kHalves;
  const int half = bid % kHalves;
  const uint32_t flag = k3_ll::next_flag(p.epochs, bid);
  stamp(p, 0);

  project_and_push<kSplitK, kSplits>(p, h, half, static_cast<int>(flag & 1u), lds);
  wait_stores();
  k3_ll::lds_barrier();
  if (threadIdx.x == 0) {
    store_sys(&p.inbox[h / kLocalHeads]->flags[h % kLocalHeads][p.rank * kHalves + half], flag);
  }
  stamp(p, 2);

  const int c = bid - (kBlocks - kCombineBlocks);
  if (c >= 0) {
    const int rows = (p.m + kRowGroups - 1) / kRowGroups;
    combine_head<kHasGate>(p, c % kLocalHeads, (c / kLocalHeads) * rows, rows, flag);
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

  template <int kSplitK, int kSplits>
  static void launch(const Params& params, DLDevice device) {
    const dim3 grid(kBlocks);
    const dim3 block(kThreads);
    if (params.gate != nullptr) {
      host::LaunchKernel(grid, block, device)(vproj_a2a_kernel<kSplitK, kSplits, true>, params);
    } else {
      host::LaunchKernel(grid, block, device)(vproj_a2a_kernel<kSplitK, kSplits, false>, params);
    }
  }

  // a: [M, 96, 512] bf16 and lse [M, 96] with splits == 1; the attention kernel's fp32 partials
  //    [M * splits, 96, 512] and [M * splits, 96] otherwise.
  // split_k: 4 for dsa_bmm96_wvc's order of operations, 1 for torch.bmm's.
  // gate_span: the gate's elements from its first row to its last, rows gate_row_vecs uint4 apart; empty for no gate.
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
      bool is_lse_base_on_e,
      int64_t splits,
      int64_t split_k) {
    using namespace host;
    auto R = SymbolicSize{"R"};
    auto M = SymbolicSize{"M"};
    auto SM = SymbolicSize{"SM"};
    auto SH = SymbolicSize{"SH"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    if (splits > 1) {
      TensorMatcher({R, kHeads, kIn})  //
          .with_dtype<float>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(a);
    } else {
      TensorMatcher({R, kHeads, kIn})  //
          .with_strides({SM, SH, 1})
          .with_dtype<__hip_bfloat16>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(a);
    }
    TensorMatcher({kHeads, kColTiles, kKTiles, 4, 16, 8})  //
        .with_dtype<__hip_bfloat16>()
        .with_device(device)
        .verify(w_tiled);
    TensorMatcher({R, kHeads})  //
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
    CHECK_HOST(R.unwrap() == m * splits) << "partials must hold M * splits rows";
    CHECK_HOST(m > 0 && m <= (split_k == 1 && splits == 1 ? kMaxRows : kMaxSplitRows)) << "too many rows: " << m;
    CHECK_HOST(splits == 1 || is_lse_base_on_e) << "the merge writes a natural-log LSE";
    const bool has_gate = gate_span.size(0) > 0;
    if (has_gate) {
      constexpr int64_t kRowVecs = kLocalHeads * kDim / 8;
      CHECK_HOST(gate_row_vecs >= kRowVecs) << "gate rows overlap";
      CHECK_HOST(gate_span.size(0) >= 8 * ((m - 1) * gate_row_vecs + kRowVecs)) << "gate_span is too short";
      CHECK_HOST(reinterpret_cast<uintptr_t>(gate_span.data_ptr()) % 16 == 0) << "gate must be 16B aligned";
    }
    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    CHECK_HOST(communicator->world_size_ == kWorld) << "needs 8 ranks";

    Params params{
        .a = splits > 1 ? nullptr : static_cast<const __hip_bfloat16*>(a.data_ptr()),
        .partials = splits > 1 ? static_cast<const float*>(a.data_ptr()) : nullptr,
        .w_tiled = static_cast<const __hip_bfloat16*>(w_tiled.data_ptr()),
        .lse = static_cast<const float*>(lse.data_ptr()),
        .out = static_cast<uint2*>(out.data_ptr()),
        .gate = has_gate ? static_cast<const uint2*>(gate_span.data_ptr()) : nullptr,
        .gate_stride = 2 * gate_row_vecs,
        .inbox = {},
        .epochs = static_cast<int32_t*>(epochs.data_ptr()),
        .stride_a_m = splits > 1 ? 0 : SM.unwrap(),
        .stride_a_h = splits > 1 ? 0 : SH.unwrap(),
        .m = static_cast<int32_t>(m),
        .rank = communicator->rank_,
        .base_e = is_lse_base_on_e,
#ifdef DCP_VPROJ_A2A_STAMPS
        .stamps = static_cast<uint64_t*>(stamps.data_ptr()),
#endif
    };
    for (int i = 0; i < kWorld; ++i) {
      params.inbox[i] =
          reinterpret_cast<Inbox*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    const DLDevice dev = device.unwrap();
    CHECK_HOST(split_k == 1 || split_k == 4) << "split_k must be 1 or 4";
    const auto go = [&]<int kSplits>() {
      split_k == 1 ? launch<1, kSplits>(params, dev) : launch<4, kSplits>(params, dev);
    };
    switch (splits) {
      case 1:
        return go.template operator()<1>();
      case 2:
        return go.template operator()<2>();
      case 4:
        return go.template operator()<4>();
      case 8:
        return go.template operator()<8>();
      default:
        CHECK_HOST(false) << "splits must be 1, 2, 4 or 8, got " << splits;
    }
  }
};

}  // namespace dcp_vproj_a2a_hip
}  // namespace sglang

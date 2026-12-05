// DCP8 sparse-attention top-2048 on AMD: exchange, global select and local compaction in one launch.
//
// After dcp_topk_hip.cuh's local step, one 1024-thread block per query row publishes the rank's
// 2048 candidate scores in IPC memory, crosses one barrier with the 7 peers, pulls their scores
// over XGMI, selects the global top-2048 as dcp_global_slots_kernel does, and writes the rank's own
// winners as local KV slots compacted to the front (-1 after) with their count. It replaces the
// all-gather, dcp_global_slots_kernel and the localize-compact launch.
//
// The barrier is rank-wide, not per block: block 0 releases the rank's flag once every block has
// published, and every block waits on the peers' flags. Flags and IPC memory are those of
// dcp_a2a_hip.cuh: uncached words after its own in aiter CustomAllreduce's meta tail, and a region
// after its data. Two halves alternate by the flag's parity, so a rank that runs ahead never
// overwrites scores a peer still reads. Every block must be resident at once (rows <= CUs).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "dcp_topk_hip.cuh"
#include <cstdint>
#include <custom_all_reduce.cuh>

namespace sglang {

namespace dcp_topk_gather_hip_detail {

using namespace dcp_topk_hip_detail;

inline constexpr int kWorld = 8;
inline constexpr int kMaxRows = 64;
inline constexpr int64_t kHalfScores = int64_t{kMaxRows} * kTopK;
// dcp_a2a_hip.cuh's flags are the first 64 blocks x 8 ranks words of the tail
inline constexpr int kFlagBase = 64 * kWorld;
// 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
inline constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;

struct Params {
  const float* __restrict__ scores;       // [rows, kTopK] this rank's local candidates
  const int32_t* __restrict__ positions;  // [rows, kTopK] their global positions
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  int32_t* __restrict__ out;      // [rows, kTopK]
  int32_t* __restrict__ out_len;  // [rows]
  float* data[kWorld];            // cached IPC: [2 halves][kMaxRows][kTopK]
  uint32_t* flags[kWorld];        // uncached IPC: [kWorld] words per rank
  int32_t* __restrict__ state;    // rank-local {epoch, rows published in this launch}
  int32_t rows;
  int32_t rank;
  int32_t span;
};

SGL_DEVICE uint32_t next_flag(int32_t epoch) {
  const uint32_t f = static_cast<uint32_t>(epoch) + 1u;
  return f == 0u ? 2u : f;
}

// Exclusive scans of three counts in thread order, 16 bits each (a block holds at most 32768
// keys); *tb is the second count's total.
SGL_DEVICE void block_exclusive_scan3(
    uint32_t a, uint32_t b, uint32_t c, Smem& sm, uint32_t* oa, uint32_t* ob, uint32_t* oc, uint32_t* tb) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const uint64_t v = a | (static_cast<uint64_t>(b) << 16) | (static_cast<uint64_t>(c) << 32);
  uint64_t x = v;
#pragma unroll
  for (int o = 1; o < 64; o <<= 1) {
    const uint64_t y = __shfl_up(x, o);
    if (lane >= o) x += y;
  }
  if (lane == 63) {
    sm.wave_sum[wave] = static_cast<uint32_t>(x);
    sm.wave_sum_b[wave] = static_cast<uint32_t>(x >> 32);
  }
  lds_barrier();
  uint64_t base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const uint64_t s = sm.wave_sum[w] | (static_cast<uint64_t>(sm.wave_sum_b[w]) << 32);
    base += w < wave ? s : 0u;
    total += s;
  }
  const uint64_t ex = base + x - v;
  *oa = static_cast<uint32_t>(ex) & 0xFFFFu;
  *ob = static_cast<uint32_t>(ex >> 16) & 0xFFFFu;
  *oc = static_cast<uint32_t>(ex >> 32) & 0xFFFFu;
  *tb = static_cast<uint32_t>(total >> 16) & 0xFFFFu;
}

__global__ __launch_bounds__(kThreads) void dcp_topk_gather_kernel(const Params p) {
  using Keys = CandidateKeys<kWorld>;
  constexpr int kPerRank = kTopK / kThreads;
  static_assert(Keys::kPer == kWorld * kPerRank, "a thread holds kPerRank scores of every rank");
  __shared__ Smem sm;
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const uint32_t flag = next_flag(p.state[0]);
  const int64_t off = static_cast<int64_t>(flag & 1u) * kHalfScores + static_cast<int64_t>(row) * kTopK;
  const float* own = p.scores + static_cast<int64_t>(row) * kTopK;

  float* pub = p.data[p.rank] + off;
#pragma unroll
  for (int i = 0; i < kPerRank; ++i)
    pub[i * kThreads + tid] = own[i * kThreads + tid];
  // every wave's stores are out before the block counts as published
  __syncthreads();
  if (tid == 0) {
    // system-scope release: each XCD has its own L2, and block 0's release below writes back
    // only the scores of blocks on its XCD
    __hip_atomic_fetch_add(&p.state[1], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (row == 0) {
      const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
      while (__hip_atomic_load(&p.state[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != p.rows) {
        if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) __builtin_trap();
      }
      __hip_atomic_store(&p.state[1], 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  if (row == 0) __syncthreads();
  if (tid < kWorld && tid != p.rank) {
    if (row == 0)
      __hip_atomic_store(&p.flags[tid][kFlagBase + p.rank], flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t* fp = &p.flags[p.rank][kFlagBase + tid];
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (static_cast<int32_t>(__hip_atomic_load(fp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) __builtin_trap();
    }
  }
  __syncthreads();

  // all pulls are issued before any is used, so the 7 links overlap in one round trip
  const int len = p.global_lens[row];
  float raw[Keys::kPer];
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    raw[j] = r == p.rank ? own[e] : p.data[r][off + e];
  }
  Keys keys;
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    // a rank holds positions r, r + world, ...; entries past its count are undefined
    const int n = min((len + kWorld - 1 - r) / kWorld, kTopK);
    keys.key[j] = 0;
    if (e < n) {
      keys.key[j] = ordered_key(raw[j]);
      keys.valid |= 1u << j;
    }
  }
  uint32_t nvalid;
  const Threshold t = select_threshold(keys, nvalid, sm);

  // dcp_global_slots_kernel's winners in its order (keys above the threshold, then the first
  // `remaining` at it, both in thread order), of which only this rank's are written, densely
  uint32_t equal = 0, own_greater = 0, own_equal = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    const bool mine = j / kPerRank == p.rank;
    equal += m == t.prefix;
    own_greater += mine && m > t.prefix;
    own_equal += mine && m == t.prefix;
  });
  uint32_t oe, og, oo, total_own_greater;
  block_exclusive_scan3(equal, own_greater, own_equal, sm, &oe, &og, &oo, &total_own_greater);
  const int32_t* pt = p.page_table + static_cast<int64_t>(row) * p.page_table_stride;
  const int32_t* pos = p.positions + static_cast<int64_t>(row) * kTopK;
  int32_t* o = p.out + static_cast<int64_t>(row) * kTopK;
  const auto local_slot = [&](int j) {
    const int g = pos[(j % kPerRank) * kThreads + tid];
    return (pt[g / p.span] * p.span + g % p.span) / kWorld;
  };
  uint32_t taken = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    const bool mine = j / kPerRank == p.rank;
    if (m > t.prefix) {
      if (mine) o[og++] = local_slot(j);
    } else if (m == t.prefix) {
      if (mine) {
        if (oe < t.remaining) {
          o[total_own_greater + oo] = local_slot(j);
          ++taken;
        }
        ++oo;
      }
      ++oe;
    }
  });
  taken = wave_sum(taken);
  if ((tid & 63) == 0) sm.wave_min[tid >> 6] = taken;
  lds_barrier();
  int count = static_cast<int>(total_own_greater);
#pragma unroll
  for (int w = 0; w < kWaves; ++w)
    count += static_cast<int>(sm.wave_min[w]);
  for (int e = count + tid; e < kTopK; e += kThreads)
    o[e] = -1;
  if (tid == 0) {
    p.out_len[row] = count;
    // every block has read the epoch: block 0 released only after all of them published
    if (row == 0) p.state[0] = static_cast<int32_t>(flag);
  }
}

}  // namespace dcp_topk_gather_hip_detail

struct DcpTopkGatherHip {
  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView out_len,
      const int64_t comm,
      const tvm::ffi::TensorView data_ptrs,
      const int64_t data_offset,
      const tvm::ffi::TensorView state,
      const int64_t span) {
    using namespace host;
    using namespace dcp_topk_gather_hip_detail;
    const int64_t rows = out.size(0);
    RuntimeCheck(rows >= 1 && rows <= kMaxRows, "rows out of the DCP top-k IPC buffer range");
    RuntimeCheck(
        scores.size(0) == rows && scores.size(1) == kTopK && scores.is_contiguous(),
        "scores must be this rank's dense [rows, 2048]");
    RuntimeCheck(
        positions.size(0) == rows && positions.size(1) == kTopK && positions.is_contiguous(),
        "positions must be this rank's dense [rows, 2048]");
    RuntimeCheck(global_lens.size(0) >= rows, "one length per row");
    RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= rows, "page table rows must be contiguous");
    RuntimeCheck(out.size(1) == kTopK && out.is_contiguous(), "out must be a dense [rows, 2048]");
    RuntimeCheck(out_len.size(0) == rows && out_len.is_contiguous(), "one count per row");
    RuntimeCheck(data_ptrs.size(0) == kWorld, "one IPC pointer per rank");
    RuntimeCheck(state.size(0) == 2, "state must be {epoch, published}");
    RuntimeCheck(data_offset >= 0 && data_offset % 4 == 0, "data_offset must be a float offset");

    const DLDevice dev = out.device();
    int cu_count = 0;
    RuntimeCheck(
        hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev.device_id) == hipSuccess &&
            cu_count >= rows,
        "DCP top-k gather needs every row's block resident at once");

    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    RuntimeCheck(communicator->world_size_ == kWorld, "DCP top-k gather requires world_size == 8");

    const auto* dptrs = static_cast<const int64_t*>(data_ptrs.data_ptr());
    Params params{
        .scores = static_cast<const float*>(scores.data_ptr()),
        .positions = static_cast<const int32_t*>(positions.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .out_len = static_cast<int32_t*>(out_len.data_ptr()),
        .data = {},
        .flags = {},
        .state = static_cast<int32_t*>(state.data_ptr()),
        .rows = static_cast<int32_t>(rows),
        .rank = communicator->rank_,
        .span = static_cast<int32_t>(span),
    };
    for (int i = 0; i < kWorld; ++i) {
      params.data[i] = reinterpret_cast<float*>(reinterpret_cast<char*>(dptrs[i]) + data_offset);
      params.flags[i] =
          reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, dev)(dcp_topk_gather_kernel, params);
  }
};

}  // namespace sglang

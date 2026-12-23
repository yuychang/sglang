// Where an aiter CustomAllreduce keeps its scratch: behind the Signal of every rank's meta buffer, uncached device
// memory exchanged over IPC.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <custom_all_reduce.cuh>  // AITER csrc/include: CustomAllreduce, Signal

namespace sglang {
namespace k3_ll {

struct AiterScratch {
  // addresses [world_size] int64 on the host := every rank's scratch as this process maps it.
  static void run(int64_t comm, const tvm::ffi::TensorView addresses) {
    using namespace host;
    const auto* communicator = reinterpret_cast<const aiter::CustomAllreduce*>(comm);
    TensorMatcher({communicator->world_size_}).with_dtype<int64_t>().with_device<kDLCPU>().verify(addresses);
    for (int i = 0; i < communicator->world_size_; ++i) {
      static_cast<int64_t*>(addresses.data_ptr())[i] =
          reinterpret_cast<int64_t>(communicator->sg_.signals[i]) + static_cast<int64_t>(sizeof(aiter::Signal));
    }
  }
};

}  // namespace k3_ll
}  // namespace sglang

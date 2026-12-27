// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Aligned four-rank FP16 rows, through pinned host memory only.
#include "comm/host_sum.hpp"
#include "comm/host_sum_rows.cuh"
#include "comm/nvlink_comm_common.cuh"
#include "comm/rs_ag_order.cuh"

namespace onecat::comm {

struct HostRelay {
  host_sum::Pages* pages = nullptr;
  std::unique_ptr<host_sum::Service> worker;

  ~HostRelay() {
    worker.reset();
    if (pages) (void)cudaFreeHost(pages);
  }
};

bool host_sum::read_phase(OnecatComm comm, uint32_t& phase) noexcept {
  if (!comm || !comm->p2p_group) return false;
  const auto& relay = comm->p2p_group->copy_path.relay;
  if (!relay) return false;
  phase = __atomic_load_n(&relay->pages->slots[0].reply.word, __ATOMIC_ACQUIRE);
  return true;
}

uint64_t host_sum::completed_bulk(OnecatComm comm) noexcept {
  return comm->p2p_group->copy_path.bulk_completions[comm->rank];
}

void host_sum::timing::observe_worker(OnecatComm comm, WorkerLog* log) {
  auto& relay = *comm->p2p_group->copy_path.relay;
  relay.worker.reset();  // joins the sole writer before a log can be inspected
  relay.worker = std::make_unique<host_sum::Service>(*relay.pages, log);
}

namespace {
using host_sum::kSlots;
using host_sum::kWords;
static_assert(kWords == 8 * kThreadsPerBlock && kSlots == 8);
static_assert(sizeof(host_sum::Flag) == 128 && sizeof(host_sum::Packet) == 21120);

// A 4 KiB row per block, eight independent slots. At a new use of a slot, each
// rank first reads the previous reply. It cannot change until all four ranks
// publish their next row. A slow reader thus protects the previous result.
// Ready/reply are distinct naturally aligned single-writer words. There is no
// cross-device atomic RMW and no dependence on another block of this device.
__global__ __launch_bounds__(256, 8) void host_sum_rows_kernel(
    const P2PDevTable* tbl, host_sum::Pages* pages, const uint4* src, uint4* dst,
    int rank, unsigned rows) {
  host_sum::exchange_rows<false>(tbl, pages, src, dst, rank, rows, nullptr);
}
}  // namespace

OnecatStatus host_sum_rows(OnecatComm comm, const void* send, void* recv,
                           size_t count, OnecatStream stream) {
  auto& g = *comm->p2p_group;
  const int self = comm->rank;
  if (g.copy_path.failed[self] || __atomic_load_n(g.abort_word, __ATOMIC_ACQUIRE)) {
    detail::set_last_error("host sum: group failed or aborted");
    return ONECAT_ERR_COMM;
  }
  if (!rs_ag_vectorised(send, recv)) {
    // Other ranks can already be polling in this kernel. Wake them even
    // when a native caller has no engine worker to abort the group.
    (void)p2p_abort(comm);
    detail::set_last_error("host sum: expected aligned FP16 rows");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto cu_stream = detail::unwrap_stream(stream);
  auto* pages = static_cast<host_sum::Pages*>(g.copy_path.host_sum[self]);
  const unsigned rows = static_cast<unsigned>(count / kWords);
  host_sum_rows_kernel<<<std::min(rows, kSlots), kThreadsPerBlock, 0, cu_stream>>>(
      g.dev_tables[self], pages, static_cast<const uint4*>(send), static_cast<uint4*>(recv),
      self, rows);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess) (void)p2p_abort(comm);
  return detail::check_cuda(error, "host_sum_rows_kernel");
}

}  // namespace onecat::comm

extern "C" bool onecat_comm_host_sum_active(OnecatComm comm) {
  return comm && comm->p2p_group && comm->p2p_group->copy_path.host_sum[comm->rank] != nullptr;
}

extern "C" bool onecat_comm_host_sum_long_active(OnecatComm comm) {
  return comm && comm->p2p_group && comm->p2p_group->copy_path.host_sum_long[comm->rank];
}

extern "C" OnecatStatus onecat_comm_set_host_sum(OnecatComm comm, bool enabled) {
  return onecat_comm_set_host_sum_routes(comm, enabled, enabled);
}

extern "C" OnecatStatus onecat_comm_set_host_sum_routes(OnecatComm comm, bool short_sums,
                                                        bool long_sums) {
  using namespace onecat::comm;
  if (onecat_comm_route(comm) != ONECAT_COMM_ROUTE_HOST || comm->world_size != 4 ||
      !host_sum::available()) {
    onecat::detail::set_last_error("host sum requires four host-mapped ranks and AVX/F16C");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& cp = comm->p2p_group->copy_path;
  auto& mapping = cp.host_sum[comm->rank];
  if (!short_sums) {
    mapping = nullptr;
    cp.host_sum_long[comm->rank] = long_sums;
    return ONECAT_OK;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaFuncAttributes attr{};
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, host_sum_rows_kernel));
  std::lock_guard<std::mutex> lock(cp.relay_mu);
  if (!cp.relay) {
    try {
      auto relay = std::make_shared<HostRelay>();
      void* raw = nullptr;
      ONECAT_CUDA_CHECK(cudaHostAlloc(&raw, sizeof(host_sum::Pages),
                                      cudaHostAllocMapped | cudaHostAllocPortable));
      relay->pages = new (raw) host_sum::Pages{};
      relay->worker = std::make_unique<host_sum::Service>(*relay->pages);
      cp.relay = std::move(relay);
    } catch (const std::bad_alloc&) {
      onecat::detail::set_last_error("host sum: cannot allocate the relay");
      return ONECAT_ERR_OOM;
    } catch (const std::system_error& e) {
      onecat::detail::set_last_error("host sum: cannot start the CPU worker: %s", e.what());
      return ONECAT_ERR_INTERNAL;
    }
  }
  ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&mapping, cp.relay->pages, 0));
  cp.host_sum_long[comm->rank] = long_sums;
  return ONECAT_OK;
}

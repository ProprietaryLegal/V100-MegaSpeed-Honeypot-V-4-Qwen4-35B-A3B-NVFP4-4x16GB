// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Only linked into the card test. Use the same block size, flags, pages,
// and device loads and stores as the serving kernel.
#include "comm/host_sum_rows.cuh"
#include "q4_host_sum_timers.hpp"

namespace onecat::comm::host_sum::timing {
namespace {
__global__ __launch_bounds__(256, 8) void split_rows(
    const P2PDevTable* tbl, Pages* pages, const uint4* src, uint4* dst,
    int rank, DeviceLog* log) {
  exchange_rows<true>(tbl, pages, src, dst, rank, kSlots, log);
}

constexpr unsigned Samples = 32;
struct Handshake {
  alignas(128) uint32_t request;
  alignas(128) uint32_t reply;
  alignas(128) Ns tick[Samples];
};

// A tick after the CPU request and before the matching CPU receipt. Neither
// cudaLaunchKernel nor a host callback is used as the estimate of clock zero.
__global__ void split_clock(Handshake* box) {
  for (unsigned i = 0; i < Samples; ++i) {
    while (ld_acquire_sys_u32(&box->request) != i + 1) {}
    box->tick[i] = ticks();
    st_release_sys_u32(&box->reply, i + 1);
  }
}
}  // namespace

cudaStream_t stream(OnecatStream st) { return detail::unwrap_stream(st); }

void rows(OnecatComm comm, const void* send, void* output, OnecatStream st, DeviceLog* log) {
  auto& group = *comm->p2p_group;
  const int r = comm->rank;
  auto* pages = static_cast<Pages*>(group.copy_path.host_sum[r]);
  require(pages && log && group.host_mapped && group.world_size == 4, "need four host ranks");
  split_rows<<<kSlots, kThreadsPerBlock, 0, stream(st)>>>(
      group.dev_tables[r], pages, static_cast<const uint4*>(send), static_cast<uint4*>(output), r, log);
  checked(cudaGetLastError());
}

Bracket calibrate(OnecatStream st) {
  void* base = nullptr;
  checked(cudaHostAlloc(&base, sizeof(Handshake), cudaHostAllocMapped));
  auto* host = new (base) Handshake{};
  void* device = nullptr;
  checked(cudaHostGetDevicePointer(&device, base, 0));
  split_clock<<<1, 1, 0, stream(st)>>>(static_cast<Handshake*>(device));
  checked(cudaGetLastError());
  Bracket samples[Samples]{};
  for (unsigned i = 0; i < Samples; ++i) {
    const Ns lo = now();
    __atomic_store_n(&host->request, i + 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&host->reply, __ATOMIC_ACQUIRE) != i + 1) {}
    const Ns hi = now();
    const Ns tick = host->tick[i];
    require(tick > 0 && (i == 0 || tick > host->tick[i-1]), "nonmonotone SM clock");
    samples[i] = {tick, lo, hi};
  }
  checked(cudaStreamSynchronize(stream(st)));
  checked(cudaFreeHost(base));
  return anchor(samples);
}
}  // namespace onecat::comm::host_sum::timing

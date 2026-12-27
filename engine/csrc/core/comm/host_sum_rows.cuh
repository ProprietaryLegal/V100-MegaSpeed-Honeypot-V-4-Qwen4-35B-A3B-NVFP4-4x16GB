// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "comm/host_sum_timing.hpp"
#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm::host_sum {

__device__ __forceinline__ timing::Ns ticks() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : : "memory");
  return static_cast<timing::Ns>(t);
}

// Instantiate with Timed=false in the serving library. Only the card test
// instantiates the timestamped version. Store marks in device RAM after
// consuming the answer so they add no host traffic inside the exchange.
template <bool Timed>
__device__ __forceinline__ void exchange_rows(
    const P2PDevTable* tbl, Pages* pages, const uint4* src, uint4* dst,
    int rank, unsigned rows, timing::DeviceLog* log) {
  auto& packet = pages->slots[blockIdx.x];
  const unsigned t = threadIdx.x;
  auto* input = reinterpret_cast<uint4*>(packet.input[rank]);
  const auto* output = reinterpret_cast<const uint4*>(packet.output);
  for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
    timing::Row m{};
    if constexpr (Timed) m.start = ticks();
    const unsigned i = row * blockDim.x + t;
    input[t] = src[i];
    if constexpr (Timed) m.stored = ticks();
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
      if constexpr (Timed) m.sent = ticks();
      const uint32_t phase = ld_acquire_sys_u32(&packet.reply.word) ^ 1u;
      if constexpr (Timed) {
        if (phase > 1) __trap();  // wait for the read itself before stamping it
        m.previous = ticks();
      }
      st_release_sys_u32(&packet.ready[rank].word, phase);
      if constexpr (Timed) m.ready = ticks();
      uint32_t misses = 0;
      while (ld_acquire_sys_u32(&packet.reply.word) != phase) spin_miss(tbl, misses);
      if constexpr (Timed) {
        m.answer = ticks();
        m.misses = misses;
      }
    }
    __syncthreads();
    dst[i] = ld_global_cv_v4_u32(output + t);
    __syncthreads();
    if constexpr (Timed) {
      if (t == 0) {
        m.end = ticks();
        const unsigned j = log->calls[blockIdx.x]++;
        if (j < timing::kReplays) log->row[j][blockIdx.x] = m;
      }
    }
  }
}

}  // namespace onecat::comm::host_sum

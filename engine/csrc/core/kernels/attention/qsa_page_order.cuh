// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once
#include <cstdint>

namespace onecat::qsa_order {
constexpr int kPages = 129;

// The selector appends page runs in warp reservation order. Rank by
// logical page instead. Unsigned comparison puts -1 after valid pages.
// Input index breaks ties, so even repeated padding has a unique writer.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
int destination(const int32_t* pages, int i) {
  const uint32_t key = static_cast<uint32_t>(pages[i]);
  int rank = 0;
#ifdef __CUDA_ARCH__
#pragma unroll 8
#endif
  for (int j = 0; j < kPages; ++j) {
    const uint32_t other = static_cast<uint32_t>(pages[j]);
    rank += other < key || (other == key && j < i);
  }
  return rank;
}
}  // namespace onecat::qsa_order

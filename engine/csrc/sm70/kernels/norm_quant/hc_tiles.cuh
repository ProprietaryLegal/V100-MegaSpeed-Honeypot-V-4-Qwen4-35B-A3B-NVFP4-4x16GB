// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "hc_common.cuh"
#include "hc_tiles.hpp"

namespace onecat::sm70::hc_tiles {

// Same low and high four K terms into the same two FP32 accumulators
// as hc_pack. Each lane consumes eight uint4 vectors in increasing K.
__device__ __forceinline__ void pair(float (&acc)[2][8], uint4 x, uint4 w) {
  HC_MMA_8N8K4(acc[0], x.x, x.y, w.x, w.y);
  HC_MMA_8N8K4(acc[1], x.z, x.w, w.z, w.w);
}

__device__ __forceinline__ void down(float (&acc)[2][8], const __half* x,
                                    const __half* wd, const __half* wi) {
  __shared__ uint4 a[1024], b[1024];
  const int t = threadIdx.x, tile = blockIdx.x, z = blockIdx.y;
  const auto* weights = reinterpret_cast<const uint4*>(tile == 32 ? wi : wd);
  const auto* inputs = reinterpret_cast<const uint4*>(x);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint4 av[4], bv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int index = down_weight(t, j, half, z, tile);
      bv[j] = index < 0 ? make_uint4(0, 0, 0, 0) : __ldcs(weights + index);
      av[j] = __ldg(inputs + down_input(t, j, half, z));
    }
    // Both arrays are private to each warp's 4-lane transposes.
    // Finish reading the first 32 terms before replacing them.
    if (half) __syncwarp();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = store<4>(t, j);
      b[p] = bv[j];
      a[p] = av[j];
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int p = load<4>(t, i);
      pair(acc, a[p], b[p]);
    }
  }
}

__device__ __forceinline__ void up(float (&acc)[2][8], const __half* lora, const __half* wu) {
  __shared__ uint4 a[8 * 33], b[2048];
  const int t = threadIdx.x;
  const auto* weights = reinterpret_cast<const uint4*>(wu);
  uint4 bv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    bv[j] = __ldcs(weights + up_weight(t, j, blockIdx.x));
  // Each of the eight warps consumes the same low-rank values.
  a[lora_store(t)] = __ldg(reinterpret_cast<const uint4*>(lora) + t);
#pragma unroll
  for (int j = 0; j < 8; ++j)
    b[store<8>(t, j)] = bv[j];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i)
    pair(acc, a[lora_load(t, i)], b[load<8>(t, i)]);
}

}  // namespace onecat::sm70::hc_tiles

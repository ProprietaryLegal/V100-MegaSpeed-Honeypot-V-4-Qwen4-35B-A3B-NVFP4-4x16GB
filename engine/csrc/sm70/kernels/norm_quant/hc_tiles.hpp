// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#if defined(__CUDACC__)
#define HC_TILES_INLINE __host__ __device__ __forceinline__
#else
#define HC_TILES_INLINE inline
#endif

namespace onecat::sm70::hc_tiles {

// Addresses are in uint4 (eight halves). A group of V lanes loads V
// adjacent vectors of row j. Each lane then reads its own row in MMA
// order. The XOR keeps both passes on disjoint groups of four banks
// within each 128-byte transaction. No other warp touches this tile.
template<int V>
HC_TILES_INLINE int store(int t, int j) {
  static_assert(V == 4 || V == 8);
  return (t & ~7) * V + 8 * j + ((t & 7) ^ j);
}
template<int V>
HC_TILES_INLINE int load(int t, int i) {
  const int j = t % V;
  return (t & ~7) * V + 8 * j + ((t & (8 - V)) | (i ^ j));
}

// Each 64-wide dot fragment is loaded in two 32-wide halves. Bits
// 2,3 and the warp choose the split. Bit 4 selects rows 4 through 7.
HC_TILES_INLINE int down_input(int t, int j, int half, int z) {
  const int split = (t >> 5) * 4 + ((t >> 2) & 3);
  return ((t & 16) / 4 + j) * 1024 + z * 256 + split * 8 + half * 4 + (t & 3);
}
HC_TILES_INLINE int down_weight(int t, int j, int half, int z, int tile) {
  if (tile == 32 && (t & 16)) return -1;  // injection has four rows
  return (tile & 31) * 8192 + down_input(t, j, half, z);
}

HC_TILES_INLINE int up_split(int t) { return ((t >> 4) & 2) | ((t >> 3) & 1); }
HC_TILES_INLINE int up_weight(int t, int j, int tile) {
  const int c = (t >> 6) * 2048 + tile * 16 + (j & 3) + (j & 4) * 2 + (t & 16) / 4;
  return c * 32 + up_split(t) * 8 + (t & 7);
}
HC_TILES_INLINE int lora_store(int t) { return t + (t >> 5); }
HC_TILES_INLINE int lora_load(int t, int i) {
  return ((t & 3) + (t & 16) / 4) * 33 + up_split(t) * 8 + i;
}

// Spread writes from the four MMA groups of a warp over 32 float banks.
// For each split the same permutation selects the reduction's input.
HC_TILES_INLINE int down_part(int s, int i) {
  return i ^ (i >> 5) ^ ((s & 1) << 2) ^ ((s & 2) << 3);
}
HC_TILES_INLINE int up_part(int s, int i) {
  return i ^ (i >> 6) ^ ((s & 1) << 2);
}
}  // namespace onecat::sm70::hc_tiles
#undef HC_TILES_INLINE

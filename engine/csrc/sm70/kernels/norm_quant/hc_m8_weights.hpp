// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Where the fused hyper-connection kernels of up to 8 rows (hc_pack.cu) find their weights.
// Plain C++ so that a test on the processor can walk every address.
#pragma once

#include <cstddef>

#if defined(__CUDACC__)
#define ONECAT_HC_HD __host__ __device__ __forceinline__
#else
#define ONECAT_HC_HD inline
#endif

namespace onecat::sm70::hc_detail {

// Column within a tile of 16 that fragment slot `slot` of the up-projection holds.
ONECAT_HC_HD int hc_m8_slot_to_col16(int slot) {
  return (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1);
}

// Where a thread finds its 16 FP16 weights of (tile, group, slot). The packed layouts only reorder
// whole 32-byte pieces of the checkpoint's rows, so the checkpoint's own matrices can be read in
// place: the same values reach the same registers, and no second copy stands on the card.
template <typename Half>
struct HcDownPacked {
  static constexpr bool kHasHoles = false;
  const Half* w;
  ONECAT_HC_HD const Half* at(int tile, int group, int slot) const {
    return w + ((static_cast<size_t>(tile) * 512 + group) * 8 + slot) * 16;
  }
};
template <typename Half>
struct HcDownInPlace {
  static constexpr bool kHasHoles = true;  // slots 4..7 of the inject tile
  const Half* w_down;  // [256, 8192]
  const Half* w_inj;   // [4, 8192]; tile 32, slots 0..3
  ONECAT_HC_HD const Half* at(int tile, int group, int slot) const {
    if (tile == 32) {
      return slot < 4 ? w_inj + static_cast<size_t>(slot) * 8192 + group * 16 : nullptr;
    }
    return w_down + static_cast<size_t>(tile * 8 + slot) * 8192 + group * 16;
  }
};
template <typename Half>
struct HcUpPacked {
  const Half* w;
  ONECAT_HC_HD const Half* at(int tile, int b, int group, int slot) const {
    return w + (((static_cast<size_t>(tile) * 4 + b) * 16 + group) * 16 + slot) * 16;
  }
};
template <typename Half>
struct HcUpInPlace {
  const Half* w_up;  // [4 * 2048, 256]
  ONECAT_HC_HD const Half* at(int tile, int b, int group, int slot) const {
    return w_up + static_cast<size_t>(b * 2048 + tile * 16 + hc_m8_slot_to_col16(slot)) * 256 +
           group * 16;
  }
};

}  // namespace onecat::sm70::hc_detail

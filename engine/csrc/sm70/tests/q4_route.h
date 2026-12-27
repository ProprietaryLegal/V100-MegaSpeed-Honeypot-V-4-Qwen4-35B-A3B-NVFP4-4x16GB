// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include <array>
#include <cstdint>
namespace round_route {
using Slots = std::array<int32_t, 64>;
struct Plan {
  Slots ids;
  std::array<int32_t, 65> offsets;
  Slots order;
};
inline bool by_slot(const Plan& p, Slots& out, int slots = 64) {
  if (slots != 32 && slots != 64) return false;
  // Eight row warps race to reserve positions *within* each expert.
  // Recover the expert at every original (row, top-k) slot. Never sort
  // weights or activations. They already use original slot order.
  if (p.offsets[0] != 0 || p.offsets[slots] != slots) return false;
  out.fill(-1);
  int prev = -1;
  for (int g = 0; g < slots; ++g) {
    const int start = p.offsets[g], end = p.offsets[g+1], id = p.ids[g];
    if (start == slots) {
      if (id != 0 || end != slots) return false;
      continue;
    }
    if (end <= start || end > slots || id <= prev || id >= 256) return false;
    prev = id;
    bool row_seen[8]{};
    for (int j = start; j < end; ++j) {
      const int s = p.order[j];
      if (s < 0 || s >= slots || out[s] != -1 || row_seen[s / 8]) return false;
      row_seen[s / 8] = true;
      out[s] = id;
    }
  }
  return true;
}
}  // namespace round_route

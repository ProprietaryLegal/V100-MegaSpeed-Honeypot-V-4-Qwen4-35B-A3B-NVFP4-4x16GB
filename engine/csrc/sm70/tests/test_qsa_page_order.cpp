// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "kernels/attention/qsa_page_order.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>

using Pages = std::array<int32_t, 129>;

static bool check(Pages pages) {
  Pages actual;
  actual.fill(-2);
  for (int i = 0; i < 129; ++i) {
    const int j = onecat::qsa_order::destination(pages.data(), i);
    if (j < 0 || j >= 129 || actual[j] != -2) return false;
    actual[j] = pages[i];
  }
  std::sort(pages.begin(), pages.end(), [](int x, int y) {
    return static_cast<uint32_t>(x) < static_cast<uint32_t>(y);
  });
  return actual == pages;
}

int main() {
  // Position 2064. Page 128 loses to 0..127 and the forced tail 129.
  // Each warp reserves its consecutive output range with one atomic.
  std::array<int, 5> warps{0, 1, 2, 3, 4};
  int orders = 0;
  do {
    Pages p{};
    int n = 0;
    for (int w : warps) {
      for (int j = w * 32; j < w * 32 + 32; ++j) {
        if (j < 128 || j == 129) p[n++] = j;
      }
    }
    if (n != 129 || !check(p)) return 1;
    ++orders;
  } while (std::next_permutation(warps.begin(), warps.end()));
  if (orders != 120) return 2;
  for (int n = 0; n <= 129; ++n) {
    Pages p;
    p.fill(-1);
    for (int i = 0; i < n; ++i) p[(i * 17) % 129] = 16383 - 127 * i;
    if (!check(p)) return 3;
  }
  std::puts("PASS 120 QSA warp orders and all 130 occupancy counts");
}

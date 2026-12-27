// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Processor test: every address the in-place hyper-connection kernels form, over all blocks,
// threads and steps. The matrices hold their own (row, column) as values, so what a thread reads
// says where it came from. Expected values follow from the matrix shapes and the documented packed
// layouts ([33, 512, 8, 16] and [128, 4, 16, 16, 16]), not from the accessors.
#include "kernels/norm_quant/hc_m8_weights.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace onecat::sm70::hc_detail;

namespace {

long g_checked = 0;
long g_wrong = 0;

void expect(uint32_t got, uint32_t want, const char* what) {
  ++g_checked;
  if (got != want && ++g_wrong <= 5) std::printf("[FAIL] %s: got %u, want %u\n", what, got, want);
}

// The accessor's pointer as an index, or out of range as a failure before anything is read.
size_t index_of(const uint32_t* p, const std::vector<uint32_t>& m, const char* what) {
  const uint32_t* lo = m.data();
  if (p < lo || p + 16 > lo + m.size()) {
    std::printf("[FAIL] %s: address outside the matrix\n", what);
    ++g_wrong;
    return 0;
  }
  return static_cast<size_t>(p - lo);
}

std::vector<uint32_t> numbered(size_t n, uint32_t first) {
  std::vector<uint32_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = first + static_cast<uint32_t>(i);
  return v;
}

}  // namespace

int main() {
  constexpr int kK = 8192, kLora = 256;
  // --- down: [256, 8192] and inject [4, 8192] ---
  const auto down = numbered(256u * kK, 0u);
  const auto inj = numbered(4u * kK, 1u << 24);
  std::vector<int> seen_down(down.size(), 0), seen_inj(inj.size(), 0);
  std::vector<uint32_t> down_packed(33u * 512 * 8 * 16, 0xFFFFFFFFu);
  for (int tile = 0; tile < 33; ++tile)
    for (int g = 0; g < 512; ++g)
      for (int s = 0; s < 8; ++s)
        for (int i = 0; i < 16; ++i)
          down_packed[((static_cast<size_t>(tile) * 512 + g) * 8 + s) * 16 + i] =
              tile < 32 ? down[static_cast<size_t>(tile * 8 + s) * kK + g * 16 + i]
              : s < 4   ? inj[static_cast<size_t>(s) * kK + g * 16 + i]
                        : 0xFFFFFFFFu;
  const HcDownInPlace<uint32_t> d{down.data(), inj.data()};
  const HcDownPacked<uint32_t> dp{down_packed.data()};
  for (int tile = 0; tile < 33; ++tile)
    for (int sz = 0; sz < 4; ++sz)
      for (int split = 0; split < 32; ++split)
        for (int step = 0; step < 4; ++step)
          for (int slot = 0; slot < 8; ++slot) {
            const int group = sz * 128 + split * 4 + step;
            const uint32_t* p = d.at(tile, group, slot);
            const uint32_t* q = dp.at(tile, group, slot);
            const size_t qi = index_of(q, down_packed, "down packed");
            if (tile == 32 && slot >= 4) {
              expect(p == nullptr, 1u, "inject slots 4..7 have no weights");
              continue;
            }
            const auto& m = tile == 32 ? inj : down;
            auto& seen = tile == 32 ? seen_inj : seen_down;
            const size_t pi = index_of(p, m, "down in place");
            for (int i = 0; i < 16; ++i) {
              expect(m[pi + i], down_packed[qi + i], "down: in place against packed");
              ++seen[pi + i];
            }
          }
  for (int n : seen_down) expect(static_cast<uint32_t>(n), 1u, "every down weight read once");
  for (int n : seen_inj) expect(static_cast<uint32_t>(n), 1u, "every inject weight read once");

  // --- up: [4 * 2048, 256] ---
  const auto up = numbered(static_cast<size_t>(kK) * kLora, 0u);
  std::vector<int> seen_up(up.size(), 0);
  std::vector<uint32_t> up_packed(up.size(), 0xFFFFFFFFu);
  // Fragment order of two 8-column tiles side by side: slots 0..3 and 8..11 hold columns 0..7.
  const int col_of_slot[16] = {0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15};
  for (int tile = 0; tile < 128; ++tile)
    for (int b = 0; b < 4; ++b)
      for (int g = 0; g < 16; ++g)
        for (int s = 0; s < 16; ++s)
          for (int i = 0; i < 16; ++i)
            up_packed[(((static_cast<size_t>(tile) * 4 + b) * 16 + g) * 16 + s) * 16 + i] =
                up[static_cast<size_t>(b * 2048 + tile * 16 + col_of_slot[s]) * kLora + g * 16 + i];
  const HcUpInPlace<uint32_t> u{up.data()};
  const HcUpPacked<uint32_t> upk{up_packed.data()};
  for (int tile = 0; tile < 128; ++tile)
    for (int b = 0; b < 4; ++b)
      for (int g = 0; g < 16; ++g)
        for (int s = 0; s < 16; ++s) {
          const size_t pi = index_of(u.at(tile, b, g, s), up, "up in place");
          const size_t qi = index_of(upk.at(tile, b, g, s), up_packed, "up packed");
          for (int i = 0; i < 16; ++i) {
            expect(up[pi + i], up_packed[qi + i], "up: in place against packed");
            ++seen_up[pi + i];
          }
        }
  for (int n : seen_up) expect(static_cast<uint32_t>(n), 1u, "every up weight read once");
  std::printf("%s: %ld words compared, %ld wrong\n", g_wrong ? "FAILED" : "passed", g_checked, g_wrong);
  return g_wrong ? 1 : 0;
}

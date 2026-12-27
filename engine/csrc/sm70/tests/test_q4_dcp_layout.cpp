// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Check every short length and every possible ownership pattern within a split.
#include "kernels/attention/dcp_tile_layout.cuh"
#include <cstdio>

int main() {
  using namespace onecat::dcp_tiles;
  for (int length = 1; length <= 2048; ++length) {
    const int groups = (length + 255) / 256;
    const int pages = (length + 15) / 16;
    int seen = 0;
    for (int s = 0; s < 16; ++s) {
      const Span span = split(length, s);
      if (span.groups != groups) return 1;
      if (s >= groups) continue;
      if (span.first != seen || span.end <= seen || span.end - seen > 16) return 2;
      seen += (pages + groups - 1) / groups;
      if (span.end != (pages < seen ? pages : seen)) return 3;
    }
    if (seen < pages) return 4;
  }
  for (unsigned mask = 0; mask < 65536; ++mask) {
    int next = 0;
    for (int page = 0; page < 16; ++page) {
      if (mask & (1u << page)) {
        if (compact_index(mask, page) != next++) return 5;
      }
    }
  }
  for (int r = 0; r < 128; ++r) {
    bool seen[64]{};
    for (int c = 0; c < 64; ++c) {
      int x = value_word(r, c);
      if (x < 0 || x >= 64 || seen[x] || x % 4 != c % 4) return 6;
      seen[x] = true;
    }
  }
  std::puts("PASS 2048 lengths, 65536 masks, 128 x 64 V words");
}

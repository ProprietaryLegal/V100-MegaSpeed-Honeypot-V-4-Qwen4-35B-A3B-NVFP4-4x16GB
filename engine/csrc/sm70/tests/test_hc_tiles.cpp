// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Carry original vector numbers through both transposes. The oracle
// indexes the row-major FP16 matrices directly, in the old MMA order.
#include "kernels/norm_quant/hc_tiles.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace t = onecat::sm70::hc_tiles;

static void check(bool good, const char* what) {
  if (!good) {
    std::fprintf(stderr, "FAIL HC tiles %s\n", what);
    std::exit(1);
  }
}

template<int N>
struct Tile {
  std::array<int, N> val;
  Tile() { val.fill(-2); }
  void put(int offset, int source) {
    check(offset >= 0 && offset < N && val[offset] == -2, "write collision");
    val[offset] = source;
  }
  void expect(int offset, int source, const char* name) const {
    check(offset >= 0 && offset < N && val[offset] == source, name);
  }
};

static int row(int tid) { return tid % 4 + tid / 16 % 2 * 4; }

static int down() {
  int n = 0;
  for (int tile = 0; tile <= 32; ++tile) for (int z = 0; z < 4; ++z) {
    for (int half = 0; half < 2; ++half) {
      Tile<1024> w, x;
      for (int tid = 0; tid < 256; ++tid) for (int j = 0; j < 4; ++j) {
        const int s = t::store<4>(tid, j);
        check(s / 128 == tid / 32, "down crosses warp");
        w.put(s, t::down_weight(tid, j, half, z, tile));
        x.put(s, t::down_input(tid, j, half, z));
      }
      for (int tid = 0; tid < 256; ++tid) for (int i = 0; i < 4; ++i) {
        const int split = tid / 32 * 4 + tid % 16 / 4;
        const int k = z * 256 + split * 8 + half * 4 + i;
        const int c = row(tid), s = t::load<4>(tid, i);
        x.expect(s, c * 1024 + k, "down input");
        const int col = tile == 32 ? c : tile * 8 + c;
        w.expect(s, tile == 32 && c >= 4 ? -1 : col * 1024 + k, "down weight");
        if (tile != 32 || c < 4) n += 8;
      }
    }
  }
  return n;
}

static int up() {
  int n = 0;
  for (int tile = 0; tile < 128; ++tile) {
    Tile<2048> w;
    Tile<8 * 33> x;
    for (int tid = 0; tid < 256; ++tid) {
      x.put(t::lora_store(tid), tid);
      for (int j = 0; j < 8; ++j) {
        const int s = t::store<8>(tid, j);
        check(s / 256 == tid / 32, "up crosses warp");
        w.put(s, t::up_weight(tid, j, tile));
      }
    }
    for (int tid = 0; tid < 256; ++tid) for (int i = 0; i < 8; ++i) {
      const int warp = tid / 32, quad = tid % 16 / 4;
      const int split = warp % 2 * 2 + quad / 2;
      const int col = warp / 2 * 2048 + tile * 16 + quad % 2 * 8 + row(tid);
      w.expect(t::load<8>(tid, i), col * 32 + split * 8 + i, "up weight");
      x.expect(t::lora_load(tid, i), row(tid) * 32 + split * 8 + i, "low rank");
      n += 8;
    }
  }
  return n;
}

static void partials() {
  Tile<2048> d, u;
  for (int warp = 0; warp < 8; ++warp) for (int i = 0; i < 8; ++i) {
    unsigned db = 0, ub = 0;
    for (int lane = 0; lane < 32; ++lane) {
      const int quad = lane / 4 % 4;
      const int r = lane / 16 * 4 + i / 2 % 2 * 2 + lane % 2;
      const int c = i / 4 * 4 + lane / 2 % 2 * 2 + i % 2;
      const int dz = warp * 4 + quad, di = r * 8 + c;
      const int uz = warp % 2 * 2 + quad / 2, ui = r * 16 + quad % 2 * 8 + c;
      const int dx = t::down_part(dz, di), ux = t::up_part(uz, ui);
      check(dx >= 0 && dx < 64 && ux >= 0 && ux < 128, "partial out of bounds");
      d.put(dz * 64 + dx, di);
      u.put((warp / 2 * 4 + uz) * 128 + ux, ui);
      db |= 1u << (dx % 32);
      ub |= 1u << (ux % 32);
    }
    check(db == ~0u && ub == ~0u, "partial bank conflict");
  }
  for (int i = 0; i < 2048; ++i) {
    d.expect(i / 64 * 64 + t::down_part(i / 64, i % 64), i % 64, "down partial");
    u.expect(i / 128 * 128 + t::up_part(i / 128 % 4, i % 128), i % 128, "up partial");
  }
}

int main() {
  const int weights = down() + up();
  check(weights == (256 + 4 + 256) * 8192, "weight coverage");
  partials();
  std::printf("PASS HC tiles %d FP16 weights, 4096 partials\n", weights);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Rotary rows of one step (onecat_rope_fill_step_rows) against the table over
// the whole context. Row t must hold the table's bytes for
// max(positions[t] + offset, 0), with and without YaRN, for both row widths of
// Qwen4 (target 64, DFlash2 drafter 128), up to the last position of 512K.
// Without YaRN the rows are also held against cos/sin computed here in FP64.
// QK-norm + RoPE + KV write must give the same bytes from either source.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

#define CHECK_TRUE(cond, ...)                                            \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);        \
      std::fprintf(stderr, __VA_ARGS__);                                 \
      std::fprintf(stderr, " (last_error='%s')\n", onecat_last_error()); \
      return false;                                                      \
    }                                                                    \
  } while (0)

// Device buffer freed on scope exit. Copies run on the default stream, so each
// is followed by a device sync.
struct Dev {
  void* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t bytes) : n(bytes) {
    if (cudaMalloc(&p, bytes) != cudaSuccess) p = nullptr;
  }
  ~Dev() {
    if (p) cudaFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  template <typename T>
  bool put(const std::vector<T>& h) {
    return p && h.size() * sizeof(T) <= n &&
           cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                      cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  bool fill(int byte) {
    return p && cudaMemset(p, byte, n) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess;
  }
  bool get(void* dst, size_t off, size_t bytes) const {
    return cudaMemcpy(dst, static_cast<const char*>(p) + off, bytes,
                      cudaMemcpyDeviceToHost) == cudaSuccess;
  }
  std::vector<uint8_t> all() const {
    std::vector<uint8_t> h(n);
    if (!get(h.data(), 0, n)) h.clear();
    return h;
  }
};

struct Table {
  const char* name;
  int max_pos;
  int dim;
  double theta;
  double yarn_factor;
  int yarn_original;
};

std::vector<int32_t> step_positions(int max_pos) {
  std::vector<int32_t> pos;
  // The ends, both sides of each power of two, and a run in the middle.
  for (int p : {0, 1, 2, 3, 4, 5}) pos.push_back(p);
  for (int p = 8; p < max_pos; p *= 2) {
    pos.push_back(p - 1);
    pos.push_back(p);
  }
  for (int i = 0; i < 700; ++i) pos.push_back(max_pos / 3 + i);
  for (int i = 5; i > 0; --i) pos.push_back(max_pos - i);
  pos.push_back(-1);  // no token here
  return pos;
}

bool test_rows(OnecatStream st, const Table& tb) {
  std::printf("[RUN ] step rows: %s\n", tb.name);
  const size_t row_bytes = static_cast<size_t>(tb.dim) * 4;
  Dev table(tb.max_pos * row_bytes);
  CHECK_TRUE(table.p != nullptr, "table");
  CHECK_TRUE(onecat_rope_init_fp64_cache_ex(table.p, tb.max_pos, tb.dim,
                                            tb.theta, tb.yarn_factor,
                                            tb.yarn_original, st) == ONECAT_OK,
             "table init");
  CHECK_TRUE(onecat_stream_sync(st) == ONECAT_OK, "sync");

  const std::vector<int32_t> pos = step_positions(tb.max_pos);
  const int n = static_cast<int>(pos.size());
  Dev d_pos(pos.size() * 4);
  CHECK_TRUE(d_pos.put(pos), "positions");
  std::vector<uint8_t> plain;
  for (int offset : {0, -3}) {
    // One row more than asked for: it must stay untouched.
    Dev rows((n + 1) * row_bytes);
    CHECK_TRUE(rows.fill(0xAB), "rows");
    OnecatRopeStepRowsDesc d{};
    d.rows = rows.p;
    d.positions = static_cast<const int32_t*>(d_pos.p);
    d.num_rows = n;
    d.position_offset = offset;
    d.max_position = tb.max_pos;
    d.rotary_dim = tb.dim;
    d.rope_theta = tb.theta;
    d.yarn_factor = tb.yarn_factor;
    d.yarn_original_max_position = tb.yarn_original;
    CHECK_TRUE(onecat_rope_fill_step_rows(&d, st) == ONECAT_OK, "fill");
    CHECK_TRUE(onecat_stream_sync(st) == ONECAT_OK, "sync");
    const std::vector<uint8_t> got = rows.all();
    CHECK_TRUE(!got.empty(), "download");
    std::vector<float> want(tb.dim), have(tb.dim);
    for (int t = 0; t < n; ++t) {
      const int p = std::max(pos[t] + offset, 0);
      CHECK_TRUE(table.get(want.data(), p * row_bytes, row_bytes), "download");
      std::memcpy(have.data(), got.data() + t * row_bytes, row_bytes);
      CHECK_TRUE(std::memcmp(want.data(), have.data(), row_bytes) == 0,
                 "row %d (position %d) differs from the table", t, p);
      if (tb.yarn_factor > 1.0) continue;
      const int half = tb.dim / 2;
      for (int i = 0; i < half; ++i) {
        const double a = p * std::pow(tb.theta, -2.0 * i / tb.dim);
        // FP32 rounding (6e-8) plus the FP64 angle's own error at 5e5 (1e-9).
        CHECK_TRUE(std::fabs(have[i] - std::cos(a)) < 7e-8 &&
                       std::fabs(have[half + i] - std::sin(a)) < 7e-8,
                   "position %d entry %d is not cos/sin", p, i);
      }
    }
    CHECK_TRUE(std::all_of(got.begin() + n * row_bytes, got.end(),
                           [](uint8_t b) { return b == 0xAB; }),
               "wrote past the last row");
    if (offset == 0)
      plain = got;
    else
      CHECK_TRUE(plain != got, "the offset changed nothing");
  }
  std::printf("[PASS] step rows: %s (%d rows, two offsets)\n", tb.name, n);
  return true;
}

// QK-norm + RoPE + KV write reads `positions` only to find the row, so row
// numbers 0..T-1 over the step's rows must give the bytes of the table.
bool test_qk_norm_rope(OnecatStream st, int head_dim, int dim) {
  std::printf("[RUN ] QK-norm + RoPE from step rows (head %d, rotary %d)\n",
              head_dim, dim);
  constexpr int kMaxPos = 70000, kTok = 37, kQ = 2, kKv = 1, kBlock = 16;
  constexpr double kTheta = 10000000.0;
  std::vector<int32_t> pos(kTok), ids(kTok), slot(kTok);
  for (int t = 0; t < kTok; ++t) {
    pos[t] = t < 20 ? 65530 + t : 3 * t;
    ids[t] = t;
    slot[t] = (t * 5) % 48;
  }
  std::vector<__half> q(kTok * kQ * head_dim), k(kTok * kKv * head_dim);
  uint32_t seed = 12345;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return __float2half(static_cast<float>(seed >> 8) / 8388608.0f - 1.0f);
  };
  for (auto& x : q) x = rnd();
  for (auto& x : k) x = rnd();
  Dev table(static_cast<size_t>(kMaxPos) * dim * 4), rows(kTok * dim * 4ull);
  Dev d_pos(kTok * 4), d_ids(kTok * 4), d_slot(kTok * 4), v(k.size() * 2);
  CHECK_TRUE(d_pos.put(pos) && d_ids.put(ids) && d_slot.put(slot) && v.put(k),
             "upload");
  CHECK_TRUE(onecat_rope_init_fp64_cache(table.p, kMaxPos, dim, kTheta, 1.0,
                                         st) == ONECAT_OK,
             "table init");
  OnecatRopeStepRowsDesc fill{};
  fill.rows = rows.p;
  fill.positions = static_cast<const int32_t*>(d_pos.p);
  fill.num_rows = kTok;
  fill.max_position = kMaxPos;
  fill.rotary_dim = dim;
  fill.rope_theta = kTheta;
  fill.yarn_factor = 1.0;
  CHECK_TRUE(onecat_rope_fill_step_rows(&fill, st) == ONECAT_OK, "fill");
  std::vector<uint8_t> out[2][4];
  for (int src = 0; src < 2; ++src) {
    Dev dq(q.size() * 2), dk(k.size() * 2);
    Dev kc(48ull * kKv * head_dim * 2), vc(48ull * kKv * head_dim * 2);
    CHECK_TRUE(dq.put(q) && dk.put(k) && kc.fill(0) && vc.fill(0), "upload");
    OnecatQkNormRopeKvDesc d{};
    d.q = dq.p;
    d.k = dk.p;
    d.v = v.p;
    d.cos_sin_cache = src == 0 ? table.p : rows.p;
    d.positions = static_cast<const int32_t*>(src == 0 ? d_pos.p : d_ids.p);
    d.slot_mapping = static_cast<const int32_t*>(d_slot.p);
    d.k_cache = kc.p;
    d.v_cache = vc.p;
    d.num_tokens = kTok;
    d.num_q_heads = kQ;
    d.num_kv_heads = kKv;
    d.head_dim = head_dim;
    d.rotary_dim = dim;
    d.block_size = kBlock;
    d.rms_eps = 1e-6f;
    d.neox_style = true;
    d.kv_codec = ONECAT_KV_FP16;
    CHECK_TRUE(onecat_qk_norm_rope_kv_write(&d, st) == ONECAT_OK, "kv write");
    CHECK_TRUE(onecat_stream_sync(st) == ONECAT_OK, "sync");
    out[src][0] = dq.all();
    out[src][1] = dk.all();
    out[src][2] = kc.all();
    out[src][3] = vc.all();
  }
  for (int i = 0; i < 4; ++i)
    CHECK_TRUE(!out[0][i].empty() && out[0][i] == out[1][i],
               "output %d differs", i);
  CHECK_TRUE(std::memcmp(out[0][0].data(), q.data(), out[0][0].size()) != 0,
             "Q did not turn");
  std::printf("[PASS] QK-norm + RoPE from step rows (head %d, rotary %d)\n",
              head_dim, dim);
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM SM70 Step Rope Rows Suite ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_rope_step_rows.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  const Table tables[] = {
      {"target, 512K", 524288, 64, 10000000.0, 1.0, 0},
      {"target, 512K, YaRN 2 from 256K", 524288, 64, 10000000.0, 2.0, 262144},
      {"target, 256K, YaRN 4 from the table's length", 262144, 64, 10000000.0,
       4.0, 0},
      {"DFlash2 drafter, 512K", 524288, 128, 10000000.0, 1.0, 0},
  };
  bool ok = true;
  for (const Table& t : tables) ok = test_rows(st, t) && ok;
  ok = test_qk_norm_rope(st, 256, 64) && ok;
  ok = test_qk_norm_rope(st, 128, 128) && ok;
  onecat_stream_sync(st);
  onecat_session_destroy(sess);
  if (!ok) {
    std::fprintf(stderr, "=== FAILED ===\n");
    return 1;
  }
  std::printf("=== ALL STEP ROPE ROW TESTS PASSED ===\n");
  return 0;
}

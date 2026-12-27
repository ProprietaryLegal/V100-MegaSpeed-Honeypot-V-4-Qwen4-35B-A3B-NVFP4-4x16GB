// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Replay the selector at all active widths. Analytic edge scores, FP64
// inverse CDF, shuffled ID order, mixed greedy and sampled rows, changed
// inputs under capture. No load of weights and no peer device needed.
#include "moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {
using moe_fixture::DevBuf;
constexpr int K = 16, R = 256;

template <class T>
T* put(DevBuf& buf, const std::vector<T>& data, OnecatStream stream) {
  CHECK_OK(onecat_memcpy_h2d_async(buf.ptr, data.data(), data.size() * sizeof(T), stream));
  return static_cast<T*>(buf.ptr);
}

int token(int row, int col) { return (7 * col + 3 * row) % K; }

// One-hot predecessor codebooks put a +3 edge on the successor three IDs
// ahead. Zero hidden rows make all 16 outcomes equiprobable.
int choose(int row, int prev, float u) {
  const int fav = (prev + 3) % K;
  if (u == 0) return row % 3 ? fav : token(row, 0);
  const double extra = row % 3 ? std::exp(3.0) - 1.0 : 0.0;
  for (int id = 0; id < K; ++id) {
    const double cdf = id + 1 + (id >= fav ? extra : 0.0);
    if (u * (K + extra) <= cdf) return id;
  }
  std::abort();
}

int run(OnecatSession sess, OnecatStream stream, int batch, int steps, bool spoil) {
  const int n = batch * steps;
  const int stride = (2 * steps - 1) * K + 1;
  std::vector<half> h(n * R, __float2half(0)), l(batch * stride * R, __float2half(0));
  std::vector<int> ids(n * K), got(n);
  std::vector<float> logits(n * K, 0), draws(n);
  for (int b = 0; b < batch; ++b) {
    const int base = b * stride, pred = base + steps * K;
    l[pred * R + b % K] = __float2half(1);
    for (int j = 0; j < steps; ++j) {
      const int row = b * steps + j;
      for (int col = 0; col < K; ++col) {
        const int id = token(row, col);
        ids[row * K + col] = id;
        h[row * R + col] = __float2half(row % 3 ? 1 : 0);
        l[(base + j * K + col) * R + (id + K - 3) % K] = __float2half(3);
        if (j + 1 < steps) l[(pred + 1 + j * K + col) * R + id] = __float2half(1);
      }
    }
  }
  DevBuf dh(sess, h.size() * 2), dl(sess, l.size() * 2), dc(sess, n * K * 4),
      du(sess, n * 4), ds(sess, n * K * K * 4), dv(sess, n * K * 4), out(sess, n * 4);
  OnecatSpecSelectorDesc d{};
  d.batch_size = batch;
  d.steps = steps;
  d.top_k = K;
  d.rank_dim = R;
  d.anchor_stride = steps + 1;
  d.vocab_size = K;
  d.hidden_proj = put(dh, h, stream);
  d.lookup_reduced = put(dl, l, stream);
  d.unary_logits = put(dv, logits, stream);
  d.candidate_ids = put(dc, ids, stream);
  d.out_scores = static_cast<float*>(ds.ptr);
  d.out_draft_ids = static_cast<int32_t*>(out.ptr);
  float* u = put(du, draws, stream);
  CHECK_OK(onecat_spec_selector_score_and_walk_cdf(&d, u, stream));
  CHECK_OK(onecat_stream_sync(stream));
  OnecatGraphCache cache{};
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  CHECK_OK(onecat_spec_selector_score_and_walk_cdf(&d, u, stream));
  CHECK_OK(onecat_graph_end_capture(cache, 1, stream));
  int errors = 0;
  for (int pass = 0; pass < 20; ++pass) {
    for (int i = 0; i < n; ++i) {
      draws[i] = (i / steps + pass) % 5 == 0 ? 0.0f : ((i * 13 + pass) % 32 + 0.5f) / 32;
    }
    put(du, draws, stream);
    CHECK_OK(onecat_memset_async(out.ptr, 255, n * 4, stream));
    CHECK_OK(onecat_graph_launch(cache, 1, stream));
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), out.ptr, n * 4, stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (spoil) got.back() ^= 1;
    for (int b = 0; b < batch; ++b) {
      int prev = b % K;
      for (int j = 0; j < steps; ++j) {
        const int row = b * steps + j;
        prev = choose(row, prev, draws[row]);
        if (got[row] != prev && ++errors == 1)
          std::fprintf(stderr, "batch=%d steps=%d pass=%d row=%d got=%d want=%d\n",
                       batch, steps, pass, row, got[row], prev);
      }
    }
  }
  onecat_graph_cache_destroy(cache);
  return errors;
}
}  // namespace

int main(int argc, char** argv) {
  const bool spoil = argc == 2 && std::strcmp(argv[1], "--spoil") == 0;
  if (argc != 1 && !spoil) return 2;
  OnecatSession sess{};
  CHECK_OK(onecat_session_create(0, &sess));
  const auto stream = onecat_session_compute_stream(sess);
  int bad = 0, checked = 0;
  for (int b : {1, 4, 32}) {
    for (int k = 1; k <= 7; ++k) {
      bad += run(sess, stream, b, k, spoil);
      checked += 20 * b * k;
    }
  }
  onecat_session_destroy(sess);
  std::printf("%d IDs checked, %d wrong\n%s\n", checked, bad, bad ? "FAILED" : "PASSED");
  return bad ? 1 : 0;
}

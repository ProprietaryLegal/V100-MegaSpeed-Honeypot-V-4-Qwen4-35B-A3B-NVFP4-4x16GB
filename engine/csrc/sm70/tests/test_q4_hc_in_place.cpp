// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// One card. onecat_hc_mix_m8_in_place against the packed kernels (same bytes) and against FP64, and
// the time of the three forms: today's on a card without room for the packed copy, packed, in place.
//
// Usage: test_q4_hc_in_place [--laps N]   (N = 0: no times)
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "q4_test_util.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace q4test;

namespace {

constexpr int kK = 8192, kLora = 256, kH = 2048, kMaxRows = 16;
constexpr int kSites = 81;  // hyper-connections of the 40 layers and the last one

struct Site {
  void *down, *up, *inj, *down_packed, *up_packed;
};

struct Rig {
  OnecatSession sess = nullptr;
  OnecatStream st = nullptr;
  void* x = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 64u << 20;
  void *lora[3], *inj[3], *hidden[3];
};

void* alloc(OnecatSession s, size_t n) {
  void* p = nullptr;
  Q4_OK(onecat_vram_alloc(s, n, &p));
  return p;
}

std::vector<uint16_t> random_half(size_t n, double scale, uint64_t seed) {
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    const double u = mix(seed * 0x9E3779B97F4A7C15ull + i) / 4294967296.0 - 0.5;
    v[i] = double_to_half(u * scale);
  }
  return v;
}

void put(const Rig& r, void* dst, const std::vector<uint16_t>& v) {
  Q4_OK(onecat_memcpy_h2d_async(dst, v.data(), v.size() * 2, r.st));
  Q4_OK(onecat_stream_sync(r.st));
}

std::vector<uint16_t> get(const Rig& r, const void* src, size_t n) {
  std::vector<uint16_t> v(n);
  Q4_OK(onecat_memcpy_d2h_async(v.data(), src, n * 2, r.st));
  Q4_OK(onecat_stream_sync(r.st));
  return v;
}

enum Form { kToday = 0, kPacked = 1, kInPlace = 2 };

// `with_inj` false is a layer whose inject logits another kernel has computed already.
void run(const Rig& r, const Site& s, Form f, int m, bool with_inj) {
  if (f == kInPlace) {
    OnecatHcMixInPlaceDesc d{r.x, s.down, with_inj ? s.inj : nullptr, s.up, r.lora[f],
                             with_inj ? r.inj[f] : nullptr, r.hidden[f], m};
    Q4_OK(onecat_hc_mix_m8_in_place(&d, r.st));
  } else if (f == kPacked) {
    Q4_OK(onecat_hc_down_silu_inj_m8_packed(r.x, s.down_packed, r.lora[f],
                                            with_inj ? r.inj[f] : nullptr, m, with_inj, r.st));
    Q4_OK(onecat_hc_up_mix_m8_packed(r.lora[f], s.up_packed, r.x, r.hidden[f], m, r.st));
  } else {
    // hc.rs `hc_mix_fast` without a packed copy; the norm kernel before it computes the inject.
    OnecatGemmFp16HmmaDesc g{r.x, s.down, r.lora[f], r.ws, r.ws_bytes, m, kLora, kK, 1.0f};
    Q4_OK(onecat_gemm_fp16_hmma_sm70(r.sess, &g, r.st));
    Q4_OK(onecat_silu_scale_fp16(r.lora[f], r.lora[f], static_cast<int64_t>(m) * kLora, 0.25f,
                                 r.st));
    Q4_OK(onecat_hc_up_mix(r.lora[f], s.up, r.x, r.hidden[f], m, r.st));
  }
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

// The definition in FP64, from the FP16 inputs: lora = silu(D x / 4), hidden = mean_b sigmoid(U_b
// lora) * x_b, inject = I x.
struct Reference {
  std::vector<double> hidden, inj;
};
Reference reference(const std::vector<uint16_t>& x, const std::vector<uint16_t>& down,
                    const std::vector<uint16_t>& up, const std::vector<uint16_t>& inj, int m) {
  Reference ref{std::vector<double>(static_cast<size_t>(m) * kH), std::vector<double>(m * 4)};
  std::vector<double> dx(kK), dd(down.size()), du(up.size()), di(inj.size()), lora(kLora);
  for (size_t i = 0; i < dd.size(); ++i) dd[i] = half_to_double(down[i]);
  for (size_t i = 0; i < du.size(); ++i) du[i] = half_to_double(up[i]);
  for (size_t i = 0; i < di.size(); ++i) di[i] = half_to_double(inj[i]);
  for (int t = 0; t < m; ++t) {
    for (int k = 0; k < kK; ++k) dx[k] = half_to_double(x[static_cast<size_t>(t) * kK + k]);
    for (int n = 0; n < kLora; ++n) {
      double s = 0;
      for (int k = 0; k < kK; ++k) s += dd[static_cast<size_t>(n) * kK + k] * dx[k];
      lora[n] = silu(s * 0.25);
    }
    for (int n = 0; n < 4; ++n) {
      double s = 0;
      for (int k = 0; k < kK; ++k) s += di[static_cast<size_t>(n) * kK + k] * dx[k];
      ref.inj[t * 4 + n] = s;
    }
    for (int h = 0; h < kH; ++h) {
      double s = 0;
      for (int b = 0; b < 4; ++b) {
        double g = 0;
        const double* row = &du[(static_cast<size_t>(b) * kH + h) * kLora];
        for (int k = 0; k < kLora; ++k) g += row[k] * lora[k];
        s += dx[b * kH + h] / (1.0 + std::exp(-g));
      }
      ref.hidden[static_cast<size_t>(t) * kH + h] = s * 0.25;
    }
  }
  return ref;
}

double worst_share(const std::vector<uint16_t>& got, const std::vector<double>& want) {
  double rms = 0, worst = 0;
  for (double w : want) rms += w * w;
  rms = std::sqrt(rms / want.size());
  for (size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(half_to_double(got[i]) - want[i]));
  }
  return worst / rms;
}

}  // namespace

int main(int argc, char** argv) {
  const int laps = argc == 3 && std::string(argv[1]) == "--laps" ? std::atoi(argv[2]) : 0;
  int32_t n = 0;
  if (onecat_device_count(&n) != ONECAT_OK || n < 1) {
    std::printf("[SKIP] no card\n");
    return 77;
  }
  Rig r;
  Q4_OK(onecat_session_create(0, &r.sess));
  r.st = onecat_session_compute_stream(r.sess);
  r.x = alloc(r.sess, static_cast<size_t>(kMaxRows) * kK * 2);
  r.ws = alloc(r.sess, r.ws_bytes);
  for (int f = 0; f < 3; ++f) {
    r.lora[f] = alloc(r.sess, kMaxRows * kLora * 2);
    r.inj[f] = alloc(r.sess, 256);
    r.hidden[f] = alloc(r.sess, kMaxRows * kH * 2);
  }
  const int sites = laps > 0 ? kSites : 2;
  std::vector<Site> site(sites);
  const auto x = random_half(static_cast<size_t>(kMaxRows) * kK, 4.0, 11);
  put(r, r.x, x);
  std::vector<uint16_t> down[2], up[2], inj[2];
  for (int i = 0; i < sites; ++i) {
    Site& s = site[i];
    s.down = alloc(r.sess, static_cast<size_t>(kLora) * kK * 2);
    s.up = alloc(r.sess, static_cast<size_t>(kLora) * kK * 2);
    s.inj = alloc(r.sess, 4 * kK * 2);
    s.down_packed = alloc(r.sess, 33u * 512 * 8 * 16 * 2);
    s.up_packed = alloc(r.sess, 128u * 4 * 16 * 16 * 16 * 2);
    if (i < 2) {
      // Large enough that gates and SiLU leave their straight parts.
      down[i] = random_half(static_cast<size_t>(kLora) * kK, 0.12, 100 + i);
      up[i] = random_half(static_cast<size_t>(kLora) * kK, 0.5, 200 + i);
      inj[i] = random_half(4 * kK, 0.12, 300 + i);
      put(r, s.down, down[i]);
      put(r, s.up, up[i]);
      put(r, s.inj, inj[i]);
    } else {
      Q4_OK(onecat_memcpy_d2d_async(s.down, site[i & 1].down, static_cast<size_t>(kLora) * kK * 2, r.st));
      Q4_OK(onecat_memcpy_d2d_async(s.up, site[i & 1].up, static_cast<size_t>(kLora) * kK * 2, r.st));
      Q4_OK(onecat_memcpy_d2d_async(s.inj, site[i & 1].inj, 4 * kK * 2, r.st));
    }
    Q4_OK(onecat_hc_pack_m8_weights(s.down, s.inj, s.down_packed, s.up, s.up_packed, r.st));
  }
  Q4_OK(onecat_stream_sync(r.st));

  int failures = 0;
  size_t compared = 0, differing = 0, nonzero = 0;
  for (int m = 1; m <= kMaxRows; ++m) {
    for (int which = 0; which < 2; ++which) {
      for (const bool with_inj : {true, false}) {
        for (int f : {kPacked, kInPlace}) {
          // NaN, so that a word nobody writes cannot pass for a result.
          Q4_OK(onecat_memset_async(r.lora[f], 0x7F, kMaxRows * kLora * 2, r.st));
          Q4_OK(onecat_memset_async(r.inj[f], 0x7F, 256, r.st));
          Q4_OK(onecat_memset_async(r.hidden[f], 0x7F, kMaxRows * kH * 2, r.st));
          run(r, site[which], static_cast<Form>(f), m, with_inj);
        }
        // Whole buffers: rows past `m` must stay NaN in both.
        for (int part = 0; part < 3; ++part) {
          void* const* b = part == 0 ? r.lora : part == 1 ? r.inj : r.hidden;
          const size_t words = part == 0 ? kMaxRows * kLora : part == 1 ? 128 : kMaxRows * kH;
          const auto p = get(r, b[kPacked], words), q = get(r, b[kInPlace], words);
          for (size_t i = 0; i < words; ++i) {
            ++compared;
            differing += p[i] != q[i];
            nonzero += q[i] != 0 && q[i] != 0x7F7F;
          }
        }
      }
    }
  }
  std::printf("in place against packed: %zu words, %zu results that are not zero, %zu differ\n",
              compared, nonzero, differing);
  // 2 matrices x 2 inject cases x sum(1..16) rows x (256 + 2048) words, less a few true zeros.
  if (differing != 0 || nonzero < 1200000) ++failures;

  for (int m : {1, 7, 8, 16}) {
    run(r, site[1], kInPlace, m, true);
    const auto hidden = get(r, r.hidden[kInPlace], static_cast<size_t>(m) * kH);
    const auto got_inj = get(r, r.inj[kInPlace], m * 4);
    const auto ref = reference(x, down[1], up[1], inj[1], m);
    auto wrong_up = up[1];  // one branch rotated by one tile: the test has to see it
    std::rotate(wrong_up.begin(), wrong_up.begin() + 16 * kLora, wrong_up.begin() + kH * kLora);
    const auto broken = reference(x, down[1], wrong_up, inj[1], m);
    const double e = worst_share(hidden, ref.hidden), ei = worst_share(got_inj, ref.inj);
    const double b = worst_share(hidden, broken.hidden);
    std::printf("m=%2d against FP64: hidden %.5f, inject %.5f of the rms; broken reference %.3f\n", m,
                e, ei, b);
    if (!(e < 0.02) || !(ei < 0.02) || !(b > 0.2)) ++failures;
  }

  if (laps > 0) {
    const char* name[3] = {"today", "packed", "in place"};
    std::printf("microseconds for %d hyper-connections, 8 rows, one lap after the other\n", kSites);
    for (int m : {8, 1}) {
      for (int f = 0; f < 3; ++f) {
        for (int i = 0; i < kSites; ++i) run(r, site[i], static_cast<Form>(f), m, f != kToday);
      }
      Q4_OK(onecat_stream_sync(r.st));
      double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {};
      for (int lap = 0; lap < laps; ++lap) {
        double us[3] = {};
        for (int turn = 0; turn < 3; ++turn) {
          const int f = (lap + turn) % 3;
          constexpr int kReplays = 40;
          const double t0 = now_us();
          for (int rep = 0; rep < kReplays; ++rep) {
            for (int i = 0; i < kSites; ++i) run(r, site[i], static_cast<Form>(f), m, f != kToday);
          }
          Q4_OK(onecat_stream_sync(r.st));
          us[f] = (now_us() - t0) / kReplays;
          lo[f] = std::min(lo[f], us[f]);
          hi[f] = std::max(hi[f], us[f]);
        }
        std::printf("rows %d lap %d: today %.1f  packed %.1f  in place %.1f\n", m, lap, us[0], us[1], us[2]);
      }
      for (int f = 0; f < 3; ++f) std::printf("rows %d %-8s %.1f .. %.1f us\n", m, name[f], lo[f], hi[f]);
    }
  }
  std::printf("%s\n", failures ? "FAILED" : "PASSED");
  return failures ? 1 : 0;
}

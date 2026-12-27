// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "comm/host_sum.hpp"
#include "comm/host_sum_timing.hpp"

#include <chrono>
#include <cstdlib>

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace onecat::comm::host_sum {

#if defined(__x86_64__)
bool available() noexcept {
  unsigned a, b, c, d;
  return __builtin_cpu_supports("avx") && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
}

namespace {
// Aligned one-shot kernels pair opposite ranks. Larger RS+AG and scatter
// exchanges seed with rank zero. Do not reassociate, or seed with +0 (all -0).
template <bool Pairs>
__attribute__((target("avx,f16c"))) void add(uint16_t* out, const uint16_t* a,
                                             const uint16_t* b, const uint16_t* c,
                                             const uint16_t* d, size_t words) noexcept {
  for (size_t j = 0; j < words; j += 8) {
    const auto x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + j)));
    const auto y = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j)));
    const auto z = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j)));
    const auto w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d + j)));
    const auto total = Pairs ? _mm256_add_ps(_mm256_add_ps(x, z), _mm256_add_ps(y, w))
                             : _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(x, y), z), w);
    // CUDA's canonical NaN on conversion to half is 0x7fff.
    const auto canonical = _mm256_blendv_ps(total, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)),
                                            _mm256_cmp_ps(total, total, _CMP_UNORD_Q));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j),
                     _mm256_cvtps_ph(canonical, _MM_FROUND_TO_NEAREST_INT));
  }
}
}  // namespace

void sum_ordered(uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d,
                 size_t words) noexcept {
  add<false>(a, a, b, c, d, words);
}

template <bool Timed>
void Service::run(Pages& pages, timing::WorkerLog* log) noexcept {
  using Clock = std::chrono::steady_clock;
  auto idle = Clock::now();
  while (!stop_.load(std::memory_order_acquire)) {
    bool active = false;
    for (Packet& p : pages.slots) {
      const uint32_t next = __atomic_load_n(&p.reply.word, __ATOMIC_RELAXED) ^ 1u;
      const auto slot = &p - pages.slots;
      timing::Worker* mark = nullptr;
      if constexpr (Timed) {
        if (log->calls[slot] < timing::kReplays) mark = &log->row[log->calls[slot]][slot];
      }
      // Retain short-circuit order. A partial scan may see the same ready
      // flag on many passes. Record only the first successful load.
      auto ready = [&](unsigned r) {
        if (__atomic_load_n(&p.ready[r].word, __ATOMIC_ACQUIRE) != next) return false;
        if constexpr (Timed) {
          if (mark && !mark->seen[r]) mark->seen[r] = timing::now();
        }
        return true;
      };
      if (!ready(0) || !ready(1) || !ready(2) || !ready(3)) continue;
      if constexpr (Timed) if (mark) mark->add = timing::now();
      add<true>(p.output, p.input[0], p.input[1], p.input[2], p.input[3], kWords);
      if constexpr (Timed) if (mark) mark->added = timing::now();
      __atomic_store_n(&p.reply.word, next, __ATOMIC_RELEASE);
      if constexpr (Timed) {
        if (mark) mark->published = timing::now();
        ++log->calls[slot];
      }
      active = true;
    }
    if (active) {
      idle = Clock::now();
    } else if (const auto quiet = Clock::now() - idle; quiet > std::chrono::milliseconds(2)) {
      // A rank holds ready until reply changes. Work arriving at either
      // sleep boundary is still visible on the very next scan.
      std::this_thread::sleep_for(quiet >= std::chrono::seconds(1)
                                     ? std::chrono::milliseconds(1)
                                     : std::chrono::microseconds(50));
    } else {
      _mm_pause();
    }
  }
}
#else
// Startup rejects this route before any rank can issue work.
bool available() noexcept { return false; }
void sum_ordered(uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, size_t) noexcept {
  std::abort();
}
template <bool Timed>
void Service::run(Pages&, timing::WorkerLog*) noexcept { std::abort(); }
#endif

Service::Service(Pages& pages, timing::WorkerLog* log)
    : worker_([this, &pages, log] {
        if (log) run<true>(pages, log);
        else run<false>(pages, nullptr);
      }) {}
Service::~Service() {
  stop_.store(true, std::memory_order_release);
  worker_.join();
}

}  // namespace onecat::comm::host_sum

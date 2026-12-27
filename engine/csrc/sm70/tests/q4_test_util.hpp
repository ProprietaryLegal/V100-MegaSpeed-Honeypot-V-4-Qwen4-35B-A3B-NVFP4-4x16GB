// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Helpers of the Qwen4 card tests: FP16 on the processor, cheap random numbers, one clock.
#pragma once

#include "onecat/runtime.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace q4test {

#define Q4_OK(expr)                                                                       \
  do {                                                                                    \
    if ((expr) != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s: %s\n", __FILE__, __LINE__, #expr,           \
                   onecat_last_error());                                                  \
      std::_Exit(1);                                                                      \
    }                                                                                     \
  } while (0)

inline double half_to_double(uint16_t h) {
  const int exp = (h >> 10) & 31;
  const int man = h & 1023;
  const double mag = exp == 0    ? std::ldexp(man, -24)
                     : exp == 31 ? (man ? NAN : INFINITY)
                                 : std::ldexp(1024 + man, exp - 25);
  return (h & 0x8000) ? -mag : mag;
}

// IEEE round to nearest, ties to even.
inline uint16_t double_to_half(double v) {
  const uint16_t sign = std::signbit(v) ? 0x8000u : 0u;
  v = std::fabs(v);
  if (std::isnan(v)) return 0x7E00u;
  if (v >= 65520.0) return sign | 0x7C00u;
  int e = -13;
  if (v > 0) std::frexp(v, &e);
  const int shift = (e < -13 ? -13 : e) - 11;  // one unit in the last place is 2^shift
  const long q = std::lrint(std::ldexp(v, -shift));
  // `q` in [1024, 2048] for normal numbers; a carry into the exponent adds up by itself.
  const int biased = shift + 24;
  return static_cast<uint16_t>(sign | (q + static_cast<long>(biased) * 1024));
}

inline uint32_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return static_cast<uint32_t>(x >> 32);
}

inline double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace q4test

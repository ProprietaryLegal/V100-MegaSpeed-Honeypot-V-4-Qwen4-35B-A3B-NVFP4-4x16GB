// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Clock, overlap and damaged-record checks. All inputs here are integer ns.
#include "q4_times.hpp"

using namespace onecat::comm::host_sum::timing;

int main() {
  const Bracket samples[]{{2000, 2400, 3500}, {3000, 3998, 4002}, {4000, 4800, 5200}};
  if (anchor(samples).tick != 3000) return 1;
  const ClockMap map{{1000, 1998, 2002}, {1001000, 1002008, 1002012}};
  // 10 ns drift in one ms, plus an initial offset of 1 us.
  if (!map.valid() || map.host(501000) != 502005 || map.radius() < 2) return 1;
  if (ClockMap{{1000, 44, 40}, {2000, 1040, 1042}}.valid() ||
      ClockMap{{1000, 20, 24}, {1000, 21, 25}}.valid() ||
      ClockMap{{0, 0, 0}, {1000000, 2000000, 2000001}}.valid()) return 1;

  // Two cards upload together, both directions run together, and the
  // sum straddles the change. Union of uploads = 50 ns. Return = 40 ns.
  Coverage coverage;
  coverage.add(10, 50, Upload);
  coverage.add(20, 60, Upload);
  coverage.add(30, 70, Return);
  coverage.add(50, 80, CpuAdd);
  const auto bins = coverage.split(0, 100);
  const Bins expected{30, 20, 0, 20, 10, 0, 10, 10};
  if (bins != expected || occupied(bins, Upload) != 50 || occupied(bins, Return) != 40 ||
      occupied(bins, CpuAdd) != 30 || occupied(bins, Upload | Return) != 30) return 1;

  Row row{1, 10, 20, 30, 40, 50, 60, 2};
  if (!valid(row)) return 1;
  row.answer = 20;
  if (valid(row)) return 1;
  Worker w{{1, 2, 3, 4}, 5, 6, 7};
  if (!valid(w)) return 1;
  w.seen[1] = 0;
  if (valid(w)) return 1;
  Stripe s{10, 20, 30, 40, 50, 60};
  if (!valid(s)) return 1;
  s.added = 61;
  if (valid(s)) return 1;
  std::puts("PASS clock drift, overlapping streams, missing and out-of-order marks");
}

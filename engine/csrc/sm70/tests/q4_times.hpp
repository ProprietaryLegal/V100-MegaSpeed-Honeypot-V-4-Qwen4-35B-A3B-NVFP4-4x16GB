// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "comm/host_sum_timing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace onecat::comm::host_sum::timing {

inline void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "INCONCLUSIVE: %s\n", msg);
    std::_Exit(2);
  }
}

struct Bracket {
  Ns tick, lo, hi;
  Ns middle() const { return lo + (hi - lo) / 2; }
  Ns width() const { return hi - lo; }
};

// Use the narrowest causal bracket and check it against every other
// observation, allowing 1 us of quantization and 1 part in 1000 of drift.
template<size_t N>
Bracket anchor(const Bracket (&samples)[N]) {
  auto best = samples[0];
  for (auto x : samples) {
    require(x.lo > 0 && x.width() >= 0, "reversed CPU clock bracket");
    if (x.width() < best.width()) best = x;
  }
  for (auto x : samples) {
    const auto slack = 1000 + std::abs(x.tick - best.tick) / 1000;
    require(x.lo - x.tick <= best.hi - best.tick + slack &&
            x.hi - x.tick >= best.lo - best.tick - slack,
            "inconsistent clocks within calibration");
  }
  return best;
}

// Each anchor brackets a device timestamp by two ordered CPU observations.
// Interpolate between the two anchors, never between different cards.
struct ClockMap {
  Bracket first, last;
  Ns radius() const { return (std::max(first.width(), last.width()) + 1) / 2 + 1000; }
  bool valid() const {
    const Ns dt = last.tick - first.tick;
    const Ns elapsed = last.middle() - first.middle();
    return first.lo > 0 && first.width() >= 0 && last.width() >= 0 &&
           first.hi < last.lo && dt > 0 &&
           std::abs(elapsed - dt) <= dt / 1000 + 2 * radius();
  }
  Ns host(Ns t) const {
    require(valid(), "clock offset or rate disagreement");
    require(t >= first.tick && t <= last.tick, "unbracketed device timestamp");
    return first.middle() + std::llround((t - first.tick) *
        static_cast<double>(last.middle() - first.middle()) / (last.tick - first.tick));
  }
};

inline bool ordered(std::initializer_list<Ns> v) {
  return *v.begin() > 0 && std::is_sorted(v.begin(), v.end());
}
inline bool valid(const Row& x) {
  return ordered({x.start, x.stored, x.sent, x.previous, x.ready, x.answer, x.end});
}
inline bool valid(const Worker& w) {
  return ordered({w.seen[0], w.seen[1], w.seen[2], w.seen[3], w.add, w.added, w.published});
}
inline bool valid(const Stripe& s) {
  return ordered({s.wait, s.own, s.add, s.added, s.joined, s.queued});
}

enum Activity { Upload = 1, Return = 2, CpuAdd = 4 };
using Bins = std::array<Ns, 8>;
inline Ns occupied(const Bins& b, unsigned mask) {
  Ns sum = 0;
  for (unsigned i = 0; i < b.size(); ++i)
    if ((i & mask) == mask) sum += b[i];
  return sum;
}

// A half-open interval for each activity on every rank. Simultaneous
// cards of the same kind count once. Gaps include launch and scheduling.
class Coverage {
  struct Edge { Ns at; Activity kind; int change; };
  std::vector<Edge> edges;
 public:
  void add(Ns start, Ns stop, Activity kind) {
    require(start < stop, "empty or reversed timing interval");
    edges.push_back({start, kind, 1});
    edges.push_back({stop, kind, -1});
  }

  Bins split(Ns start, Ns end) {
    std::sort(edges.begin(), edges.end(), [](Edge a, Edge b) { return a.at < b.at; });
    Bins b{};
    int live[5]{};
    unsigned mask = 0;
    Ns prev = start;
    for (auto e : edges) {
      require(prev <= e.at && e.at <= end, "activity outside measured window");
      b[mask] += e.at - prev;
      if ((live[e.kind] += e.change) > 0) mask |= e.kind;
      else mask &= ~e.kind;
      prev = e.at;
    }
    b[0] += end - prev;
    require(mask == 0 && occupied(b, 0) == end - start, "timeline does not close");
    return b;
  }
};
}  // namespace onecat::comm::host_sum::timing

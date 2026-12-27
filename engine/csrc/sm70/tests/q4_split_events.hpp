// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "q4_host_sum_timers.hpp"
#include "q4_split_report.hpp"

namespace onecat::comm::host_sum::timing {

// CUDA events on a single card share an epoch. Never subtract two cards'
// events. Correlate each epoch independently with the same CPU clock.
class Events {
  cudaEvent_t zero{}, sample{};
  cudaStream_t cu;
  LongRun& result;

  Ns ns(cudaEvent_t e) const {
    float ms = 0;
    checked(cudaEventElapsedTime(&ms, zero, e));
    return std::llround(ms * 1.0e6);
  }
  Bracket correlate() {
    Bracket samples[16]{};
    for (unsigned i = 0; i < 16; ++i) {
      const Ns lo = now();
      checked(cudaEventRecord(sample, cu));
      checked(cudaEventSynchronize(sample));
      const Ns hi = now();
      samples[i] = {ns(sample), lo, hi};
    }
    return anchor(samples);
  }
  template<class F>
  void each(F f) {
    f(zero);
    f(sample);
    f(hc);
    f(combined);
    f(projected);
    for (auto dir : {copies.out, copies.back})
      for (unsigned i = 0; i < kStripes; ++i) {
        f(dir[i].start);
        f(dir[i].stop);
      }
  }

 public:
  BulkLog<cudaEvent_t> copies{};
  cudaEvent_t hc{}, combined{}, projected{};

  Events(OnecatStream st, LongRun& run) : cu(stream(st)), result(run) {
    each([](cudaEvent_t& e) { checked(cudaEventCreate(&e)); });
    mark(zero);
    checked(cudaEventSynchronize(zero));
  }
  Events(const Events&) = delete;
  Events& operator=(const Events&) = delete;
  ~Events() { each([](cudaEvent_t e) { checked(cudaEventDestroy(e)); }); }

  void mark(cudaEvent_t e) { checked(cudaEventRecord(e, cu)); }
  void begin() { result.clock.first = correlate(); }

  // Caller has drained the compute stream, including the waits on every
  // returning copy stream. Only now read the event times.
  void finish() {
    result.clock.last = correlate();
    auto& l = result.log;
    l.accepted = copies.accepted;
    l.issued = copies.issued;
    l.readers = copies.readers;
    l.leave = copies.leave;
    for (unsigned i = 0; i < kStripes; ++i) {
      l.stripe[i] = copies.stripe[i];
      l.out[i] = {ns(copies.out[i].start), ns(copies.out[i].stop)};
      l.back[i] = {ns(copies.back[i].start), ns(copies.back[i].stop)};
    }
    result.hc = ns(hc);
    result.combined = ns(combined);
    result.projected = ns(projected);
  }
};
}  // namespace onecat::comm::host_sum::timing

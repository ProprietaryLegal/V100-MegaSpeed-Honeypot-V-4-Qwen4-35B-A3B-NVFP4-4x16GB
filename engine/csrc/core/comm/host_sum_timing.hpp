// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

// Internal to the host-sum diagnostic. All ns on the CPU use one monotonic
// clock. Raw device ticks are converted by the test only after the streams drain.
#include "comm/host_sum.hpp"

#include <chrono>

namespace onecat::comm::host_sum::timing {
using Ns = int64_t;
inline Ns now() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline constexpr int kReplays = 65;
struct Row {
  Ns start, stored, sent, previous, ready, answer, end;
  unsigned misses;
};
struct DeviceLog {
  unsigned calls[kSlots];
  Row row[kReplays][kSlots];
};
struct Worker {
  Ns seen[4], add, added, published;
};
// Written by the worker alone. Read after it joins.
struct WorkerLog {
  unsigned calls[kSlots];
  Worker row[kReplays][kSlots];
};
struct Stripe {
  Ns wait, own, add, added, joined, queued;
};

template<class Event>
struct BulkLog {
  struct Copy {
    Event start, stop;
  };
  Copy out[kStripes], back[kStripes];
  Stripe stripe[kStripes];
  Ns accepted, issued, readers, leave;
};

// Only on rank zero with all streams drained. A null log restores the plain worker.
void observe_worker(OnecatComm, WorkerLog*);
}  // namespace onecat::comm::host_sum::timing

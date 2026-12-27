// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "onecat/types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>

namespace onecat::comm::host_sum {

namespace timing { struct WorkerLog; }

// Each piece contains complete 128-byte lines, divided among the rank threads.
// The caller passes whole 2048-word rows. Use quotients at both ends so a
// short tail never runs into the next piece.
inline constexpr unsigned kStripes = 16;
struct Part {
  size_t start;
  size_t words;
};

constexpr Part part(size_t words, unsigned stripe, unsigned rank) {
  const size_t i = stripe * 4 + rank;
  const size_t units = words / 64;
  const size_t start = units * i / (4 * kStripes);
  return {start * 64, (units * (i + 1) / (4 * kStripes) - start) * 64};
}

// No GPU may reuse an input before reply changes. No CPU may overwrite a
// result until all four next requests arrive, necessarily after the last read.
// A slot belongs to one CTA per rank. Each flag has exactly one writer.
inline constexpr unsigned kSlots = 8;
inline constexpr unsigned kWords = 2048;
struct alignas(128) Flag {
  uint32_t word;
};
struct Packet {
  Flag ready[4];
  Flag reply;
  uint16_t input[4][kWords];
  uint16_t output[kWords];
};
struct Pages {
  Packet slots[kSlots];
};

bool available() noexcept;
// Native test probe after all streams drain. One transition per use of slot zero.
bool read_phase(OnecatComm comm, uint32_t& phase) noexcept;
// Read only on the issuing rank after draining the stream.
uint64_t completed_bulk(OnecatComm comm) noexcept;
void sum_ordered(uint16_t* a, const uint16_t* b, const uint16_t* c, const uint16_t* d,
                 size_t words) noexcept;

// One thread for the group, including captured graph launches. No CUDA calls.
class Service {
 public:
  explicit Service(Pages& pages, timing::WorkerLog* log = nullptr);
  ~Service();
  Service(const Service&) = delete;
  Service& operator=(const Service&) = delete;

 private:
  template <bool Timed>
  void run(Pages& pages, timing::WorkerLog* log) noexcept;
  std::atomic<bool> stop_{false};
  std::thread worker_;
};

}  // namespace onecat::comm::host_sum

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Exercise the actual CPU reducer, including the graph relay, without a CUDA context.
#include "comm/host_sum.hpp"
#include "q4_test_util.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <fstream>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using namespace onecat::comm::host_sum;
using namespace q4test;
namespace {

constexpr size_t H = 2048;
constexpr size_t pool = 256 * H;
using Words = std::vector<uint16_t>;
std::array<Words, 4> input;
std::atomic<size_t> checked{}, nonzero{}, wrong{};

void load(const char* dir) {
  for (int r = 0; r < 4; ++r) {
    auto& w = input[r];
    w.resize(pool);
    if (dir) {
      std::ifstream file(std::string(dir) + "/words" + std::to_string(r) + ".fp16",
                         std::ios::binary);
      if (!file.read(reinterpret_cast<char*>(w.data()), pool * 2)) {
        std::fprintf(stderr, "INCONCLUSIVE: missing rank %d embedding rows\n", r);
        std::exit(2);
      }
    } else {
      for (size_t i = 0; i < pool; ++i) {
        auto h = static_cast<uint16_t>(mix(i * 5741 + r));
        w[i] = (h & 0x7c00) == 0x7c00 ? h ^ 0x4000 : h;
      }
    }
    // Every row contains all -0, an order witness, a tie and the least subnormal.
    constexpr uint16_t vectors[4][4] = {
        {0x8000, 0x7800, 0x3c00, 1}, {0x8000, 0x0400, 0x1000, 0},
        {0x8000, 0xf800, 0, 0}, {0x8000, 0, 0, 0}};
    for (size_t i = 0; i < pool; i += H)
      for (size_t j = 0; j < 4; ++j) w[i + j] = vectors[r][j];
  }
}

uint16_t expected(size_t at, bool pairs) {
  const auto v = [at](int r) { return static_cast<float>(half_to_double(input[r][at])); };
  return double_to_half(pairs ? (v(0) + v(2)) + (v(1) + v(3)) : ((v(0) + v(1)) + v(2)) + v(3));
}

void compare(const uint16_t* got, size_t n, size_t start, bool pairs) {
  size_t diff = 0, live = 0;
  for (size_t i = 0; i < n; ++i) {
    diff += got[i] != expected((start + i) % pool, pairs);
    live += (got[i] & 0x7fff) != 0;
  }
  checked += n;
  nonzero += live;
  wrong += diff;
}

void bulk(size_t rows) {
  const size_t n = rows * H;
  std::array<Words, 4> data;
  for (int r = 0; r < 4; ++r) {
    data[r].resize(n);
    for (size_t i = 0; i < n; ++i) data[r][i] = input[r][i % pool];
  }
  // Four independent owners add into rank zero in place. No dirty tail or overlap.
  for (unsigned stripe = 0; stripe < kStripes; ++stripe) {
    for (int rank = 0; rank < 4; ++rank) {
      const auto span = part(n, stripe, rank);
      if (span.start + span.words > n || span.words % 8) std::exit(3);
      uint16_t* a = data[0].data() + span.start;
      sum_ordered(a, data[1].data() + span.start, data[2].data() + span.start,
                  data[3].data() + span.start, span.words);
    }
  }
  compare(data[0].data(), n, 0, false);
}

// Measure only the helper and this sleeping thread. Then send real work
// through the same pages, including a wrap around every reply bit.
void check_idle() {
  using namespace std::chrono;
  std::this_thread::sleep_for(milliseconds(1100));
  rusage before{}, after{};
  if (getrusage(RUSAGE_SELF, &before)) std::exit(2);
  const auto start = steady_clock::now();
  const auto cpu = std::clock();
  std::this_thread::sleep_for(seconds(1));
  const auto used = std::clock() - cpu;
  const double seconds = duration<double>(steady_clock::now() - start).count();
  if (getrusage(RUSAGE_SELF, &after)) std::exit(2);
  const double sleeps = (after.ru_nvcsw - before.ru_nvcsw) / seconds;
  std::printf("idle %.3f s, %.1f voluntary switches/s, %.2f%% of one CPU\n",
              seconds, sleeps, 100.0 * used / CLOCKS_PER_SEC / seconds);
  // One millisecond between scans, plus the main thread's sleep and boundary slack.
  if (sleeps > 1010) std::exit(1);
}

void relay(bool idle) {
  auto pages = std::make_unique<Pages>();
  Service service(*pages);
  if (idle) check_idle();
  std::vector<std::thread> ranks;
  for (int r = 0; r < 4; ++r) {
    ranks.emplace_back([&, r] {
      for (size_t call = 0; call < 32; ++call) {
        const size_t rows = call < 8 ? call + 1 : call == 8 ? 64 : call == 9 ? 63 : 8;
        for (size_t row = 0; row < rows; ++row) {
          Packet& p = pages->slots[row % kSlots];
          const uint32_t next = __atomic_load_n(&p.reply.word, __ATOMIC_ACQUIRE) ^ 1u;
          const size_t at = ((call * 13 + row) % 256) * H;
          if (r == 3 && row == 0) std::this_thread::yield();
          std::memcpy(p.input[r], input[r].data() + at, H * 2);
          __atomic_store_n(&p.ready[r].word, next, __ATOMIC_RELEASE);
          while (__atomic_load_n(&p.reply.word, __ATOMIC_ACQUIRE) != next)
            std::this_thread::yield();
          compare(p.output, H, at, true);
        }
      }
    });
  }
  for (auto& rank : ranks) rank.join();
}
}  // namespace

int main(int argc, char** argv) {
  if (!available()) {
    std::fprintf(stderr, "INCONCLUSIVE: AVX and F16C required\n");
    return 2;
  }
  const bool idle = argc > 1 && std::string(argv[1]) == "--idle";
  load(argc > 1 + idle ? argv[1 + idle] : nullptr);
  if (expected(1, true) == expected(1, false)) return 3;
  relay(idle);
  for (size_t rows : {65, 127, 128, 129, 255, 256, 257, 1024, 4095, 4096, 4097}) bulk(rows);
  std::printf("words %zu nonzero %zu wrong %zu\n", checked.load(), nonzero.load(), wrong.load());
  if (!nonzero) return 2;
  return wrong ? 1 : 0;
}

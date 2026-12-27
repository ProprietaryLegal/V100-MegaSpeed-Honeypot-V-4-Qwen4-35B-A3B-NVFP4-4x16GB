// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Two or four cards without NVLink: sums and gathers of Qwen4's prefill on the kernels, on the copy
// path and in scatter mode, against sums computed here, and their times in laps.
//
//   ONECAT_DISABLE_NVLINK=1 test_q4_links [--laps N]   cards that only reach host RAM
//   ONECAT_Q4_PEER_ONLY=1   test_q4_links [--laps N]   peer access, NVLink-only paths off
#include "onecat/comm.h"
#include "q4_test_util.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using namespace q4test;

namespace {

constexpr size_t kHidden = 2048;
constexpr size_t kMaxRows = 4096;
constexpr size_t kPool = (1u << 21) + 9973;  // random FP16 words, read from another place each time
constexpr int kChain = 32;
constexpr size_t kChainRows = 520;

int g_world = 0;
int g_failures = 0;

enum Mode { kKernels = 0, kCopyPath = 1, kScatter = 2 };
const char* const kModeName[] = {"kernels", "copy path", "scatter"};

#define CHECK(cond, ...)                       \
  do {                                         \
    if (!(cond)) {                             \
      std::fprintf(stderr, "[FAIL] ");         \
      std::fprintf(stderr, __VA_ARGS__);       \
      std::fprintf(stderr, "\n");              \
      ++g_failures;                            \
    }                                          \
  } while (0)

template <typename Fn>
void run_ranks(Fn&& fn) {
  std::vector<std::thread> t;
  for (int r = 0; r < g_world; ++r) t.emplace_back([&fn, r] { fn(r); });
  for (auto& x : t) x.join();
}

// A rank that waits for ever cannot be joined: the program ends itself instead.
struct Watchdog {
  std::atomic<bool> done{false};
  std::thread t;
  explicit Watchdog(int seconds)
      : t([this, seconds] {
          for (int i = 0; i < seconds * 10 && !done; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          }
          if (!done) {
            std::fprintf(stderr, "[FAIL] not finished after %d s: a rank waits for ever\n", seconds);
            std::_Exit(1);
          }
        }) {}
  ~Watchdog() {
    done = true;
    t.join();
  }
};

struct Group {
  std::vector<OnecatSession> sess;
  std::vector<OnecatComm> comm;
  std::vector<OnecatStream> st;
  std::vector<uint16_t*> send, recv, pool, chain;

  Group() : sess(g_world), comm(g_world), st(g_world), send(g_world), recv(g_world), pool(g_world),
            chain(g_world) {
    for (int r = 0; r < g_world; ++r) {
      Q4_OK(onecat_session_create(r, &sess[r]));
      st[r] = onecat_session_compute_stream(sess[r]);
    }
    Q4_OK(onecat_comm_create_local_p2p(sess.data(), g_world, comm.data()));
    for (int r = 0; r < g_world; ++r) {
      const auto alloc = [&](size_t words) {
        void* p = nullptr;
        Q4_OK(onecat_vram_alloc(sess[r], words * 2, &p));
        return static_cast<uint16_t*>(p);
      };
      send[r] = alloc(kMaxRows * kHidden);
      recv[r] = alloc(kMaxRows * kHidden);
      pool[r] = alloc(kPool);
      chain[r] = alloc(kChain * kChainRows * kHidden);
    }
  }
  ~Group() {
    for (int r = 0; r < g_world; ++r) {
      for (uint16_t* p : {send[r], recv[r], pool[r], chain[r]}) onecat_vram_free(sess[r], p);
      onecat_comm_destroy(comm[r]);
    }
    for (OnecatSession s : sess) onecat_session_destroy(s);
  }
  int route() const { return onecat_comm_route(comm[0]); }
  void set(Mode m) {
    for (int r = 0; r < g_world; ++r) {
      if (route() == ONECAT_COMM_ROUTE_HOST) {
        Q4_OK(onecat_comm_set_copy_path(comm[r], m == kCopyPath));
      }
      Q4_OK(onecat_comm_set_copy_scatter(comm[r], m == kScatter));
    }
  }
  uint64_t free_bytes(int r) const {
    OnecatDeviceInfo i{};
    Q4_OK(onecat_device_query(r, &i));
    return i.free_vram_bytes;
  }
};

std::vector<uint16_t> g_pool;
std::vector<float> g_pool_value;

// Any finite FP16 pattern: exponents far enough apart that the order of an FP32 sum shows.
void make_pool() {
  g_pool.resize(kPool);
  for (size_t i = 0; i < kPool; ++i) {
    uint16_t h = static_cast<uint16_t>(mix(i * 0x9E3779B97F4A7C15ull + 77));
    if ((h & 0x7C00) == 0x7C00) h ^= 0x4000;
    if (i % 16 == 3) h &= 0x8000;  // both zeros
    g_pool[i] = h;
  }
  g_pool_value.resize(kPool);
  for (size_t i = 0; i < kPool; ++i) g_pool_value[i] = static_cast<float>(half_to_double(g_pool[i]));
}

size_t shift_of(int rank, int round) {
  return (static_cast<size_t>(rank) * 524287u + static_cast<size_t>(round) * 7919u) % kPool / 8 * 8;
}

float input(int rank, int round, size_t i) {
  return g_pool_value[(shift_of(rank, round) + i) % kPool];
}

// The sum in rank order, FP32, rounded to FP16 once.
uint16_t expected(int round, size_t i, bool reversed = false) {
  float s = input(reversed ? g_world - 1 : 0, round, i);
  for (int k = 1; k < g_world; ++k) {
    s += input(reversed ? g_world - 1 - k : k, round, i);
  }
  return double_to_half(s);
}

// Up to 64 rows, and with peer access up to 480, other kernels sum in pairs. FP32 sums of four in any
// order stay within 4 * 2^-24 of the largest addend of the exact sum, before the one rounding.
bool ordered(int route, size_t rows) {
  return rows * kHidden > 131072 &&
         (route == ONECAT_COMM_ROUTE_HOST || rows * kHidden * 2 > 1920u * 1024u);
}

bool is_right(uint16_t got, int round, size_t i, bool in_rank_order) {
  if (in_rank_order) return got == expected(round, i);
  double sum = 0, largest = 0;
  for (int p = 0; p < g_world; ++p) {
    const double v = input(p, round, i);
    sum += v;
    largest = std::max(largest, std::fabs(v));
  }
  const double off = std::ldexp(largest, -22);
  const double lo = half_to_double(double_to_half(sum - off));
  const double hi = half_to_double(double_to_half(sum + off));
  const double v = half_to_double(got);
  return v >= lo && v <= hi;
}

// Writes the rank's input of `round` to `dst`, on its stream.
void queue_input(const Group& g, int r, int round, size_t count, uint16_t* dst) {
  size_t at = shift_of(r, round);
  for (size_t done = 0; done < count;) {
    const size_t n = std::min(count - done, kPool - at);
    Q4_OK(onecat_memcpy_d2d_async(dst + done, g.pool[r] + at, n * 2, g.st[r]));
    done += n;
    at = 0;
  }
}

std::vector<uint16_t> download(const Group& g, int r, const uint16_t* src, size_t count) {
  std::vector<uint16_t> v(count);
  Q4_OK(onecat_memcpy_d2h_async(v.data(), src, count * 2, g.st[r]));
  Q4_OK(onecat_stream_sync(g.st[r]));
  return v;
}

enum Op { kSumInPlace, kSum, kReduceScatter, kReduceScatterThenGather };
const char* const kOpName[] = {"sum in place", "sum", "reduce-scatter", "reduce-scatter + gather"};

size_t slice_rows(size_t rows) { return (rows + g_world - 1) / g_world; }

void issue(const Group& g, int r, Op op, size_t rows, OnecatStream st, OnecatStatus* out) {
  const size_t count = rows * kHidden;
  const size_t slice = slice_rows(rows) * kHidden;
  if (op == kSumInPlace || op == kSum) {
    void* dst = op == kSum ? g.recv[r] : g.send[r];
    *out = onecat_comm_all_reduce(g.comm[r], g.send[r], dst, count, ONECAT_DTYPE_FP16, st);
    return;
  }
  *out = onecat_comm_reduce_scatter_fp16(g.comm[r], g.send[r], g.recv[r], slice, count, st);
  if (*out == ONECAT_OK && op == kReduceScatterThenGather) {
    *out = onecat_comm_all_gather(g.comm[r], g.recv[r] + r * slice, g.recv[r], slice,
                                  ONECAT_DTYPE_FP16, st);
  }
}

// What the documentation promises: the copy engines from 1 MiB on through host RAM, above 1,920 KiB
// with peer access.
bool should_take(int route, Mode m, size_t rows) {
  const size_t bytes = rows * kHidden * 2;
  if (m == kKernels) return false;
  if (route == ONECAT_COMM_ROUTE_HOST) return bytes >= (1u << 20);
  return m == kScatter && bytes > 1920u * 1024u;
}

// The copy engines refuse the default stream, the kernels run on it.
void check_route(const Group& g, Mode m, Op op, size_t rows) {
  std::atomic<int> refused{0}, ran{0};
  run_ranks([&](int r) {
    OnecatStatus st = ONECAT_OK;
    issue(g, r, op, rows, nullptr, &st);
    if (st == ONECAT_OK) {
      ran += onecat_session_sync(g.sess[r]) == ONECAT_OK;
    } else {
      refused += std::string(onecat_last_error()).find("default stream") != std::string::npos;
    }
  });
  const bool want = should_take(g.route(), m, rows);
  CHECK(want ? refused == g_world : ran == g_world, "%s, %s, %zu rows: %s expected, %d of %d refuse",
        kModeName[m], kOpName[op], rows, want ? "copy engines" : "kernels", refused.load(), g_world);
}

void check_values(const Group& g, Mode m, Op op, size_t rows, int round) {
  const size_t count = rows * kHidden, slice = slice_rows(rows) * kHidden;
  std::vector<size_t> wrong(g_world);
  run_ranks([&](int r) {
    Q4_OK(onecat_memset_async(g.recv[r], 0x7F, kMaxRows * kHidden * 2, g.st[r]));  // NaN
    queue_input(g, r, round, count, g.send[r]);
    OnecatStatus st = ONECAT_OK;
    issue(g, r, op, rows, g.st[r], &st);
    Q4_OK(st);
    const auto got = download(g, r, op == kSumInPlace ? g.send[r] : g.recv[r], count);
    const size_t from = op == kReduceScatter ? std::min(count, r * slice) : 0;
    const size_t to = op == kReduceScatter ? std::min(count, from + slice) : count;
    for (size_t i = from; i < to; ++i) {
      wrong[r] += !is_right(got[i], round, i, ordered(g.route(), rows));
    }
  });
  for (int r = 0; r < g_world; ++r) {
    CHECK(wrong[r] == 0, "%s, %s, %zu rows, round %d, rank %d: %zu wrong words", kModeName[m],
          kOpName[op], rows, round, r, wrong[r]);
  }
}

// 32 exchanges queued without a wait of the host, one rank late, every input another one.
void check_chain(const Group& g, Mode m, int late) {
  const size_t count = kChainRows * kHidden;
  std::vector<size_t> wrong(g_world);
  run_ranks([&](int r) {
    for (int k = 0; k < kChain; ++k) {
      if (r == late && k % 5 == 1) std::this_thread::sleep_for(std::chrono::milliseconds(8));
      queue_input(g, r, 100 + k, count, g.send[r]);
      OnecatStatus st = ONECAT_OK;
      const Op op = k % 3 == 0 ? kSumInPlace : k % 3 == 1 ? kSum : kReduceScatterThenGather;
      issue(g, r, op, kChainRows, g.st[r], &st);
      Q4_OK(st);
      Q4_OK(onecat_memcpy_d2d_async(g.chain[r] + k * count,
                                    op == kSumInPlace ? g.send[r] : g.recv[r], count * 2, g.st[r]));
    }
    const auto got = download(g, r, g.chain[r], kChain * count);
    for (int k = 0; k < kChain; ++k) {
      for (size_t i = 0; i < count; ++i) wrong[r] += got[k * count + i] != expected(100 + k, i);
    }
  });
  for (int r = 0; r < g_world; ++r) {
    CHECK(wrong[r] == 0, "%s, chain with rank %d late, rank %d: %zu wrong words", kModeName[m], late,
          r, wrong[r]);
  }
}

// A recorded graph keeps the kernels whatever the switch says, and gives the right sums. Up to 64
// rows it is the exchange that the drafter's word lookup (PR 2252) records.
void check_graph(const Group& g, Mode m, size_t rows) {
  const size_t count = rows * kHidden;
  std::vector<size_t> wrong(g_world);
  std::vector<OnecatGraphCache> cache(g_world);
  run_ranks([&](int r) {
    Q4_OK(onecat_graph_cache_create(g.sess[r], &cache[r]));
    Q4_OK(onecat_graph_begin_capture(cache[r], g.st[r]));
    OnecatStatus st = ONECAT_OK;
    issue(g, r, kSumInPlace, rows, g.st[r], &st);
    Q4_OK(st);
    Q4_OK(onecat_graph_end_capture(cache[r], 1u, g.st[r]));
    for (int round = 200; round < 203; ++round) {
      queue_input(g, r, round, count, g.send[r]);
      Q4_OK(onecat_graph_launch(cache[r], 1u, g.st[r]));
      const auto got = download(g, r, g.send[r], count);
      for (size_t i = 0; i < count; ++i) {
        wrong[r] += !is_right(got[i], round, i, ordered(g.route(), rows));
      }
    }
  });
  for (int r = 0; r < g_world; ++r) {
    CHECK(wrong[r] == 0, "%s, graph of %zu rows, rank %d: %zu wrong words", kModeName[m], rows, r,
          wrong[r]);
    onecat_graph_cache_destroy(cache[r]);
  }
}

// The card memory of the reserve is what the planner counts, and no later call takes more.
void check_memory(const Group& g, Mode m) {
  const size_t call = kMaxRows * kHidden * 2;
  const uint64_t want = m == kCopyPath ? call * g_world : call / g_world * (g_world - 1);
  run_ranks([&](int r) {
    OnecatStatus st = ONECAT_OK;
    issue(g, r, kSumInPlace, 8, g.st[r], &st);  // what the first call of any kind brings
    Q4_OK(st);
    Q4_OK(onecat_session_sync(g.sess[r]));
  });
  for (int r = 0; r < g_world; ++r) {
    const uint64_t before = g.free_bytes(r);
    Q4_OK(onecat_comm_reserve_copy_path(g.comm[r], call, g.st[r]));
    const uint64_t took = before - g.free_bytes(r);
    std::printf("  %s, rank %d: reserve took %.1f MiB, planned %.1f\n", kModeName[m], r,
                took / 1048576.0, want / 1048576.0);
    CHECK(took >= want && took <= want + (4u << 20), "reserve and plan differ");
  }
  std::vector<uint64_t> first(g_world);
  for (int round = 0; round < 3; ++round) {
    run_ranks([&](int r) {
      OnecatStatus st = ONECAT_OK;
      issue(g, r, kReduceScatterThenGather, kMaxRows, g.st[r], &st);
      Q4_OK(st);
      Q4_OK(onecat_session_sync(g.sess[r]));
    });
    for (int r = 0; r < g_world; ++r) {
      if (round == 0) first[r] = g.free_bytes(r);
      CHECK(first[r] == g.free_bytes(r), "%s, rank %d: a later call allocates", kModeName[m], r);
    }
  }
}

// One half layer of the prefill: the kernels and the copy path sum everything, then gather.
double time_lap(const Group& g, size_t rows, int repeats) {
  std::vector<double> us(g_world);
  std::atomic<int> ready{0};
  run_ranks([&](int r) {
    OnecatStatus st = ONECAT_OK;
    issue(g, r, kReduceScatterThenGather, rows, g.st[r], &st);
    Q4_OK(st);
    Q4_OK(onecat_stream_sync(g.st[r]));
    ++ready;
    while (ready < g_world) std::this_thread::yield();
    const double t0 = now_us();
    for (int i = 0; i < repeats; ++i) {
      issue(g, r, kReduceScatterThenGather, rows, g.st[r], &st);
      Q4_OK(st);
    }
    Q4_OK(onecat_stream_sync(g.st[r]));
    us[r] = (now_us() - t0) / repeats;
  });
  return *std::max_element(us.begin(), us.end());
}

}  // namespace

int main(int argc, char** argv) {
  const int laps = argc == 3 && std::string(argv[1]) == "--laps" ? std::atoi(argv[2]) : 0;
  int32_t n = 0;
  if (onecat_device_count(&n) != ONECAT_OK || n < 2) {
    std::printf("[SKIP] needs two cards\n");
    return 77;
  }
  g_world = n >= 4 ? 4 : 2;
  Watchdog dog(110);
  make_pool();
  size_t order_shows = 0;
  for (size_t i = 0; i < 100000; ++i) order_shows += expected(0, i) != expected(0, i, true);
  CHECK(g_world == 2 || order_shows > 0, "the inputs do not show the order of the sum");

  std::vector<Mode> modes{kKernels};
  int route = 0;
  {
    Group g;
    route = g.route();
    if (route == ONECAT_COMM_ROUTE_HOST) modes.push_back(kCopyPath);
    if (route == ONECAT_COMM_ROUTE_HOST || route == ONECAT_COMM_ROUTE_PEER) modes.push_back(kScatter);
  }
  const char* const route_name[] = {"none", "NVLink", "peer access", "host RAM"};
  std::printf("%d cards, route: %s\n", g_world, route_name[route]);
  if (modes.size() == 1) {
    std::printf("[SKIP] set ONECAT_DISABLE_NVLINK=1 or ONECAT_Q4_PEER_ONLY=1\n");
    return 77;
  }

  for (const Mode m : modes) {
    Group g;
    for (int r = 0; r < g_world; ++r) {
      Q4_OK(onecat_memcpy_h2d_async(g.pool[r], g_pool.data(), kPool * 2, g.st[r]));
      Q4_OK(onecat_stream_sync(g.st[r]));
    }
    g.set(m);
    if (m != kKernels) check_memory(g, m);
    int round = 0;
    for (const size_t rows : {size_t{4096}, size_t{4093}, size_t{1025}, size_t{260}, size_t{256}}) {
      for (const Op op : {kSumInPlace, kSum, kReduceScatter, kReduceScatterThenGather}) {
        if (rows != 4093) check_route(g, m, op, rows);
        check_values(g, m, op, rows, round++);
      }
    }
    for (int i = 0; i < 20; ++i) check_values(g, m, static_cast<Op>(i % 4), 1025, round++);
    for (const int late : {0, g_world - 1}) check_chain(g, m, late);
    for (const size_t rows : {size_t{1}, size_t{8}, size_t{64}, kChainRows}) check_graph(g, m, rows);
    std::printf("  %s: values done, %d failures so far\n", kModeName[m], g_failures);
  }

  if (laps > 0) {
    Group g;
    for (const size_t rows : {size_t{4096}, size_t{1024}}) {
      double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {};
      for (int lap = 0; lap < laps; ++lap) {
        std::printf("rows %zu lap %d:", rows, lap);
        for (size_t turn = 0; turn < modes.size(); ++turn) {
          const Mode m = modes[(turn + lap) % modes.size()];
          g.set(m);
          const double us = time_lap(g, rows, 20);
          lo[m] = std::min(lo[m], us);
          hi[m] = std::max(hi[m], us);
          std::printf("  %s %.0f", kModeName[m], us);
        }
        std::printf(" us\n");
      }
      for (const Mode m : modes) {
        std::printf("rows %zu %-10s %.0f .. %.0f us for a sum and a gather\n", rows, kModeName[m],
                    lo[m], hi[m]);
      }
    }
  }
  std::printf("%s\n", g_failures ? "FAILED" : "PASSED");
  return g_failures ? 1 : 0;
}

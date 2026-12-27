// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Built by sim_copy_scatter.sh. Streams are threads that work off a queue, an event is the last
// record of it, as in CUDA; a wait takes the record that stands when it is issued.
#include "onecat/types.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <thread>
#include <vector>

struct Flag {
  std::mutex mu;
  std::condition_variable cv;
  bool set = false;
  void raise() {
    std::lock_guard<std::mutex> lk(mu);
    set = true;
    cv.notify_all();
  }
  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return set; });
  }
};

struct Stream {
  std::mutex mu;
  std::condition_variable cv;
  std::queue<std::function<void()>> q;
  bool stop = false;
  std::mt19937 rng;
  std::thread t;
  explicit Stream(uint32_t seed) : rng(seed), t([this] { work(); }) {}
  ~Stream() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_all();
    t.join();
  }
  void push(std::function<void()> f) {
    {
      std::lock_guard<std::mutex> lk(mu);
      q.push(std::move(f));
    }
    cv.notify_all();
  }
  void work() {
    for (;;) {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return stop || !q.empty(); });
      if (q.empty()) return;
      auto f = std::move(q.front());
      q.pop();
      lk.unlock();
      if (rng() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
      f();
    }
  }
};

struct Event {
  std::mutex mu;
  std::shared_ptr<Flag> last;
};

using cudaStream_t = Stream*;
using cudaEvent_t = Event*;
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum { cudaStreamNonBlocking, cudaEventDisableTiming, cudaHostAllocPortable };
enum { cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };

std::atomic<uint32_t> g_seed{1};
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, int) { *s = new Stream(g_seed++); return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, int) { *e = new Event; return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
  auto f = std::make_shared<Flag>();
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->last = f;
  }
  s->push([f] { f->raise(); });
  return cudaSuccess;
}
std::shared_ptr<Flag> last_record(cudaEvent_t e) {
  std::lock_guard<std::mutex> lk(e->mu);
  return e->last;
}
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, int) {
  if (auto f = last_record(e)) s->push([f] { f->wait(); });
  return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  if (auto f = last_record(e)) f->wait();
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int, cudaStream_t st) {
  st->push([=] { std::memmove(d, s, n); });
  return cudaSuccess;
}
cudaError_t cudaMemcpyPeerAsync(void* d, int, const void* s, int, size_t n, cudaStream_t st) {
  return cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToDevice, st);
}
void* exact(size_t n) {
  void* p = std::malloc(n);
  std::memset(p, 0xEE, n);
  return p;
}
cudaError_t cudaMalloc(void** p, size_t n) { *p = exact(n); return cudaSuccess; }
cudaError_t cudaHostAlloc(void** p, size_t n, int) { *p = exact(n); return cudaSuccess; }
cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaGetLastError() { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "error"; }

namespace onecat::detail {
void set_last_error(const char* fmt, ...) {
  va_list a;
  va_start(a, fmt);
  std::vfprintf(stderr, fmt, a);
  std::fputc('\n', stderr);
  va_end(a);
}
}  // namespace onecat::detail

namespace onecat::comm {
inline constexpr int32_t kMaxP2PRanks = 8;
#include "copy_path.inc"
struct P2PGroup {
  int32_t world_size = 0;
  bool host_mapped = false;
  int32_t device_ids[kMaxP2PRanks] = {};
  CopyPath copy_path;
};
}  // namespace onecat::comm
struct OnecatCommStub {
  onecat::comm::P2PGroup* p2p_group;
  int32_t rank;
  int32_t device_id;
};
#define OnecatComm const OnecatCommStub*
namespace onecat::comm {
#include "exchange.inc"
}  // namespace onecat::comm
#undef OnecatComm

namespace {

using onecat::comm::ScatterCall;
constexpr size_t kVec = 16;

// Byte `i` of rank `r` in round `k`.
uint8_t byte_of(int r, int k, size_t i) {
  return static_cast<uint8_t>((i * 2654435761u + r * 40503u + k * 9973u) >> 7);
}

// Queued on `st` like a caller's own work, so that input and result really pass through the stream.
struct Run {
  int W;
  bool host;
  size_t slice, count;
  long checked = 0;
};

bool run(Run& c, int rounds) {
  onecat::comm::P2PGroup g;
  g.world_size = c.W;
  g.host_mapped = c.host;
  std::atomic<long> wrong{0}, checked{0};
  std::vector<std::thread> ranks;
  onecat::comm::AgreeingBarrier end;
  for (int r = 0; r < c.W; ++r) {
    ranks.emplace_back([&, r] {
      const OnecatCommStub comm{&g, r, r};
      Stream* st = new Stream(1000 + r);
      std::mt19937 rng(r + 1);
      std::vector<uint8_t> x(c.count), own(c.slice), y(c.count), parts(c.slice * (c.W - 1));
      const auto len = [&](int p) {
        return std::min(c.count, (p + 1) * c.slice) - std::min(c.count, p * c.slice);
      };
      for (int k = 0; k < rounds; ++k) {
        if (rng() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 2000));
        st->push([&, k] {
          for (size_t i = 0; i < c.count; ++i) x[i] = byte_of(r, k, i);
        });
        // Reduce-scatter without its sum: the peers' parts of this rank's slice.
        const ScatterCall rs{x.data(), nullptr, c.slice, c.count, false};
        uint8_t* stage = nullptr;
        OnecatStatus s = scatter_exchange(&comm, rs, c.slice * (c.W - 1), st, &stage, [&] {
          st->push([&, k, stage, late = rng() % 4 == 0] {
            // A card that lags behind its peers: nothing may touch its stage before it is read.
            if (late) std::this_thread::sleep_for(std::chrono::milliseconds(4));
            for (int s = 1; s < c.W; ++s) {
              const int p = (r + s) % c.W;
              for (size_t i = 0; i < len(r); ++i) {
                wrong += stage[(s - 1) * c.slice + i] != byte_of(p, k, r * c.slice + i);
              }
              checked += len(r);
            }
            std::memset(x.data(), 0xDD, x.size());  // the caller may overwrite its input now
            for (size_t i = 0; i < len(r); ++i) own[i] = byte_of(r, k + 500, i);
          });
          return cudaSuccess;
        });
        if (s != ONECAT_OK) std::_Exit(3);
        if (k % 5 >= 3) continue;  // reduce-scatters in a row: only their own waits order them
        const bool in_place = k % 2 == 1;
        if (in_place) {
          st->push([&] { std::copy_n(own.data(), len(r), y.data() + std::min(c.count, r * c.slice)); });
        }
        const uint8_t* src = in_place ? y.data() + std::min(c.count, r * c.slice) : own.data();
        const ScatterCall ag{src, y.data(), c.slice, c.count, true};
        s = scatter_exchange(&comm, ag, 0, st, nullptr, [&] {
          if (!in_place) {
            st->push([&] { std::copy_n(own.data(), len(r), y.data() + std::min(c.count, r * c.slice)); });
          }
          return cudaSuccess;
        });
        if (s != ONECAT_OK) std::_Exit(3);
        st->push([&, k] {
          for (int p = 0; p < c.W; ++p) {
            for (size_t i = 0; i < len(p); ++i) wrong += y[p * c.slice + i] != byte_of(p, k + 500, i);
            checked += len(p);
          }
          std::memset(y.data(), 0xCC, y.size());
          std::memset(own.data(), 0xCC, own.size());
        });
      }
      Flag f;
      st->push([&] { f.raise(); });
      f.wait();
      (void)end.arrive_and_agree(c.W, r, true);
      delete st;
    });
  }
  for (auto& t : ranks) t.join();
  for (int r = 0; r < c.W; ++r) g.copy_path.release_rank(r);
  c.checked = checked;
  if (wrong != 0) {
    std::printf("[FAIL] %d ranks, %s, slice %zu, count %zu: %ld wrong bytes\n", c.W,
                c.host ? "host RAM" : "peer access", c.slice, c.count, wrong.load());
  }
  return wrong == 0;
}

}  // namespace

int main() {
  bool ok = true;
  long checked = 0;
  for (const int W : {2, 4, 8}) {
    for (const bool host : {true, false}) {
      // Whole slices, a short last one, an empty last one, slices of a few vectors.
      const size_t s = 40 * kVec;
      for (const auto& [slice, count] : {std::pair{s, W * s}, std::pair{s, W * s - 3 * kVec},
                                         std::pair{s, (W - 1) * s}, std::pair{3 * kVec, W * 3 * kVec}}) {
        Run c{W, host, slice, count};
        ok = run(c, 30) && ok;
        checked += c.checked;
      }
    }
  }
  std::printf("%s: %ld bytes compared\n", ok ? "passed" : "FAILED", checked);
  return ok ? 0 : 1;
}

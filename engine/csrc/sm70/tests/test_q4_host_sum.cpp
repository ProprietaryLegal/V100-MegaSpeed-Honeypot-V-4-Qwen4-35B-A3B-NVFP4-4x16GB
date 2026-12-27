// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// ONECAT_DISABLE_NVLINK=1 test_q4_host_sum host_sum.fp16 [--quick | --inputs | --split]
// Inputs in order: first 256 FP16 embedding rows per TP4 shard, then layer 2's
// mlp_hyper_connection norm, down, up and injection (unpacked, rank zero).
#include "comm/host_sum.hpp"
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_norm_quant.h"
#include "q4_test_util.hpp"
#include "q4_split_events.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <fstream>
#include <numeric>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace q4test;
namespace tmix = onecat::comm::host_sum::timing;
using Words = std::vector<uint16_t>;
constexpr int W = 4, H = 2048, K = 8192, L = 256, Max = 4096;
constexpr int Pool = 256 * H, Weights = K + 2 * K * L + 4 * K;
constexpr int Laps = 6, Chain = 33;
constexpr std::array<int, 10> BackToBack{4095, 65, 257, 8, 131, 1024, 4096, 64, 65, 257};
constexpr int SavedRows = std::accumulate(BackToBack.begin(), BackToBack.end(), 0);
static_assert(SavedRows >= Chain * 8 && SavedRows >= 2 * 128);
constexpr auto FP = ONECAT_DTYPE_FP16;

[[noreturn]] void fail(const char* what) {
  std::fprintf(stderr, "FAIL %s\n", what);
  std::_Exit(1);
}

struct Input {
  Words raw, probes, paired, ordered;

  explicit Input(const char* path) {
    raw.resize(W * Pool + Weights);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2) || f.peek() != EOF)
      fail("missing or wrong size host_sum.fp16");
    for (auto x : raw) {
      if ((x & 0x7c00) == 0x7c00) fail("nonfinite model words");
    }
    probes.assign(raw.begin(), raw.begin() + W * Pool);
    // An all-minus-zero sum, an order witness, a tie, and the smallest subnormal.
    constexpr uint16_t v[W][4] = {{0x8000, 0x7800, 0x3c00, 1}, {0x8000, 0x0400, 0x1000, 0},
                                   {0x8000, 0xf800, 0, 0}, {0x8000, 0, 0, 0}};
    for (int r = 0; r < W; ++r)
      for (int i = 0; i < Pool; i += H)
        std::copy_n(v[r], 4, probes.data() + r * Pool + i);
    for (int i = 0; i < Pool; ++i) {
      const auto at = [&](int r) { return static_cast<float>(half_to_double(probes[r * Pool + i])); };
      paired.push_back(double_to_half((at(0) + at(2)) + (at(1) + at(3))));
      ordered.push_back(double_to_half(((at(0) + at(1)) + at(2)) + at(3)));
    }
    if (paired[0] != 0x8000 || paired[1] != 0x0400 || ordered[1] != 0 ||
        ordered[2] != 0x3c00 || ordered[3] != 1) fail("reference arithmetic");
    std::printf("MEASURED input %zu FP16 words, %d reference sums in each order\n",
                raw.size(), Pool);
  }
};

std::barrier together(W);
std::array<size_t, W> checked{};
std::array<double, W> elapsed{};
std::array<OnecatSession, W> sessions{};
std::array<OnecatComm, W> comms{};

struct Rank {
  int r;
  OnecatSession session;
  OnecatStream st;
  OnecatComm comm;
  OnecatGraphCache cache{};
  std::vector<uint16_t*> allocations;
  uint16_t *probe, *embed, *norm, *down, *up, *inject, *send, *hidden, *partial;
  uint16_t *resid, *hyper, *x, *inj_in, *inj_out, *lora, *chain;
  const Input& in;

  uint16_t* alloc(size_t words) {
    void* p = nullptr;
    Q4_OK(onecat_vram_alloc(session, words * 2, &p));
    allocations.push_back(static_cast<uint16_t*>(p));
    return allocations.back();
  }
  void put(uint16_t* dst, const uint16_t* src, size_t n) {
    Q4_OK(onecat_memcpy_h2d_async(dst, src, 2 * n, st));
  }
  void copy(uint16_t* dst, const uint16_t* src, size_t n) {
    Q4_OK(onecat_memcpy_d2d_async(dst, src, 2 * n, st));
  }
  Words get(const uint16_t* src, size_t n) {
    Words out(n);
    Q4_OK(onecat_memcpy_d2h_async(out.data(), src, n * 2, st));
    Q4_OK(onecat_stream_sync(st));
    return out;
  }
  void drain() {
    Q4_OK(onecat_stream_sync(st));
    together.arrive_and_wait();
  }
  void mode(bool short_sums, bool long_sums) {
    drain();
    Q4_OK(onecat_comm_set_host_sum_routes(comm, short_sums, long_sums));
    if (onecat_comm_host_sum_active(comm) != short_sums ||
        onecat_comm_host_sum_long_active(comm) != long_sums) fail("switch not applied");
    together.arrive_and_wait();
  }
  uint64_t bulk() const {
    return onecat::comm::host_sum::completed_bulk(comm);
  }
  void witness(uint64_t before, uint64_t expected) const {
    const auto actual = bulk() - before;
    if (actual != expected) {
      std::fprintf(stderr, "FAIL rank=%d bulk completions=%llu expected=%llu\n", r,
                   static_cast<unsigned long long>(actual), static_cast<unsigned long long>(expected));
      std::_Exit(1);
    }
  }
  uint32_t phase() const {
    uint32_t bit = 0;
    if (!onecat::comm::host_sum::read_phase(comm, bit)) fail("missing relay");
    return bit;
  }

  Rank(int rank, const Input& data)
      : r(rank), session(sessions[r]), st(onecat_session_compute_stream(session)),
        comm(comms[r]), in(data) {
    Q4_OK(onecat_session_bind_thread(session));
    if (onecat_comm_route(comm) != ONECAT_COMM_ROUTE_HOST) fail("need host mapping on four cards");
    Q4_OK(onecat_comm_set_host_sum(comm, true));
    Q4_OK(onecat_comm_set_copy_scatter(comm, true));
    Q4_OK(onecat_comm_reserve_copy_path(comm, Max * H * 2, st));
    Q4_OK(onecat_gemm_fp16_load_code(session, st));
    Q4_OK(onecat_graph_cache_create(session, &cache));
    probe = alloc(Pool * 2);
    embed = alloc(Pool * 2);
    norm = alloc(Weights);
    down = norm + K;
    up = down + K * L;
    inject = up + K * L;
    for (int i : {0, Pool}) {
      put(probe + i, in.probes.data() + r * Pool, Pool);
      put(embed + i, in.raw.data() + r * Pool, Pool);
    }
    put(norm, in.raw.data() + W * Pool, Weights);
    send = alloc(Max * H);
    hidden = alloc(Max * H);
    partial = alloc(Max * H / W);
    Q4_OK(onecat_memset_async(partial, 0x7f, Max * H * 2 / W, st));
    resid = alloc(Max * K);
    hyper = alloc(Max * K);
    x = alloc(Max * K);
    inj_in = alloc(Max * 4);
    inj_out = alloc(Max * 4);
    lora = alloc(Max * L);
    chain = alloc(SavedRows * H);
    // Shared residual and injection values. Rank-specific block outputs below.
    put(resid, in.raw.data(), W * Pool);
    for (int i = W * Pool; i < Max * K; i *= 2) copy(resid + i, resid, i);
    put(inj_in, in.raw.data(), Max * 4);
    drain();
  }
  ~Rank() {
    onecat_graph_cache_destroy(cache);
    for (auto* p : allocations) onecat_vram_free(session, p);
  }

  void fill(int rows, int shift, bool test) {
    const auto* p = (test ? probe : embed) + shift;
    for (int i = 0; i < rows * H; i += Pool) copy(send + i, p, std::min(Pool, rows * H - i));
  }
  void sum(int rows, bool inplace) {
    Q4_OK(onecat_comm_all_reduce(comm, send, inplace ? send : hidden, rows * H, FP, st));
  }
  void verify(const uint16_t* actual, const uint16_t* wanted, size_t n, int rows, const char* label) {
    for (size_t i = 0; i < n; ++i) {
      if (actual[i] != wanted[i] || (actual[i] & 0x7c00) == 0x7c00) {
        std::fprintf(stderr, "FAIL %s rank=%d rows=%d word=%zu got=%04x expected=%04x\n",
                     label, r, rows, i, actual[i], wanted[i]);
        std::_Exit(1);
      }
    }
    checked[r] += n;
  }
  void check_sum(const uint16_t* actual, int rows, int shift) {
    const auto& ref = rows <= 64 ? in.paired : in.ordered;
    for (int i = 0; i < rows * H;) {
      const int at = (i + shift) % Pool;
      const int n = std::min(rows * H - i, Pool - at);
      verify(actual + i, ref.data() + at, n, rows, "FP32 sum");
      i += n;
    }
  }

  void sums(bool host, bool quick) {
    mode(host, host);
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 63, 64, 65, 127, 128, 131, 209, 255, 256,
                     257, 418, 836, 1024, 4095, 4096}) {
      if (quick && rows != 1 && rows != 64 && rows != 65 && rows != 4096) continue;
      for (bool inplace : {false, true}) {
        const int shift = (rows * 137 + static_cast<int>(inplace) * 257) % 256 * H;
        fill(rows, shift, true);
        Q4_OK(onecat_memset_async(hidden, 0x7f, rows * H * 2, st));
        together.arrive_and_wait();
        const auto count = bulk();
        sum(rows, inplace);
        drain();
        witness(count, host && rows > 64);
        const auto got = get(inplace ? send : hidden, rows * H);
        check_sum(got.data(), rows, shift);
      }
    }
    if (!quick) {
      // Change the input, shape and destination without draining the copy streams.
      drain();
      int offset = 0;
      const auto count = bulk();
      for (size_t j = 0; j < BackToBack.size(); ++j) {
        const int rows = BackToBack[j];
        fill(rows, (j * 29 % 256) * H, true);
        sum(rows, j % 2);
        copy(chain + offset, j % 2 ? send : hidden, rows * H);
        offset += rows * H;
      }
      drain();
      witness(count, host ? 8 : 0);  // eight of the ten calls exceed 64 rows
      const auto v = get(chain, SavedRows * H);
      offset = 0;
      for (size_t j = 0; j < BackToBack.size(); ++j) {
        check_sum(v.data() + offset, BackToBack[j], (j * 29 % 256) * H);
        offset += BackToBack[j] * H;
      }
    }
    // An unchanged graph address sees fresh inputs, including when a rank arrives late.
    for (int rows : {8, 128}) {
      drain();
      const uint64_t key = 100 + rows + host;
      const auto count = bulk();
      Q4_OK(onecat_graph_begin_capture(cache, st));
      sum(rows, true);
      Q4_OK(onecat_graph_end_capture(cache, key, st));
      const auto before = phase();
      together.arrive_and_wait();
      const int calls = rows == 8 && !quick ? Chain : 3;
      for (int i = 0; i < calls; ++i) {
        fill(rows, (i * 37 % 256) * H, true);
        if (i == 1 && r == 3) std::this_thread::sleep_for(std::chrono::microseconds(200));
        Q4_OK(onecat_graph_launch(cache, key, st));
        copy(chain + i * rows * H, send, rows * H);
      }
      drain();
      witness(count, 0);  // even a long captured sum must stay on the GPU
      if ((phase() != before) != (host && rows == 8)) fail("wrong graph exchange route");
      const auto v = get(chain, calls * rows * H);
      for (int i = 0; i < calls; ++i) check_sum(v.data() + i * rows * H, rows, (i * 37 % 256) * H);
    }
    drain();
    if (!r) std::printf("checked both sum destinations and graph chains host=%d\n", host);
  }

  void independent_routes() {
    for (bool short_only : {true, false}) {
      mode(short_only, !short_only);
      for (int rows : {8, 65}) {
        fill(rows, 0, true);
        drain();
        const auto bit = phase();
        const auto count = bulk();
        together.arrive_and_wait();
        sum(rows, true);
        drain();
        witness(count, !short_only && rows == 65);
        if ((phase() != bit) != (short_only && rows == 8)) fail("wrong short sum route");
        const auto got = get(send, rows * H);
        check_sum(got.data(), rows, 0);
      }
    }
    if (!r) std::puts("checked independent short and long routes on every rank");
  }

  void project(int first, int rows, uint16_t* dst) {
    auto* a = x + first * K;
    auto* z = lora + first * L;
    OnecatGemmFp16Desc g{a, down, nullptr, z, rows, L, K, 1.f, 0.f, false, true};
    Q4_OK(onecat_gemm_fp16(session, &g, st));
    Q4_OK(onecat_silu_scale_fp16(z, z, static_cast<int64_t>(rows) * L, 0.25f, st));
    Q4_OK(onecat_hc_up_mix(z, up, a, dst, rows, st));
  }

  // Same matrix shapes and offsets as hc.rs. Use a separate residual destination so
  // every timed call starts with the same real inputs. No resets inside the interval.
  void mix(int rows, bool host) {
    const bool split = rows > 8 && !host;
    const int stride = (rows + W - 1) / W;
    if (split) {
      Q4_OK(onecat_comm_reduce_scatter_fp16(comm, send, hidden, stride * H, rows * H, st));
    } else {
      sum(rows, false);
    }
    after_sum(rows, split, hidden);
  }

  void after_sum(int rows, bool split, uint16_t* input, tmix::Events* events = nullptr) {
    const int stride = (rows + W - 1) / W;
    const int first = split ? r * stride : 0;
    const int local = split ? std::min(stride, rows - first) : rows;
    OnecatHcCombineDesc d{resid + first * K, input + first * H, inj_in + first * 4, norm,
                          rows == 8 ? nullptr : inject, hyper + first * K, x,
                          rows == 8 ? nullptr : inj_out, local, 4, H, 1.0e-6f, true};
    if (rows == 8) {
      Q4_OK(onecat_hc_combine_rms_norm_fp16(&d, st));
      OnecatHcMixInPlaceDesc small{x, down, inject, up, lora, inj_out, hidden, rows};
      Q4_OK(onecat_hc_mix_m8_in_place(&small, st));
      return;
    }
    Q4_OK(onecat_hc_combine_rms_norm_inj_fp16(&d, st));
    if (events) events->mark(events->combined);
    if (split) {
      project(0, local, partial);
      Q4_OK(onecat_comm_all_gather(comm, partial, hidden, stride * H, FP, st));
    } else {
      for (int i = 0; i < rows; i += stride) project(i, std::min(stride, rows - i), hidden + i * H);
    }
  }

  void issue(int rows, bool host) {
    if (rows == 8) {
      Q4_OK(onecat_graph_launch(cache, 31 + host, st));
    } else {
      mix(rows, host);
    }
  }
  void check_mix(int rows) {
    const int stride = (rows + W - 1) / W;
    const int first = rows == 8 ? 0 : r * stride;
    const int local = rows == 8 ? rows : std::min(stride, rows - first);
    Words h, y, i, mean;
    for (bool host : {false, true}) {
      mode(host && rows == 8, host && rows > 64);
      fill(rows, 0, false);
      drain();
      mix(rows, host);
      drain();
      if (rows == 8) {
        Q4_OK(onecat_graph_begin_capture(cache, st));
        mix(rows, host);
        Q4_OK(onecat_graph_end_capture(cache, 31 + host, st));
        together.arrive_and_wait();
      }
      fill(rows, 17 * H, false);
      for (auto* p : {hyper, hidden, inj_out}) {
        int cols = p == hyper ? K : p == hidden ? H : 4;
        Q4_OK(onecat_memset_async(p, 0x7f, rows * cols * 2, st));
      }
      drain();
      const auto before = phase();
      const auto count = bulk();
      together.arrive_and_wait();
      issue(rows, host);
      drain();
      witness(count, host && rows > 64);
      if ((phase() != before) != (host && rows == 8)) fail("wrong mixer exchange route");
      auto actual = get(hidden, rows * H);
      auto residual = get(hyper + first * K, local * K);
      auto logits = get(inj_out + (host ? first * 4 : 0), local * 4);
      // The old draft mean tap gathers one slice per rank, the new one is local.
      drain();
      if (rows != 8 && !host) {
        Q4_OK(onecat_hc_stream_mean_fp16(hyper + first * K, partial, local, 4, H, st));
        Q4_OK(onecat_comm_all_gather(comm, partial, hidden, stride * H, FP, st));
      } else {
        Q4_OK(onecat_hc_stream_mean_fp16(hyper, hidden, rows, 4, H, st));
      }
      drain();
      auto tap = get(hidden, rows * H);
      if (!host) {
        h = std::move(actual);
        y = std::move(residual);
        i = std::move(logits);
        mean = std::move(tap);
        if (std::count_if(h.begin(), h.end(), [](uint16_t a) { return a & 0x7fff; }) <
            rows * H / 2) fail("empty HC output");
      } else {
        verify(actual.data(), h.data(), h.size(), rows, "mixed hidden");
        verify(residual.data(), y.data(), y.size(), rows, "residual");
        verify(logits.data(), i.data(), i.size(), rows, "inject");
        verify(tap.data(), mean.data(), mean.size(), rows, "draft mean");
      }
    }
    drain();
    if (!r) std::printf("checked full hidden, residual, inject and mean: rows=%d\n", rows);
  }

  void laps(int rows) {
    const int reps = rows == 8 ? 324 : 6;
    std::array<double, Laps> old{}, now{};
    for (int lap = 0; lap < Laps; ++lap) {
      for (bool host : {bool(lap & 1), !bool(lap & 1)}) {
        mode(host && rows == 8, host && rows > 64);
        fill(rows, (lap + 1) * H, false);
        drain();
        issue(rows, host);
        drain();
        const auto count = bulk();
        const double t = now_us();
        for (int j = 0; j < reps; ++j) issue(rows, host);
        Q4_OK(onecat_stream_sync(st));
        elapsed[r] = (now_us() - t) / reps;
        witness(count, host && rows > 64 ? reps : 0);
        together.arrive_and_wait();
        (host ? now : old)[lap] = *std::max_element(elapsed.begin(), elapsed.end());
      }
      if (!r) std::printf("MEASURED rows=%d lap=%d n=%d scatter=%.3f host=%.3f us/mix\n",
                          rows, lap + 1, reps, old[lap], now[lap]);
      if (!r && rows > 64)
        std::printf("MEASURED bulk witness per rank, scatter=0 host=%d\n", reps);
    }
    if (!r) {
      const auto [lo, hi] = std::minmax_element(old.begin(), old.end());
      int wins = 0;
      for (int j = 0; j < Laps; ++j) wins += old[j] - now[j] > *hi - *lo;
      std::printf("rows=%d control spread=%.3f us, gains beyond spread %d/%d: %s\n",
                  rows, *hi - *lo, wins, Laps, wins == Laps ? "GAIN" : "NOT SHOWN");
    }
  }

  // End on a bad call. All four rank threads must leave, and none can reuse the slot.
  void bad_call() {
    mode(true, true);
    const auto before = bulk();
    const auto status = onecat_comm_all_reduce(comm, send + (r == 2), hidden, 65 * H, FP, st);
    if (status != (r == 2 ? ONECAT_ERR_INVALID_ARG : ONECAT_ERR_COMM)) fail("rank error agreement");
    if (onecat_comm_all_reduce(comm, send, hidden, 8 * H, FP, st) != ONECAT_ERR_COMM)
      fail("reused a failed group");
    drain();
    witness(before, 0);
    if (!r) std::puts("checked rank error agreement and refusal after failure");
  }
};

// No scalar timing is accepted until the replay and both ordinary controls
// have produced the same words as scatter on this input.
struct Reference {
  int rows, first, local;
  Words hidden, resid, inject;

  Reference(Rank& a, int n) : rows(n), first(n == 8 ? 0 : a.r * (n / W)),
                               local(n == 8 ? n : n / W) {
    a.check_mix(n);  // preloads and checks both routes and captures the normal graphs
    a.mode(false, false);
    a.fill(n, 31 * H, false);
    a.drain();
    a.issue(n, false);
    a.drain();
    hidden = a.get(a.hidden, n * H);
    resid = a.get(a.hyper + first * K, local * K);
    inject = a.get(a.inj_out, local * 4);
    if (std::count_if(hidden.begin(), hidden.end(), [](uint16_t v) { return v & 0x7fff; })
        < n * H / 2) fail("empty split reference");
    a.mode(n == 8, n > 64);
  }

  void clear(Rank& a) const {
    Q4_OK(onecat_memset_async(a.hidden, 0x7f, rows * H * 2, a.st));
    Q4_OK(onecat_memset_async(a.hyper, 0x7f, rows * K * 2, a.st));
    Q4_OK(onecat_memset_async(a.inj_out, 0x7f, rows * 4 * 2, a.st));
    a.drain();
  }

  void check(Rank& a) const {
    auto same = [&](uint16_t* p, const Words& ref, const char* label) {
      const auto got = a.get(p, ref.size());
      a.verify(got.data(), ref.data(), ref.size(), rows, label);
    };
    same(a.hidden, hidden, "split hidden");
    same(a.hyper + first * K, resid, "split residual");
    same(a.inj_out + first * 4, inject, "split injection");
    a.drain();
  }

  template<class Issue>
  tmix::Window measure(Rank& a, Issue issue, bool mixer_only = false) const {
    clear(a);
    const auto count = a.bulk();
    const auto bit = a.phase();
    together.arrive_and_wait();
    const auto start = tmix::now();
    for (int i = 0; i < (rows == 8 ? tmix::kReplays : 1); ++i) issue();
    Q4_OK(onecat_stream_sync(a.st));
    const auto end = tmix::now();
    together.arrive_and_wait();
    a.witness(count, rows > 64);
    if ((bit != a.phase()) != (rows == 8 && !mixer_only)) fail("split relay witness");
    check(a);
    return {start, end};
  }

  tmix::Ns plain(Rank& a) const {
    a.issue(rows, true);
    a.drain();
    return measure(a, [&] { a.issue(rows, true); }).duration();
  }
};

void split_mix(Rank& a, tmix::ShortRun& small, tmix::LongRun& big, tmix::WorkerLog& log) {
  using namespace tmix;
  {
    Reference ref(a, 8);
    // The separate graph-chain test never runs in --split. Reuse its allocation.
    static_assert(sizeof(DeviceLog) <= SavedRows * H * sizeof(uint16_t));
    auto* device = reinterpret_cast<DeviceLog*>(a.chain);
    auto instrumented = [&] {
      tmix::rows(a.comm, a.send, a.hidden, a.st, device);
      a.after_sum(8, false, a.hidden);
    };
    Q4_OK(onecat_memset_async(device, 0, sizeof(DeviceLog), a.st));
    instrumented();
    a.drain();
    Q4_OK(onecat_graph_begin_capture(a.cache, a.st));
    instrumented();
    Q4_OK(onecat_graph_end_capture(a.cache, 33, a.st));
    Q4_OK(onecat_graph_launch(a.cache, 33, a.st));
    a.drain();
    small.plain[0] = ref.plain(a);
    Q4_OK(onecat_memset_async(device, 0, sizeof(DeviceLog), a.st));
    a.drain();
    small.clock.first = calibrate(a.st);
    together.arrive_and_wait();
    if (!a.r) observe_worker(a.comm, &log);
    together.arrive_and_wait();
    small.wall = ref.measure(a, [&] { Q4_OK(onecat_graph_launch(a.cache, 33, a.st)); });
    if (!a.r) observe_worker(a.comm, nullptr);
    together.arrive_and_wait();
    small.clock.last = calibrate(a.st);
    Q4_OK(onecat_memcpy_d2h_async(&small.device, device, sizeof(DeviceLog), a.st));
    a.drain();
    small.plain[1] = ref.plain(a);

    // One common input, kept in send. Nothing reads a previous mix's output.
    a.sum(8, true);
    a.drain();
    Q4_OK(onecat_graph_begin_capture(a.cache, a.st));
    a.after_sum(8, false, a.send);
    Q4_OK(onecat_graph_end_capture(a.cache, 34, a.st));
    auto local = [&] { Q4_OK(onecat_graph_launch(a.cache, 34, a.st)); };
    local();
    a.drain();
    small.mixer_only = ref.measure(a, local, true).duration();
  }
  {
    Reference ref(a, 4096);
    Events ev(a.st, big);
    const auto instrumented = [&] {
      Q4_OK(onecat::comm::host_sum_bulk_timed(a.comm, a.send, a.hidden, 4096 * H, a.st, ev.copies));
      ev.mark(ev.hc);
      a.after_sum(4096, false, a.hidden, &ev);
      ev.mark(ev.projected);
    };
    instrumented();
    a.drain();
    big.plain[0] = ref.plain(a);
    ev.begin();
    big.wall = ref.measure(a, instrumented);
    ev.finish();
    big.plain[1] = ref.plain(a);
  }
}
// No scatter allocation on this group. Use exactly the selector reservation
// for 32 chats, then check that one bad short request refuses every peer.
// Submit it first so this check never deliberately traps a kernel in flight.
void check_standalone_and_abort(const Input& input) {
  Q4_OK(onecat_comm_create_local_p2p(sessions.data(), W, comms.data()));
  std::array<std::thread, W> workers;
  for (int r = 0; r < W; ++r) {
    workers[r] = std::thread([&, r] {
      const auto comm = comms[r];
      Q4_OK(onecat_session_bind_thread(sessions[r]));
      const auto st = onecat_session_compute_stream(sessions[r]);
      Q4_OK(onecat_comm_set_host_sum(comm, true));
      constexpr size_t words = 836 * H;
      Q4_OK(onecat_comm_reserve_copy_path(comm, words * 2, st));
      void* raw = nullptr;
      Q4_OK(onecat_vram_alloc(sessions[r], words * 2, &raw));
      Words data(words);
      for (size_t i = 0; i < words; ++i) data[i] = input.probes[r * Pool + i % Pool];
      Q4_OK(onecat_memcpy_h2d_async(raw, data.data(), words * 2, st));
      together.arrive_and_wait();
      Q4_OK(onecat_comm_all_reduce(comm, raw, raw, words, FP, st));
      Q4_OK(onecat_memcpy_d2h_async(data.data(), raw, words * 2, st));
      Q4_OK(onecat_stream_sync(st));
      if (onecat::comm::host_sum::completed_bulk(comm) != 1) fail("missing standalone bulk sum");
      for (size_t i = 0; i < words; ++i)
        if (data[i] != input.ordered[i % Pool]) fail("standalone word table");
      checked[r] += words;
      onecat_vram_free(sessions[r], raw);
    });
  }
  for (auto& worker : workers) worker.join();
  std::puts("checked 836 rows without scatter, one bulk completion per rank");
  std::puts("checking one intentional native abort before short kernel issue");
  for (int r : {2, 0, 1, 3}) {
    void* p = nullptr;
    Q4_OK(onecat_vram_alloc(sessions[r], 8 * H * 2 + 16, &p));
    auto* src = static_cast<uint16_t*>(p) + (r == 2);
    const auto st = onecat_session_compute_stream(sessions[r]);
    const auto code = onecat_comm_all_reduce(comms[r], src, p, 8 * H, FP, st);
    if (code != (r == 2 ? ONECAT_ERR_INVALID_ARG : ONECAT_ERR_COMM)) fail("short abort");
    onecat_vram_free(sessions[r], p);
  }
  for (auto comm : comms) onecat_comm_destroy(comm);
  std::puts("checked short group abort");
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string_view flag = argc == 3 ? argv[2] : "";
  const bool split = flag == "--split";
  if (argc > 3 || (!flag.empty() && flag != "--quick" && flag != "--inputs" && !split))
    fail("usage: test_q4_host_sum host_sum.fp16 [--quick | --inputs | --split]");
  int32_t n = 0;
  if (flag != "--inputs" && (onecat_device_count(&n) != ONECAT_OK || n != W)) {
    std::fprintf(stderr, "INCONCLUSIVE: need exactly four visible cards\n");
    return 77;
  }
  const Input input(argc > 1 ? argv[1] : "host_sum.fp16");
  if (flag == "--inputs") return 0;
  const bool quick = flag == "--quick";
  for (int r = 0; r < W; ++r) Q4_OK(onecat_session_create(r, &sessions[r]));
  Q4_OK(onecat_comm_create_local_p2p(sessions.data(), W, comms.data()));
  static tmix::ShortRun small[W];
  static tmix::LongRun big[W];
  static tmix::WorkerLog worker_log;
  std::array<std::thread, W> workers;
  for (int r = 0; r < W; ++r) {
    workers[r] = std::thread([&, r] {
      Rank rank(r, input);
      if (split) {
        split_mix(rank, small[r], big[r], worker_log);
        return;
      }
      rank.sums(false, quick);
      rank.sums(true, quick);
      rank.independent_routes();
      rank.check_mix(8);
      rank.check_mix(131);
      if (!quick) {
        rank.check_mix(4095);
        rank.check_mix(4096);
        rank.laps(8);
        rank.laps(4096);
      }
      rank.bad_call();
    });
  }
  for (auto& worker : workers) worker.join();
  for (auto comm : comms) onecat_comm_destroy(comm);
  if (!split) check_standalone_and_abort(input);
  for (auto sess : sessions) onecat_session_destroy(sess);
  if (split) {
    const bool sm = tmix::report_short(small, worker_log);
    const bool dma = tmix::report_long(big);
    tmix::require(sm && dma, "clock radius over 5 us for short or 25 us for long");
  }
  const size_t count = checked[0] + checked[1] + checked[2] + checked[3];
  // Per rank and size, the initial comparison counts hidden and draft mean,
  // local residual and injection. The traced and plain checks omit the mean.
  if (split && count != 303760000) fail("incomplete split comparison count");
  std::printf("PASS bytes, %zu FP16 words, four host-mapped ranks, zero mismatches\n", count);
}

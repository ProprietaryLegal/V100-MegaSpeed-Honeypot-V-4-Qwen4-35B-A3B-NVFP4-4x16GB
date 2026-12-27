// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Real TP4 embedding rows and the FP16 attention/MLP mixers of layers 2 and 3.
// --check for a single card under a sanitizer, --timed for four cards.
#include "onecat/comm.h"
#include "onecat/ops_norm_quant.h"
#include "q4_test_util.hpp"
#include "runtime/internal.hpp"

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
using Words = std::vector<uint16_t>;
constexpr int H = 2048, K = 8192, L = 256, M = 8, Sites = 4, Ranks = 4;
constexpr int Pool = 256 * H, Size = K + K * L * 2 + 4 * K;
constexpr int Result = M * (K + K + L + 4 + H);

[[noreturn]] void fail(const char* why) {
  std::fprintf(stderr, "FAIL HC tiles %s\n", why);
  std::_Exit(1);
}

void cu(cudaError_t e) {
  if (e != cudaSuccess) fail(cudaGetErrorString(e));
}

Words read(const char* path) {
  Words words(Ranks * Pool + Sites * Size);
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(words.data()), words.size() * 2) || f.peek() != EOF)
    fail("missing or wrong size input");
  for (auto h : words) if ((h & 0x7c00) == 0x7c00) fail("nonfinite input");
  for (int i = 0; i < Sites; ++i) {
    auto first = words.begin() + Ranks * Pool + i * Size;
    if (std::count_if(first, first + Size, [](auto x){ return x & 0x7fff; }) < Size / 2)
      fail("empty weights");
    for (int j = 0; j < i; ++j)
      if (std::equal(first, first + Size, first - (i - j) * Size)) fail("repeated weights");
  }
  std::printf("MEASURED %zu FP16 words, four distinct mixers\n", words.size());
  return words;
}

std::array<OnecatSession, Ranks> sessions{};
std::array<OnecatComm, Ranks> comms{};
std::array<size_t, Ranks> count{}, nonzero{};
std::barrier together(Ranks);

struct Site {
  uint16_t *norm, *down, *up, *inject, *send, *resid, *logits, *sum;
  uint16_t *hyper, *x, *lora, *inj, *hidden;
};
enum class Mode { Local, Standard, Relay };

struct Rank {
  int r;
  OnecatComm comm;
  OnecatStream st;
  cudaStream_t stream;
  const Words& data;
  std::vector<uint16_t*> buffers;
  Site a[Sites]{};

  uint16_t* alloc(int words) {
    uint16_t* p = nullptr;
    cu(cudaMalloc(&p, words * 2));
    buffers.push_back(p);
    return p;
  }
  void put(uint16_t* dst, const uint16_t* src, int n) {
    cu(cudaMemcpyAsync(dst, src, n * 2, cudaMemcpyHostToDevice, stream));
  }
  Rank(int rank, const Words& input)
      : r(rank), comm(comms[r]), st(onecat_session_compute_stream(sessions[r])),
        stream(onecat::detail::unwrap_stream(st)), data(input) {
    Q4_OK(onecat_session_bind_thread(sessions[r]));
    for (int j = 0; j < Sites; ++j) {
      Site& v = a[j];
      v.norm = alloc(K);
      v.down = alloc(K * L);
      v.up = alloc(K * L);
      v.inject = alloc(K * 4);
      const auto* w = data.data() + Ranks * Pool + j * Size;
      put(v.norm, w, K);
      put(v.down, w + K, K * L);
      put(v.up, w + K + K * L, K * L);
      put(v.inject, w + K + 2 * K * L, K * 4);
      v.send = alloc(M * H);
      v.resid = alloc(M * K);
      v.logits = alloc(M * 4);
      v.sum = alloc(M * H);
      v.hyper = alloc(M * K);
      v.x = alloc(M * K);
      v.lora = alloc(M * L);
      v.inj = alloc(M * 4);
      v.hidden = alloc(M * H);
    }
    sync();
  }
  void sync() const {
    cu(cudaStreamSynchronize(stream));
    if (comm) together.arrive_and_wait();
  }
  ~Rank() {
    for (auto* p : buffers) cu(cudaFree(p));
  }
  void fill(int lap) {
    for (int j = 0; j < Sites; ++j) {
      auto& v = a[j];
      const auto* p = data.data() + ((lap + j) % 8) * M * K;
      put(v.send, p + r * Pool, M * H);
      put(v.resid, p, M * K);
      put(v.logits, p + H, M * 4);
    }
    sync();
  }
  void poison() {
    for (const auto& v : a) {
      cu(cudaMemsetAsync(v.sum, 0xff, M * H * 2, stream));
      for (auto p : {v.x, v.hyper}) cu(cudaMemsetAsync(p, 0xff, M * K * 2, stream));
      cu(cudaMemsetAsync(v.lora, 0xff, M * L * 2, stream));
      cu(cudaMemsetAsync(v.inj, 0xff, M * 4 * 2, stream));
      cu(cudaMemsetAsync(v.hidden, 0xff, M * H * 2, stream));
    }
    sync();
  }
  void issue(Mode mode, bool tiled, bool inject = true) {
    for (const auto& v : a) {
      if (mode != Mode::Local)
        Q4_OK(onecat_comm_all_reduce(comm, v.send, v.sum, M * H, ONECAT_DTYPE_FP16, st));
      OnecatHcCombineDesc combine{v.resid, mode == Mode::Local ? v.send : v.sum,
          v.logits, v.norm, nullptr, v.hyper, v.x, nullptr, M, 4, H, 1.0e-6f, true};
      Q4_OK(onecat_hc_combine_rms_norm_fp16(&combine, st));
      OnecatHcMixInPlaceDesc mix{v.x, v.down, inject ? v.inject : nullptr, v.up,
                                  v.lora, inject ? v.inj : nullptr, v.hidden, M};
      if (tiled) {
        Q4_OK(onecat_hc_mix_m8_tiled(&mix, st));
      } else {
        Q4_OK(onecat_hc_mix_m8_in_place(&mix, st));
      }
    }
  }
  Words outputs(bool inject = true) {
    sync();  // Drain all four streams before the pageable host copies.
    Words out;
    out.resize(Sites * (Result - (inject ? 0 : M * 4)));
    size_t off = 0;
    auto get = [&](uint16_t* p, int n) {
      cu(cudaMemcpyAsync(out.data() + off, p, n * 2, cudaMemcpyDeviceToHost, stream));
      off += n;
    };
    for (const auto& v : a) {
      get(v.hyper, M * K);
      get(v.x, M * K);
      get(v.lora, M * L);
      if (inject) get(v.inj, M * 4);
      get(v.hidden, M * H);
    }
    sync();
    for (auto v : out) if ((v & 0x7c00) == 0x7c00) fail("nonfinite or missing result");
    // The much larger unchanged residual and normalized arrays must not
    // let an empty projection pass the nonzero test.
    size_t pos = 0;
    auto live = [&](int n, const char* why) {
      if (std::none_of(out.begin() + pos, out.begin() + pos + n,
                       [](uint16_t v) { return v & 0x7fff; })) fail(why);
      pos += n;
    };
    for (int j = 0; j < Sites; ++j) {
      pos += M * K * 2;
      live(M * L, "empty low rank");
      if (inject) live(M * 4, "empty injection");
      live(M * H, "empty hidden");
    }
    return out;
  }
  void verify(const Words& ref, bool inject = true) {
    auto got = outputs(inject);
    if (ref.size() != got.size()) fail("result size");
    for (size_t i = 0; i < got.size(); ++i) {
      if (got[i] != ref[i]) {
        std::fprintf(stderr, "rank %d word %zu got=%04x expected=%04x\n", r, i, got[i], ref[i]);
        fail("word changed");
      }
      if (got[i] & 0x7fff) ++nonzero[r];
    }
    count[r] += got.size();
  }
  void safety() {
    for (bool with_inj : {false, true}) {
      fill(with_inj ? 3 : 1);
      poison();
      issue(Mode::Local, false, with_inj);
      const auto ref = outputs(with_inj);
      poison();
      issue(Mode::Local, true, with_inj);
      verify(ref, with_inj);
    }
  }
};

enum class Stage { Whole, Combine, Down, Up };
constexpr int Laps = 6, Replays = 96;
std::array<double, Ranks> us{};

// Inspect the actual nodes before replay. The stage probes copy one
// kernel kind to a new chain, retaining its weights and launch geometry.
// They diagnose costs, never enter the acceptance time.
struct Graph {
  cudaGraphExec_t full{};
  cudaGraphExec_t part[3]{};

  Graph(Rank& rank, Mode mode, bool tiled) {
    rank.issue(mode, tiled);
    rank.sync();
    cudaGraph_t graph{};
    cu(cudaStreamBeginCapture(rank.stream, cudaStreamCaptureModeRelaxed));
    rank.issue(mode, tiled);
    cu(cudaStreamEndCapture(rank.stream, &graph));
    rank.sync();
    size_t n = 0;
    cu(cudaGraphGetNodes(graph, nullptr, &n));
    if (n != Sites * (mode == Mode::Local ? 3u : 4u)) fail("graph length");
    std::vector<cudaGraphNode_t> nodes(n);
    cu(cudaGraphGetNodes(graph, nodes.data(), &n));
    cudaGraph_t stages[3]{};
    cudaGraphNode_t last[3]{};
    if (mode == Mode::Local) for (auto& g : stages) cu(cudaGraphCreate(&g, 0));
    int seen[4]{};
    for (auto node : nodes) {
      cudaKernelNodeParams p{};
      cu(cudaGraphKernelNodeGetParams(node, &p));
      const char* sym = nullptr;
      cu(cudaFuncGetName(&sym, p.func));
      if (!sym) fail("missing kernel name");
      const std::string_view name(sym);
      auto has = [&](const char* k) { return name.find(k) != name.npos; };
      int i;
      if (has("hc_combine_rms_norm_fixed_kernel")) i = 0;
      else if (has(tiled ? "hc_tiles_down_kernel" : "hc_down_silu_inj_m8_in_place_kernel")) i = 1;
      else if (has(tiled ? "hc_tiles_up_kernel" : "hc_up_mix_m8_in_place_kernel")) i = 2;
      else if (mode != Mode::Local &&
               has(mode == Mode::Relay ? "host_sum_rows_kernel" : "p2p_allreduce_oneshot_fp16_kernel"))
        i = 3;
      else {
        std::fprintf(stderr, "unexpected kernel %s\n", sym);
        fail("wrong graph route");
      }
      if (!rank.r && seen[i] == 0) {
        cudaFuncAttributes attr{};
        int resident = 0;
        cu(cudaFuncGetAttributes(&attr, p.func));
        cu(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, p.func, p.blockDim.x, 0));
        std::printf("MEASURED tiled=%d kernel=%s blocks=%u resident/SM=%d regs=%d shared=%zu\n",
                    tiled, sym, p.gridDim.x * p.gridDim.y, resident, attr.numRegs,
                    attr.sharedSizeBytes);
      }
      ++seen[i];
      if (mode == Mode::Local) {
        const auto prev = last[i];
        cu(cudaGraphAddKernelNode(&last[i], stages[i], prev ? &prev : nullptr, prev ? 1 : 0, &p));
      }
    }
    if (seen[0] != Sites || seen[1] != Sites || seen[2] != Sites ||
        seen[3] != (mode == Mode::Local ? 0 : Sites)) fail("kernel count");
    cu(cudaGraphInstantiate(&full, graph, 0));
    cu(cudaGraphDestroy(graph));
    if (mode == Mode::Local) {
      for (int i = 0; i < 3; ++i) {
        cu(cudaGraphInstantiate(&part[i], stages[i], 0));
        cu(cudaGraphDestroy(stages[i]));
      }
    }
    rank.sync();
  }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() {
    cu(cudaGraphExecDestroy(full));
    for (auto g : part) if (g) cu(cudaGraphExecDestroy(g));
  }

  double measure(Rank& rank, Stage stage, const Words& ref) const {
    const auto exec = stage == Stage::Whole ? full : part[static_cast<int>(stage) - 1];
    rank.poison();
    cu(cudaGraphLaunch(full, rank.stream));
    rank.sync();
    if (stage == Stage::Whole) {
      rank.poison();
    } else {
      // Keep each stage's inputs from the full run, erase what it writes.
      for (const auto& v : rank.a) {
        if (stage == Stage::Combine) {
          cu(cudaMemsetAsync(v.hyper, 0xff, M * K * 2, rank.stream));
          cu(cudaMemsetAsync(v.x, 0xff, M * K * 2, rank.stream));
        } else if (stage == Stage::Down) {
          cu(cudaMemsetAsync(v.lora, 0xff, M * L * 2, rank.stream));
          cu(cudaMemsetAsync(v.inj, 0xff, M * 4 * 2, rank.stream));
        } else {
          cu(cudaMemsetAsync(v.hidden, 0xff, M * H * 2, rank.stream));
        }
      }
      cu(cudaGraphLaunch(exec, rank.stream));
      rank.sync();
      rank.verify(ref);
    }
    // The helper may have slept during verification. Warm up in both arms.
    for (int i = 0; i < 4; ++i) cu(cudaGraphLaunch(exec, rank.stream));
    rank.sync();
    double start = now_us();
    for (int i = 0; i < Replays; ++i) cu(cudaGraphLaunch(exec, rank.stream));
    cu(cudaStreamSynchronize(rank.stream));
    us[rank.r] = (now_us() - start) / (Replays * Sites);
    together.arrive_and_wait();
    const double slow = *std::max_element(us.begin(), us.end());
    rank.verify(ref);
    return slow;
  }
};

void route(Rank& rank, Mode mode) {
  rank.sync();
  Q4_OK(onecat_comm_set_host_sum_routes(rank.comm, mode == Mode::Relay, false));
  if (onecat_comm_host_sum_active(rank.comm) != (mode == Mode::Relay) ||
      onecat_comm_host_sum_long_active(rank.comm)) fail("wrong host switches");
  rank.sync();
}

void trial(Rank& rank, Mode mode, const char* label, bool compare_sums = false) {
  // In the last pair both sides use tiles. Change only the short sum.
  const auto control = compare_sums ? Mode::Standard : mode;
  route(rank, control);
  rank.fill(0);
  Graph direct(rank, control, compare_sums);
  route(rank, mode);
  Graph tiles(rank, mode, true);
  const int probes = mode == Mode::Local ? 4 : 1;
  const char* kind[]{"mix", "combine", "down", "up"};
  std::array<double, Laps> before{}, after{};
  for (int probe = 0; probe < probes; ++probe) {
    for (int lap = 0; lap < Laps; ++lap) {
      rank.fill(lap);
      // Compare both graphs to the untraced direct kernels. Always use the
      // original exchange here so a defect shared by the relay graphs fails.
      if (mode == Mode::Relay) route(rank, Mode::Standard);
      rank.poison();
      rank.issue(mode == Mode::Local ? Mode::Local : Mode::Standard, false);
      const Words ref = rank.outputs();
      if (mode == Mode::Relay) route(rank, mode);
      if (!lap && !probe) {
        for (int i = 0; i < 20; ++i) {
          rank.poison();
          cu(cudaGraphLaunch(tiles.full, rank.stream));
          rank.verify(ref);
        }
      }
      for (bool tiled : {bool(lap & 1), !bool(lap & 1)}) {
        if (compare_sums) route(rank, tiled ? mode : control);
        (tiled ? after : before)[lap] =
            (tiled ? tiles : direct).measure(rank, static_cast<Stage>(probe), ref);
      }
      if (!rank.r)
        std::printf("MEASURED %s %s lap=%d n=%d %s=%.3f %s=%.3f us/site\n",
                    label, kind[probe], lap + 1, Replays * Sites,
                    compare_sums ? "original" : "direct", before[lap],
                    compare_sums ? "host" : "tiles", after[lap]);
    }
    if (!rank.r) {
      const auto [lo, hi] = std::minmax_element(before.begin(), before.end());
      int gains = 0;
      for (int i = 0; i < Laps; ++i) gains += before[i] - after[i] > *hi - *lo;
      std::printf("%s %s spread=%.3f gains=%d/%d %s\n", label, kind[probe], *hi - *lo,
                  gains, Laps, probe ? "diagnostic" : gains == Laps ? "GAIN" : "NOT SHOWN");
    }
  }
}

void timed(int r, const Words& data) {
  Rank rank(r, data);
  if (onecat_comm_route(rank.comm) != ONECAT_COMM_ROUTE_HOST) fail("host mapping required");
  Q4_OK(onecat_comm_set_copy_scatter(rank.comm, true));
  Q4_OK(onecat_comm_reserve_copy_path(rank.comm, 4096 * H * 2, rank.st));
  rank.safety();
  trial(rank, Mode::Local, "HC");
  trial(rank, Mode::Standard, "original_sum");
  trial(rank, Mode::Relay, "host_sum");
  trial(rank, Mode::Relay, "both_tiled", true);
  rank.sync();
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc != 1 && argc != 3) fail("use hc_tiles.fp16 --inputs|--check|--timed");
  const std::string_view mode(argc == 1 ? "--timed" : argv[2]);
  if (mode == "--inputs") {
    read(argv[1]);
    for (int rows : {-1, 0, 1, 7, 9, 16}) {
      OnecatHcMixInPlaceDesc d{};
      d.num_tokens = rows;
      if (onecat_hc_mix_m8_tiled(&d, nullptr) != ONECAT_ERR_INVALID_ARG ||
          !std::strstr(onecat_last_error(), "exactly eight rows")) fail("row guard");
    }
    std::puts("PASS rejected all six non-eight row descriptors before device access");
    return 0;
  }
  if (mode != "--check" && mode != "--timed") fail("unknown mode");
  const int ranks = mode == "--check" ? 1 : Ranks;
  int32_t n = 0;
  if (onecat_device_count(&n) != ONECAT_OK || n != ranks) {
    std::fprintf(stderr, "INCONCLUSIVE: need exactly %d visible cards\n", ranks);
    return 77;
  }
  const auto data = read(argc == 1 ? "hc_tiles.fp16" : argv[1]);
  for (int r = 0; r < ranks; ++r) Q4_OK(onecat_session_create(r, &sessions[r]));
  if (ranks == 1) {
    Rank rank(0, data);
    rank.safety();
  } else {
    Q4_OK(onecat_comm_create_local_p2p(sessions.data(), Ranks, comms.data()));
    std::array<std::thread, Ranks> workers;
    for (int r = 0; r < Ranks; ++r) workers[r] = std::thread(timed, r, std::cref(data));
    for (auto& t : workers) t.join();
    for (auto c : comms) onecat_comm_destroy(c);
  }
  for (int r = 0; r < ranks; ++r) onecat_session_destroy(sessions[r]);
  // Per rank: safety with/without injection, four trials with 20 repeats and
  // two arms x six laps, three stage probes each checked before and after timing.
  const size_t expected = Sites * (2 * Result - M * 4) +
      (ranks == 1 ? 0 : Sites * Result * (4 * (20 + 2 * Laps) + 3 * 4 * Laps));
  for (int r = 0; r < ranks; ++r) {
    if (count[r] != expected || nonzero[r] < expected / 2) fail("incomplete checks");
  }
  std::printf("PASS bytes %zu FP16 words, nonzero=%zu, zero mismatches\n",
              expected * ranks, std::accumulate(nonzero.begin(), nonzero.end(), size_t{}));
}

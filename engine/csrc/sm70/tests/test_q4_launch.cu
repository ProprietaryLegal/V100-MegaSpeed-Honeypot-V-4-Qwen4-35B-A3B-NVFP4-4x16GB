// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// No model or communication here. Price a dependent chain, then change
// one property at a time. No graph contains a timing event.
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int nodes = 75 + 14 + 343;  // short clock, four cards with NVLink
constexpr int laps = 5, repeats = 12, warm = 3, blocks = 80;
static_assert(nodes == 432 && nodes % 2 == 0);
using Word = unsigned;
using Time = unsigned long long;

[[noreturn]] void fail(const char* s) {
  std::fprintf(stderr, "FAILED %s\n", s);
  std::exit(1);
}
#define CU(x) do { cudaError_t rc = (x); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s line %d ", #x, __LINE__); fail(cudaGetErrorString(rc)); } } while (0)

__device__ __forceinline__ Time now() {
  Time t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

// Same per-block volatile read/modify/write in both halves of a joined pair.
// The untaken branch sets the register footprint without executing a fake
// workload. Use a real parameter and volatile loads/stores across the live range.
template<int Live, int Work = 1, int Barriers = 0>
__global__ void __maxnreg__(Live == 0 ? 32 : Live + 7) step(volatile Word* words, volatile Word* reserve) {
  if constexpr (Live > 0) {
    if (reserve != nullptr) {
      Word tmp[Live];
#pragma unroll
      for (int i = 0; i < Live; ++i) tmp[i] = reserve[i];
#pragma unroll
      for (int i = 0; i < Live; ++i) reserve[i] = tmp[i];
    }
  }
#pragma unroll
  for (int i = 0; i < Barriers; ++i) __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int i = 0; i < Work; ++i) words[blockIdx.x] = words[blockIdx.x] + 1u;
  }
}

__global__ void empty(volatile Word*, volatile Word*) {}

__global__ void stamped(volatile Word* words, Time* t) {
  const Time a = now();
  if (threadIdx.x == 0) {
    words[0] = words[0] + 1u;
    const Time b = now();
    t[0] = a;
    t[1] = b;
  }
}

// One active warp on each of 80 blocks. A different immediate on each
// copy prevents identical text folding. The rotation count is data-dependent.
constexpr int ops = 1409;
template<int Id>
__global__ void text_body(volatile Word* words, volatile Word*) {
  Word v = words[blockIdx.x];
  __syncwarp();
  const Word shift = (threadIdx.x + Id) & 31;
#pragma unroll
  for (int j = 0; j < ops; ++j) {
    asm volatile("shf.l.wrap.b32 %0, %0, %0, %1;" : "+r"(v) : "r"(shift));
  }
  if (threadIdx.x == 0) words[blockIdx.x] = v + 1u;
}

using Body = void (*)(volatile Word*, volatile Word*);
const Body texts[] = {text_body<1>, text_body<2>, text_body<3>, text_body<4>,
                      text_body<5>, text_body<6>, text_body<7>, text_body<8>};

struct Shape {
  const char* name;
  Body fn;
  int grid, threads, shared, regs;
  int work = 1;
  int copies = 0;
};

constexpr int hc = 69, router = 57, reduce = 45;
const Shape cases[] = {
    {"empty", empty, 1, 32, 0, 0, 0},
    {"one", step<0>, 1, 32, 0, 0},
    {"two", step<0, 2>, 1, 32, 0, 0, 2},
    {"grid", step<0>, 64, 512, 0, 0},
    {"smem", step<0>, 64, 512, 24916, 0},
    {"hc", step<hc>, 64, 512, 24916, 76},
    {"hc_join", step<hc, 2>, 64, 512, 24916, 76, 2},
    {"hc_sync", step<hc, 1, 1>, 64, 512, 24916, 76},
    {"hc_sync8", step<hc, 1, 8>, 64, 512, 24916, 76},
    {"router", step<router>, 80, 256, 4112, 64},
    {"reduce", step<reduce>, 64, 256, 5280, 52},
    {"gdn", step<router>, 80, 416, 15554, 64},
    {"hot", texts[0], 80, 32, 0, 0, 1, 1},
    {"rotate", texts[0], 80, 32, 0, 0, 1, 8},
};
constexpr int ncases = sizeof(cases) / sizeof(Shape);

Word expected(const Shape& s, int rounds) {
  if (!s.copies) return s.work ? rounds * nodes : 0;
  Word v = 0;
  for (int i = 0; i < rounds * nodes; ++i) {
    int shift = ((1 + i % s.copies) * ops) % 32;
    v = ((v << shift) | (v >> (32 - shift))) + 1u;
  }
  return v;
}

cudaGraphExec_t finish(cudaStream_t stream, size_t count) {
  cudaGraph_t g;
  CU(cudaStreamEndCapture(stream, &g));
  size_t n = 0, edges = 0;
  CU(cudaGraphGetNodes(g, nullptr, &n));
  CU(cudaGraphGetEdges(g, nullptr, nullptr, &edges));
  if (n != count || edges + 1 != n) fail("wrong graph length or dependencies");
  cudaGraphExec_t exec;
  CU(cudaGraphInstantiateWithFlags(&exec, g, 0));
  CU(cudaGraphDestroy(g));
  CU(cudaGraphUpload(exec, stream));
  CU(cudaStreamSynchronize(stream));
  return exec;
}

void check(Word* ptr, int grid, Word answer) {
  Word got[blocks];
  CU(cudaMemcpy(got, ptr, sizeof(got), cudaMemcpyDeviceToHost));
  for (int j = 0; j < blocks; ++j)
    if (got[j] != (j < grid ? answer : 0u)) fail("wrong volatile result");
}

double measure(cudaStream_t stream, Word* words, const Shape& s, int lap) {
  cudaFuncAttributes a{};
  CU(cudaFuncGetAttributes(&a, s.fn));
  if (!lap) std::printf("%s grid=%d threads=%d registers=%d target=%d smem=%d local=%zu\n",
      s.name, s.grid, s.threads, a.numRegs, s.regs, s.shared, a.localSizeBytes);
  if (a.localSizeBytes || (s.regs && s.regs != a.numRegs)) fail("probe resources");
  if (s.shared > 49152)
    CU(cudaFuncSetAttribute(s.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, s.shared));
  const int n = s.work == 2 ? nodes / 2 : nodes;
  CU(cudaMemsetAsync(words, 0, blocks * sizeof(Word), stream));
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  for (int i = 0; i < n; ++i) {
    Body body = s.copies ? texts[i % s.copies] : s.fn;
    body<<<s.grid, s.threads, s.shared, stream>>>(words, nullptr);
  }
  CU(cudaGetLastError());
  auto exec = finish(stream, n);
  cudaEvent_t a0, a1;
  CU(cudaEventCreate(&a0));
  CU(cudaEventCreate(&a1));
  for (int i = 0; i < warm; ++i) CU(cudaGraphLaunch(exec, stream));
  CU(cudaEventRecord(a0, stream));
  for (int i = 0; i < repeats; ++i) CU(cudaGraphLaunch(exec, stream));
  CU(cudaEventRecord(a1, stream));
  CU(cudaEventSynchronize(a1));
  float ms;
  CU(cudaEventElapsedTime(&ms, a0, a1));
  if (!std::isfinite(ms) || ms <= 0) fail("timer");
  check(words, s.grid, expected(s, warm + repeats));
  CU(cudaGraphExecDestroy(exec));
  CU(cudaEventDestroy(a0));
  CU(cudaEventDestroy(a1));
  const double us = 1000. * ms / repeats;
  std::printf("lap=%d case=%s nodes=%d graph_us=%.4f node_us=%.6f\n",
              lap, s.name, n, us, us / n);
  return us;
}

// The real INT8 kernel has 125 registers. Use its actual early return
// (q_start = {0,0}). Copy only the first captured node, never its reducer.
void inactive_attention() {
  OnecatSession sess;
  if (onecat_session_create(0, &sess) != ONECAT_OK) fail("session");
  auto stream = onecat_session_compute_stream(sess);
  auto cs = onecat::detail::unwrap_stream(stream);
  int* data;
  constexpr size_t bytes = 64 * 16 * 257 * sizeof(float);
  CU(cudaMalloc(&data, bytes + 65536));
  CU(cudaMemsetAsync(data, 0, bytes + 65536, cs));
  OnecatDcpPagedLseDesc d{};
  d.q = data + 8;
  d.k_cache = data + 16;
  d.v_cache = data + 24;
  d.block_table = d.seq_lens = d.query_start_loc = data;
  d.k_scales = d.v_scales = reinterpret_cast<float*>(data + 32);
  d.out_local = data + 64;
  d.lse_local = reinterpret_cast<float*>(data + 128);
  d.workspace = data + 16384;
  d.workspace_bytes = bytes;
  d.peer_stride_bytes = 16512;
  d.num_seqs = d.num_kv_heads = 1;
  d.num_tokens = d.max_q_len = 8;
  d.max_kv_len = 2048;
  d.max_blocks_per_seq = 128;
  d.dcp_size = 2;
  d.local_q_heads = 4;
  d.head_dim = 256;
  d.block_size = 16;
  d.softmax_scale = 1.f / 16;
  d.kv_codec = ONECAT_KV_INT8_PER_TOKEN_HEAD;
  d.is_causal = true;
  CU(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
  if (onecat_attn_dcp_paged_lse(sess, &d, stream) != ONECAT_OK) fail("dense capture");
  cudaGraph_t source, g;
  CU(cudaStreamEndCapture(cs, &source));
  size_t count = 0;
  CU(cudaGraphGetNodes(source, nullptr, &count));
  if (count != 2) fail("expected dense and reduce");
  cudaGraphNode_t root;
  count = 1;
  CU(cudaGraphGetRootNodes(source, &root, &count));
  cudaKernelNodeParams p{};
  CU(cudaGraphKernelNodeGetParams(root, &p));
  cudaFuncAttributes attr{};
  CU(cudaFuncGetAttributes(&attr, p.func));
  if (count != 1 || p.gridDim.z != 16 || p.blockDim.x != 256 ||
      p.sharedMemBytes != 55040 || attr.numRegs != 125 || attr.localSizeBytes)
    fail("wrong dense graph resources");
  CU(cudaGraphCreate(&g, 0));
  cudaGraphNode_t prev = nullptr;
  for (int i = 0; i < nodes; ++i) {
    cudaGraphNode_t curr;
    CU(cudaGraphAddKernelNode(&curr, g, i ? &prev : nullptr, i ? 1 : 0, &p));
    prev = curr;
  }
  cudaGraphExec_t exec;
  CU(cudaGraphInstantiateWithFlags(&exec, g, 0));
  CU(cudaGraphDestroy(g));
  CU(cudaGraphDestroy(source));
  cudaEvent_t a, b;
  CU(cudaEventCreate(&a));
  CU(cudaEventCreate(&b));
  for (int i = 0; i < warm; ++i) CU(cudaGraphLaunch(exec, cs));
  for (int lap = 0; lap < laps; ++lap) {
    CU(cudaEventRecord(a, cs));
    for (int i = 0; i < repeats; ++i) CU(cudaGraphLaunch(exec, cs));
    CU(cudaEventRecord(b, cs));
    CU(cudaEventSynchronize(b));
    float ms;
    CU(cudaEventElapsedTime(&ms, a, b));
    if (!std::isfinite(ms) || ms <= 0) fail("attention timer");
    std::printf("lap=%d case=dense_empty nodes=%d registers=%d smem=%u node_us=%.6f\n",
                lap, nodes, attr.numRegs, p.sharedMemBytes, 1000. * ms / repeats / nodes);
  }
  CU(cudaEventDestroy(a));
  CU(cudaEventDestroy(b));
  CU(cudaGraphExecDestroy(exec));
  CU(cudaFree(data));
  onecat_session_destroy(sess);
}

// Separate, intrusive chain. Gap includes the timestamp stores, kernel
// retirement and the next prologue. It cannot isolate the hardware scheduler.
void gaps(cudaStream_t stream, Word* words) {
  Time* stamps;
  CU(cudaMalloc(&stamps, 2 * nodes * sizeof(Time)));
  CU(cudaMemsetAsync(words, 0, blocks * sizeof(Word), stream));
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
  for (int i = 0; i < nodes; ++i)
    stamped<<<1, 32, 0, stream>>>(words, stamps + 2 * i);
  CU(cudaGetLastError());
  auto exec = finish(stream, nodes);
  bool resolved = true;
  std::vector<Time> sample(2 * nodes), edge, work;
  for (int i = 0; i < warm + laps; ++i) {
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaStreamSynchronize(stream));
    if (i < warm) continue;
    CU(cudaMemcpy(sample.data(), stamps, sample.size() * sizeof(Time), cudaMemcpyDeviceToHost));
    for (int j = 0; j < nodes; ++j) {
      if (sample[2*j+1] < sample[2*j] || (j && sample[2*j] < sample[2*j-1]))
        fail("unordered globaltimer");
      if (j && sample[2*j] == sample[2*j-1]) resolved = false;
      if (j) edge.push_back(sample[2*j] - sample[2*j-1]);
      work.push_back(sample[2*j+1] - sample[2*j]);
    }
  }
  check(words, 1, nodes * (warm + laps));
  std::sort(edge.begin(), edge.end());
  std::sort(work.begin(), work.end());
  if (!resolved) std::puts("INCONCLUSIVE gap below timer resolution");
  std::printf("stamped edges=%zu gap_ns_p10=%llu p50=%llu p90=%llu inside_ns_p50=%llu\n",
              edge.size(), edge[edge.size()/10], edge[edge.size()/2],
              edge[9*edge.size()/10], work[work.size()/2]);
  CU(cudaGraphExecDestroy(exec));
  CU(cudaFree(stamps));
}

void compare(const double (&times)[laps][ncases], int a, int b, int divisor) {
  double low = times[0][a], high = low, least = low - times[0][b], most = least;
  for (const auto& lap : times) {
    low = std::min(low, lap[a]);
    high = std::max(high, lap[a]);
    least = std::min(least, lap[a] - lap[b]);
    most = std::max(most, lap[a] - lap[b]);
  }
  const double spread = high - low;
  std::printf("%s minus %s us/unit=%.6f..%.6f control_span=%.6f %s\n",
              cases[a].name, cases[b].name, least/divisor, most/divisor, spread/divisor,
              least > spread ? "POSITIVE" : most < -spread ? "NEGATIVE" : "INCONCLUSIVE");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) return 77;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc != 2 || std::strcmp(argv[1], "--launch")) fail("use --launch");
  int n;
  CU(cudaGetDeviceCount(&n));
  cudaDeviceProp prop{};
  CU(cudaGetDeviceProperties(&prop, 0));
  if (n != 1 || prop.major != 7 || prop.minor || prop.multiProcessorCount != blocks)
    fail("one visible 80-SM V100 required");
  cudaStream_t stream;
  CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Word* words;
  CU(cudaMalloc(&words, blocks * sizeof(Word)));
  double times[laps][ncases]{};
  std::printf("%d laps %d warm + %d measured graphs per case\n", laps, warm, repeats);
  for (int lap = 0; lap < laps; ++lap) {
    for (int j = 0; j < ncases; ++j) {
      const int i = lap % 2 ? ncases - 1 - j : j;
      times[lap][i] = measure(stream, words, cases[i], lap);
    }
  }
  compare(times, 1, 2, nodes / 2);
  compare(times, 5, 6, nodes / 2);
  compare(times, 3, 1, nodes);
  compare(times, 4, 3, nodes);
  compare(times, 5, 4, nodes);
  compare(times, 7, 5, nodes);
  compare(times, 8, 5, nodes * 8);
  compare(times, 13, 12, nodes);
  gaps(stream, words);
  CU(cudaFree(words));
  CU(cudaStreamDestroy(stream));
  inactive_attention();
  std::puts("LAUNCH PASS");
}

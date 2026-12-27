// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Proprietary Legal Intelligence LLC
// hold16: makes a 32 GB V100 behave like a 16 GB one for any program that uses libcudart.so.12 (LD_PRELOAD), without changing the program.
// scripts/build.sh builds it; HOLD_MIB=16144 scripts/start.sh loads it. Our measurements ran with it, because our cards have 32 GB.
//
// HOLD16_MIB      what cudaMemGetInfo reports as the card's total, and the line no cudaMalloc may cross. Default 16144: the total that the
//                 driver gave for a real Tesla V100-SXM2-16GB (16,928,342,016 bytes, 1CatRT issue 1903).
// HOLD16_REPORT   file: every 50 ms the real use of each card is read; the highest value a card and every refused request are written there.
// HOLD16_DESCRIBE describe N cards that are not there (for `onecat plan` on a machine without a V100): "4 nvlink" or "2 pcie".
//                 Free memory is then 15,833 MiB, as on the idle node of issue 1903. Nothing can be allocated in this mode.
//
// Use is always the driver's own figure (total - free), so context, code and recorded graphs count too. Those cannot be refused here: the
// 50 ms reading catches them, and the report ends with OVER if a card ever held more than the line.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>

namespace {
constexpr size_t kMiB = 1024 * 1024;
constexpr int kMax = 16;
size_t line_bytes() {
  static const size_t v = [] { const char* s = getenv("HOLD16_MIB"); return (s ? strtoull(s, nullptr, 10) : 16144ull) * kMiB; }();
  return v;
}
struct Described { int n = 0; bool nvlink = false; };
const Described& described() {
  static const Described d = [] {
    Described r; const char* s = getenv("HOLD16_DESCRIBE"); char w[16] = {};
    if (s && sscanf(s, "%d %15s", &r.n, w) == 2 && r.n > 0 && r.n <= kMax && (!strcmp(w, "nvlink") || !strcmp(w, "pcie"))) r.nvlink = w[0] == 'n';
    else if (s) { fprintf(stderr, "hold16: HOLD16_DESCRIBE is \"N nvlink\" or \"N pcie\", not \"%s\"\n", s); _exit(2); }
    return r;
  }();
  return d;
}
template <class F> F real(const char* name) {
  // 1Cat opens its library, and CUDA's with it, while it runs (dlopen, local): RTLD_NEXT does not see that one. So CUDA's library is asked by
  // its name, and only the copy the program itself has loaded.
  void* lib = dlopen("libcudart.so.12", RTLD_NOW | RTLD_NOLOAD);
  F f = lib ? reinterpret_cast<F>(dlsym(lib, name)) : nullptr;
  if (!f) { fprintf(stderr, "hold16: %s not found in the libcudart.so.12 of this program\n", name); _exit(2); }
  return f;
}
std::mutex g_mu, g_alloc[kMax];
std::atomic<size_t> g_peak[kMax];
bool g_seen[kMax];
thread_local int t_dev = 0;

void write_report(const char* extra) {
  const char* path = getenv("HOLD16_REPORT"); if (!path) return;
  std::lock_guard<std::mutex> l(g_mu);
  if (FILE* f = fopen(path, "a")) {
    char ts[32]; time_t t = time(nullptr); strftime(ts, sizeof ts, "%FT%TZ", gmtime(&t));
    fprintf(f, "%s pid %d line %zu MiB peak", ts, getpid(), line_bytes() / kMiB);
    bool over = false;
    for (int i = 0; i < kMax; i++) if (g_seen[i]) { fprintf(f, " %d:%zu", i, g_peak[i].load() / kMiB); over |= g_peak[i] > line_bytes(); }
    fprintf(f, " %s%s%s\n", over ? "OVER" : "within", *extra ? " " : "", extra); fclose(f);
  }
}
void note(int dev, size_t used) {
  if (dev < 0 || dev >= kMax) return;
  g_seen[dev] = true; size_t p = g_peak[dev]; while (used > p && !g_peak[dev].compare_exchange_weak(p, used)) {}
}
cudaError_t info(size_t* used, int* dev) {
  static auto mi = real<cudaError_t (*)(size_t*, size_t*)>("cudaMemGetInfo"); static auto gd = real<cudaError_t (*)(int*)>("cudaGetDevice");
  size_t f = 0, t = 0; cudaError_t e = gd(dev); if (e == cudaSuccess) e = mi(&f, &t);
  if (e == cudaSuccess) { *used = t - f; note(*dev, *used); }
  return e;
}
// One thread reads every card that has been used; it never creates a context on a card the program did not touch.
// It has to be gone before CUDA's library ends itself: a call into it then breaks its lists ("double free") or stands still for ever, and the server
// with it. exit() runs the last registered end first, and CUDA has registered its own when the first call has come back, so
// start_watch(), which comes behind such a call, registers after it and runs before it.
std::atomic<bool> g_stop{false};
std::thread* g_watch = nullptr;
void end_watch() { g_stop = true; if (g_watch->joinable()) g_watch->join(); }
void watch() {
  auto sd = real<cudaError_t (*)(int)>("cudaSetDevice"); size_t last[kMax] = {}; int quiet = 0;
  while (!g_stop) {
    usleep(50000); if (g_stop) return; bool grew = false;
    for (int i = 0; i < kMax; i++) if (g_seen[i]) { size_t u; int d; if (sd(i) == cudaSuccess) info(&u, &d); if (g_peak[i] > last[i]) { last[i] = g_peak[i]; grew = true; } }
    quiet = grew ? 0 : quiet + 1; if (quiet == 20) write_report("");
  }
}
void start_watch() { static std::once_flag o; std::call_once(o, [] { if (getenv("HOLD16_REPORT")) { g_watch = new std::thread(watch); atexit(end_watch); } }); }
}  // namespace

extern "C" {
cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
  if (described().n) { *total_b = line_bytes(); *free_b = 15833 * kMiB; return cudaSuccess; }
  size_t used = 0; int d = 0; cudaError_t e = info(&used, &d); if (e != cudaSuccess) return e;
  start_watch(); *total_b = line_bytes(); *free_b = used < line_bytes() ? line_bytes() - used : 0; return cudaSuccess;
}
cudaError_t cudaMalloc(void** p, size_t n) {
  if (described().n) return cudaErrorMemoryAllocation;
  static auto f = real<cudaError_t (*)(void**, size_t)>("cudaMalloc");
  size_t used = 0; int d = 0; cudaError_t e = info(&used, &d); if (e != cudaSuccess) return e;
  start_watch(); std::lock_guard<std::mutex> l(g_alloc[d % kMax]);
  if ((e = info(&used, &d)) != cudaSuccess) return e;
  if (used + n > line_bytes()) { char m[160]; snprintf(m, sizeof m, "REFUSED %zu MiB on card %d, which holds %zu MiB", n / kMiB, d, used / kMiB); write_report(m); return cudaErrorMemoryAllocation; }
  e = f(p, n); if (e == cudaSuccess) info(&used, &d); return e;
}
cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp* prop, int dev) {
  if (described().n) {
    if (dev < 0 || dev >= described().n) return cudaErrorInvalidDevice;
    memset(prop, 0, sizeof *prop); strcpy(prop->name, "Tesla V100-SXM2-16GB"); prop->major = 7; prop->multiProcessorCount = 80; prop->totalGlobalMem = line_bytes(); return cudaSuccess;
  }
  static auto f = real<cudaError_t (*)(cudaDeviceProp*, int)>("cudaGetDeviceProperties_v2");
  cudaError_t e = f(prop, dev); if (e == cudaSuccess) prop->totalGlobalMem = line_bytes(); return e;
}
cudaError_t cudaGetDeviceCount(int* n) {
  if (described().n) { *n = described().n; return cudaSuccess; }
  static auto f = real<cudaError_t (*)(int*)>("cudaGetDeviceCount"); return f(n);
}
cudaError_t cudaGetDevice(int* d) {
  if (described().n) { *d = t_dev; return cudaSuccess; }
  static auto f = real<cudaError_t (*)(int*)>("cudaGetDevice"); return f(d);
}
cudaError_t cudaSetDevice(int d) {
  if (described().n) { t_dev = d; return cudaSuccess; }
  static auto f = real<cudaError_t (*)(int)>("cudaSetDevice"); return f(d);
}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int dev) {
  if (described().n) {
    switch (a) { case cudaDevAttrClockRate: *v = 1530000; return cudaSuccess; case cudaDevAttrMemoryClockRate: *v = 877000; return cudaSuccess;
      default: fprintf(stderr, "hold16: attribute %d is not described\n", (int)a); return cudaErrorInvalidValue; }
  }
  static auto f = real<cudaError_t (*)(int*, cudaDeviceAttr, int)>("cudaDeviceGetAttribute"); return f(v, a, dev);
}
cudaError_t cudaDeviceCanAccessPeer(int* v, int dev, int peer) {
  if (described().n) { *v = dev != peer; return cudaSuccess; }
  static auto f = real<cudaError_t (*)(int*, int, int)>("cudaDeviceCanAccessPeer"); return f(v, dev, peer);
}
cudaError_t cudaDeviceGetP2PAttribute(int* v, cudaDeviceP2PAttr a, int src, int dst) {
  if (described().n) { *v = described().nvlink; return cudaSuccess; }
  static auto f = real<cudaError_t (*)(int*, cudaDeviceP2PAttr, int, int)>("cudaDeviceGetP2PAttribute"); return f(v, a, src, dst);
}
}
__attribute__((destructor)) static void last_words() { if (!described().n) write_report("END"); }

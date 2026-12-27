// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "runtime/internal.hpp"

#include <cuda.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace onecat::detail {

// Driver handles also identify kernels launched by a library using a different
// CUDA runtime. Ask this runtime for the versioned entries, without linking
// libcuda or loading a profiler into the process.
struct GraphNames {
#if CUDART_VERSION >= 12080
  decltype(&cuGraphKernelNodeGetParams) params = nullptr;
  decltype(&cuFuncGetName) function = nullptr;
  decltype(&cuKernelGetName) kernel = nullptr;

  template <typename Fn>
  OnecatStatus resolve(const char* name, Fn& target) {
    void* entry = nullptr;
    ONECAT_CUDA_CHECK(cudaGetDriverEntryPointByVersion(
        name, &entry, 12080, cudaEnableDefault));
    if (!entry) {
      set_last_error("graph clock: missing CUDA 12.8 entry %s", name);
      return ONECAT_ERR_UNSUPPORTED;
    }
    target = reinterpret_cast<Fn>(entry);
    return ONECAT_OK;
  }
#endif

  OnecatStatus name(cudaGraphNode_t node, std::string& out) {
    cudaGraphNodeType type;
    ONECAT_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemcpy || type == cudaGraphNodeTypeMemset ||
        type == cudaGraphNodeTypeEmpty) {
      out = type == cudaGraphNodeTypeMemcpy ? "memcpy"
            : type == cudaGraphNodeTypeMemset ? "memset" : "empty";
      return ONECAT_OK;
    }
#if CUDART_VERSION >= 12080
    if (type == cudaGraphNodeTypeKernel) {
      if (!params) {
        auto s = resolve("cuGraphKernelNodeGetParams", params);
        if (s != ONECAT_OK) return s;
        s = resolve("cuFuncGetName", function);
        if (s != ONECAT_OK) return s;
        s = resolve("cuKernelGetName", kernel);
        if (s != ONECAT_OK) return s;
      }
      CUDA_KERNEL_NODE_PARAMS p{};
      const char* symbol = nullptr;
      CUresult r = params(node, &p);
      if (r == CUDA_SUCCESS) {
        r = p.func ? function(&symbol, p.func) : kernel(&symbol, p.kern);
      }
      if (r != CUDA_SUCCESS || !symbol) {
        set_last_error("graph clock: kernel name unavailable (%d)", int(r));
        return ONECAT_ERR_CUDA;
      }
      out = symbol;
      return ONECAT_OK;
    }
#endif
    set_last_error("graph clock: unsupported graph node %d or CUDA before 12.8",
                   int(type));
    return ONECAT_ERR_UNSUPPORTED;
  }
};

// Called with the cache lock and its device selected. The plain executable
// has already been instantiated. Only the temporary graph is edited.
struct TimedGraph {
  cudaGraphExec_t exec = nullptr;
  std::vector<cudaEvent_t> marks;
  std::vector<std::string> names;
  bool pending = false;
  // All caches on this rank share one device budget, including BOTH
  // resident tail graphs. Each node and each event-only endpoint has
  // one slot, as do the two frames of 13 outer events.
  inline static std::mutex slots_mu;
  inline static std::unordered_map<int, size_t> slots;
  int device = -1;
  size_t claimed = 0;

  ~TimedGraph() {
    if (exec) (void)cudaGraphExecDestroy(exec);
    for (auto e : marks) {
      if (e) (void)cudaEventDestroy(e);
    }
    if (claimed) {
      std::lock_guard<std::mutex> guard(slots_mu);
      slots[device] -= claimed;
    }
  }

  OnecatStatus build(cudaGraph_t graph, int device_id, size_t budget = 1024) {
    size_t n = 0, roots = 0;
    ONECAT_CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &n));
    ONECAT_CUDA_CHECK(cudaGraphGetRootNodes(graph, nullptr, &roots));
    if (roots != 1 || n == 0) {
      set_last_error("graph clock: need one chain, found %zu roots, %zu nodes",
                     roots, n);
      return ONECAT_ERR_UNSUPPORTED;
    }
    {
      std::lock_guard<std::mutex> guard(slots_mu);
      auto& used = slots[device_id];
      if (used + n + 1 + 26 > budget) {
        set_last_error("graph clock: %zu resident, %zu new, 26 outer exceeds %zu slots",
                       used, n + 1, budget);
        return ONECAT_ERR_OOM;
      }
      device = device_id;
      claimed = n + 1;
      used += claimed;
    }
    // Follow dependencies. The order returned by cudaGraphGetNodes is unspecified.
    std::vector<cudaGraphNode_t> chain(n);
    ONECAT_CUDA_CHECK(cudaGraphGetRootNodes(graph, chain.data(), &roots));
    GraphNames symbols;
    names.resize(n);
    for (size_t i = 0; i < n; ++i) {
      auto status = symbols.name(chain[i], names[i]);
      if (status != ONECAT_OK) return status;
      size_t count = 0;
      ONECAT_CUDA_CHECK(cudaGraphNodeGetDependentNodes(chain[i], nullptr, &count));
      if (count != size_t(i + 1 < n)) {
        set_last_error("graph clock: refusing fork or join at node %zu of %zu", i, n);
        return ONECAT_ERR_UNSUPPORTED;
      }
      if (count) {
        ONECAT_CUDA_CHECK(cudaGraphNodeGetDependentNodes(
            chain[i], &chain[i + 1], &count));
      }
    }
    marks.resize(n + 1, nullptr);
    for (size_t i = 0; i <= n; ++i) {
      ONECAT_CUDA_CHECK(cudaEventCreate(&marks[i]));
      cudaGraphNode_t mark = nullptr;
      if (i && i < n) {
        ONECAT_CUDA_CHECK(cudaGraphRemoveDependencies(
            graph, &chain[i - 1], &chain[i], 1));
      }
      ONECAT_CUDA_CHECK(cudaGraphAddEventRecordNode(
          &mark, graph, i ? &chain[i - 1] : nullptr, i ? 1 : 0, marks[i]));
      if (i < n) {
        ONECAT_CUDA_CHECK(cudaGraphAddDependencies(graph, &mark, &chain[i], 1));
      }
    }
    ONECAT_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    return ONECAT_OK;
  }

  OnecatStatus read(float* times, const char** labels, size_t capacity, size_t* n) {
    if (!pending || !times || !n || capacity < names.size()) {
      set_last_error("graph clock: no fresh replay or short output (%zu of %zu)",
                     capacity, names.size());
      return ONECAT_ERR_INVALID_ARG;
    }
    // The caller has already crossed a downstream fence. Never wait here.
    ONECAT_CUDA_CHECK(cudaEventQuery(marks.back()));
    for (size_t i = 0; i < names.size(); ++i) {
      float ms;
      ONECAT_CUDA_CHECK(cudaEventElapsedTime(&ms, marks[i], marks[i + 1]));
      times[i] = ms * 1000.f;
      if (labels) labels[i] = names[i].c_str();
    }
    *n = names.size();
    pending = false;
    return ONECAT_OK;
  }
};

}  // namespace onecat::detail

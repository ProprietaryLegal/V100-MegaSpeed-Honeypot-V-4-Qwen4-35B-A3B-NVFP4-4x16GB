// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "kernels/common/core_common.cuh"
#include "kernels/attention/qsa_page_order.cuh"
#include "onecat/ops_attention_qsa_order.h"

namespace {
using onecat::qsa_order::kPages;

__global__ void qsa_order_pages_kernel(int32_t* pages) {
  __shared__ int32_t original[kPages];
  const int i = threadIdx.x;
  int32_t* row = pages + static_cast<int64_t>(blockIdx.x) * kPages;
  if (i < kPages) original[i] = row[i];
  __syncthreads();
  if (i < kPages) {
    row[onecat::qsa_order::destination(original, i)] = original[i];
  }
}
}  // namespace

extern "C" OnecatStatus onecat_qsa_order_pages(
    int32_t* pages, int32_t num_rows, int32_t width, OnecatStream stream) {
  constexpr const char* tag = "onecat_qsa_order_pages";
  if (!pages || num_rows <= 0 || width != kPages) {
    onecat::detail::set_last_error("onecat_qsa_order_pages: expected [rows,129]");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  if (guard.err != cudaSuccess) return onecat::detail::check_cuda(guard.err, tag);
  qsa_order_pages_kernel<<<num_rows, 160, 0, onecat::detail::unwrap_stream(stream)>>>(pages);
  return onecat::detail::check_cuda(cudaGetLastError(), tag);
}

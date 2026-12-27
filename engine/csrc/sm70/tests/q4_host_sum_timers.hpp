// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "q4_times.hpp"
#include <cuda_runtime_api.h>

namespace onecat::comm {
OnecatStatus host_sum_bulk_timed(OnecatComm, const void*, void*, size_t, OnecatStream,
                                 host_sum::timing::BulkLog<cudaEvent_t>&);
}

namespace onecat::comm::host_sum::timing {
void rows(OnecatComm, const void*, void*, OnecatStream, DeviceLog*);
Bracket calibrate(OnecatStream);
cudaStream_t stream(OnecatStream);

inline void checked(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "FAIL split CUDA: %s\n", cudaGetErrorString(e));
    std::_Exit(1);
  }
}
}  // namespace onecat::comm::host_sum::timing

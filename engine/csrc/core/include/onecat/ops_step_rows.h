// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "onecat/ops_attention.h"
#ifdef __cplusplus
extern "C" {
#endif

// Three independent tables in order (KV, group starts, Q/K), eight rows
// apiece. The fourth block refreshes the DCP2 map on every graph replay.
OnecatStatus onecat_rope_fill_step_dcp(const OnecatRopeStepRowsDesc rows[3],
                                      const OnecatDcpSlotMapDesc* slots,
                                      OnecatStream stream);
#ifdef __cplusplus
}
#endif

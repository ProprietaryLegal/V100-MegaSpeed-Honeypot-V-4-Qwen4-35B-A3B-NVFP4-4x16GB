// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "onecat/ops_attention.h"

#ifdef __cplusplus
extern "C" {
#endif

// Explicit short DCP verification path. Same descriptor and output contract.
OnecatStatus onecat_attn_dcp_paged_lse_tiles(OnecatSession sess,
                                             const OnecatDcpPagedLseDesc* desc,
                                             OnecatStream stream);
#ifdef __cplusplus
}
#endif

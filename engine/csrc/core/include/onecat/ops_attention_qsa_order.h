// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#ifndef ONECAT_OPS_ATTENTION_QSA_ORDER_H
#define ONECAT_OPS_ATTENTION_QSA_ORDER_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// In-place ascending logical page order for [num_rows, 129] INT32
// selections with negative padding at the end.
OnecatStatus onecat_qsa_order_pages(int32_t* pages, int32_t num_rows,
                                    int32_t width, OnecatStream stream);

#ifdef __cplusplus
}
#endif
#endif

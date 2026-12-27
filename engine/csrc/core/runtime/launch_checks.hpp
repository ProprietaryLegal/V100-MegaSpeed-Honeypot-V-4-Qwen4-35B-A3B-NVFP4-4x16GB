// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once
#include "onecat/ops.h"

// Internal C++ entry points for processor checks against the linked library.
// Each invokes the actual dispatch through its argument checks, then stops
// before resolving a device, a peer handle or issuing any CUDA call. The
// ordinary entry instantiates the same code with the stop compiled out.
namespace onecat::preflight {
OnecatStatus pack_int8(const void* const* srcs, const int32_t* n_list, int32_t num_srcs,
    void* dst_codes, void* dst_scales_f16, int32_t k);
OnecatStatus int8(const OnecatGemmInt8Qpn8Desc* desc);
OnecatStatus hc(const OnecatHc1HopDesc* desc);
OnecatStatus hc_pack_m8_weights(const void* w_down, const void* w_inj, void* dst_down_packed, const void* w_up, void* dst_up_packed);
OnecatStatus hc_down_silu_inj_m8_packed( const void* x_normed, const void* w_down_packed, void* out_lora, void* out_inj, int32_t num_tokens, bool has_inj);
OnecatStatus hc_up_mix_m8_packed(const void* lora, const void* w_up_packed, const void* x_normed, void* out_hidden, int32_t num_tokens);
OnecatStatus hc_combine_rms_norm_fp16(const OnecatHcCombineDesc* desc);
OnecatStatus pack_hc(const OnecatHcPack1HopDesc* desc);
OnecatStatus pack_router(const void* src_rw, void* dst_rw, const void* src_sw,
    void* dst_sw);
OnecatStatus router(const OnecatMoeRouterPlanDesc* desc);
OnecatStatus pack_moe(const OnecatMoeNvfp4PrepackDesc* d);
OnecatStatus w13(const OnecatMoeSkinnyNvfp4W13Desc* d);
OnecatStatus w2_solo(const OnecatMoeSkinnyNvfp4W2Desc* d);
OnecatStatus w2(const OnecatMoeSkinnyNvfp4W2Desc* d);
OnecatStatus verify(const OnecatGdnVerify3In1Desc* desc);
OnecatStatus slots(const OnecatDcpSlotMapDesc* desc);
OnecatStatus combine(const OnecatDcpLseCombineDesc* desc);
OnecatStatus dense(const OnecatDcpPagedLseDesc* desc);
OnecatStatus tiles(const OnecatDcpPagedLseDesc* d);
OnecatStatus prep(const OnecatQsaFusedPrepDesc* desc, OnecatKvCodec kv_codec,
    float* k_scales, float* v_scales);
OnecatStatus rope(const OnecatRopeStepRowsDesc* desc);
OnecatStatus joined(const OnecatRopeStepRowsDesc rows[3], const OnecatDcpSlotMapDesc* slots);
}  // namespace onecat::preflight

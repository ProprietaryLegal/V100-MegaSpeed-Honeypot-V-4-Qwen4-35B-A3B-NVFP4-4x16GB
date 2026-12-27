// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;

#[test]
fn qwen4_skinny_single_pass_moe_blocks_prefill_and_prefill_lane() {
    // Main Path decode/verify (`allow_global_bss == true`, `max_q_len <= 8`) keeps full 1..=512.
    assert!(!qwen4_allow_skinny_single_pass_moe(true, 0, 1));
    for q in [1, 4, 8] {
        for m in [1, 4, 8, 9, 16, 17, 32, 64, 128, 256, 512] {
            assert!(
                qwen4_allow_skinny_single_pass_moe(true, m, q),
                "Main Path decode/verify must allow skinny single-pass MoE at m={m}, q={q}"
            );
        }
        assert!(!qwen4_allow_skinny_single_pass_moe(true, 513, q));
    }

    // Prefill chunks (`max_q_len > 8`) on Main Path MUST use prefill MoE so 16/112/512
    // match 1024/2032/4096 bit-identically (RSI-0092).
    for q in [9, 16, 112, 512] {
        for m in [16, 64, 112, 256, 512] {
            assert!(
                !qwen4_allow_skinny_single_pass_moe(true, m, q),
                "Prefill must skip skinny single-pass MoE at m={m}, q={q}"
            );
        }
    }

    // Concurrent Prefill Lane (`allow_global_bss == false`) MUST always use zero-BSS prefill MoE.
    for q in [1, 8, 16, 512] {
        for m in [0, 1, 8, 16, 17, 64, 256, 512, 513] {
            assert!(
                !qwen4_allow_skinny_single_pass_moe(false, m, q),
                "Prefill Lane must skip skinny single-pass MoE at m={m}, q={q}"
            );
        }
    }
}

#[test]
fn qwen4_qpn8_ctx_gemm_blocks_prefill_and_prefill_lane() {
    // Main Path decode/verify MTP_SYNC (`max_q_len <= 8`, `m <= 512`) keeps QPN8 fast path.
    for q in [1, 6, 8] {
        for m in [1, 8, 16, 32, 64, 128, 256, 512] {
            assert!(qwen4_allow_qpn8_ctx_gemm(true, m, q));
        }
        assert!(!qwen4_allow_qpn8_ctx_gemm(true, 0, q));
        assert!(!qwen4_allow_qpn8_ctx_gemm(true, 513, q));
    }
    // Multi-token prefill chunks (`max_q_len > 8`) and Prefill Lane (`allow_global_bss == false`)
    // MUST use FP16 context KV so 512-token and 1024-token chunks match bit-identically.
    for q in [9, 16, 112, 512, 1024] {
        for m in [16, 64, 112, 256, 512] {
            assert!(!qwen4_allow_qpn8_ctx_gemm(true, m, q));
        }
    }
    for q in [1, 8, 512] {
        for m in [1, 8, 16, 64, 65, 128, 256, 512] {
            assert!(!qwen4_allow_qpn8_ctx_gemm(false, m, q));
        }
    }
}

#[test]
fn qwen4_hc_1hop_tp4_blocks_multi_token_prefill() {
    for q in [1, 2, 4, 6, 8] {
        assert!(qwen4_allow_hc_1hop_tp4(q));
    }
    for q in [9, 16, 112, 512, 1024, 4096] {
        assert!(!qwen4_allow_hc_1hop_tp4(q));
    }
}

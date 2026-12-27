// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The packed copies of the LM head beside its FP16 weights: which ones a rank reads, and their
//! bytes. The loader, the KV budget and the plan ask here, so they cannot disagree.

/// `true` when the INT4 copy answers every full-vocabulary top-K of a DFlash2 candidate selector.
#[inline]
pub fn int4_head_serves_selector(vocab_local: usize, hidden_size: usize) -> bool {
    hidden_size >= 1024
        && hidden_size.is_multiple_of(128)
        && vocab_local.is_multiple_of(32)
        && vocab_local >= 10_240
}

/// `true` when some path of Qwen4 reads the INT8 copy of the head.
///
/// With a DFlash2 selector none does: drafts take the INT4 copy ([`int4_head_serves_selector`]),
/// greedy verify takes it up to 64 rows and FP16 above, sampled rounds, plain chats, pictures and
/// n-gram drafts project FP16, and a pack with DFlash2 loads no built-in MTP head. A drafter
/// without a selector reads INT8 from 17 rows on, and built-in MTP samples from it.
#[inline]
pub fn qwen4_reads_int8_head(
    has_dflash2_selector: bool,
    vocab_local: usize,
    hidden_size: usize,
) -> bool {
    !(has_dflash2_selector && int4_head_serves_selector(vocab_local, hidden_size))
}

/// Bytes of the INT8 copy: one byte a weight and one FP16 scale for 128 of them.
#[inline]
pub fn int8_head_bytes(vocab_local: usize, hidden_size: usize) -> usize {
    vocab_local * (hidden_size + hidden_size / 128 * 2)
}

/// Allow for both draft head packs until the selector proves the INT8 copy unused.
pub(crate) fn draft_head_budget(vocab: usize, hidden: usize, selector: bool) -> u64 {
    let copies = if hidden == 2560 {
        (vocab * hidden * 3) / 2
    } else {
        vocab * hidden * 2
    };
    let unread = if qwen4_reads_int8_head(selector, vocab, hidden) {
        0
    } else {
        int8_head_bytes(vocab, hidden)
    };
    copies.saturating_sub(unread) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_head_is_left_out_only_where_the_int4_copy_answers() {
        // Qwen4-35B-A3B with the published drafter, on four, two and one card.
        for vocab_local in [62_080, 124_160, 248_320] {
            assert!(!qwen4_reads_int8_head(true, vocab_local, 2048));
        }
        // No selector (argmax of 17 rows and more), or built-in MTP (sampled drafts).
        assert!(qwen4_reads_int8_head(false, 62_080, 2048));
        // Shapes the INT4 top-K refuses.
        assert!(qwen4_reads_int8_head(true, 62_090, 2048));
        assert!(qwen4_reads_int8_head(true, 8_192, 2048));
        assert!(qwen4_reads_int8_head(true, 62_080, 2112));
        assert!(qwen4_reads_int8_head(true, 62_080, 896));
        // 62,080 x 2,048 B + 62,080 x 16 scales x 2 B.
        assert_eq!(int8_head_bytes(62_080, 2048), 127_139_840 + 1_986_560);
    }
}

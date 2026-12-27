// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! `ONECAT_Q4_STEP_ROPE=1`: Qwen4 without its rotary tables over the whole context. Each pass
//! computes the rows of its own tokens instead, with the same bits. The planner and the runner
//! read the switch and the sizes here, so they agree.

use std::sync::OnceLock;

use anyhow::Result;

use crate::capacity::dflash2_rope_table_bytes;
use crate::switches::parse_switch;

const ROW_ID_BYTES: usize = std::mem::size_of::<i32>();
const FP32_BYTES: usize = std::mem::size_of::<f32>();

const SWITCH: &str = "ONECAT_Q4_STEP_ROPE";

/// Whether `ONECAT_Q4_STEP_ROPE` is on: `1` is on, `0` or unset off, anything else an error. The
/// environment is read once. A plan for Qwen4 and the runner ask here first.
pub fn step_rope_switch() -> Result<bool> {
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    let value = VALUE.get_or_init(|| std::env::var_os(SWITCH).map(|v| v.to_string_lossy().into()));
    parse_switch(SWITCH, value.as_deref())
}

/// The same inside a plan that has already asked [`step_rope_switch`]. Panics on a bad value.
pub(crate) fn step_rope_switched_on() -> bool {
    step_rope_switch().expect("a Qwen4 plan checks its switches before it sizes anything")
}

/// Rows of the target model for passes of up to `max_tokens`: index queries, index keys (three
/// positions back), and Q/K, which take three rows a token (time, height, width) in a picture.
pub const fn target_step_rope_rows(max_tokens: usize, has_vision: bool) -> usize {
    max_tokens * if has_vision { 5 } else { 3 }
}

/// Rows of the DFlash2 drafter as `(context write, draft forward)`.
pub const fn dflash2_step_rope_rows(max_tokens: usize, draft_tokens: usize) -> (usize, usize) {
    let cap = if max_tokens < 1024 { max_tokens } else { 1024 };
    let ctx = if cap > draft_tokens {
        cap
    } else {
        draft_tokens
    };
    (ctx, draft_tokens)
}

/// Bytes of `rows` rotary rows and their row numbers.
pub const fn step_rope_bytes(rows: usize, rotary_dim: usize) -> usize {
    rows * (rotary_dim * FP32_BYTES + ROW_ID_BYTES)
}

/// Bytes of the separate prompt lane's own rows, for chunks of up to `max_tokens`: the target's (the
/// lane takes no pictures) and the context write of a DFlash2 drafter.
pub const fn lane_step_rope_bytes(
    step_rope: bool,
    max_tokens: usize,
    rotary_dim: usize,
    df_head_dim: usize,
) -> usize {
    if !step_rope {
        return 0;
    }
    let (ctx_rows, _) = dflash2_step_rope_rows(max_tokens, 0);
    step_rope_bytes(target_step_rope_rows(max_tokens, false), rotary_dim)
        + step_rope_bytes(ctx_rows, df_head_dim)
}

/// What the rotary values of one Qwen4 rank depend on.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4RopeSizes {
    pub rotary_dim: usize,
    /// Head width of the DFlash2 drafter, when there is one.
    pub df_head_dim: Option<usize>,
    pub max_step_tokens: usize,
    pub max_draft_tokens: usize,
    pub has_vision: bool,
}

/// Bytes a rank holds for rotary values with `ctx_tokens` of context.
pub fn qwen4_rope_bytes(step_rope: bool, ctx_tokens: usize, s: &Qwen4RopeSizes) -> usize {
    if !step_rope {
        return (ctx_tokens.max(4096) * s.rotary_dim * FP32_BYTES)
            .saturating_add(dflash2_rope_table_bytes(ctx_tokens, s.df_head_dim));
    }
    let target = step_rope_bytes(
        target_step_rope_rows(s.max_step_tokens, s.has_vision),
        s.rotary_dim,
    );
    let (ctx_rows, draft_rows) = dflash2_step_rope_rows(s.max_step_tokens, s.max_draft_tokens);
    target
        + s.df_head_dim
            .map_or(0, |d| step_rope_bytes(ctx_rows + draft_rows, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN4: Qwen4RopeSizes = Qwen4RopeSizes {
        rotary_dim: 64,
        df_head_dim: Some(128),
        max_step_tokens: 4096,
        max_draft_tokens: 32 * 8,
        has_vision: true,
    };

    #[test]
    fn tables_grow_with_the_context_and_step_rows_do_not() {
        // 262,144 x 256 B + (262,144 + 16) x 512 B, and twice that at 512K.
        assert_eq!(
            qwen4_rope_bytes(false, 262_144, &QWEN4),
            67_108_864 + 134_225_920
        );
        assert_eq!(
            qwen4_rope_bytes(false, 524_288, &QWEN4),
            134_217_728 + 268_443_648
        );
        // 5 x 4,096 rows of 260 B, and 1,024 + 256 rows of 516 B.
        for ctx in [8_192, 262_144, 524_288, 1_048_576] {
            assert_eq!(qwen4_rope_bytes(true, ctx, &QWEN4), 5_324_800 + 660_480);
        }
    }

    #[test]
    fn the_lane_counts_its_own_rows() {
        // 3 x 4,096 rows of 260 B and 1,024 of 516 B.
        assert_eq!(
            lane_step_rope_bytes(true, 4096, 64, 128),
            3_194_880 + 528_384
        );
        // 3 x 512 rows of 260 B and 512 of 516 B.
        assert_eq!(lane_step_rope_bytes(true, 512, 64, 128), 399_360 + 264_192);
        assert_eq!(lane_step_rope_bytes(false, 4096, 64, 128), 0);
    }

    #[test]
    fn step_rows_follow_the_parts_that_are_there() {
        let text = Qwen4RopeSizes {
            has_vision: false,
            df_head_dim: None,
            ..QWEN4
        };
        // 3 x 4,096 rows of 260 B.
        assert_eq!(qwen4_rope_bytes(true, 262_144, &text), 3_194_880);
        // A draft batch wider than the context chunk sets both parts of the drafter.
        assert_eq!(dflash2_step_rope_rows(256, 512), (512, 512));
        assert_eq!(dflash2_step_rope_rows(8192, 64), (1024, 64));
    }
}

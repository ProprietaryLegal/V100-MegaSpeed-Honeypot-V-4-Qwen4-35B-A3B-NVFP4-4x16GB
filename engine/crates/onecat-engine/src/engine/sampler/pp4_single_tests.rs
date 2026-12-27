// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use crate::{MAX_TOP_LOGPROBS, TokenLogprobInfo, pd_wire::StaticFirstTokenMask};

// Four cards, Q4Rounds2 request 0. The prompt already contains 18 and 16.
// The answer "391" contributes 18, 24, 16, then EOS 248046.
const MATH: &[i32] = &[
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198,
    3710, 369, 220, 16, 22, 2942, 220, 17, 18, 30, 21134, 440, 279, 1324, 1132, 13, 248046, 198,
    248045, 74455, 198, 248068, 248069,
];

#[test]
fn pp4_single_penalties_include_prompt_once_and_count_only_generated_ids() -> Result<()> {
    let sp = SamplingParams {
        repetition_penalty: 1.1,
        frequency_penalty: 0.3,
        presence_penalty: 0.5,
        ..Default::default()
    };
    let mut draw = StepDraw::new(&sp, MATH, None)?;
    let before = draw.step("");
    let history = before.history.as_ref().context("missing prompt counts")?;
    assert_eq!(history.offsets, [0, 29]);
    assert_eq!(history.ids.len(), 29);
    assert_eq!(history.counts, vec![0; 29]);
    assert!(draw.commit(-1).is_err());
    for id in [18, 24, 16, 248046] {
        draw.commit(id)?;
    }
    let after = draw.step("391");
    let counts = after.history.as_ref().context("missing answer counts")?;
    assert_eq!(counts.offsets, [0, 30]);
    assert_eq!(counts.ids.len(), 30);
    let count = |id| {
        counts
            .ids
            .iter()
            .position(|&v| v == id)
            .map(|i| counts.counts[i])
    };
    assert_eq!(count(18), Some(1));
    assert_eq!(count(24), Some(1));
    assert_eq!(count(16), Some(1));
    assert_eq!(count(248046), Some(1));
    assert_eq!(count(198), Some(0));
    assert_eq!(history.counts, vec![0; 29]);
    assert_eq!(history.offsets, [0, 29]);
    Ok(())
}

#[test]
fn pp4_single_mixed_chats_requires_one_logprob_row_and_preserves_top_three() -> Result<()> {
    // The logprob request in mixed_chats.py uses seed 2047, top_k 40 and three alternatives.
    let sp = SamplingParams {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        logprobs: true,
        top_logprobs: 3,
        seed: 2047,
        ..Default::default()
    };
    let mut draw = StepDraw::new(&sp, MATH, None)?;
    let first = draw.step("");
    assert_eq!(first.seed, 2047);
    assert!(first.history.is_none());
    assert!(first.finish(18, None).is_err());
    assert!(first.finish(18, Some(vec![None])).is_err());
    assert!(first.finish(18, Some(vec![None, None])).is_err());
    let info = TokenLogprobInfo {
        logprob: 0.5f32.ln(),
        top_logprobs: vec![(18, 0.5f32.ln()), (24, 0.3f32.ln()), (16, 0.2f32.ln())],
    };
    let (id, got) = first.finish(18, Some(vec![Some(info.clone())]))?;
    let got = got.context("missing logprob")?;
    assert_eq!(id, 18);
    assert_eq!(got.logprob, 0.5f32.ln());
    assert_eq!(got.top_logprobs, info.top_logprobs);
    draw.commit(id)?;
    assert_eq!(draw.step("3").seed, 2047 ^ 0x9e3779b97f4a7c15u64);
    draw.commit(24)?;
    assert_eq!(
        draw.step("39").seed,
        2047 ^ 0x9e3779b97f4a7c15u64.wrapping_mul(2)
    );
    Ok(())
}

#[test]
fn pp4_single_keeps_request_mask_and_rejects_bad_metadata() -> Result<()> {
    let sp = SamplingParams {
        logit_bias: vec![(18, 1.0)],
        ..Default::default()
    };
    let provider = Arc::new(StaticFirstTokenMask(vec![1u32 << 18]));
    let draw = StepDraw::new(&sp, MATH, Some(provider))?;
    let step = draw.step("39");
    let (mask, prefix) = step.mask.as_ref().context("missing grammar")?;
    assert_eq!(prefix, "39");
    assert_eq!(
        mask.allowed_token_bitmask(prefix, 32),
        Some(vec![1u32 << 18])
    );
    assert!(step.history.is_none());
    assert_eq!(step.params.logit_bias, [(18, 1.0)]);
    assert!(step.finish(248320, None).is_err());
    assert!(step.finish(18, None)?.1.is_none());
    let mut damaged = sp;
    damaged.logit_bias = vec![(248320, 1.0)];
    assert!(StepDraw::new(&damaged, MATH, None).is_err());
    damaged.logit_bias = vec![(18, 1.0), (18, 1.0)];
    assert!(StepDraw::new(&damaged, MATH, None).is_err());
    damaged.logit_bias.clear();
    damaged.top_logprobs = MAX_TOP_LOGPROBS + 1;
    assert!(StepDraw::new(&damaged, MATH, None).is_err());
    Ok(())
}

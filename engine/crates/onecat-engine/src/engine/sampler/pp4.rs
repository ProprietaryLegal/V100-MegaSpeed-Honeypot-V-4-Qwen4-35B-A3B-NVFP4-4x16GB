// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Stage 3 owns an unsharded vocabulary, like the ordinary one-card
//! worker. Call the two native samplers and reuse their exact row seeds.
use super::{
    SamplerBuffers, SamplingParams, derive_seq_seed, execute_sparse_spec_rejection,
    sample_standard_step,
};
use crate::request::{MAX_TOP_LOGPROBS, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::PenaltyHistoryCsr;
use anyhow::{Context, Result, ensure};
use onecat_models::ModelRunner;
use onecat_ops::{DevicePtr, Session, mem};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const VOCAB: i32 = 248320;

#[derive(Clone)]
pub(crate) struct Draw {
    params: Arc<SamplingParams>,
    prompt: usize,
}
impl Draw {
    pub(crate) fn new(params: &SamplingParams, prompt: usize) -> Result<Self> {
        ensure!(
            params.n == 1
                && !params.has_penalties_or_bias()
                && !params.ignore_eos
                && params.stop_strings.is_empty()
                && params.stop_token_ids.is_empty()
                && !params.logprobs
                && params.top_logprobs == 0,
            "PP4 supports one text choice without penalties, stop overrides or logprobs"
        );
        ensure!(
            params.temperature.is_finite()
                && params.temperature >= 0.0
                && params.top_p > 0.0
                && params.top_p <= 1.0
                && params.top_k >= -1
                && (0.0..=1.0).contains(&params.min_p),
            "invalid PP4 sampling parameters"
        );
        Ok(Self {
            params: Arc::new(params.clone()),
            prompt,
        })
    }
    pub(crate) fn greedy(&self) -> bool {
        self.params.is_pure_greedy()
    }
    pub(crate) fn seed(&self, base: usize) -> Result<u64> {
        let generated = base
            .checked_sub(self.prompt)
            .context("verification before end of PP4 prefill")?
            + 1;
        Ok(derive_seq_seed(self.params.seed, generated as u64))
    }
}

pub(crate) struct Head(SamplerBuffers);

impl Head {
    pub(crate) fn new(sess: &Session) -> Result<Self> {
        let sb = SamplerBuffers::alloc(
            sess,
            0,
            1,
            1,
            8,
            VOCAB as usize,
            false,
            sess.compute_stream(),
        )?;
        // A TP1 head never gathers remote logits or allocates a second vocabulary.
        let fixed = [
            &sb.d_out_tokens,
            &sb.d_temperatures,
            &sb.d_rep_pen,
            &sb.d_pres_pen,
            &sb.d_freq_pen,
            &sb.d_hist_offsets,
            &sb.d_hist_ids,
            &sb.d_hist_counts,
            &sb.d_bias_offsets,
            &sb.d_bias_ids,
            &sb.d_bias_vals,
            &sb.d_local_packed,
            &sb.d_bitmask,
            &sb.d_row_bitmask_idx,
            &sb.d_draft_tokens,
        ];
        let root = [
            &sb.d_spec_params,
            &sb.d_out_logprobs,
            &sb.d_out_top_lp_vals,
            &sb.d_out_top_lp_ids,
            &sb.d_spec_scratch_tokens,
        ];
        let bytes = fixed.iter().map(|x| x.len()).sum::<usize>()
            + root.into_iter().flatten().map(|x| x.len()).sum::<usize>();
        ensure!(
            sb.d_gather_packed.is_none() && bytes <= onecat_plan::qwen4_pp::SAMPLER_BYTES,
            "PP4 sampler used {bytes} bytes outside plan"
        );
        tracing::info!(bytes, "PP4 head uses TP1 sampler");
        Ok(Self(sb))
    }
    pub(crate) fn standard(
        &self,
        sess: &Session,
        rank: &mut dyn ModelRunner,
        draw: &Draw,
        after: Option<usize>,
    ) -> Result<i32> {
        let stream = sess.compute_stream();
        sample_standard_step(
            sess,
            0,
            1,
            None,
            rank,
            &self.0,
            std::slice::from_ref(&draw.params),
            None,
            &[],
            &[match after {
                None => derive_seq_seed(draw.params.seed, 0),
                Some(base) => draw.seed(base)?,
            }],
            VOCAB,
            stream,
        )?;
        let id =
            mem::read_device_vec::<i32>(DevicePtr::from_buf(&self.0.d_out_tokens), 1, stream)?[0];
        ensure!((0..VOCAB).contains(&id), "invalid standard draw from PP4");
        Ok(id)
    }
    pub(crate) fn verified(
        &self,
        sess: &Session,
        rank: &dyn ModelRunner,
        draw: &Draw,
        base: usize,
        drafts: &[i32; 7],
    ) -> Result<[i32; 8]> {
        let (counts, kept, _) = execute_sparse_spec_rejection(
            sess,
            0,
            1,
            None,
            rank.logits_ptr(),
            rank.lm_head_is_sharded(),
            &self.0,
            drafts,
            None,
            std::slice::from_ref(&draw.params),
            None,
            1,
            8,
            VOCAB,
            &[draw.seed(base)?],
            sess.compute_stream(),
        )?;
        // The returned prefix is padded with zeros after its replacement.
        // Read all eight actual draws from the just-synchronized TP1 staging.
        let host = self
            .0
            .h_rank0
            .as_ref()
            .context("missing PP4 sampler output")?
            .lock()
            .map_err(|_| anyhow::anyhow!("PP4 sampler output lock poisoned"))?;
        let ids: [i32; 8] = host.sampled_tokens[..8].try_into()?;
        let n = 1 + drafts.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        ensure!(
            counts == [n as i32] && kept.get(..n) == Some(&ids[..n]),
            "PP4 accepted prefix differs from TP1 draws"
        );
        Ok(ids)
    }
}

// The GPU penalty kernel wants a table of distinct token IDs. A zero count
// applies repetition to a prompt token without a presence/frequency charge.
// Reuse the packed table across draws, including very long cached prompts.
struct History {
    index: HashMap<i32, usize>,
    rows: Arc<PenaltyHistoryCsr>,
}

impl History {
    fn new(prompt: &[i32]) -> Self {
        let mut history = Self {
            index: HashMap::new(),
            rows: Arc::new(PenaltyHistoryCsr {
                offsets: vec![0, 0],
                ..Default::default()
            }),
        };
        for &id in prompt {
            history.record(id, 0);
        }
        history
    }

    fn record(&mut self, id: i32, count: i32) {
        let rows = Arc::make_mut(&mut self.rows);
        let row = *self.index.entry(id).or_insert_with(|| {
            let index = rows.ids.len();
            rows.ids.push(id);
            rows.counts.push(0);
            rows.offsets[1] += 1;
            index
        });
        rows.counts[row] += count;
    }
}

/// One request's sampling state. The output stream alone advances the
/// grammar, handles stops, and supplies the decoded prefix for the next draw.
pub(crate) struct StepDraw {
    params: Arc<SamplingParams>,
    generated: usize,
    history: Option<History>,
    mask: Option<Arc<dyn TokenMaskProvider>>,
}

impl StepDraw {
    pub(crate) fn new(
        params: &SamplingParams,
        prompt: &[i32],
        mask: Option<Arc<dyn TokenMaskProvider>>,
    ) -> Result<Self> {
        ensure!(
            (1..=262144).contains(&prompt.len()) && prompt.iter().all(|id| (0..VOCAB).contains(id)),
            "invalid PP4 sampling prompt"
        );
        ensure!(
            params.temperature.is_finite()
                && params.temperature >= 0.0
                && params.top_p > 0.0
                && params.top_p <= 1.0
                && params.top_k >= -1
                && (0.0..=1.0).contains(&params.min_p)
                && params.repetition_penalty.is_finite()
                && params.repetition_penalty > 0.0
                && (-2.0..=2.0).contains(&params.presence_penalty)
                && (-2.0..=2.0).contains(&params.frequency_penalty)
                && (1..=i32::MAX as usize).contains(&params.max_tokens)
                && params.top_logprobs <= MAX_TOP_LOGPROBS,
            "invalid PP4 sampling parameters"
        );
        let mut biased = HashSet::new();
        for &(id, value) in &params.logit_bias {
            ensure!(
                (0..VOCAB).contains(&id) && value.is_finite() && biased.insert(id),
                "invalid or duplicate PP4 logit bias for token {id}"
            );
        }
        let penalties = params.repetition_penalty != 1.0
            || params.presence_penalty != 0.0
            || params.frequency_penalty != 0.0;
        Ok(Self {
            params: Arc::new(params.clone()),
            generated: 0,
            history: penalties.then(|| History::new(prompt)),
            mask,
        })
    }

    pub(crate) fn step(&self, prefix: &str) -> Single {
        Single {
            params: Arc::clone(&self.params),
            history: self.history.as_ref().map(|h| Arc::clone(&h.rows)),
            mask: self
                .mask
                .as_ref()
                .filter(|m| !m.is_unconstrained_for_next(prefix, 1))
                .map(|m| (Arc::clone(m), prefix.to_owned())),
            seed: derive_seq_seed(self.params.seed, self.generated as u64),
        }
    }

    pub(crate) fn commit(&mut self, id: i32) -> Result<()> {
        ensure!(
            (0..VOCAB).contains(&id) && self.generated < self.params.max_tokens,
            "invalid PP4 token commit {id} after {} tokens",
            self.generated
        );
        if let Some(history) = &mut self.history {
            history.record(id, 1);
        }
        self.generated += 1;
        Ok(())
    }
}

/// Owned snapshot sent to the final stage together with a row of logits.
#[derive(Clone)]
pub(crate) struct Single {
    params: Arc<SamplingParams>,
    history: Option<Arc<PenaltyHistoryCsr>>,
    mask: Option<(Arc<dyn TokenMaskProvider>, String)>,
    seed: u64,
}

impl Single {
    fn finish(
        &self,
        id: i32,
        rows: Option<Vec<Option<TokenLogprobInfo>>>,
    ) -> Result<(i32, Option<TokenLogprobInfo>)> {
        ensure!((0..VOCAB).contains(&id), "invalid standard draw from PP4");
        if !self.params.logprobs && self.params.top_logprobs == 0 {
            ensure!(rows.is_none(), "unexpected PP4 logprobs");
            return Ok((id, None));
        }
        let mut rows = rows.context("missing PP4 logprobs")?;
        ensure!(rows.len() == 1, "expected one PP4 logprob row");
        let info = rows.pop().flatten().context("missing PP4 token logprob")?;
        // A mask can leave fewer permitted alternatives than were requested.
        ensure!(
            info.logprob.is_finite()
                && info.top_logprobs.len() <= self.params.top_logprobs
                && info.top_logprobs.iter().all(|(token, value)| {
                    (0..VOCAB).contains(token) && !value.is_nan() && *value != f32::INFINITY
                }),
            "invalid PP4 token logprobs"
        );
        Ok((id, Some(info)))
    }
}

impl Head {
    pub(crate) fn single(
        &self,
        sess: &Session,
        rank: &mut dyn ModelRunner,
        step: &Single,
    ) -> Result<(i32, Option<TokenLogprobInfo>)> {
        let stream = sess.compute_stream();
        let rows = sample_standard_step(
            sess,
            0,
            1,
            None,
            rank,
            &self.0,
            std::slice::from_ref(&step.params),
            step.history.as_deref(),
            std::slice::from_ref(&step.mask),
            &[step.seed],
            VOCAB,
            stream,
        )?;
        let ids =
            mem::read_device_vec::<i32>(DevicePtr::from_buf(&self.0.d_out_tokens), 1, stream)?;
        step.finish(*ids.first().context("missing PP4 sampled token")?, rows)
    }
}

#[cfg(test)]
#[path = "pp4_single_tests.rs"]
mod single_tests;

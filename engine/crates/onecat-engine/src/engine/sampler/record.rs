// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Read the same four post-penalty shard lists used by the verifier.
//! Only called for a certified top-20 request after sampling is complete.
use super::{
    SPARSE_TOPK_K, SPARSE_TOPK_PACK_STRIDE, SamplerBuffers, leviathan::target_dist_from_shortlist,
};
use crate::{engine::score_trace::Target, request::SamplingParams};
use anyhow::{Context, Result, ensure};
use onecat_ops::{OnecatStream, stream_sync};

impl SamplerBuffers {
    pub(in crate::engine) fn record_targets(
        &self,
        sp: &SamplingParams,
        n: usize,
        stream: OnecatStream,
    ) -> Result<Vec<Target>> {
        let mut packed = vec![0_f32; 4 * 8 * SPARSE_TOPK_PACK_STRIDE];
        self.d_gather_packed
            .as_ref()
            .context("missing TP4 shortlist")?
            .copy_to_host_slice(&mut packed, stream)?;
        stream_sync(stream)?;
        let host = self
            .h_rank0
            .as_ref()
            .context("missing samples")?
            .lock()
            .map_err(|_| anyhow::anyhow!("poisoned rank-zero samples"))?;
        (0..n)
            .map(|row| {
                // Keep raw scores even for zero mass (outside the nucleus or exp underflow).
                let mut list = Vec::with_capacity(4 * 20);
                for rank in 0..4 {
                    let offset = (rank * 8 + row) * SPARSE_TOPK_PACK_STRIDE;
                    for j in 0..20 {
                        let id = packed[offset + SPARSE_TOPK_K + j].to_bits() as i32;
                        let value = packed[offset + j];
                        ensure!(value.is_finite() && id >= 0, "invalid target shortlist");
                        list.push((id, value));
                    }
                }
                list.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                list.truncate(20);
                let law = target_dist_from_shortlist(&packed, 4, 8, row, sp, 0);
                ensure!(
                    list.iter()
                        .zip(&law.ids)
                        .all(|(&(id, _), expected)| id == *expected),
                    "target shortlist order mismatch"
                );
                let mut probs = law.probs;
                probs.resize(20, 0.0);
                let (ids, scores) = list.into_iter().unzip();
                Ok(Target {
                    ids,
                    scores,
                    probs,
                    draw: host.sampled_tokens[row],
                })
            })
            .collect()
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Short single-chat diagnostic. Reuse the captured graphs and scratch.
//! The worker still returns the original proposals and the original samples.
use super::Qwen4MoeRank;
use crate::{
    DraftSamplingSpec, MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, ScoreProbe, ScoreProbeRequest,
    spec_graph_key,
};
use anyhow::{Context, Result, ensure};

impl Qwen4MoeRank {
    pub(super) fn record_probes(&mut self, req: ScoreProbeRequest<'_>) -> Result<Vec<ScoreProbe>> {
        let ScoreProbeRequest {
            graphs,
            round,
            drafts,
            accepted,
            stream,
        } = req;
        let bit = self.active_graph_key_bit();
        let stride = self.step_io.max_blocks_per_seq_cap;
        let root = self.shared.rank == 0;
        let df = self
            .dflash2
            .as_mut()
            .context("score capture needs DFlash2")?;
        let ring = df
            .ring
            .as_mut()
            .context("score capture needs the draft KV ring")?;
        let selector = df
            .candidate_selector
            .as_ref()
            .context("missing DFlash2 selector")?;
        ensure!(
            df.sampling.record_scores
                && df.last_verify_eff_b == 1
                && df.last_verify_k == 7
                && round.num_seqs == 1
                && round.mtp_steps == 7
                && drafts.len() == 7
                && accepted <= 7
                && round.base_kv_lens.len() == 1
                && round.last_accepted_tokens.len() == 1
                && round.draft_sampling.len() == 1
                && round.rope_pos_deltas.iter().all(|&d| d == 0)
                && round.copy_drafts.is_empty()
                && round.materialize_logits,
            "score probes require one sampled text row at fixed K=7"
        );
        let base = round.base_kv_lens[0];
        ensure!(
            base >= 0 && base as usize + 15 <= ring.layout.window,
            "score probes must fit before the first ring wrap at {}",
            ring.layout.window
        );
        let key = |phase| spec_graph_key(phase, 1, 7, df.shared.steps) | bit;
        let draft_key = key(MTP_DRAFT_GRAPH_BASE);
        let sync_key = key(MTP_SYNC_GRAPH_BASE);
        ensure!(
            graphs.has(draft_key) && graphs.has(sync_key),
            "missing draft or sync graph for score recording"
        );

        let mut rows = Vec::new();
        if root {
            rows.push(selector.snapshot(
                round.last_accepted_tokens[0],
                &df.d_draft_out_ids,
                stream,
            )?);
        }
        if accepted == 0 {
            return Ok(rows);
        }
        // Install verified context once. At offset d, the drafter reads [0,base+d)
        // and overwrites only [base+d,base+d+8). Descending offsets preserve
        // every prefix needed below. No target projection, draw or GDN commit.
        graphs.launch(sync_key, stream)?;
        let mut shifted = round.clone();
        let s = df.meta_slot_elems;
        for offset in (1..=accepted).rev() {
            let anchor = drafts[offset - 1];
            let pos = base + offset as i32;
            shifted.base_kv_lens[0] = pos;
            df.h_df_meta_slab[0] = anchor;
            for j in 0..8 {
                df.h_df_meta_slab[s + j] = pos + j as i32;
            }
            df.h_df_meta_slab[3 * s] = pos + 8;
            if df.sampling.coupled {
                let mut spec = round.draft_sampling[0];
                spec.seed = spec.request_seed
                    ^ (spec.seed ^ spec.request_seed).wrapping_add(
                        (offset as u64).wrapping_mul(DraftSamplingSpec::SEED_STEP_MIX),
                    );
                super::coupled::stage_draws(
                    &mut df.h_df_meta_slab[3 * s..4 * s],
                    1,
                    1,
                    7,
                    &[spec],
                    true,
                )?;
            }
            ring.draft(
                Some(&shifted),
                stride,
                8,
                &mut df.h_df_meta_slab[2 * s..2 * s + 8],
                stream,
            )?;
            df.d_df_meta_slab
                .copy_from_host_slice(&df.h_df_meta_slab[..5 * s], stream)?;
            graphs.launch(draft_key, stream)?;
            if root {
                rows.push(selector.snapshot(anchor, &df.d_draft_out_ids, stream)?);
            } else {
                // The next upload reuses pinned metadata on this rank too.
                onecat_ops::stream_sync(stream)?;
            }
        }
        // The sync graph reads verifier taps, positions and slots, all separate
        // from the probe inputs. Preserve the usual scheduler-side sync as well.
        graphs.launch(sync_key, stream)?;
        if let Some(extra) = rows.get_mut(1..) {
            extra.reverse();
        }
        Ok(rows)
    }
}

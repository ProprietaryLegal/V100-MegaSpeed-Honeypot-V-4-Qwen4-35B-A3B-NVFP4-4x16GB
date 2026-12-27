// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Single-row TP1 DFlash2, split between proposal and verification.
//! This path is eager and does not allocate any new device buffers.
use super::{Boundary, Passage, Replay, TAPS, Transfer, layer_range};
use crate::{
    ModelRunner, MtpRoundInput,
    qwen4_moe::{Qwen4MoeRank, types::TargetStepPtrs},
};
use anyhow::{Context, Result, ensure};
use onecat_ops::{DeviceMutPtr, DevicePtr, Session, mem};
use onecat_plan::qwen4_pp::CUTS;

const WORDS: usize = 13 * 8;

pub enum Verify {
    Greedy([i32; 8]),
    Logits,
}

pub(super) fn verify_slab(
    tokens: [i32; 8],
    base: i32,
    slots: &[i32],
    logical: i32,
    replay: (i32, i32, i32),
    out: &[i32],
) -> Result<[i32; WORDS]> {
    let (physical, len, map) = replay;
    ensure!(
        slots.len() == 8
            && out.len() == 8
            && physical >= 0
            && map >= 0
            && (0..=8).contains(&len)
            && (0..=262144 - 8).contains(&base),
        "invalid PP4 verification metadata"
    );
    let mut slab = [0; WORDS];
    slab[..8].copy_from_slice(&tokens);
    for j in 0..8 {
        slab[8 + j] = base + j as i32;
        slab[96 + j] = base + j as i32;
    }
    slab[16..24].copy_from_slice(slots);
    slab[24] = base + 8;
    slab[32] = (base + 8) / 4;
    slab[49] = 8;
    slab[56] = logical;
    slab[64] = physical;
    slab[72] = len;
    slab[80] = map;
    slab[88..96].copy_from_slice(out);
    Ok(slab)
}

impl Qwen4MoeRank {
    pub fn pp4_check_draft(&self) -> Result<()> {
        let range = layer_range(&self.shared._arena, CUTS[4])?;
        ensure!(
            self.shared.tp_size == 1
                && self.shared.gdn_pool.verify_replay_enabled()
                && self.shared.gdn_pool.rbuf_nmax() > 0
                && self.step_io.d_token_ids.len() >= WORDS * 4
                && self.shared.layers.len() == range.len()
                && (range.end == 40) == self.dflash2.is_some()
                && (range.start == 0) == self.shared.ple.is_some(),
            "PP4 stage missing TP1 verification, history or draft ownership"
        );
        if let Some(df) = &self.dflash2 {
            ensure!(
                df.shared.steps == 7
                    && df.shared.is_causal
                    && df.shared.target_layer_ids == TAPS
                    && df.meta_slot_elems >= 8
                    && df.sampling.is_off()
                    && (range.start == 0 || df.ring.is_none()),
                "expected seven greedy causal DFlash2 guesses with inputs {TAPS:?} and no sampling overrides"
            );
        }
        Ok(())
    }

    fn verify_input(&self, r: &MtpRoundInput) -> Result<()> {
        ensure!(
            r.num_seqs == 1
                && r.mtp_steps == 7
                && r.base_kv_lens.len() == 1
                && r.last_accepted_tokens.len() == 1
                && (0..248320).contains(&r.last_accepted_tokens[0])
                && r.verify_slot_mapping.len() == 8
                && r.out_state_slots.len() == 8
                && r.state_slots.len() == 1
                && r.mtp_seq_slots.len() == 1
                && r.draft_sampling.is_empty()
                && r.copy_drafts.is_empty()
                && r.rope_pos_deltas.is_empty(),
            "invalid single-row PP4 round"
        );
        let base = r.base_kv_lens[0];
        ensure!(
            (0..=262144 - 8).contains(&base)
                && r.max_kv_len == base + 8
                && r.max_blocks_per_seq as usize == r.block_table.len()
                && r.block_table.len() == (r.max_kv_len as usize).div_ceil(16)
                && r.block_table.len() <= self.step_io.max_blocks_per_seq_cap
                && r.block_table
                    .iter()
                    .all(|&b| b >= 0 && (b as usize) < self.usable_kv_blocks())
                && r.verify_slot_mapping.iter().enumerate().all(|(j, &slot)| {
                    let pos = base as usize + j;
                    slot == 16 * r.block_table[pos / 16] + (pos % 16) as i32
                }),
            "PP4 verify outside owned KV"
        );
        Ok(())
    }

    pub fn pp4_propose(&mut self, sess: &Session, r: &MtpRoundInput) -> Result<[i32; 7]> {
        self.verify_input(r)?;
        let stream = sess.compute_stream();
        self.step_io
            .d_block_table
            .copy_from_host_slice(&r.block_table, stream)?;
        let df = self.dflash2_mut()?;
        ensure!(df.ring.is_none(), "stage 3 needs the planned draft pages");
        let s = df.meta_slot_elems;
        let host = &mut df.h_df_meta_slab[..5 * s];
        host[0] = r.last_accepted_tokens[0];
        host[1..8].fill(df.shared.mask_token_id);
        for j in 0..8 {
            host[s + j] = r.base_kv_lens[0] + j as i32;
        }
        host[2 * s..2 * s + 8].copy_from_slice(&r.verify_slot_mapping);
        host[3 * s] = r.max_kv_len;
        host[4 * s..4 * s + 2].copy_from_slice(&[0, 8]);
        df.d_df_meta_slab.copy_from_host_slice(host, stream)?;
        self.forward_dflash2_draft_inner(
            sess,
            None,
            1,
            7,
            r.max_kv_len,
            r.max_blocks_per_seq,
            stream,
        )?;
        let raw = mem::read_device_vec::<i32>(
            DevicePtr::from_buf(&self.dflash2_ref()?.d_draft_out_ids),
            7,
            stream,
        )?;
        ensure!(
            raw.iter().all(|t| (0..248320).contains(t)),
            "DFlash2 emitted invalid ID"
        );
        raw.try_into()
            .map_err(|_| anyhow::anyhow!("missing draft IDs"))
    }

    pub fn pp4_verify(
        &mut self,
        sess: &Session,
        r: &MtpRoundInput,
        replay: &mut Replay,
        drafts: [i32; 7],
        incoming: Option<Boundary>,
    ) -> Result<Transfer<Verify>> {
        self.verify_input(r)?;
        let range = layer_range(&self.shared._arena, CUTS[4])?;
        ensure!(
            range.len() != 40
                && (range.start == 0) == incoming.is_none()
                && drafts.iter().all(|t| (0..248320).contains(t)),
            "misrouted PP4 verification"
        );
        let mut pass = Passage::new(range.clone(), incoming, true, 8, &self.pp4_packets)?;
        let mut tokens = [r.last_accepted_tokens[0]; 8];
        tokens[1..].copy_from_slice(&drafts);
        let stream = sess.compute_stream();
        let slab = verify_slab(
            tokens,
            r.base_kv_lens[0],
            &r.verify_slot_mapping,
            r.state_slots[0],
            replay.prepare(self, r)?,
            &r.out_state_slots,
        )?;
        if range.start == 0 {
            let ple = self
                .shared
                .ple
                .as_deref()
                .context("missing PP4 word table")?;
            let scratch = self
                .ple_scratch
                .as_mut()
                .context("missing PP4 word history")?;
            ple.prepare_batch_embeddings(
                scratch,
                &tokens,
                &[0, 8],
                &r.state_slots,
                Some(&r.out_state_slots),
                1,
                8,
                stream,
                sess.copy_stream(),
                true,
                Default::default(),
            )?;
        }
        // Each job uploads its own full live table, including after an
        // intervening chunk or proposal for a different slot.
        self.step_io
            .d_block_table
            .copy_from_host_slice(&r.block_table, stream)?;
        let buf = &self.step_io.d_token_ids;
        buf.copy_from_host_slice(&slab, stream)?;
        let field = |i: usize| DevicePtr::from_buf_offset(buf, i * 8 * 4);
        let ptrs = TargetStepPtrs {
            token_ids: field(0),
            positions: field(1),
            slot_mapping: field(2),
            seq_lens: field(3),
            seq_lens_cb: field(4),
            tok_to_seq: field(5),
            q_start: field(6),
            state_slots: field(7),
            gdn_state_slots: field(8),
            gdn_replay_lens: field(9),
            gdn_rmap: field(10),
            out_state_slots: field(11),
            rope_positions: field(12),
        };
        ensure!(
            self.exec_view(true).forward_target_layers_range_with_ptrs(
                sess,
                None,
                None,
                &ptrs,
                0,
                range.len(),
                range.start == 0,
                range.end == 40,
                1,
                8,
                8,
                r.max_kv_len,
                r.max_blocks_per_seq,
                None,
                Some(&mut pass),
                stream
            )?,
            "PP4 verify aborted"
        );
        if range.end != 40 {
            ensure!(pass.observed.len() == 1, "PP4 missing verify crossing");
            return Ok(Transfer::Relay(
                pass.observed.pop().context("absent PP4 verify packet")?,
            ));
        }
        if r.materialize_logits {
            // Same eight-row projection and workspace as the native sampled
            // DFlash2 round. Keep every row for TP1 rejection sampling.
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.scratch.d_hidden),
                8,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                8,
                0,
                stream,
            )?;
        } else {
            let out = &self.dflash2_ref()?.d_verify_out_ids;
            self.run_verify_greedy_lm_head_chunked(
                sess,
                None,
                8,
                DeviceMutPtr::from_buf(out),
                stream,
            )?;
        }
        // TP1 also writes all eight context rows. A later proposal starts
        // at the committed cut and rewrites the rejected suffix first.
        self.populate_dflash2_context_kv(
            sess,
            8,
            8,
            ptrs.rope_positions,
            ptrs.slot_mapping,
            stream,
        )?;
        if r.materialize_logits {
            return Ok(Transfer::Final(Verify::Logits));
        }
        let ids = mem::read_device_vec::<i32>(
            DevicePtr::from_buf(&self.dflash2_ref()?.d_verify_out_ids),
            8,
            stream,
        )?;
        Ok(Transfer::Final(Verify::Greedy(
            ids.try_into()
                .map_err(|_| anyhow::anyhow!("incomplete PP4 verify"))?,
        )))
    }
}

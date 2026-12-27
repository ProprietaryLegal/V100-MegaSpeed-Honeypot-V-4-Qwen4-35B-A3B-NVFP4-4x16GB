// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The ordinary rank tracker reclaims an unfinished verification at the next
//! step. In a pipeline that next step may belong to another chat. Keep the
//! bookkeeping with the generation until its own commit or release. All
//! generations still use the rank's physical slot map and GPU buffers.
use std::sync::MutexGuard;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DevicePtr, Session, mem};

use crate::MtpRoundInput;
use crate::blocks::gdn_pool::{GdnReplayTracker, GdnSlotMapper};
use crate::qwen4_moe::Qwen4MoeRank;

/// One handle per stage and generation. The unsplit TP1 judge uses the
/// ordinary round implementation and therefore uses the pool tracker.
pub struct Replay {
    local: Option<Local>,
}

struct Local {
    tracker: GdnReplayTracker,
    seq_limit: usize,
    live: Option<Owner>,
}

#[derive(PartialEq, Eq)]
struct Owner {
    seq: i32,
    logical: i32,
    physical: i32,
}

struct Row {
    seq: i32,
    logical: i32,
    candidates: [i32; 8],
}

// The live logical slot rotates among a chat's nine slots. The GPU replay
// buffer index stays fixed. Reject even an unmapped candidate of another
// chat, since its PLE and QSA snapshots may still be awaiting acceptance.
fn group(logical: &[i32], capacity: usize) -> Result<i32> {
    ensure!(logical.len() == 9, "PP4 needs nine recurrent slots");
    let seq = logical[0] / 9;
    for (i, &slot) in logical.iter().enumerate() {
        ensure!(
            (slot as usize) < capacity && slot / 9 == seq && !logical[..i].contains(&slot),
            "invalid or overlapping PP4 recurrent slot {slot} for sequence {seq}"
        );
    }
    Ok(seq)
}

impl Local {
    fn new(physical_slots: usize, seq_limit: usize) -> Self {
        Self {
            tracker: GdnReplayTracker::new(true, physical_slots, 1, 8),
            seq_limit,
            live: None,
        }
    }

    fn prepare(&mut self, slots: &mut GdnSlotMapper, row: Row) -> Result<(i32, i32, i32)> {
        let mut logical = [row.logical; 9];
        logical[1..].copy_from_slice(&row.candidates);
        let seq = group(&logical, slots.logical_usable())?;
        ensure!(
            seq == row.seq && (seq as usize) < self.seq_limit,
            "wrong PP4 replay sequence {} for slot {}",
            row.seq,
            row.logical
        );
        let physical = slots.translate(row.logical);
        let owner = Owner {
            seq,
            logical: row.logical,
            physical,
        };
        ensure!(
            !self.tracker.has_uncommitted_round()
                && self.live.as_ref().is_none_or(|prev| prev == &owner)
                && physical >= 0
                && row.candidates.iter().all(|&s| slots.translate(s) == -1),
            "stale or busy PP4 verification for slot {}",
            row.logical
        );
        self.tracker.begin_verify_round(8);
        let meta = self
            .tracker
            .prepare_verify_seq(slots, row.logical, seq, &row.candidates, true);
        ensure!(
            meta.0 == physical && (0..=8).contains(&meta.1) && meta.2 >> 1 == seq,
            "PP4 failed to prepare recurrent replay"
        );
        self.live = Some(owner);
        Ok(meta)
    }

    fn commit(&mut self, slots: &mut GdnSlotMapper, seq: i32, index: i32) -> Result<()> {
        let owner = self.live.as_mut().context("PP4 commit before verify")?;
        let &winner = self
            .tracker
            .last_round_out_state_slots
            .get(index as usize)
            .context("PP4 missing verification or invalid acceptance index")?;
        ensure!(
            seq == owner.seq
                && slots.translate(owner.logical) == owner.physical
                && slots.translate(winner) == -1,
            "PP4 commit for stale sequence {seq}"
        );
        self.tracker
            .commit_verify_accept(slots, &[index], &[seq], 1, true);
        ensure!(
            slots.translate(winner) == owner.physical
                && slots.translate(owner.logical) == -1
                && !self.tracker.has_uncommitted_round(),
            "PP4 recurrent state transfer failed"
        );
        owner.logical = winner;
        Ok(())
    }

    fn pending(
        &mut self,
        slots: &GdnSlotMapper,
        logical: i32,
        seq: i32,
    ) -> Result<Vec<(i32, i32, i32)>> {
        let owner = self
            .live
            .as_ref()
            .context("PP4 observation before verify")?;
        ensure!(
            !self.tracker.has_uncommitted_round()
                && owner.seq == seq
                && owner.logical == logical
                && owner.physical == slots.translate(logical),
            "PP4 observation needs the committed owner"
        );
        Ok(self.tracker.take_pending_replays(slots, &[logical]))
    }

    fn release(self, slots: &mut GdnSlotMapper, logical: &[i32]) -> Result<()> {
        let seq = group(logical, slots.logical_usable())?;
        let mut mapped = logical.iter().copied().filter(|&s| slots.translate(s) >= 0);
        let current = mapped.next();
        ensure!(
            (seq as usize) < self.seq_limit && mapped.next().is_none(),
            "invalid PP4 recurrent owners for sequence {seq}"
        );
        if let Some(owner) = self.live {
            ensure!(
                seq == owner.seq
                    && current == Some(owner.logical)
                    && slots.translate(owner.logical) == owner.physical,
                "stale PP4 release for sequence {seq}"
            );
        }
        // A cancellation can arrive before the first prompt or during
        // verification. Dropping this tracker invalidates both replay banks.
        if let Some(slot) = current {
            slots
                .release_logical(slot)
                .context("PP4 slot already free")?;
        }
        Ok(())
    }
}

// The verified inputs are the anchor plus the retained drafts. The last
// emitted token is the next anchor, so the replay and emission counts agree
// even on an EOS or length cut within the accepted prefix.
fn replay_words(
    pending: &[(i32, i32, i32)],
    physical: i32,
    seq: i32,
    emitted: usize,
) -> Result<[i32; 3]> {
    let &[(slot, rows, map)] = pending else {
        bail!("PP4 expected one final GDN replay, got {}", pending.len());
    };
    ensure!(
        slot >= 0 && slot == physical && map >= 0 && map >> 1 == seq,
        "PP4 final GDN replay belongs to another slot"
    );
    ensure!(
        (1..=8).contains(&rows) && rows as usize == emitted,
        "PP4 final GDN state has {rows} replay rows for {emitted} emitted tokens"
    );
    Ok([slot, rows, map])
}

impl Qwen4MoeRank {
    /// Before inspection or a final single-token decode. Verification defers GDN until
    /// the next step. Materialize just the chosen prefix without a new token.
    /// PLE and QSA already wrote by logical candidate, KV by absolute row.
    pub fn pp4_after_commit(
        &mut self,
        sess: &Session,
        replay: &mut Replay,
        logical: i32,
        slot: i32,
        emitted: usize,
    ) -> Result<()> {
        let pool = &self.shared.gdn_pool;
        ensure!(
            (slot as usize) < pool.rbuf_nmax()
                && (logical as usize) < pool.usable_slots
                && logical / 9 == slot
                && !pool.layers.is_empty(),
            "invalid PP4 final history slot"
        );
        let physical = mapper(self)?.translate(logical);
        ensure!(
            (physical as usize) < pool.phys_usable_slots,
            "unmapped PP4 final history"
        );
        let pending = match (&mut replay.local, self.shared._arena.header.pp_size) {
            (Some(local), 4) => {
                let slots = mapper(self)?;
                local.pending(&slots, logical, slot)?
            }
            (None, 1) => pool.take_pending_replays_shared(&[logical]),
            _ => bail!("wrong tracker for final PP4 replay"),
        };
        let words = replay_words(&pending, physical, slot, emitted)?;
        // Early stages have no draft metadata slab. Reuse the now idle
        // verify input buffer on the same stream for all four stages and TP1.
        let stream = sess.compute_stream();
        let buffer = &self.step_io.d_token_ids;
        buffer.copy_from_host_slice(&words, stream)?;
        let eps = self.shared.rms_eps;
        let launch = pool.launch_replay_flush(
            sess,
            DevicePtr::from_buf(buffer),
            DevicePtr::from_buf_offset(buffer, size_of::<i32>()),
            DevicePtr::from_buf_offset(buffer, 2 * size_of::<i32>()),
            1,
            if self.shared.gdn_sigmoid_output_gate {
                -eps
            } else {
                eps
            },
            stream,
        );
        // Keep the upload source alive even after a partial launch failure.
        launch.and(mem::stream_sync(stream))
    }

    pub fn pp4_replay(&self) -> Result<Replay> {
        let pool = &self.shared.gdn_pool;
        ensure!(
            pool.verify_replay_enabled() && pool.phys_usable_slots < pool.usable_slots,
            "PP4 requires the GDN verification replay pool"
        );
        let local = match self.shared._arena.header.pp_size {
            1 => None,
            4 => Some(Local::new(pool.phys_total_slots, pool.rbuf_nmax())),
            size => bail!("unexpected Qwen4 pipeline size {size}"),
        };
        Ok(Replay { local })
    }
}

fn mapper(rank: &Qwen4MoeRank) -> Result<MutexGuard<'_, GdnSlotMapper>> {
    rank.shared
        .gdn_pool
        .mapper
        .lock()
        .map_err(|_| anyhow::anyhow!("PP4 recurrent slot map poisoned"))
}

impl Replay {
    pub fn prepare(
        &mut self,
        rank: &Qwen4MoeRank,
        round: &MtpRoundInput,
    ) -> Result<(i32, i32, i32)> {
        let local = self.local.as_mut().context("TP1 owns verify preparation")?;
        let (&[logical], &[seq]) = (round.state_slots.as_slice(), round.mtp_seq_slots.as_slice())
        else {
            bail!("PP4 verification requires one logical and one replay slot");
        };
        ensure!(
            round.num_seqs == 1 && round.mtp_steps == 7,
            "PP4 expects one seven-guess verification"
        );
        let row = Row {
            logical,
            seq,
            candidates: round
                .out_state_slots
                .as_slice()
                .try_into()
                .context("PP4 requires eight candidate slots")?,
        };
        let mut slots = mapper(rank)?;
        local.prepare(&mut slots, row)
    }

    pub fn commit(&mut self, rank: &Qwen4MoeRank, seq: i32, index: i32) -> Result<()> {
        let local = self.local.as_mut().context("TP1 owns verify commit")?;
        let mut slots = mapper(rank)?;
        local.commit(&mut slots, seq, index)
    }

    /// The caller drains the stream before returning the generation's slots.
    pub fn release(self, rank: &Qwen4MoeRank, logical: &[i32]) -> Result<()> {
        match self.local {
            Some(local) => {
                let mut slots = mapper(rank)?;
                local.release(&mut slots, logical)
            }
            None => {
                let pool = &rank.shared.gdn_pool;
                group(logical, pool.usable_slots)?;
                pool.release_slots_shared(logical);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Four chats. Each owns one live slot and eight candidates. Only the
    // live slot consumes one of the eight physical recurrent states.
    fn row(seq: i32, logical: i32) -> Row {
        let first = seq * 9;
        Row {
            seq,
            logical,
            candidates: std::array::from_fn(|i| {
                let slot = first + i as i32;
                slot + i32::from(slot >= logical)
            }),
        }
    }

    #[test]
    fn pp4_final_replay_uses_the_winner_and_current_bank_once() -> Result<()> {
        for rounds in [1, 2] {
            for n in 1..=8 {
                let mut slots = GdnSlotMapper::new(40, 8, 0);
                let mut chat = Local::new(slots.phys_total(), 4);
                let p = slots.acquire_or_reset(9);
                let mut start = 9;
                if rounds == 2 {
                    chat.prepare(&mut slots, row(1, start))?;
                    chat.commit(&mut slots, 1, 7)?;
                    start = 17;
                }
                chat.prepare(&mut slots, row(1, start))?;
                let winner = if rounds == 1 { 9 + n } else { 8 + n };
                assert!(chat.pending(&slots, start, 1).is_err());
                chat.commit(&mut slots, 1, n - 1)?;
                assert!(chat.pending(&slots, start, 1).is_err());
                assert!(chat.pending(&slots, winner, 0).is_err());
                let pending = chat.pending(&slots, winner, 1)?;
                // A flush reads the opposite bank from the one indicated
                // for a subsequent write. Sequence 1 occupies banks 2 and 3.
                let map = if rounds == 1 { 3 } else { 2 };
                assert_eq!(replay_words(&pending, p, 1, n as usize)?, [p, n, map]);
                let twice = chat.pending(&slots, winner, 1)?;
                assert!(replay_words(&twice, p, 1, n as usize).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn pp4_final_replay_catches_one_extra_committed_row() -> Result<()> {
        let mut slots = GdnSlotMapper::new(13, 5, 0);
        let mut chat = Local::new(slots.phys_total(), 1);
        let p = slots.acquire_or_reset(0);
        chat.prepare(&mut slots, row(0, 0))?;
        // Delivered three tokens, but the tracker mistakenly commits
        // the anchor and three guesses. Even the winner agrees with four.
        chat.commit(&mut slots, 0, 3)?;
        let pending = chat.pending(&slots, 4, 0)?;
        assert_eq!(pending, [(p, 4, 1)]);
        let err = replay_words(&pending, p, 0, 3).unwrap_err();
        assert!(err.to_string().contains("4 replay rows for 3 emitted"));
        assert!(replay_words(&pending, p, 1, 4).is_err());
        assert!(replay_words(&pending, p + 1, 0, 4).is_err());
        assert!(replay_words(&[(p, 4, 1), (p, 4, 1)], p, 0, 4).is_err());
        Ok(())
    }

    #[test]
    fn pp4_two_chats_verify_before_either_commits() -> Result<()> {
        let mut slots = GdnSlotMapper::new(40, 8, 0);
        let mut a = Local::new(slots.phys_total(), 4);
        let mut b = Local::new(slots.phys_total(), 4);
        let pa = slots.acquire_or_reset(0);
        let pb = slots.acquire_or_reset(9);
        assert_ne!(pa, pb);
        assert_eq!(a.prepare(&mut slots, row(0, 0))?, (pa, 0, 0));
        assert_eq!(b.prepare(&mut slots, row(1, 9))?, (pb, 0, 2));
        // A third prompt can run while both verifications await the head.
        let pc = slots.acquire_or_reset(18);
        b.commit(&mut slots, 1, 7)?;
        a.commit(&mut slots, 0, 0)?;
        assert_eq!(slots.translate(1), pa);
        assert_eq!(slots.translate(17), pb);
        assert_eq!(slots.translate(0), -1);
        assert_eq!(slots.translate(9), -1);
        // Replay the anchor plus the accepted guesses. Each sequence
        // alternates its own pair of buffers even in reversed commit order.
        assert_eq!(a.prepare(&mut slots, row(0, 1))?, (pa, 1, 1));
        assert_eq!(b.prepare(&mut slots, row(1, 17))?, (pb, 8, 3));
        a.commit(&mut slots, 0, 1)?;
        b.commit(&mut slots, 1, 4)?;
        assert_eq!(a.prepare(&mut slots, row(0, 2))?, (pa, 2, 0));
        assert_eq!(b.prepare(&mut slots, row(1, 13))?, (pb, 5, 2));
        a.release(&mut slots, &[0, 1, 2, 3, 4, 5, 6, 7, 8])?;
        assert_eq!(slots.translate(13), pb);
        assert_eq!(slots.translate(18), pc);
        b.release(&mut slots, &[9, 10, 11, 12, 13, 14, 15, 16, 17])?;
        assert_eq!(slots.active_phys_count(), 1);
        slots.assert_invariants()
    }

    #[test]
    fn pp4_release_discards_deferred_or_in_flight_replay_before_reuse() -> Result<()> {
        let mut slots = GdnSlotMapper::new(13, 5, 0);
        for matched in 0..=7 {
            for cancel in [true, false] {
                let mut chat = Local::new(slots.phys_total(), 1);
                let p = slots.acquire_or_reset(0);
                assert_eq!(chat.prepare(&mut slots, row(0, 0))?, (p, 0, 0));
                chat.commit(&mut slots, 0, matched)?;
                if cancel {
                    assert_eq!(
                        chat.prepare(&mut slots, row(0, matched + 1))?,
                        (p, matched + 1, 1)
                    );
                }
                chat.release(&mut slots, &[0, 1, 2, 3, 4, 5, 6, 7, 8])?;
                assert_eq!(slots.free_phys_count(), 5);
                slots.assert_invariants()?;
            }
        }
        Ok(())
    }

    #[test]
    fn pp4_rejects_stale_or_crossed_rows_before_moving_state() -> Result<()> {
        let mut slots = GdnSlotMapper::new(40, 8, 0);
        let mut chat = Local::new(slots.phys_total(), 4);
        assert!(chat.prepare(&mut slots, row(0, 0)).is_err());
        let pa = slots.acquire_or_reset(0);
        let pb = slots.acquire_or_reset(9);
        for bad in [-1, 0, 1, 9, 10, 40] {
            let mut r = row(0, 0);
            r.candidates[7] = bad;
            assert!(chat.prepare(&mut slots, r).is_err());
        }
        assert_eq!(chat.prepare(&mut slots, row(0, 0))?, (pa, 0, 0));
        assert!(chat.prepare(&mut slots, row(0, 0)).is_err());
        assert!(chat.commit(&mut slots, 1, 2).is_err());
        assert!(chat.commit(&mut slots, 0, -1).is_err());
        assert!(chat.commit(&mut slots, 0, 8).is_err());
        chat.commit(&mut slots, 0, 2)?;
        assert!(chat.commit(&mut slots, 0, 2).is_err());
        assert!(chat.prepare(&mut slots, row(1, 9)).is_err());
        assert!(
            chat.release(&mut slots, &[9, 10, 11, 12, 13, 14, 15, 16, 17])
                .is_err()
        );
        assert_eq!(slots.translate(3), pa);
        assert_eq!(slots.translate(9), pb);
        slots.assert_invariants()
    }

    #[test]
    fn pp4_release_before_first_verify_only_frees_its_own_prompt() -> Result<()> {
        let mut slots = GdnSlotMapper::new(40, 8, 0);
        let other = slots.acquire_or_reset(9);
        let group = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        Local::new(slots.phys_total(), 4).release(&mut slots, &group)?;
        slots.acquire_or_reset(0);
        Local::new(slots.phys_total(), 4).release(&mut slots, &group)?;
        assert_eq!(slots.active_phys_count(), 1);
        assert_eq!(slots.translate(9), other);
        slots.assert_invariants()
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Per-chat state owned independently by each stage. A checkpoint binds
//! the generation and the logical cut before any speculative writes.
use anyhow::{Context, Result, ensure};
use onecat_models::{MtpRoundInput, StepInput, blocks::SpecRoundHelpers};

use super::Round;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Key {
    pub slot: usize,
    pub generation: u64,
}
impl Key {
    pub fn history(self) -> [i32; 9] {
        std::array::from_fn(|i| (9 * self.slot + i) as i32)
    }
}

pub(super) struct Place<T> {
    generation: u64,
    active: Option<(Key, T)>,
}
impl<T> Default for Place<T> {
    fn default() -> Self {
        Self {
            generation: 0,
            active: None,
        }
    }
}
impl<T> Place<T> {
    pub fn claim(&mut self, key: Key, value: T) -> Result<()> {
        ensure!(
            self.active.is_none() && key.generation > self.generation,
            "busy or expired PP4 generation {key:?}"
        );
        self.generation = key.generation;
        self.active = Some((key, value));
        Ok(())
    }
    pub fn get(&mut self, key: Key) -> Result<&mut T> {
        let (owner, value) = self.active.as_mut().context("PP4 slot already released")?;
        ensure!(key == *owner, "PP4 stale generation {key:?}");
        Ok(value)
    }
    pub fn take(&mut self, key: Key) -> Result<T> {
        self.get(key)?;
        Ok(self.active.take().context("missing PP4 generation")?.1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub base: usize,
    pub logical: i32,
}

impl Cursor {
    // Only the ID before the next anchor has passed through the model.
    // Rebuild the live table from the cursor, never from the speculative
    // eight-row table which can include a whole extra page.
    pub fn committed(
        self,
        slot: usize,
        offset: usize,
        prompt: usize,
        ids: &[u32],
        context: usize,
    ) -> Result<StepInput> {
        ensure!(
            ids.len() >= 2
                && prompt.checked_add(ids.len() - 1) == Some(self.base)
                && self.base <= context
                && self.base > 0
                && self.logical >= 0
                && self.logical as usize / 9 == slot,
            "PP4 committed cursor does not match delivered IDs"
        );
        let mut step = crate::pp4::step(&[ids[ids.len() - 2] as i32], self.base - 1, context)?;
        step.state_slots[0] = self.logical;
        step.mtp_seq_slots.push(slot as i32);
        for page in &mut step.block_table {
            *page += offset as i32;
        }
        step.slot_mapping[0] += (16 * offset) as i32;
        Ok(step)
    }
    pub fn prompt(
        self,
        key: Key,
        offset: usize,
        tokens: &[i32],
        context: usize,
    ) -> Result<StepInput> {
        ensure!(
            self.logical == key.history()[0],
            "prefill after verification"
        );
        self.standard(key, offset, tokens, context)
    }

    pub fn last_sample(
        self,
        key: Key,
        offset: usize,
        anchor: i32,
        context: usize,
    ) -> Result<StepInput> {
        ensure!(
            self.base > 0 && key.history().contains(&self.logical),
            "PP4 terminal step outside committed history"
        );
        self.standard(key, offset, &[anchor], context)
    }
    fn standard(
        self,
        key: Key,
        offset: usize,
        tokens: &[i32],
        context: usize,
    ) -> Result<StepInput> {
        let mut step = crate::pp4::step(tokens, self.base, context)?;
        step.mtp_seq_slots.push(key.slot as i32);
        step.state_slots[0] = self.logical;
        step.reset_state_slots.fill(self.logical);
        for b in &mut step.block_table {
            *b += offset as i32;
        }
        for t in &mut step.slot_mapping {
            *t += (16 * offset) as i32;
        }
        Ok(step)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Checkpoint {
    pub key: Key,
    pub page: Cursor,
    pub anchor: i32,
}

impl Checkpoint {
    fn candidates(self) -> impl Iterator<Item = i32> {
        self.key
            .history()
            .into_iter()
            .filter(move |&s| s != self.page.logical)
    }
    pub fn advance(self, n: usize) -> Result<Cursor> {
        ensure!(
            (1..=8).contains(&n),
            "invalid number of committed PP4 words"
        );
        Ok(Cursor {
            base: self.page.base + n,
            logical: self
                .candidates()
                .nth(n - 1)
                .context("missing PP4 candidate")?,
        })
    }
    pub fn row(self, offset: usize, context: usize) -> Result<MtpRoundInput> {
        let base = self.page.base;
        ensure!(
            base <= context
                && context - base >= 8
                && context <= 262144
                && self.key.history().contains(&self.page.logical)
                && (0..248320).contains(&self.anchor),
            "invalid PP4 checkpoint {self:?}"
        );
        let pages = (base + 8).div_ceil(16);
        let first = 16 * offset + base;
        Ok(MtpRoundInput {
            clock: None,
            num_seqs: 1,
            mtp_steps: 7,
            last_accepted_tokens: vec![self.anchor],
            base_kv_lens: vec![base as i32],
            verify_slot_mapping: (first as i32..(first + 8) as i32).collect(),
            block_table: (offset as i32..(offset + pages) as i32).collect(),
            max_blocks_per_seq: pages as i32,
            max_kv_len: (base + 8) as i32,
            state_slots: vec![self.page.logical],
            out_state_slots: self.candidates().collect(),
            mtp_seq_slots: vec![self.key.slot as i32],
            materialize_logits: false,
            rope_pos_deltas: vec![],
            draft_sampling: vec![],
            copy_drafts: vec![],
        })
    }
}

pub(super) enum Phase {
    Prompt,
    Ready,
    Finished,
    Saved(Checkpoint),
    Proposed(Checkpoint, [i32; 7]),
    Verified(Checkpoint, Option<usize>),
}
impl Phase {
    pub fn checkpoint(&mut self, current: Cursor, cp: Checkpoint) -> Result<()> {
        ensure!(
            matches!(self, Self::Ready) && cp.page == current,
            "stale or repeated PP4 checkpoint"
        );
        *self = Self::Saved(cp);
        Ok(())
    }
    pub fn saved(&self) -> Result<Checkpoint> {
        match self {
            Self::Saved(cp) => Ok(*cp),
            _ => anyhow::bail!("expected fresh PP4 checkpoint"),
        }
    }
    pub fn verify(&self, head: bool, drafts: [i32; 7]) -> Result<Checkpoint> {
        if !head {
            return self.saved();
        }
        match self {
            Self::Proposed(cp, ids) if *ids == drafts => Ok(*cp),
            _ => anyhow::bail!("PP4 verified different guesses"),
        }
    }
    pub fn verified(&mut self, decision: Option<usize>) -> Result<()> {
        let (Self::Saved(cp) | Self::Proposed(cp, _)) = self else {
            anyhow::bail!("PP4 verification without checkpoint")
        };
        *self = Self::Verified(*cp, decision);
        Ok(())
    }
    pub fn commit(&mut self, n: usize) -> Result<Cursor> {
        let Self::Verified(cp, decision) = self else {
            anyhow::bail!("PP4 commit without verification")
        };
        ensure!(
            decision.is_none_or(|expected| expected == n),
            "PP4 disagrees with the last stage"
        );
        let next = cp.advance(n)?;
        *self = Self::Ready;
        Ok(next)
    }
}

pub(super) fn decide(
    drafts: [i32; 7],
    verify: [i32; 8],
    remaining: usize,
    eos: &[i32],
    oracle: bool,
) -> Result<Round> {
    ensure!(
        remaining > 0
            && drafts
                .iter()
                .chain(&verify)
                .all(|t| (0..248320).contains(t)),
        "empty budget or invalid token in PP4 round"
    );
    let accepted = if oracle {
        SpecRoundHelpers::greedy_accept_index(&drafts, &verify)
    } else {
        drafts
            .iter()
            .zip(verify)
            .take_while(|(a, b)| **a == *b)
            .count()
    };
    let cap = remaining.min(accepted + 1);
    let emitted = verify[..cap]
        .iter()
        .position(|id| eos.contains(id))
        .map_or(cap, |i| i + 1);
    Ok(Round {
        drafts,
        verify,
        accepted,
        emitted,
    })
}

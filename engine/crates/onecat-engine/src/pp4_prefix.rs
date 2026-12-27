// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! PP4 pages, index quartets and the unwrapped drafter window have the
//! same lifetime. A stage keeps its portion of recurrent history on the
//! host. Only the controller may publish cuts after four matching seals.
use super::{Cursor, Job, Key, Pipeline, Reply};
use anyhow::{Context, Result, ensure};
use onecat_models::qwen4_moe::Qwen4MoeRank;
use onecat_ops::Session;
use onecat_plan::qwen4_pp::PrefixPlan;
use std::{collections::VecDeque, ops::Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stamp {
    pub generation: u64,
    pub rows: usize,
}

#[derive(Default)]
pub(super) struct Catalog {
    ids: Vec<u32>,
    points: Vec<Stamp>,
}

impl Catalog {
    pub fn hit(&self, ids: &[u32]) -> Option<Stamp> {
        // Always leave a query to produce fresh logits, even for a repeated prompt.
        let common = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        self.match_len(common, ids.len())
    }
    pub fn common(&self, ids: &[i32]) -> usize {
        self.ids
            .iter()
            .zip(ids)
            .take_while(|(a, b)| **a as i32 == **b)
            .count()
    }
    pub fn match_len(&self, common: usize, len: usize) -> Option<Stamp> {
        self.points
            .iter()
            .rev()
            .copied()
            .find(|p| p.rows <= common && p.rows < len)
    }

    /// No saved point, so nothing is lost when another chat moves in.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn restrict(&mut self, rows: usize) {
        self.ids.truncate(rows);
        self.points.retain(|stamp| stamp.rows <= rows);
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.ids.clear();
    }

    pub fn publish(
        &mut self,
        prompt: &[u32],
        output: &[u32],
        stamps: [Vec<Stamp>; 4],
    ) -> Result<()> {
        let end = prompt.len() + output.len().checked_sub(1).context("empty prefix output")?;
        ensure!(
            end <= 262144
                && stamps[0].last().is_some_and(|s| s.rows == end)
                && stamps[0].windows(2).all(|w| w[0].rows < w[1].rows)
                && stamps[1..].iter().all(|s| *s == stamps[0]),
            "PP4 stages disagree on reusable history"
        );
        self.ids.clear();
        self.ids.reserve_exact(end);
        self.ids.extend_from_slice(prompt);
        self.ids.extend_from_slice(&output[..output.len() - 1]);
        [self.points, _, _, _] = stamps;
        Ok(())
    }

    pub fn seal(&mut self, pipe: &Pipeline, key: Key, prompt: &[u32], ids: &[u32]) -> Result<()> {
        if !pipe.prefix {
            return Ok(());
        }
        let end = prompt.len() + ids.len().checked_sub(1).context("PP4 no answer")?;
        for port in &pipe.ports {
            port.send(key, Job::Seal(end))?;
        }
        let mut all = Vec::new();
        for port in &pipe.ports {
            let Reply::Sealed(points) = port.read()? else {
                anyhow::bail!("PP4 missing stage checkpoint list")
            };
            all.push(points);
        }
        let stamps = all
            .try_into()
            .map_err(|_| anyhow::anyhow!("PP4 needs all four checkpoints"))?;
        self.publish(prompt, ids, stamps)
    }
}

pub(super) struct Bank {
    limit: usize,
    points: VecDeque<(Stamp, Vec<u8>)>,
}

impl Bank {
    pub fn new(plan: Option<PrefixPlan>) -> Self {
        Self {
            limit: plan.map_or(0, |p| p.slots),
            points: VecDeque::new(),
        }
    }
    pub fn restore(
        &mut self,
        hit: Option<Stamp>,
        rank: &mut Qwen4MoeRank,
        sess: &Session,
        key: Key,
    ) -> Result<usize> {
        let Some(hit) = hit else {
            self.points.clear();
            return Ok(0);
        };
        ensure!(
            hit.generation < key.generation,
            "stale PP4 prefix generation"
        );
        // A branch will overwrite everything after this cut, including
        // part of the last resident page. Invalidate that suffix first.
        self.points.retain(|(s, _)| s.rows <= hit.rows);
        let (stamp, history) = self.points.back().context("PP4 prefix lost on a stage")?;
        ensure!(*stamp == hit, "PP4 checkpoint identity changed");
        rank.pp4_restore_history(sess, key.history()[0], history)?;
        Ok(hit.rows)
    }
    pub fn save(
        &mut self,
        rank: &Qwen4MoeRank,
        sess: &Session,
        key: Key,
        page: Cursor,
    ) -> Result<()> {
        if self.limit == 0 {
            return Ok(());
        }
        let stamp = Stamp {
            generation: key.generation,
            rows: page.base,
        };
        if let Some((prev, _)) = self.points.back() {
            if *prev == stamp {
                return Ok(());
            }
            ensure!(prev.rows < stamp.rows, "non-increasing PP4 history");
        }
        if self.points.len() == self.limit {
            self.points.pop_front();
        }
        let bytes = rank.pp4_history(sess, page.logical)?;
        self.points.push_back((stamp, bytes));
        Ok(())
    }
    pub fn stamps(&self) -> Vec<Stamp> {
        self.points.iter().map(|(s, _)| *s).collect()
    }
}

// A second question at the end of a document normally differs inside
// the final chunk. Keep one earlier cut just before the question.
pub(super) fn spans(start: usize, end: usize, cache: bool) -> Vec<Range<usize>> {
    let near = end.saturating_sub(64) / 16 * 16;
    let mut pos = start;
    let mut work = Vec::new();
    while pos < end {
        let mut next = (pos + 4096).min(end);
        if cache && end - start >= 512 && next == end && near > pos {
            next = near;
        }
        work.push(pos..next);
        pos = next;
    }
    work
}

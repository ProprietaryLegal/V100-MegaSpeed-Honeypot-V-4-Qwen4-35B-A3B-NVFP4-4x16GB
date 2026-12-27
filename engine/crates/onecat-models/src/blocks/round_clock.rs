// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The coordinator chooses one arm for the participating ranks. CUDA objects stay on
//! their owner threads. The consumer sees only completed, host-owned numbers.
use crate::MtpRoundInput;
use anyhow::{Result, ensure};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU64, Ordering},
    mpsc,
};
use std::time::Instant;

mod parts;
mod report;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arm {
    Bare,
    Outer,
    Cut,
    Drain,
}

impl Arm {
    fn at(id: u64) -> Self {
        use Arm::*;
        // Balance both time orders. Drain keeps reading a cut out of the
        // next bare control, even when the graph has hundreds of launches.
        match id % 8 {
            0 | 7 => Bare,
            1 | 5 => Outer,
            2 | 4 => Cut,
            _ => Drain,
        }
    }
    pub(crate) fn measures(self) -> bool {
        matches!(self, Self::Outer | Self::Cut)
    }
}

pub struct RoundClock {
    steps: i32,
    table: Arc<onecat_ops::mem::MmapReadOnly>,
    counter: AtomicU64,
    /// Rounds that got no ticket. A measurement never spans one of them.
    refused: AtomicU64,
    tx: mpsc::Sender<Packet>,
}

impl RoundClock {
    pub(crate) fn new(
        table: Arc<onecat_ops::mem::MmapReadOnly>,
        ranks: usize,
        steps: usize,
    ) -> Result<Self> {
        ensure!(
            matches!((ranks, steps), (1, 3 | 7) | (4, 7)),
            "unsupported clock geometry"
        );
        let steps = i32::try_from(steps)?;
        let consume = if ranks == 1 {
            report::consume::<1>
        } else {
            report::consume::<4>
        };
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("round-clock".into())
            .spawn(move || {
                if let Err(error) = consume(rx, steps + 1) {
                    eprintln!("Q4_CLOCK INCONCLUSIVE {error:#}");
                }
            })?;
        eprintln!(
            "ONECAT_Q4_ROUND_CLOCK=1 greedy tp{ranks} b1 k{steps}, 8 warmup, 224 rounds per report"
        );
        Ok(Self {
            table,
            steps,
            counter: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            tx,
        })
    }

    // Only the coordinator decides to start. A per-rank observation during
    // lock completion could send peers through different graph schedules.
    fn next_locked_id(&self) -> Option<u64> {
        self.table
            .is_locked()
            .then(|| self.counter.fetch_add(1, Ordering::Relaxed))
    }

    pub fn start(
        &self,
        seq: &[u64],
        input: &MtpRoundInput,
        greedy: bool,
        bucket: Option<usize>,
    ) -> Option<Arc<Ticket>> {
        let ticket = self.ticket(seq, input, greedy, bucket);
        if ticket.is_none() {
            self.refused.fetch_add(1, Ordering::Relaxed);
        }
        ticket
    }

    fn ticket(
        &self,
        seq: &[u64],
        input: &MtpRoundInput,
        greedy: bool,
        bucket: Option<usize>,
    ) -> Option<Arc<Ticket>> {
        let &[chat] = seq else { return None };
        if !greedy
            || input.materialize_logits
            || input.mtp_steps != self.steps
            || input.num_seqs != 1
            || bucket != Some(1)
            || !input.copy_drafts.is_empty()
        {
            return None;
        }
        let id = self.next_locked_id()?;
        Some(Arc::new(Ticket {
            id,
            chat,
            refused: self.refused.load(Ordering::Relaxed),
            kv: input.max_kv_len,
            rows: self.steps + 1,
            arm: Arm::at(id),
            start: Instant::now(),
            check: OnceLock::new(),
            tx: self.tx.clone(),
        }))
    }
}

#[derive(Debug)]
pub struct Ticket {
    pub(crate) arm: Arm,
    id: u64,
    chat: u64,
    refused: u64,
    kv: i32,
    rows: i32,
    start: Instant,
    check: OnceLock<(Instant, Instant)>,
    tx: mpsc::Sender<Packet>,
}

pub struct CheckTimer<'a>(&'a Ticket, Instant);

impl Drop for CheckTimer<'_> {
    fn drop(&mut self) {
        if self.0.check.set((self.1, Instant::now())).is_err() {
            eprintln!("Q4_CLOCK INCONCLUSIVE duplicate coordinator check");
        }
    }
}

pub(crate) fn us(start: Instant, end: Instant) -> f64 {
    (end - start).as_secs_f64() * 1e6
}

impl Ticket {
    pub fn check_timer(&self) -> CheckTimer<'_> {
        CheckTimer(self, Instant::now())
    }
    pub(crate) fn since_dispatch(&self) -> f64 {
        us(self.start, Instant::now())
    }
    pub(crate) fn finish(
        &self,
        next: &Ticket,
        rank: usize,
        short: bool,
        data: Reading,
        worker: Worker,
    ) -> Result<()> {
        ensure!(next.id == self.id + 1, "round clock lost a dispatch");
        // A request boundary includes arbitrary time with no submitted work.
        // A refused round in between, one with copied guesses for example,
        // would be counted as part of this one.
        if self.chat != next.chat || self.refused != next.refused || self.id < 8 {
            return Ok(());
        }
        ensure!(
            (1..=self.rows).contains(&(next.kv - self.kv)),
            "round clock skipped KV steps"
        );
        let &(begin, end) = self
            .check
            .get()
            .ok_or_else(|| anyhow::anyhow!("round clock missing check"))?;
        self.tx
            .send(Packet {
                id: self.id,
                chat: self.chat,
                kv: self.kv,
                rank,
                short,
                data,
                worker,
                wall: us(self.start, next.start),
                check: us(begin, end),
                after: us(end, next.start),
            })
            .map_err(|_| anyhow::anyhow!("round clock report failed"))
    }
}

pub(crate) struct Nodes {
    pub names: Arc<Vec<String>>,
    pub times: Vec<f32>,
}

pub(crate) struct Measurement {
    /// Alternating graph and gap, from draft start to next draft start.
    pub spans: [f64; 8],
    pub gpu: f64,
    pub drained: f64,
    /// Dispatch to worker, setup, PLE before fence, fence, PLE after fence.
    pub host: [f64; 5],
    /// Draft IDs, verify IDs (rank zero only) on the copy stream.
    pub copies: [f64; 2],
}

pub(crate) enum Reading {
    Bare,
    Drain,
    Outer(Measurement),
    Cut(Measurement, [Nodes; 3]),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Worker {
    pub dispatch_to_worker: f64,
    pub dispatch_to_tail: f64,
    pub previous_read: f64,
    pub next_worker: f64,
    pub next_draft: f64,
}

struct Packet {
    worker: Worker,
    id: u64,
    chat: u64,
    kv: i32,
    rank: usize,
    short: bool,
    data: Reading,
    wall: f64,
    check: f64,
    after: f64,
}

fn closes(reference: f64, estimate: f64) -> bool {
    reference.is_finite()
        && reference > 0.0
        && estimate.is_finite()
        && (estimate - reference).abs() <= reference * 0.03
}

// Work is the common span. The excess is an estimate of waiting from
// rank skew. Polling common to all participants remains in the common span.
fn peers(elapsed: [f64; 4], pair: bool) -> (f64, f64) {
    let a = elapsed[0].min(elapsed[1]);
    let b = elapsed[2].min(elapsed[3]);
    let common = if pair { (a + b) * 0.5 } else { a.min(b) };
    (common, elapsed.iter().sum::<f64>() * 0.25 - common)
}

#[cfg(test)]
#[path = "round_clock_tests.rs"]
mod tests;

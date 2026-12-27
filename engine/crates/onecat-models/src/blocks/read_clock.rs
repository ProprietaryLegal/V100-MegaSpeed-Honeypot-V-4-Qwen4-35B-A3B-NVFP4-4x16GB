// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Eager, whole-chunk measurements. No event crosses a rank or survives a
//! sleep/wake. The next chunk never pays for reading a previous event.
use crate::StepInput;
use anyhow::{Context, Result, ensure};
use onecat_ops::{Event, OnecatStream, Session, mem::MmapReadOnly};
use onecat_plan::switches::ReadMode;
use std::{
    cell::{Cell, RefCell},
    sync::{Arc, Mutex},
    time::Instant,
};

mod report;
use Part::*;
use report::report;

const ROWS: i32 = 4096;
const TARGETS: [i32; 4] = [0, 60_000, 120_000, 230_000];
const EVENTS: usize = 1024;

fn selected(start: i32, n: i32, end: i32, last: bool) -> Option<i32> {
    if last || n != ROWS || start.checked_add(n) != Some(end) {
        return None;
    }
    TARGETS.into_iter().find(|&p| p / ROWS * ROWS == start)
}

pub struct ReadClock {
    mode: ReadMode,
    table: Arc<MmapReadOnly>,
}

impl ReadClock {
    pub(crate) fn new(mode: ReadMode, table: Arc<MmapReadOnly>) -> Self {
        eprintln!("ONECAT_Q4_READ_CLOCK=1 mode={mode:?} tp4 dcp2 chunk=4096");
        Self { mode, table }
    }

    pub fn start(&self, input: &StepInput) -> Option<Ticket> {
        if input.is_pure_decode || input.num_seqs != 1 || !self.table.is_locked() {
            return None;
        }
        let start = *input.positions.first()?;
        let target = selected(
            start,
            input.num_tokens,
            input.max_kv_len,
            !input.logit_token_indices.is_empty(),
        )?;
        Some(Ticket {
            target,
            start,
            pages: input.max_blocks_per_seq,
            mode: self.mode,
            ranks: Mutex::new(Vec::with_capacity(4)),
            sent: Instant::now(),
        })
    }
}

/// Every worker gets the same ticket as part of the existing shared dispatch.
pub struct Ticket {
    pages: i32,
    target: i32,
    start: i32,
    mode: ReadMode,
    ranks: Mutex<Vec<Row>>,
    sent: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Part {
    Start,
    Setup,
    WordLookup,
    WordSubmit,
    EmbedLookup,
    EmbedReduce,
    Embed,
    Gate(usize),
    WordWait,
    WordMix,
    Tap,
    Hc,
    HcGather,
    HcReduce,
    AllReduce,
    GdnIn,
    Recurrent,
    GdnOut,
    AttentionIn,
    Keys,
    IndexPrep,
    IndexScore,
    IndexTop,
    IndexGather,
    QueryExchange,
    Pages,
    ReturnExchange,
    Combine,
    AttentionOut,
    Router,
    Shared,
    Experts,
    State,
    ContextKv,
}

/// Adjacent marks on the main stream. On a bare dispatch there is no
/// recorder. On graph paths the view is inactive even with this clock on.
#[derive(Clone, Copy, Default)]
pub(crate) struct Trace<'a>(Option<&'a Recorder>);

impl<'a> Trace<'a> {
    #[inline]
    pub(crate) fn active(r: Option<&'a Recorder>) -> Self {
        Self(r.filter(|r| r.active.get()))
    }
    #[inline]
    pub(crate) fn end(self, part: Part, stream: OnecatStream) -> Result<()> {
        if let Some(r) = self.0 {
            r.mark(part, stream)?;
        }
        Ok(())
    }
    pub(crate) fn upload(
        self,
        stream: OnecatStream,
        submit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let Some(r) = self.0 else { return submit() };
        r.copy[0].record(stream)?;
        submit()?;
        r.copy[1].record(stream)?;
        r.copied.set(true);
        Ok(())
    }
}

struct Cut {
    workspace: usize,
    gpu: f64,
    copy: f64,
    lookup: f64,
    ahead: f64,
    parts: Vec<(Part, f64)>,
}

struct Row {
    rank: usize,
    dispatch: f64,
    done: f64,
    cut: Option<Cut>,
}

pub struct Recorder {
    workspace: usize,
    events: Vec<Event>,
    copy: [Event; 2],
    copied: Cell<bool>,
    active: Cell<bool>,
    marks: RefCell<Vec<(Part, Instant)>>,
    ahead: Cell<Option<(Instant, Instant)>>,
}

impl Recorder {
    pub(crate) fn allocate(
        mode: ReadMode,
        sess: &Session,
        workspace: usize,
    ) -> Result<Option<Box<Self>>> {
        if mode != ReadMode::Parts {
            return Ok(None);
        }
        let event = || Event::new(sess, true);
        let events = (0..EVENTS - 2)
            .map(|_| event())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Some(Box::new(Self {
            workspace,
            events,
            copy: [event()?, event()?],
            active: Cell::new(false),
            copied: Cell::new(false),
            marks: RefCell::new(Vec::with_capacity(EVENTS - 2)),
            ahead: Cell::new(None),
        })))
    }

    fn mark(&self, part: Part, stream: OnecatStream) -> Result<()> {
        let mut marks = self.marks.borrow_mut();
        let event = self
            .events
            .get(marks.len())
            .context("read clock exceeded plan")?;
        event.record(stream)?;
        marks.push((part, Instant::now()));
        Ok(())
    }

    pub fn cancel(&self) {
        self.active.set(false);
    }
    pub fn before_context(&self, stream: OnecatStream) -> Result<()> {
        Trace::active(Some(self)).end(State, stream)
    }
    pub fn after_context(&self, stream: OnecatStream) -> Result<()> {
        Trace::active(Some(self)).end(ContextKv, stream)
    }
    pub fn set_ahead(&self, start: Instant) {
        self.ahead.set(Some((start, Instant::now())));
    }
    fn read(&self) -> Result<Cut> {
        let marks = self.marks.borrow();
        ensure!(
            self.copied.get()
                && marks.len() >= 2
                && marks[0].0 == Start
                && marks.last().is_some_and(|m| m.0 == ContextKv),
            "incomplete read-clock marks"
        );
        let events = &self.events[..marks.len()];
        let elapsed = |a: &Event, b: &Event| -> Result<f64> {
            let us = f64::from(Event::elapsed_us(a, b)?);
            ensure!(us.is_finite() && us >= 0., "invalid read event {us}");
            Ok(us)
        };
        let mut parts = Vec::with_capacity(events.len() - 1);
        let mut lookup = None;
        for (e, m) in events.windows(2).zip(marks.windows(2)) {
            parts.push((m[1].0, elapsed(&e[0], &e[1])?));
            if m[1].0 == WordLookup {
                lookup = Some(us(m[0].1, m[1].1));
            }
        }
        let (a, b) = self.ahead.get().context("no next word lookup")?;
        Ok(Cut {
            workspace: self.workspace,
            gpu: elapsed(&events[0], &events[events.len() - 1])?,
            copy: elapsed(&self.copy[0], &self.copy[1])?,
            lookup: lookup.context("no current word lookup")?,
            ahead: us(a, b),
            parts,
        })
    }
}

fn us(a: Instant, b: Instant) -> f64 {
    (b - a).as_secs_f64() * 1e6
}

impl Ticket {
    pub fn begin(&self, clock: Option<&Recorder>, stream: OnecatStream) -> Result<Instant> {
        let arrival = Instant::now();
        ensure!(
            clock.is_some() == (self.mode == ReadMode::Parts),
            "wrong rank clock"
        );
        if let Some(r) = clock {
            ensure!(!r.active.replace(true), "nested chunk");
            r.marks.borrow_mut().clear();
            r.copied.set(false);
            r.ahead.set(None);
            r.mark(Start, stream)?;
        }
        Ok(arrival)
    }

    /// Called immediately after the existing stream_sync. No queries, reads,
    /// printing or aggregation are inside the measured wall interval.
    pub fn finish(&self, rank: usize, clock: Option<&Recorder>, arrival: Instant) -> Result<()> {
        let done = Instant::now();
        let cut = if let Some(r) = clock {
            ensure!(r.active.replace(false), "inactive read clock");
            Some(r.read()?)
        } else {
            None
        };
        let row = Row {
            rank,
            dispatch: us(self.sent, arrival),
            done: us(self.sent, done),
            cut,
        };
        let mut ranks = self
            .ranks
            .lock()
            .map_err(|_| anyhow::anyhow!("read clock rank lock"))?;
        ensure!(
            rank < 4 && ranks.iter().all(|p| p.rank != rank),
            "duplicate or invalid reader {rank}"
        );
        ranks.push(row);
        if ranks.len() == 4 {
            ranks.sort_by_key(|p| p.rank);
            match report(self, &ranks) {
                Ok(v) => eprintln!("Q4_READ {v}"),
                Err(e) => eprintln!("Q4_READ INCONCLUSIVE target={} {e:#}", self.target),
            }
        }
        Ok(())
    }
}

// Split the mean, never the sum over devices. Common polling, local math
// fused into HC and link service are inseparable here.
fn divide(part: Part, t: [f64; 4]) -> (f64, f64) {
    let mean = t.iter().sum::<f64>() * 0.25;
    let a = t[0].min(t[1]);
    let b = t[2].min(t[3]);
    let common = match part {
        QueryExchange | ReturnExchange => (a + b) * 0.5,
        EmbedReduce | HcGather | HcReduce | AllReduce | IndexGather => a.min(b),
        _ => mean,
    };
    (common, mean - common)
}

// A complete 4096-row path for the served TP4 profile. Allow subchunks
// for the index scratch and the five causal taps, checked separately.
fn layer_ok(i: usize, p: &[Part]) -> bool {
    let mut parts = p.iter().copied();
    let mut take = |expected| parts.next() == Some(expected);
    let mix = if i == 0 {
        &[Hc][..]
    } else {
        &[Hc, HcGather][..]
    };
    if !mix.iter().copied().all(&mut take) {
        return false;
    }
    if matches!(i, 20 | 24 | 28 | 32 | 36) && !take(Tap) {
        return false;
    }
    if i % 4 == 3 {
        if ![AttentionIn, Keys, IndexPrep, IndexScore, IndexTop]
            .into_iter()
            .all(&mut take)
        {
            return false;
        }
        let mut rest = parts.by_ref().peekable();
        while rest.peek() == Some(&IndexScore) {
            rest.next();
            if rest.next() != Some(IndexTop) {
                return false;
            }
        }
        return rest.eq([
            IndexGather,
            QueryExchange,
            Pages,
            ReturnExchange,
            Combine,
            AttentionOut,
            HcReduce,
            Hc,
            HcGather,
            Router,
            Shared,
            Experts,
            HcReduce,
        ]);
    }
    if ![GdnIn, Recurrent, GdnOut].into_iter().all(&mut take) {
        return false;
    }
    if i == 0 {
        parts.eq([AllReduce, Hc, Router, Shared, Experts, AllReduce, Hc])
    } else {
        parts.eq([HcReduce, Hc, HcGather, Router, Shared, Experts, HcReduce])
    }
}

#[cfg(test)]
#[path = "read_clock_tests.rs"]
mod tests;

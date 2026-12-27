// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::types::DFlash2State;
use crate::blocks::{
    BucketedGraphRunner,
    round_clock::{Arm, Measurement, Nodes, Reading, Ticket, Worker, us},
};
use anyhow::{Result, ensure};
use onecat_ops::{Event, GraphCache, OnecatStream, Session};
use std::{sync::Arc, time::Instant};

#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Point {
    Draft,
    AfterDraft,
    Layer0,
    AfterLayer0,
    Tail,
    AfterTail,
    Sync,
    AfterSync,
    DraftCopy,
    DraftCopied,
    VerifyCopy,
    VerifyCopied,
    Metadata,
}

struct Frame([Event; 13]);

impl Frame {
    fn new(sess: &Session) -> Result<Self> {
        let event = || Event::new(sess, true);
        Ok(Self([
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
            event()?,
        ]))
    }

    fn read(&self, next: &Self, host: [f64; 5], rank: usize) -> Result<Measurement> {
        let e = &self.0;
        let mut spans = [0.; 8];
        for (dst, ends) in spans.iter_mut().zip(e[..8].windows(2)) {
            *dst = Event::elapsed_us(&ends[0], &ends[1])? as f64;
        }
        spans[7] = Event::elapsed_us(&e[7], &next.0[0])? as f64;
        let gpu = Event::elapsed_us(&e[0], &next.0[0])? as f64;
        let copies = [
            Event::elapsed_us(&e[8], &e[9])? as f64,
            if rank == 0 {
                Event::elapsed_us(&e[10], &e[11])? as f64
            } else {
                0.
            },
        ];
        // Same device and time origin across streams. The interval is
        // empty when the next upload overlaps the preceding sync.
        let sync_end = f64::from(Event::elapsed_us(&e[0], &e[7])?);
        let completed = if rank == 0 {
            sync_end.max(f64::from(Event::elapsed_us(&e[0], &e[11])?))
        } else {
            sync_end
        };
        let ready = f64::from(Event::elapsed_us(&e[0], &next.0[12])?);
        ensure!(
            ready.is_finite() && completed.is_finite(),
            "invalid drain event"
        );
        Ok(Measurement {
            drained: (ready - completed).max(0.),
            spans,
            gpu,
            host,
            copies,
        })
    }
}

#[derive(Default)]
struct Labels(Arc<Vec<String>>);

impl Labels {
    fn read(&mut self, cache: &GraphCache, key: u64) -> Result<Nodes> {
        let times = cache.read_times(key, &mut self.0)?;
        Ok(Nodes {
            names: self.0.clone(),
            times,
        })
    }
}

pub(super) struct RankClock {
    current: Frame,
    last: Frame,
    pending: Option<Pending>,
    draft: Labels,
    l0: Labels,
    tail: [Labels; 2],
}

struct Pending {
    worker: Worker,
    ticket: Arc<Ticket>,
    short: bool,
    host: [f64; 5],
    draft_key: u64,
    sub_key: usize,
}

pub(super) struct Lap<'a> {
    worker: Worker,
    clock: &'a mut RankClock,
    ticket: &'a Arc<Ticket>,
    host: [f64; 5],
    ple: Option<Instant>,
    short: bool,
}

impl RankClock {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            current: Frame::new(sess)?,
            last: Frame::new(sess)?,
            pending: None,
            draft: Labels::default(),
            l0: Labels::default(),
            tail: Default::default(),
        })
    }

    pub(super) fn begin<'a>(&'a mut self, ticket: &'a Arc<Ticket>) -> Lap<'a> {
        let mut host = [0.; 5];
        host[0] = ticket.since_dispatch();
        Lap {
            worker: Worker {
                dispatch_to_worker: host[0],
                ..Worker::default()
            },
            clock: self,
            ticket,
            host,
            ple: None,
            short: false,
        }
    }
}

impl Lap<'_> {
    pub(super) fn mark(&mut self, p: Point, s: OnecatStream) -> Result<()> {
        if self.ticket.arm.measures()
            || (matches!(p, Point::Draft | Point::Metadata) && self.ticket.arm == Arm::Drain)
        {
            if matches!(p, Point::Draft) {
                self.host[1] = self.ticket.since_dispatch() - self.host[0];
            }
            self.clock.current.0[p as usize].record(s)?;
        }
        Ok(())
    }

    pub(super) fn draft(&mut self, cache: &GraphCache, key: u64, s: OnecatStream) -> Result<()> {
        self.mark(Point::Draft, s)?;
        if self.ticket.arm == Arm::Cut {
            cache.launch_timed(key, s)?;
        } else {
            cache.launch(key, s)?;
        }
        self.mark(Point::AfterDraft, s)
    }

    pub(super) fn target(
        &mut self,
        runner: &BucketedGraphRunner,
        key: usize,
        s: OnecatStream,
        short: Option<bool>,
    ) -> Result<()> {
        let (before, after) = if let Some(short) = short {
            self.short = short;
            self.worker.dispatch_to_tail = self.ticket.since_dispatch();
            (Point::Tail, Point::AfterTail)
        } else {
            (Point::Layer0, Point::AfterLayer0)
        };
        self.mark(before, s)?;
        if self.ticket.arm == Arm::Cut {
            runner.cache().launch_timed(runner.key_for(key), s)?;
        } else {
            runner.launch_bucket(key, s)?;
        }
        self.mark(after, s)
    }

    pub(super) fn ple_begin(&mut self) {
        self.ple = Some(Instant::now());
    }
    pub(super) fn ple_mark(&mut self, i: usize) -> Result<()> {
        let now = Instant::now();
        self.host[i] = us(
            self.ple
                .replace(now)
                .ok_or_else(|| anyhow::anyhow!("missing PLE start"))?,
            now,
        );
        Ok(())
    }

    // Called after queuing this round's target, sync and result copy. The
    // existing draft-ID fence has already observed this draft's start, and
    // therefore last round's sync end. Never add a host or stream wait.
    pub(super) fn rotate(
        self,
        rank: usize,
        df: &DFlash2State,
        cache: &GraphCache,
        draft_key: u64,
        sub_key: usize,
    ) -> Result<()> {
        let c = self.clock;
        let mut worker = self.worker;
        let read_start = Instant::now();
        if let Some(p) = c.pending.take() {
            let measurement = || c.last.read(&c.current, p.host, rank);
            let data = match p.ticket.arm {
                Arm::Bare => Reading::Bare,
                Arm::Drain => Reading::Drain,
                Arm::Outer => Reading::Outer(measurement()?),
                Arm::Cut => {
                    let zero = &df.verify_l0_graphs;
                    let tail = if p.short {
                        &df.short_verify_l1_39_graphs
                    } else {
                        &df.long_verify_l1_39_graphs
                    };
                    let nodes = [
                        c.draft.read(cache, p.draft_key)?,
                        c.l0.read(zero.cache(), zero.key_for(p.sub_key))?,
                        c.tail[usize::from(p.short)].read(tail.cache(), tail.key_for(p.sub_key))?,
                    ];
                    Reading::Cut(measurement()?, nodes)
                }
            };
            // The gap after sync extends into the next dispatch. Its draft
            // marker is already recorded on every measured successor.
            let completed = Worker {
                next_worker: self.host[0],
                next_draft: self.host[0] + self.host[1],
                ..p.worker
            };
            p.ticket
                .finish(self.ticket, rank, p.short, data, completed)?;
            // This work is charged to the round in which it actually runs.
            worker.previous_read = us(read_start, Instant::now());
        }
        std::mem::swap(&mut c.current, &mut c.last);
        c.pending = Some(Pending {
            worker,
            ticket: self.ticket.clone(),
            short: self.short,
            host: self.host,
            draft_key,
            sub_key,
        });
        Ok(())
    }
}

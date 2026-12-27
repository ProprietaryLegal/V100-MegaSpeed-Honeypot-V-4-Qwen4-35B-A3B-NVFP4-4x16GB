// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One producer and one consumer per cut. Only the controller can
//! dispatch. A worker has no dependency on another worker's mailbox.
use anyhow::{Context, Result, ensure};
use onecat_models::{
    StepInput,
    qwen4_moe::{
        Qwen4MoeRank,
        pp4::{Boundary, Crossing, Transfer, history_bytes, kv_bytes},
    },
};
use onecat_ops::Session;
use std::collections::VecDeque;
use std::sync::{
    atomic::Ordering,
    mpsc::{Sender, channel},
};
use std::time::Instant;

use super::timing::{Sample, Timeline};
use super::{
    Cancelled, Chat, Key,
    flow::{Flow, Id},
    stage::Job,
};

/// One byte region per worker for history, four global layer ranges
/// for KV. Flattening the history regions yields the same TP1 order.
#[derive(Default, PartialEq, Eq)]
pub struct ChunkState {
    pub history: Vec<Vec<u8>>,
    pub kv: Vec<Vec<u8>>,
    pub token: i32,
}

pub(super) enum Observations<'a> {
    Ordinary,
    Proof(&'a mut Vec<ChunkState>),
    Final(&'a mut Vec<ChunkState>),
    Interrupt,
}

pub(super) struct Chunk {
    pub id: Id,
    pub start: usize,
    pub key: Key,
    pub tokens: Vec<i32>,
    pub last: bool,
    pub packet: Option<Boundary>,
    pub proof: bool,
    pub origin: Instant,
}

pub(super) struct Complete {
    id: Id,
    key: Key,
    output: Transfer<i32>,
    pub(super) sample: Sample,
    snapshot: Option<Snapshot>,
}

pub(super) struct Snapshot {
    history: Vec<u8>,
    kv: Vec<Vec<u8>>,
}

impl Snapshot {
    pub(super) fn read(
        rank: &Qwen4MoeRank,
        sess: &Session,
        input: &StepInput,
        stage: usize,
        last: bool,
        oracle: bool,
    ) -> Result<Self> {
        let history = rank.pp4_history(sess, input.state_slots[0])?;
        let stages = if oracle { 0..4 } else { stage..stage + 1 };
        let mut kv = Vec::new();
        let rows = input.num_tokens as usize;
        let pos = input.max_kv_len as usize - rows;
        let mut total = 0;
        for s in stages {
            let region = rank.pp4_kv(sess, s, input, last)?;
            ensure!(
                region.len() == kv_bytes(s, pos, rows, last)?,
                "PP4 incomplete stage {s} live KV"
            );
            kv.push(region);
            total += history_bytes(s)?;
        }
        ensure!(total == history.len(), "PP4 incomplete recurrent history");
        Ok(Self { history, kv })
    }
}

impl Chunk {
    pub fn execute(
        self,
        sess: &Session,
        rank: &mut Qwen4MoeRank,
        step: &StepInput,
        oracle: bool,
        started: std::time::Duration,
    ) -> Result<Complete> {
        let mut crossing = Crossing::default();
        let output = rank.pp4_chunk(sess, step, self.packet, Some(&mut crossing))?;
        let model_end = self.origin.elapsed();
        let snapshot = if self.proof {
            Some(Snapshot::read(
                rank,
                sess,
                step,
                self.id.stage,
                self.last,
                oracle,
            )?)
        } else {
            None
        };
        let sample = Sample {
            start: started,
            model_end,
            end: self.origin.elapsed(),
            crossing,
            rows: self.tokens.len(),
        };
        Ok(Complete {
            id: self.id,
            key: self.key,
            output,
            sample,
            snapshot,
        })
    }
}

// A panic unwinds the only outstanding reply. Wake the event loop even
// if its other senders are still alive. Normal failures retain their cause.
pub(super) struct Receipt(Option<Sender<Result<Complete>>>);
impl Receipt {
    pub fn finish(mut self, event: Result<Complete>) -> Result<()> {
        self.0
            .take()
            .context("double PP4 completion")?
            .send(event)
            .map_err(|_| anyhow::anyhow!("PP4 prompt coordinator closed"))
    }
}
impl Drop for Receipt {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(Err(anyhow::anyhow!("PP4 worker lost during prompt")));
        }
    }
}

impl Chat<'_> {
    pub(super) fn final_state(
        &self,
        prompt: usize,
        ids: &[u32],
        emitted: usize,
    ) -> Result<ChunkState> {
        let mut state = ChunkState {
            token: *ids.last().context("no committed answer")? as i32,
            ..ChunkState::default()
        };
        for port in &self.pipe.ports {
            let super::Reply::State(mut snap) = port.call(
                self.key,
                Job::Inspect {
                    prompt,
                    ids: ids.to_vec(),
                    emitted,
                },
            )?
            else {
                anyhow::bail!("missing PP4 final state");
            };
            state.history.push(snap.history);
            state.kv.append(&mut snap.kv);
        }
        Ok(state)
    }
    pub(super) fn pipeline(&self, ids: &[u32], mode: &mut Observations<'_>) -> Result<i32> {
        let origin = Instant::now();
        let stages = self.pipe.ports.len();
        let ranges = super::prefix::spans(self.cached, ids.len(), self.pipe.prefix);
        let chunks = ranges.len();
        let mut flow = Flow::new(stages, chunks)?;
        let proof = matches!(mode, Observations::Proof(_));
        let mut states: Vec<_> = if proof {
            (0..chunks).map(|_| ChunkState::default()).collect()
        } else {
            Vec::new()
        };
        let mut clock = Timeline::new(stages);
        let mut queue: [VecDeque<(usize, Boundary)>; 3] =
            std::array::from_fn(|_| VecDeque::with_capacity(2));
        let (tx, rx) = channel();
        let mut token = None;
        let mut heads = 0;
        loop {
            if self.cancel.load(Ordering::Acquire) {
                flow.cancel();
            }
            while let Some(id) = flow.dispatch() {
                let Id { stage, chunk } = id;
                let packet = if stage == 0 {
                    None
                } else {
                    let (i, packet) = queue[stage - 1]
                        .pop_front()
                        .context("PP4 missing chunk input")?;
                    ensure!(i == chunk, "PP4 input {i} for chunk {chunk}");
                    Some(packet)
                };
                let start = ranges[chunk].start;
                let end = ranges[chunk].end;
                let tokens = ids[start..end].iter().map(|&id| id as i32).collect();
                let work = Chunk {
                    id,
                    start,
                    key: self.key,
                    tokens,
                    last: end == ids.len(),
                    packet,
                    proof,
                    origin,
                };
                self.pipe.ports[stage]
                    .send(self.key, Job::Chunk(work, Receipt(Some(tx.clone()))))?;
                if self.cancel.load(Ordering::Acquire) {
                    flow.cancel();
                }
            }
            if !flow.busy() {
                break;
            }
            let done = rx.recv().context("no PP4 completion")??;
            let Id { stage, chunk } = done.id;
            ensure!(done.key == self.key, "PP4 completion for wrong generation");
            flow.complete(done.id)?;
            clock.push(done.id, done.sample)?;
            if let Some(mut part) = done.snapshot {
                let state = &mut states[chunk];
                ensure!(state.history.len() == stage, "crossed history regions");
                state.history.push(part.history);
                state.kv.append(&mut part.kv);
            }
            match done.output {
                Transfer::Relay(packet) => {
                    let plan = self.pipe.chunks.context("unplanned PP4 host crossing")?;
                    ensure!(
                        stage + 1 < stages
                            && packet.payload_bytes() <= plan.packet_bytes[stage]
                            && queue[stage].len() < plan.buffers_per_cut,
                        "PP4 cut {stage} exceeds host plan"
                    );
                    queue[stage].push_back((chunk, packet));
                }
                Transfer::Final(id) => {
                    ensure!(
                        stage + 1 == stages && heads == chunk,
                        "PP4 wrong chunk head"
                    );
                    if let Some(charge) = self.on_chunk {
                        charge(ranges[chunk].len());
                    }
                    heads += 1;
                    token = Some(id);
                    if proof {
                        states[chunk].token = id;
                    }
                    if matches!(mode, Observations::Interrupt) && heads == 2 && heads < chunks {
                        self.cancel.store(true, Ordering::Release);
                    }
                }
            }
        }
        let elapsed = origin.elapsed();
        if self.cancel.load(Ordering::Acquire) {
            if matches!(mode, Observations::Interrupt) {
                ensure!(
                    heads >= 2 && heads < chunks,
                    "INCONCLUSIVE: cancellation missed prompt"
                );
                println!("pp4_cancel completed_heads={heads} chunks={chunks} outstanding=0");
            }
            return Err(Cancelled.into());
        }
        ensure!(
            flow.finished() && heads == chunks && queue.iter().all(VecDeque::is_empty),
            "PP4 stalled prompt"
        );
        clock.report(elapsed, flow.high_water, proof)?;
        if let Observations::Proof(dst) = mode {
            **dst = states;
        }
        token.context("PP4 head omitted last chunk")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pp4_unfinished_worker_delivers_an_error() {
        let (tx, rx) = channel();
        drop(Receipt(Some(tx.clone())));
        assert!(matches!(rx.try_recv(), Ok(Err(_))));
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Each rank owns its CUDA context, mutable scratch and sequence state.
//! Channels are stage-local. The coordinator only orders dependencies
//! within a request. There are no worker-to-worker barriers.
use super::{
    overlap::Overlap,
    regions::{Region, regions},
};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::thread::{Builder, JoinHandle};

use super::pipeline::{Chunk, Complete, Receipt, Snapshot};
use super::prefix::{Bank, Stamp};
use super::{Checkpoint, Cursor, Key, Phase, Place, Round, decide};
use crate::engine::sampler::pp4::{Draw, Head, Single};
use crate::request::TokenLogprobInfo;
use anyhow::{Context, Result, bail, ensure};
use onecat_models::qwen4_moe::{
    Qwen4MoeRank,
    pp4::{Boundary, Replay, Transfer, Verify},
};
use onecat_models::{ModelRunner, MtpSyncInput, start_rank_sidecar_prefetch};
use onecat_ops::{GraphCache, Session, linear::load_gemm_code, mem};
use onecat_plan::{ModelConfig, SM70ExecutionPlan, qwen4_pp::stage_dir};
use onecat_weights::{LoadOptions, WeightArena};

pub(super) enum Job {
    Chunk(Chunk, Receipt),
    Start {
        first_page: usize,
        hit: Option<Stamp>,
        initial: Option<Single>,
        draw: Option<Draw>,
    },
    First,
    Decode {
        anchor: i32,
        sample: Single,
        packet: Option<Boundary>,
    },
    Seal(usize),
    LastSample {
        anchor: i32,
        prior: Option<usize>,
        packet: Option<Boundary>,
    },
    Prompt {
        pos: usize,
        tokens: Vec<i32>,
        last: bool,
        packet: Option<Boundary>,
    },
    Save(Checkpoint),
    Propose,
    Verify {
        drafts: [i32; 7],
        packet: Option<Boundary>,
        remaining: usize,
    },
    Oracle {
        remaining: usize,
    },
    Commit {
        n: usize,
        expected: Cursor,
    },
    Inspect {
        prompt: usize,
        ids: Vec<u32>,
        emitted: usize,
    },
    Release,
}

pub(super) enum Reply {
    Ack,
    Sealed(Vec<Stamp>),
    Token(i32),
    Sample(i32, Option<TokenLogprobInfo>),
    Relay(Boundary),
    Guesses([i32; 7]),
    Decision(Round),
    State(Snapshot),
}

struct Live {
    first_page: usize,
    page: Cursor,
    phase: Phase,
    pending: Option<usize>,
    replay: Replay,
    initial: Option<Single>,
    first: Option<(i32, Option<TokenLogprobInfo>)>,
    draw: Option<Draw>,
}

impl Live {
    // The next prompt on this stage may overwrite logits before this
    // controller retrieves its reply. Sample here on the model thread.
    fn ready(
        &mut self,
        sess: &Session,
        rank: &mut Qwen4MoeRank,
        sampler: Option<&Head>,
    ) -> Result<()> {
        self.phase = Phase::Ready;
        if let Some(head) = sampler {
            self.first = match (self.initial.take(), &self.draw) {
                (Some(s), None) => Some(head.single(sess, rank, &s)?),
                (None, Some(d)) => Some((head.standard(sess, rank, d, None)?, None)),
                (None, None) => None,
                _ => bail!("conflicting PP4 sampling modes"),
            };
        }
        Ok(())
    }
}

struct Stage<'a> {
    sess: &'a Session,
    rank: Qwen4MoeRank,
    oracle: Option<GraphCache>,
    slots: Vec<Place<Live>>,
    cache: Vec<Bank>,
    regions: Vec<Region>,
    overlap: Option<Arc<Overlap>>,
    eos: &'a [i32],
    head: bool,
    index: usize,
    sampler: Option<Head>,
}

impl Stage<'_> {
    fn chunk(&mut self, key: Key, work: Chunk) -> Result<Complete> {
        let started = work.origin.elapsed();
        let context = self
            .regions
            .get(key.slot)
            .context("unknown PP4 chunk slot")?
            .context;
        let live = self
            .slots
            .get_mut(key.slot)
            .context("unknown chunk slot")?
            .get(key)?;
        ensure!(
            work.key == key
                && matches!(live.phase, Phase::Prompt)
                && live.page.base == work.start
                && (1..=4096).contains(&work.tokens.len()),
            "out-of-order PP4 chunk {:?}",
            work.id
        );
        let step = live
            .page
            .prompt(key, live.first_page, &work.tokens, context)?;
        let last = work.last;
        let origin = work.origin;
        let mut result = work.execute(
            self.sess,
            &mut self.rank,
            &step,
            self.oracle.is_some(),
            started,
        )?;
        live.page.base += step.token_ids.len();
        self.cache[key.slot].save(&self.rank, self.sess, key, live.page)?;
        if last {
            live.ready(self.sess, &mut self.rank, self.sampler.as_ref())?;
        }
        result.sample.end = origin.elapsed();
        Ok(result)
    }

    fn handle(&mut self, key: Key, job: Job) -> Result<Reply> {
        let slot = self
            .slots
            .get_mut(key.slot)
            .context("PP4 slot outside plan")?;
        let region = self.regions.get(key.slot).context("missing PP4 region")?;
        let context = region.context;
        let sess = self.sess;
        let stream = sess.compute_stream();
        let rank = &mut self.rank;
        let bank = self
            .cache
            .get_mut(key.slot)
            .context("missing PP4 history bank")?;
        if let Job::Start {
            first_page,
            hit,
            initial,
            draw,
        } = job
        {
            ensure!(
                region.first_page == first_page
                    && first_page <= rank.usable_kv_blocks()
                    && rank.usable_kv_blocks() - first_page >= context.div_ceil(16),
                "PP4 page range outside stage"
            );
            slot.claim(
                key,
                Live {
                    first_page,
                    page: Cursor {
                        base: bank.restore(hit, rank, sess, key)?,
                        logical: key.history()[0],
                    },
                    phase: Phase::Prompt,
                    pending: None,
                    first: None,
                    initial: if self.head { initial } else { None },
                    replay: rank.pp4_replay()?,
                    draw,
                },
            )?;
            return Ok(Reply::Ack);
        }
        if matches!(job, Job::Release) {
            mem::stream_sync(stream)?;
            slot.take(key)?.replay.release(rank, &key.history())?;
            return Ok(Reply::Ack);
        }
        let live = slot.get(key)?;
        let phase = &mut live.phase;
        match job {
            Job::Start { .. } | Job::Release | Job::Chunk(..) => bail!("invalid PP4 transition"),
            Job::Prompt {
                pos,
                tokens,
                last,
                packet,
            } => {
                ensure!(
                    matches!(phase, Phase::Prompt) && pos == live.page.base,
                    "out-of-order PP4 chunk"
                );
                let step = live.page.prompt(key, live.first_page, &tokens, context)?;
                let result = rank.pp4_prefill(sess, &step, packet)?;
                live.page.base += tokens.len();
                bank.save(rank, sess, key, live.page)?;
                if last {
                    live.ready(sess, rank, self.sampler.as_ref())?;
                }
                Ok(match result {
                    Transfer::Relay(p) => Reply::Relay(p),
                    Transfer::Final(id) => Reply::Token(id),
                })
            }
            Job::First => {
                ensure!(
                    self.head && matches!(phase, Phase::Ready),
                    "PP4 draw before prompt"
                );
                let (id, lp) = live.first.take().context("PP4 missing initial draw")?;
                Ok(Reply::Sample(id, lp))
            }
            Job::Decode {
                anchor,
                sample,
                packet,
            } => {
                ensure!(
                    matches!(phase, Phase::Ready) && live.pending.is_none() && live.draw.is_none(),
                    "PP4 standard draw after speculation"
                );
                let step = live
                    .page
                    .last_sample(key, live.first_page, anchor, context)?;
                let output = rank.pp4_prefill(sess, &step, packet)?;
                live.page.base += 1;
                match output {
                    Transfer::Relay(p) => Ok(Reply::Relay(p)),
                    Transfer::Final(_) => {
                        let head = self
                            .sampler
                            .as_ref()
                            .context("missing PP4 standard sampler")?;
                        let (id, lp) = head.single(sess, rank, &sample)?;
                        Ok(Reply::Sample(id, lp))
                    }
                }
            }
            Job::LastSample {
                anchor,
                prior,
                packet,
            } => {
                ensure!(
                    matches!(phase, Phase::Ready),
                    "single-token sample before commit"
                );
                let draw = live.draw.as_ref().context("PP4 missing last draw")?;
                ensure!(prior == live.pending, "PP4 terminal prefix mismatch");
                if let Some(n) = live.pending.take() {
                    rank.pp4_after_commit(
                        sess,
                        &mut live.replay,
                        live.page.logical,
                        key.slot as i32,
                        n,
                    )?;
                }
                let step = live
                    .page
                    .last_sample(key, live.first_page, anchor, context)?;
                let output = rank.pp4_prefill(sess, &step, packet)?;
                let previous = live.page.base;
                live.page.base += 1;
                *phase = Phase::Finished;
                match output {
                    Transfer::Relay(p) => Ok(Reply::Relay(p)),
                    Transfer::Final(_) => {
                        let head = self.sampler.as_ref().context("missing terminal sampler")?;
                        Ok(Reply::Token(head.standard(
                            sess,
                            rank,
                            draw,
                            Some(previous),
                        )?))
                    }
                }
            }
            Job::Seal(end) => {
                ensure!(
                    matches!(phase, Phase::Ready | Phase::Finished) && end == live.page.base,
                    "PP4 cache length disagrees with the committed cursor"
                );
                if let Some(n) = live.pending.take() {
                    rank.pp4_after_commit(
                        sess,
                        &mut live.replay,
                        live.page.logical,
                        key.slot as i32,
                        n,
                    )?;
                }
                bank.save(rank, sess, key, live.page)?;
                Ok(Reply::Sealed(bank.stamps()))
            }
            Job::Save(cp) => {
                ensure!(key == cp.key, "wrong generation at PP4 checkpoint");
                phase.checkpoint(live.page, cp)?;
                Ok(Reply::Ack)
            }
            Job::Propose => {
                ensure!(
                    self.head && self.oracle.is_none(),
                    "wrong PP4 proposal owner"
                );
                let cp = phase.saved()?;
                let ids = rank.pp4_propose(sess, &cp.row(live.first_page, context)?)?;
                *phase = Phase::Proposed(cp, ids);
                Ok(Reply::Guesses(ids))
            }
            Job::Verify {
                drafts,
                packet,
                remaining,
            } => {
                ensure!(self.oracle.is_none(), "TP1 needs an unsplit round");
                let cp = phase.verify(self.head, drafts)?;
                let mut row = cp.row(live.first_page, context)?;
                row.materialize_logits = live.draw.is_some() && self.head;
                let started = self
                    .overlap
                    .as_ref()
                    .and_then(|clock| clock.start(self.index));
                let result = rank.pp4_verify(sess, &row, &mut live.replay, drafts, packet)?;
                if let (Some(clock), Some(start)) = (&self.overlap, started) {
                    clock.end(self.index, key, start)?;
                }
                match result {
                    Transfer::Relay(p) => {
                        phase.verified(None)?;
                        Ok(Reply::Relay(p))
                    }
                    Transfer::Final(output) => {
                        let ids = match (output, live.draw.as_ref()) {
                            (Verify::Greedy(ids), None) => ids,
                            (Verify::Logits, Some(draw)) => self
                                .sampler
                                .as_ref()
                                .context("missing PP4 sampler")?
                                .verified(sess, rank, draw, cp.page.base, &drafts)?,
                            _ => bail!("PP4 sampling mode changed during verify"),
                        };
                        let round = decide(drafts, ids, remaining, self.eos, false)?;
                        phase.verified(Some(round.emitted))?;
                        Ok(Reply::Decision(round))
                    }
                }
            }
            Job::Oracle { remaining } => {
                let cache = self.oracle.as_ref().context("unsplit TP1 only")?;
                let cp = phase.saved()?;
                let row = cp.row(live.first_page, context)?;
                let (d, v) = rank.execute_mtp_round(sess, None, cache, &row, None, stream)?;
                let drafts = d
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("expected seven TP1 guesses"))?;
                let ids = v
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("expected eight TP1 answers"))?;
                let round = decide(drafts, ids, remaining, self.eos, true)?;
                phase.verified(Some(round.emitted))?;
                Ok(Reply::Decision(round))
            }
            Job::Inspect {
                prompt,
                ids,
                emitted,
            } => {
                ensure!(
                    matches!(phase, Phase::Ready),
                    "PP4 inspection before commit"
                );
                ensure!(
                    live.pending.take() == Some(emitted),
                    "PP4 inspection checkpoint mismatch"
                );
                let input =
                    live.page
                        .committed(key.slot, live.first_page, prompt, &ids, context)?;
                rank.pp4_after_commit(
                    sess,
                    &mut live.replay,
                    live.page.logical,
                    key.slot as i32,
                    emitted,
                )?;
                Ok(Reply::State(Snapshot::read(
                    rank,
                    sess,
                    &input,
                    self.index,
                    true,
                    self.oracle.is_some(),
                )?))
            }
            Job::Commit { n, expected } => {
                let page = phase.commit(n)?;
                ensure!(page == expected, "PP4 KV cut or history slot differs");
                let index = (n - 1) as i32;
                if let Some(cache) = &self.oracle {
                    // DFlash2 has already launched context KV. Native sync
                    // consumes only the selected index and sequence slot.
                    let sync = MtpSyncInput {
                        num_seqs: 1,
                        mtp_steps: 7,
                        sync_tokens: vec![],
                        accept_indices: vec![index],
                        mtp_seq_slots: vec![key.slot as i32],
                        bucket_size: None,
                    };
                    rank.execute_mtp_sync(sess, None, cache, &sync, stream)?;
                } else {
                    live.replay.commit(rank, key.slot as i32, index)?;
                }
                live.page = page;
                live.pending = Some(n);
                Ok(Reply::Ack)
            }
        }
    }
}

fn worker(
    stage: usize,
    root: &Path,
    model: &ModelConfig,
    mut plan: SM70ExecutionPlan,
    jobs: Receiver<(Key, Job)>,
    replies: &[Sender<Result<Reply>>],
    overlap: Option<Arc<Overlap>>,
) -> Result<()> {
    let dir = stage_dir(root, stage);
    if let Some(budgets) = &plan.qwen4_stages {
        plan.vram = budgets[stage].clone();
    }
    let sess = Session::new(plan.devices[stage])?;
    sess.bind_thread()?;
    load_gemm_code(&sess, sess.compute_stream())?;
    if stage == 0 {
        start_rank_sidecar_prefetch(model, &dir, 0, plan.host_kv.total_host_ram_bytes);
    }
    let arena = WeightArena::load_rank(&sess, None, &dir, 0, 1, &LoadOptions::default())?;
    let mut rank = Qwen4MoeRank::new(&sess, arena, model, &plan, 0)?;
    rank.pp4_set_page_order()?;
    rank.pp4_check_draft()?;
    let oracle = if plan.pp_size == 1 {
        Some(GraphCache::new(&sess)?)
    } else {
        None
    };
    let mut local = Stage {
        sess: &sess,
        rank,
        oracle,
        slots: (0..plan.max_concurrency)
            .map(|_| Place::default())
            .collect(),
        cache: (0..plan.max_concurrency)
            .map(|_| Bank::new(plan.qwen4_chunks.and_then(|c| c.prefix)))
            .collect(),
        regions: if plan.pp_size == 1 {
            vec![Region {
                slot: 0,
                first_page: 0,
                context: plan.max_context,
            }]
        } else {
            regions(&plan)?
        },
        overlap,
        eos: &model.eos_token_ids,
        head: stage + 1 == plan.pp_size,
        index: stage,
        sampler: if plan.pp_size == 4 && stage == 3 {
            Some(Head::new(&sess)?)
        } else {
            None
        },
    };
    println!(
        "stage={stage} device={} usable_pages={} draft_owner={}",
        plan.devices[stage],
        local.rank.usable_kv_blocks(),
        local.head
    );
    replies[0]
        .send(Ok(Reply::Ack))
        .map_err(|_| anyhow::anyhow!("coordinator closed during PP4 startup"))?;
    for (key, job) in jobs {
        if let Job::Chunk(work, receipt) = job {
            let id = work.id;
            let event = local
                .chunk(key, work)
                .with_context(|| format!("PP4 {key:?} {id:?}"));
            let failed = event.is_err();
            receipt.finish(event)?;
            if failed {
                break;
            }
            continue;
        }
        let result = local
            .handle(key, job)
            .with_context(|| format!("PP4 {key:?}"));
        let failed = result.is_err();
        replies
            .get(key.slot)
            .context("unknown PP4 driver")?
            .send(result)
            .map_err(|_| anyhow::anyhow!("closed PP4 coordinator"))?;
        if failed {
            break;
        }
    }
    mem::stream_sync(sess.compute_stream())?;
    Ok(())
}

pub(super) struct Port {
    stage: usize,
    tx: SyncSender<(Key, Job)>,
    rx: Receiver<Result<Reply>>,
}

impl Port {
    pub(super) fn send(&self, key: Key, job: Job) -> Result<()> {
        self.tx
            .send((key, job))
            .map_err(|_| anyhow::anyhow!("PP4 stage {} offline", self.stage))
    }
    pub(super) fn read(&self) -> Result<Reply> {
        self.rx
            .recv()
            .with_context(|| format!("PP4 stage {} closed", self.stage))?
            .with_context(|| format!("PP4 stage {}", self.stage))
    }
    pub fn call(&self, key: Key, job: Job) -> Result<Reply> {
        self.send(key, job)?;
        self.read()
    }
}

// A driver owns exactly one reply channel per stage. The shared
// thread owner is dropped after the last driver closes its ports.
pub(super) struct Pipeline {
    pub ports: Vec<Port>,
    pub prefix: bool,
    pub chunks: Option<onecat_plan::qwen4_pp::ChunkPlan>,
    _workers: Arc<Workers>,
}
#[derive(Default)]
struct Workers {
    threads: Vec<JoinHandle<()>>,
}
impl Pipeline {
    pub fn start(root: &Path, model: &ModelConfig, plan: &SM70ExecutionPlan) -> Result<Self> {
        ensure!(plan.max_concurrency == 1, "single PP4 driver expected");
        Self::group(root, model, plan)?
            .pop()
            .context("missing PP4 driver")
    }
    pub fn group(root: &Path, model: &ModelConfig, plan: &SM70ExecutionPlan) -> Result<Vec<Self>> {
        let n = plan.max_concurrency;
        ensure!((1..=4).contains(&n), "invalid PP4 driver count");
        if let Some(cfg) = plan.qwen4_chunks {
            ensure!(
                plan.pp_size == 4
                    && [n, 2 * n].contains(&cfg.buffers_per_cut)
                    && cfg.added_device_bytes == 0
                    && cfg.host_bytes
                        == cfg.buffers_per_cut * cfg.packet_bytes.iter().sum::<usize>(),
                "invalid PP4 host allocation"
            );
        }
        let chunks = plan.qwen4_chunks.filter(|p| p.buffers_per_cut == 2 * n);
        let overlap = (n > 1).then(|| Arc::new(Overlap::default()));
        let mut workers = Workers::default();
        // On startup failure, drop all senders before joining workers.
        let mut clients: Vec<Vec<Port>> = (0..n).map(|_| Vec::new()).collect();
        for stage in 0..plan.pp_size {
            let (tx, jobs) = sync_channel(if n == 1 { 0 } else { n });
            let mut replies = Vec::with_capacity(n);
            for ports in &mut clients {
                let (reply, rx) = channel();
                replies.push(reply);
                ports.push(Port {
                    stage,
                    tx: tx.clone(),
                    rx,
                });
            }
            let plan = plan.clone();
            let root = root.to_owned();
            let model = model.clone();
            let clock = overlap.clone();
            let handle = Builder::new()
                .name(format!("q4-stage-{stage}"))
                .spawn(move || {
                    if let Err(e) = worker(stage, &root, &model, plan, jobs, &replies, clock)
                        && let Err(failed) = replies[0].send(Err(e))
                    {
                        eprintln!("PP4 worker {stage} shutdown error: {:?}", failed.0.err());
                    }
                })?;
            workers.threads.push(handle);
        }
        let owner = Arc::new(workers);
        let pipes: Vec<_> = clients
            .into_iter()
            .map(|ports| Self {
                ports,
                prefix: plan.qwen4_chunks.is_some_and(|p| p.prefix.is_some()),
                chunks,
                _workers: Arc::clone(&owner),
            })
            .collect();
        pipes[0].acks()?;
        Ok(pipes)
    }
    fn acks(&self) -> Result<()> {
        for port in &self.ports {
            ensure!(
                matches!(port.read()?, Reply::Ack),
                "PP4 missing acknowledgment"
            );
        }
        Ok(())
    }
    pub fn all(&self, key: Key, job: impl Fn() -> Job) -> Result<()> {
        for port in &self.ports {
            port.send(key, job())?;
        }
        self.acks()
    }
}
impl Drop for Workers {
    fn drop(&mut self) {
        for t in self.threads.drain(..) {
            if let Err(e) = t.join() {
                eprintln!("PP4 worker panicked: {e:?}");
            }
        }
    }
}

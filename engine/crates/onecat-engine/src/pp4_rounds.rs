// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Local eager PP4. A single admitted request drives four independent
//! stage queues. The TP1 proof uses the unsplit native DFlash2 runner.
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use onecat_models::qwen4_moe::pp4::Boundary;
use onecat_ops::probe_all_devices;
use onecat_plan::{
    EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan,
    qwen4_pp::{stage_dir, validate_model},
};
use onecat_weights::WeightArena;

use crate::{OnecatTokenizer, SamplingParams, engine::sampler::pp4::Draw};

type Emit<'a> = dyn FnMut(usize, usize, &[u32]) -> Result<()> + 'a;

fn deliver(emit: &mut Emit<'_>, n: usize, cached: usize, ids: &[u32], eos: &[i32]) -> Result<()> {
    let visible = ids.len() - usize::from(ids.last().is_some_and(|id| eos.contains(&(*id as i32))));
    if visible > 0 {
        emit(n, cached, &ids[..visible])?;
    }
    Ok(())
}

struct Output<'a> {
    draw: &'a SamplingParams,
    emit: &'a mut Emit<'a>,
}

#[path = "pp4_flow.rs"]
mod flow;
#[path = "pp4_pipeline.rs"]
mod pipeline;
#[path = "pp4_prefix.rs"]
mod prefix;
#[path = "pp4_timing.rs"]
mod timing;
pub use pipeline::ChunkState;
use pipeline::Observations;
#[path = "pp4_overlap.rs"]
mod overlap;
#[path = "pp4_regions.rs"]
mod regions;
#[path = "pp4_request.rs"]
mod request;
#[path = "pp4_stage.rs"]
mod stage;
#[cfg(test)]
#[path = "pp4_round_tests.rs"]
mod tests;
#[path = "pp4_transaction.rs"]
mod transaction;
use stage::{Job, Pipeline, Reply};
use transaction::{Checkpoint, Cursor, Key, Phase, Place, decide};

#[derive(Debug)]
pub struct InvalidRequest(pub String);
impl std::fmt::Display for InvalidRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for InvalidRequest {}
#[derive(Debug)]
pub struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PP4 request cancelled")
    }
}
impl std::error::Error for Cancelled {}

#[derive(Debug, PartialEq, Eq)]
pub struct Round {
    pub drafts: [i32; 7],
    pub verify: [i32; 8],
    /// Matching guesses before applying EOS and the delivery limit.
    pub accepted: usize,
    /// Delivered IDs including any correction, bonus or EOS.
    pub emitted: usize,
}
pub struct Answer {
    pub ids: Vec<u32>,
    pub prompt_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub text: String,
    pub stop: bool,
    pub rounds: Vec<Round>,
}

fn fit(prompt: usize, limit: usize, context: usize) -> Result<()> {
    // Prompt produces one word. In the worst case the final verify
    // starts at prompt + limit - 2 and still needs eight positions.
    let extra = if limit > 1 { 6 } else { 0 };
    if prompt == 0 || limit == 0 || prompt.saturating_add(limit).saturating_add(extra) > context {
        return Err(InvalidRequest(format!("PP4 needs a nonempty prompt and a positive limit. {prompt} prompt tokens + {limit} requested + {extra} verification positions must fit {context}")).into());
    }
    Ok(())
}

fn encode(
    tokenizer: &OnecatTokenizer,
    prompt: &str,
    limit: usize,
    context: usize,
) -> Result<Vec<u32>> {
    if prompt.is_empty() {
        return Err(InvalidRequest("empty PP4 prompt".into()).into());
    }
    let ids = tokenizer
        .encode_prompt(prompt)
        .map_err(|e| InvalidRequest(format!("invalid PP4 prompt: {e}")))?;
    fit(ids.len(), limit, context)?;
    if ids.iter().any(|&id| id >= 248320) {
        return Err(InvalidRequest("prompt contains an out-of-vocabulary token".into()).into());
    }
    Ok(ids)
}

fn inputs(
    root: &Path,
    context: usize,
    reference: bool,
) -> Result<(EngineConfig, ModelConfig, OnecatTokenizer)> {
    ensure!(
        (4096..=262144).contains(&context),
        "PP4 context must be 4096..=262144"
    );
    let cfg = EngineConfig {
        model_path: root.to_owned(),
        pack_dir: root.to_owned(),
        tp_size: 1,
        pp_size: if reference { 1 } else { 4 },
        max_concurrency: 1,
        max_context: context,
        prefill_chunk: 4096,
        min_sm_clock_mhz: 0,
        enable_cudagraph: false,
        enable_prefix_cache: false,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let model = ModelConfig::from_engine_config(&cfg)?;
    validate_model(&model)?;
    ensure!(!model.eos_token_ids.is_empty(), "Qwen4 stop IDs missing");
    for stage in 0..cfg.pp_size {
        WeightArena::validate_pack(&stage_dir(root, stage), 1, cfg.pp_size, stage)?;
    }
    Ok((cfg, model, OnecatTokenizer::from_model_dirs(root, root)?))
}

pub fn check_inputs(pack: &Path, prompts: &[String], limit: usize) -> Result<()> {
    check_prompt_lengths(pack, prompts, limit)?;
    println!("INPUTS PP4 ROUNDS requests={} (CPU only)", prompts.len());
    Ok(())
}

pub fn check_prompt_lengths(pack: &Path, prompts: &[String], limit: usize) -> Result<Vec<usize>> {
    let (cfg, _, tokenizer) = inputs(pack, 262144, false)?;
    let mut lengths = Vec::new();
    ensure!(!prompts.is_empty(), "PP4 needs prompts");
    for (i, prompt) in prompts.iter().enumerate() {
        let ids = encode(&tokenizer, prompt, limit, cfg.max_context)?;
        fit(ids.len(), limit, 65536).context("outside TP1 reference context")?;
        lengths.push(ids.len());
        println!(
            "input={i} rows={} chunks={} pages={}",
            ids.len(),
            ids.len().div_ceil(4096),
            ids.len().div_ceil(16)
        );
    }
    Ok(lengths)
}

pub struct LocalEngine {
    pipe: Option<Pipeline>,
    region: regions::Region,
    context: usize,
    eos: Vec<i32>,
    tokenizer: OnecatTokenizer,
    generation: u64,
    catalog: prefix::Catalog,
}

impl LocalEngine {
    pub fn reference(pack: &Path) -> Result<Self> {
        Self::start(pack, 65536, true)
    }
    pub fn open(pack: &Path, context: usize) -> Result<Self> {
        Self::start(pack, context, false)
    }
    fn start(pack: &Path, context: usize, reference: bool) -> Result<Self> {
        let (cfg, model, tokenizer) = inputs(pack, context, reference)?;
        let devices = probe_all_devices()?;
        ensure!(
            devices.len() == cfg.pp_size,
            "need exactly {} visible devices",
            cfg.pp_size
        );
        let plan = SM70ExecutionPlan::resolve(&cfg, &devices, &model)?;
        ensure!(
            plan.pp_size == cfg.pp_size
                && plan.devices.len() == cfg.pp_size
                && plan.tp_size == 1
                && plan.block_size == 16
                && plan.mtp_steps == 7
                && plan.qwen4_stages.is_some() != reference
                && plan.max_context == context
                && plan.max_concurrency == 1
                && !plan.enable_cudagraph,
            "expected one chat with seven eager DFlash2 guesses on TP1 ranks"
        );
        ensure!(
            plan.q4_sampling.is_off(),
            "PP4 rounds require COPY_DRAFTS, COUPLED_DRAFTS, RECORD_SCORES and SPLIT_TOPK off"
        );
        println!(
            "Qwen4 TP1 PP{} DFlash2 rounds, seven guesses, one text chat, 4096-row chunks, context={context}",
            cfg.pp_size
        );
        let pipe = Pipeline::start(pack, &model, &plan)?;
        Ok(Self {
            pipe: Some(pipe),
            region: regions::Region {
                slot: 0,
                first_page: 0,
                context,
            },
            context,
            eos: model.eos_token_ids,
            tokenizer,
            generation: 0,
            catalog: prefix::Catalog::default(),
        })
    }

    pub fn decode_chat(&self, answer: &Answer) -> Result<String> {
        let n = answer
            .ids
            .len()
            .checked_sub(usize::from(answer.stop))
            .context("missing EOS")?;
        self.tokenizer.decode(&answer.ids[..n], false)
    }

    pub fn tokenizer(&self) -> &OnecatTokenizer {
        &self.tokenizer
    }

    pub fn generate_with<'a>(
        &mut self,
        prompt: &str,
        params: &'a SamplingParams,
        cancel: &AtomicBool,
        on_tokens: &'a mut Emit<'a>,
    ) -> Result<Answer> {
        let out = Output {
            draw: params,
            emit: on_tokens,
        };
        self.request(
            prompt,
            params.max_tokens,
            cancel,
            false,
            Observations::Ordinary,
            Some(out),
        )
    }

    pub fn generate(&mut self, prompt: &str, limit: usize, cancel: &AtomicBool) -> Result<Answer> {
        self.request(prompt, limit, cancel, false, Observations::Ordinary, None)
    }

    /// Exercise an abandoned verify with real writes on all ranks. This
    /// uses the same release path as a disconnected client.
    pub fn cancel_during_verify(&mut self, prompt: &str) -> Result<()> {
        let flag = AtomicBool::new(false);
        match self.request(prompt, 2, &flag, true, Observations::Ordinary, None) {
            Err(e) if e.is::<Cancelled>() && flag.load(Ordering::Acquire) => Ok(()),
            Err(e) => Err(e),
            Ok(_) => bail!("INCONCLUSIVE: no round to cancel"),
        }
    }

    /// Observe the native TP1 or the live PP4 pipeline across every chunk.
    /// Keep this out of normal serving, where no state bytes leave the cards.
    pub fn observe_prompt(
        &mut self,
        prompt: &str,
        limit: usize,
    ) -> Result<(Answer, Vec<ChunkState>, ChunkState)> {
        let mut states = Vec::new();
        let answer = self.request(
            prompt,
            limit,
            &AtomicBool::new(false),
            false,
            Observations::Proof(&mut states),
            None,
        )?;
        let committed = states
            .pop()
            .context("INCONCLUSIVE: no committed snapshot")?;
        Ok((answer, states, committed))
    }

    pub fn observe_rounds(&mut self, prompt: &str, limit: usize) -> Result<(Answer, ChunkState)> {
        let mut states = Vec::new();
        let answer = self.request(
            prompt,
            limit,
            &AtomicBool::new(false),
            false,
            Observations::Final(&mut states),
            None,
        )?;
        Ok((
            answer,
            states.pop().context("INCONCLUSIVE: no final state")?,
        ))
    }

    pub fn cancel_during_prompt(&mut self, prompt: &str) -> Result<()> {
        let cancel = AtomicBool::new(false);
        match self.request(prompt, 1, &cancel, false, Observations::Interrupt, None) {
            Err(e) if e.is::<Cancelled>() && cancel.load(Ordering::Acquire) => Ok(()),
            Err(e) => Err(e),
            Ok(_) => bail!("INCONCLUSIVE: no in-prompt cancellation"),
        }
    }

    fn request(
        &mut self,
        prompt: &str,
        limit: usize,
        cancel: &AtomicBool,
        interrupt: bool,
        observations: Observations<'_>,
        output: Option<Output<'_>>,
    ) -> Result<Answer> {
        let ids = encode(&self.tokenizer, prompt, limit, self.context)?;
        let pipe = self.pipe.as_ref().context("PP4 engine retired")?;
        let draw = output
            .as_ref()
            .map(|out| out.draw)
            .map(|sp| Draw::new(sp, ids.len()).map_err(|e| InvalidRequest(e.to_string())))
            .transpose()?
            .filter(|d| !d.greedy());
        ensure!(
            draw.is_none() || pipe.ports.len() == 4,
            "TP1 sampled proof requires the stock server"
        );
        ensure!(
            matches!(
                observations,
                Observations::Ordinary | Observations::Final(_)
            ) || pipe.ports.len() == 1
                || pipe.chunks.is_some(),
            "INCONCLUSIVE: PP4 chunk comparison needs ONECAT_Q4_PP_CHUNKS=1"
        );
        self.generation = self
            .generation
            .checked_add(1)
            .context("PP4 generation exhausted")?;
        let key = Key {
            slot: self.region.slot,
            generation: self.generation,
        };
        let hit = self.catalog.hit(&ids);
        let cached = hit.map_or(0, |p| p.rows);
        if pipe.prefix {
            tracing::info!(
                cached,
                evaluated = ids.len() - cached,
                total = ids.len(),
                "PP4 prompt rows"
            );
        }
        self.catalog.clear();
        let result: Result<Answer> = (|| {
            pipe.all(key, || Job::Start {
                first_page: self.region.first_page,
                hit,
                initial: None,
                draw: draw.clone(),
            })?;
            let chat = Chat {
                on_chunk: None,
                pipe,
                cached,
                key,
                eos: &self.eos,
                cancel,
            };
            let answer = chat.run(ids, limit, interrupt, observations, output);
            // Fatal worker errors retire the entire engine. Preserve the
            // original failure, since a failed rank cannot acknowledge.
            if answer.as_ref().is_err_and(|e| !e.is::<Cancelled>()) {
                return answer;
            }
            if let Ok(a) = &answer {
                self.catalog.seal(pipe, key, &a.prompt_ids, &a.ids)?;
            }
            pipe.all(key, || Job::Release)
                .context("PP4 failed to release generation")?;
            let mut answer = answer?;
            answer.text = self.tokenizer.decode(&answer.ids, true)?;
            Ok(answer)
        })();
        if let Err(e) = &result
            && !e.is::<Cancelled>()
        {
            self.pipe.take();
        }
        result
    }
}

struct Chat<'a> {
    cached: usize,
    pipe: &'a Pipeline,
    key: Key,
    eos: &'a [i32],
    cancel: &'a AtomicBool,
    on_chunk: Option<&'a dyn Fn(usize)>,
}

impl Chat<'_> {
    fn active(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(Cancelled.into());
        }
        Ok(())
    }
    fn prompt(&self, ids: &[u32]) -> Result<i32> {
        let mut token = None;
        for span in prefix::spans(self.cached, ids.len(), self.pipe.prefix) {
            let pos = span.start;
            let chunk = &ids[span];
            let last = pos + chunk.len() == ids.len();
            let mut packet: Option<Boundary> = None;
            for (s, port) in self.pipe.ports.iter().enumerate() {
                self.active()?;
                let head = s + 1 == self.pipe.ports.len();
                let tokens = chunk.iter().map(|&t| t as i32).collect();
                match port.call(
                    self.key,
                    Job::Prompt {
                        pos,
                        tokens,
                        last,
                        packet: packet.take(),
                    },
                )? {
                    Reply::Relay(p) if !head => packet = Some(p),
                    Reply::Token(t) if head => {
                        if let Some(charge) = self.on_chunk {
                            charge(chunk.len());
                        }
                        token = Some(t);
                    }
                    _ => bail!("wrong prompt reply from stage {s}"),
                }
            }
        }
        token.context("no anchor token")
    }
    // The TP1 scheduler stops drafting when only one ID remains. Reuse the
    // selected history slot and run one ordinary decode at the next position.
    fn last_sample(&self, anchor: i32, prior: Option<usize>) -> Result<i32> {
        let mut packet = None;
        for (stage, port) in self.pipe.ports.iter().enumerate() {
            self.active()?;
            match port.call(
                self.key,
                Job::LastSample {
                    anchor,
                    prior,
                    packet: packet.take(),
                },
            )? {
                Reply::Relay(p) if stage < 3 => packet = Some(p),
                Reply::Token(id) if stage == 3 => return Ok(id),
                _ => bail!("wrong PP4 terminal response"),
            }
        }
        bail!("missing PP4 terminal draw")
    }
    fn verify(&self, remaining: usize) -> Result<Round> {
        let key = self.key;
        let ports = &self.pipe.ports;
        let head = ports.last().context("PP4 no stages")?;
        if ports.len() == 1 {
            let Reply::Decision(r) = head.call(key, Job::Oracle { remaining })? else {
                bail!("missing TP1 round")
            };
            return Ok(r);
        }
        let Reply::Guesses(drafts) = head.call(key, Job::Propose)? else {
            bail!("missing PP4 guesses")
        };
        let mut packet = None;
        for (s, port) in ports.iter().enumerate() {
            self.active()?;
            match port.call(
                key,
                Job::Verify {
                    drafts,
                    packet: packet.take(),
                    remaining,
                },
            )? {
                Reply::Relay(p) if s < 3 => packet = Some(p),
                Reply::Decision(r) if s == 3 => return Ok(r),
                _ => bail!("wrong verify reply from stage {s}"),
            }
        }
        bail!("PP4 missing acceptance")
    }
    fn run(
        &self,
        prompt_ids: Vec<u32>,
        limit: usize,
        interrupt: bool,
        mut observations: Observations<'_>,
        mut output: Option<Output<'_>>,
    ) -> Result<Answer> {
        let mut anchor = if self.pipe.chunks.is_some()
            || matches!(
                observations,
                Observations::Proof(_) | Observations::Interrupt
            ) {
            self.pipeline(&prompt_ids, &mut observations)?
        } else {
            self.prompt(&prompt_ids)?
        };
        self.active()?;
        let sampled = output
            .as_ref()
            .is_some_and(|out| !out.draw.is_pure_greedy());
        if sampled {
            let head = self.pipe.ports.last().context("PP4 missing head")?;
            let Reply::Sample(id, None) = head.call(self.key, Job::First)? else {
                bail!("PP4 missing initial sample")
            };
            anchor = id;
        }
        let mut ids = vec![anchor as u32];
        if let Some(out) = output.as_mut() {
            deliver(out.emit, prompt_ids.len(), self.cached, &ids, self.eos)?;
        }
        let mut rounds: Vec<Round> = Vec::new();
        let key = self.key;
        let mut page = Cursor {
            base: prompt_ids.len(),
            logical: key.history()[0],
        };
        while ids.len() < limit && !self.eos.contains(&anchor) {
            self.active()?;
            if sampled && limit - ids.len() == 1 {
                anchor = self.last_sample(anchor, rounds.last().map(|r| r.emitted))?;
                self.active()?;
                ids.push(anchor as u32);
                if let Some(out) = output.as_mut() {
                    deliver(
                        out.emit,
                        prompt_ids.len(),
                        self.cached,
                        &ids[ids.len() - 1..],
                        self.eos,
                    )?;
                }
                break;
            }
            let cp = Checkpoint { key, page, anchor };
            self.pipe.all(key, || Job::Save(cp))?;
            let round = self.verify(limit - ids.len())?;
            if interrupt {
                self.cancel.store(true, Ordering::Release);
            }
            self.active()?;
            let n = round.emitted;
            page = cp.advance(n)?;
            self.pipe.all(key, || Job::Commit { n, expected: page })?;
            self.active()?;
            anchor = round.verify[n - 1];
            ids.extend(round.verify[..n].iter().map(|&t| t as u32));
            if let Some(out) = output.as_mut() {
                deliver(
                    out.emit,
                    prompt_ids.len(),
                    self.cached,
                    &ids[ids.len() - n..],
                    self.eos,
                )?;
            }
            rounds.push(round);
        }
        if let Observations::Proof(states) | Observations::Final(states) = observations {
            let n = rounds
                .last()
                .context("INCONCLUSIVE: no final commit to observe")?
                .emitted;
            states.push(self.final_state(prompt_ids.len(), &ids, n)?);
        }
        Ok(Answer {
            ids,
            prompt_tokens: prompt_ids.len(),
            cached_tokens: self.cached,
            prompt_ids,
            text: String::new(),
            stop: self.eos.contains(&anchor),
            rounds,
        })
    }
}

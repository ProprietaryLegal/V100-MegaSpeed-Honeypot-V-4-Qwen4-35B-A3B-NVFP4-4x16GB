// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Local Qwen4, TP1 per stage. One serial request owns slot zero and its
//! contiguous pages until its last token. No scheduler or draft rounds here.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use anyhow::{Context, Result, bail, ensure};
use onecat_models::qwen4_moe::{
    Qwen4MoeRank,
    pp4::{Boundary, StepResult},
};
use onecat_models::{ModelRunner, StepInput, start_rank_sidecar_prefetch};
use onecat_ops::{Session, linear::load_gemm_code, probe_all_devices};
use onecat_plan::{
    EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan,
    qwen4_pp::{stage_dir, validate_model},
};
use onecat_weights::{LoadOptions, WeightArena};

use crate::OnecatTokenizer;

pub enum Mode {
    Greedy,
    RecordTp1(PathBuf),
    CheckTp1(PathBuf),
    CheckInputs,
}

pub(super) fn step(tokens: &[i32], pos: usize, context: usize) -> Result<StepInput> {
    let end = pos.checked_add(tokens.len()).context("position overflow")?;
    ensure!(
        (1..=4096).contains(&tokens.len()) && end <= context && context <= 262144,
        "PP4 needs 1..4096 tokens per step within {context} positions"
    );
    ensure!(
        tokens.iter().all(|t| (0..248320).contains(t)),
        "invalid Qwen4 token"
    );
    let n = tokens.len() as i32;
    let pages = end.div_ceil(16) as i32;
    let positions: Vec<_> = (pos as i32..end as i32).collect();
    Ok(StepInput {
        token_ids: tokens.to_vec(),
        slot_mapping: positions.clone(),
        positions,
        block_table: (0..pages).collect(),
        max_blocks_per_seq: pages,
        seq_lens: vec![end as i32],
        query_start_loc: vec![0, n],
        state_slots: vec![0],
        reset_state_slots: if pos == 0 { vec![0] } else { vec![] },
        logit_token_indices: vec![n - 1],
        num_seqs: 1,
        num_tokens: n,
        max_q_len: n,
        max_kv_len: end as i32,
        is_pure_decode: pos != 0 && n == 1,
        mtp_shifted_tokens: vec![],
        mtp_seq_slots: vec![],
        mtp_produces_output: vec![],
        engram_prefix_seeds: vec![],
        vision_inputs: vec![],
        mrope_positions: None,
        rope_pos_deltas: vec![],
        lora_adapter_ids: vec![],
    })
}

// Trace fields have fixed lengths from the step header. An early EOF,
// an extra byte and a sign change on a zero are all distinct failures.
fn compare(reader: &mut impl Read, actual: &[u8]) -> Result<()> {
    let mut scratch = [0; 16384];
    for (k, chunk) in actual.chunks(scratch.len()).enumerate() {
        let n = chunk.len();
        reader
            .read_exact(&mut scratch[..n])
            .context("incomplete TP1 reference")?;
        if let Some(i) = chunk.iter().zip(&scratch).position(|(a, b)| a != b) {
            bail!(
                "byte {} differs, TP1={:02x} PP4={:02x}",
                k * scratch.len() + i,
                scratch[i],
                chunk[i]
            );
        }
    }
    Ok(())
}

fn eof(reader: &mut impl Read) -> Result<()> {
    ensure!(reader.read(&mut [0])? == 0, "extra data in TP1 reference");
    Ok(())
}

fn witness(index: usize, cut: usize, n: usize, raw: &[u8]) -> Result<()> {
    ensure!(
        [10, 21, 32].get(index) == Some(&cut) && raw.len() == n * 20_488,
        "unexpected crossing {index}, layer {cut}, {} bytes for {n} rows",
        raw.len()
    );
    for plane in [
        &raw[..n * 16384],
        &raw[n * 16384..n * 20480],
        &raw[n * 20480..],
    ] {
        ensure!(
            plane.iter().any(|&b| b != 0),
            "empty TP1/PP4 operand at layer {cut}"
        );
    }
    Ok(())
}

enum Trace {
    Record(BufWriter<File>),
    Check(BufReader<File>),
    Off,
}

impl Trace {
    fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        match self {
            Self::Off => Ok(()),
            Self::Record(w) => Ok(w.write_all(bytes)?),
            Self::Check(r) => compare(r, bytes),
        }
    }
    fn count(&mut self, value: usize) -> Result<()> {
        self.bytes(&u32::try_from(value)?.to_le_bytes())
    }
    fn cut(&mut self, index: usize, n: usize, p: &Boundary) -> Result<()> {
        witness(index, p.cut(), n, p.bytes())?;
        self.count(p.cut())?;
        self.bytes(p.bytes())
            .with_context(|| format!("layer {} residual, block or injection", p.cut()))
    }
    fn finish(&mut self) -> Result<()> {
        self.bytes(b"END")?;
        match self {
            Self::Record(w) => Ok(w.flush()?),
            Self::Check(r) => eof(r),
            Self::Off => Ok(()),
        }
    }
}

struct Job {
    input: StepInput,
    packet: Option<Boundary>,
}

struct Worker {
    send: SyncSender<Job>,
    recv: Receiver<StepResult>,
}

// No peer streams and no barrier. A worker exits on an error or when its
// sender closes. The coordinator drops all channels before joining workers.
fn worker(
    stage: usize,
    root: &Path,
    model: &ModelConfig,
    mut plan: SM70ExecutionPlan,
    jobs: Receiver<Job>,
    replies: SyncSender<StepResult>,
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
    println!(
        "stage={stage} device={} usable_pages={}",
        plan.devices[stage],
        rank.usable_kv_blocks()
    );
    for job in jobs {
        let output = rank.pp4_step(&sess, &job.input, job.packet)?;
        replies
            .send(output)
            .map_err(|_| anyhow::anyhow!("PP4 reply channel closed"))?;
    }
    Ok(())
}

fn forward(workers: &[Worker], input: StepInput, trace: &mut Trace) -> Result<i32> {
    let n = input.token_ids.len();
    trace.count(n)?;
    for &t in &input.token_ids {
        trace.bytes(&t.to_le_bytes()).context("input ID")?;
    }
    let mut packet = None;
    for (s, worker) in workers.iter().enumerate() {
        worker
            .send
            .send(Job {
                input: input.clone(),
                packet: packet.take(),
            })
            .map_err(|_| anyhow::anyhow!("stage {s} offline"))?;
        match worker
            .recv
            .recv()
            .with_context(|| format!("stage {s} sent no reply"))?
        {
            StepResult::Relay(p) => {
                ensure!(s + 1 < workers.len(), "missing final head");
                trace.cut(s, n, &p)?;
                packet = Some(p);
            }
            StepResult::Head {
                token,
                hidden,
                logits,
                observed,
            } => {
                ensure!(
                    s + 1 == workers.len() && s + observed.len() == 3,
                    "expected exactly three cuts before the final head"
                );
                for (i, p) in observed.iter().enumerate() {
                    trace.cut(i, n, p)?;
                }
                ensure!(
                    hidden.len() == 4096 * n
                        && logits.len() == 496640
                        && hidden.iter().any(|&b| b != 0)
                        && logits.iter().any(|&b| b != 0),
                    "missing final hidden rows or logits"
                );
                trace.bytes(&hidden).context("final hidden rows")?;
                trace.bytes(&logits).context("logits")?;
                trace.bytes(&token.to_le_bytes()).context("greedy ID")?;
                return Ok(token);
            }
        }
    }
    bail!("absent head")
}

#[derive(Default)]
struct Counts {
    rows: usize,
    steps: usize,
}

fn generate(
    workers: &[Worker],
    mut trace: Trace,
    requests: Vec<StepInput>,
    limit: usize,
    context: usize,
    eos: &[i32],
    tokenizer: &OnecatTokenizer,
) -> Result<Counts> {
    use onecat_plan::qwen4_pp::PageOrder;
    trace
        .bytes(match PageOrder::load()? {
            PageOrder::Native => b"Q4PP4v1\0",
            PageOrder::Ascending => b"Q4PP4v2\0",
        })
        .context("TP1 reference header")?;
    trace.count(requests.len())?;
    trace.count(limit)?;
    let mut totals = Counts::default();
    for (index, mut input) in requests.into_iter().enumerate() {
        trace.count(index)?;
        let mut ids = Vec::new();
        for seq in 0..limit {
            let end = input.max_kv_len as usize;
            trace.count(end)?;
            totals.rows += input.token_ids.len();
            totals.steps += 1;
            let id = forward(workers, input, &mut trace)
                .with_context(|| format!("request {index}, step {seq}, position {}", end - 1))?;
            let stop = eos.contains(&id);
            trace.bytes(&[u8::from(stop)])?;
            if stop {
                break;
            }
            ids.push(id as u32);
            if seq + 1 == limit {
                break;
            }
            input = step(&[id], end, context)?;
        }
        let text = tokenizer.decode(&ids, true)?;
        ensure!(
            !ids.is_empty() && !text.is_empty(),
            "request {index} produced no answer"
        );
        trace.count(text.len())?;
        trace.bytes(text.as_bytes()).context("decoded answer")?;
        println!(
            "request={index} tokens={} ids={ids:?} text={text:?}",
            ids.len()
        );
    }
    trace.finish()?;
    Ok(totals)
}

/// The CLI requires --pp 4 even when recording the unsplit one-card oracle.
/// A normal PP1 serve, bench or plan never reaches this entry.
pub fn run(root: &Path, prompts: &[String], limit: usize, mode: Mode) -> Result<()> {
    let reference = matches!(mode, Mode::RecordTp1(_));
    let cfg = EngineConfig {
        model_path: root.to_owned(),
        pack_dir: root.to_owned(),
        tp_size: 1,
        pp_size: if reference { 1 } else { 4 },
        max_concurrency: if reference { 1 } else { 4 },
        max_context: if reference { 65536 } else { 262144 },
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
    ensure!(
        !model.eos_token_ids.is_empty(),
        "expected Qwen4-35B-A3B text and stop IDs"
    );
    for s in 0..cfg.pp_size {
        WeightArena::validate_pack(&stage_dir(root, s), 1, cfg.pp_size, s)?;
    }
    let tokenizer = OnecatTokenizer::from_model_dirs(root, root)?;
    ensure!(
        !prompts.is_empty() && (1..=cfg.max_context).contains(&limit),
        "need prompts and a positive generation length within context"
    );
    let mut requests = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let ids = tokenizer.encode_prompt(prompt)?;
        ensure!(
            ids.len() + limit <= cfg.max_context,
            "request {i} exceeds context"
        );
        let ids: Vec<_> = ids.into_iter().map(|id| id as i32).collect();
        requests.push(step(&ids, 0, cfg.max_context)?);
        println!(
            "input={i} rows={} pages={}",
            ids.len(),
            ids.len().div_ceil(16)
        );
    }
    let (trace, label) = match mode {
        Mode::CheckInputs => {
            println!("INPUTS PP4 requests={} (CPU only)", prompts.len());
            return Ok(());
        }
        Mode::Greedy => (Trace::Off, "GREEDY PP4"),
        Mode::RecordTp1(path) => (
            Trace::Record(BufWriter::new(File::create_new(path)?)),
            "REFERENCE TP1",
        ),
        Mode::CheckTp1(path) => (Trace::Check(BufReader::new(File::open(path)?)), "PASS PP4"),
    };
    let devices = probe_all_devices()?;
    ensure!(
        devices.len() == cfg.pp_size,
        "need exactly {} visible devices",
        cfg.pp_size
    );
    let plan = SM70ExecutionPlan::resolve(&cfg, &devices, &model)?;
    ensure!(
        plan.devices.len() == cfg.pp_size
            && plan.pp_size == cfg.pp_size
            && plan.tp_size == 1
            && plan.block_size == 16
            && plan.mtp_steps == 7
            && plan.qwen4_stages.is_some() != reference,
        "unexpected local stage plan"
    );
    let model = &model;
    let counts = std::thread::scope(|scope| -> Result<Counts> {
        let mut workers = Vec::new();
        let mut handles = Vec::new();
        for s in 0..cfg.pp_size {
            let plan = plan.clone();
            let (send, jobs) = sync_channel(0);
            let (replies, recv) = sync_channel(0);
            workers.push(Worker { send, recv });
            handles.push(scope.spawn(move || worker(s, root, model, plan, jobs, replies)));
        }
        let result = generate(
            &workers,
            trace,
            requests,
            limit,
            cfg.max_context,
            &model.eos_token_ids,
            &tokenizer,
        );
        drop(workers);
        let mut failures = Vec::new();
        for (s, h) in handles.into_iter().enumerate() {
            match h.join() {
                Err(_) => failures.push(format!("stage {s} panicked")),
                Ok(Err(e)) => failures.push(format!("stage {s} failed: {e:#}")),
                Ok(Ok(())) => (),
            }
        }
        ensure!(failures.is_empty(), "{}", failures.join(", "));
        result
    })?;
    println!(
        "{label} requests={} steps={} rows={} crossings={} crossing_bytes={} hidden_bytes={} logits_bytes={}",
        prompts.len(),
        counts.steps,
        counts.rows,
        counts.steps * 3,
        counts.rows * 3 * 20488,
        counts.rows * 4096,
        counts.steps * 496640
    );
    Ok(())
}

#[cfg(test)]
#[path = "pp4_tests.rs"]
mod tests;

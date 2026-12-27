// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Stream the TP1 observations in global layer order. The comparison
//! retains just one read buffer and the first small request for reuse.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use onecat_engine::OnecatTokenizer;
use onecat_engine::pp4::Mode;
use onecat_engine::pp4_rounds::{self, Answer, ChunkState, LocalEngine};
use onecat_plan::ModelConfig;
use serde_json::json;

#[derive(Debug, PartialEq, Eq)]
enum Part {
    Short,
    Long,
}
impl Part {
    fn order(&self) -> &'static [usize] {
        match self {
            Self::Short => &[0, 1, 2, 0],
            Self::Long => &[0],
        }
    }
}
fn shapes(rows: &[usize]) -> Result<Part> {
    match rows {
        [1..=4096, 4097, 16385..=20480] => Ok(Part::Short),
        [60000..=65514] => Ok(Part::Long),
        _ => bail!(
            "INCONCLUSIVE: need 1, 2 (one-row tail), 5 chunks together or >=60000 tokens alone within TP1 context, got {rows:?}"
        ),
    }
}

// From the Qwen4 layer counts and dimensions, independent of the reader.
// Up to the last chunk, count newly written rows and complete index groups.
// At the last chunk include all pages. Always include the live draft window.
fn expected(stage: usize, pos: usize, end: usize, rows: usize) -> (usize, usize) {
    let gdn = [8, 8, 8, 6][stage];
    let qsa = [2, 3, 3, 2][stage];
    let history = gdn * (8192 * 3 * 2 + 32 * 128 * 128 * 4)
        + qsa * 4 * 128 * 2
        + if stage == 0 { 8192 * 9 * 2 + 16 } else { 0 };
    let start = if end == rows { 0 } else { pos };
    let kv = qsa * (1040 * (end - start) + 256 * (end / 4 - start / 4))
        + if stage == 3 { 2640 * end.min(2048) } else { 0 };
    (history, kv)
}

pub(super) fn compare(reader: &mut impl Read, actual: &[u8], buf: &mut [u8]) -> Result<()> {
    ensure!(!buf.is_empty(), "empty comparison buffer");
    for (i, part) in actual.chunks(buf.len()).enumerate() {
        let bytes = &mut buf[..part.len()];
        reader
            .read_exact(bytes)
            .context("INCONCLUSIVE: incomplete TP1 chunks reference")?;
        if bytes != part {
            let j = bytes
                .iter()
                .zip(part)
                .position(|(a, b)| a != b)
                .context("mismatch position missing")?;
            bail!(
                "byte {} differs, TP1={:02x} PP4={:02x}",
                i * buf.len() + j,
                buf[j],
                part[j]
            );
        }
    }
    Ok(())
}

fn eof(reader: &mut impl Read) -> Result<()> {
    let mut end = [0; 3];
    reader
        .read_exact(&mut end)
        .context("INCONCLUSIVE: missing TP1 chunks terminator")?;
    ensure!(
        &end == b"END" && reader.read(&mut [0])? == 0,
        "INCONCLUSIVE: invalid TP1 chunks suffix"
    );
    Ok(())
}

enum Trace {
    Record(BufWriter<File>),
    Check(BufReader<File>, Vec<u8>),
}
impl Trace {
    fn bytes(&mut self, data: &[u8]) -> Result<()> {
        match self {
            Self::Record(writer) => writer
                .write_all(data)
                .context("INCONCLUSIVE: writing TP1 chunks reference"),
            Self::Check(reader, buf) => compare(reader, data, buf),
        }
    }
    fn finish(self) -> Result<&'static str> {
        match self {
            Self::Record(mut writer) => {
                writer.write_all(b"END")?;
                writer.flush()?;
                Ok("REFERENCE TP1")
            }
            Self::Check(mut reader, _) => {
                eof(&mut reader)?;
                Ok("PASS PP4")
            }
        }
    }
}

// State lengths are determined from the real input and delivered IDs,
// never by the recorded byte count or a rejected verification suffix.
fn committed_bytes(rows: usize) -> usize {
    64_546_832 + 10400 * rows + 2560 * (rows / 4) + 2640 * rows.min(2048)
}

pub(super) fn committed(
    state: &ChunkState,
    answer: &Answer,
    tp1: bool,
    mut write: impl FnMut(&[u8]) -> Result<()>,
) -> Result<usize> {
    ensure!(
        answer.ids.len() > 1 && answer.ids.last() == Some(&(state.token as u32)),
        "INCONCLUSIVE: missing final commit"
    );
    let rows = answer.prompt_tokens + answer.ids.len() - 1;
    let bytes = committed_bytes(rows);
    write(&u64::try_from(rows)?.to_le_bytes())?;
    let actual = transfer(state, rows - 1, rows, tp1, write).context("after last commit")?;
    ensure!(
        actual == bytes,
        "terminal snapshot has {actual} bytes for {rows} rows, expected {bytes}"
    );
    println!("PP4_COMMIT rows={rows} state_bytes={bytes}");
    Ok(bytes)
}

fn transfer(
    state: &ChunkState,
    pos: usize,
    rows: usize,
    tp1: bool,
    mut write: impl FnMut(&[u8]) -> Result<()>,
) -> Result<usize> {
    let end = (pos + 4096).min(rows);
    ensure!(
        state.kv.len() == 4 && state.history.len() == if tp1 { 1 } else { 4 },
        "INCONCLUSIVE: incomplete history or KV stage coverage"
    );
    let mut offset = 0;
    let mut total = 0;
    for stage in 0..4 {
        let (h, k) = expected(stage, pos, end, rows);
        let history = if tp1 {
            state.history[0]
                .get(offset..offset + h)
                .context("INCONCLUSIVE: short TP1 history")?
        } else {
            &state.history[stage][..]
        };
        let kv = &state.kv[stage];
        ensure!(
            history.len() == h
                && kv.len() == k
                && history.iter().any(|&v| v != 0)
                && kv.iter().any(|&v| v != 0),
            "INCONCLUSIVE: stage {stage} missing live history or KV at {pos}, got {}/{} expected {h}/{k}",
            history.len(),
            kv.len()
        );
        write(history).with_context(|| format!("stage {stage} history"))?;
        write(kv).with_context(|| format!("stage {stage} KV"))?;
        offset += h;
        total += h + k;
    }
    ensure!(
        !tp1 || offset == state.history[0].len(),
        "extra TP1 history"
    );
    Ok(total)
}

fn evidence(
    prompt: &str,
    answer: &Answer,
    states: &[ChunkState],
    limit: usize,
    eos: &[i32],
) -> Result<Vec<u8>> {
    let counts = super::judge::counters(answer, limit, eos)?;
    ensure!(
        states.len() == answer.prompt_tokens.div_ceil(4096)
            && states.iter().all(|s| (0..248320).contains(&s.token))
            && states.last().map(|s| s.token as u32) == answer.ids.first().copied()
            && !answer.rounds.is_empty(),
        "INCONCLUSIVE: missing chunk head, answer or verification"
    );
    let rounds = answer
        .rounds
        .iter()
        .map(|r| json!([r.drafts, r.verify, r.accepted, r.emitted]))
        .collect::<Vec<_>>();
    let heads = states.iter().map(|s| s.token).collect::<Vec<_>>();
    Ok(serde_json::to_vec(&json!({
        "prompt":prompt, "input":answer.prompt_ids, "heads": heads, "limit":limit,
        "ids":answer.ids, "text":answer.text, "stop":answer.stop, "rounds":rounds,"counts":counts
    }))?)
}

pub(super) fn run(root: &Path, prompts: &[String], limit: usize, mode: Mode) -> Result<()> {
    use onecat_plan::qwen4_pp::PageOrder;
    let order = PageOrder::load()?;
    ensure!(limit == 16, "--chunks requires --max-new-tokens 16");
    match mode {
        Mode::Greedy => bail!("--chunks requires --record-tp1, --check-tp1 or --check-inputs"),
        Mode::CheckInputs => {
            let part = shapes(&pp4_rounds::check_prompt_lengths(root, prompts, limit)?)?;
            println!(
                "INPUTS PP4 CHUNKS part={part:?} requests={} (CPU only)",
                prompts.len()
            );
            return Ok(());
        }
        _ => {}
    }
    let tokenizer = OnecatTokenizer::from_model_dirs(root, root)?;
    let lengths = prompts
        .iter()
        .map(|p| tokenizer.encode_prompt(p).map(|v| v.len()))
        .collect::<Result<Vec<_>>>()?;
    let part = shapes(&lengths)?;
    let eos = ModelConfig::from_model_dir(root)?.eos_token_ids;
    let mut trace = match mode {
        Mode::RecordTp1(path) => Trace::Record(BufWriter::new(File::create_new(path)?)),
        Mode::CheckTp1(path) => Trace::Check(
            BufReader::new(File::open(path).context("INCONCLUSIVE: missing TP1 reference")?),
            vec![0; 256 * 1024],
        ),
        _ => bail!("missing proof mode"),
    };
    let tp1 = matches!(&trace, Trace::Record(_));
    trace.bytes(match (order, &part) {
        (PageOrder::Native, Part::Short) => b"Q4Chunks2S",
        (PageOrder::Native, Part::Long) => b"Q4Chunks2L",
        (PageOrder::Ascending, Part::Short) => b"Q4Chunks3S",
        (PageOrder::Ascending, Part::Long) => b"Q4Chunks3L",
    })?;
    let mut engine = match trace {
        Trace::Record(_) => LocalEngine::reference(root)?,
        Trace::Check(..) => LocalEngine::open(root, 262144)?,
    };
    let mut first = None;
    let mut total = 0;
    let mut final_total = 0;
    for (i, &which) in part.order().iter().enumerate() {
        if i == 3 {
            engine.cancel_during_prompt(&prompts[2])?;
        }
        let prompt = &prompts[which];
        let rows = lengths[which];
        let (answer, states, after) = engine.observe_prompt(prompt, limit)?;
        ensure!(
            answer.prompt_tokens == rows,
            "request {i} used wrong number of rows"
        );
        let meta = evidence(prompt, &answer, &states, limit, &eos)?;
        let mut bytes = 0;
        for (j, state) in states.iter().enumerate() {
            bytes += transfer(state, j * 4096, rows, tp1, |data| trace.bytes(data))
                .with_context(|| format!("request {i} chunk {j}"))?;
        }
        trace
            .bytes(&u64::try_from(meta.len())?.to_le_bytes())
            .with_context(|| format!("request {i} metadata length"))?;
        trace
            .bytes(&meta)
            .with_context(|| format!("request {i} prompt, chunk heads or answer"))?;
        total += bytes;
        final_total += committed(&after, &answer, tp1, |data| trace.bytes(data))
            .with_context(|| format!("request {i} committed state"))?;
        println!(
            "request={i} rows={rows} chunks={} tokens={} state_bytes={bytes} ids={:?} text={:?}",
            states.len(),
            answer.ids.len(),
            answer.ids,
            answer.text
        );
        if part == Part::Short && i == 0 {
            first = Some((meta, states, after));
        } else if i == 3 {
            ensure!(
                first.take() == Some((meta, states, after)),
                "first request changed after cancellation"
            );
            println!("cancel=prefill request=2 reuse=0 clean=true");
        }
    }
    println!(
        "{} CHUNKS requests={} state_bytes={total} commit_bytes={final_total}",
        trace.finish()?,
        part.order().len()
    );
    Ok(())
}

#[cfg(test)]
#[path = "pp4_chunks_tests.rs"]
mod tests;

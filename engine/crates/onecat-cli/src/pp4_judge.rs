// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Compare a seven-guess PP4 chat with a separate unsplit TP1 run. The file
//! contains the raw prompt, its IDs, every proposal and verifier row (even
//! rejected guesses), and the delivered IDs and decoded answer.
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use onecat_engine::pp4::Mode;
use onecat_engine::pp4_rounds::{self, Answer, LocalEngine};
use onecat_plan::ModelConfig;
use serde_json::{Value, json};

#[derive(Default)]
struct Counts {
    histogram: [usize; 8],
    kept: usize,
    emitted: usize,
    tokens: usize,
    partial: usize,
}

impl Counts {
    fn add(&mut self, other: &Self) {
        for (bin, count) in self.histogram.iter_mut().zip(other.histogram) {
            *bin += count;
        }
        self.kept += other.kept;
        self.emitted += other.emitted;
        self.tokens += other.tokens;
        self.partial += other.partial;
    }

    fn evidence(&self) -> Value {
        let rounds = self.histogram.iter().sum::<usize>();
        let draft_accepted = self
            .histogram
            .iter()
            .enumerate()
            .map(|(i, n)| i * n)
            .sum::<usize>();
        json!({
            "rounds": rounds, "proposed": rounds * 7, "verified_rows": rounds * 8,
            "verified": draft_accepted + rounds, "draft_accepted": draft_accepted,
            "accepted": self.emitted, "draft_delivered": self.kept, "tokens": self.tokens,
            "histogram": self.histogram, "partial": self.partial,
        })
    }

    fn complete(&self, reused: bool) -> Result<()> {
        let [zero, one, a, b, c, d, e, seven] = self.histogram;
        ensure!(
            zero > 0 && one > 0 && a + b + c + d + e > 0 && seven > 0 && self.partial > 0 && reused,
            "INCONCLUSIVE: need 0, 1, 2..6 and 7 accepted, a partial last round and reuse after cancel, observed {} reused={reused}",
            self.evidence()
        );
        Ok(())
    }
}

// Recount independently from the raw IDs. A prefill supplies the first
// token. Every later token must come from the verifier's accepted prefix
// plus at most its one correction (or bonus). EOS counts as delivered.
fn recount(answer: &Answer, limit: usize, eos: &[i32]) -> Result<(Counts, Option<usize>)> {
    ensure!(
        answer.prompt_tokens == answer.prompt_ids.len()
            && answer.prompt_tokens > 0
            && (1..=limit).contains(&answer.ids.len())
            && answer
                .prompt_ids
                .iter()
                .chain(&answer.ids)
                .all(|&id| id < 248320),
        "invalid input or output IDs or lengths"
    );
    let stop = answer.ids.iter().position(|&id| eos.contains(&(id as i32)));
    ensure!(
        if answer.stop {
            stop == Some(answer.ids.len() - 1)
        } else {
            stop.is_none() && answer.ids.len() == limit
        },
        "inconsistent EOS or length stop"
    );
    let mut cut = None;
    let mut counts = Counts {
        tokens: 1,
        ..Counts::default()
    };
    for (i, r) in answer.rounds.iter().enumerate() {
        let accepted = r
            .drafts
            .iter()
            .zip(&r.verify)
            .take_while(|(draft, target)| draft == target)
            .count();
        ensure!(
            r.drafts
                .iter()
                .chain(&r.verify)
                .all(|id| (0..248320).contains(id))
                && r.accepted == accepted
                && (1..=accepted + 1).contains(&r.emitted),
            "round {i} invalid proposal, verifier, acceptance or emission count"
        );
        if r.emitted < accepted + 1 {
            ensure!(i + 1 == answer.rounds.len(), "short nonterminal round {i}");
            counts.partial += 1;
        }
        if r.emitted >= 2 && cut.is_none() {
            cut = Some(counts.tokens + 1);
        }
        let end = counts.tokens + r.emitted;
        ensure!(
            answer.ids.get(counts.tokens..end).is_some_and(|ids| {
                ids.iter()
                    .copied()
                    .eq(r.verify[..r.emitted].iter().map(|&id| id as u32))
            }),
            "round {i} delivered IDs differ from verifier prefix"
        );
        counts.tokens = end;
        counts.histogram[accepted] += 1;
        counts.emitted += r.emitted;
        counts.kept += accepted.min(r.emitted);
    }
    ensure!(counts.tokens == answer.ids.len(), "unaccounted output IDs");
    Ok((counts, cut))
}

pub(super) fn counters(answer: &Answer, limit: usize, eos: &[i32]) -> Result<Value> {
    Ok(recount(answer, limit, eos)?.0.evidence())
}

fn compare(reader: &mut impl Read, actual: &[u8]) -> Result<()> {
    let mut expected = Vec::with_capacity(actual.len());
    reader
        .take(u64::try_from(actual.len())?)
        .read_to_end(&mut expected)
        .context("INCONCLUSIVE: unreadable TP1 rounds reference")?;
    if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
        bail!(
            "byte {i} differs, TP1={:02x} PP4={:02x}",
            expected[i],
            actual[i]
        );
    }
    ensure!(
        actual.len() == expected.len(),
        "INCONCLUSIVE: incomplete TP1 rounds reference"
    );
    Ok(())
}

fn finish(reader: &mut impl Read) -> Result<()> {
    compare(reader, b"END")?;
    ensure!(
        reader.read(&mut [0])? == 0,
        "extra data in TP1 rounds reference"
    );
    Ok(())
}

// In Q4Rounds2 a request ends with an answer line, then the committed row
// count and binary state. Read the reference's own line boundaries. Using
// the PP4 digit widths or round count here would misalign the state after
// a changed proposal. The raw line comparison still decides equality.
#[derive(Default)]
struct Report {
    drafts: Option<String>,
    verify: Option<String>,
    ids: Option<String>,
    line: Option<String>,
    state: Vec<String>,
    lengths: Option<(usize, usize)>,
    equal_layers: Vec<usize>,
    first: Option<(u64, u64)>,
}

fn difference(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then_some(a.len().min(b.len())))
}

fn ids_delta(tp1: &Value, pp4: &Value, label: &str) -> Result<Option<String>> {
    let a = tp1.as_array().context("INCONCLUSIVE: missing TP1 IDs")?;
    let b = pp4.as_array().context("missing PP4 IDs")?;
    let i = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    Ok((i != a.len() || i != b.len()).then(|| format!("{label} index={i} TP1={tp1} PP4={pp4}")))
}

// Prefix lengths can diverge when a different guess changes delivery.
// Keep each file's own field widths and compare their logical overlap.
// One mismatching plane never changes the origin of the next one.
struct Planes<'a, R> {
    reader: &'a mut R,
    buf: &'a mut [u8],
    actual: &'a [u8],
    differences: &'a mut Vec<String>,
}

impl<R: Read> Planes<'_, R> {
    fn skip_reference(&mut self, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let bytes = u64::try_from(bytes)?;
        let got = std::io::copy(&mut self.reader.by_ref().take(bytes), &mut std::io::sink())?;
        ensure!(got == bytes, "INCONCLUSIVE: incomplete TP1 KV field");
        Ok(())
    }

    fn field(
        &mut self,
        label: &str,
        tp1: Range<usize>,
        pp4: Range<usize>,
        width: usize,
        step: usize,
    ) -> Result<()> {
        let (plane, tail) = self
            .actual
            .split_at_checked(pp4.len() * width)
            .context("PP4 KV field too short")?;
        self.actual = tail;
        let start = tp1.start.max(pp4.start);
        let end = tp1.end.min(pp4.end);
        if end <= start {
            return self.skip_reference(tp1.len() * width);
        }
        self.skip_reference((start - tp1.start) * width)?;
        let overlap = &plane[(start - pp4.start) * width..(end - pp4.start) * width];
        let mut reported = false;
        let stride = self.buf.len();
        for (i, piece) in overlap.chunks(stride).enumerate() {
            let bytes = &mut self.buf[..piece.len()];
            self.reader
                .read_exact(bytes)
                .with_context(|| format!("INCONCLUSIVE: incomplete TP1 {label}"))?;
            if !reported && let Some(j) = difference(bytes, piece) {
                let offset = i * stride + j;
                let row = (start + offset / width) * step;
                self.differences.push(format!(
                    "{label} row={row} byte_in_row={} TP1={:02x} PP4={:02x}",
                    offset % width,
                    bytes[j],
                    piece[j]
                ));
                reported = true;
            }
        }
        self.skip_reference((tp1.end - end) * width)
    }
}

impl Report {
    fn exact(&mut self, label: &str, raw: &[u8], actual: &Value) -> Result<()> {
        if self.line.is_none() {
            let pp4 = serde_json::to_vec(actual)?;
            if let Some(i) = difference(raw, &pp4) {
                self.line = Some(format!(
                    "{label} byte={i} TP1={} PP4={actual}",
                    String::from_utf8_lossy(raw)
                ));
            }
        }
        Ok(())
    }

    fn round(
        &mut self,
        i: usize,
        raw: &[u8],
        expected: &Value,
        actual: Option<&Value>,
    ) -> Result<()> {
        ensure!(
            expected["round"] == i
                && expected["drafts"].as_array().is_some_and(|a| a.len() == 7)
                && expected["verify"].as_array().is_some_and(|a| a.len() == 8),
            "INCONCLUSIVE: malformed TP1 round {i}"
        );
        let Some(actual) = actual else {
            self.missing(i, "PP4");
            return Ok(());
        };
        let label = format!("round={i}");
        self.exact(&label, raw, actual)?;
        if self.drafts.is_none() {
            self.drafts = ids_delta(&expected["drafts"], &actual["drafts"], &label)?;
        }
        if self.verify.is_none() {
            self.verify = ids_delta(&expected["verify"], &actual["verify"], &label)?;
        }
        Ok(())
    }

    fn missing(&mut self, i: usize, arm: &str) {
        let reason = format!("round={i} missing on {arm}");
        self.drafts.get_or_insert_with(|| reason.clone());
        self.verify.get_or_insert_with(|| reason.clone());
        self.line.get_or_insert(reason);
    }

    // The chunks writer emits the u64 prefix followed by (history, KV)
    // for each of the four stages. Main layers are K, V, then one index
    // per quartet. The trailing draft window stores all K before all V.
    fn committed_part(
        &mut self,
        reader: &mut impl Read,
        buf: &mut [u8],
        rows: usize,
        part: usize,
        data: &[u8],
    ) -> Result<()> {
        ensure!(
            !buf.is_empty() && !data.is_empty(),
            "empty committed region"
        );
        if part == 0 {
            let mut header = [0; 8];
            reader
                .read_exact(&mut header)
                .context("INCONCLUSIVE: incomplete TP1 committed length")?;
            let tp1 = usize::try_from(u64::from_le_bytes(header))?;
            ensure!(
                (1..=262144).contains(&tp1),
                "INCONCLUSIVE: invalid TP1 committed length"
            );
            ensure!(
                data == (rows as u64).to_le_bytes(),
                "invalid PP4 committed length"
            );
            if tp1 != rows {
                self.state.push(format!("rows TP1={tp1} PP4={rows}"));
            }
            self.lengths = Some((tp1, rows));
            return Ok(());
        }
        let (tp1, pp4) = self.lengths.context("missing committed row counts")?;
        let stage = (part - 1) / 2;
        ensure!(stage < 4 && pp4 == rows, "invalid committed state region");
        let mut planes = Planes {
            reader,
            buf,
            actual: data,
            differences: &mut self.state,
        };
        if part % 2 == 1 {
            planes.field(&format!("stage={stage} history"), 0..1, 0..1, data.len(), 1)?;
            return Ok(());
        }
        // The first element is the global layer number, including the
        // intervening recurrent layers, not the per-stage KV slot.
        let layers: [&[usize]; 4] = [&[3, 7], &[11, 15, 19], &[23, 27, 31], &[35, 39]];
        for layer in layers[stage] {
            let before = planes.differences.len();
            let name = format!("stage={stage} main_kv layer={layer}");
            for (field, width) in [("K", 512), ("K_scale", 8), ("V", 512), ("V_scale", 8)] {
                planes.field(&format!("{name} field={field}"), 0..tp1, 0..pp4, width, 1)?;
            }
            planes.field(
                &format!("{name} field=index"),
                0..tp1 / 4,
                0..pp4 / 4,
                256,
                4,
            )?;
            if planes.differences.len() == before {
                self.equal_layers.push(*layer);
            }
        }
        if stage == 3 {
            let window = |n: usize| n.saturating_sub(2048)..n;
            for field in ["K", "V"] {
                for layer in 0..5 {
                    let label = format!("stage=3 draft_kv layer={layer} field={field}");
                    planes.field(&label, window(tp1), window(pp4), 256, 1)?;
                    planes.field(&format!("{label}_scale"), window(tp1), window(pp4), 8, 1)?;
                }
            }
        }
        ensure!(planes.actual.is_empty(), "unaccounted PP4 KV bytes");
        Ok(())
    }

    fn finish(self, index: usize, state: Result<usize>) -> Result<()> {
        let status = |changed| if changed { "differ" } else { "equal" };
        let committed = if !self.state.is_empty() {
            "differ"
        } else if state.is_err() {
            "incomplete"
        } else {
            "equal"
        };
        println!(
            "PP4_CHECK request={index} drafts={} verify={} delivered_ids={} committed_state={}",
            status(self.drafts.is_some()),
            status(self.verify.is_some()),
            status(self.ids.is_some()),
            committed
        );
        if let Some((tp1, pp4)) = self.first {
            println!("PP4_FIRST request={index} TP1={tp1} PP4={pp4}");
        }
        for (kind, diff) in [
            ("drafts", &self.drafts),
            ("verify", &self.verify),
            ("delivered_ids", &self.ids),
            ("raw_line", &self.line),
        ] {
            if let Some(diff) = diff {
                println!("PP4_DIFF request={index} {kind} {diff}");
            }
        }
        if let Some((tp1, pp4)) = self.lengths {
            println!(
                "PP4_KV request={index} rows_tp1={tp1} rows_pp4={pp4} common_rows={} equal_main_layers={:?}",
                tp1.min(pp4),
                self.equal_layers
            );
        }
        for diff in &self.state {
            println!("PP4_DIFF request={index} committed_state {diff}");
        }
        state?;
        ensure!(
            self.line.is_none() && self.state.is_empty(),
            "FAIL: TP1 and PP4 differ for request {index}"
        );
        Ok(())
    }
}

fn inspect(reader: &mut impl BufRead, rounds: &[Value], answer: &Value) -> Result<Report> {
    let mut report = Report::default();
    let mut raw = Vec::new();
    let mut i = 0;
    loop {
        raw.clear();
        reader
            .read_until(b'\n', &mut raw)
            .context("INCONCLUSIVE: unreadable TP1 round")?;
        ensure!(
            raw.pop() == Some(b'\n'),
            "INCONCLUSIVE: incomplete TP1 round or answer"
        );
        let expected: Value =
            serde_json::from_slice(&raw).context("INCONCLUSIVE: invalid TP1 round or answer")?;
        if expected.get("round").is_some() {
            report.round(i, &raw, &expected, rounds.get(i))?;
            i += 1;
        } else {
            ensure!(
                expected["counts"]["rounds"] == i,
                "INCONCLUSIVE: wrong TP1 round count"
            );
            if i < rounds.len() {
                report.missing(i, "TP1");
            }
            report.exact("answer", &raw, answer)?;
            report.ids = ids_delta(&expected["ids"], &answer["ids"], "output")?;
            report.first = Some((
                expected["ids"][0]
                    .as_u64()
                    .context("INCONCLUSIVE: missing first TP1 ID")?,
                answer["ids"][0].as_u64().context("missing first PP4 ID")?,
            ));
            return Ok(report);
        }
    }
}

enum Trace {
    Record(BufWriter<File>),
    Check(BufReader<File>),
    Off,
}

struct Observation {
    counts: Counts,
    ids: Vec<u32>,
    cut: Option<usize>,
}

impl Trace {
    fn line(&mut self, value: Value) -> Result<()> {
        match self {
            Self::Record(w) => Ok(writeln!(w, "{value}")?),
            Self::Check(r) => compare(r, format!("{value}\n").as_bytes()),
            Self::Off => Ok(()),
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Self::Record(mut w) => {
                w.write_all(b"END")?;
                Ok(w.flush()?)
            }
            Self::Check(mut r) => finish(&mut r),
            Self::Off => Ok(()),
        }
    }

    fn request(
        &mut self,
        engine: &mut LocalEngine,
        index: usize,
        prompt: &str,
        limit: usize,
        eos: &[i32],
    ) -> Result<Observation> {
        self.line(json!({"request": index, "prompt": prompt, "limit": limit}))?;
        let (answer, after) = match self {
            Self::Off => (
                engine.generate(prompt, limit, &AtomicBool::new(false))?,
                None,
            ),
            _ => {
                let (a, c) = engine.observe_rounds(prompt, limit)?;
                (a, Some(c))
            }
        };
        let (counts, cut) = recount(&answer, limit, eos)?;
        self.line(json!({"prompt_tokens": answer.prompt_tokens, "prompt_ids": answer.prompt_ids}))
            .context("input IDs")?;
        let rounds: Vec<_> = answer
            .rounds
            .iter()
            .enumerate()
            .map(|(i, r)| {
                json!({
                    "round": i, "drafts": r.drafts, "verify": r.verify,
                    "draft_accepted": r.accepted, "verified": r.accepted + 1,
                    "accepted": r.emitted, "draft_delivered": r.emitted.min(r.accepted),
                })
            })
            .collect();
        let stop = if answer.stop { "eos" } else { "length" };
        let terminal = json!({
            "ids": answer.ids, "text": answer.text, "stop": stop, "counts": counts.evidence()
        });
        if let Some(state) = after {
            match self {
                Self::Record(w) => {
                    for line in rounds.iter().chain([&terminal]) {
                        writeln!(w, "{line}")?;
                    }
                    super::chunks::committed(&state, &answer, true, |data| {
                        w.write_all(data).context("writing TP1 committed state")
                    })?;
                }
                Self::Check(r) => {
                    let mut report = inspect(r, &rounds, &terminal)?;
                    if report.line.is_some() {
                        println!("PP4_OUTPUT request={index} ids={}", terminal["ids"]);
                    }
                    let rows = answer.prompt_tokens + answer.ids.len() - 1;
                    let mut scratch = vec![0; 256 * 1024];
                    let mut part = 0;
                    let result = super::chunks::committed(&state, &answer, false, |data| {
                        let current = part;
                        part += 1;
                        report.committed_part(r, &mut scratch, rows, current, data)
                    });
                    report.finish(index, result)?;
                }
                Self::Off => bail!("state with no rounds trace"),
            }
        }
        println!(
            "request={index} rows={} limit={limit} stop={stop} counts={} text={:?}",
            answer.prompt_tokens,
            counts.evidence(),
            answer.text
        );
        Ok(Observation {
            counts,
            ids: answer.ids,
            cut,
        })
    }
}

pub(super) fn run(root: &Path, prompts: &[String], limit: usize, mode: Mode) -> Result<()> {
    use onecat_plan::qwen4_pp::PageOrder;
    let format = match PageOrder::load()? {
        PageOrder::Native => "Q4Rounds2",
        PageOrder::Ascending => "Q4Rounds3",
    };
    let reference = matches!(mode, Mode::RecordTp1(_));
    let (mut trace, label) = match mode {
        Mode::CheckInputs => return pp4_rounds::check_inputs(root, prompts, limit),
        Mode::Greedy => (Trace::Off, "GREEDY PP4"),
        Mode::RecordTp1(path) => (
            Trace::Record(BufWriter::new(File::create_new(path)?)),
            "REFERENCE TP1",
        ),
        Mode::CheckTp1(path) => (Trace::Check(BufReader::new(File::open(path)?)), "PASS PP4"),
    };
    let proof = !matches!(trace, Trace::Off);
    ensure!(
        !prompts.is_empty() && limit > 0,
        "need prompts and a positive limit"
    );
    ensure!(
        !proof || prompts.len() >= 2,
        "round proof needs two prompts for slot reuse"
    );
    let eos = ModelConfig::from_model_dir(root)?.eos_token_ids;
    trace
        .line(json!({
            "format": format, "width": 7, "requests": prompts.len(), "limit": limit, "eos": eos
        }))
        .context("TP1 rounds header")?;
    let mut engine = if reference {
        LocalEngine::reference(root)?
    } else {
        LocalEngine::open(root, 262144)?
    };
    let mut total = Counts::default();
    let mut replay = None;
    for (i, prompt) in prompts.iter().enumerate() {
        let observed = trace
            .request(&mut engine, i, prompt, limit, &eos)
            .with_context(|| format!("request {i}"))?;
        total.add(&observed.counts);
        if proof && replay.is_none() {
            replay = observed
                .cut
                .map(|short| (i, observed.ids[..short].to_vec()));
        }
    }
    let mut requests = prompts.len();
    if proof {
        // The same compared rounds select the same real request and cap
        // on each side. Interrupt a different request during verification,
        // then use the released slot and stop inside a matching prefix.
        let (i, prefix) = replay.context("INCONCLUSIVE: no multi-token round to trim")?;
        let short = prefix.len();
        let cancel = prompts
            .iter()
            .position(|prompt| *prompt != prompts[i])
            .context("INCONCLUSIVE: need two distinct prompts to check cancellation")?;
        engine.cancel_during_verify(&prompts[cancel])?;
        trace.line(json!({"cancel_verify": cancel, "reuse": i, "limit": short}))?;
        let observed = trace
            .request(&mut engine, requests, &prompts[i], short, &eos)
            .context("request after cancellation")?;
        ensure!(
            observed.ids == prefix,
            "replayed prefix changed after cancellation"
        );
        total.add(&observed.counts);
        requests += 1;
        let reused = observed.counts.partial == 1;
        println!("cancel=verify prompt={cancel} reuse={i} limit={short} trimmed={reused}");
        total.complete(reused)?;
    }
    trace.line(json!({"total": total.evidence(), "requests": requests}))?;
    trace.finish()?;
    println!(
        "{label} ROUNDS requests={requests} counts={}",
        total.evidence()
    );
    Ok(())
}

#[cfg(test)]
#[path = "pp4_judge_tests.rs"]
mod tests;

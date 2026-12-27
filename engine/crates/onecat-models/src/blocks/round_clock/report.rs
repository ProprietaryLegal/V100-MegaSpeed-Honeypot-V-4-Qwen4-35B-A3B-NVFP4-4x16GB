// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::{
    Arm, Packet, Reading, closes, mpsc,
    parts::{self, Part},
    peers,
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

type Round<const R: usize> = [Packet; R];
// 233 dispatches including warmup and the following marker at up to
// eight tokens each leave room for a short prompt in the 2048 graph.
const WINDOW: usize = 224;
const N: f64 = (WINDOW / 8) as f64; // each arm in each half
const GRAPHS: [&str; 3] = ["draft", "layer0", "tail"];

pub(super) fn consume<const R: usize>(rx: mpsc::Receiver<Packet>, rows: i32) -> Result<()> {
    let mut pending = BTreeMap::<u64, Vec<Packet>>::new();
    let mut window = Vec::<Round<R>>::with_capacity(WINDOW);
    for p in rx {
        let id = p.id;
        let packets = pending.entry(id).or_default();
        ensure!(
            p.rank < R && packets.iter().all(|v| v.rank != p.rank),
            "duplicate or invalid rank"
        );
        packets.push(p);
        if packets.len() < R {
            continue;
        }
        let mut group = pending.remove(&id).context("missing group")?;
        group.sort_by_key(|v| v.rank);
        let r: Round<R> = group
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing rank"))?;
        ensure!(
            r.iter()
                .all(|p| p.short == r[0].short && p.chat == r[0].chat && p.kv == r[0].kv),
            "rank graph mismatch"
        );
        if let Some(last) = window.last().map(|r| &r[0])
            && (last.chat != r[0].chat || last.short != r[0].short || last.id + 1 != id)
        {
            eprintln!(
                "Q4_CLOCK PARTIAL changed request or graph after {} rounds",
                window.len()
            );
            window.clear();
        }
        if window.is_empty() && !id.is_multiple_of(8) {
            continue;
        }
        window.push(r);
        if window.len() == WINDOW {
            report(&window, rows)?;
            window.clear();
        }
    }
    Ok(())
}

#[derive(Default)]
struct Fold {
    bare: f64,
    outer_wall: f64,
    cut_wall: f64,
    outer: [f64; 8],
    cut: [f64; 8],
    gpu: [f64; 4],
    drained: [f64; 4],
    inner: [f64; 3],
    host: [f64; 5],
    copies: [f64; 2],
    check: f64,
    after: f64,
    count: [usize; 4],
}
fn add<const L: usize>(sum: &mut [f64; L], row: &[f64; L], n: f64) {
    for (dst, v) in sum.iter_mut().zip(row) {
        *dst += v / n;
    }
}

impl Fold {
    fn record<const R: usize>(&mut self, r: &Round<R>) -> Result<()> {
        let p = &r[0];
        let arm = Arm::at(p.id);
        self.count[arm as usize] += 1;
        ensure!(p.wall.is_finite() && p.wall > 0., "invalid wall");
        match arm {
            Arm::Bare => self.bare += p.wall / N,
            Arm::Drain => {}
            Arm::Outer => {
                self.outer_wall += p.wall / N;
                self.check += p.check / N;
                self.after += p.after / N;
            }
            Arm::Cut => self.cut_wall += p.wall / N,
        }
        for rank in r {
            let n = N * R as f64;
            let m = match (&rank.data, arm) {
                (Reading::Bare, Arm::Bare) | (Reading::Drain, Arm::Drain) => continue,
                (Reading::Outer(m), Arm::Outer) => {
                    self.gpu[rank.rank] += m.gpu / N;
                    self.drained[rank.rank] += m.drained / N;
                    add(&mut self.outer, &m.spans, n);
                    if rank.rank == 0 {
                        add(&mut self.host, &m.host, N);
                        add(&mut self.copies, &m.copies, N);
                    }
                    m
                }
                (Reading::Cut(m, nodes), Arm::Cut) => {
                    add(&mut self.cut, &m.spans, n);
                    for (g, graph) in nodes.iter().enumerate() {
                        ensure!(
                            graph.times.len() == graph.names.len() && !graph.times.is_empty(),
                            "empty or incomplete cut"
                        );
                        for &t in &graph.times {
                            ensure!(t.is_finite() && t >= 0., "invalid node time");
                            self.inner[g] += f64::from(t) / n;
                        }
                    }
                    m
                }
                _ => anyhow::bail!("wrong measurement arm"),
            };
            ensure!(
                m.spans
                    .iter()
                    .chain(&m.host)
                    .chain(&m.copies)
                    .all(|v| v.is_finite() && *v >= 0.),
                "invalid event"
            );
            ensure!(
                closes(m.gpu, m.spans.iter().sum()),
                "outer intervals do not close"
            );
        }
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct Cost {
    calls: usize,
    raw: f64,
    corrected: f64,
    exchange: f64,
    wait: f64,
}

impl Cost {
    fn plus(&mut self, other: Self) {
        self.calls += other.calls;
        self.raw += other.raw;
        self.corrected += other.corrected;
        self.exchange += other.exchange;
        self.wait += other.wait;
    }
    fn show(&self, label: &str) {
        eprintln!(
            "Q4_CLOCK {label} launches={} raw_us={:.3} estimate_us={:.3} exchange_common_us={:.3} wait_skew_us={:.3}",
            self.calls, self.raw, self.corrected, self.exchange, self.wait
        );
    }
}

// Summarize the same untrimmed samples used for closure. The delay
// threshold controls only which individual IDs get extra log lines.
const DELAY: f64 = 250.;

fn profile(values: &mut [f64]) -> Result<(f64, f64, f64, usize)> {
    ensure!(
        !values.is_empty() && values.iter().all(|v| v.is_finite() && *v > 0.),
        "bad timing sample"
    );
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    let median = (values[(n - 1) / 2] + values[n / 2]) * 0.5;
    let count = values.iter().filter(|&&x| x > median + DELAY).count();
    Ok((
        median,
        values[(95 * n).div_ceil(100) - 1],
        values[n - 1],
        count,
    ))
}

fn delays<const R: usize>(window: &[Round<R>]) -> Result<()> {
    // Outer at phase 5 pays for reading the previous cut. Phase 1 follows
    // bare. Neither phase gets any extra device events for this report.
    for arm in [Arm::Bare, Arm::Outer, Arm::Cut, Arm::Drain] {
        let rounds = window.iter().filter(|r| Arm::at(r[0].id) == arm);
        let mut wall: Vec<_> = rounds.clone().map(|r| r[0].wall).collect();
        let (median, p95, max, slow) = profile(&mut wall)?;
        eprintln!(
            "Q4_CLOCK MEASURED arm={arm:?} n={} median_us={median:.3} p95_us={p95:.3} max_us={max:.3} over_median_plus_250={slow}",
            wall.len()
        );
        for r in rounds {
            let p = &r[0];
            let (id, phase) = (p.id, p.id % 8);
            let mut ple = [0.; R];
            let mut gap = [0.; R];
            let mut before_ple = [0.; R];
            let mut drained = [0.; R];
            let mut tail = [0.; R];
            for q in r {
                if let Reading::Cut(m, _) | Reading::Outer(m) = &q.data {
                    gap[q.rank] = m.spans[7];
                    before_ple[q.rank] = m.spans[3];
                    drained[q.rank] = m.drained;
                    tail[q.rank] = m.spans[4];
                }
                if let Reading::Cut(_, graphs) = &q.data {
                    let g = &graphs[2];
                    ple[q.rank] = g
                        .names
                        .iter()
                        .zip(&g.times)
                        .take_while(|(s, _)| !s.contains("gdn_verify"))
                        .filter(|(s, _)| s.contains("hcx_h") || (R == 1 && s.contains("hc_")))
                        .map(|(_, t)| f64::from(*t))
                        .sum();
                }
            }
            if p.wall < max
                && p.wall <= median + DELAY
                && (R == 1 || peers(std::array::from_fn(|i| ple[i]), false).1 <= DELAY)
                && !gap.iter().chain(&before_ple).any(|&x| x > DELAY)
            {
                continue;
            }
            let half = if (id - window[0][0].id) % 16 < 8 {
                "cal"
            } else {
                "val"
            };
            let workers = r.each_ref().map(|q| q.worker.dispatch_to_worker);
            let queued = r.each_ref().map(|q| q.worker.dispatch_to_tail);
            let read = r.each_ref().map(|q| q.worker.previous_read);
            eprintln!(
                "Q4_CLOCK MEASURED detail id={id} arm={arm:?} phase={phase} {half} kv={} wall_us={:.3} check={:.3} after={:.3} worker_us={workers:.2?} enqueue_tail_us={queued:.2?} prior_read_us={read:.2?}",
                p.kv, p.wall, p.check, p.after
            );
            if arm.measures() {
                let next_worker = r.each_ref().map(|q| q.worker.next_worker);
                let next_draft = r.each_ref().map(|q| q.worker.next_draft);
                eprintln!(
                    "Q4_CLOCK MEASURED events id={id} gap_ple_us={before_ple:.2?} tail_us={tail:.2?} gap_next_us={gap:.2?} drained_us={drained:.2?} next_worker_us={next_worker:.2?} next_draft_us={next_draft:.2?}"
                );
                if arm == Arm::Cut {
                    eprintln!("Q4_CLOCK MEASURED cut id={id} ple_hc_us={ple:.2?}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn delay_limit_counts_one_large_wait_without_trimming_it() -> Result<()> {
    let mut values = [5232.; 56];
    values[0] += 250.;
    values[19] += 9200.;
    assert_eq!(profile(&mut values)?, (5232., 5232., 14432., 1));
    values[8] = f64::NAN;
    assert!(profile(&mut values).is_err());
    Ok(())
}

fn report<const R: usize>(window: &[Round<R>], rows: i32) -> Result<()> {
    let first = &window.first().context("no clock rounds")?[0];
    let last = &window.last().context("no last round")?[0];
    let mut train = Fold::default();
    let mut test = Fold::default();
    let mut cuts = Vec::new();
    for (i, r) in window.iter().enumerate() {
        if i % 16 < 8 {
            train.record(r)?;
        } else {
            test.record(r)?;
            if matches!(r[0].data, Reading::Cut(..)) {
                cuts.push(r);
            }
        }
    }
    ensure!(
        train.count == [N as usize; 4] && test.count == train.count,
        "unbalanced arms"
    );
    eprintln!(
        "Q4_CLOCK MEASURED us/round tp{R} graph={} chat={} kv={}..{} rounds={} calibration_and_validation_each_per_arm={N} rows={rows}",
        if first.short { "short" } else { "long" },
        first.chat,
        first.kv,
        last.kv,
        window.len()
    );
    delays(window)?;
    for (name, f) in [("calibration", &train), ("validation", &test)] {
        eprintln!(
            "Q4_CLOCK {name} bare_wall={:.3} outer_wall={:.3} cut_wall={:.3} outer_gpu_by_rank={:?} outer_spans={:?} cut_spans={:?} inner={:?}",
            f.bare,
            f.outer_wall,
            f.cut_wall,
            &f.gpu[..R],
            f.outer,
            f.cut,
            f.inner
        );
    }
    eprintln!(
        "Q4_CLOCK MEASURED rank0 overlapping host dispatch_worker={:.3} setup={:.3} ple_anchor={:.3} draft_fence={:.3} ple_guesses_enqueue={:.3} check_commit={:.3} after_check_to_dispatch={:.3} copy_draft_ids={:.3} copy_verify_ids={:.3}",
        test.host[0],
        test.host[1],
        test.host[2],
        test.host[3],
        test.host[4],
        test.check,
        test.after,
        test.copies[0],
        test.copies[1]
    );
    eprintln!(
        "Q4_CLOCK MEASURED sync_and_result_done_to_next_upload_us_by_rank={:?}",
        &test.drained[..R]
    );
    let mut totals = BTreeMap::<Part, Cost>::new();
    let mut symbols = BTreeMap::<(&str, &str), Cost>::new();
    let mut nodes_total = Cost::default();
    for (g, name) in GRAPHS.iter().enumerate() {
        let Reading::Cut(_, graphs) = &cuts.first().context("no cut")?[0].data else {
            anyhow::bail!("missing cut")
        };
        let labels = &graphs[g].names;
        let count = labels.len();
        let per = (train.inner[g] - train.outer[2 * g]) / count as f64;
        eprintln!(
            "Q4_CLOCK {name} nodes={count} train_outer={:.3} train_cut={:.3} train_inner={:.3} estimate_cut_cost_per_node={per:.4} validation_outer={:.3} validation_inner={:.3}",
            train.outer[2 * g],
            train.cut[2 * g],
            train.inner[g],
            test.outer[2 * g],
            test.inner[g]
        );
        let mut costs = vec![Cost::default(); count];
        for round in &cuts {
            let mut times = [&[][..]; R];
            for rank in round.iter() {
                let Reading::Cut(_, graphs) = &rank.data else {
                    anyhow::bail!("missing cut")
                };
                ensure!(
                    graphs[g].names == *labels,
                    "{name} kernel list differs on rank {}",
                    rank.rank
                );
                times[rank.rank] = &graphs[g].times;
            }
            for (i, (s, c)) in labels.iter().zip(&mut costs).enumerate() {
                let elapsed = times.map(|t| f64::from(t[i]));
                let mean = elapsed.iter().sum::<f64>() / R as f64;
                c.calls = 1;
                c.raw += mean / N;
                c.corrected += (mean - per) / N;
                if parts::exchange(s) {
                    ensure!(R == 4, "unexpected exchange {s} on TP{R}");
                    let (common, wait) = peers(
                        std::array::from_fn(|i| elapsed[i]),
                        s.contains("pair_exchange"),
                    );
                    c.exchange += (common - per) / N;
                    c.wait += wait / N;
                }
            }
        }
        let split = parts::split(g, labels, R == 1).inspect_err(|_| {
            for (i, s) in labels.iter().enumerate() {
                eprintln!("Q4_CLOCK {name} node={i} {s}");
            }
        })?;
        for ((part, cost), label) in split.into_iter().zip(costs).zip(labels.iter()) {
            totals.entry(part).or_default().plus(cost);
            symbols.entry((part.0, label)).or_default().plus(cost);
            nodes_total.plus(cost);
        }
    }
    for (Part(kind, part), cost) in totals {
        cost.show(&format!("kind={kind} part={part}"));
    }
    for ((kind, s), cost) in symbols {
        cost.show(&format!("kind={kind} symbol={s}"));
    }
    nodes_total.show("all_cut_nodes");
    let idle = test.outer.iter().skip(1).step_by(2).sum::<f64>();
    let sync = test.outer[6];
    let outer_cost = train.outer.iter().sum::<f64>() - train.bare;
    let estimate = nodes_total.corrected + idle + sync - outer_cost;
    let outer = test.outer.iter().sum::<f64>();
    let error = (estimate - test.bare) * 100. / test.bare;
    let status = if closes(test.bare, estimate) && closes(test.outer_wall, outer) {
        "PASS"
    } else {
        "INCONCLUSIVE"
    };
    eprintln!(
        "Q4_CLOCK ESTIMATE outer_cost={outer_cost:.3} node_cost={:.3} cut_wall_cost={:.3} gap_metadata={:.3} gap_ple={:.3} gap_sync={:.3} gap_next={:.3} idle_compute_stream={idle:.3} sync={sync:.3}",
        train.inner.iter().sum::<f64>() - train.outer[0] - train.outer[2] - train.outer[4],
        train.cut_wall - train.bare,
        test.outer[1],
        test.outer[3],
        test.outer[5],
        test.outer[7]
    );
    eprintln!(
        "Q4_CLOCK {status} rounds={} bare_us={:.3} parts_us={estimate:.3} error_pct={error:.4} outer_wall_us={:.3} outer_gpu_us={outer:.3}",
        window.len(),
        test.bare,
        test.outer_wall
    );
    Ok(())
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One monotonic host clock across all four workers. A stage's columns,
//! including drain, must sum exactly to the prompt interval in nanoseconds.
use std::time::Duration;

use super::flow::{Id, Wait};
use anyhow::{Context, Result, ensure};
use onecat_models::qwen4_moe::pp4::Crossing;
use onecat_plan::qwen4_pp::CUTS;

#[derive(Clone, Copy, Default)]
pub(super) struct Sample {
    pub start: Duration,
    pub model_end: Duration,
    pub end: Duration,
    pub crossing: Crossing,
    pub rows: usize,
}

#[derive(Default)]
struct Totals {
    free: Duration,
    input: Duration,
    space: Duration,
    dispatch: Duration,
    work: Duration,
    upload: Duration,
    download: Duration,
    capture: Duration,
    full_service: Duration,
    full_work: Duration,
    full: usize,
    upload_bytes: usize,
    download_bytes: usize,
}
impl Totals {
    fn add(&mut self, s: Sample, wait: Wait) -> Result<()> {
        let service = s
            .model_end
            .checked_sub(s.start)
            .context("negative PP4 service")?;
        let copy = s.crossing;
        let work = service
            .checked_sub(copy.to_device + copy.to_host)
            .context("crossings longer than PP4 step")?;
        self.input += wait.input;
        self.space += wait.space;
        self.dispatch += wait.dispatch;
        self.work += work;
        self.upload += copy.to_device;
        self.download += copy.to_host;
        self.upload_bytes += copy.upload_bytes;
        self.download_bytes += copy.download_bytes;
        self.capture += s
            .end
            .checked_sub(s.model_end)
            .context("negative PP4 observation time")?;
        self.free = s.end;
        if s.rows == 4096 {
            self.full += 1;
            self.full_service += service;
            self.full_work += work;
        }
        ensure!(
            self.input
                + self.space
                + self.dispatch
                + self.work
                + self.upload
                + self.download
                + self.capture
                == self.free,
            "PP4 clock does not balance"
        );
        Ok(())
    }
}

pub(super) struct Timeline {
    steps: Vec<Vec<Sample>>,
}
impl Timeline {
    pub fn new(stages: usize) -> Self {
        Self {
            steps: vec![Vec::new(); stages],
        }
    }
    pub fn push(&mut self, id: Id, sample: Sample) -> Result<()> {
        let oracle = self.steps.len() == 1;
        let line = self
            .steps
            .get_mut(id.stage)
            .context("unplanned PP4 stage clock")?;
        ensure!(
            id.chunk == line.len() && (1..=4096).contains(&sample.rows),
            "crossed PP4 clock"
        );
        // The middle stage forwards input 20 by moving its host vector.
        let (up, down) = if oracle {
            (0, 0)
        } else {
            (
                [0, 20488, 20488, 32776][id.stage],
                [20488, 24584, 28680, 0][id.stage],
            )
        };
        let c = sample.crossing;
        ensure!(
            c.upload_bytes == sample.rows * up
                && c.download_bytes == sample.rows * down
                && (up == 0 || !c.to_device.is_zero())
                && (down == 0 || !c.to_host.is_zero()),
            "INCONCLUSIVE: missing PP4 transfers at {id:?}, {c:?}"
        );
        line.push(sample);
        Ok(())
    }

    pub fn report(&self, elapsed: Duration, peak: [usize; 3], proof: bool) -> Result<()> {
        let count = self.steps[0].len();
        ensure!(
            count > 0 && self.steps.iter().all(|r| r.len() == count),
            "missing stage clocks"
        );
        let mut totals = Vec::new();
        let mut overlaps = [0usize; 3];
        let mut max_busy = 0;
        for (stage, row) in self.steps.iter().enumerate() {
            let mut t = Totals::default();
            for (i, &s) in row.iter().enumerate() {
                let ready = if stage == 0 {
                    Duration::ZERO
                } else {
                    self.steps[stage - 1][i].end
                };
                let space = if stage + 1 == self.steps.len() || i < 2 {
                    Duration::ZERO
                } else {
                    self.steps[stage + 1][i - 2].end
                };
                let wait = Wait::split(t.free, ready, space, s.start)?;
                let active = |x: &Sample| x.start <= s.start && x.model_end > s.start;
                max_busy = max_busy.max(self.steps.iter().filter(|r| r.iter().any(active)).count());
                if stage > 0
                    && self.steps[stage - 1]
                        .iter()
                        .any(|prev| prev.model_end > s.start && prev.start < s.model_end)
                {
                    overlaps[stage - 1] += 1;
                }
                if proof {
                    println!(
                        "PP4_CHUNK stage={stage} chunk={i} rows={} start_ns={} model_end_ns={} end_ns={} input_ns={} full_cut_ns={} dispatch_ns={} h2d_ns={} d2h_ns={}",
                        s.rows,
                        s.start.as_nanos(),
                        s.model_end.as_nanos(),
                        s.end.as_nanos(),
                        wait.input.as_nanos(),
                        wait.space.as_nanos(),
                        wait.dispatch.as_nanos(),
                        s.crossing.to_device.as_nanos(),
                        s.crossing.to_host.as_nanos()
                    );
                }
                t.add(s, wait)?;
            }
            let drain = elapsed
                .checked_sub(t.free)
                .context("prompt ended before its stage")?;
            println!(
                "PP4_STAGE stage={stage} chunks={count} input_ns={} full_cut_ns={} dispatch_ns={} work_ns={} h2d_ns={} d2h_ns={} proof_ns={} drain_ns={} total_ns={} h2d_bytes={} d2h_bytes={} full_chunks={} full_service_ns={}",
                t.input.as_nanos(),
                t.space.as_nanos(),
                t.dispatch.as_nanos(),
                t.work.as_nanos(),
                t.upload.as_nanos(),
                t.download.as_nanos(),
                t.capture.as_nanos(),
                drain.as_nanos(),
                elapsed.as_nanos(),
                t.upload_bytes,
                t.download_bytes,
                t.full,
                t.full_service.as_nanos()
            );
            totals.push(t);
        }
        println!(
            "PP4_CLOCK stages={} chunks={count} wall_ns={} max_busy={max_busy} overlap_by_cut={overlaps:?} max_packets={peak:?}",
            self.steps.len(),
            elapsed.as_nanos()
        );
        if self.steps.len() == 4 && count >= 5 {
            if proof {
                ensure!(
                    overlaps.iter().all(|&n| n > 0) && peak.iter().all(|&n| (1..=2).contains(&n)),
                    "INCONCLUSIVE: missing overlap or packet evidence"
                );
            }
            let n = totals[0].full;
            ensure!(
                n > 0 && totals.iter().all(|s| s.full == n),
                "unmatched PP4 full chunks"
            );
            let service = std::array::from_fn(|i| totals[i].full_service.as_nanos() / n as u128);
            let work = std::array::from_fn(|i| totals[i].full_work.as_nanos() / n as u128);
            let (slow, trial) = trial_cut(service, work);
            println!(
                "PP4_BALANCE MEASURED full_chunks={n} mean_service_ns={service:?} mean_compute_ns={work:?} longest_stage={slow} ESTIMATE one_layer_trial={trial:?} model=mean_compute_per_layer_fixed_transfers"
            );
        }
        Ok(())
    }
}

// Diagnostic only. Hold transfer time fixed and move one average layer
// from the busiest stage to a neighbor if this reduces the peak.
// Neither the packed cuts nor live ownership can change at runtime.
fn trial_cut(service: [u128; 4], work: [u128; 4]) -> (usize, [usize; 5]) {
    let mut slow = 0;
    for s in 1..4 {
        if service[s] > service[slow] {
            slow = s;
        }
    }
    let cost = work[slow] / (CUTS[slow + 1] - CUTS[slow]) as u128;
    // Require a strictly lower peak. For equal improvements favor the
    // less loaded recipient, which leaves more room for transfer cost.
    let mut best = (service[slow], 0);
    let mut trial = CUTS;
    for s in 0usize..4 {
        if s.abs_diff(slow) != 1 {
            continue;
        }
        let mut time = service;
        time[slow] -= cost;
        time[s] += cost;
        let peak = time.into_iter().fold(0, u128::max);
        if (peak, time[s]) < best {
            best = (peak, time[s]);
            trial = CUTS;
            if s < slow {
                trial[slow] += 1;
            } else {
                trial[s] -= 1;
            }
        }
    }
    (slow, trial)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pp4_trial_only_changes_a_cut_if_estimated_peak_falls() {
        assert_eq!(
            trial_cut([90, 110, 105, 90], [80, 99, 90, 80]),
            (1, [0, 11, 21, 32, 40])
        );
        assert_eq!(trial_cut([90, 110, 110, 90], [80, 99, 99, 80]), (1, CUTS));
        assert_eq!(
            trial_cut([90, 110, 150, 80], [80, 99, 132, 64]),
            (2, [0, 10, 21, 31, 40])
        );
    }
    #[test]
    fn pp4_clock_counts_copies_and_proof_only_once() -> Result<()> {
        let us = Duration::from_micros;
        let s = Sample {
            start: us(12),
            model_end: us(42),
            end: us(50),
            rows: 4096,
            crossing: Crossing {
                to_device: us(4),
                to_host: us(3),
                ..Default::default()
            },
        };
        let mut t = Totals::default();
        t.add(s, Wait::split(us(0), us(6), us(11), us(12))?)?;
        assert_eq!(
            (t.work, t.capture, t.full_service, t.free),
            (us(23), us(8), us(30), us(50))
        );
        assert!(t.add(s, Wait::default()).is_err());
        let mut lines = Timeline::new(4);
        assert!(lines.push(Id { stage: 1, chunk: 0 }, s).is_err());
        Ok(())
    }
}

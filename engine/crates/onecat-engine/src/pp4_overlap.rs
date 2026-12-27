// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One monotonic host clock. Record only the first proven interval of
//! overlapping verification jobs on the middle stages, including transfers.
//! An admission counter alone does not show concurrent work.
use super::Key;
use anyhow::{Result, ensure};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
struct Interval {
    key: Key,
    start: Instant,
    end: Instant,
}

impl Interval {
    fn intersection(self, other: Self) -> Option<Duration> {
        if self.key.slot == other.key.slot {
            return None;
        }
        self.end
            .min(other.end)
            .checked_duration_since(self.start.max(other.start))
            .filter(|n| !n.is_zero())
    }
}

#[derive(Default)]
pub(super) struct Overlap {
    witnessed: AtomicBool,
    middle: Mutex<[Option<Interval>; 2]>,
}
impl Overlap {
    pub fn start(&self, stage: usize) -> Option<Instant> {
        ((1..=2).contains(&stage) && !self.witnessed.load(Ordering::Relaxed)).then(Instant::now)
    }
    pub fn end(&self, stage: usize, key: Key, start: Instant) -> Result<()> {
        let end = Instant::now();
        ensure!((1..=2).contains(&stage), "invalid PP4 clock stage");
        let mut last = self
            .middle
            .lock()
            .map_err(|_| anyhow::anyhow!("PP4 overlap clock poisoned"))?;
        last[stage - 1] = Some(Interval { key, start, end });
        if let [Some(a), Some(b)] = *last
            && let Some(t) = a.intersection(b)
            && t.as_micros() >= 100
            && !self.witnessed.swap(true, Ordering::Relaxed)
        {
            println!(
                "PP4_VERIFY_OVERLAP MEASURED stage1_slot={} stage2_slot={} overlap_us={}",
                a.key.slot,
                b.key.slot,
                t.as_micros()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pp4_verify_overlap_requires_distinct_concurrent_chats() {
        let t = Instant::now();
        let span = |slot, start, end| Interval {
            key: Key {
                slot,
                generation: 1,
            },
            start: t + Duration::from_micros(start),
            end: t + Duration::from_micros(end),
        };
        let a = span(2, 210, 710);
        assert_eq!(
            a.intersection(span(3, 100, 440)),
            Some(Duration::from_micros(230))
        );
        assert_eq!(a.intersection(span(2, 100, 440)), None);
        assert_eq!(a.intersection(span(0, 710, 900)), None);
        assert_eq!(a.intersection(span(0, 712, 900)), None);
    }
}

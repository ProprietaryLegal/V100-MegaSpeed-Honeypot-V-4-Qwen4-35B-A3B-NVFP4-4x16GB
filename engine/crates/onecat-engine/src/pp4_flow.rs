// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A stage holds its predecessor's packet through completion. The
//! difference of counters includes queued, producing and consuming jobs.
use anyhow::{Context, Result, ensure};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Id {
    pub stage: usize,
    pub chunk: usize,
}

pub(super) struct Flow {
    stages: usize,
    count: usize,
    start: [usize; 4],
    done: [usize; 4],
    pub high_water: [usize; 3],
    cancelled: bool,
}
impl Flow {
    pub fn new(stages: usize, count: usize) -> Result<Self> {
        ensure!(
            matches!(stages, 1 | 4) && (1..=65).contains(&count),
            "expected 1 or 4 ranks and 1..=65 chunks including a prefix cut"
        );
        Ok(Self {
            stages,
            count,
            start: [0; 4],
            done: [0; 4],
            high_water: [0; 3],
            cancelled: false,
        })
    }

    pub fn dispatch(&mut self) -> Option<Id> {
        if self.cancelled {
            return None;
        }
        for stage in (0..self.stages).rev() {
            let chunk = self.start[stage];
            if self.done[stage] != chunk
                || chunk == self.count
                || (stage > 0 && self.done[stage - 1] <= chunk)
            {
                continue;
            }
            if stage + 1 < self.stages {
                let used = chunk - self.done[stage + 1];
                if used >= 2 {
                    continue;
                }
                self.high_water[stage] = self.high_water[stage].max(used + 1);
            }
            self.start[stage] += 1;
            return Some(Id { stage, chunk });
        }
        None
    }

    pub fn complete(&mut self, id: Id) -> Result<()> {
        let Id { stage, chunk } = id;
        ensure!(
            stage < self.stages && self.done[stage] == chunk && self.start[stage] == chunk + 1,
            "stale or out-of-order chunk {id:?}"
        );
        self.done[stage] += 1;
        Ok(())
    }
    pub fn busy(&self) -> bool {
        self.start != self.done
    }
    pub fn finished(&self) -> bool {
        !self.cancelled && self.done[self.stages - 1] == self.count && !self.busy()
    }
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }
}

#[derive(Default)]
pub(super) struct Wait {
    pub input: Duration,
    pub space: Duration,
    pub dispatch: Duration,
}
impl Wait {
    pub fn split(
        free: Duration,
        ready: Duration,
        space: Duration,
        started: Duration,
    ) -> Result<Self> {
        let input = ready.saturating_sub(free);
        let available = ready.max(free);
        let dispatch = started
            .checked_sub(space.max(available))
            .context("PP4 job before dependency")?;
        Ok(Self {
            input,
            space: space.saturating_sub(available),
            dispatch,
        })
    }
}

#[cfg(test)]
#[path = "pp4_flow_tests.rs"]
mod tests;

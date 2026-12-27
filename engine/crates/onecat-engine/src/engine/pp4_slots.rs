// SPDX-License-Identifier: LicenseRef-MITNC-1.0

//! One local driver per disjoint chat region. A driver moves to its worker
//! for an entire request and returns with a sealed prefix or no prefix.
use std::cmp::Reverse;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use super::{FinishReason, Job, LocalEngine, SchedulerPhase, Server, Terminal, reject};
use crate::engine::single_node_control::CoordinatorExitGuard;
use crate::request::{CancellationToken, GenerateRequest};

#[cfg(test)]
#[path = "pp4_slots_tests.rs"]
mod tests;

enum State {
    Idle(Box<LocalEngine>),
    Active {
        cancel: CancellationToken,
        prompt: Option<u64>,
    },
}

struct Slot {
    index: usize,
    capacity: usize,
    last_use: usize,
    send: mpsc::Sender<(Box<LocalEngine>, Job)>,
    state: State,
}

struct Completed {
    driver: Box<LocalEngine>,
    terminal: Option<Terminal>,
}

#[derive(Debug, PartialEq, Eq)]
enum Placement {
    Run(usize),
    Wait,
    TooLarge,
}

/// What an idle region has for a request.
#[derive(Clone, Copy)]
struct Offer {
    /// Rows of the prompt it need not read again.
    hit: usize,
    /// It keeps no chat.
    empty: bool,
}

fn demand(prompt: usize, limit: usize, context: usize) -> usize {
    prompt + limit.min(context.saturating_sub(prompt))
}

/// None means the region is busy. The longest hit wins. Without one an
/// empty region comes first, the smallest that fits, which leaves a larger
/// one for a long request. If all keep a chat, the one longest unused goes,
/// whatever its size: by size, chats in turn would replace each other while
/// an old chat stays for good. The caller puts least recently used first.
fn choose(needed: usize, slots: impl IntoIterator<Item = (usize, Option<Offer>)>) -> Placement {
    let mut fit = false;
    let mut best = None;
    for (index, (capacity, offer)) in slots.into_iter().enumerate() {
        if capacity < needed {
            continue;
        }
        fit = true;
        if let Some(Offer { hit, empty }) = offer {
            let size = if empty { capacity } else { 0 };
            let key = (Reverse(hit), Reverse(empty), size, index);
            best = Some(best.map_or(key, |prev| key.min(prev)));
        }
    }
    match best {
        Some((_, _, _, i)) => Placement::Run(i),
        None if fit => Placement::Wait,
        None => Placement::TooLarge,
    }
}

struct Arrival {
    queued: Instant,
    prompt: Option<u64>,
}

impl Arrival {
    fn new(req: &GenerateRequest, prefix: bool) -> Self {
        // A collision can only delay admission. The driver checks actual
        // token IDs and generation stamps before reusing any state.
        let prompt = prefix.then(|| {
            let mut hash = DefaultHasher::new();
            req.prompt_tokens.hash(&mut hash);
            hash.finish()
        });
        Self {
            queued: Instant::now(),
            prompt,
        }
    }
}

impl Server {
    pub(super) fn run(&self, drivers: Vec<LocalEngine>) -> Result<()> {
        let shared = self.shared.as_ref();
        let _exit = CoordinatorExitGuard::new(shared);
        thread::scope(|scope| {
            let mut slots = Vec::new();
            let mut workers = Vec::new();
            let (complete, results) = mpsc::channel::<Completed>();
            for driver in drivers {
                let index = driver.slot();
                let (send, requests) = mpsc::channel::<(Box<LocalEngine>, Job)>();
                let done = complete.clone();
                let worker = thread::Builder::new()
                    .name(format!("onecat-pp4-chat-{index}"))
                    .spawn_scoped(scope, move || -> Result<()> {
                        // Fatal errors and panics close admission and wake
                        // the controller before it joins the other workers.
                        let _exit = CoordinatorExitGuard::new(shared);
                        let mut held = 0;
                        for (mut driver, job) in requests {
                            ensure!(driver.slot() == index, "PP4 job on wrong worker");
                            let terminal = self.process(&mut driver, job, &mut held)?;
                            let _incoming = shared.incoming.lock();
                            if shared.shutdown.load(Ordering::Acquire)
                                || shared.coordinator_exited.load(Ordering::Acquire)
                            {
                                return Ok(());
                            }
                            done.send(Completed { driver, terminal })
                                .map_err(|_| anyhow::anyhow!("PP4 controller closed"))?;
                            shared.wake.notify_one();
                        }
                        Ok(())
                    })?;
                workers.push(worker);
                slots.push(Slot {
                    index,
                    send,
                    capacity: driver.capacity(),
                    last_use: 0,
                    state: State::Idle(Box::new(driver)),
                });
            }
            drop(complete);
            let scheduled = self.admit(&mut slots, results);
            for slot in &slots {
                if let State::Active { cancel, .. } = &slot.state {
                    cancel.cancel();
                }
            }
            drop(slots);
            for worker in workers {
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("PP4 driver panicked"))??;
            }
            scheduled
        })
    }

    /// Submission, worker completion and shutdown synchronize with the
    /// incoming lock before notifying. Waiting requests stay in the
    /// standard 1Cat queue for cancellation, status and admission limits.
    fn admit(&self, slots: &mut [Slot], done: mpsc::Receiver<Completed>) -> Result<()> {
        let shared = self.shared.as_ref();
        let mut queued = HashMap::<u64, Arrival>::new();
        let mut admitted = 0usize;
        let mut pending = shared.incoming.lock();
        loop {
            if shared.shutdown.load(Ordering::Acquire)
                || shared.coordinator_exited.load(Ordering::Acquire)
            {
                return Ok(());
            }
            while let Ok(Completed { driver, terminal }) = done.try_recv() {
                let slot = slots
                    .iter_mut()
                    .find(|s| s.index == driver.slot())
                    .context("PP4 unknown completion slot")?;
                ensure!(
                    matches!(slot.state, State::Active { .. })
                        && driver.capacity() == slot.capacity,
                    "PP4 wrong slot completion"
                );
                slot.state = State::Idle(driver);
                if let Some((tx, token)) = terminal {
                    let _ = tx.send(token);
                }
            }
            pending.retain(|req| !req.cancel.is_cancelled() && !req.tx.is_closed());
            queued = pending
                .iter()
                .map(|req| {
                    let arrival = queued
                        .remove(&req.id)
                        .unwrap_or_else(|| Arrival::new(req, self.prefix));
                    (req.id, arrival)
                })
                .collect();
            let mut active = slots
                .iter()
                .filter(|s| matches!(s.state, State::Active { .. }))
                .count();
            let mut pos = 0;
            while pos < pending.len() && active < slots.len() {
                let req = &pending[pos];
                let arrival = queued.get(&req.id).context("PP4 missing arrival")?;
                let needed = demand(
                    req.prompt_tokens.len(),
                    req.sampling.max_tokens,
                    self.context,
                );
                // Avoid two cold reads of the same prompt. Other waiting
                // chats can still use free regions while its driver seals.
                if let Some(key) = arrival.prompt
                    && slots.iter().any(|s| {
                        matches!(
                            &s.state,
                            State::Active { prompt: Some(active), cancel }
                                if *active == key && !cancel.is_cancelled()
                        )
                    })
                {
                    pos += 1;
                    continue;
                }

                slots.sort_by_key(|s| s.last_use);
                let choice = choose(
                    needed,
                    slots.iter().map(|s| {
                        let offer = match &s.state {
                            State::Idle(driver) if s.capacity >= needed => Some(Offer {
                                hit: driver.hit_len(&req.prompt_tokens),
                                empty: driver.keeps_nothing(),
                            }),
                            _ => None,
                        };
                        (s.capacity, offer)
                    }),
                );
                let index = match choice {
                    Placement::Run(index) => index,
                    Placement::Wait => {
                        pos += 1;
                        continue;
                    }
                    Placement::TooLarge => {
                        tracing::warn!(
                            id = req.id,
                            needed,
                            "PP4 request exceeds every chat region"
                        );
                        queued.remove(&req.id);
                        reject(&pending.remove(pos), FinishReason::CapacityExceeded, (0, 0));
                        continue;
                    }
                };

                let slot = slots.get_mut(index).context("PP4 missing selected slot")?;
                let req = pending.remove(pos);
                let arrival = queued.remove(&req.id).context("PP4 lost arrival")?;
                let next = State::Active {
                    cancel: req.cancel.clone(),
                    prompt: arrival.prompt,
                };
                let State::Idle(driver) = std::mem::replace(&mut slot.state, next) else {
                    bail!("PP4 selected an occupied region");
                };
                active += 1;
                admitted += 1;
                slot.last_use = admitted;
                let wait = arrival.queued.elapsed().as_secs_f64() * 1000.0;
                {
                    let mut stats = shared.stats.write();
                    stats.running_reqs = active;
                    stats.scheduler.phase = SchedulerPhase::PrefillBurst.as_str();
                    stats.last_queue_wait_ms = wait;
                    stats.avg_queue_wait_ms += (wait - stats.avg_queue_wait_ms) / admitted as f64;
                }
                tracing::info!(
                    id = req.id,
                    slot = slot.index,
                    active,
                    needed,
                    capacity = slot.capacity,
                    "PP4 admitted"
                );
                slot.send
                    .send((
                        driver,
                        Job {
                            req,
                            queued: arrival.queued,
                        },
                    ))
                    .map_err(|_| anyhow::anyhow!("PP4 driver disconnected"))?;
            }
            {
                let mut stats = shared.stats.write();
                stats.running_reqs = active;
                if active == 0 {
                    stats.scheduler.phase = SchedulerPhase::Idle.as_str();
                }
            }
            shared.incoming_reqs.store(pending.len(), Ordering::Release);
            shared
                .has_incoming
                .store(!pending.is_empty(), Ordering::Release);
            shared.update_busy_state(active > 0);
            shared.wake.wait(&mut pending);
        }
    }
}

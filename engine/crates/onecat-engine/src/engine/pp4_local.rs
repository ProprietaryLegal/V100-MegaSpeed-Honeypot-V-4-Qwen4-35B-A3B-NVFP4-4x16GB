// SPDX-License-Identifier: LicenseRef-MITNC-1.0

//! Local four-stage backend for the normal OnecatEngine request queue.
//! The coordinator remains available to accept arrivals and cancel work
//! while the local driver waits for a stage. It holds no GPU resources.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use onecat_plan::{EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan};

use super::{
    EngineStats, OnecatEngine, OnecatTokenizer, PdOrchestrator, PromptTokenCache,
    ResidentKvSummary, SharedState, StartupBreakdown, print_ready_and_kv_banner,
};
use crate::pp4_rounds::{Cancelled, InvalidRequest, LocalEngine};
use crate::request::{FinishReason, GenerateRequest, TokenOutput};
use crate::scheduler::pp4_output::{DRAFTS, Progress, Stream};
use crate::scheduler::{SchedulePolicy, SchedulerPhase};

#[path = "pp4_slots.rs"]
mod slots;

/// Independent KV regions cannot pool their free pages for a single chat.
fn full_slots(context: usize, capacities: impl IntoIterator<Item = usize>) -> Result<usize> {
    let count = capacities.into_iter().filter(|&n| n >= context).count();
    ensure!(count > 0, "no local PP4 region fits the advertised context");
    Ok(count)
}

pub(super) fn start(
    mut config: EngineConfig,
    model_cfg: ModelConfig,
    mut plan: SM70ExecutionPlan,
    tokenizer: Arc<OnecatTokenizer>,
    eos_token_ids: Vec<i32>,
    started: Instant,
) -> Result<OnecatEngine> {
    ensure!(
        onecat_plan::qwen4_pp::server_enabled()?,
        "local Qwen4 PP4 serving through OnecatEngine requires ONECAT_Q4_PP_SERVER=1"
    );
    ensure!(
        plan.pp_size == 4
            && plan.tp_size == 1
            && (1..=4).contains(&plan.max_concurrency)
            && plan.mtp_steps == DRAFTS
            && plan.prefill_chunk == 4096
            && !plan.enable_cudagraph,
        "local PP4 server requires four eager stages, one to four chats and seven draft tokens"
    );
    ensure!(
        !eos_token_ids.is_empty() && plan.q4_sampling.is_off(),
        "PP4 needs EOS IDs and the TP sampling switches off"
    );
    let prefix = plan.qwen4_chunks.context("missing PP4 chunk plan")?.prefix;
    let blocks = plan
        .vram
        .num_kv_blocks
        .checked_sub(1)
        .context("missing PP4 KV pages")?;
    let boot_s = started.elapsed().as_secs_f64();
    let drivers = LocalEngine::open_group(&config.pack_dir, &model_cfg, &plan, &tokenizer)?;
    ensure!(
        drivers.len() == plan.max_concurrency
            && drivers
                .iter()
                .enumerate()
                .all(|(i, driver)| driver.slot() == i),
        "invalid PP4 slot group"
    );
    // Only expose prefix caching after every stage opened successfully.
    config.enable_cudagraph = false;
    config.enable_prefix_cache = prefix.is_some();
    config.spec_dynamic = false;
    plan.enable_prefix_cache = prefix.is_some();
    plan.spec_dynamic = false;
    let mut stats = EngineStats {
        ready_secs: started.elapsed().as_secs_f64(),
        kv_blocks_free: blocks,
        kv_blocks_total: blocks,
        mtp_steps: DRAFTS,
        ..EngineStats::default()
    };
    stats.scheduler.policy = SchedulePolicy::Fcfs.as_str();
    let l2_state_slots = prefix.map_or(0, |p| p.slots * plan.max_concurrency);
    let mut kv_resident = ResidentKvSummary::from_post_load(
        &plan,
        blocks,
        0,
        vec![blocks; 4],
        plan.max_concurrency,
        l2_state_slots,
    );
    kv_resident.kv_full_ctx_slots =
        full_slots(plan.max_context, drivers.iter().map(LocalEngine::capacity))?;
    let startup = StartupBreakdown {
        boot_s,
        total_ready_s: stats.ready_secs,
        mtp_steps: DRAFTS,
        kv_resident,
        l2_state_slots,
        lm_head_policy: plan.accel.lm_head.policy.as_str().to_owned(),
        lm_head_reason: plan.accel.lm_head.reason.clone(),
        ..StartupBreakdown::default()
    };
    let shared = Arc::new(SharedState::new(stats));
    let pd_orchestrator = PdOrchestrator::new(
        PdRole::Colocated,
        config.effective_served_name(),
        plan.pp_size,
        plan.tp_size,
        plan.dcp_size,
        plan.block_size,
        plan.max_context,
        blocks,
        model_cfg.vocab_size,
        eos_token_ids.clone(),
        Arc::clone(&tokenizer),
        Arc::clone(&shared),
        None,
    );
    let server = Server {
        shared: Arc::clone(&shared),
        tokenizer: Arc::clone(&tokenizer),
        eos: eos_token_ids.clone(),
        context: plan.max_context,
        block_size: plan.block_size,
        prefix: prefix.is_some(),
    };
    let coordinator = thread::Builder::new()
        .name("onecat-pp4-admit".into())
        .spawn(move || {
            if let Err(err) = server.run(drivers) {
                tracing::error!("PP4 server stopped: {err:#}");
            }
        })?;
    tracing::info!("ONECAT_Q4_PP_SERVER=1 local PP4 behind 1Cat HTTP, text only");
    print_ready_and_kv_banner(&startup, &config, &model_cfg, &plan);
    Ok(OnecatEngine {
        loras: Default::default(),
        config,
        model_cfg,
        plan,
        startup,
        prompt_tokens: PromptTokenCache::new(&tokenizer),
        tokenizer,
        eos_token_ids,
        shared,
        pd_orchestrator,
        coordinator: Some(coordinator),
        workers: Vec::new(),
        worker_txs: Vec::new(),
        has_vision_tower: false,
    })
}

struct Server {
    shared: Arc<SharedState>,
    tokenizer: Arc<OnecatTokenizer>,
    eos: Vec<i32>,
    context: usize,
    block_size: usize,
    prefix: bool,
}

struct Job {
    req: GenerateRequest,
    queued: Instant,
}

type Terminal = (tokio::sync::mpsc::UnboundedSender<TokenOutput>, TokenOutput);

impl Server {
    fn process(
        &self,
        driver: &mut LocalEngine,
        job: Job,
        held: &mut usize,
    ) -> Result<Option<Terminal>> {
        let req = &job.req;
        let prompt = req.prompt_tokens.len();
        let (result, counts) = {
            let mut committed = 0;
            let mut observe = |event| {
                if !matches!(event, Progress::Prefill { .. }) {
                    self.shared.record_progress(true);
                }
                let mut stats = self.shared.stats.write();
                committed += account(&mut stats, self.prefix, prompt, event);
                record_pages(&mut stats, held, self.block_size, prompt + committed - 1);
            };
            let mut out = Stream::new(
                req,
                self.tokenizer.as_ref(),
                &self.eos,
                self.context,
                &mut observe,
            );
            out.queued_at(job.queued);
            let result = driver
                .serve_request(req, &mut out, &|rows| {
                    record_chunk(&mut self.shared.stats.write(), rows);
                    self.shared.record_progress(true);
                })
                .and_then(|()| out.take_terminal());
            (result, out.counts())
        };
        if !self.prefix || result.as_ref().is_err_and(|e| !e.is::<InvalidRequest>()) {
            record_pages(&mut self.shared.stats.write(), held, self.block_size, 0);
        }
        match result {
            Ok(token) => Ok(Some((job.req.tx, token))),
            Err(err) => {
                let reason = if err.is::<Cancelled>() {
                    FinishReason::Cancelled
                } else if err.is::<InvalidRequest>() {
                    tracing::warn!(id = req.id, "PP4 rejected request: {err:#}");
                    FinishReason::CapacityExceeded
                } else {
                    FinishReason::InternalError
                };
                reject(req, reason, counts);
                if reason.is_internal_error() {
                    return Err(err);
                }
                Ok(None)
            }
        }
    }
}

fn reject(
    req: &GenerateRequest,
    reason: FinishReason,
    (cached_tokens, completion_tokens): (usize, usize),
) {
    let _ = req.tx.send(TokenOutput {
        token_id: -1,
        text_delta: String::new(),
        finish_reason: Some(reason),
        prompt_tokens: req.prompt_tokens.len(),
        cached_tokens,
        completion_tokens,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    });
}

fn record_pages(stats: &mut EngineStats, held: &mut usize, block: usize, tokens: usize) {
    let used = tokens.div_ceil(block);
    stats.kv_blocks_free = (stats.kv_blocks_free + *held).saturating_sub(used);
    *held = used;
    stats.kv_util =
        (stats.kv_blocks_total - stats.kv_blocks_free) as f64 / stats.kv_blocks_total as f64;
}

fn micros(wall: Duration) -> u64 {
    wall.as_micros().min(u128::from(u64::MAX)) as u64
}

// /metrics counts completed uncached chunks even if the client
// disconnects before the first token. Only the last stage acknowledges.
fn record_chunk(stats: &mut EngineStats, rows: usize) {
    stats.total_prompt_tokens += rows as u64;
}

fn account(stats: &mut EngineStats, prefix: bool, prompt: usize, event: Progress) -> usize {
    let (delivered, decode) = match event {
        Progress::Prefill { cached, wall } => {
            if prefix {
                stats.prefix_cache_lookups += 1;
                stats.prefix_cache_hits += u64::from(cached > 0);
                stats.prefix_cache_hit_tokens += cached as u64;
                stats.prefix_cache_total_prompt_tokens += prompt as u64;
            }
            let evaluated = prompt - cached;
            if !wall.is_zero() {
                stats.last_prefill_tps = evaluated as f64 / wall.as_secs_f64();
            }
            stats.scheduler.prefill_time_us += micros(wall);
            (1, None)
        }
        Progress::Decode { wall } => {
            stats.spec.record_regular_decode_step(1, 1, micros(wall));
            (1, Some(wall))
        }
        Progress::Verify {
            accepted,
            delivered,
            wall,
        } => {
            stats.mtp_rounds += 1;
            stats.mtp_accepted_tokens += delivered as u64;
            stats.avg_accept_len = stats.mtp_accepted_tokens as f64 / stats.mtp_rounds as f64;
            stats.spec.record_spec_batch(
                1,
                DRAFTS,
                1,
                DRAFTS,
                accepted,
                delivered.min(accepted),
                accepted + 1,
                delivered,
                micros(wall),
            );
            (delivered, Some(wall))
        }
    };
    if let Some(wall) = decode {
        stats.scheduler.decode_time_us += micros(wall);
        if !wall.is_zero() {
            stats.last_decode_tps = delivered as f64 / wall.as_secs_f64();
        }
    }
    // onecat_generation_tokens_total excludes the prefill-emitted ID.
    if decode.is_some() {
        stats.total_completion_tokens += delivered as u64;
    }
    stats.scheduler.phase = SchedulerPhase::Decode.as_str();
    let total = stats.scheduler.prefill_time_us + stats.scheduler.decode_time_us;
    if total > 0 {
        stats.scheduler.prefill_time_share_pct =
            100.0 * stats.scheduler.prefill_time_us as f64 / total as f64;
        stats.scheduler.decode_time_share_pct =
            100.0 * stats.scheduler.decode_time_us as f64 / total as f64;
    }
    delivered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp4_charged_rows_survive_early_disconnect_and_are_not_counted_twice() {
        let mut stats = EngineStats::default();
        record_chunk(&mut stats, 4096);
        // Disconnect before receiving the first ID. The next turn still
        // owes exactly the newly processed rows, including the tail.
        assert_eq!(stats.total_prompt_tokens, 4096);
        assert_eq!(stats.total_completion_tokens, 0);
        record_chunk(&mut stats, 586);
        record_chunk(&mut stats, 72);
        account(
            &mut stats,
            true,
            57736,
            Progress::Prefill {
                cached: 57078,
                wall: Duration::from_millis(1),
            },
        );
        assert_eq!(stats.total_prompt_tokens, 4754);
    }

    #[test]
    fn pp4_local_metrics_charge_only_uncached_prompt_and_post_first_decode() {
        let mut stats = EngineStats::default();
        let wall = Duration::from_millis(1);
        record_chunk(&mut stats, 658);
        let prefill = Progress::Prefill {
            cached: 57078,
            wall,
        };
        assert_eq!(account(&mut stats, true, 57736, prefill), 1);
        assert_eq!(stats.total_prompt_tokens, 658);
        assert_eq!(stats.total_completion_tokens, 0);
        assert_eq!(stats.prefix_cache_lookups, 1);
        assert_eq!(stats.prefix_cache_hits, 1);
        assert_eq!(stats.prefix_cache_hit_tokens, 57078);
        assert_eq!(stats.prefix_cache_total_prompt_tokens, 57736);
        let verify = Progress::Verify {
            accepted: 5,
            delivered: 2,
            wall,
        };
        assert_eq!(account(&mut stats, true, 57736, verify), 2);
        assert_eq!(
            account(&mut stats, true, 57736, Progress::Decode { wall }),
            1
        );
        assert_eq!(stats.total_completion_tokens, 3);
        assert_eq!(stats.mtp_rounds, 1);
        assert_eq!(stats.mtp_accepted_tokens, 2);
        assert_eq!(stats.spec.draft_proposed, 7);
        assert_eq!(stats.spec.draft_accepted, 5);
        assert_eq!(stats.spec.draft_delivered, 2);
        assert_eq!(stats.spec.trimmed_tokens, 4);
        assert_eq!(stats.spec.regular_decode_tokens, 1);
    }
}

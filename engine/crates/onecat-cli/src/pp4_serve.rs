// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use anyhow::{Result, ensure};
use onecat_plan::{EngineConfig, KvCodecKind, SchedulerPolicyConfig};
use onecat_serve::ServeOpsConfig;

#[cfg(test)]
#[path = "pp4_serve_tests.rs"]
mod tests;

pub(crate) fn serve_codec(value: Option<&str>, local: bool) -> Result<KvCodecKind> {
    let codec = KvCodecKind::parse_str(value.unwrap_or(if local { "int8" } else { "fp16" }))?;
    ensure!(
        !local || codec == KvCodecKind::Int8PerTokenHead,
        "local Qwen4 PP4 requires --kv-codec int8"
    );
    Ok(codec)
}

fn validate_mode(
    cfg: &EngineConfig,
    ops: &ServeOpsConfig,
    policy: SchedulerPolicyConfig,
    server: bool,
) -> Result<()> {
    ensure!(
        cfg.tp_size == 1 && cfg.pp_size == 4,
        "local Qwen4 PP4 requires --tp 1 --pp 4"
    );
    ensure!(
        cfg.max_concurrency == 1 || (server && (2..=4).contains(&cfg.max_concurrency)),
        "local PP4 requires --max-concurrency 1 or ONECAT_Q4_PP_SERVER=1 with 1..=4"
    );
    ensure!(
        cfg.pp_stage == 0 && cfg.pp_master.is_none(),
        "PP4 owns all four local stages. Omit --pp-stage and --pp-master"
    );
    ensure!(
        cfg.devices.is_empty(),
        "local PP4 uses the four visible devices in order. Omit --devices"
    );
    ensure!(cfg.mtp_steps == 7, "local PP4 requires --mtp-steps 7");
    ensure!(
        cfg.prefill_chunk == 4096,
        "local PP4 requires --prefill-chunk 4096"
    );
    ensure!(
        (4096..=262144).contains(&cfg.max_context),
        "local PP4 needs --max-context in 4096..=262144"
    );
    ensure!(
        ops.default_max_tokens
            .is_none_or(|n| (1..=cfg.max_context).contains(&n)),
        "PP4 needs --default-max-tokens within the context"
    );
    ensure!(
        cfg.strict_plan && cfg.gpu_memory_util == 0.90 && cfg.min_sm_clock_mhz == 0,
        "local PP4 uses strict planning at --gpu-memory-util 0.90 and has no --min-sm-clock gate"
    );
    ensure!(
        cfg.repack_qpn2_on_load,
        "local PP4 does not support --no-repack-qpn2"
    );
    let supported = SchedulerPolicyConfig {
        auto_l2_state_pool: policy.auto_l2_state_pool,
        ..SchedulerPolicyConfig::default()
    };
    ensure!(
        cfg.hicache_cpu_gb == 0.0 && policy == supported,
        "PP4 has no cache offload, custom scheduler, split prefill or DP/EP support"
    );
    ensure!(
        ops.pd_prefill_peers.is_empty() && ops.pd_min_prompt_tokens == 0,
        "PP4 does not support --pd-prefill or --pd-min-prompt"
    );
    ensure!(
        ops.media_policy.allowed_local_dirs.is_empty() && !ops.media_policy.allow_private_urls,
        "PP4 is text only. Remove media flags"
    );
    ensure!(
        !cfg.effective_served_name().trim().is_empty(),
        "PP4 needs a nonempty --served-name"
    );
    Ok(())
}

pub(crate) async fn run(
    cfg: EngineConfig,
    ops: ServeOpsConfig,
    policy: SchedulerPolicyConfig,
) -> Result<()> {
    let server = onecat_plan::qwen4_pp::server_enabled()?;
    validate_mode(&cfg, &ops, policy, server)?;
    onecat_ops::ensure_eager_cuda_module_loading();
    if server {
        let engine = std::sync::Arc::new(onecat_engine::OnecatEngine::start_with_scheduler_config(
            cfg.clone(),
            policy,
        )?);
        return onecat_serve::serve_with_ops(engine, &cfg.host, cfg.port, ops).await;
    }
    onecat_serve::pp4::serve(
        &cfg.pack_dir,
        cfg.effective_served_name(),
        cfg.max_context,
        &cfg.host,
        cfg.port,
        ops,
    )
    .await
}

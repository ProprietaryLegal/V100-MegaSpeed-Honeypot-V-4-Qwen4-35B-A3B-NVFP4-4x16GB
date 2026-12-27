// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Four local TP1 stages of Qwen4-35B. The packer, planner and loader share
//! the same half-open global layer ranges. The scheduler sees one page count.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use onecat_ops::DeviceInfo;
use serde::Deserialize;

use crate::accel::{OnecwPackProbe, probe_onecw_pack};
use crate::lane_policy::LanePolicy;
use crate::qwen4_budget::evaluate_qwen4_single;
use crate::vram_budget::{BudgetResolution, MIB};
use crate::{
    AccelerationProfile, EngineConfig, KvCodecKind, LayerKind, ModelConfig, ModelFamily,
    QsaIndexer, QuantScheme, SchedulerPolicyConfig, SpecAccelPolicy, VramBudget,
};

pub const CUTS: [usize; 5] = [0, 10, 21, 32, 40];
/// Stage 3 reserves the TP1 sampler separately from the host packets.
pub const SAMPLER_BYTES: usize = 1 << 20;

static SERVER: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();

/// Only called for local PP4. Fail planning before allocating anything
/// if the admission switch is malformed.
pub fn server_enabled() -> Result<bool> {
    SERVER
        .get_or_init(|| {
            let name = "ONECAT_Q4_PP_SERVER";
            let value = std::env::var_os(name).map(|v| v.to_string_lossy().into_owned());
            crate::switches::parse_switch(name, value.as_deref()).map_err(|e| e.to_string())
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

fn sampler_workspace(server: bool) -> u64 {
    // Two i32 tables for token history and two words per logit bias.
    // The TP1 sampler owns them for one draw at a time.
    SAMPLER_BYTES as u64 + u64::from(server) * 4 * MIB
}

/// Only the four-stage engine and its local unsplit evidence run opt in.
/// Ordinary single-stage inference keeps the native selector order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PageOrder {
    #[default]
    Native,
    Ascending,
}

impl PageOrder {
    const NAME: &'static str = "ONECAT_Q4_PP_ORDERED";

    fn parse(value: Option<&str>) -> Result<Self> {
        Ok(if crate::switches::parse_switch(Self::NAME, value)? {
            Self::Ascending
        } else {
            Self::Native
        })
    }

    pub fn load() -> Result<Self> {
        static SETTING: std::sync::OnceLock<Result<PageOrder, String>> = std::sync::OnceLock::new();
        SETTING
            .get_or_init(|| {
                let value = std::env::var_os(Self::NAME).map(|v| v.to_string_lossy().into_owned());
                Self::parse(value.as_deref()).map_err(|e| e.to_string())
            })
            .clone()
            .map_err(anyhow::Error::msg)
    }

    pub fn active(self, pages: i32) -> bool {
        self == Self::Ascending && pages > 129
    }
}

/// PP4 retains the actual KV pages. Only recurrent checkpoints and a
/// token key per chat are extra. These stay in host RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
pub struct PrefixPlan {
    pub slots: usize,
    pub host_bytes: usize,
    pub added_device_bytes: usize,
}
impl PrefixPlan {
    const NAME: &'static str = "ONECAT_Q4_PP_PREFIX";
    fn parse(value: Option<&str>, chats: usize, steps: usize) -> Result<Option<Self>> {
        if !crate::switches::parse_switch(Self::NAME, value)? {
            return Ok(None);
        }
        ensure!(
            (1..=4).contains(&chats) && steps == 7,
            "ONECAT_Q4_PP_PREFIX requires 1..4 chats and seven guesses"
        );
        let slots = 16;
        let history =
            30 * (8192 * 3 * 2 + 32 * 128 * 128 * 4) + 10 * 4 * 128 * 2 + 8192 * 9 * 2 + 16;
        Ok(Some(Self {
            slots,
            host_bytes: chats * (slots * history + 262144 * 4),
            added_device_bytes: 0,
        }))
    }
    fn load(chats: usize, steps: usize) -> Result<Option<Self>> {
        static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let word = SETTING
            .get_or_init(|| std::env::var_os(Self::NAME).map(|v| v.to_string_lossy().into_owned()));
        let plan = Self::parse(word.as_deref(), chats, steps)?;
        if let Some(p) = plan {
            tracing::info!(
                chats,
                slots = p.slots,
                host_bytes = p.host_bytes,
                "ONECAT_Q4_PP_PREFIX=1 local PP4 prefix reuse"
            );
        }
        Ok(plan)
    }
}

/// Per cut, count the whole host packet from dispatch through the end
/// of the receiving job. Input 20 moves into the last packet by ownership.
#[derive(Clone, Copy, Debug, serde::Serialize, Deserialize)]
pub struct ChunkPlan {
    pub buffers_per_cut: usize,
    pub packet_bytes: [usize; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<PrefixPlan>,
    pub host_bytes: usize,
    pub added_device_bytes: usize,
}
impl ChunkPlan {
    const NAME: &'static str = "ONECAT_Q4_PP_CHUNKS";
    fn parse(value: Option<&str>, rows: usize, steps: usize) -> Result<Self> {
        let overlap = crate::switches::parse_switch(Self::NAME, value)?;
        ensure!(
            !overlap || (rows == 4096 && steps == 7),
            "ONECAT_Q4_PP_CHUNKS requires 4096 prompt rows and seven draft steps"
        );
        ensure!(
            (1..=4096).contains(&rows) && steps <= 7,
            "invalid PP4 packet dimensions"
        );
        // Even a one-token prompt may be followed by an eight-row verify.
        let capacity = rows.max(steps + 1);
        let taps = if steps == 0 { [0; 3] } else { [0, 1, 3] };
        let packet_bytes = taps.map(|count| capacity * ((4 + 1 + count) * 2048 + 4) * 2);
        let buffers_per_cut = if overlap { 2 } else { 1 };
        Ok(Self {
            buffers_per_cut,
            packet_bytes,
            prefix: None,
            host_bytes: packet_bytes.iter().sum::<usize>() * buffers_per_cut,
            added_device_bytes: 0,
        })
    }
    fn for_drivers(mut self, drivers: usize) -> Result<Self> {
        ensure!((1..=4).contains(&drivers), "invalid PP4 driver count");
        self.buffers_per_cut *= drivers;
        self.host_bytes *= drivers;
        Ok(self)
    }
    pub(crate) fn load(rows: usize, steps: usize, chats: usize) -> Result<Self> {
        static SETTING: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let value = SETTING
            .get_or_init(|| std::env::var_os(Self::NAME).map(|v| v.to_string_lossy().into_owned()));
        let mut plan = Self::parse(value.as_deref(), rows, steps)?;
        plan.prefix = PrefixPlan::load(chats, steps)?;
        if plan.buffers_per_cut == 2 {
            tracing::info!(
                host_bytes = plan.host_bytes,
                "ONECAT_Q4_PP_CHUNKS=1 ordered PP4 prompt pipeline with two pinned host packets per cut per driver"
            );
        } else {
            tracing::info!(
                host_bytes = plan.host_bytes,
                "PP4 serial with one pinned host packet per cut per driver"
            );
        }
        if server_enabled()? {
            plan = plan.for_drivers(chats)?;
            tracing::info!(
                chats,
                packets_per_cut = plan.buffers_per_cut,
                pinned_bytes = plan.host_bytes,
                "PP4 server pinned packet budget"
            );
        }
        Ok(plan)
    }
}

pub fn stage_dir(root: &Path, stage: usize) -> PathBuf {
    if stage == 0 {
        root.to_owned()
    } else {
        root.join(format!("stage{stage}"))
    }
}

/// Apply one architecture check to both the observed TP1 and local PP4 paths.
pub fn validate_model(model: &ModelConfig) -> Result<()> {
    ensure!(
        model.family == ModelFamily::Qwen4Moe
            && model.architecture == "Qwen4MoeForConditionalGeneration"
            && model.quant_scheme == QuantScheme::Nvfp4
            && model.hidden_size == 2048
            && model.num_hidden_layers == CUTS[4]
            && model.layer_types.len() == CUTS[4]
            && model.loop_extra_kv_layers == 0
            && model.vocab_size == 248320
            && !model.tie_word_embeddings
            && model.num_experts == 256
            && model.num_experts_per_tok == 8
            && model.moe_intermediate_size == 512
            && model.shared_expert_intermediate_size == 512
            && model.num_attention_heads == 16
            && model.num_key_value_heads == 2
            && model.head_dim == 256
            && model.rotary_dim == 64
            && model.linear_num_key_heads == 16
            && model.linear_num_value_heads == 32
            && model.linear_key_head_dim == 128
            && model.linear_value_head_dim == 128
            && model.linear_conv_kernel_dim == 4,
        "local PP4 needs the NVFP4 Qwen4-35B-A3B architecture"
    );
    for (i, &kind) in model.layer_types.iter().enumerate() {
        // Explicit "full_attention" in config.json, or the interval-based
        // QSA tag when no layer list was supplied. The index is checked below.
        let expected = if i % 4 == 3 {
            matches!(kind, LayerKind::FullAttention | LayerKind::QsaAttention)
        } else {
            kind == LayerKind::LinearAttention
        };
        ensure!(expected, "unexpected Qwen4 PP4 layer type at {i}");
    }
    Ok(())
}

/// The single-node driver owns all devices. Distributed PP still uses the
/// family capability in the normal planner, with a different device convention.
pub(crate) fn prepare(
    cfg: &EngineConfig,
    model: &ModelConfig,
    scheduler: &SchedulerPolicyConfig,
) -> Result<Option<EngineConfig>> {
    if model.family != ModelFamily::Qwen4Moe || cfg.pp_size <= 1 {
        return Ok(None);
    }
    ensure!(
        cfg.tp_size == 1 && cfg.pp_size == 4 && cfg.pp_stage == 0 && cfg.pp_master.is_none(),
        "Qwen4 on one machine requires --tp 1 --pp 4 without --pp-stage or --pp-master"
    );
    validate_model(model)?;
    server_enabled()?;
    ensure!(
        cfg.kv_codec == KvCodecKind::Int8PerTokenHead
            && cfg.block_size == 16
            && !scheduler.qsa_index.is_sharded(),
        "Qwen4 PP4 needs --kv-codec int8, 16-token pages and replicated FP16 index rows"
    );
    ensure!(
        cfg.hicache_cpu_gb == 0.0
            && !scheduler.pd_role.is_disaggregated()
            && !scheduler.prefill_lane
            && !scheduler.compact_prefill_lane
            && scheduler.topology.dp_size == 1
            && scheduler.topology.ep_size == 1
            && scheduler.topology.l3_nvme_gb == 0.0,
        "Qwen4 PP4 needs local GPU KV and the main stream, without offload, DP or EP"
    );
    ensure!(
        cfg.max_concurrency <= 4 && (1..=4096).contains(&cfg.prefill_chunk),
        "Qwen4 PP4 supports up to four chats and chunks of 1 to 4096 tokens"
    );
    let mut local = cfg.clone();
    if local.devices.is_empty() {
        local.devices = vec![0, 1, 2, 3];
    }
    ensure!(
        local.devices.len() == 4
            && local.devices.iter().all(|&d| d >= 0)
            && local.devices.iter().collect::<BTreeSet<_>>().len() == 4,
        "Qwen4 PP4 needs four distinct local devices in stage order"
    );
    if local.max_concurrency == 0 {
        local.max_concurrency = 4;
    }
    local.enable_prefix_cache = false;
    local.enable_cudagraph = false;
    tracing::info!("Qwen4 local PP4, four TP1 stages, text only, no CUDA graphs");
    Ok(Some(local))
}

pub(crate) fn describe(profile: &mut AccelerationProfile) {
    profile.comm.reason = "TP1 within layers, local PP4 via host RAM between stages".into();
    if profile.spec.active {
        profile.spec.reason = format!(
            "DFlash2-{} on the final stage for greedy PP4 rounds, one active chat",
            profile.spec_draft_steps
        );
    }
}

/// Validate the coordinates and the tensor ranges used for the budget against
/// both the fixed header and StreamingOnecwWriter's extended manifest.
pub(crate) fn matches_stage<'a>(
    header: &[u8; 80],
    raw: &[u8],
    file_len: u64,
    tensors: impl Iterator<Item = (&'a str, u64, u64)>,
) -> bool {
    #[derive(Deserialize)]
    struct Coordinates {
        model_arch: String,
        rank: u32,
        world_size: u32,
        pp_stage: usize,
        start_layer: usize,
        end_layer: usize,
        arena_bytes: u64,
        file_data_offset_in_arena: u64,
        data_bytes: u64,
    }
    let Ok(m) = serde_json::from_slice::<Coordinates>(raw) else {
        return false;
    };
    let stage = m.pp_stage;
    let fnv = raw.iter().fold(14695981039346656037u64, |s, &b| {
        (s ^ u64::from(b)).wrapping_mul(1099511628211)
    });
    let Some(data_start) = file_len.checked_sub(m.data_bytes) else {
        return false;
    };
    if stage >= 4
        || m.model_arch != "Qwen4MoeForConditionalGeneration"
        || m.rank != 0
        || m.world_size != 1
        || m.start_layer != CUTS[stage]
        || m.end_layer != CUTS[stage + 1]
        || m.file_data_offset_in_arena != 0
        || m.data_bytes != m.arena_bytes
        || data_start < raw.len() as u64 + 80
        || !data_start.is_multiple_of(4096)
        || header[16..24] != 80u64.to_le_bytes()
        || header[32..40] != data_start.to_le_bytes()
        || header[40..48] != m.data_bytes.to_le_bytes()
        || header[48..56] != fnv.to_le_bytes()
        || header[56..60] != 0u32.to_le_bytes()
        || header[60..64] != 1u32.to_le_bytes()
        || header[64..68] != 1u32.to_le_bytes()
        || header[68..72] != 4u32.to_le_bytes()
        || header[76..80] != (stage as u32).to_le_bytes()
    {
        return false;
    }
    let mut layers = m.start_layer..m.end_layer;
    let mut names = BTreeSet::new();
    let mut end = 0;
    for (name, offset, bytes) in tensors {
        let Some(next) = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(256))
        else {
            return false;
        };
        if bytes == 0
            || offset != end
            || !names.insert(name)
            || crate::vision_switch::is_vision_tensor(name)
            || (stage != 3 && name.starts_with("dflash2."))
        {
            return false;
        }
        if let Some(rest) = name.strip_prefix("layers.")
            && !rest
                .split_once('.')
                .and_then(|(n, _)| n.parse::<usize>().ok())
                .is_some_and(|i| layers.contains(&i))
        {
            return false;
        }
        end = next;
    }
    end == m.arena_bytes
        && names.contains("embed_tokens.weight") == matches!(stage, 0 | 3)
        && names.contains("layers.1.ple.meta_i64") == (stage == 0)
        && names.contains("lm_head.weight") == (stage == 3)
        && names.contains("hyper_connection_mixer.hc_norm.weight") == (stage == 3)
        && layers.all(|i| {
            [
                "attn_hyper_connection.hc_norm.weight",
                "mlp_hyper_connection.hc_norm.weight",
                "mlp.experts.w13.weight_packed",
                "mlp.experts.w2.weight_packed",
            ]
            .iter()
            .all(|s| names.contains(format!("layers.{i}.{s}").as_str()))
        })
}

/// Exact TP1 input and output copies. One byte per weight and one FP16
/// scale per 128. GDN also packs the separate FP16 B and A projections.
pub(crate) fn projection_bytes(gdn: usize, qsa: usize) -> u64 {
    let gdn_pack = (8192 + 4096 + 4096) * 2048 * 65 / 64 + 2 * 32 * 2048 * 2;
    let qsa_pack = (3 * 4096 + 2 * 512 + 640) * 2048 * 65 / 64;
    gdn as u64 * gdn_pack + qsa as u64 * qsa_pack
}

/// In addition to TP1 scratch. The residual, hidden and injection buffers
/// already in that scratch carry the crossing. Only host pointers travel.
pub(crate) fn extra_workspace(cfg: &EngineConfig, layers: u64, max_steps: usize) -> u64 {
    // Down with injection: 33 tiles of 128 KiB. Up: 4 MiB. Final has no injection.
    let hc = 2 * layers * (33 * MIB / 8 + 4 * MIB);
    let n = max_steps as u64;
    let h = 2048;
    let hyper = 4 * h;
    let steps = cfg.mtp_steps as u64;
    let slots = 1 + 4 + (cfg.max_concurrency as u64) * (1 + (steps + 1) * u64::from(steps > 0));
    let ple = if cfg.pp_stage == 0 {
        // PLE token and gated scratch, packed projection, recurrent history.
        n * (h + hyper) * 2 + 2 * hyper * h + slots * hyper * 9 * 2
    } else {
        0
    };
    let taps = if steps == 0 {
        0
    } else {
        [0, 1, 2, 5][cfg.pp_stage]
    };
    let sampler = u64::from(cfg.pp_stage == 3 && steps == 7)
        * sampler_workspace(matches!(SERVER.get(), Some(Ok(true))));
    hc + ple + taps * n * h * 2 + u64::from(cfg.pp_stage == 3) * 8 * MIB + sampler
}

pub(crate) fn budget(
    cfg: &EngineConfig,
    model: &ModelConfig,
    devices: &[&DeviceInfo],
    lanes: LanePolicy,
    scheduler: &SchedulerPolicyConfig,
) -> Result<(BudgetResolution, [VramBudget; 4])> {
    let root = if cfg.pack_dir.as_os_str().is_empty() {
        &model.sources.pack_dir
    } else {
        &cfg.pack_dir
    };
    ensure!(
        !root.as_os_str().is_empty(),
        "first pack Qwen4 with --tp 1 --pp 4"
    );
    let mut probes = [OnecwPackProbe::default(); 4];
    for (stage, probe) in probes.iter_mut().enumerate() {
        let dir = stage_dir(root, stage);
        *probe = probe_onecw_pack(&dir)
            .filter(|p| p.local_qwen4_stage && p.pp_stage == stage)
            .with_context(|| {
                format!(
                    "missing or invalid Qwen4 PP4 stage {stage} in {}",
                    dir.display()
                )
            })?;
    }
    let ple = root.join("ple_ngram_fp8.bin");
    let table = ple
        .metadata()
        .with_context(|| format!("missing Qwen4 PLE table {}", ple.display()))?;
    ensure!(
        table.is_file() && table.len() == 160003584 * 128,
        "Qwen4 PP4 needs the complete PLE table {}",
        ple.display()
    );
    evaluate(cfg, model, devices, lanes, scheduler, probes)
}

fn evaluate(
    cfg: &EngineConfig,
    model: &ModelConfig,
    devices: &[&DeviceInfo],
    lanes: LanePolicy,
    scheduler: &SchedulerPolicyConfig,
    probes: [OnecwPackProbe; 4],
) -> Result<(BudgetResolution, [VramBudget; 4])> {
    ensure!(devices.len() == 4, "missing PP4 devices");
    let mut candidates = Vec::with_capacity(4);
    for (stage, mut pack) in probes.into_iter().enumerate() {
        let gpu = devices[stage];
        ensure!(
            (gpu.sm_major, gpu.sm_minor) == (7, 0),
            "PP4 stage {stage} needs SM70"
        );
        let last = stage == 3;
        ensure!(
            pack.arena_bytes > 0
                && pack.has_raw_nvfp4_moe
                && matches!(
                    pack.qsa_indexer,
                    QsaIndexer::Present {
                        rows: 640,
                        dim: 128
                    }
                )
                && pack.use_hc == last
                && pack.has_fp16_lm_head == last
                && pack.drafters.has_dflash2 == last
                && !pack.drafters.has_mtp
                && (!last || pack.df_kv_geom == Some((5, 2, 128))),
            "invalid Qwen4 PP4 stage {stage} weights, index, head or drafter"
        );
        // Only stage 3 has the final HC. Every layer uses both local mixers.
        pack.use_hc = true;
        let mut stage_cfg = cfg.clone();
        stage_cfg.pp_stage = stage;
        let mut local = model.clone();
        local.layer_types = model.layer_types[CUTS[stage]..CUTS[stage + 1]].to_vec();
        local.num_hidden_layers = local.layer_types.len();
        let policy = if last && cfg.mtp_steps > 0 {
            SpecAccelPolicy::DFlash2Parallel
        } else {
            SpecAccelPolicy::None
        };
        // Verification replay spans all GDN layers even though only the last
        // stage carries the drafter's five full KV caches and packed head.
        let candidate = evaluate_qwen4_single(
            &stage_cfg,
            &local,
            gpu,
            lanes,
            (policy, cfg.mtp_steps),
            (scheduler.prefix_state_vram_ratio, scheduler.qsa_index),
            1,
            cfg.prefill_chunk,
            gpu.total_vram_bytes,
            gpu.free_vram_bytes,
            Some(pack),
        );
        ensure!(
            candidate.vram.num_kv_blocks >= 64 && candidate.effective_kv_tokens >= cfg.max_context,
            "Qwen4 PP4 stage {stage} has {} usable KV tokens, requested {}",
            candidate.effective_kv_tokens,
            cfg.max_context
        );
        candidates.push(candidate);
    }
    let (index, limiting) = candidates
        .iter()
        .enumerate()
        .min_by_key(|(_, v)| v.vram.num_kv_blocks)
        .context("no Qwen4 PP4 stages")?;
    let context = if cfg.max_context == 0 {
        model.max_position_embeddings
    } else {
        cfg.max_context
    };
    let requested = context
        .div_ceil(cfg.block_size)
        .saturating_mul(cfg.max_concurrency)
        .saturating_add(1);
    let blocks = limiting.vram.num_kv_blocks.min(requested.max(64));
    let stages: [VramBudget; 4] = std::array::from_fn(|i| {
        let mut v = candidates[i].vram.clone();
        v.kv_cache_bytes = blocks as u64 * v.kv_block_bytes;
        v.num_kv_blocks = blocks;
        v.kv_capacity_tokens = (blocks - 1) * cfg.block_size;
        v
    });
    let summary = BudgetResolution {
        max_concurrency: cfg.max_concurrency,
        prefill_chunk: cfg.prefill_chunk,
        vram: stages[index].clone(),
        prefill_lane: limiting.prefill_lane.clone(),
        prefix_gdn_slots_est: 0,
        auto_concurrency: false,
    };
    Ok((summary, stages))
}

#[cfg(test)]
#[path = "qwen4_pp_tests.rs"]
mod tests;

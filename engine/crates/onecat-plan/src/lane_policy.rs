// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_ops::DeviceInfo;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::lane::{DEFAULT_CHUNK_RESTRICTED, PrefillLanePlan};
use crate::model_config::ModelFamily;
use crate::q4_links::{DEFAULT_SELECTOR_TOP_K, Q4LinkPlan, Q4LinkSwitches, selector_rows};
use crate::scheduler_config::SchedulerPolicyConfig;
use crate::{EngineConfig, ModelConfig};

#[derive(Clone, Copy)]
pub(crate) struct LanePolicy {
    pub nvlink_full_mesh: bool,
    pub compact: bool,
    pub reserve_clock: bool,
    pub enabled: bool,
    pub copy_wide: bool,
    /// Qwen4 switches for cards without NVLink.
    pub q4_links: Q4LinkSwitches,
}

impl LanePolicy {
    pub fn links(
        self,
        tp: usize,
        model: &ModelConfig,
        pack: Option<OnecwPackProbe>,
        (policy, drafts): (SpecAccelPolicy, usize),
    ) -> Q4LinkPlan {
        let mut links = self.q4_links.plan_for(tp, self.nvlink_full_mesh);
        if links.any_host_sum()
            && policy == SpecAccelPolicy::DFlash2Parallel
            && drafts > 0
            && let Some((rows, width)) = pack
                .filter(|p| p.drafters.has_dflash2_selector)
                .and_then(|p| p.selector_shape)
            && rows < model.vocab_size
        {
            links.selector_words_per_chat = selector_rows(drafts, DEFAULT_SELECTOR_TOP_K) * width;
        }
        links
    }

    pub fn from_scheduler(
        scheduler: &SchedulerPolicyConfig,
        family: ModelFamily,
        nvlink_full_mesh: bool,
        reserve_clock: bool,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            nvlink_full_mesh,
            compact: scheduler.compact_prefill_lane,
            reserve_clock,
            enabled: scheduler.prefill_lane,
            copy_wide: false,
            q4_links: if family == ModelFamily::Qwen4Moe {
                Q4LinkSwitches::from_env()?
            } else {
                Q4LinkSwitches::default()
            },
        })
    }

    /// Resolve eligibility on the original budget first. A compact lane must not
    /// enable a previously disabled path or shrink the restricted tier.
    pub fn resolve(
        self,
        config: &EngineConfig,
        gpu: &DeviceInfo,
        model: &ModelConfig,
        main_chunk: usize,
        free_bytes: u64,
    ) -> PrefillLanePlan {
        let mut cfg = config.clone();
        cfg.prefill_chunk = main_chunk;
        let resolve = |cfg: &EngineConfig| {
            PrefillLanePlan::resolve_for_plan(cfg, gpu, model, self.nvlink_full_mesh, free_bytes)
        };
        let mut plan = resolve(&cfg);
        if !self.enabled {
            if config.pp_size <= 1 {
                plan.disable(
                    "disabled by default (pass --prefill-lane to opt in); \
                     every prompt is prefilled on the main stream",
                );
            }
            return plan;
        }
        let cap = DEFAULT_CHUNK_RESTRICTED.max(plan.chunk_restricted);
        if !self.compact || !plan.enabled || plan.chunk_full <= cap {
            return plan;
        }
        // Reuse the family-specific workspace estimates with only the private cap changed.
        cfg.prefill_chunk = cap;
        let mut compact = resolve(&cfg);
        compact.prefer_main_when_idle = true;
        compact
    }
}

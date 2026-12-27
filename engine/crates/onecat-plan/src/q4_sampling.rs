// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Independent startup options for the Qwen4 DFlash2 proposal and shortlist.

use crate::switches::parse_switch;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Q4Sampling {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub copy_drafts: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub copy_wide: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub record_scores: bool,
    pub coupled: bool,
    pub split_topk: bool,
}

/// Headroom for a single additional split verify and sync tier, independent of KV.
pub const WIDE_GRAPH_BYTES: usize = 48 * 1024 * 1024;

/// The recorded single-stream graphs and recurrent layers the sixteen-row verify was built for.
pub(crate) fn wide_layout(config: &crate::EngineConfig, model: &crate::ModelConfig) -> bool {
    config.enable_cudagraph
        && config.pp_size == 1
        && model.num_gdn_layers() == 30
        && model.linear_num_key_heads == 16
        && model.linear_num_value_heads == 32
        && model.linear_key_head_dim == 128
        && model.linear_value_head_dim == 128
        && model.linear_conv_kernel_dim == 4
}

impl Q4Sampling {
    pub fn is_off(&self) -> bool {
        !self.copy_wide
            && !self.record_scores
            && !self.copy_drafts
            && !self.coupled
            && !self.split_topk
    }

    pub(crate) fn check_wide(
        &self,
        tp: usize,
        steps: usize,
        capacity: usize,
        fixed_graph: bool,
    ) -> Result<()> {
        ensure!(
            !self.copy_wide
                || (self.copy_drafts
                    && !self.coupled
                    && !self.record_scores
                    && tp == 4
                    && steps == 7
                    && capacity == 4
                    && fixed_graph),
            "ONECAT_Q4_COPY_WIDE requires COPY_DRAFTS, TP4, four slots, fixed seven-step graphs and no coupled or score capture"
        );
        Ok(())
    }

    pub(crate) fn load(dflash: bool, volta: bool, tp: usize) -> Result<Self> {
        fn read(key: &'static str, slot: &'static OnceLock<Option<String>>) -> Result<bool> {
            let value = slot
                .get_or_init(|| std::env::var_os(key).map(|v| v.to_string_lossy().into_owned()));
            parse_switch(key, value.as_deref())
        }
        static RECORD: OnceLock<Option<String>> = OnceLock::new();
        static WIDE: OnceLock<Option<String>> = OnceLock::new();
        static COPY: OnceLock<Option<String>> = OnceLock::new();
        static CDF: OnceLock<Option<String>> = OnceLock::new();
        static TOPK: OnceLock<Option<String>> = OnceLock::new();
        let opts = Self {
            record_scores: read("ONECAT_Q4_RECORD_SCORES", &RECORD)?,
            copy_wide: read("ONECAT_Q4_COPY_WIDE", &WIDE)?,
            copy_drafts: read("ONECAT_Q4_COPY_DRAFTS", &COPY)?,
            coupled: read("ONECAT_Q4_COUPLED_DRAFTS", &CDF)?,
            split_topk: read("ONECAT_Q4_SPLIT_TOPK", &TOPK)?,
        };
        ensure!(
            opts.is_off() || (dflash && volta),
            "Qwen4 sampling switches require DFlash2 on SM70"
        );
        ensure!(
            !opts.split_topk || tp == 4,
            "ONECAT_Q4_SPLIT_TOPK requires TP4"
        );
        ensure!(
            !opts.record_scores || (tp == 4 && !opts.split_topk && !opts.copy_drafts),
            "ONECAT_Q4_RECORD_SCORES requires TP4 without split or copy"
        );
        Ok(opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_price_is_a_copy_only_experiment() {
        let mut opts = Q4Sampling {
            copy_wide: true,
            ..Default::default()
        };
        assert!(!opts.is_off());
        assert!(opts.check_wide(4, 7, 4, true).is_err());
        opts.copy_drafts = true;
        assert!(opts.check_wide(4, 7, 4, true).is_ok());
        assert!(opts.check_wide(4, 7, 1, true).is_err());
        assert!(opts.check_wide(4, 7, 8, true).is_err());
        assert!(opts.check_wide(4, 3, 4, true).is_err());
        assert!(opts.check_wide(2, 7, 4, true).is_err());
        assert!(opts.check_wide(4, 7, 4, false).is_err());
        opts.coupled = true;
        assert!(opts.check_wide(4, 7, 4, true).is_err());
    }

    #[test]
    fn disabled_capture_has_no_stale_plan_keys() -> Result<()> {
        let plan = serde_json::to_value(Q4Sampling::default())?;
        assert_eq!(
            plan,
            serde_json::json!({"coupled":false,"split_topk":false})
        );
        Ok(())
    }
}

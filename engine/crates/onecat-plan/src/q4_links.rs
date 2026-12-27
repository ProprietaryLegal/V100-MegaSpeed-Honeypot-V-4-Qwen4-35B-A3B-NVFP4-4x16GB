// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Switches and card memory of Qwen4-MoE on cards without NVLink. The planner and the engine take
//! every size from here, so both count the same bytes.
//!
//! `ONECAT_Q4_HOST_SUM=1`: on four host-mapped ranks, add FP16 rows in host memory and
//! return the result to every rank. The relay needs pinned RAM only. Independent scatter
//! buffers remain charged, including on a group that turns out to have direct peer access.
//! `ONECAT_Q4_HOST_SUM_LONG` overrides only the long sums. Unset follows HOST_SUM.
//!
//! `ONECAT_Q4_COPY_PATH=1`: the large all-reduces of a prompt go through the copy engines
//! (`Comm::set_copy_path`) when the cards can only reach each other through host RAM.
//!
//! `ONECAT_Q4_COPY_SCATTER=1`: the same calls, and the large all-gathers, in scatter mode
//! (`Comm::set_copy_scatter`), through host RAM or card to card. A card then fetches only the slice
//! it sums: with four cards a prompt's half layer brings 24 MiB down each link instead of 36 (the
//! kernels) or 60 (the copy path). It goes before the copy path when both are on.
//!
//! `ONECAT_Q4_HC_M8=1`: the hyper-connections of up to 8 rows run in the fast packed kernels' own
//! arithmetic, but on the checkpoint's matrices in place. The packed copy (about 658 MiB a card),
//! which cards below 24 GiB have to leave out, is then made on no card. It serves every layout
//! that lacks the one-step exchange of four cards on NVLink.
//! `ONECAT_Q4_HC_TILES=1` changes only the way the eight-row in-place program
//! on four unlinked ranks reads those weights. No additional device allocation.
//!
//! `ONECAT_Q4_PEER_ONLY=1` is a test switch of the native library: a board with NVLink then runs the
//! code of cards behind a PCIe switch. A time taken with it is a lower bound for such a machine:
//! kernels, exchanges, order of sums and card memory are the same, but the bytes still cross NVLink.

use std::sync::OnceLock;

use crate::switches::parse_switch;
use crate::vram_budget::GIB;
use serde::{Deserialize, Serialize};

/// The selector looks up the current proposals, the anchor, and the
/// preceding proposals. The runner and the link reservation use this count.
pub const DEFAULT_SELECTOR_TOP_K: usize = 16;
pub const fn selector_rows(drafts: usize, top_k: usize) -> usize {
    drafts * top_k + 1 + drafts.saturating_sub(1) * top_k
}

fn zero(words: &usize) -> bool {
    *words == 0
}

/// What the environment asks for. Both host routes default to off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Q4LinkSwitches {
    pub host_sum: bool,
    pub host_sum_long: bool,
    pub copy_path: bool,
    pub copy_scatter: bool,
    pub hc_in_place: bool,
    pub hc_tiles: bool,
}

/// What a plan carries for the ranks. One decision for all of them: the residual stream is
/// replicated, so ranks that chose differently would drift apart.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Q4LinkPlan {
    /// Only an actual host-mapped group arms the reducer at startup.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub host_sum: bool,
    /// Eager bulk all-reduces and replicated prompt mixing.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub host_sum_long: bool,
    /// Largest sharded DFlash2 word-table sum per chat, in FP16 elements.
    #[serde(default, skip_serializing_if = "zero")]
    pub selector_words_per_chat: usize,
    /// The copy path is asked for. The group takes it only if it is host-mapped, which is known
    /// once the communicator exists.
    pub copy_path: bool,
    /// Scatter mode of the copy engines is asked for; every route without NVLink has it.
    #[serde(default)]
    pub copy_scatter: bool,
    /// Hyper-connections of up to 8 rows read the checkpoint's matrices in place.
    #[serde(default)]
    pub hc_in_place: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hc_tiles: bool,
}

impl Q4LinkPlan {
    pub fn any_host_sum(&self) -> bool {
        self.host_sum || self.host_sum_long
    }

    pub fn is_off(&self) -> bool {
        *self == Self::default()
    }

    /// Only link buffers need the extra space. These are table lookups,
    /// never model tokens, logits or KV entries. Round once across all chats.
    pub fn reservation_rows(&self, tokens: usize, chats: usize, hidden: usize) -> usize {
        tokens.max((chats * self.selector_words_per_chat).div_ceil(hidden))
    }
}

/// Four cards on NVLink exchange and mix in one step and hold their own packed weights for it.
#[inline]
pub const fn has_hc_1hop(tp_size: usize, nvlink_full_mesh: bool) -> bool {
    tp_size == 4 && nvlink_full_mesh
}

impl Q4LinkSwitches {
    /// Once per process, before budgeting can discard an unsupported request.
    pub(crate) fn report_inactive(self, tp: usize, nvlink: bool) {
        if self.hc_tiles && !self.plan_for(tp, nvlink).hc_tiles {
            tracing::warn!(
                "ONECAT_Q4_HC_TILES inactive, requires ONECAT_Q4_HC_M8=1 and TP4 without full NVLink"
            );
        }
        if (self.host_sum || self.host_sum_long) && (tp != 4 || nvlink) {
            static REPORT: std::sync::Once = std::sync::Once::new();
            REPORT.call_once(|| {
                let reason = if tp != 4 {
                    "requires four ranks"
                } else {
                    "NVLink full mesh"
                };
                tracing::warn!("ONECAT_Q4_HOST_SUM inactive on TP{tp}, {reason}");
            });
        }
    }

    /// What of this applies to a Qwen4 model on `tp_size` cards.
    pub fn plan_for(self, tp_size: usize, nvlink_full_mesh: bool) -> Q4LinkPlan {
        let no_nvlink = tp_size > 1 && !nvlink_full_mesh;
        Q4LinkPlan {
            host_sum: self.host_sum && tp_size == 4 && no_nvlink,
            host_sum_long: self.host_sum_long && tp_size == 4 && no_nvlink,
            selector_words_per_chat: 0,
            copy_path: self.copy_path && !self.copy_scatter && no_nvlink,
            copy_scatter: self.copy_scatter && no_nvlink,
            hc_in_place: self.hc_in_place && !has_hc_1hop(tp_size, nvlink_full_mesh),
            hc_tiles: self.hc_tiles && self.hc_in_place && tp_size == 4 && no_nvlink,
        }
    }

    /// Reads the switches once a process. Anything but `0` or `1` stops the start: a switch that
    /// was misspelt must not look as if it worked.
    pub fn from_env() -> anyhow::Result<Self> {
        static READ: OnceLock<Result<Q4LinkSwitches, String>> = OnceLock::new();
        READ.get_or_init(|| {
            let switch = |name: &str| {
                let word = std::env::var_os(name);
                parse_switch(name, word.as_ref().map(|s| s.to_string_lossy()).as_deref())
                    .map_err(|e| e.to_string())
            };
            // The native library reads this one; its word is checked here with the others.
            switch("ONECAT_Q4_PEER_ONLY")?;
            let host_sum = switch("ONECAT_Q4_HOST_SUM")?;
            let long = std::env::var_os("ONECAT_Q4_HOST_SUM_LONG");
            Ok(Self {
                host_sum,
                host_sum_long: long_switch(
                    host_sum,
                    long.as_ref().map(|s| s.to_string_lossy()).as_deref(),
                )?,
                copy_path: switch("ONECAT_Q4_COPY_PATH")?,
                copy_scatter: switch("ONECAT_Q4_COPY_SCATTER")?,
                hc_in_place: switch("ONECAT_Q4_HC_M8")?,
                hc_tiles: switch("ONECAT_Q4_HC_TILES")?,
            })
        })
        .clone()
        .map_err(anyhow::Error::msg)
    }
}

fn long_switch(short: bool, word: Option<&str>) -> Result<bool, String> {
    match word.map(str::trim) {
        None => Ok(short),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("ONECAT_Q4_HOST_SUM_LONG={other}: expected 0 or 1")),
    }
}

/// Largest step and speculative batch. Planning, link reservation and the model
/// must agree even when a verification batch is larger than the prompt chunk.
pub fn step_shape(
    max_batch: usize,
    prefill_chunk: usize,
    steps: usize,
    total_vram_bytes: u64,
) -> (usize, usize) {
    let cap = if total_vram_bytes >= 24 * GIB { 64 } else { 32 };
    let batch = if steps > 0 {
        max_batch.clamp(1, cap)
    } else {
        0
    };
    let tokens = prefill_chunk
        .max(max_batch)
        .max(batch * (steps + 1))
        .max(256);
    (tokens, batch)
}

/// Bytes of the largest FP16 all-reduce. Each card keeps this much pinned in host RAM.
#[inline]
pub const fn copy_path_call_bytes(max_step_tokens: usize, hidden_size: usize) -> usize {
    max_step_tokens * hidden_size * 2
}

impl Q4LinkPlan {
    /// Card memory of the staging buffer. Copy path: the inputs of all ranks, stacked. Scatter
    /// mode: this rank's slice from every other rank.
    pub const fn stage_bytes(
        &self,
        tp_size: usize,
        max_step_tokens: usize,
        hidden_size: usize,
    ) -> usize {
        let call = copy_path_call_bytes(max_step_tokens, hidden_size);
        if self.copy_scatter && tp_size > 1 {
            (tp_size - 1) * call.div_ceil(tp_size)
        } else if self.copy_path && tp_size > 1 {
            tp_size * call
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_sums_follow_the_original_switch_unless_explicitly_overridden() {
        for short in [false, true] {
            assert_eq!(long_switch(short, None), Ok(short));
            assert_eq!(long_switch(short, Some("0")), Ok(false));
            assert_eq!(long_switch(short, Some("1")), Ok(true));
            for invalid in ["", "yes", "-1", "2"] {
                assert!(long_switch(short, Some(invalid)).is_err());
            }
            for long in [false, true] {
                let switches = Q4LinkSwitches {
                    host_sum: short,
                    host_sum_long: long,
                    ..Default::default()
                };
                let plan = switches.plan_for(4, false);
                assert_eq!((plan.host_sum, plan.host_sum_long), (short, long));
                assert!(switches.plan_for(4, true).is_off());
                assert!(switches.plan_for(2, false).is_off());
            }
        }
    }

    #[test]
    fn a_switch_is_on_only_for_one_and_refuses_other_words() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(!parse_switch("ONECAT_Q4_HOST_SUM", off).unwrap());
        }
        assert!(parse_switch("ONECAT_Q4_HOST_SUM", Some("1")).unwrap());
        for wrong in ["yes", "on", "true", "2", "-1"] {
            assert_eq!(
                parse_switch("ONECAT_Q4_HOST_SUM", Some(wrong))
                    .unwrap_err()
                    .to_string(),
                format!("ONECAT_Q4_HOST_SUM={wrong}: expected 0 or 1")
            );
        }
    }

    /// Qwen4-35B: 4,096 rows of 2,048 FP16 values are 16 MiB. The copy path stacks them for every
    /// card, scatter mode holds a quarter from each of the three others.
    #[test]
    fn the_stage_holds_what_the_mode_fetches() {
        const MIB: usize = 1 << 20;
        assert_eq!(copy_path_call_bytes(4096, 2048), 16 * MIB);
        let copy = Q4LinkPlan {
            copy_path: true,
            ..Default::default()
        };
        assert_eq!(copy.stage_bytes(4, 4096, 2048), 64 * MIB);
        assert_eq!(copy.stage_bytes(2, 4096, 2048), 32 * MIB);
        assert_eq!(copy.stage_bytes(1, 4096, 2048), 0);
        let scatter = Q4LinkPlan {
            copy_scatter: true,
            ..Default::default()
        };
        assert_eq!(scatter.stage_bytes(4, 4096, 2048), 12 * MIB);
        assert_eq!(scatter.stage_bytes(2, 4096, 2048), 8 * MIB);
        assert_eq!(Q4LinkPlan::default().stage_bytes(4, 4096, 2048), 0);
    }

    #[test]
    fn scatter_mode_goes_before_the_copy_path() {
        let both = Q4LinkSwitches {
            host_sum: false,
            host_sum_long: false,
            copy_path: true,
            copy_scatter: true,
            hc_in_place: false,
            hc_tiles: false,
        };
        let plan = both.plan_for(4, false);
        assert!(plan.copy_scatter && !plan.copy_path);
        assert!(both.plan_for(4, true).is_off());
        assert!(both.plan_for(1, true).is_off());
    }
}

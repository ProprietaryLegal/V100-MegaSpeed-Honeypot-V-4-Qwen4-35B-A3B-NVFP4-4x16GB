// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Borrow rank-local storage and an active clock only for the current pass.
use super::{Qwen4ExecView, Qwen4MoeRank, types::TargetStepPtrs};
use crate::blocks::read_clock::Trace;

impl Qwen4MoeRank {
    #[inline]
    pub(super) fn exec_view(&self, sp_hc_graph_safe: bool) -> Qwen4ExecView<'_> {
        Qwen4ExecView {
            trace: Trace::active(self.read_clock.as_deref()),
            shared: &self.shared,
            scratch: &self.scratch,
            tiered_scratch: self.tiered_scratch.as_ref(),
            dcp: self.dcp.as_ref(),
            d_block_table: &self.step_io.d_block_table,
            max_step_tokens: self.step_io.max_step_tokens,
            has_active_mrope: self.step_io.has_active_mrope,
            mrope_positions_ptr: self.step_io.mrope_positions_ptr(),
            vision: Some(&self.vision),
            d_embed_local_ids: None,
            hc_peer_pool: &self.hc_peer_pool,
            ple_scratch: self.ple_scratch.as_ref(),
            df_aux_taps: self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: true,
            sp_hc_graph_safe,
            split: None,
        }
    }
}

impl Qwen4ExecView<'_> {
    /// Keep decode projections on the carried panel. A 16-token prefill has no
    /// candidates and must still select the ordinary prefill path.
    pub(super) fn projection_tier(&self, ptrs: &TargetStepPtrs, max_q_len: i32) -> i32 {
        if max_q_len == 16 && !ptrs.out_state_slots.is_null() && self.shared.gdn_pool.wide_history()
        {
            8
        } else {
            max_q_len
        }
    }
}

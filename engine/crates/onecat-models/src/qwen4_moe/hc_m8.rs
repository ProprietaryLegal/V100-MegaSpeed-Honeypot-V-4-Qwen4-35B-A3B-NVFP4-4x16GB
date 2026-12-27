// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which weights the fused hyper-connection kernels of up to 8 rows read.

use onecat_ops::{DeviceBuffer, DevicePtr, OnecatHcMixInPlaceDesc, OnecatStream, norm_hc};
use onecat_plan::q4_links::Q4LinkPlan;

use crate::LinearWeight;

use super::shared::Qwen4ExecView;
use super::types::HcWeights;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InPlace {
    Off,
    Direct,
    Tiles,
}

impl InPlace {
    pub(super) fn new(plan: Q4LinkPlan, rank: usize) -> Self {
        if !plan.hc_in_place {
            Self::Off
        } else if plan.hc_tiles {
            if rank == 0 {
                tracing::info!("ONECAT_Q4_HC_TILES on for eight-row in-place FP16 mixers");
            }
            Self::Tiles
        } else {
            Self::Direct
        }
    }

    fn tiled(self, rows: i32) -> bool {
        self == Self::Tiles && rows == 8
    }

    pub(super) fn mix(
        self,
        desc: &OnecatHcMixInPlaceDesc,
        stream: OnecatStream,
    ) -> anyhow::Result<()> {
        if self.tiled(desc.num_tokens) {
            norm_hc::hc_mix_m8_tiled(desc, stream)?;
        } else {
            norm_hc::hc_mix_m8_in_place(desc, stream)?;
        }
        Ok(())
    }
}

/// The weights the fused kernels of up to 8 rows read: a packed copy, or the checkpoint's own.
pub(super) enum HcM8<'a> {
    Packed {
        down: &'a DeviceBuffer,
        up: &'a DeviceBuffer,
        has_inj: bool,
    },
    InPlace {
        down: DevicePtr,
        up: DevicePtr,
        inj: Option<DevicePtr>,
    },
}

impl HcM8<'_> {
    /// The down-projection computes the inject logits as well.
    pub(super) fn fuses_inj(&self) -> bool {
        match self {
            Self::Packed { has_inj, .. } => *has_inj,
            Self::InPlace { inj, .. } => inj.is_some(),
        }
    }
}

impl Qwen4ExecView<'_> {
    #[inline]
    pub(super) fn fp16_inject_ptr(&self, hc: &HcWeights) -> Option<DevicePtr> {
        let sh = self.shared;
        match &hc.inject {
            Some(LinearWeight::Fp16 { weight, n, k })
                if *n == sh.hc_count && *k == sh.hyper_dim =>
            {
                Some(*weight)
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn fp16_up_ptr(&self, hc: &HcWeights, allow_h2560: bool) -> Option<DevicePtr> {
        let sh = self.shared;
        let ok = sh.hc_count == 4
            && ((sh.hidden_size == 2048 && sh.hc_lowrank == 256)
                || (allow_h2560 && sh.hidden_size == 2560 && sh.hc_lowrank == 320));
        match &hc.up {
            LinearWeight::Fp16 { weight, n, k }
                if ok && *n == sh.hyper_dim && *k == sh.hc_lowrank =>
            {
                Some(*weight)
            }
            _ => None,
        }
    }

    #[inline]
    pub(super) fn hc_m8<'h>(&self, hc: &'h HcWeights, num_tokens: i32) -> Option<HcM8<'h>> {
        let sh = self.shared;
        if !self.allow_global_bss_decode_kernels()
            || num_tokens > 8
            || sh.hidden_size != 2048
            || sh.hc_count != 4
            || sh.hc_lowrank != 256
        {
            return None;
        }
        if let (Some(down), Some(up)) = (&hc.m8_down_packed, &hc.m8_up_packed) {
            return Some(HcM8::Packed {
                down,
                up,
                has_inj: hc.m8_down_has_inj,
            });
        }
        match (&hc.down, self.fp16_up_ptr(hc, false)) {
            (
                LinearWeight::Fp16 {
                    weight: down,
                    n: 256,
                    k: 8192,
                },
                Some(up),
            ) if sh.hc_in_place != InPlace::Off => Some(HcM8::InPlace {
                down: *down,
                up,
                inj: self.fp16_inject_ptr(hc),
            }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_only_at_eight_in_place_rows() {
        for rows in 0..=16 {
            for tiles in [false, true] {
                let plan = Q4LinkPlan {
                    hc_in_place: true,
                    hc_tiles: tiles,
                    ..Default::default()
                };
                assert_eq!(InPlace::new(plan, 0).tiled(rows), tiles && rows == 8);
            }
        }
        assert_eq!(InPlace::new(Q4LinkPlan::default(), 0), InPlace::Off);
    }
}

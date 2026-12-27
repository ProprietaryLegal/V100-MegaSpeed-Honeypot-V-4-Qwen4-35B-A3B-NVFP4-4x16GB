// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! DFlash2 shares the target's ID-order quantile, one per absolute position.
//! After TensorFold PR 25 (Jay Leaton). No change to the target sampler.

use crate::DraftSamplingSpec;
use anyhow::{Result, ensure};

/// Slot 3 holds B sequence lengths in space reserved for B*(K+1) words.
/// Fill the other B*K with FP32 draws in draft order, zeros for greedies and
/// padding. The same slab, pointer and single upload work under graph replay.
pub(super) fn stage_draws(
    slot: &mut [i32],
    live: usize,
    batch: usize,
    k: usize,
    specs: &[DraftSamplingSpec],
    sampling: bool,
) -> Result<()> {
    ensure!(
        k > 0 && live <= batch && batch * (k + 1) <= slot.len(),
        "DFlash2 draw slab too short for {live}/{batch} sequences and {k} guesses"
    );
    ensure!(
        specs.len() == if sampling { live } else { 0 },
        "DFlash2 missing or stale sampling metadata for {live} sequences"
    );
    let dst = &mut slot[batch..batch * (k + 1)];
    dst.fill(0);
    for (row, spec) in dst.chunks_exact_mut(k).zip(specs) {
        // Other request profiles retain the original greedy proposal. Filtering
        // and grammar still run on the target for every sampled position.
        if spec.temperature == 1.0 && spec.top_k == 20 && spec.top_p == 0.95 && spec.min_p == 0.0 {
            for (j, bits) in row.iter_mut().enumerate() {
                *bits = spec.target_uniform(j).to_bits() as i32;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_then_greedy_only_and_changed_width() {
        let spec = DraftSamplingSpec {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            ..Default::default()
        };
        for k in 1..=7 {
            let mut buf = vec![-7; 4 * (k + 1)];
            let mixed = [
                spec,
                DraftSamplingSpec {
                    temperature: 0.0,
                    ..spec
                },
                DraftSamplingSpec { top_k: 65, ..spec },
            ];
            stage_draws(&mut buf, 3, 4, k, &mixed, true).unwrap();
            assert_eq!(&buf[..4], &[-7; 4]);
            assert!(buf[4..4 + k].iter().all(|&x| x > 0));
            assert!(buf[4 + k..].iter().all(|&x| x == 0));
            stage_draws(&mut buf, 4, 4, k, &[], false).unwrap();
            assert!(buf[4..].iter().all(|&x| x == 0));
            assert!(stage_draws(&mut buf[1..], 4, 4, k, &[], false).is_err());
            assert!(stage_draws(&mut buf, 4, 4, k, &mixed, true).is_err());
        }
    }
}

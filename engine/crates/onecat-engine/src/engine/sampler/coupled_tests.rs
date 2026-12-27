// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use onecat_models::DraftSamplingSpec;

fn draws(seed: u64, position: u64) -> DraftSamplingSpec {
    DraftSamplingSpec {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        request_seed: seed,
        seed: derive_seq_seed(seed, position),
    }
}

#[test]
fn absolute_uniform_across_rejections() {
    // Random123 Philox4x32-10, zero key and counter, first output.
    let reference = ((0x6627_e8d5_u32 >> 9) as f32 + 0.5) / 8388608.0;
    assert_eq!(draws(0, 0).target_uniform(0), reference);
    for start in [0, 1, 7, 2047, 239999] {
        let block = draws(0xdead_beef_0000_0123, start);
        for j in 0..7 {
            let u = block.target_uniform(j);
            assert!(u > 0.0 && u < 1.0);
            assert_eq!(
                u,
                draws(block.request_seed, start + j as u64).target_uniform(0)
            );
        }
    }
}

// The first target assigns 1/2,1/4,1/4. Draft assigns 1/4,1/2,1/4.
// Second target forbids repeating the first and splits the rest evenly.
// A rejection must drop its speculative suffix and restart at position one.
fn trial(u: f32, v: f32) -> (usize, usize, bool) {
    let draft = if u <= 0.25 {
        0
    } else if u <= 0.75 {
        1
    } else {
        2
    };
    let first = if u <= 0.5 {
        0
    } else if u <= 0.75 {
        1
    } else {
        2
    };
    let second = |prev: i32| (prev + if v <= 0.5 { 1 } else { 2 }) % 3;
    let (count, output) = match_spec_samples(&[draft], &[first, second(draft)], 1, 2);
    let a = output[0];
    let b = if count[0] == 1 { second(a) } else { output[1] };
    (a as usize, b as usize, count[0] == 2)
}

#[test]
fn every_quarter_ticket_and_bonus() {
    let mut joint = [[0; 3]; 3];
    let mut kept = 0;
    for x in 0..4 {
        for y in 0..4 {
            let (a, b, accepted) = trial((x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 4.0);
            joint[a][b] += 1;
            kept += usize::from(accepted);
        }
    }
    assert_eq!(joint, [[0, 4, 4], [2, 0, 2], [2, 2, 0]]);
    assert_eq!(kept, 12);
}

#[test]
fn sampled_joint_law() {
    const N: u64 = 1 << 18;
    let mut joint = [[0u64; 3]; 3];
    let mut kept = 0;
    for seed in 0..N {
        let spec = draws(seed, 2047);
        let (a, b, accepted) = trial(spec.target_uniform(0), spec.target_uniform(1));
        joint[a][b] += 1;
        kept += u64::from(accepted);
    }
    eprintln!("N={N} joint={joint:?}, first accepted={kept}");
    // Fixed before data. Hoeffding + union over <=32 cells gives <5e-7.
    for (i, row) in joint.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            if i == j {
                assert_eq!(count, 0);
                continue;
            }
            let want = if i == 0 { 0.25 } else { 0.125 };
            assert!((count as f64 / N as f64 - want).abs() <= 0.006);
        }
    }
    assert!((kept as f64 / N as f64 - 0.75).abs() <= 0.006);
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn real_mapping_must_be_locked_before_the_first_ticket() -> Result<()> {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/blocks/round_clock_tests.rs"
    ));
    let mapping = Arc::new(onecat_ops::mem::MmapReadOnly::open_random(path)?);
    let clock = RoundClock::new(mapping.clone(), 4, 7)?;
    assert!(clock.next_locked_id().is_none());
    mapping.lock_in_ram(&std::fs::File::open(path)?)?;
    assert_eq!(clock.next_locked_id(), Some(0));
    Ok(())
}

#[test]
fn validation_uses_only_calibration_cost_and_rejects_bad_measurements() {
    // Rounds of two short texts in us. A 3% discrepancy is
    // 146.229 us on the prose reference. Do not fit the validation set.
    let reference = 4874.3;
    let cut = 4938.6 - reference;
    assert!(closes(reference, 4938.6 + 146.2 - cut));
    assert!(!closes(reference, 4938.6 + 146.3 - cut));
    assert!(!closes(reference, 4938.6 - 146.3 - cut));
    assert!(!closes(0.0, 0.0));
    assert!(!closes(reference, f64::NAN));
    assert!(!closes(f64::INFINITY, reference));
}

#[test]
fn both_halves_have_control_and_each_gpu_sample_has_a_following_mark() {
    for base in [0, 8] {
        let arms = (base..base + 8).map(Arm::at).collect::<Vec<_>>();
        for arm in [Arm::Bare, Arm::Outer, Arm::Cut, Arm::Drain] {
            assert_eq!(arms.iter().filter(|&&v| v == arm).count(), 2);
        }
        for i in base..base + 8 {
            if Arm::at(i).measures() {
                assert_ne!(Arm::at(i + 1), Arm::Bare);
            }
            if Arm::at(i) == Arm::Cut {
                assert_ne!(Arm::at(i + 1), Arm::Cut);
            }
        }
    }
}

#[test]
fn sparse_layer_reports_score_separately_from_page_selection() {
    // The full-size graph reserves one extra KV page. Rounding the four
    // compressed vectors/page to 32-column tiles puts a shard eight pages
    // over the 4-CTA cutoff. Exercise both compiled names.
    let pages = 262_144usize / 16 + 1;
    assert_eq!((pages * 4).div_ceil(32).div_ceil(4) * 8, 4104);
    for selector in [
        "qsa_scores_to_local_topk_pairs_kernel",
        "qsa_scores_to_local_topk_4cta_kernel",
    ] {
        check_sparse_labels(selector);
    }
}

fn check_sparse_labels(selector: &str) {
    let labels = [
        "gdn_input",
        "gdn_verify",
        "moe_router",
        "moe_nvfp4_w13",
        "moe_nvfp4_w2",
        "hcx_h",
    ];
    let mut graph = Vec::new();
    for layer in 1..40 {
        if layer % 4 == 3 {
            graph.extend([
                "qpn8",
                "qsa_qk_norm_rope_kv_write_and_pre_index_d256_r64_kernel",
                "qsa_score_4h_128d_hmma_kernel",
                selector,
                "p2p_allgather_ll_kernel",
                "qsa_merge_sharded_topk_544_bitonic_kernel",
                "pair_exchange",
                "dcp_sparse_union_pages_u8_kernel",
                "dcp_sparse_hmma_d256_prefill_bn64_kernel",
                "dcp_sparse_splitk_reduce_f16_d256_kernel",
                "pair_exchange",
                "dcp_lse_combine2_vec8_kernel",
            ]);
            graph.extend(&labels[2..]);
        } else {
            graph.extend(labels);
        }
    }
    graph.push("lm_head");
    let names = graph.into_iter().map(String::from).collect::<Vec<_>>();
    let parts = parts::split(2, &names, false).unwrap();
    for (stage, n) in [
        ("index_score", 10),
        ("index_top", 20),
        ("pages_union", 10),
        ("pages_math", 10),
        ("pages_reduce", 10),
        ("index_exchange", 10),
        ("exchange", 20),
    ] {
        assert_eq!(
            parts
                .iter()
                .filter(|p| p.0 == "attention" && p.1 == stage)
                .count(),
            n,
            "{stage}"
        );
    }
}

#[test]
fn pair_exchange_accounts_for_only_its_own_peer() {
    // First four numbers of SLIM's HC+W13 layer measurements.
    let elapsed = [109.31, 103.68, 101.38, 101.12];
    let (work, extra) = peers(elapsed, true);
    assert!((work - (103.68 + 101.12) / 2.).abs() < 1e-8);
    assert!((extra - (5.63 + 0.26) / 4.).abs() < 1e-8);
    let (work, extra) = peers(elapsed, false);
    assert_eq!(work, 101.12);
    assert!((extra - (8.19 + 2.56 + 0.26) / 4.).abs() < 1e-8);
}

fn greedy_round(kv: i32, copies: Vec<crate::CopyDraft>) -> MtpRoundInput {
    MtpRoundInput {
        clock: None,
        num_seqs: 1,
        mtp_steps: 7,
        last_accepted_tokens: vec![1],
        base_kv_lens: vec![kv - 8],
        verify_slot_mapping: vec![0; 8],
        block_table: vec![0],
        max_blocks_per_seq: 1,
        max_kv_len: kv,
        state_slots: vec![0],
        out_state_slots: vec![0; 8],
        mtp_seq_slots: vec![0],
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
        draft_sampling: Vec::new(),
        copy_drafts: copies,
    }
}

#[test]
fn copied_guesses_get_no_ticket_and_no_measurement_spans_them() -> Result<()> {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/blocks/round_clock_tests.rs"
    ));
    let table = Arc::new(onecat_ops::mem::MmapReadOnly::open_random(path)?);
    table.lock_in_ram(&std::fs::File::open(path)?)?;
    let (tx, rx) = mpsc::channel();
    let clock = RoundClock {
        table,
        steps: 7,
        counter: AtomicU64::new(8), // past the warmup
        refused: AtomicU64::new(0),
        tx,
    };
    let plain = |kv| clock.start(&[5], &greedy_round(kv, Vec::new()), true, Some(1));
    let copied = |kv| {
        let row = crate::CopyDraft {
            row: 0,
            ids: vec![3; 7],
        };
        clock.start(&[5], &greedy_round(kv, vec![row]), true, Some(1))
    };
    let finish = |a: &Arc<Ticket>, b: &Arc<Ticket>| {
        drop(a.check_timer());
        a.finish(b, 0, true, Reading::Bare, Worker::default())
    };
    let first = plain(100).unwrap();
    let second = plain(103).unwrap();
    finish(&first, &second)?;
    assert_eq!(rx.try_recv()?.id, 8);

    // Two tokens in the copied round and two in the next: the KV step of four
    // alone would pass for one plain round.
    assert!(copied(105).is_none());
    let third = plain(107).unwrap();
    assert_eq!(third.id, second.id + 1);
    finish(&second, &third)?;
    assert!(rx.try_recv().is_err());

    // The next two plain rounds measure again.
    let fourth = plain(110).unwrap();
    finish(&third, &fourth)?;
    assert_eq!(rx.try_recv()?.id, third.id);

    // A ticket missing on this rank is still an error.
    let fifth = plain(112).unwrap();
    let sixth = plain(114).unwrap();
    drop(fourth.check_timer());
    let lost = fourth.finish(&sixth, 0, true, Reading::Bare, Worker::default());
    assert_eq!(lost.unwrap_err().to_string(), "round clock lost a dispatch");
    drop(fifth);
    Ok(())
}

#[test]
fn solo_layer_charges_the_reduce_and_post_mix_to_this_layer() -> Result<()> {
    // One GDN in the first target graph. Kernel symbols come from the SM70 library.
    let labels = [
        "qpn8",
        "gdn_verify",
        "qpn8",
        "hc_combine_rms_norm_fixed_kernel",
        "hc_down_silu_inj_m8_packed_kernel",
        "hc_up_mix_m8_packed_kernel",
        "skinny_moe_router",
        "skinny_moe_nvfp4_w13_vec4_kernel",
        "skinny_moe_nvfp4_w2_ws_kernel",
        "skinny_moe_w2_ws_reduce_kernel",
        "hc_combine_rms_norm_inj_fixed_kernel",
    ]
    .map(str::to_owned);
    let parts = parts::split(1, &labels, true)?;
    assert_eq!(parts[3].1, "output_hc");
    assert_eq!(parts[9].1, "W2_reduce");
    assert_eq!(parts[10].1, "post_hc");
    assert!(parts::split(1, &labels[..10], true).is_err());
    Ok(())
}

#[test]
fn solo_tickets_follow_the_recorded_width() -> Result<()> {
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/blocks/round_clock_tests.rs"
    ));
    let table = Arc::new(onecat_ops::mem::MmapReadOnly::open_random(path)?);
    table.lock_in_ram(&std::fs::File::open(path)?)?;
    for k in [3, 7] {
        let clock = RoundClock::new(table.clone(), 1, k)?;
        for requested in [1, 3, 7] {
            let mut round = greedy_round(100, Vec::new());
            round.mtp_steps = requested;
            let ticket = clock.start(&[5], &round, true, Some(1));
            assert_eq!(ticket.is_some(), requested == k as i32);
        }
    }
    for (tp, k) in [(1, 1), (1, 5), (2, 7), (4, 3)] {
        assert!(RoundClock::new(table.clone(), tp, k).is_err());
    }
    Ok(())
}

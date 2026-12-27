// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn pp4_all_stages_use_tp1_recurrent_layout() {
    // The draft head is present only on the last stage. Its plan controls
    // the GDN state layout on all 40 layers even in ordinary greedy steps.
    for local in [0, 0, 0, 7] {
        assert_eq!(replay_steps(true, 7, local), 7);
    }
    assert_eq!(replay_steps(false, 7, 0), 0);
    assert_eq!(replay_steps(false, 7, 5), 5);
}

#[test]
fn pp4_wire_is_complete_for_real_step_shapes() -> Result<()> {
    for rows in [1, 4, 8, 256, 4096] {
        let shape = Shape::new(rows)?;
        assert_eq!(shape.residual, rows * 16_384);
        assert_eq!(shape.block, rows * 4096);
        assert_eq!(shape.injection, rows * 8);
        assert_eq!(shape.bytes(), rows * 20_488);
    }
    assert!(Shape::new(0).is_err());
    assert!(Shape::new(4097).is_err());
    Ok(())
}

#[test]
fn pp4_will_not_accept_crossed_packets_or_partial_writes() -> Result<()> {
    let n = 8 * 20_488;
    for cut in [10, 21, 32] {
        let packet = Boundary {
            cut,
            rows: 8,
            storage: pin::Storage::Observation(vec![0x3c; n]),
            tap_count: 0,
        };
        assert!(packet.validate(cut, 8).is_ok());
        assert!(packet.validate(cut, 4).is_err());
        assert!(packet.validate(cut + 1, 8).is_err());
        for size in [n - 2, n - 1, n + 1] {
            assert!(
                Boundary {
                    cut,
                    rows: 8,
                    storage: pin::Storage::Observation(vec![0x3c; size]),
                    tap_count: 0,
                }
                .validate(cut, 8)
                .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn pp4_live_allocation_checks_all_stages_before_using_agreed_pages() -> Result<()> {
    for stride in [35_328, 52_992, 77_568] {
        let n = 16_385;
        assert_eq!(shared_blocks(n, stride, n + 37, stride)?, n);
        assert_eq!(shared_blocks(n, stride, n, stride)?, n);
        assert!(shared_blocks(n, stride, n - 1, stride).is_err());
        assert!(shared_blocks(n, stride, n, stride - 1).is_err());
    }
    Ok(())
}

#[test]
fn pp4_causal_inputs_cross_at_the_right_layer() -> Result<()> {
    for (cut, layers) in [(10, 0), (21, 1), (32, 3)] {
        let mut taps = vec![vec![0u8; 8 * 4096]; layers];
        check_taps(cut, 8, &taps)?;
        taps.push(vec![0; 8 * 4096]);
        assert!(check_taps(cut, 8, &taps).is_err());
        taps.pop();
        if let Some(t) = taps.last_mut() {
            t.pop();
            assert!(check_taps(cut, 8, &taps).is_err());
        }
    }
    Ok(())
}

#[test]
fn pp4_verify_layout_retains_offsets_and_the_replay_side() -> Result<()> {
    // A verify spanning positions 15..=22, two pages and a partial QSA group.
    let slab = round::verify_slab(
        [221, 1, 2, 3, 4, 5, 6, 7],
        15,
        &[47, 96, 97, 98, 99, 100, 101, 102],
        7,
        (3, 5, 1),
        &[0, 1, 2, 3, 4, 5, 6, 8],
    )?;
    assert_eq!(&slab[..8], &[221, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(&slab[8..16], &[15, 16, 17, 18, 19, 20, 21, 22]);
    assert_eq!(&slab[16..24], &[47, 96, 97, 98, 99, 100, 101, 102]);
    assert_eq!(slab[24], 23);
    assert_eq!(slab[32], 5);
    assert_eq!(&slab[40..48], &[0; 8]);
    assert_eq!(&slab[48..50], &[0, 8]);
    assert_eq!((slab[56], slab[64], slab[72], slab[80]), (7, 3, 5, 1));
    assert_eq!(&slab[88..96], &[0, 1, 2, 3, 4, 5, 6, 8]);
    assert_eq!(&slab[96..], &[15, 16, 17, 18, 19, 20, 21, 22]);
    Ok(())
}

#[test]
fn pp4_partial_copy_keeps_the_buffer_until_drain() {
    let mut drained = false;
    let result = finish_copies(Err(anyhow::anyhow!("second plane failed")), || {
        drained = true;
        Ok(())
    });
    assert!(drained);
    assert!(result.is_err_and(|e| e.to_string() == "second plane failed"));
    assert!(finish_copies(Ok(()), || anyhow::bail!("stream failed")).is_err());
}

#[test]
fn pp4_pinned_lease_lasts_through_receive_and_returns_after_drop() -> Result<()> {
    // A consumer still owns its packet until the receiving stream drains.
    // No extra packet may be allocated even while both are in use.
    fn send<T: Send>() {}
    send::<Boundary>();
    send::<onecat_ops::PinnedBuf<u8>>();
    let bank = pin::Bank::new(vec![vec![1u8; 8 * 20488], vec![2u8; 8 * 20488]])?;
    let first = bank.take()?;
    let other = bank.take()?;
    let addr = first.as_ref()?.as_ptr();
    assert!(bank.take().is_err());
    drop(first);
    let next = bank.take()?;
    assert_eq!(next.as_ref()?.as_ptr(), addr);
    assert_ne!(next.as_ref()?.as_ptr(), other.as_ref()?.as_ptr());
    assert!(bank.take().is_err());
    Ok(())
}

#[test]
fn pp4_parallel_chat_packet_limit_is_two_per_slot() -> Result<()> {
    let bank = pin::Bank::new((0..8).map(|i| vec![i as u8]).collect())?;
    let mut live = Vec::new();
    for i in 0..8 {
        let lease = bank.take()?;
        assert_eq!(lease.as_ref()?, &[i]);
        live.push(lease);
    }
    assert!(bank.take().is_err());
    drop(live);
    assert!(bank.take().is_ok());
    assert!(pin::Bank::new(vec![vec![0u8]; 9]).is_err());
    Ok(())
}

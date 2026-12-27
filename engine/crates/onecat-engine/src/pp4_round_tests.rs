// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn pp4_verify_ownership_and_rejection_cut() -> Result<()> {
    let key = Key {
        slot: 1,
        generation: 8,
    };
    let mut page = Cursor {
        base: 15,
        logical: 9,
    };
    let mut phase = Phase::Ready;
    let cp = Checkpoint {
        key,
        page,
        anchor: 92,
    };
    let row = cp.row(16, 128)?;
    assert_eq!(row.verify_slot_mapping, (271..279).collect::<Vec<_>>());
    assert_eq!(row.block_table, [16, 17]);
    assert_eq!(row.out_state_slots, [10, 11, 12, 13, 14, 15, 16, 17]);
    assert_eq!(row.mtp_seq_slots, [1]);
    assert!(phase.commit(3).is_err());
    phase.checkpoint(page, cp)?;
    assert!(phase.checkpoint(page, cp).is_err());
    assert!(phase.commit(3).is_err());
    phase.verified(Some(3))?;
    assert!(phase.commit(4).is_err());
    page = phase.commit(3)?;
    assert_eq!((page.base, page.logical), (18, 12));
    assert!(phase.commit(3).is_err());
    assert!(phase.checkpoint(page, cp).is_err());
    let next = Checkpoint {
        key,
        page,
        anchor: 999,
    };
    let row = next.row(16, 128)?;
    assert_eq!(row.out_state_slots, [9, 10, 11, 13, 14, 15, 16, 17]);
    assert_eq!(row.verify_slot_mapping[0], 274);
    assert!(next.row(16, 25).is_err());
    Ok(())
}

#[test]
fn pp4_first_mismatch_bonus_and_short_stop() -> Result<()> {
    let drafts = [11, 12, 13, 14, 15, 16, 17];
    for j in 0..8 {
        let mut target = [11, 12, 13, 14, 15, 16, 17, 18];
        target[j] = 107;
        let decision = decide(drafts, target, 19, &[200], false)?;
        assert_eq!((decision.accepted, decision.emitted), (j, j + 1));
        let short = decide(drafts, target, 2, &[200], false)?;
        assert_eq!((short.accepted, short.emitted), (j, (j + 1).min(2)));
        let stop = decide(drafts, target, 8, &[13], false)?;
        assert_eq!((stop.accepted, stop.emitted), (j, (j + 1).min(3)));
    }
    assert!(decide(drafts, [0; 8], 0, &[], false).is_err());
    assert!(decide(drafts, [248320; 8], 3, &[], false).is_err());
    Ok(())
}

#[test]
fn pp4_context_includes_last_uncommitted_guesses() {
    assert!(fit(4095, 1, 4096).is_ok());
    assert!(fit(4088, 2, 4096).is_ok());
    assert!(fit(4089, 2, 4096).is_err());
    assert!(fit(4086, 4, 4096).is_ok());
    assert!(fit(4087, 4, 4096).is_err());
    assert!(fit(20, usize::MAX, 4096).is_err());
    assert!(fit(20, 0, 4096).is_err());
    assert!(fit(0, 20, 4096).is_err());
}

#[test]
fn pp4_generation_cannot_steal_another_chat() -> Result<()> {
    let first = Key {
        slot: 0,
        generation: 1,
    };
    let next = Key {
        slot: 0,
        generation: 2,
    };
    let other = Key {
        slot: 1,
        generation: 1,
    };
    let mut slot = Place::default();
    slot.claim(first, 10u32)?;
    assert!(slot.claim(next, 20).is_err());
    assert!(slot.get(other).is_err());
    assert!(slot.take(next).is_err());
    assert_eq!(slot.take(first)?, 10);
    assert!(slot.claim(first, 10).is_err());
    slot.claim(next, 20)?;
    assert!(slot.get(first).is_err());
    assert_eq!(slot.take(next)?, 20);
    Ok(())
}

#[test]
fn pp4_terminal_cut_does_not_include_the_last_delivered_id() -> Result<()> {
    // 14 prompt rows + one anchor and two emitted IDs. Only 16 positions
    // have KV. A third accepted row would cross a page boundary.
    let page = Cursor {
        base: 16,
        logical: 2,
    };
    let input = page.committed(0, 0, 14, &[7, 8, 9], 256)?;
    assert_eq!(input.seq_lens, [16]);
    assert_eq!(input.block_table, [0]);
    assert_eq!(input.slot_mapping, [15]);
    assert_eq!(input.state_slots, [2]);
    assert_eq!(input.mtp_seq_slots, [0]);
    assert_eq!(input.token_ids, [8]);
    assert!(
        Cursor {
            base: 17,
            logical: 3
        }
        .committed(0, 0, 14, &[7, 8, 9], 256)
        .is_err()
    );
    Ok(())
}

#[test]
fn pp4_terminal_sampling_uses_committed_ids_without_the_eos() -> Result<()> {
    let mut out = Vec::new();
    for ids in [&[17u32][..], &[23, 391, 248046][..]] {
        deliver(
            &mut |n, cached, t| {
                assert_eq!(cached, 32);
                assert_eq!(n, 39);
                out.extend_from_slice(t);
                Ok(())
            },
            39,
            32,
            ids,
            &[248046, 248044],
        )?;
    }
    assert_eq!(out, [17, 23, 391]);
    Ok(())
}

#[test]
fn pp4_sampled_counter_includes_prefill_anchor_only_once() -> Result<()> {
    use crate::engine::sampler::pp4::Draw;
    let params = crate::SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: 417,
        ..Default::default()
    };
    let draw = Draw::new(&params, 39)?;
    assert_eq!(draw.seed(39)?, 417 ^ 0x9e3779b97f4a7c15u64);
    assert_eq!(draw.seed(42)?, 417 ^ 0x9e3779b97f4a7c15u64.wrapping_mul(4));
    assert!(draw.seed(38).is_err());
    assert!(
        Draw::new(
            &crate::SamplingParams {
                top_p: 0.0,
                ..params
            },
            39
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn pp4_last_sample_has_native_one_row_shape() -> Result<()> {
    let key = Key {
        slot: 1,
        generation: 7,
    };
    let page = Cursor {
        base: 16,
        logical: 12,
    };
    let last = page.last_sample(key, 4, 391, 32)?;
    assert!(last.is_pure_decode);
    assert_eq!(last.token_ids, [391]);
    assert_eq!(last.seq_lens, [17]);
    assert_eq!(last.slot_mapping, [80]);
    assert_eq!(last.block_table, [4, 5]);
    assert_eq!(last.state_slots, [12]);
    assert_eq!(last.mtp_seq_slots, [1]);
    assert!(last.reset_state_slots.is_empty());
    assert!(
        page.last_sample(
            Key {
                slot: 0,
                generation: 7
            },
            4,
            391,
            32
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn pp4_cache_turn_branch_cancel_and_mixed_generation() -> Result<()> {
    use prefix::{Catalog, Stamp, spans};
    let mut ids: Vec<_> = (0..57_078u32).collect();
    let mut book = Catalog::default();
    let a = Stamp {
        generation: 1,
        rows: 57008,
    };
    let b = Stamp {
        generation: 1,
        rows: 57078,
    };
    assert!(book.hit(&ids).is_none());
    book.publish(
        &ids,
        &[760],
        [vec![a, b], vec![a, b], vec![a, b], vec![a, b]],
    )?;
    ids.extend(0..658);
    assert_eq!(book.hit(&ids), Some(b));
    assert_eq!(
        spans(57078, ids.len(), true)
            .iter()
            .map(|r| r.len())
            .sum::<usize>(),
        658
    );
    ids[57075] = 803;
    assert_eq!(book.hit(&ids), Some(a));
    ids[4] = 369;
    assert!(book.hit(&ids).is_none());
    let stale = Stamp { generation: 2, ..b };
    ids.truncate(57078);
    assert!(
        book.publish(&ids, &[760], [vec![b], vec![b], vec![stale], vec![b]])
            .is_err()
    );
    book.clear();
    assert!(book.hit(&ids).is_none());
    assert!(spans(0, 57078, true).iter().any(|r| r.end == 57008));
    assert_eq!(spans(0, 4239, false), [0..4096, 4096..4239]);
    for n in [1, 15, 16, 17, 4095, 4096, 4097, 57078, 60064, 262144] {
        let ranges = spans(0, n, true);
        assert!(ranges.iter().all(|r| (1..=4096).contains(&r.len())));
        assert!(ranges.into_iter().flatten().eq(0..n));
    }
    Ok(())
}

#[test]
fn pp4_stop_inside_verify_hides_checkpoint_after_the_stop() -> Result<()> {
    use prefix::{Catalog, Stamp};
    let mut book = Catalog::default();
    let prompt = [248045, 74455, 198, 248068, 248069];
    let points = vec![
        Stamp {
            generation: 1,
            rows: 5,
        },
        Stamp {
            generation: 1,
            rows: 8,
        },
    ];
    book.publish(
        &prompt,
        &[18, 24, 16, 248046],
        std::array::from_fn(|_| points.clone()),
    )?;
    let mut next = prompt.to_vec();
    next.extend([18, 24, 16, 248046]);
    assert_eq!(book.hit(&next), Some(points[1]));
    // The decoded stop "91" ended after the third digit, before EOS.
    book.restrict(prompt.len() + 3 - 1);
    assert_eq!(book.hit(&next), Some(points[0]));
    Ok(())
}

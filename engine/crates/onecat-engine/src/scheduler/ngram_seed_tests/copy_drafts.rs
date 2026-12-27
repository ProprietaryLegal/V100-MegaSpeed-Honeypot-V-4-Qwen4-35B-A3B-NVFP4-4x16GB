// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use anyhow::{Context, Result};

#[test]
fn copy_drafts_rejection_and_reuse_keep_only_verified_tokens() -> Result<()> {
    let tok = ngram_test_tokenizer();
    for enabled in [false, true] {
        let mut sched = ContinuousScheduler::new(
            PagedKvPool::new(256, 16, true),
            16,
            1,
            512,
            4096,
            true,
            7,
            1,
            vec![EOS_TOK],
        )
        .with_spec_dynamic(false)
        .with_copy_drafts(enabled);
        for id in 1..=2 {
            let mut prompt = if id == 1 {
                (10..=22).collect::<Vec<_>>()
            } else {
                vec![66; 13]
            };
            prompt.extend([80, 81, 82, 10, 11, 12, 13, 14]);
            let (req, _rx) = make_req(id, prompt, 40);
            let cancel = req.cancel.clone();
            sched.enqueue(req);
            let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
                panic!("prefill")
            };
            sched.commit_step(&step, &[15], &tok);
            let Some(ScheduledWork::MtpRound(mut s)) = sched.schedule_next() else {
                panic!("first round")
            };
            assert_eq!(s.round.mtp_steps, 7);
            // The worker takes ownership at dispatch. No extra copies left at commit.
            let copies = std::mem::take(&mut s.round.copy_drafts);
            if enabled && id == 1 {
                assert_eq!(
                    copies,
                    [onecat_models::CopyDraft {
                        row: 0,
                        ids: (16..=22).collect()
                    }]
                );
            } else {
                assert!(copies.is_empty());
            }
            let drafts = [16, 17, 18, 19, 20, 21, 22];
            let target = [16, 17, 99, 88, 87, 86, 85, 84];
            let (stats, sync) = sched.commit_mtp_round(&s, &drafts, &target, None, &tok);
            assert_eq!(stats.mtp_draft_accepted, 2);
            assert_eq!(
                sync.context("missing sync after rejection")?.accept_indices,
                [2]
            );
            assert_eq!(sched.running[0].generated_tokens, [15, 16, 17, 99]);
            let Some(ScheduledWork::MtpRound(second)) = sched.schedule_next() else {
                panic!("resume")
            };
            assert_eq!(second.round.last_accepted_tokens, [99]);
            assert!(second.round.copy_drafts.is_empty());
            sched.commit_mtp_round(&second, &drafts, &target, None, &tok);
            cancel.cancel();
            sched.evict_cancelled();
            assert!(sched.running.is_empty());
        }
    }
    Ok(())
}

#[test]
fn copy_drafts_mixed_fast_commit_uses_confirmed_prefix_and_replacement() -> Result<()> {
    let mut sched = ContinuousScheduler::new(
        // Two committed slots plus eight candidate states per row.
        PagedKvPool::new(256, 16, true),
        2 + 2 * 8,
        2,
        512,
        4096,
        true,
        7,
        2,
        vec![EOS_TOK],
    )
    .with_spec_dynamic(false)
    .with_copy_drafts(true);
    let mut receivers = Vec::new();
    for id in 1..=2 {
        let mut prompt = if id == 2 {
            (10..=22).collect::<Vec<_>>()
        } else {
            vec![78; 13]
        };
        prompt.extend([80, 81, 82, 10, 11, 12, 13, 14]);
        let (req, rx) = make_req(id, prompt, 64);
        sched.enqueue(req);
        receivers.push(rx);
    }
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("prefill")
    };
    assert_eq!(step.seqs.len(), 2);
    sched.commit_step_fast(&step, &[15, 15]);
    let Some(ScheduledWork::MtpRound(mut s)) = sched.schedule_next() else {
        panic!("round")
    };
    let copies = std::mem::take(&mut s.round.copy_drafts);
    let i = s
        .seq_ids
        .iter()
        .position(|&id| id == 2)
        .context("missing second request")?;
    assert_eq!(
        copies,
        [onecat_models::CopyDraft {
            row: i,
            ids: (16..=22).collect()
        }]
    );
    let mut drafts = vec![55; 14];
    drafts[i * 7..(i + 1) * 7].copy_from_slice(&copies[0].ids);
    let mut verified = vec![33; 16];
    verified[i * 8..i * 8 + 3].copy_from_slice(&[16, 17, 99]);
    let mut counts = [1, 1];
    counts[i] = 3;
    let (_, sync, _) = sched.commit_mtp_round_fast_with_counts(
        &s,
        &drafts,
        &verified,
        Some(&counts),
        None,
        Some(2),
    );
    let sync = sync.context("missing two-row sync")?;
    assert_eq!(sync.accept_indices[i], 2);
    assert_eq!(&sync.sync_tokens[i * 8..i * 8 + 3], &[16, 17, 99]);
    let Some(ScheduledWork::MtpRound(s)) = sched.schedule_next() else {
        panic!("after refusal")
    };
    assert!(s.round.copy_drafts.is_empty());
    let copied = sched
        .running
        .iter()
        .find(|s| s.req.id == 2)
        .context("dropped copied request")?;
    assert_eq!(copied.generated_tokens, [15, 16, 17, 99]);
    assert_eq!(
        copied
            .chat_copy
            .as_ref()
            .context("missing chat index")?
            .mixed,
        1
    );
    Ok(())
}

#[test]
fn carried_copy_across_a_page_keeps_exactly_the_selected_prefix() -> Result<()> {
    // 71 prompt tokens, then eight inputs, so the wide panel starts at page offset 15.
    for chats in [1, 2] {
        for stop in [false, true] {
            for j in 0..=15 {
                let mut sched = ContinuousScheduler::new(
                    PagedKvPool::new(256, 16, true),
                    40,
                    4,
                    512,
                    4096,
                    true,
                    7,
                    4,
                    vec![EOS_TOK],
                )
                .with_spec_dynamic(false)
                .with_copy_drafts(true)
                .with_copy_wide(true);
                let mut handles = Vec::new();
                for id in 1..=chats {
                    let mut prompt: Vec<_> = (1..=64).collect();
                    prompt.extend([80, 81, 1, 2, 3, 4, 5]);
                    let (req, rx) = make_req(id, prompt, 64);
                    handles.push((req.cancel.clone(), rx));
                    sched.enqueue(req);
                }
                let Some(ScheduledWork::Standard(pre)) = sched.schedule_next() else {
                    panic!("prefill")
                };
                let b = chats as usize;
                sched.commit_step_fast(&pre, &vec![6; b]);
                let Some(ScheduledWork::MtpRound(mut short)) = sched.schedule_next() else {
                    panic!("first panel")
                };
                assert_eq!(short.round.mtp_steps, 7);
                assert_eq!(std::mem::take(&mut short.round.copy_drafts).len(), b);
                let draft: Vec<_> = (7..=13).collect();
                let target: Vec<_> = (7..=14).collect();
                sched.commit_mtp_round_fast(&short, &draft.repeat(b), &target.repeat(b), Some(b));
                let Some(ScheduledWork::MtpRound(mut next)) = sched.schedule_next() else {
                    panic!("continuation")
                };
                if b > 1 {
                    assert_eq!(next.round.mtp_steps, 7);
                    break;
                }
                assert_eq!(next.round.mtp_steps, 15);
                assert_eq!(next.round.max_kv_len, 95);
                let submitted = std::mem::take(&mut next.round.copy_drafts);
                assert_eq!(submitted[0].ids, (15..=29).collect::<Vec<_>>());
                let mut verified: Vec<_> = (15..=30).collect();
                verified[j] = if stop { EOS_TOK } else { 100 };
                let (stats, sync, _) =
                    sched.commit_mtp_round_fast(&next, &submitted[0].ids, &verified, Some(1));
                assert_eq!(stats.mtp_draft_accepted, j);
                assert_eq!(stats.mtp_accepted_tokens, j + 1);
                if stop {
                    assert!(sync.is_none());
                } else {
                    let sync = sync.context("no sync for the live row")?;
                    assert_eq!(sync.accept_indices, [j as i32]);
                    assert_eq!(sync.mtp_steps, 15);
                    assert_eq!(&sync.sync_tokens[..=j], &verified[..=j]);
                    let seq = &sched.running[0];
                    assert_eq!(seq.gdn_slot, next.round.out_state_slots[j]);
                    assert_eq!(seq.kv_len, 80 + j);
                    assert_eq!(&seq.generated_tokens[9..], &verified[..=j]);
                    assert_eq!(
                        sched.kv_pool.block_table(1).context("missing pages")?.len(),
                        (80 + j).div_ceil(16)
                    );
                    handles[0].0.cancel();
                    sched.evict_cancelled();
                }
                assert!(sched.running.is_empty());
                assert_eq!(sched.free_gdn_slots.len(), 40);
                assert_eq!(sched.free_mtp_slots.len(), 4);
            }
        }
    }
    Ok(())
}

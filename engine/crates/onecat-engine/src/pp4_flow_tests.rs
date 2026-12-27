// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn pp4_pipeline_takes_chunks_plus_three_equal_intervals() -> Result<()> {
    for count in [1, 2, 5, 15, 64] {
        let mut flow = Flow::new(4, count)?;
        let mut peak = 0;
        for time in 0..count + 3 {
            let mut batch = Vec::new();
            while let Some(id) = flow.dispatch() {
                assert_eq!(id.chunk + id.stage, time);
                batch.push(id);
            }
            peak = peak.max(batch.len());
            assert!(!batch.is_empty());
            assert!(flow.dispatch().is_none());
            for id in batch.into_iter().rev() {
                flow.complete(id)?;
            }
        }
        assert!(!flow.busy());
        assert!(flow.finished());
        assert_eq!(peak, count.min(4));
        assert_eq!(flow.high_water, [count.min(2); 3]);
    }
    Ok(())
}

#[test]
fn pp4_a_packet_held_by_the_receiver_counts_towards_two() -> Result<()> {
    let mut flow = Flow::new(4, 5)?;
    let first = flow.dispatch().context("no first chunk")?;
    assert!(flow.complete(Id { stage: 0, chunk: 1 }).is_err());
    flow.complete(first)?;
    assert!(flow.complete(first).is_err());
    let slow = flow.dispatch().context("missing receiver")?;
    assert_eq!(slow, Id { stage: 1, chunk: 0 });
    let second = flow.dispatch().context("missing second buffer")?;
    assert_eq!(second, Id { stage: 0, chunk: 1 });
    flow.complete(second)?;
    assert!(flow.dispatch().is_none(), "a third packet would be live");
    flow.complete(slow)?;
    assert_eq!(flow.dispatch(), Some(Id { stage: 2, chunk: 0 }));
    assert_eq!(flow.dispatch(), Some(Id { stage: 1, chunk: 1 }));
    assert_eq!(flow.dispatch(), Some(Id { stage: 0, chunk: 2 }));
    flow.cancel();
    for id in [
        Id { stage: 1, chunk: 1 },
        Id { stage: 0, chunk: 2 },
        Id { stage: 2, chunk: 0 },
    ] {
        assert!(flow.busy());
        flow.complete(id)?;
        assert!(flow.dispatch().is_none());
    }
    assert!(!flow.busy());
    assert!(!flow.finished());
    Ok(())
}

#[test]
fn pp4_waits_exclude_dispatch_and_copy_time() -> Result<()> {
    let us = Duration::from_micros;
    // Ready at 10. Input at 15. Space at 19. Worker starts at 22.
    let w = Wait::split(us(10), us(15), us(19), us(22))?;
    assert_eq!((w.input, w.space, w.dispatch), (us(5), us(4), us(3)));
    let w = Wait::split(us(10), us(19), us(15), us(22))?;
    assert_eq!((w.input, w.space, w.dispatch), (us(9), us(0), us(3)));
    let w = Wait::split(us(10), us(5), us(8), us(15))?;
    assert_eq!((w.input, w.space, w.dispatch), (us(0), us(0), us(5)));
    assert!(Wait::split(us(10), us(15), us(19), us(18)).is_err());
    Ok(())
}

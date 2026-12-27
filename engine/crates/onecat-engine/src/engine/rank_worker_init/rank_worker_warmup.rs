// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Rank-lockstep collective warmup before CUDA Graph capture, and one captured phase.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use onecat_models::ModelRunner;
use onecat_ops::{GraphCache, OnecatStream, stream_sync};

use super::RankCtx;

pub(super) fn warmup(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    stream: OnecatStream,
) -> Result<()> {
    // Eagerly initialize rank-lockstep P2P collective pools before concurrent Mini-PD lanes.
    // Wake reuses RankCtx. Join after the previous generation, clear its abort, then join again
    // before any rank starts the new warmup generation.
    ctx.graph_barrier.wait();
    ctx.graph_abort.store(false, Ordering::Release);
    ctx.graph_barrier.wait();
    let warmup_res = runner.warmup_comm_lockstep(
        &ctx.sess,
        ctx.comm.as_ref(),
        stream,
        &ctx.graph_barrier,
        &ctx.graph_abort,
    );
    if warmup_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();
    if ctx.graph_abort.load(Ordering::Acquire) {
        return match warmup_res {
            Err(e) => Err(e),
            Ok(()) => Err(anyhow::anyhow!("peer rank failed during collective warmup")),
        };
    }
    warmup_res?;
    let sync_res = stream_sync(stream);
    if sync_res.is_err() {
        ctx.graph_abort.store(true, Ordering::Release);
    }
    ctx.graph_barrier.wait();
    if ctx.graph_abort.load(Ordering::Acquire) {
        return match sync_res {
            Err(e) => Err(e.into()),
            Ok(()) => Err(anyhow::anyhow!(
                "peer rank failed during post-warmup stream sync"
            )),
        };
    }
    sync_res?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_mtp_phase(
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    graph_barrier: &Barrier,
    abort: &AtomicBool,
    graph_key: u64,
    timed: bool,
    stream: OnecatStream,
    prep: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
    fwd: impl FnOnce(&mut dyn ModelRunner) -> Result<()>,
) -> Result<()> {
    let prep_res = if !abort.load(Ordering::Acquire) {
        let res = prep(runner);
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        Ok(())
    };
    graph_barrier.wait();

    let cap_res = if !abort.load(Ordering::Acquire) {
        let res = (|| -> Result<()> {
            graph_cache.begin_capture(stream)?;
            let f = fwd(runner);
            let e = if timed {
                graph_cache.end_capture_timed(graph_key, stream)
            } else {
                graph_cache.end_capture(graph_key, stream)
            };
            f?;
            e?;
            Ok(())
        })();
        if res.is_err() {
            abort.store(true, Ordering::Release);
        }
        res
    } else {
        prep_res
    };
    graph_barrier.wait();
    cap_res
}

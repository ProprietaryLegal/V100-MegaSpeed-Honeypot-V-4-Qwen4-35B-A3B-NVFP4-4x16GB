// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Opt-in TP4 recorder for the S6 calibration run. No changes to the samples,
//! scheduler, or device allocation. One complete JSON line per sampled round.
use super::{
    rank_worker_init::{ActiveRankState, RankCtx},
    types::MtpRoundDispatch,
};
use anyhow::{Context, Result, ensure};
use onecat_models::{ScoreProbe, ScoreProbeRequest};
use onecat_ops::{DeviceMutPtr, OnecatStream, comm, stream_sync};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Write};

#[derive(Serialize, Deserialize)]
pub struct Target {
    pub ids: Vec<i32>,
    pub scores: Vec<f32>,
    pub probs: Vec<f32>,
    pub draw: i32,
}

#[derive(Serialize, Deserialize)]
pub struct Block {
    pub anchor: i32,
    /// IDs in selector order [step,column].
    pub ids: Vec<i32>,
    /// Logits in [step,predecessor,column] order.
    pub scores: Vec<f32>,
    pub draft: Vec<i32>,
}

#[derive(Serialize, Deserialize)]
pub struct Round {
    pub version: u32,
    pub coupled: bool,
    pub base: i32,
    pub seed: u64,
    pub row_seed: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    /// Through the mismatch or bonus, inclusive. All later logits are invalid.
    pub targets: Vec<Target>,
    /// The live start, then every additional possible start inside this round.
    pub blocks: Vec<Block>,
}

pub(super) struct Recorder(File);
impl Recorder {
    pub(super) fn open(ctx: &RankCtx) -> Result<Option<Self>> {
        if !ctx.plan.q4_sampling.record_scores {
            return Ok(None);
        }
        ensure!(
            ctx.world_size == 4 && ctx.plan.mtp_steps == 7 && !ctx.plan.spec_dynamic,
            "ONECAT_Q4_RECORD_SCORES needs fixed seven-wide DFlash2 on TP4"
        );
        if ctx.rank != 0 {
            return Ok(None);
        }
        let path = format!("q4-scores-{}.jsonl", std::process::id());
        let file = File::create_new(&path).with_context(|| format!("cannot create {path}"))?;
        tracing::info!("ONECAT_Q4_RECORD_SCORES=1 DFlash2 recording sampled rounds to {path}");
        Ok(Some(Self(file)))
    }
}

pub(super) fn capture(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    dispatch: &MtpRoundDispatch,
    drafts: &[i32],
    counts: &[i32],
    stream: OnecatStream,
) -> Result<()> {
    let round = &dispatch.round;
    ensure!(
        round.num_seqs == 1
            && round.mtp_steps == 7
            && dispatch.sampling.len() == 1
            && round.draft_sampling.len() == 1
            && st.runner.lm_head_is_sharded(),
        "score recording needs a single sharded DFlash2 row"
    );
    let sp = &dispatch.sampling[0];
    ensure!(
        sp.temperature == 1.0 && sp.top_k == 20 && sp.top_p == 0.95 && sp.min_p == 0.0,
        "score recording needs generation_config T=1 k=20 p=0.95 min_p=0"
    );
    // Only rank zero has the match count. Reuse the finished penalty
    // scratch so all ranks issue the same sequence of draft collectives.
    let tmp = &st.sampler_bufs.d_draft_tokens;
    if ctx.rank == 0 {
        ensure!(counts.len() == 1, "missing acceptance count");
        tmp.copy_from_host_slice(counts, stream)?;
    }
    comm::broadcast(
        ctx.comm.as_ref().context("missing TP group")?,
        DeviceMutPtr::from_buf(tmp),
        4,
        0,
        stream,
    )?;
    let mut count = [0_i32];
    tmp.copy_to_host_slice(&mut count, stream)?;
    stream_sync(stream)?;
    ensure!(
        (1..=8).contains(&count[0]),
        "invalid acceptance count {}",
        count[0]
    );
    let n = count[0] as usize;
    let probes = st.runner.score_probes(ScoreProbeRequest {
        graphs: &st.graph_cache,
        round,
        drafts,
        accepted: n - 1,
        stream,
    })?;
    if ctx.rank != 0 {
        return Ok(());
    }
    ensure!(
        probes.len() == n && probes[0].draft == drafts,
        "selector snapshot differs from verified draft"
    );
    let blocks = probes
        .into_iter()
        .map(
            |ScoreProbe {
                 anchor,
                 ids,
                 scores,
                 draft,
             }| {
                ensure!(
                    scores.iter().all(|v| v.is_finite()),
                    "nonfinite DFlash2 score"
                );
                Ok(Block {
                    anchor,
                    ids,
                    scores,
                    draft,
                })
            },
        )
        .collect::<Result<Vec<_>>>()?;
    let targets = st.sampler_bufs.record_targets(sp, n, stream)?;
    let mut line = serde_json::to_vec(&Round {
        version: 1,
        coupled: ctx.plan.q4_sampling.coupled,
        base: round.base_kv_lens[0],
        seed: sp.seed,
        row_seed: round.draft_sampling[0].seed,
        temperature: sp.temperature,
        top_k: sp.top_k,
        top_p: sp.top_p,
        min_p: sp.min_p,
        targets,
        blocks,
    })?;
    line.push(b'\n');
    st.trace
        .as_mut()
        .context("missing rank-zero recorder")?
        .0
        .write_all(&line)?;
    Ok(())
}

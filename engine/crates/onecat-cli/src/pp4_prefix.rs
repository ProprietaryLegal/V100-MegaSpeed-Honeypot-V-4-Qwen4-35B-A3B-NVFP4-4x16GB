// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Same committed pages and recurrent state on cold and warm paths.
//! The time measurement excludes diagnostics and includes host checkpointing.
use anyhow::{Context, Result, ensure};
use onecat_engine::{
    SamplingParams,
    pp4_rounds::{self, Answer, ChunkState, LocalEngine},
};
use std::{
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

fn equal(a: &(Answer, ChunkState), b: &(Answer, ChunkState)) -> Result<()> {
    ensure!(
        a.0.prompt_ids == b.0.prompt_ids && a.0.ids == b.0.ids && a.0.stop == b.0.stop,
        "PP4 prefix delivered IDs differ"
    );
    ensure!(
        !a.0.rounds.is_empty() && a.0.rounds == b.0.rounds,
        "PP4 prefix drafts or verify differ"
    );
    ensure!(
        a.1.history.iter().map(Vec::len).sum::<usize>() == 64546832 && !a.1.kv.is_empty(),
        "INCONCLUSIVE: missing PP4 state"
    );
    ensure!(a.1 == b.1, "PP4 prefix committed history or KV differs");
    Ok(())
}

pub(super) fn run(root: &Path, prompts: &[String], limit: usize, check: bool) -> Result<()> {
    ensure!(
        limit == 16
            && pp4_rounds::check_prompt_lengths(root, prompts, limit)? == [60064, 60722, 60064],
        "PP4 prefix needs 60064, 60722, 60064 rows, limit 16"
    );
    let [first, turn, branch] = prompts else {
        anyhow::bail!("INCONCLUSIVE: missing prompt")
    };
    ensure!(
        first != branch && turn.starts_with(first),
        "wrong PP4 fork or extension"
    );
    if check {
        println!("INPUTS PP4 PREFIX turn=658 fork=60064 (CPU only)");
        return Ok(());
    }
    let mut engine = LocalEngine::open(root, 262144)?;
    let cold = engine.observe_rounds(first, limit)?;
    let repeat = engine.observe_rounds(first, limit)?;
    ensure!(
        cold.0.cached_tokens == 0 && repeat.0.cached_tokens == 60000,
        "PP4 repeat missed 60000"
    );
    equal(&cold, &repeat)?;
    drop((cold, repeat));
    // One emitted ID has no KV. Leave exactly 60064 resident positions.
    let cancel = AtomicBool::new(false);
    let seed = engine.generate(first, 1, &cancel)?;
    ensure!(
        seed.cached_tokens == 60000,
        "PP4 repeat missed shared prefix"
    );
    let mut first_token = None;
    let started = Instant::now();
    let answer = engine.generate_with(
        turn,
        &SamplingParams {
            max_tokens: 1,
            ..Default::default()
        },
        &cancel,
        &mut |rows, cached, ids| {
            ensure!(
                rows == 60722 && cached == 60064 && ids.len() == 1,
                "PP4 continuation counts"
            );
            first_token = Some(started.elapsed());
            Ok(())
        },
    )?;
    let elapsed = started.elapsed();
    let first_ms = first_token
        .context("INCONCLUSIVE: missing first token")?
        .as_secs_f64()
        * 1000.;
    ensure!(
        answer.cached_tokens == 60064 && answer.prompt_tokens == 60722,
        "PP4 reread the previous turn"
    );
    println!(
        "PP4_TURN MEASURED rows=60722 cached=60064 evaluated=658 first_ms={first_ms:.3} complete_ms={:.3}",
        elapsed.as_secs_f64() * 1000.
    );
    let warm = engine.observe_rounds(branch, limit)?;
    ensure!(warm.0.cached_tokens == 60000, "PP4 fork missed 60000");
    engine.cancel_during_verify(branch)?;
    let again = engine.observe_rounds(branch, limit)?;
    ensure!(
        again.0.cached_tokens == 0,
        "PP4 canceled branch published state"
    );
    equal(&warm, &again)?;
    println!(
        "PP4_REUSE repeat=60000 fork=60000 cancel=cold drafts=equal verify=equal delivered_ids=equal committed_state=equal"
    );
    ensure!(
        elapsed < Duration::from_millis(600),
        "PP4 658-row turn took at least 600 ms"
    );
    println!("PASS PP4 PREFIX turn=658 repeat=equal fork=equal cancel=clean");
    Ok(())
}

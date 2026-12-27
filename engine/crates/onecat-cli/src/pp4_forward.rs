// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use anyhow::{Result, ensure};
use onecat_engine::pp4::{self, Mode};
use std::path::PathBuf;

#[path = "pp4_chunks.rs"]
mod chunks;
#[path = "pp4_judge.rs"]
mod judge;
#[path = "pp4_prefix.rs"]
mod prefix;

#[derive(Debug, clap::Args)]
pub(crate) struct Args {
    #[arg(long)]
    tp: usize,
    #[arg(long)]
    pp: usize,
    #[arg(long)]
    pack_dir: PathBuf,
    /// Raw prompt, including any chat control tokens. Repeat for independent requests.
    #[arg(long, required = true)]
    prompt: Vec<String>,
    #[arg(long, default_value_t = 24)]
    max_new_tokens: usize,
    /// Run seven-guess greedy rounds. Proof modes also test cancellation and slot reuse.
    #[arg(long)]
    rounds: bool,
    /// Compare prompt state at each chunk boundary and answer rounds against TP1.
    #[arg(long, conflicts_with = "rounds")]
    chunks: bool,
    /// Compare a fork with a cold run and measure the next turn.
    #[arg(long, conflicts_with_all = ["rounds","chunks","record_tp1","check_tp1"])]
    prefix: bool,
    /// Observe the unsplit TP1 pack on a single 32 GB card.
    #[arg(long, group = "proof")]
    record_tp1: Option<PathBuf>,
    /// Compare every PP4 cut, hidden row, logit and greedy ID, or every round with --rounds.
    #[arg(long, group = "proof")]
    check_tp1: Option<PathBuf>,
    /// Validate all stage headers and tokenize the prompts without opening a device.
    #[arg(long, group = "proof")]
    check_inputs: bool,
}

pub(crate) fn run(args: Args) -> Result<()> {
    ensure!(
        args.tp == 1 && args.pp == 4,
        "pp4-forward requires --tp 1 --pp 4"
    );
    let mode = if let Some(path) = args.record_tp1 {
        Mode::RecordTp1(path)
    } else if let Some(path) = args.check_tp1 {
        Mode::CheckTp1(path)
    } else if args.check_inputs {
        Mode::CheckInputs
    } else {
        Mode::Greedy
    };
    if args.prefix {
        return prefix::run(
            &args.pack_dir,
            &args.prompt,
            args.max_new_tokens,
            args.check_inputs,
        );
    }
    if args.chunks {
        return chunks::run(&args.pack_dir, &args.prompt, args.max_new_tokens, mode);
    }
    if args.rounds {
        return judge::run(&args.pack_dir, &args.prompt, args.max_new_tokens, mode);
    }
    pp4::run(&args.pack_dir, &args.prompt, args.max_new_tokens, mode)
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One TP1 shard per local Qwen4 stage. Preserve the global layer numbers.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_plan::qwen4_pp::{CUTS, stage_dir};
use serde_json::{Value, json};
use tracing::info;

use super::pack_qwen4_moe::{Qwen4MoeSourceFmt, detect_moe_source_fmt};
use super::{Qwen4Spec, emit_replicated_phase, parse_qwen4_spec, req_u};
use crate::auto_pack::{HfPackOptions, PackSummary};
use crate::pack_qwen4_aux::pack_ple_ngram_bin;
use crate::pack_qwen4_layers::emit_sharded_phase;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

pub(crate) fn pack(model: &Path, out: &Path, opts: &HfPackOptions) -> Result<PackSummary> {
    ensure!(
        opts.pp_size == 4 && opts.tp_size == 1,
        "Qwen4 layer splitting requires --tp 1 --pp 4"
    );
    ensure!(
        opts.pp_stage == 0 && opts.layer_split.is_none(),
        "local Qwen4 PP4 writes all four stages together, omit --pp-stage and --layer-split"
    );
    ensure!(
        !opts.prepack_qpn2
            && !opts.shard_embed_tokens
            && opts.dspark_dir.is_none()
            && opts.embed_from.is_none(),
        "Qwen4 PP4 does not accept --qpn2, --shard-embed, --dspark-dir or --embed-from"
    );
    let draft = opts
        .dflash2_dir
        .as_deref()
        .context("Qwen4 PP4 needs --dflash2-dir")?;
    let store = RawSafetensorsStore::open(model)?;
    let spec = parse_qwen4_spec(model, &store, 1)?;
    ensure!(
        spec.arch == "Qwen4MoeForConditionalGeneration"
            && spec.num_layers == CUTS[4]
            && spec.hidden_size == 2048
            && spec.hc_count == 4
            && spec.hc_lowrank == 256
            && spec.num_experts == 256
            && spec.moe_inter == 512
            && spec.ple_layer_idx == Some(1)
            && !spec.tie_word_embeddings
            && spec.num_kv_heads == 2
            && spec.head_dim == 256,
        "local PP4 needs Qwen4-35B-A3B with four residuals, PLE on layer 1 and a separate head"
    );
    for (i, kind) in spec.layer_types.iter().enumerate() {
        let expected = if i % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        };
        let mlp = format!("{}.layers.{i}.mlp", spec.prefix);
        ensure!(
            kind == expected
                && matches!(
                    detect_moe_source_fmt(&store, &mlp),
                    Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt | Qwen4MoeSourceFmt::PerExpertNvfp4Ct
                ),
            "Qwen4 PP4 expects {expected} and NVFP4 experts in layer {i}"
        );
    }
    let cfg_path = draft.join("config.json");
    let cfg: Value = serde_json::from_slice(
        &fs::read(&cfg_path)
            .with_context(|| format!("reading DFlash2 config {}", cfg_path.display()))?,
    )?;
    ensure!(
        req_u(&cfg, "num_hidden_layers")? == 5
            && req_u(&cfg, "hidden_size")? == 2048
            && req_u(&cfg, "num_key_value_heads")? == 2
            && req_u(&cfg, "head_dim")? == 128
            && cfg["is_causal"] == true
            && cfg["dflash_config"]["target_layer_ids"] == json!([19, 23, 27, 31, 35]),
        "Qwen4 PP4 needs the causal five-layer DFlash2 drafter with taps 19,23,27,31,35"
    );
    let df = (RawSafetensorsStore::open(draft)?, cfg);
    write_stages(model, out, &store, &spec, &df)
}

pub(super) fn write_stages(
    model: &Path,
    out: &Path,
    store: &RawSafetensorsStore,
    spec: &Qwen4Spec,
    draft: &(RawSafetensorsStore, Value),
) -> Result<PackSummary> {
    let start = Instant::now();
    fs::create_dir_all(out)?;
    ensure!(
        fs::read_dir(out)?.next().transpose()?.is_none(),
        "use a fresh output directory for the four Qwen4 stages: {}",
        out.display()
    );
    let pli = spec.ple_layer_idx.context("Qwen4 PP4 needs PLE")?;
    let ple = pack_ple_ngram_bin(store, &spec.prefix, pli, out, false)?;
    copy_support_files_with_compat(model, out)?;
    let mut total_disk_bytes = 0;
    let mut arenas = [0; 4];
    let mut replicated_bytes = 0;
    // Publish the root shard last so partial sets cannot look like a pack.
    for stage in [1, 2, 3, 0] {
        let dir = stage_dir(out, stage);
        let layers = CUTS[stage]..CUTS[stage + 1];
        let df = (stage == 3).then_some(draft);
        let mut writer = StreamingOnecwWriter::create(
            dir.join("rank0.1cw"),
            0,
            1,
            1,
            4,
            stage as u32,
            Some(layers.start),
            Some(layers.end),
            &spec.arch,
            false,
        )?;
        let writers = std::slice::from_mut(&mut writer);
        emit_replicated_phase(
            writers,
            store,
            spec,
            (stage == 0).then_some(&ple),
            df,
            None,
            out,
            false,
            layers.clone(),
        )?;
        writers[0].finish_replicated_phase()?;
        emit_sharded_phase(writers, store, spec, df, None, 1, layers.clone())?;
        let stats = writer.finish()?;
        info!(
            stage,
            ?layers,
            bytes = stats.arena_bytes,
            "packed Qwen4 PP4 stage"
        );
        total_disk_bytes += stats.file_bytes;
        arenas[stage] = stats.arena_bytes;
        replicated_bytes = replicated_bytes.max(stats.replicated_bytes);
    }
    let elapsed_s = start.elapsed().as_secs_f64();
    let meta = json!({
        "source_model": model.display().to_string(),
        "source_format": "safetensors",
        "model_arch": spec.arch,
        "tp_size": 1,
        "pp_size": 4,
        "pp_cuts": CUTS,
        "stage_arena_bytes": arenas,
        "dedup_replicated": false,
        "shard_embed_tokens": false,
        "has_ple": true,
        "has_dflash2": true,
        "has_mtp": false,
        "has_vision": false,
        "total_disk_bytes": total_disk_bytes,
        "elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
    });
    fs::write(
        out.join("pack_meta.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;
    Ok(PackSummary {
        out_dir: out.to_path_buf(),
        model_arch: spec.arch.clone(),
        tp_size: 1,
        pp_size: 4,
        total_disk_bytes,
        arena_bytes: arenas.into_iter().max().context("missing Qwen4 stages")?,
        replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2: true,
    })
}

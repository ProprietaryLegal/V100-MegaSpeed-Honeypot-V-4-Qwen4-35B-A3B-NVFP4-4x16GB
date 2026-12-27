// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::tests::{TmpGuard, mini_with_draft, write_st};
use super::*;
use crate::{HfPackOptions, OnecwFile, WeightArena, pack_hf_safetensors_with_options};

/// Keep the existing tiny two-layer fixture, alternating the two kinds of
/// layers. Give every layer a distinct, exactly representable router weight.
pub(super) fn write_many_layers(
    dir: &Path,
    layers: usize,
    items: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut tensors = Vec::new();
    for &(name, dtype, ref shape, ref bytes) in items {
        if !name.starts_with("model.layers.") || name.contains(".ple.") {
            tensors.push((name.to_owned(), dtype, shape.clone(), bytes.clone()));
            continue;
        }
        let start = usize::from(name.starts_with("model.layers.1."));
        for i in (start..layers).step_by(2) {
            let name = name.replacen(&format!("layers.{start}."), &format!("layers.{i}."), 1);
            let mut data = bytes.clone();
            if name.ends_with(".mlp.gate.weight") {
                data[..2].copy_from_slice(&(0x3f80u16 + i as u16).to_le_bytes());
            }
            tensors.push((name, dtype, shape.clone(), data));
        }
    }
    let refs: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| (name.as_str(), *dtype, shape.clone(), bytes.clone()))
        .collect();
    write_st(&dir.join("model.safetensors"), &refs);
}

#[test]
fn qwen4_pp4_sections_preserve_global_numbers_and_assign_endpoints() -> Result<()> {
    let tmp = TmpGuard::new("pp4");
    let (model, draft) = mini_with_draft(&tmp, 40);
    let out = tmp.0.join("out");
    let store = RawSafetensorsStore::open(&model)?;
    let spec = parse_qwen4_spec(&model, &store, 1)?;
    let df = (
        RawSafetensorsStore::open(&draft)?,
        serde_json::from_slice(&fs::read(draft.join("config.json"))?)?,
    );
    // Exercise production emission with the small test dimensions, bypassing
    // only the source shape guard checked separately below.
    let summary = pp::write_stages(&model, &out, &store, &spec, &df)?;
    assert_eq!((summary.pp_size, summary.tp_size), (4, 1));
    assert!(summary.has_dflash2 && !summary.has_mtp);
    let mut file_bytes = 0;
    let mut peak = 0;
    for (stage, range) in [0..10, 10..21, 21..32, 32..40].into_iter().enumerate() {
        let dir = if stage == 0 {
            out.clone()
        } else {
            out.join(format!("stage{stage}"))
        };
        WeightArena::validate_pack(&dir, 1, 4, stage)?;
        assert!(WeightArena::validate_pack(&dir, 1, 4, (stage + 1) % 4).is_err());
        let path = dir.join("rank0.1cw");
        let file = OnecwFile::open(&path)?;
        file_bytes += fs::metadata(&path)?.len();
        peak = peak.max(file.manifest().arena_bytes);
        let h = file.header();
        let start = h.manifest_offset as usize;
        let bytes = fs::read(&path)?;
        let meta: Value = serde_json::from_slice(&bytes[start..start + h.manifest_bytes as usize])?;
        assert_eq!(meta["start_layer"], range.start);
        assert_eq!(meta["end_layer"], range.end);
        assert_eq!(meta["pp_stage"], stage);
        assert_eq!(
            file.has_tensor("embed_tokens.weight"),
            stage == 0 || stage == 3
        );
        for name in [
            "lm_head.weight",
            "hyper_connection_mixer.hc_norm.weight",
            "dflash2.config_meta",
            "dflash2.layers.0.mlp.gate_up_proj.weight",
        ] {
            assert_eq!(file.has_tensor(name), stage == 3, "{name} at stage {stage}");
        }
        for name in ["ple_meta.json", "ple_ngram_fp8.bin"] {
            assert_eq!(dir.join(name).is_file(), stage == 0);
        }
        assert_eq!(file.has_tensor("layers.1.ple.meta_i64"), stage == 0);
        for i in 0..40 {
            let name = format!("layers.{i}.mlp.gate.weight");
            assert_eq!(file.has_tensor(&name), range.contains(&i));
            assert_eq!(
                file.has_tensor(&format!("layers.{i}.mlp.experts.w2.weight")),
                range.contains(&i)
            );
            if range.contains(&i) {
                let router = file.read_tensor_bytes(&name)?.unwrap();
                // BF16 1 + i/128 has FP16 exponent 15 and mantissa 8*i.
                assert_eq!(router[..2], (0x3c00u16 + 8 * i as u16).to_le_bytes());
            }
        }
    }
    assert_eq!(summary.total_disk_bytes, file_bytes);
    assert_eq!(summary.arena_bytes, peak);
    Ok(())
}

#[test]
fn qwen4_pp4_refuses_other_shapes_and_incompatible_options_before_writing() {
    let tmp = TmpGuard::new("pp4_bad");
    let (model, draft) = mini_with_draft(&tmp, 2);
    let out = tmp.0.join("out");
    let base = HfPackOptions {
        tp_size: 1,
        pp_size: 4,
        dflash2_dir: Some(draft),
        ..Default::default()
    };
    for (opts, reason) in [
        (
            HfPackOptions {
                tp_size: 2,
                ..base.clone()
            },
            "--tp 1",
        ),
        (
            HfPackOptions {
                pp_stage: 3,
                ..base.clone()
            },
            "--pp-stage",
        ),
        (
            HfPackOptions {
                layer_split: Some("10,10,10,10".into()),
                ..base.clone()
            },
            "--layer-split",
        ),
        (
            HfPackOptions {
                dflash2_dir: None,
                ..base.clone()
            },
            "--dflash2-dir",
        ),
        (
            HfPackOptions {
                shard_embed_tokens: true,
                ..base.clone()
            },
            "--shard-embed",
        ),
        (
            HfPackOptions {
                prepack_qpn2: true,
                ..base.clone()
            },
            "--qpn2",
        ),
        (base, "Qwen4-35B"),
    ] {
        let err = pack_hf_safetensors_with_options(&model, &out, &opts).unwrap_err();
        assert!(err.to_string().contains(reason), "{err:#}");
        assert!(!out.exists());
    }
}

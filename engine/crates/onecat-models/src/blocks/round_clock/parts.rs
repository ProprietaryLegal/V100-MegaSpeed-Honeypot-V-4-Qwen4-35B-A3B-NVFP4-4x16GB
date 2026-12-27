// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Identify layer boundaries from the actual replay, including the two
//! different ends of the layer-zero and 1..39 graphs.
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Part(pub &'static str, pub &'static str);

fn hc(s: &str) -> bool {
    s.contains("hcx_h") || s.contains("hc_1hop_ar_combine")
}

pub(super) fn exchange(s: &str) -> bool {
    hc(s) || s.contains("p2p_") || s.contains("dflash_ar_conv_rmsnorm_tp4")
}

fn stage(s: &str) -> &'static str {
    if hc(s) {
        "output_hc"
    } else if s.contains("gdn_verify") {
        "recurrence"
    } else if s.contains("pair_exchange") {
        "exchange"
    } else if s.contains("qsa_score_4h_128d") {
        "index_score"
    } else if s.contains("qsa_scores_to_local_topk") || s.contains("qsa_merge_sharded_topk") {
        "index_top"
    } else if s.contains("p2p_") && s.contains("allgather") {
        "index_exchange"
    } else if s.contains("dcp_sparse_union_pages") {
        "pages_union"
    } else if s.contains("dcp_sparse_hmma_d256_prefill_bn64") {
        "pages_math"
    } else if s.contains("dcp_sparse_splitk_reduce") {
        "pages_reduce"
    } else if s.contains("dcp_") {
        "attention"
    } else if s.contains("qsa_") {
        "index"
    } else if s.contains("moe_router") {
        "router"
    } else if s.contains("moe_nvfp4_w13") {
        "W13"
    } else if s.contains("moe_nvfp4_w2") {
        "W2_push"
    } else if s.contains("qpn8") {
        "projection"
    } else {
        "other"
    }
}

fn solo_stage(s: &str) -> &'static str {
    if s.contains("hc_combine_") {
        "output_hc"
    } else if s.contains("hc_") {
        "mix"
    } else if s.contains("moe_w2_ws_reduce") {
        "W2_reduce"
    } else if s.contains("moe_nvfp4_w2") {
        "W2"
    } else if s.contains("qsa_sparse_")
        || s.contains("flash_v100_paged_")
        || s.contains("attention")
        || s.contains("attn") && !s.contains("qsa_score")
        || s.contains("sigmoid_mul")
    {
        "attention"
    } else {
        stage(s)
    }
}

pub(super) fn split(g: usize, names: &[String], solo: bool) -> Result<Vec<Part>> {
    if g == 0 {
        return Ok(names
            .iter()
            .map(|s| {
                Part(
                    "draft",
                    if exchange(s) {
                        "exchange"
                    } else if s.contains("lm_head") || s.contains("argmax") || s.contains("topk") {
                        "selector_head"
                    } else if s.contains("embed") {
                        "embedding"
                    } else if s.contains("attn") || s.contains("attention") || s.contains("decode")
                    {
                        "attention"
                    } else if s.contains("qpn") || s.contains("gemm") {
                        "projection"
                    } else {
                        "other"
                    },
                )
            })
            .collect());
    }
    let layers = if g == 1 { 0..1 } else { 1..40 };
    let mut parts =
        vec![Part("target", if g == 1 { "embed_setup" } else { "ple_setup" }); names.len()];
    let anchors: Vec<_> = names
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.contains("moe_nvfp4_w13").then_some(i))
        .collect();
    ensure!(
        anchors.len() == layers.len(),
        "graph {g} has {} W13 nodes, expected {}",
        anchors.len(),
        layers.len()
    );
    let mut start = names
        .iter()
        .position(|s| s.contains("gdn_verify"))
        .and_then(|i| i.checked_sub(1))
        .context("missing initial GDN projection")?;
    for (layer, anchor) in layers.zip(anchors) {
        ensure!(start < anchor, "invalid layer {layer} boundaries");
        let w2 = anchor
            + names[anchor..]
                .iter()
                .position(|s| s.contains("moe_nvfp4_w2"))
                .context("missing W2")?;
        let end = w2
            + names[w2..]
                .iter()
                .position(|s| {
                    if solo {
                        s.contains("hc_combine_")
                    } else {
                        hc(s)
                    }
                })
                .context("missing post-MoE HC")?;
        if solo {
            ensure!(
                end == w2 + 2 && names[w2 + 1].contains("moe_w2_ws_reduce"),
                "missing solo W2 reduction at {layer}"
            );
        }
        let gdn = layer % 4 != 3;
        ensure!(
            names[start..anchor]
                .iter()
                .any(|s| s.contains("gdn_verify"))
                == gdn,
            "wrong layer kind at {layer}"
        );
        ensure!(
            names[start..anchor]
                .iter()
                .any(|s| s.contains("moe_router")),
            "missing router at {layer}"
        );
        for i in start..=end {
            parts[i] = Part(
                if gdn { "gdn" } else { "attention" },
                if i == end {
                    "post_hc"
                } else if solo {
                    solo_stage(&names[i])
                } else {
                    stage(&names[i])
                },
            );
        }
        start = end + 1;
    }
    if g == 2 {
        ensure!(
            names[start..]
                .iter()
                .any(|s| s.contains("lm_head") || (solo && s.contains("argmax"))),
            "missing greedy target head"
        );
        for (part, s) in parts[start..].iter_mut().zip(&names[start..]) {
            *part = Part(
                "head",
                if exchange(s) {
                    "exchange"
                } else if s.contains("lm_head")
                    || (solo && (s.contains("argmax") || s.contains("qpn")))
                {
                    "project_certify"
                } else {
                    "norm_setup"
                },
            );
        }
    } else {
        parts[start..].fill(Part("target", "layer0_end"));
    }
    Ok(parts)
}

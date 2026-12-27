// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What the link switches do to the planner's budget of four 16 GB cards.

use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::config::{EngineConfig, KvCodecKind};
use crate::lane_policy::LanePolicy;
use crate::model_config::ModelConfig;
use crate::q4_links::Q4LinkSwitches;
use crate::qsa_index::QsaIndexMode;
use crate::qwen4_budget::evaluate_qwen4_single;
use crate::vram_budget::{CandidateEval, MIB};

fn qwen4_35b() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048,
            "num_hidden_layers": 40, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "max_position_embeddings": 1_048_576,
            "full_attention_interval": 4, "linear_num_key_heads": 16,
            "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

/// Four V100s with 16 GB (16,144 MiB, 15,833 free), 4,096-token chunks, INT8, one chat.
fn budget(nvlink: bool, q4_links: Q4LinkSwitches) -> CandidateEval {
    budget_for(nvlink, q4_links, 1, 4096, None)
}

fn budget_for(
    nvlink: bool,
    q4_links: Q4LinkSwitches,
    chats: usize,
    chunk: usize,
    pack: Option<OnecwPackProbe>,
) -> CandidateEval {
    let card = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 16_144 * MIB,
        free_vram_bytes: 15_833 * MIB,
        nvlink_peers_mask: if nvlink { 0b1110 } else { 0 },
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-16GB".to_string(),
    };
    let config = EngineConfig {
        tp_size: 4,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        max_concurrency: chats,
        max_context: 262_144,
        ..EngineConfig::default()
    };
    evaluate_qwen4_single(
        &config,
        &qwen4_35b(),
        &card,
        LanePolicy {
            nvlink_full_mesh: nvlink,
            compact: false,
            enabled: false,
            reserve_clock: false,
            copy_wide: false,
            q4_links,
        },
        if pack.is_some() {
            (SpecAccelPolicy::DFlash2Parallel, 7)
        } else {
            (SpecAccelPolicy::MtpAutoregressive, 4)
        },
        (0.2, QsaIndexMode::default()),
        2,
        chunk,
        card.total_vram_bytes,
        card.free_vram_bytes,
        pack,
    )
}

const OFF: Q4LinkSwitches = Q4LinkSwitches {
    host_sum: false,
    host_sum_long: false,
    copy_path: false,
    copy_scatter: false,
    hc_in_place: false,
    hc_tiles: false,
};

#[test]
fn drafter_word_table_fits_each_planned_exchange() {
    let mut pack = OnecwPackProbe {
        tp_size: 4,
        arena_bytes: 7_691_925_248,
        selector_shape: Some((62_080, 256)),
        ..Default::default()
    };
    pack.drafters.has_dflash2 = true;
    pack.drafters.has_dflash2_selector = true;
    let cases = [
        (8, 256),
        (8, 512),
        (16, 256),
        (16, 512),
        (32, 256),
        (32, 512),
    ];
    let bytes = cases.map(|(chats, chunk)| {
        let workspace = |copy_scatter| {
            let links = Q4LinkSwitches {
                host_sum: true,
                host_sum_long: true,
                copy_scatter,
                ..OFF
            };
            budget_for(false, links, chats, chunk, Some(pack))
                .vram
                .activation_workspace_bytes
        };
        workspace(true) - workspace(false)
    });
    // tp4-shard, seven drafts. Each chat looks up (7 + 6) * 16 + 1
    // vectors of 256 halves. Each card stages three quarters of the sum.
    assert_eq!(
        bytes,
        [256, 512, 418, 512, 836, 836].map(|rows| rows * 3072)
    );
}

#[test]
fn the_copy_path_is_charged_once_and_only_without_nvlink() {
    let on = Q4LinkSwitches {
        copy_path: true,
        ..OFF
    };
    let (without, with) = (budget(false, OFF), budget(false, on));
    // 4 ranks x 4,096 rows x 2,048 values x 2 bytes.
    assert_eq!(
        with.vram.activation_workspace_bytes - without.vram.activation_workspace_bytes,
        4 * 4096 * 2048 * 2
    );
    assert!(with.vram.num_kv_blocks < without.vram.num_kv_blocks);
    let scatter = Q4LinkSwitches {
        copy_scatter: true,
        ..on
    };
    // Scatter mode instead: 3 slices of 1,024 rows.
    assert_eq!(
        budget(false, scatter).vram.activation_workspace_bytes
            - without.vram.activation_workspace_bytes,
        3 * 1024 * 2048 * 2
    );
    let (on, off) = (budget(true, on).vram, budget(true, OFF).vram);
    assert_eq!(on.num_kv_blocks, off.num_kv_blocks);
    assert_eq!(
        on.activation_workspace_bytes,
        off.activation_workspace_bytes
    );
}

#[test]
fn hyper_connections_in_place_cost_no_card_memory() {
    let on = Q4LinkSwitches {
        hc_in_place: true,
        ..OFF
    };
    // 16 GB: today's budget has no packed copy, and none is added.
    let (with, without) = (budget(false, on).vram, budget(false, OFF).vram);
    assert_eq!(
        with.activation_workspace_bytes,
        without.activation_workspace_bytes
    );
    assert_eq!(with.num_kv_blocks, without.num_kv_blocks);
    // Four cards on NVLink keep their one-step exchange and its own weights.
    assert!(!on.plan_for(4, true).hc_in_place);
    assert!(on.plan_for(4, false).hc_in_place);
    assert!(on.plan_for(2, true).hc_in_place && on.plan_for(2, false).hc_in_place);
    assert_eq!(OFF.plan_for(4, false), Default::default());
}

#[test]
fn hc_tiles_change_only_an_eight_row_program_on_unlinked_tp4() {
    let request = Q4LinkSwitches {
        hc_tiles: true,
        ..OFF
    };
    assert!(request.plan_for(4, false).is_off());
    let base = Q4LinkSwitches {
        hc_in_place: true,
        copy_scatter: true,
        ..OFF
    };
    let on = Q4LinkSwitches {
        hc_tiles: true,
        ..base
    };
    for (tp, mesh) in [(1, false), (2, false), (4, true), (8, false)] {
        assert_eq!(base.plan_for(tp, mesh), on.plan_for(tp, mesh));
    }
    assert!(!base.plan_for(4, false).hc_tiles);
    assert!(on.plan_for(4, false).hc_tiles);
    let a = budget(false, base).vram;
    let b = budget(false, on).vram;
    assert_eq!(a.activation_workspace_bytes, b.activation_workspace_bytes);
    assert_eq!(a.num_kv_blocks, b.num_kv_blocks);
}

#[test]
fn one_reservation_includes_a_whole_verify_step_even_for_a_short_chunk() {
    use crate::q4_links::{copy_path_call_bytes, step_shape};

    let (rows, chats) = step_shape(16, 64, 7, 16_144 * MIB);
    assert_eq!(chats, 16);
    assert_eq!(rows, 256); // runner's minimum, above the 16 * 8 verification rows
    assert_eq!(copy_path_call_bytes(rows, 2048), 1_048_576);
    assert_eq!(step_shape(4, 4096, 7, 16_144 * MIB), (4096, 4));
    assert_eq!(step_shape(64, 128, 7, 16_144 * MIB), (256, 32));
    assert_eq!(step_shape(64, 128, 7, 32_768 * MIB), (512, 64));
    assert_eq!(step_shape(512, 128, 0, 16_144 * MIB), (512, 0));
}

#[test]
fn host_sum_leaves_card_memory_and_peer_scatter_unchanged() {
    let sum = Q4LinkSwitches {
        host_sum: true,
        ..OFF
    };
    assert!(sum.plan_for(4, false).host_sum);
    assert!(sum.plan_for(4, true).is_off());
    assert!(sum.plan_for(2, false).is_off());
    for scatter in [false, true] {
        let control = Q4LinkSwitches {
            copy_scatter: scatter,
            ..OFF
        };
        let candidate = Q4LinkSwitches {
            host_sum: true,
            ..control
        };
        let old = budget(false, control).vram;
        let new = budget(false, candidate).vram;
        assert_eq!(
            old.activation_workspace_bytes,
            new.activation_workspace_bytes
        );
        assert_eq!(old.kv_cache_bytes, new.kv_cache_bytes);
        assert_eq!(candidate.plan_for(4, false).copy_scatter, scatter);
    }
}

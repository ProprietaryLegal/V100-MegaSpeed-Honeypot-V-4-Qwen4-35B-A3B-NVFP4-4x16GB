// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use serde_json::json;

use super::*;
use crate::QsaIndexer;

fn request() -> (EngineConfig, ModelConfig) {
    let cfg = EngineConfig {
        tp_size: 1,
        pp_size: 4,
        max_context: 262_144,
        max_concurrency: 4,
        prefill_chunk: 4096,
        mtp_steps: 7,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..EngineConfig::default()
    };
    // This checkpoint explicitly names every fourth layer "full_attention".
    let layer_types = [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    .repeat(10);
    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": {
            "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048,
            "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "layer_types": layer_types, "full_attention_interval": 4, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "max_position_embeddings": 1048576
        }
    })).unwrap();
    (cfg, model)
}

fn device(id: i32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 16144 * MIB,
        free_vram_bytes: 16144 * MIB,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-16GB".into(),
    }
}

// Sum of tensor lengths rounded separately to 256 B in the TP1 pack. Exclude vision
// and duplicate the 1,017,118,720-byte table on the final stage for DFlash2.
const ARENAS: [u64; 4] = [6485694976, 5960937984, 5960937984, 7170058496];

fn probes() -> [OnecwPackProbe; 4] {
    std::array::from_fn(|i| {
        let mut p = OnecwPackProbe {
            arena_bytes: ARENAS[i],
            tp_size: 1,
            pp_size: 4,
            pp_stage: i,
            use_hc: i == 3,
            has_raw_nvfp4_moe: true,
            qsa_indexer: QsaIndexer::Present {
                rows: 640,
                dim: 128,
            },
            ..Default::default()
        };
        if i == 3 {
            p.has_fp16_lm_head = true;
            p.drafters.has_dflash2 = true;
            p.drafters.has_dflash2_selector = true;
            p.df_kv_geom = Some((5, 2, 128));
            p.df_sliding_window = Some(2048);
        }
        p
    })
}

#[test]
fn four_local_devices_and_one_copy_of_every_layer() {
    let (mut cfg, model) = request();
    let policy = SchedulerPolicyConfig::default();
    let root = Path::new("pack");
    assert_eq!(CUTS, [0, 10, 21, 32, 40]);
    assert_eq!(projection_bytes(1, 0), 34_340_864);
    assert_eq!(projection_bytes(0, 1), 29_020_160);
    assert_eq!(stage_dir(root, 0), root);
    assert_eq!(stage_dir(root, 2), root.join("stage2"));
    let local = prepare(&cfg, &model, &policy).unwrap().unwrap();
    assert_eq!(local.devices, [0, 1, 2, 3]);
    assert!(!local.enable_cudagraph);
    assert!(!local.enable_prefix_cache);
    cfg.devices = vec![3, 1, 2, 0];
    assert_eq!(
        prepare(&cfg, &model, &policy).unwrap().unwrap().devices,
        cfg.devices
    );
    for bad in [vec![0], vec![0, 1, 2], vec![1, 2, 2, 3]] {
        cfg.devices = bad;
        assert!(prepare(&cfg, &model, &policy).is_err());
    }
    cfg.devices.clear();
    cfg.pp_size = 2;
    assert!(prepare(&cfg, &model, &policy).is_err());
    cfg.pp_size = 1;
    assert!(prepare(&cfg, &model, &policy).unwrap().is_none());
    assert!(cfg.enable_prefix_cache && cfg.enable_cudagraph);
}

#[test]
fn all_stages_charge_their_own_weights_state_and_shared_page_count() {
    let (cfg, model) = request();
    let policy = SchedulerPolicyConfig::default();
    let cfg = prepare(&cfg, &model, &policy).unwrap().unwrap();
    let lanes = LanePolicy::from_scheduler(&policy, model.family, false, false).unwrap();
    let hw = [device(0), device(1), device(2), device(3)];
    let (plan, stages) = evaluate(&cfg, &model, &hw.each_ref(), lanes, &policy, probes()).unwrap();
    assert_eq!(plan.vram.estimated_weights_bytes, ARENAS[3]);
    assert!(!plan.prefill_lane.enabled);
    assert_eq!(plan.prefix_gdn_slots_est, 0);
    assert!(plan.vram.kv_capacity_tokens >= 262_144);
    // A QSA layer stores 2*2*(256 + 4) plus 128*2/4 bytes per token.
    // The last stage also stores 5*2*2*(128 + 4) draft bytes per token.
    for (i, v) in stages.iter().enumerate() {
        let gdn_layers = [8, 8, 8, 6][i];
        let page = [2208, 3312, 3312, 4848][i] * 16;
        assert_eq!(v.estimated_weights_bytes, ARENAS[i]);
        assert_eq!(v.kv_block_bytes, page);
        assert_eq!(v.num_kv_blocks, plan.vram.num_kv_blocks);
        assert_eq!(v.kv_capacity_tokens, (v.num_kv_blocks - 1) * 16);
        assert_eq!(v.kv_cache_bytes, page * v.num_kv_blocks as u64);
        // Four chats + four auxiliaries + one guard slot, plus two replay banks.
        let state = 9 * (8192 * 3 * 2 + 32 * 128 * 128 * 4);
        let replay = 2 * 4 * 8 * ((16 * 128 + 32 * 128 + 64) * 4 + 8192 * 2);
        assert_eq!(v.gdn_state_bytes, gdn_layers * (state + replay));
        let occupied = v.estimated_weights_bytes
            + v.activation_workspace_bytes
            + v.gdn_state_bytes
            + v.kv_cache_bytes;
        assert!(occupied <= v.usable_vram_bytes);
        assert!(v.usable_vram_bytes < 16144 * MIB);
    }
}

#[test]
fn a_small_middle_card_or_missing_draft_must_not_pass_on_the_last_card_budget() {
    let (cfg, model) = request();
    let policy = SchedulerPolicyConfig::default();
    let cfg = prepare(&cfg, &model, &policy).unwrap().unwrap();
    let lanes = LanePolicy::from_scheduler(&policy, model.family, false, false).unwrap();
    let mut hw = [device(0), device(1), device(2), device(3)];
    let mut pack = probes();
    pack[3].df_kv_geom = None;
    assert!(evaluate(&cfg, &model, &hw.each_ref(), lanes, &policy, pack).is_err());
    hw[2].free_vram_bytes = 12_000 * MIB;
    let (plan, stages) = evaluate(&cfg, &model, &hw.each_ref(), lanes, &policy, probes()).unwrap();
    assert_eq!(plan.vram.estimated_weights_bytes, ARENAS[2]);
    assert_eq!(stages[3].num_kv_blocks, stages[2].num_kv_blocks);
    hw[2].free_vram_bytes = 9000 * MIB;
    assert!(evaluate(&cfg, &model, &hw.each_ref(), lanes, &policy, probes()).is_err());
}

#[test]
fn pp4_double_buffer_charges_taps_and_both_owners() -> Result<()> {
    assert!(ChunkPlan::parse(Some("yes"), 4096, 7).is_err());
    assert!(ChunkPlan::parse(Some("1"), 512, 7).is_err());
    assert!(ChunkPlan::parse(Some("1"), 4096, 0).is_err());
    let plan = ChunkPlan::parse(Some("1"), 4096, 7)?;
    assert_eq!(plan.buffers_per_cut, 2);
    assert_eq!(plan.packet_bytes, [83_918_848, 100_696_064, 134_250_496]);
    assert_eq!(plan.host_bytes, 637_730_816);
    assert_eq!(plan.added_device_bytes, 0);
    Ok(())
}

#[test]
fn pp4_serial_pinned_packets_cover_every_cut_even_without_overlap() -> Result<()> {
    // One 20488-byte row crosses each cut. The second and third
    // crossings carry one and three 4096-byte draft inputs as well.
    for switch in [None, Some("0")] {
        let p = ChunkPlan::parse(switch, 4096, 7)?;
        assert_eq!(p.buffers_per_cut, 1);
        assert_eq!(p.packet_bytes, [83_918_848, 100_696_064, 134_250_496]);
        assert_eq!(p.host_bytes, 318_865_408);
        assert_eq!(p.added_device_bytes, 0);
    }
    assert_eq!(
        ChunkPlan::parse(None, 1, 7)?.host_bytes,
        8 * (3 * 20488 + 4 * 4096)
    );
    assert_eq!(ChunkPlan::parse(None, 512, 0)?.host_bytes, 512 * 3 * 20488);
    Ok(())
}

#[test]
fn pp4_head_reserves_sampler_before_kv_sizing() {
    // Eight layers, two mixers each (33 x 128 KiB down + 4 MiB up),
    // five taps, 8 MiB final HC, plus 1 MiB for the standard sampler.
    let (mut cfg, _) = request();
    cfg.pp_stage = 3;
    let mixers = 16 * (33 * 131_072 + 4_194_304);
    let taps = 4096 * 5 * 2048 * 2;
    assert_eq!(extra_workspace(&cfg, 8, 4096), mixers + taps + 9 * 1048576);
    cfg.mtp_steps = 0;
    assert_eq!(extra_workspace(&cfg, 8, 4096), mixers + 8 * 1048576);
}

#[test]
fn pp4_page_order_only_when_selection_can_permute() -> Result<()> {
    assert_eq!(PageOrder::parse(None)?, PageOrder::Native);
    assert_eq!(PageOrder::parse(Some("0"))?, PageOrder::Native);
    assert!(PageOrder::parse(Some("true")).is_err());
    let ordered = PageOrder::parse(Some("1"))?;
    assert!(!PageOrder::Native.active(265));
    assert!(!ordered.active(129));
    for n in [130, 256, 265, 266, 3754, 16384] {
        assert!(ordered.active(n));
    }
    Ok(())
}

#[test]
fn pp4_prefix_residency_cost() -> Result<()> {
    assert_eq!(PrefixPlan::parse(None, 1, 7)?, None);
    assert_eq!(PrefixPlan::parse(Some("0"), 4, 7)?, None);
    assert!(PrefixPlan::parse(Some("yes"), 1, 7).is_err());
    assert!(PrefixPlan::parse(Some("1"), 1, 0).is_err());
    for chats in [1, 4] {
        let p = PrefixPlan::parse(Some("1"), chats, 7)?.context("cache missing")?;
        assert_eq!(p.slots, 16);
        assert_eq!(p.host_bytes, chats * (16 * 64_546_832 + 262_144 * 4));
        assert_eq!(p.added_device_bytes, 0);
    }
    Ok(())
}

#[test]
fn pp4_chat_sampler_covers_distinct_history_and_bias() {
    assert_eq!(sampler_workspace(false), 1048576);
    assert_eq!(sampler_workspace(true), 5242880);
    assert!(sampler_workspace(true) - sampler_workspace(false) >= 4 * 248320 * 4);
}

#[test]
fn pp4_all_live_crossings_are_in_the_host_plan() -> Result<()> {
    for n in 1..=4 {
        let plan = ChunkPlan::parse(Some("1"), 4096, 7)?.for_drivers(n)?;
        assert_eq!(plan.buffers_per_cut, n * 2);
        assert_eq!(plan.host_bytes, 637730816 * n);
        assert_eq!(plan.added_device_bytes, 0);
        let serial = ChunkPlan::parse(Some("0"), 4096, 7)?.for_drivers(n)?;
        assert_eq!(serial.buffers_per_cut, n);
        assert_eq!(serial.host_bytes, 318865408 * n);
    }
    assert!(
        ChunkPlan::parse(Some("1"), 4096, 7)?
            .for_drivers(5)
            .is_err()
    );
    Ok(())
}

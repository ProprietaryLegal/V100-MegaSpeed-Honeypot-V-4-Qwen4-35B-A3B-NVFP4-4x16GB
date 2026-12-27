// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use super::*;

#[test]
fn pp4_serve_defaults_do_not_change_pp1_kv() -> Result<()> {
    assert_eq!(serve_codec(None, false)?, KvCodecKind::Fp16);
    assert_eq!(serve_codec(None, true)?, KvCodecKind::Int8PerTokenHead);
    assert_eq!(
        serve_codec(Some("int8"), true)?,
        KvCodecKind::Int8PerTokenHead
    );
    assert!(serve_codec(Some("fp16"), true).is_err());
    Ok(())
}

#[test]
fn pp4_serve_refuses_unbuilt_modes_before_open() -> Result<()> {
    let cfg = EngineConfig {
        pp_size: 4,
        tp_size: 1,
        mtp_steps: 7,
        max_concurrency: 1,
        max_context: 262144,
        min_sm_clock_mhz: 0,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..EngineConfig::default()
    };
    let ops = ServeOpsConfig::default();
    let policy = SchedulerPolicyConfig::default();
    validate_mode(&cfg, &ops, policy, false)?;
    validate_mode(
        &cfg,
        &ServeOpsConfig {
            force_include_usage: true,
            ..ops.clone()
        },
        policy,
        false,
    )?;
    for (bad, flag) in [
        (
            EngineConfig {
                max_concurrency: 2,
                ..cfg.clone()
            },
            "--max-concurrency",
        ),
        (
            EngineConfig {
                tp_size: 2,
                ..cfg.clone()
            },
            "--tp",
        ),
        (
            EngineConfig {
                pp_stage: 1,
                ..cfg.clone()
            },
            "--pp-stage",
        ),
        (
            EngineConfig {
                mtp_steps: 0,
                ..cfg.clone()
            },
            "--mtp-steps",
        ),
        (
            EngineConfig {
                prefill_chunk: 512,
                ..cfg.clone()
            },
            "--prefill-chunk",
        ),
        (
            EngineConfig {
                max_context: 262145,
                ..cfg.clone()
            },
            "--max-context",
        ),
    ] {
        let Err(error) = validate_mode(&bad, &ops, policy, false) else {
            anyhow::bail!("unsupported PP4 mode accepted for {flag}");
        };
        assert!(error.to_string().contains(flag), "{error}");
    }
    let pd = ServeOpsConfig {
        pd_prefill_peers: vec!["http://127.0.0.1".into()],
        ..ops
    };
    assert!(validate_mode(&cfg, &pd, policy, false).is_err());
    Ok(())
}

#[test]
fn pp4_serve_accepts_multiple_chats_only_on_stock_http() -> Result<()> {
    let ops = ServeOpsConfig::default();
    let policy = SchedulerPolicyConfig::default();
    for max_concurrency in 0..=5 {
        let cfg = EngineConfig {
            pp_size: 4,
            tp_size: 1,
            mtp_steps: 7,
            max_concurrency,
            max_context: 262144,
            min_sm_clock_mhz: 0,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        };
        assert_eq!(
            validate_mode(&cfg, &ops, policy, false).is_ok(),
            max_concurrency == 1
        );
        assert_eq!(
            validate_mode(&cfg, &ops, policy, true).is_ok(),
            (1..=4).contains(&max_concurrency)
        );
    }
    Ok(())
}

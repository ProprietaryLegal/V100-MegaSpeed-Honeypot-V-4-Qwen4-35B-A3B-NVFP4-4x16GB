// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use onecat_engine::pp4_rounds::Round;

const EOS: &[i32] = &[248046, 248044];

#[test]
fn pp4_rounds_need_all_four_bins_a_trim_and_clean_reuse() -> Result<()> {
    let mut counts = Counts::default();
    for i in [0, 1, 2, 7] {
        counts.histogram[i] = 1;
    }
    assert!(counts.complete(true).is_err());
    counts.partial = 1;
    assert!(counts.complete(false).is_err());
    counts.complete(true)?;
    for i in [0, 1, 2, 7] {
        counts.histogram[i] = 0;
        let err = counts.complete(true).unwrap_err();
        assert!(err.to_string().contains("INCONCLUSIVE"));
        counts.histogram[i] = 1;
    }
    counts.histogram[2] = 0;
    counts.histogram[6] = 1;
    counts.complete(true)
}

#[test]
fn pp4_rounds_recount_prefixes_kept_tokens_stop_and_limit() -> Result<()> {
    // The first guess misses. In round two the first three agree. Stop
    // after two of those three, for 1 prefill + 1 correction + 2 kept.
    let mut answer = Answer {
        prompt_ids: vec![17, 23],
        prompt_tokens: 2,
        cached_tokens: 0,
        ids: vec![100, 101, 102, 103],
        text: "391".into(),
        stop: false,
        rounds: vec![
            Round {
                drafts: [17, 23, 24, 25, 26, 27, 28],
                verify: [101, 23, 24, 25, 26, 27, 28, 29],
                accepted: 0,
                emitted: 1,
            },
            Round {
                drafts: [102, 103, 104, 17, 23, 24, 25],
                verify: [102, 103, 104, 105, 23, 24, 25, 26],
                accepted: 3,
                emitted: 2,
            },
        ],
    };
    let (counts, cut) = recount(&answer, 4, EOS)?;
    assert_eq!(cut, Some(3));
    assert_eq!(counts.histogram, [1, 0, 0, 1, 0, 0, 0, 0]);
    assert_eq!(counts.kept, 2);
    assert_eq!(counts.partial, 1);
    assert_eq!(counts.tokens, 4);
    let evidence = counts.evidence();
    assert_eq!(evidence["rounds"], 2);
    assert_eq!(evidence["proposed"], 14);
    assert_eq!(evidence["verified_rows"], 16);
    assert_eq!(evidence["draft_accepted"], 3);
    assert_eq!(evidence["verified"], 5);
    assert_eq!(evidence["accepted"], 3);
    assert_eq!(evidence["draft_delivered"], 2);
    assert!(recount(&answer, 5, EOS).is_err());
    answer.rounds[0].accepted = 1;
    assert!(recount(&answer, 4, EOS).is_err());
    answer.rounds[0].accepted = 0;
    answer.rounds[1].emitted = 1;
    assert!(recount(&answer, 4, EOS).is_err());
    answer.rounds[1].emitted = 2;
    answer.ids[3] = 248046;
    answer.stop = true;
    assert!(recount(&answer, 7, EOS).is_err());
    answer.rounds[1].drafts[1] = 248046;
    answer.rounds[1].verify[1] = 248046;
    recount(&answer, 7, EOS)?;
    answer.stop = false;
    assert!(recount(&answer, 4, EOS).is_err());
    answer.stop = true;
    answer.ids[0] = 248044;
    assert!(recount(&answer, 4, EOS).is_err());
    Ok(())
}

#[test]
fn pp4_rounds_detect_damaged_short_and_extra_evidence() -> Result<()> {
    let mut tp1 = &b"7 8\nEND"[..];
    compare(&mut tp1, b"7 8\n")?;
    finish(&mut tp1)?;
    assert!(compare(&mut &b"7 7\n"[..], b"7 8\n").is_err());
    let mismatch = compare(&mut &b"7 7\nEND"[..], b"7 8888888\n").unwrap_err();
    assert!(mismatch.to_string().contains("differs"));
    let short = compare(&mut &b"7 8"[..], b"7 8\n").unwrap_err();
    assert!(short.to_string().contains("INCONCLUSIVE"));
    assert!(finish(&mut &b"EN"[..]).is_err());
    assert!(finish(&mut &b"END!"[..]).is_err());
    Ok(())
}

// Four cards, 6802a99697 Q4Rounds2. Keep the original line order and digit widths.
const MATH_ROUND: &str = r#"{"round":0,"drafts":[24,16,248046,198,18,24,248046],"verify":[24,16,248046,198,248044,248046,16,248046],"draft_accepted":4,"verified":5,"accepted":3,"draft_delivered":3}"#;
const MATH_ANSWER: &str = r#"{"ids":[18,24,16,248046],"text":"391","stop":"eos","counts":{"rounds":1,"proposed":7,"verified_rows":8,"verified":5,"draft_accepted":4,"accepted":3,"draft_delivered":3,"tokens":4,"histogram":[0,0,0,0,1,0,0,0],"partial":1}}"#;

#[test]
fn pp4_rounds_report_drafts_verify_ids_and_state_separately() -> Result<()> {
    let mut data = format!("{MATH_ROUND}\n{MATH_ANSWER}\n").into_bytes();
    data.extend(42u64.to_le_bytes());
    let mut rounds: Vec<Value> = vec![serde_json::from_str(MATH_ROUND)?];
    let mut answer: Value = serde_json::from_str(MATH_ANSWER)?;
    let mut input = &data[..];
    let clean = inspect(&mut input, &rounds, &answer)?;
    assert_eq!(input, &42u64.to_le_bytes());
    clean.finish(0, Ok(65_120_112))?;

    // Change the width of a rejected draft. The old reader stopped here.
    rounds[0]["drafts"][4] = json!(248046);
    let mut input = &data[..];
    let diff = inspect(&mut input, &rounds, &answer)?;
    assert_eq!(input, &42u64.to_le_bytes());
    assert!(diff.drafts.is_some() && diff.verify.is_none() && diff.ids.is_none());
    assert!(diff.finish(0, Ok(65_120_112)).is_err());

    rounds[0]["verify"][7] = json!(198);
    answer["ids"][0] = json!(24);
    let mut input = &data[..];
    let diff = inspect(&mut input, &rounds, &answer)?;
    assert!(diff.drafts.is_some() && diff.verify.is_some() && diff.ids.is_some());
    let state = compare(&mut input, &43u64.to_le_bytes()).map(|_| 0);
    assert!(state.is_err());
    assert!(diff.finish(0, state).is_err());
    assert!(inspect(&mut &data[..MATH_ROUND.len()], &rounds, &answer).is_err());
    Ok(())
}

#[test]
fn pp4_rounds_pinpoint_real_long_draft_at_byte_30() -> Result<()> {
    let raw = r#"{"round":0,"drafts":[760,1156,6486,279,803,369,279],"verify":[760,803,16561,264,803,506,83050,1118],"draft_accepted":1,"verified":2,"accepted":2,"draft_delivered":1}"#;
    let mut spoiled: Value = serde_json::from_str(raw)?;
    // Only the differing digit was reported. Use the other real draft 369
    // to force that digit and a shorter line without guessing the PP4 ID.
    spoiled["drafts"][2] = json!(369);
    let mut report = Report::default();
    report.round(
        0,
        raw.as_bytes(),
        &serde_json::from_str(raw)?,
        Some(&spoiled),
    )?;
    assert!(report.drafts.is_some() && report.verify.is_none());
    assert!(report.line.as_ref().is_some_and(|s| s.contains("byte=30 ")));
    assert!(report.finish(5, Ok(1)).is_err());
    Ok(())
}

// Four cards, request 5 has 4239 prompt rows and 28 delivered tokens. Spoil
// all five planes of global layer 7 at the 2064-row page boundary.
#[test]
fn pp4_rounds_report_layer_and_row_in_every_main_plane() -> Result<()> {
    let rows = 4266usize;
    let one_layer = 1040 * rows + 256 * (rows / 4);
    let mut reference = (rows as u64).to_le_bytes().to_vec();
    reference.resize(8 + 2 * one_layer, 0);
    let mut actual = reference[8..].to_vec();
    for offset in [
        2064 * 512,
        rows * 512 + 2064 * 8,
        rows * 520 + 2064 * 512,
        rows * 1032 + 2064 * 8,
        rows * 1040 + (2064 / 4) * 256,
    ] {
        actual[one_layer + offset] = 1;
    }
    let mut report = Report::default();
    let mut input = &reference[..];
    let mut buf = [0; 4096];
    report.committed_part(&mut input, &mut buf, rows, 0, &reference[..8])?;
    report.committed_part(&mut input, &mut buf, rows, 2, &actual)?;
    assert!(input.is_empty());
    assert_eq!(report.state.len(), 5);
    for (diff, field) in report
        .state
        .iter()
        .zip(["K", "K_scale", "V", "V_scale", "index"])
    {
        assert!(
            diff.contains(&format!("layer=7 field={field} row=2064 ")),
            "{diff}"
        );
    }
    assert!(report.finish(5, Ok(actual.len())).is_err());
    Ok(())
}

#[test]
fn pp4_rounds_align_kv_fields_after_a_length_difference() -> Result<()> {
    for (tp1, pp4) in [(4266usize, 4265usize), (4265, 4266), (42, 42)] {
        let main = |rows| 2 * (1040 * rows + 256 * (rows / 4));
        let size = |rows: usize| main(rows) + 5 * 2 * (256 + 8) * rows.min(2048);
        let mut reference = (tp1 as u64).to_le_bytes().to_vec();
        reference.resize(8 + size(tp1), 0);
        let mut actual = vec![0u8; size(pp4)];
        // Preserve an identical K at absolute draft row 4190 (20 in math).
        let draft_row = if pp4 == 42 { 20 } else { 4190 };
        reference[8 + main(tp1) + (draft_row - tp1.saturating_sub(2048)) * 256] = 1;
        actual[main(pp4) + (draft_row - pp4.saturating_sub(2048)) * 256] = 1;
        // Spoil the last common QSA index group and the next draft row.
        let group = tp1.min(pp4) / 4 - 1;
        actual[main(pp4) - 256 * (pp4 / 4 - group)] = 1;
        actual[main(pp4) + (draft_row + 1 - pp4.saturating_sub(2048)) * 256] = 1;
        let mut report = Report::default();
        let mut input = &reference[..];
        let mut buf = [0; 4096];
        report.committed_part(&mut input, &mut buf, pp4, 0, &(pp4 as u64).to_le_bytes())?;
        report.committed_part(&mut input, &mut buf, pp4, 8, &actual)?;
        assert!(input.is_empty());
        let start = usize::from(tp1 != pp4);
        assert_eq!(report.state.len(), 2 + start);
        assert!(report.state[start].contains(&format!("layer=39 field=index row={} ", group * 4)));
        assert!(
            report.state[start + 1]
                .contains(&format!("draft_kv layer=0 field=K row={} ", draft_row + 1))
        );
        assert!(report.finish(5, Ok(actual.len())).is_err());
    }
    Ok(())
}

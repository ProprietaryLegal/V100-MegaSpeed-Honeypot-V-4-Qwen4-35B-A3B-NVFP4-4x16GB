// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn pp4_proof_requires_the_last_token_and_long_case() -> Result<()> {
    assert_eq!(shapes(&[52, 4097, 17052])?.order(), [0, 1, 2, 0]);
    assert_eq!(shapes(&[60064])?.order(), [0]);
    assert!(shapes(&[52, 4097, 17052, 60064]).is_err());
    for rows in [
        [52, 4098, 17052, 60064],
        [52, 4097, 16384, 60064],
        [52, 4097, 17052, 59999],
        [4097, 4097, 17052, 60064],
    ] {
        assert!(shapes(&rows[..3]).is_err() || shapes(&rows[3..]).is_err());
    }
    assert!(shapes(&[52, 4097]).is_err());
    Ok(())
}

#[test]
fn pp4_state_observations_cover_the_real_lengths() {
    // From the four stage histories and live QSA groups. Final chunks
    // include all pages. Others include just the writes in this chunk.
    let totals = [52usize, 4097, 17052, 60064, 52].map(|rows| {
        (0..rows)
            .step_by(4096)
            .map(|pos| {
                let end = (pos + 4096).min(rows);
                (0..4)
                    .map(|stage| {
                        let (h, k) = expected(stage, pos, end, rows);
                        h + k
                    })
                    .sum::<usize>()
            })
            .sum::<usize>()
    });
    assert_eq!(
        totals,
        [
            65_258_192,
            230_357_184,
            718_901_200,
            2_345_487_600,
            65_258_192
        ]
    );
    assert_eq!(totals.iter().sum::<usize>(), 3_425_262_368);
}

#[test]
fn pp4_proof_catches_bit_changes_missing_suffix_and_extra_bytes() -> Result<()> {
    // Use the real common inference input bytes at different boundaries,
    // including a zero with only the sign bit changed.
    let data = b"What is 17 times 23? Answer with the number only.\0\0";
    let mut buf = [0u8; 7];
    compare(&mut &data[..], data, &mut buf)?;
    for i in [0, 7, 21, data.len() - 1] {
        let mut changed = *data;
        changed[i] ^= 128;
        assert!(compare(&mut &data[..], &changed, &mut buf).is_err());
    }
    let short = compare(&mut &data[..data.len() - 1], data, &mut buf);
    assert!(short.is_err_and(|e| e.to_string().contains("INCONCLUSIVE")));
    let mut longer = &b"END!"[..];
    assert!(eof(&mut longer).is_err());
    assert!(eof(&mut &b"EN"[..]).is_err());
    eof(&mut &b"END"[..])?;
    Ok(())
}

#[test]
fn pp4_split_parts_preserve_all_lengths() -> Result<()> {
    assert_eq!(shapes(&[52, 4097, 17052])?, Part::Short);
    assert_eq!(shapes(&[60064])?, Part::Long);
    assert!(shapes(&[52, 4097]).is_err());
    assert!(shapes(&[59999]).is_err());
    assert!(shapes(&[52, 4096, 17052]).is_err());
    assert_eq!(committed_bytes(16), 64_546_832 + 16 * (11040 + 2640));
    assert_eq!(committed_bytes(17) - committed_bytes(16), 10400 + 2640);
    Ok(())
}

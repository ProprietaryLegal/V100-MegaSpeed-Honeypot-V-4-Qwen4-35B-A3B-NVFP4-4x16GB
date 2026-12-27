// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use std::io::Cursor;

#[test]
fn pp4_positions_at_page_edges_and_reset() -> Result<()> {
    let p = step(&[17, 23], 0, 262144)?;
    assert_eq!(p.reset_state_slots, [0]);
    assert_eq!(p.slot_mapping, [0, 1]);
    assert_eq!(p.logit_token_indices, [1]);
    assert_eq!(p.query_start_loc, [0, 2]);
    let d = step(&[248319], 16, 262144)?;
    assert!(d.is_pure_decode && d.reset_state_slots.is_empty());
    assert_eq!(d.positions, [16]);
    assert_eq!(d.slot_mapping, [16]);
    assert_eq!(d.seq_lens, [17]);
    assert_eq!(d.block_table, [0, 1]);
    let last = step(&[0; 8], 262136, 262144)?;
    assert_eq!(last.max_blocks_per_seq, 16384);
    assert_eq!(last.block_table.last(), Some(&16383));
    assert_eq!(last.slot_mapping.last(), Some(&262143));
    assert!(step(&[1], 262144, 262144).is_err());
    assert!(step(&[1], usize::MAX, 262144).is_err());
    for input in [&[][..], &[-1], &[248320], &[0; 4097]] {
        assert!(step(input, 0, 262144).is_err());
    }
    Ok(())
}

#[test]
fn pp4_compare_requires_every_byte_and_eof() -> Result<()> {
    // FP16 1, minus zero and -1 in little endian, including the sign bit of zero.
    let actual = [0, 60, 0, 128, 0, 188];
    let mut reader = Cursor::new([0x00, 0x3c, 0x00, 0x80, 0x00, 0xbc]);
    compare(&mut reader, &actual)?;
    eof(&mut reader)?;
    assert!(compare(&mut Cursor::new([0, 60, 0, 0, 0, 188]), &actual).is_err());
    assert!(compare(&mut Cursor::new([0, 60, 0, 128, 0]), &actual).is_err());
    assert!(eof(&mut Cursor::new([1])).is_err());
    Ok(())
}

#[test]
fn pp4_rejects_missing_or_empty_witnesses() -> Result<()> {
    let bytes = vec![1; 20_488];
    witness(0, 10, 1, &bytes)?;
    assert!(witness(1, 10, 1, &bytes).is_err());
    assert!(witness(2, 32, 2, &bytes).is_err());
    assert!(witness(3, 40, 1, &bytes).is_err());
    for r in [0..16384, 16384..20480, 20480..20488] {
        let mut bad = bytes.clone();
        bad[r].fill(0);
        assert!(witness(1, 21, 1, &bad).is_err());
    }
    Ok(())
}

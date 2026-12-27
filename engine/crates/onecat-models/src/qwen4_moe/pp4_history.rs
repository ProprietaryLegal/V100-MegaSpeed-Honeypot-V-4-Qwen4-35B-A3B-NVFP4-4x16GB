// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Capture the current sequence after a completed prefill
//! or after pp4_after_commit materializes the winning GDN prefix.
//! No rejected slots, replay banks,
//! page padding, allocations on device or reads from a different rank.
use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session, mem};
use onecat_plan::qwen4_pp::CUTS;

use super::{Qwen4MoeRank, layer_range};
use crate::blocks::gdn_pool::GdnSlotMapper;
use crate::qwen4_moe::types::Qwen4AttnBlock;

#[derive(Clone, Copy)]
struct Slots {
    logical: usize,
    physical: usize,
}

// Global layer numbers in the wire format. The corresponding local storage
// index comes from the very same layer descriptor the forward kernel reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    PleConv,
    Ngram,
    GdnConv(usize),
    Ssm(usize),
    RawK(usize),
}

impl Field {
    fn bytes(self) -> usize {
        match self {
            Self::PleConv => 8192 * 9 * 2,
            Self::Ngram => 2 * size_of::<i64>(),
            Self::GdnConv(_) => 8192 * 3 * 2,
            Self::Ssm(_) => 32 * 128 * 128 * 4,
            Self::RawK(_) => 4 * 128 * 2,
        }
    }

    fn offset(self, slots: Slots, capacity: usize) -> Result<usize> {
        let slot = match self {
            Self::GdnConv(_) | Self::Ssm(_) => slots.physical,
            Self::RawK(_) | Self::PleConv => slots.logical,
            Self::Ngram => bail!("PLE token history is on the host"),
        };
        ensure!(
            slot < capacity / self.bytes(),
            "missing PP4 history {self:?} slot {slot}"
        );
        Ok(slot * self.bytes())
    }

    fn buffer(self, rank: &Qwen4MoeRank, start: usize) -> Result<&DeviceBuffer> {
        let sh = &rank.shared;
        let layer = |global: usize| {
            sh.layers
                .get(global - start)
                .map(|l| &l.attn)
                .with_context(|| format!("missing PP4 history layer {global}"))
        };
        let (buffer, stride) = match self {
            Self::PleConv => {
                let ple = sh.ple.as_ref().context("missing PLE history")?;
                (&ple.conv_state, ple.conv_slot_bytes)
            }
            Self::Ngram => bail!("PLE token history is on the host"),
            Self::GdnConv(i) | Self::Ssm(i) => {
                let Qwen4AttnBlock::Gdn(gdn) = layer(i)? else {
                    bail!("expected GDN at PP4 layer {i}");
                };
                let pool = &sh.gdn_pool;
                let state = pool
                    .layers
                    .get(gdn.gdn_state_idx)
                    .context("missing GDN history")?;
                if matches!(self, Self::GdnConv(_)) {
                    (&state.conv_state, pool.conv_slot_bytes)
                } else {
                    (&state.ssm_state, pool.ssm_slot_bytes)
                }
            }
            Self::RawK(i) => {
                let Qwen4AttnBlock::FullOrQsa(attn) = layer(i)? else {
                    bail!("expected QSA at PP4 layer {i}");
                };
                ensure!(attn.indexer.is_some(), "missing QSA index at layer {i}");
                let ring = sh
                    .qsa_raw_k_rings
                    .get(attn.kv_layer_idx)
                    .context("missing QSA history")?;
                (ring, sh.qsa_ring_slot_bytes)
            }
        };
        ensure!(
            stride == self.bytes(),
            "wrong {self:?} history stride {stride}"
        );
        Ok(buffer)
    }
}

fn fields(range: Range<usize>) -> Vec<Field> {
    let mut order = Vec::with_capacity(2 * range.len() + 2);
    if range.start == 0 {
        order.extend([Field::PleConv, Field::Ngram]);
    }
    for i in range {
        if i % 4 == 3 {
            order.push(Field::RawK(i));
        } else {
            order.extend([Field::GdnConv(i), Field::Ssm(i)]);
        }
    }
    order
}

fn wire_bytes(range: Range<usize>) -> usize {
    fields(range).into_iter().map(Field::bytes).sum()
}

/// Per-chunk byte count for one PP4 stage in a TP1 history observation.
pub fn history_bytes(stage: usize) -> Result<usize> {
    ensure!(stage < 4, "invalid PP4 history stage {stage}");
    Ok(wire_bytes(CUTS[stage]..CUTS[stage + 1]))
}

fn decode_pair(bytes: &[u8]) -> Result<[i64; 2]> {
    let (first, second) = bytes
        .split_at_checked(8)
        .context("missing PP4 ngram history")?;
    Ok([
        i64::from_le_bytes(first.try_into()?),
        i64::from_le_bytes(second.try_into()?),
    ])
}

// A new generation always starts on its first logical slot. Never reset a
// previous winner or let acquire_or_reset evict a different live sequence.
fn restore_slots(
    map: &mut GdnSlotMapper,
    logical: i32,
    range: Range<usize>,
    len: usize,
) -> Result<Slots> {
    let end = logical.checked_add(9).context("PP4 slot overflow")?;
    ensure!(
        wire_bytes(range) == len,
        "invalid PP4 recurrent snapshot length {len}"
    );
    ensure!(
        logical >= 0
            && logical % 9 == 0
            && end as usize <= map.logical_usable()
            && (logical..end).all(|s| map.translate(s) == -1)
            && map.free_phys_count() > 0,
        "PP4 restore needs a free generation at slot {logical}"
    );
    let physical = usize::try_from(map.acquire_or_reset(logical))?;
    ensure!(
        physical < map.phys_dummy() as usize,
        "invalid PP4 restore slot"
    );
    Ok(Slots {
        logical: logical as usize,
        physical,
    })
}

impl Qwen4MoeRank {
    /// Restore onto a fresh PP4 generation whose KV, completed index rows
    /// and draft pages remain resident. The four raw keys also cover a cut
    /// inside an unfinished index group. The next input must not reset it.
    pub fn pp4_restore_history(
        &mut self,
        sess: &Session,
        logical: i32,
        bytes: &[u8],
    ) -> Result<()> {
        let sh = &self.shared;
        let range = layer_range(&sh._arena, CUTS[4])?;
        ensure!(
            sh._arena.header.pp_size == 4
                && sh.tp_size == 1
                && sh.layers.len() == range.len()
                && (range.start == 0) == sh.ple.is_some()
                && sh.gdn_pool.verify_replay_enabled(),
            "invalid PP4 restore owner"
        );
        let slots = {
            let mut map = sh
                .gdn_pool
                .mapper
                .lock()
                .map_err(|_| anyhow::anyhow!("PP4 recurrent slot map poisoned"))?;
            restore_slots(&mut map, logical, range.clone(), bytes.len())?
        };
        let stream = sess.compute_stream();
        let mut offset = 0;
        let copy = fields(range.clone())
            .into_iter()
            .try_for_each(|field| -> Result<()> {
                let end = offset + field.bytes();
                let src = &bytes[offset..end];
                if field == Field::Ngram {
                    let ple = sh.ple.as_ref().context("missing PLE history")?;
                    ensure!(
                        slots.logical < ple.ngram_ctx.len(),
                        "missing PLE ngram slot"
                    );
                    ple.set_ctx(logical, decode_pair(src)?);
                } else {
                    let buf = field.buffer(self, range.start)?;
                    let dst = DeviceMutPtr::from_buf_offset(buf, field.offset(slots, buf.len())?);
                    mem::memcpy_h2d_slice_async(dst, src, stream)
                        .with_context(|| format!("restoring PP4 history {field:?}"))?;
                }
                offset = end;
                Ok(())
            });
        // The caller retains the source until all queued transfers finish,
        // even when a later field failed. A failed restore retires the rank.
        copy.and(mem::stream_sync(stream))
    }

    /// TP1 yields all four regions concatenated. A stage yields only its
    /// own region. Call on the owner thread before it advances this chat.
    pub fn pp4_history(&self, sess: &Session, logical: i32) -> Result<Vec<u8>> {
        let sh = &self.shared;
        let range = layer_range(&sh._arena, CUTS[4])?;
        let pool = &sh.gdn_pool;
        ensure!(
            sh.tp_size == 1
                && sh.layers.len() == range.len()
                && (range.start == 0) == sh.ple.is_some()
                && (logical as usize) < pool.usable_slots,
            "invalid PP4 history owner"
        );
        let physical = pool
            .map_logical_slots_to_phys(&[logical])?
            .first()
            .copied()
            .context("missing mapped PP4 history slot")? as usize;
        ensure!(
            physical < pool.phys_usable_slots,
            "unmapped PP4 history slot {logical}"
        );
        let slots = Slots {
            logical: logical as usize,
            physical,
        };
        let stream = sess.compute_stream();
        let mut bytes = vec![0u8; wire_bytes(range.clone())];
        let mut offset = 0;
        let copy = fields(range.clone())
            .into_iter()
            .try_for_each(|field| -> Result<()> {
                let end = offset + field.bytes();
                let dst = &mut bytes[offset..end];
                if field == Field::Ngram {
                    let ple = sh.ple.as_ref().context("missing PLE history")?;
                    ensure!(
                        slots.logical < ple.ngram_ctx.len(),
                        "missing PLE ngram slot"
                    );
                    let [first, second] = ple.ctx_at(logical);
                    dst[..8].copy_from_slice(&first.to_le_bytes());
                    dst[8..].copy_from_slice(&second.to_le_bytes());
                } else {
                    let buffer = field.buffer(self, range.start)?;
                    let src =
                        DevicePtr::from_buf_offset(buffer, field.offset(slots, buffer.len())?);
                    mem::memcpy_d2h_slice_async(dst, src, stream)
                        .with_context(|| format!("reading PP4 history {field:?}"))?;
                }
                offset = end;
                Ok(())
            });
        // Keep the destination alive until all submitted copies finish,
        // including when a later field fails validation or submission.
        copy.and(mem::stream_sync(stream))?;
        ensure!(offset == bytes.len(), "incomplete PP4 history observation");
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp4_restore_requires_exact_history_and_a_free_generation() -> Result<()> {
        // Stage 0 has eight recurrent layers and two raw quartets.
        let bytes = 8 * (49152 + 2097152) + 147456 + 16 + 2 * 1024;
        let mut map = GdnSlotMapper::new(40, 2, 0);
        let busy = map.acquire_or_reset(7);
        assert!(restore_slots(&mut map, 0, 0..10, bytes).is_err());
        for wrong in [bytes - 1, bytes + 1, 0] {
            assert!(restore_slots(&mut map, 9, 0..10, wrong).is_err());
        }
        assert_eq!(map.free_phys_count(), 1);
        let next = restore_slots(&mut map, 9, 0..10, bytes)?;
        assert_eq!(next.logical, 9);
        assert_ne!(next.physical, busy as usize);
        assert!(restore_slots(&mut map, 18, 0..10, bytes).is_err());
        assert_eq!(map.translate(7), busy);
        assert_eq!(map.translate(9), next.physical as i32);
        assert_eq!(map.release_logical(7), Some(busy));
        assert_eq!(
            restore_slots(&mut map, 0, 0..10, bytes)?.physical,
            busy as usize
        );
        Ok(())
    }

    #[test]
    fn pp4_restore_preserves_ngram_order_and_width() -> Result<()> {
        // First two prompt IDs of the long lighthouse question on P.
        let words = [248045i64.to_le_bytes(), 846i64.to_le_bytes()].concat();
        assert_eq!(decode_pair(&words)?, [248045, 846]);
        assert!(decode_pair(&words[1..]).is_err());
        Ok(())
    }

    #[test]
    fn pp4_history_every_live_layer_and_slot_byte() -> Result<()> {
        // Real pack. Each of 32 value heads owns 128 × 128 FP32 values.
        // Q/K use 16 heads apiece, V uses 32. Keep the last three QKV rows.
        let gdn = (16 + 16 + 32) * 128 * 3 * 2 + 32 * 128 * 128 * 4;
        let qsa = 4 * 128 * 2;
        let ple = 8192 * 9 * 2 + 2 * 8;
        assert_eq!(history_bytes(0)?, ple + gdn * 8 + qsa * 2);
        assert_eq!(history_bytes(1)?, gdn * 8 + qsa * 3);
        assert_eq!(history_bytes(2)?, gdn * 8 + qsa * 3);
        assert_eq!(history_bytes(3)?, gdn * 6 + qsa * 2);
        assert!(history_bytes(4).is_err());
        assert!(history_bytes(usize::MAX).is_err());
        assert_eq!(wire_bytes(0..40), 64_546_832);
        Ok(())
    }

    #[test]
    fn pp4_history_tp1_order_includes_qsa_at_both_sides_of_a_cut() {
        // At the real cuts, QSA layers are 3,7 / 11,15,19 / 23,27,31 / 35,39.
        let parts = [0..10, 10..21, 21..32, 32..40];
        let joined: Vec<_> = parts.into_iter().flat_map(fields).collect();
        let mut expected = vec![Field::PleConv, Field::Ngram];
        for layer in 0..40 {
            if [3, 7, 11, 15, 19, 23, 27, 31, 35, 39].contains(&layer) {
                expected.push(Field::RawK(layer));
            } else {
                expected.extend([Field::GdnConv(layer), Field::Ssm(layer)]);
            }
        }
        assert_eq!(joined, expected);
        assert_eq!(fields(0..40), expected);
    }

    #[test]
    fn pp4_history_rotated_gdn_uses_physical_slot_only_for_gdn() -> Result<()> {
        let slots = Slots {
            logical: 7,
            physical: 2,
        };
        assert_eq!(Field::GdnConv(0).offset(slots, 5 * 49152)?, 98304);
        assert_eq!(Field::Ssm(0).offset(slots, 5 * 2097152)?, 4194304);
        assert_eq!(Field::PleConv.offset(slots, 13 * 147456)?, 7 * 147456);
        assert_eq!(Field::RawK(3).offset(slots, 13 * 1024)?, 7168);
        assert!(Field::RawK(3).offset(slots, 8191).is_err());
        assert!(Field::GdnConv(0).offset(slots, 2 * 49152).is_err());
        Ok(())
    }
}

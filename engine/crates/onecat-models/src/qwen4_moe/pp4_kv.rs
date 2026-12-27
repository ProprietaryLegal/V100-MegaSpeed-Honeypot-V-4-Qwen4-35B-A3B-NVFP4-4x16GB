// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Byte snapshots for the eager chunk proof. Nothing is allocated on device.
//! Main KV grows by one row per token, the index by one per completed quartet.
//! The drafter can use a ring or ordinary pages. Its snapshot always runs
//! oldest first over the same logical window.
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, Session, mem};
use onecat_plan::{KvCodecKind, QsaIndexMode, qwen4_pp::CUTS};

use super::{Qwen4MoeRank, layer_range};
use crate::StepInput;
use crate::qwen4_moe::{buffers::df_kv_buffer_layout, dflash2_ring::Layout};

const PAGE: usize = 16;
const WINDOW: usize = 2048;
const DRAFT_LAYERS: usize = 5;
const MAIN_ROW: usize = 2 * 256;
const DRAFT_ROW: usize = 2 * 128;
const SCALES: usize = 2 * size_of::<f32>();
const INDEX: usize = 128 * 2;

struct Snapshot {
    layers: Range<usize>,
    tokens: Range<usize>,
    groups: Range<usize>,
    draft: usize,
}

impl Snapshot {
    fn new(stage: usize, pos: usize, rows: usize, last: bool) -> Result<Self> {
        ensure!(
            stage < 4 && (1..=4096).contains(&rows) && pos <= 262144 - rows,
            "invalid PP4 KV snapshot stage={stage} start={pos} rows={rows}"
        );
        // Full attention is at every fourth layer starting at layer 3.
        let layers = CUTS[stage] / 4..CUTS[stage + 1] / 4;
        let start = if last { 0 } else { pos };
        let end = pos + rows;
        Ok(Self {
            layers,
            tokens: start..end,
            groups: start / 4..end / 4,
            draft: if stage == 3 { end.min(WINDOW) } else { 0 },
        })
    }

    fn bytes(&self) -> usize {
        self.layers.len()
            * (self.tokens.len() * 2 * (MAIN_ROW + SCALES) + self.groups.len() * INDEX)
            + self.draft * DRAFT_LAYERS * 2 * (DRAFT_ROW + SCALES)
    }
}

/// Bytes for this chunk's main KV writes and live draft window. The last
/// snapshot rechecks the entire prompt including all earlier pages.
pub fn kv_bytes(stage: usize, pos: usize, rows: usize, last: bool) -> Result<usize> {
    Ok(Snapshot::new(stage, pos, rows, last)?.bytes())
}

fn draft_spans(
    ring: Option<Layout>,
    slot: usize,
    first: usize,
    end: usize,
) -> Result<[Range<usize>; 2]> {
    ensure!((1..=262144).contains(&end), "invalid draft window end");
    let start = end.saturating_sub(WINDOW);
    let Some(layout) = ring else {
        let stop = first.checked_add(end).context("draft offset overflow")?;
        return Ok([first + start..stop, 0..0]);
    };
    ensure!(layout.window == WINDOW, "unexpected draft window");
    // The extra physical pages hold speculative writes. They contribute to
    // the wrap modulus but are never copied as extra history.
    let capacity = WINDOW + layout.spare();
    let slots = (layout.blocks() - 1) * PAGE / capacity;
    ensure!(slot < slots, "draft slot outside ring");
    let base = slot * capacity;
    let offset = start % capacity;
    let before_wrap = (capacity - offset).min(end - start);
    let after_wrap = end - start - before_wrap;
    Ok([
        base + offset..base + offset + before_wrap,
        base..base + after_wrap,
    ])
}

#[derive(Default)]
struct Reads<'a> {
    parts: Vec<(&'a DeviceBuffer, Range<usize>)>,
    len: usize,
}

impl<'a> Reads<'a> {
    fn rows(
        &mut self,
        buf: &'a DeviceBuffer,
        base: usize,
        rows: &Range<usize>,
        width: usize,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let start = base + rows.start * width;
        let end = base + rows.end * width;
        ensure!(end <= buf.len(), "PP4 KV snapshot extends past allocation");
        self.parts.push((buf, start..end));
        self.len += end - start;
        Ok(())
    }

    fn collect(self, sess: &Session, len: usize) -> Result<Vec<u8>> {
        ensure!(len > 0 && len == self.len, "incomplete PP4 KV snapshot");
        let stream = sess.compute_stream();
        let mut bytes = vec![0; len];
        let mut next = 0;
        let copy = self.parts.into_iter().try_for_each(|(buf, span)| {
            let end = next + span.len();
            let src = DevicePtr::from_buf_offset(buf, span.start);
            let result = mem::memcpy_d2h_slice_async(&mut bytes[next..end], src, stream);
            next = end;
            result
        });
        // Keep the destination alive through all submitted transfers even
        // if a later enqueue reports an error.
        mem::stream_sync(stream)?;
        copy?;
        Ok(bytes)
    }
}

impl Qwen4MoeRank {
    pub fn pp4_kv(
        &self,
        sess: &Session,
        stage: usize,
        input: &StepInput,
        last: bool,
    ) -> Result<Vec<u8>> {
        let sh = &self.shared;
        let kv = &sh.kv_arena;
        let rows = usize::try_from(input.num_tokens)?;
        let end = usize::try_from(input.max_kv_len)?;
        let pos = end
            .checked_sub(rows)
            .context("negative PP4 snapshot start")?;
        let snap = Snapshot::new(stage, pos, rows, last)?;
        let range = layer_range(&sh._arena, CUTS[4])?;
        ensure!(
            (range.start == CUTS[stage] && range.end == CUTS[stage + 1] || range.len() == CUTS[4])
                && sh.tp_size == 1
                && sh.tiered_kv.is_none()
                && kv.dcp_size == 1
                && kv.kv_codec_kind == KvCodecKind::Int8PerTokenHead
                && kv.block_size == PAGE as i32
                && kv.head_dim == 256
                && kv.local_kv_heads == 2
                && kv.data_bytes_per_block == PAGE * MAIN_ROW
                && kv.scale_bytes_per_block == PAGE * SCALES
                && sh.qsa_index.mode() == QsaIndexMode::ReplicatedFp16
                && sh.qsa_index.block_bytes() == PAGE / 4 * INDEX
                && kv.layers.len() == range.end / 4 - range.start / 4
                && sh.k_idx_caches.len() == kv.layers.len(),
            "expected PP4 stage {stage} with two INT8 KV heads and replicated FP16 index"
        );
        let first_page = usize::try_from(*input.block_table.first().context("missing PP4 page")?)?;
        let first = first_page * PAGE;
        ensure!(
            input.num_seqs == 1
                && input.seq_lens == [input.max_kv_len]
                && input.block_table.len() == end.div_ceil(PAGE)
                && first_page + input.block_table.len() <= kv.usable_blocks
                && input
                    .block_table
                    .iter()
                    .enumerate()
                    .all(|(i, &page)| page as usize == first_page + i)
                && input.slot_mapping.len() == rows
                && input
                    .slot_mapping
                    .iter()
                    .enumerate()
                    .all(|(i, &token)| token as usize == first + pos + i),
            "PP4 snapshot requires one contiguous live page range"
        );
        let mut reads = Reads::default();
        let tokens = first + snap.tokens.start..first + snap.tokens.end;
        let groups = first / 4 + snap.groups.start..first / 4 + snap.groups.end;
        for global in snap.layers.clone() {
            let i = global - range.start / 4;
            let layer = &kv.layers[i];
            for (data, scales) in [
                (&layer.k_cache, layer.k_scales.as_ref()),
                (&layer.v_cache, layer.v_scales.as_ref()),
            ] {
                reads.rows(data, 0, &tokens, MAIN_ROW)?;
                reads.rows(scales.context("missing INT8 scales")?, 0, &tokens, SCALES)?;
            }
            reads.rows(&sh.k_idx_caches[i], 0, &groups, INDEX)?;
        }
        if snap.draft > 0 {
            let df = self.dflash2_ref()?;
            let d = &df.shared;
            let &[slot] = input.mtp_seq_slots.as_slice() else {
                anyhow::bail!("missing PP4 draft slot");
            };
            let slot = usize::try_from(slot)?;
            let ring = df.ring.as_ref().map(|r| r.layout);
            ensure!(
                slot < d.max_batch
                    && d.sliding_window == WINDOW as i32
                    && d.is_causal
                    && d.num_layers == DRAFT_LAYERS
                    && d.local_kv_heads == 2
                    && d.head_dim == 128
                    && d.kv_codec_kind == KvCodecKind::Int8PerTokenHead
                    && d.k_caches.len() == DRAFT_LAYERS
                    && d.v_caches.len() == DRAFT_LAYERS
                    && d.kv_blocks == ring.map_or(kv.total_blocks, |r| r.blocks()),
                "unexpected PP4 draft cache layout"
            );
            let spans = draft_spans(ring, slot, first, end)?;
            let (size, scales, _) = df_kv_buffer_layout(d.kv_blocks, PAGE, 2, 128, d.kv_codec_kind);
            for buf in d.k_caches.iter().chain(&d.v_caches) {
                ensure!(size == buf.len(), "incomplete draft KV allocation");
                for (base, width) in [(0, DRAFT_ROW), (scales, SCALES)] {
                    for span in &spans {
                        reads.rows(buf, base, span, width)?;
                    }
                }
            }
        }
        reads.collect(sess, snap.bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pp4_kv_counts_only_populated_rows_and_complete_index_groups() -> Result<()> {
        // Each main layer uses 2 x (2 x 256 INT8 + 2 FP32) per row
        // and 128 FP16 entries per group of four. Draft is 5 layers,
        // 2 x (2 x 128 INT8 + 2 FP32) each, for the latest 2048 rows.
        assert_eq!(kv_bytes(0, 0, 1, true)?, 2 * 1040);
        assert_eq!(kv_bytes(1, 0, 3, false)?, 3 * 3 * 1040);
        assert_eq!(kv_bytes(2, 3, 1, false)?, 3 * (1040 + 256));
        assert_eq!(kv_bytes(3, 0, 4, true)?, 2 * 4416 + 4 * 2640);
        assert_eq!(kv_bytes(3, 4096, 1, false)?, 2 * 1040 + 2048 * 2640);
        assert_eq!(
            kv_bytes(3, 4096, 1, true)?,
            2 * (4096 * 1104 + 1040) + 2048 * 2640
        );
        let mut full = 0;
        for stage in 0..4 {
            full += kv_bytes(stage, 57344, 2656, true)?;
        }
        assert_eq!(full, 60000 * 11040 + 2048 * 2640);
        for (stage, pos, rows) in [
            (4, 0, 1),
            (0, 0, 0),
            (0, 0, 4097),
            (2, 262144, 1),
            (0, usize::MAX, 1),
        ] {
            assert!(kv_bytes(stage, pos, rows, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn pp4_kv_reads_draft_planes_in_logical_order() -> Result<()> {
        // UPSTREAM ring = 130 physical pages of 16 tokens per slot.
        // The first 32 positions in a full slot are outside the window.
        let ring = Layout::new(2048, 16, 3, 7).context("missing draft ring")?;
        assert_eq!(draft_spans(Some(ring), 0, 0, 17)?, [0..17, 0..0]);
        assert_eq!(draft_spans(Some(ring), 0, 0, 2080)?, [32..2080, 0..0]);
        assert_eq!(
            draft_spans(Some(ring), 1, 64, 2081)?,
            [2113..4160, 2080..2081]
        );
        assert_eq!(draft_spans(Some(ring), 0, 0, 4096)?, [2048..2080, 0..2016]);
        assert_eq!(draft_spans(None, 1, 64, 4096)?, [2112..4160, 0..0]);
        assert!(draft_spans(Some(ring), 3, 0, 1).is_err());
        assert!(draft_spans(Some(ring), 0, 0, 0).is_err());
        Ok(())
    }
}

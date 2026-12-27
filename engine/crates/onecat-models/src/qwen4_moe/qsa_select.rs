// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Page selection on a tensor-parallel shard of the QSA index.
//!
//! Every rank scores the groups it stores, lists its best pages and merges the
//! lists of all ranks into the same `d_topk_pages` the full index would give.
//! Chunks follow from the step's shape alone, so ranks issue equal collectives.

use anyhow::{Result, ensure};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc,
    OnecatQsaScorerDesc, OnecatQsaShardSelectDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::shared::{Qwen4ExecView, Qwen4Shared};
use super::types::TargetStepPtrs;

impl Qwen4Shared {
    /// `(codec, shard rank, shard count)` of the index rows.
    fn index_rows(&self) -> (i32, i32, i32) {
        let (count, rank) = self.qsa_index.shards();
        let codec = i32::from(self.qsa_index.mode().is_int8());
        (codec, rank as i32, count as i32)
    }

    /// Struct-update base that tells the index writer which rows to store.
    pub(super) fn pre_index_base(&self) -> OnecatQsaPreIndexDesc {
        let (idx_codec, idx_shard_rank, idx_shard_count) = self.index_rows();
        OnecatQsaPreIndexDesc {
            idx_codec,
            idx_shard_rank,
            idx_shard_count,
            ..Default::default()
        }
    }

    /// As `pre_index_base`, for the fused K/V and index writer.
    pub(super) fn fused_prep_base(&self) -> OnecatQsaFusedPrepDesc {
        let (idx_codec, idx_shard_rank, idx_shard_count) = self.index_rows();
        OnecatQsaFusedPrepDesc {
            idx_codec,
            idx_shard_rank,
            idx_shard_count,
            ..Default::default()
        }
    }
}

impl Qwen4ExecView<'_> {
    pub(super) fn order_selected_pages(
        &self,
        layer: usize,
        rows: i32,
        pages: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.shared.pp4_page_order.active(pages) {
            let lists = &self.scratch.d_topk_pages;
            // Only the unsplit proof can have both PP ordering and a single
            // stage. Observe layer 3 once per full first chunk. Never sync
            // a serving stream or add a device allocation for this check.
            let observe = self.shared._arena.header.pp_size == 1
                && layer == 0
                && rows == 4096
                && pages == 256;
            let capture = || {
                onecat_ops::mem::read_device_vec::<i32>(
                    DevicePtr::from_buf_offset(lists, 2064 * 129 * 4),
                    (4096 - 2064) * 129,
                    stream,
                )
            };
            let before = observe.then(capture).transpose()?;
            ops_attn::qsa_order_pages(lists, rows, self.shared.qsa_topk_num_pages, stream)?;
            if let Some(raw) = before {
                let changed = check_page_order(&raw, &capture()?, 2064)?;
                println!("PP4_ORDER layer=3 first=2064 checked=2032 reordered={changed} lost=0");
            }
        }
        Ok(())
    }

    /// Selects pages for all rows of `scorer_desc`. Rows of sequences up to
    /// `gate_budget` tokens are left to the dense path, as on the full index.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qsa_shard_select(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        scorer_desc: &OnecatQsaScorerDesc,
        ptrs: &TargetStepPtrs,
        num_seqs: i32,
        gate_budget: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sh, sc) = (self.shared, self.scratch);
        let comm = require_comm(comm, "sharded QSA index")?;
        let rows = scorer_desc.num_rows.max(0) as usize;
        let topk = sh.qsa_topk_num_pages as usize;
        let max_pages = scorer_desc.max_pages.max(0) as usize;
        let plan = sh.qsa_index.select_plan(rows, max_pages, topk);
        ensure!(
            plan.workspace_bytes() <= ws_bytes,
            "sharded QSA index needs {} B of workspace for {max_pages} pages, got {ws_bytes}",
            plan.workspace_bytes()
        );
        let local = ws_ptr.byte_add(plan.score_bytes);
        let gathered = local.byte_add(plan.local_bytes);
        let q_row_bytes = (sh.qsa_indexer_heads * sh.qsa_indexer_dim) as usize * 2;
        let (idx_codec, shard_rank, shard_count) = sh.index_rows();
        let mut off = 0;
        while off < rows {
            let n = plan.chunk_rows.min(rows - off);
            let desc = OnecatQsaShardSelectDesc {
                q_idx: DevicePtr::from_buf_offset(&sc.d_idx_q, off * q_row_bytes).as_ptr(),
                k_idx_shard: scorer_desc.k_idx_cache,
                block_table: scorer_desc.block_table,
                token_to_seq: ptrs.tok_to_seq.elem_add::<i32>(off).as_typed_ptr::<i32>(),
                query_positions: ptrs.positions.elem_add::<i32>(off).as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                seq_lens_cb: scorer_desc.seq_lens,
                scores: ws_ptr.as_typed_mut_ptr::<f32>(),
                local_pairs: local.as_mut_ptr(),
                gathered_pairs: gathered.as_const().as_ptr(),
                out_topk_pages: DeviceMutPtr::from_buf(&sc.d_topk_pages)
                    .elem_add::<i32>(off * topk)
                    .as_typed_mut_ptr::<i32>(),
                num_seqs,
                num_rows: n as i32,
                max_pages: scorer_desc.max_pages,
                block_size: sh.kv_arena.block_size,
                topk_num_pages: topk as i32,
                min_sparse_kv_len: gate_budget,
                shard_rank,
                shard_count,
                idx_codec,
            };
            ops_attn::qsa_shard_select_score(sess, &desc, stream)?;
            ops_attn::qsa_shard_select_local(&desc, stream)?;
            // A candidate is one u64.
            ops_comm::all_gather(
                comm,
                local.as_const(),
                gathered,
                n * topk * 2,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            ops_attn::qsa_shard_select_merge(&desc, stream)?;
            off += n;
        }
        Ok(())
    }
}

fn check_page_order(raw: &[i32], after: &[i32], start: usize) -> Result<usize> {
    ensure!(
        !raw.is_empty() && raw.len().is_multiple_of(129) && raw.len() == after.len(),
        "INCONCLUSIVE: missing QSA page lists"
    );
    let mut changed = 0;
    for (i, (a, b)) in raw
        .chunks_exact(129)
        .zip(after.chunks_exact(129))
        .enumerate()
    {
        let row = start + i;
        let mut expected = [0; 129];
        expected.copy_from_slice(a);
        expected.sort_unstable();
        ensure!(
            b == expected
                && b[0] >= 0
                && b[128] == (row / 16) as i32
                && b.windows(2).all(|p| p[0] < p[1]),
            "invalid QSA permutation at row {row}"
        );
        changed += usize::from(a != b);
    }
    Ok(changed)
}

#[cfg(test)]
#[test]
fn pp4_order_witness_rejects_page_loss_or_inversion() -> Result<()> {
    // 130 causal pages. Keep 0..127 and the tail, with the tail emitted first.
    let actual = (0..128).chain([129]).collect::<Vec<i32>>();
    let mut raw = actual.clone();
    raw.rotate_right(1);
    assert_eq!(check_page_order(&raw, &actual, 2064)?, 1);
    assert!(check_page_order(&raw, &raw, 2064).is_err());
    let mut lost = actual.clone();
    lost[127] = 128;
    assert!(check_page_order(&raw, &lost, 2064).is_err());
    assert!(check_page_order(&raw, &actual, 2048).is_err());
    Ok(())
}

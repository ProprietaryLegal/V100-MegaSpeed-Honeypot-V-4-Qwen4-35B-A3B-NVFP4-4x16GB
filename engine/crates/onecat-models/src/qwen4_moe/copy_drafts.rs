// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A sparse host override for the same ID buffer consumed by scatter, PLE and verification.
use super::DFlash2State;
use crate::CopyDraft;
use anyhow::{Result, ensure};
use onecat_ops::{DeviceMutPtr, OnecatStream, mem as ops_mem};

pub(super) enum Proposal<'a> {
    Model,
    Mixed(&'a [CopyDraft]),
    All(&'a [CopyDraft]),
}

impl<'a> Proposal<'a> {
    pub(super) fn plan(rows: &'a [CopyDraft], live: usize, k: usize, vocab: i32) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self::Model);
        }
        ensure!(
            rows.windows(2).all(|r| r[0].row < r[1].row)
                && rows.iter().all(|r| r.row < live
                    && r.ids.len() == k
                    && r.ids.iter().all(|&id| (0..vocab).contains(&id))),
            "invalid chat proposal row, token or width"
        );
        Ok(if rows.len() == live {
            Self::All(rows)
        } else {
            Self::Mixed(rows)
        })
    }

    pub(super) fn needs_model(&self) -> bool {
        !matches!(self, Self::All(_))
    }

    fn transfer(
        &self,
        host: &mut [i32],
        k: usize,
        mut send: impl FnMut(usize, &[i32]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Model => Ok(()),
            Self::Mixed(rows) => {
                for r in *rows {
                    let start = r.row * k;
                    let dst = &mut host[start..start + k];
                    dst.copy_from_slice(&r.ids);
                    send(start * size_of::<i32>(), dst)?;
                }
                Ok(())
            }
            Self::All(rows) => {
                for (r, dst) in rows.iter().zip(host.chunks_exact_mut(k)) {
                    dst.copy_from_slice(&r.ids);
                }
                // Captured scatter sees all bucket rows, including the dummy rows.
                host[rows.len() * k..].fill(0);
                send(0, host)
            }
        }
    }

    // Same stream as the draft launch. The existing ready event orders the
    // pinned buffer's subsequent reuse for D2H on the PLE copy stream.
    pub(super) fn upload(
        &self,
        df: &mut DFlash2State,
        bucket: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.transfer(&mut df.h_draft_ids[..bucket * k], k, |offset, ids| {
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&df.d_draft_out_ids, offset),
                ids,
                stream,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(row: usize, ids: &[i32]) -> CopyDraft {
        CopyDraft {
            row,
            ids: ids.to_vec(),
        }
    }

    #[test]
    fn copy_drafts_stage_only_live_replacements_and_preserve_width() -> Result<()> {
        for k in [1, 2, 3, 4, 5, 6, 7] {
            let mut pinned = vec![-1; 4 * k];
            let a = vec![21; k];
            let b = vec![49; k];
            let c = vec![37; k];
            let all = [row(0, &a), row(1, &b), row(2, &c)];
            let mut writes = Vec::new();
            let plan = Proposal::plan(&[], 3, k, 50)?;
            assert!(plan.needs_model());
            plan.transfer(&mut pinned, k, |off, ids| {
                writes.push((off, ids.to_vec()));
                Ok(())
            })?;
            assert!(writes.is_empty());
            let plan = Proposal::plan(&all[1..2], 3, k, 50)?;
            assert!(plan.needs_model());
            plan.transfer(&mut pinned, k, |off, ids| {
                writes.push((off, ids.to_vec()));
                Ok(())
            })?;
            assert_eq!(writes, [(k * 4, b.clone())]);
            assert_eq!(pinned, [vec![-1; k], b.clone(), vec![-1; 2 * k]].concat());
            writes.clear();
            let plan = Proposal::plan(&all, 3, k, 50)?;
            assert!(!plan.needs_model());
            plan.transfer(&mut pinned, k, |off, ids| {
                writes.push((off, ids.to_vec()));
                Ok(())
            })?;
            assert_eq!(writes, [(0, [a, b, c, vec![0; k]].concat())]);
        }
        Ok(())
    }

    #[test]
    fn copy_drafts_reject_bad_offsets_width_and_token_ids() {
        for bad in [
            vec![row(3, &[4])],
            vec![row(1, &[4]), row(1, &[5])],
            vec![row(2, &[4]), row(0, &[5])],
            vec![row(1, &[4, 5])],
            vec![row(0, &[-1])],
            vec![row(2, &[50])],
        ] {
            assert!(Proposal::plan(&bad, 3, 1, 50).is_err());
        }
    }
}

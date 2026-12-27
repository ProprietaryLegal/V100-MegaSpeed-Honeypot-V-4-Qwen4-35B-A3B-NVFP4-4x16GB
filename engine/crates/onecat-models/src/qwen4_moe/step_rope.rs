// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where Qwen4 finds its rotary values: a table over the whole context, or with
//! `ONECAT_Q4_STEP_ROPE` the rows of the tokens at hand, computed at the start of each pass on the
//! pass's own stream (so a recorded graph refills them from the positions of its round).

use anyhow::{Context, Result, ensure};
use onecat_ops::attention as ops_attn;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatRopeStepRowsDesc, OnecatStream, Session,
};

use super::shared::Qwen4ExecView;
use super::types::TargetStepPtrs;

/// Everything a rotary row depends on besides its position.
#[derive(Debug, Clone, Copy)]
pub(super) struct RopeSpec {
    /// Rows of the table over the whole context; without an original length YaRN derives from it.
    pub(super) max_position: usize,
    pub(super) rotary_dim: i32,
    pub(super) theta: f64,
    pub(super) yarn_factor: f64,
    pub(super) yarn_original: usize,
}

impl RopeSpec {
    fn row_bytes(&self) -> usize {
        self.rotary_dim as usize * std::mem::size_of::<f32>()
    }
}

/// Rotary values of one model on one card.
pub(super) enum RopeTable {
    /// One row for every position of the context.
    WholeContext { rows: DeviceBuffer },
    /// No table: every pass fills a [`StepRopeRows`].
    PerStep(RopeSpec),
}

impl RopeTable {
    pub(super) fn load(
        sess: &Session,
        spec: RopeSpec,
        per_step: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        if per_step {
            return Ok(Self::PerStep(spec));
        }
        let rows = sess.alloc_buffer(spec.max_position * spec.row_bytes())?;
        ops_attn::rope_init_fp64_cache_ex(
            DeviceMutPtr::from_buf(&rows),
            i32::try_from(spec.max_position)?,
            spec.rotary_dim,
            spec.theta,
            spec.yarn_factor,
            i32::try_from(spec.yarn_original)?,
            stream,
        )?;
        Ok(Self::WholeContext { rows })
    }

    /// The table over the whole context, for paths that have no step rows (built-in MTP).
    pub(super) fn whole_context(&self) -> Result<&DeviceBuffer> {
        match self {
            Self::WholeContext { rows } => Ok(rows),
            Self::PerStep(_) => anyhow::bail!(
                "this path reads the rotary table over the whole context, \
                 which ONECAT_Q4_STEP_ROPE leaves out"
            ),
        }
    }

    /// A step buffer of `rows` rows for this model, or none when it has a table.
    pub(super) fn step_rows(
        &self,
        sess: &Session,
        rows: usize,
        stream: OnecatStream,
    ) -> Result<Option<StepRopeRows>> {
        match self {
            Self::WholeContext { .. } => Ok(None),
            Self::PerStep(spec) => {
                StepRopeRows::alloc(sess, rows, spec.rotary_dim, stream).map(Some)
            }
        }
    }

    /// Rows of `positions[..num_tokens]`, filled first when there is no table.
    pub(super) fn lookup(
        &self,
        step: Option<&StepRopeRows>,
        positions: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<RopeLookup> {
        match self {
            Self::WholeContext { rows } => Ok(RopeLookup {
                cos_sin: DevicePtr::from_buf(rows),
                positions,
            }),
            Self::PerStep(spec) => {
                let step = step.context("no buffer for the rotary rows of a step")?;
                step.fill(spec, 0, positions, num_tokens as usize, 0, stream)?;
                Ok(step.lookup(0))
            }
        }
    }
}

/// A table of rotary rows and, for each token, its row in it.
#[derive(Clone, Copy)]
pub(super) struct RopeLookup {
    pub(super) cos_sin: DevicePtr,
    pub(super) positions: DevicePtr,
}

/// Rotary rows for the QSA index of a pass.
#[derive(Clone, Copy)]
pub(super) struct IndexRope {
    pub(super) cos_sin: DevicePtr,
    /// Null with a table over the whole context: the kernels then look up `positions` in it.
    pub(super) q_rows: DevicePtr,
    pub(super) k_rows: DevicePtr,
}

/// Rotary rows of the tokens of one pass, and the row numbers 0, 1, 2, ...
pub(super) struct StepRopeRows {
    d_rows: DeviceBuffer,
    d_row_ids: DeviceBuffer,
    rows: usize,
    row_bytes: usize,
}

impl StepRopeRows {
    pub(super) fn alloc(
        sess: &Session,
        rows: usize,
        rotary_dim: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let row_bytes = rotary_dim as usize * std::mem::size_of::<f32>();
        let ids = (0..i32::try_from(rows)?).collect::<Vec<_>>();
        let d_row_ids = sess.alloc_buffer(rows * std::mem::size_of::<i32>())?;
        d_row_ids.copy_from_host_slice(&ids, stream)?;
        Ok(Self {
            d_rows: sess.alloc_buffer(rows * row_bytes)?,
            d_row_ids,
            rows,
            row_bytes,
        })
    }

    fn at(&self, first_row: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_rows, first_row * self.row_bytes)
    }

    fn lookup(&self, first_row: usize) -> RopeLookup {
        RopeLookup {
            cos_sin: self.at(first_row),
            positions: DevicePtr::from_buf(&self.d_row_ids),
        }
    }

    fn fill(
        &self,
        spec: &RopeSpec,
        first_row: usize,
        positions: DevicePtr,
        num_rows: usize,
        position_offset: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_attn::rope_fill_step_rows(
            &self.rows_desc(spec, first_row, positions, num_rows, position_offset)?,
            stream,
        )
    }

    fn rows_desc(
        &self,
        spec: &RopeSpec,
        first_row: usize,
        positions: DevicePtr,
        num_rows: usize,
        position_offset: i32,
    ) -> Result<OnecatRopeStepRowsDesc> {
        ensure!(
            first_row + num_rows <= self.rows && spec.row_bytes() == self.row_bytes,
            "rotary rows {first_row}..{} do not fit a step buffer of {}",
            first_row + num_rows,
            self.rows
        );
        Ok(OnecatRopeStepRowsDesc {
            rows: DeviceMutPtr::from_buf_offset(&self.d_rows, first_row * self.row_bytes)
                .as_mut_ptr(),
            positions: positions.as_typed_ptr::<i32>(),
            num_rows: i32::try_from(num_rows)?,
            position_offset,
            max_position: i32::try_from(spec.max_position)?,
            rotary_dim: spec.rotary_dim,
            rope_theta: spec.theta,
            yarn_factor: spec.yarn_factor,
            yarn_original_max_position: i32::try_from(spec.yarn_original)?,
        })
    }
}

/// Parts of the target's step buffer, each as long as the longest pass: rows of the KV positions
/// (index queries, and Q/K of a text), rows three positions back (the first token of an index
/// group), rows of Q/K where a picture gives them places of their own.
const KV_POSITIONS: usize = 0;
const GROUP_STARTS: usize = 1;
const OWN_PLACES: usize = 2;

impl Qwen4ExecView<'_> {
    fn step_rope(&self) -> Result<&StepRopeRows> {
        self.scratch
            .step_rope
            .as_ref()
            .context("no buffer for the rotary rows of a step")
    }

    /// Run once per layer range that actually uses attention. The layer-zero
    /// graph can run before the positions are available, so leave it alone.
    /// A returned pointer lives only for this range on this stream.
    pub(super) fn fill_step_rope(
        &self,
        ptrs: &TargetStepPtrs,
        range: std::ops::Range<usize>,
        num_seqs: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<Option<DevicePtr>> {
        let sh = self.shared;
        let RopeTable::PerStep(ref spec) = sh.rope else {
            return Ok(None);
        };
        if !sh.layers[range]
            .iter()
            .any(|l| matches!(l.attn, super::types::Qwen4AttnBlock::FullOrQsa(_)))
        {
            return Ok(None);
        };
        let step = self.step_rope()?;
        let part = self.scratch.max_tokens;
        let n = num_tokens as usize;
        ensure!(n <= part, "{n} tokens in a pass of at most {part}");
        // The layout was checked when the model was built (`RoundLayout`), the step is checked here.
        if sh.small_programs.join_step
            && num_seqs == 1
            && n == 8
            && !self.has_active_mrope
            && ptrs.rope_positions != ptrs.positions
            && let Some(dcp) = self.dcp
            && !sh
                .tiered_kv
                .as_ref()
                .is_some_and(|tkv| tkv.is_overflow_active())
        {
            let rows = [
                step.rows_desc(spec, KV_POSITIONS * part, ptrs.positions, n, 0)?,
                step.rows_desc(spec, GROUP_STARTS * part, ptrs.positions, n, -3)?,
                step.rows_desc(spec, OWN_PLACES * part, ptrs.rope_positions, n, 0)?,
            ];
            let (desc, mapped) = dcp.slot_map(ptrs.slot_mapping, num_tokens, &sh.kv_arena)?;
            ops_attn::rope_fill_step_dcp(&rows, &desc, stream)?;
            return Ok(Some(mapped));
        }
        step.fill(spec, KV_POSITIONS * part, ptrs.positions, n, 0, stream)?;
        if self.shared.has_qsa_indexer {
            step.fill(spec, GROUP_STARTS * part, ptrs.positions, n, -3, stream)?;
        }
        if self.has_active_mrope {
            // Time, height and width of each token.
            let places = self.mrope_positions_ptr;
            step.fill(spec, OWN_PLACES * part, places, 3 * n, 0, stream)?;
        } else if ptrs.rope_positions != ptrs.positions {
            step.fill(spec, OWN_PLACES * part, ptrs.rope_positions, n, 0, stream)?;
        }
        Ok(None)
    }

    /// Rotary rows of Q and K.
    pub(super) fn qk_rope(&self, ptrs: &TargetStepPtrs) -> Result<RopeLookup> {
        match self.shared.rope {
            RopeTable::WholeContext { ref rows } => Ok(RopeLookup {
                cos_sin: DevicePtr::from_buf(rows),
                positions: if self.has_active_mrope {
                    self.mrope_positions_ptr
                } else {
                    ptrs.rope_positions
                },
            }),
            RopeTable::PerStep(_) => {
                let own = self.has_active_mrope || ptrs.rope_positions != ptrs.positions;
                let part = if own { OWN_PLACES } else { KV_POSITIONS };
                Ok(self.step_rope()?.lookup(part * self.scratch.max_tokens))
            }
        }
    }

    /// Rotary rows of the QSA index.
    pub(super) fn index_rope(&self) -> Result<IndexRope> {
        match self.shared.rope {
            RopeTable::WholeContext { ref rows } => Ok(IndexRope {
                cos_sin: DevicePtr::from_buf(rows),
                q_rows: DevicePtr::null(),
                k_rows: DevicePtr::null(),
            }),
            RopeTable::PerStep(_) => {
                let step = self.step_rope()?;
                let part = self.scratch.max_tokens;
                Ok(IndexRope {
                    cos_sin: step.at(KV_POSITIONS * part),
                    q_rows: step.at(KV_POSITIONS * part),
                    k_rows: step.at(GROUP_STARTS * part),
                })
            }
        }
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Embeddings: one pass without sampling, its hidden states pooled.

use anyhow::Result;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatRmsNormDesc, OnecatStream, Session};

use crate::blocks::{
    PoolingStrategy, build_dummy_embed_step, pool_and_normalize, read_fp16_hidden_f32,
};
use crate::{ModelRunner, StepInput};

use super::Qwen4MoeRank;
use super::shared::Qwen4ExecView;

impl Qwen4ExecView<'_> {
    pub(super) fn run_target_embedding(
        &self,
        comm: Option<&Comm>,
        token_ids_ptr: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.use_hc {
            sh.words()?.lookup_traced(
                self.trace,
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    num_tokens,
                    stream,
                )?;
            }
            // Expand [T, H] -> [T, hc_count * H] (general `embed.repeat(1, hc_count)`)
            self.expand_single_to_hyper(
                DevicePtr::from_buf(&sc.d_hidden),
                DeviceMutPtr::from_buf(&sc.d_hyper),
                DeviceMutPtr::from_buf(&sc.d_hc_normed),
                num_tokens,
                sh.hc_count,
                stream,
            )?;
        } else {
            sh.words()?.lookup_with_scratch(
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_residual),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_residual),
                    num_tokens,
                    stream,
                )?;
            }
            ops_hc::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: sc.d_residual.as_ptr(),
                    weight: sh.layers[0].input_layernorm.as_ptr(),
                    output: sc.d_hidden.as_mut_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    pub(super) fn embed_step_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        step: &StepInput,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        self.prepare_step(sess, step, stream)?;
        let dims = step.forward_dims();
        self.forward_target_layers(
            sess,
            comm,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_q_len,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            DevicePtr::null(),
            false,
            stream,
        )?;
        self.vision.clear_pending();
        let hidden = read_fp16_hidden_f32(
            &self.scratch.d_hidden,
            dims.num_tokens as usize,
            self.shared.hidden_size as usize,
            self.shared.rank,
            stream,
        )?;
        Ok(Some(hidden))
    }

    pub(super) fn embed_tokens_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        token_ids: &[i32],
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let step = build_dummy_embed_step(
            token_ids,
            self.active_dummy_kv_block(),
            self.shared.kv_arena.block_size,
            self.shared.gdn_pool.dummy_slot,
        )?;
        let Some(hidden) = self.embed_step_impl(sess, comm, &step, stream)? else {
            return Ok(None);
        };
        if self.shared.rank != 0 {
            return Ok(Some(Vec::new()));
        }
        Ok(Some(pool_and_normalize(
            &hidden,
            token_ids.len(),
            self.shared.hidden_size as usize,
            pooling,
            dimensions,
        )))
    }
}

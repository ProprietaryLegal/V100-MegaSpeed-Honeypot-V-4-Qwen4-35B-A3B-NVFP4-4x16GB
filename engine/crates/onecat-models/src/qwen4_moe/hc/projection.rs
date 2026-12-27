// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! HC projections for a local slice and for all four slices after a host sum.

use super::{DeviceMutPtr, DevicePtr, HcWeights, OnecatStream, Qwen4ExecView, Result, Session};
use super::{linear_forward_fast, ops_hc};

fn slices(rows: usize, stride: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows)
        .step_by(stride)
        .map(move |start| (start, (rows - start).min(stride)))
}

impl Qwen4ExecView<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_hc_down_silu(
        &self,
        sess: &Session,
        hc: &HcWeights,
        first: usize,
        num_tokens: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        let norm = DevicePtr::from_buf_offset(&sc.d_hc_normed, first * sh.hyper_dim as usize * 2);
        let lora = DeviceMutPtr::from_buf_offset(&sc.d_hc_lora, first * sh.hc_lowrank as usize * 2);
        linear_forward_fast(
            &hc.down, sess, norm, lora, num_tokens, 1.0, ws_ptr, ws_bytes, stream,
        )?;
        ops_hc::silu_scale_fp16(
            lora.as_const(),
            lora,
            (num_tokens as i64) * (sh.hc_lowrank as i64),
            1.0f32 / (sh.hc_count as f32),
            stream,
        )
    }

    // cuBLAS may change its reduction tree with M. Replay exactly the matrix shapes
    // that would have run separately on the four ranks, including the short last one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mix_host_rows(
        &self,
        sess: &Session,
        hc: &HcWeights,
        num_tokens: i32,
        stride: usize,
        compute_inject: bool,
        norm_done: bool,
        inj_done: bool,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let sc = self.scratch;
        let sh = self.shared;
        let up = self
            .fp16_up_ptr(hc, false)
            .ok_or_else(|| anyhow::anyhow!("host sum needs the FP16 2048-wide HC projection"))?;
        let need_inj = compute_inject && !inj_done;
        if need_inj && hc.inject.is_some() && self.fp16_inject_ptr(hc).is_none() {
            anyhow::bail!("host sum needs the FP16 HC injection matrix");
        }
        if !norm_done {
            self.run_hc_norm_step(
                hc,
                DevicePtr::from_buf(&sc.d_hyper),
                num_tokens,
                need_inj,
                stream,
            )?;
        } else if need_inj && hc.inject.is_some() {
            anyhow::bail!("host sum requires the HC injection with the normalization");
        }
        for (first, rows) in slices(num_tokens as usize, stride) {
            self.run_hc_down_silu(sess, hc, first, rows as i32, ws_ptr, ws_bytes, stream)?;
            ops_hc::hc_up_mix(
                DevicePtr::from_buf_offset(&sc.d_hc_lora, first * sh.hc_lowrank as usize * 2),
                up,
                DevicePtr::from_buf_offset(&sc.d_hc_normed, first * sh.hyper_dim as usize * 2),
                DeviceMutPtr::from_buf_offset(&sc.d_hidden, first * sh.hidden_size as usize * 2),
                rows as i32,
                stream,
            )?;
        }
        Ok(DevicePtr::from_buf(&sc.d_hidden))
    }
}

#[cfg(test)]
mod tests {
    use super::slices;

    #[test]
    fn four_original_matrix_shapes_cover_the_prompt() {
        for (n, lengths) in [
            (128, [32, 32, 32, 32]),
            (131, [33, 33, 33, 32]),
            (4093, [1024, 1024, 1024, 1021]),
            (4096, [1024; 4]),
        ] {
            let parts = slices(n, lengths[0]).collect::<Vec<_>>();
            assert_eq!(parts.len(), 4);
            let mut at = 0;
            for ((first, rows), expected) in parts.into_iter().zip(lengths) {
                assert_eq!((first, rows), (at, expected));
                at += rows;
            }
            assert_eq!(at, n);
        }
    }
}

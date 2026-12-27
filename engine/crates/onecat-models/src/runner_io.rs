// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Step, Speculative Round, Prefill Lane & LoRA IO Descriptors.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{Comm, OnecatStream, Session};
use onecat_vision::RgbImage;

/// One uncached multimodal image or video clip overlapping the current prefill step chunk.
#[derive(Debug, Clone)]
pub struct VisionStepInput {
    /// Decoded (and pre-resized) RGB image shared zero-copy across TP ranks.
    pub image: Arc<RgbImage>,
    /// Optional multi-frame video frames (empty for static image).
    pub video_frames: Vec<Arc<RgbImage>>,
    /// Content hash for `VisionEmbedCache` cross-prompt ViT skip.
    pub content_hash: u64,
    /// Optional post-merge `[T, H_merged, W_merged]` grid.
    pub grid_thw: Option<[i32; 3]>,
    /// Destination row index in `[0..num_tokens)` for each merged vision token of this image,
    /// or `-1` when that vision token lies outside the current prefill chunk.
    pub step_token_positions: Vec<i32>,
}

/// Host-side descriptor for a single forward step (prefill, chunked prefill, or decode).
#[derive(Debug, Clone)]
pub struct StepInput {
    pub token_ids: Vec<i32>,
    pub positions: Vec<i32>,
    pub slot_mapping: Vec<i32>,
    /// Row-major `[num_seqs, max_blocks_per_seq]`.
    pub block_table: Vec<i32>,
    pub max_blocks_per_seq: i32,
    pub seq_lens: Vec<i32>,
    pub query_start_loc: Vec<i32>,
    pub state_slots: Vec<i32>,
    /// Newly allocated GDN state slots to zero-initialize before running this step.
    pub reset_state_slots: Vec<i32>,
    /// Indices into `[0..num_tokens)` whose logits should be computed (`len == num_seqs`).
    pub logit_token_indices: Vec<i32>,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub is_pure_decode: bool,
    /// Shifted input tokens `[t_1..t_L]` for MTP prefill KV sync (`len == num_tokens` on prefill).
    pub mtp_shifted_tokens: Vec<i32>,
    /// Stable per-sequence MTP hidden/draft0 slot index (`len == num_seqs` when MTP is active).
    pub mtp_seq_slots: Vec<i32>,
    /// Whether each sequence finished prefill on this step (`len == num_seqs` on prefill).
    pub mtp_produces_output: Vec<bool>,
    /// Optional 3-token pre-chunk lookback `[t_{start-3}, t_{start-2}, t_{start-1}]` per sequence
    /// (padded with `-1`) for bit-exact DeepSeek-V4.1 Engram 3-gram seeding on prefix-cache hits.
    pub engram_prefix_seeds: Vec<[i32; 3]>,
    /// Uncached multimodal images overlapping this prefill step (always empty on text-only / decode).
    pub vision_inputs: Vec<VisionStepInput>,
    /// Optional 3D M-RoPE `[T, H, W]` coordinates for each token in this step (`len == num_tokens`).
    /// `None` on pure-text requests (zero H2D overhead).
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    /// Optional per-sequence 1D M-RoPE position delta (`rope_pos = kv_pos + delta`) for VLM
    /// decode / jump-forward steps on architectures whose `positions` also drive physical KV
    /// indexing (e.g. Qwen4 QSA). Empty when all deltas are 0 (zero overhead).
    pub rope_pos_deltas: Vec<i32>,
    /// Optional per-sequence active LoRA adapter slot IDs (`len == num_seqs`; `-1` = base model).
    /// Empty when no request in this step uses a LoRA adapter (zero H2D overhead).
    pub lora_adapter_ids: Vec<i32>,
}

impl StepInput {
    #[inline]
    pub fn forward_dims(&self) -> GraphCaptureDims {
        GraphCaptureDims {
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            max_q_len: self.max_q_len,
            max_kv_len: self.max_kv_len,
            max_blocks_per_seq: self.max_blocks_per_seq,
        }
    }
}

/// Per-sequence sampling parameters passed into speculative draft rounds for lossless
/// Leviathan stochastic drafting (`d_s ~ q_s` with zero output distribution shift).
#[derive(Debug, Clone, Copy, Default)]
pub struct DraftSamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: u64,
    /// Original request seed, before mixing in the current output position.
    pub request_seed: u64,
}

impl DraftSamplingSpec {
    pub const SEED_STEP_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

    /// First Philox4x32-10 lane at counter zero, as in tp_merge_topk_and_sample_kernel.
    /// Only the selector consumes this copy. The verifier reproduces the same
    /// random bits and samples from its own fully filtered logits.
    pub fn target_uniform(self, step: usize) -> f32 {
        let offset = (self.seed ^ self.request_seed)
            .wrapping_add((step as u64).wrapping_mul(Self::SEED_STEP_MIX));
        let key = self.request_seed ^ offset;
        let (mut lo, mut hi) = (key as u32, (key >> 32) as u32);
        let mut c = [0_u32; 4];
        for _ in 0..10 {
            let a = 0xd251_1f53 * u64::from(c[0]);
            let b = 0xcd9e_8d57 * u64::from(c[2]);
            c = [
                (b >> 32) as u32 ^ c[1] ^ lo,
                b as u32,
                (a >> 32) as u32 ^ c[3] ^ hi,
                a as u32,
            ];
            lo = lo.wrapping_add(0x9e37_79b9);
            hi = hi.wrapping_add(0xbb67_ae85);
        }
        ((c[0] >> 9) as f32 + 0.5) / 8_388_608.0
    }
}

/// Sparse Top-K normalized draft distribution `q(v)` returned alongside stochastic draft tokens
/// for exact Leviathan rejection sampling (`accept w.p. min(1, p(d)/q(d))`, residual
/// `norm(max(0, p - q))`).
#[derive(Debug, Clone)]
pub struct DraftTopKDist {
    /// Draft token IDs `[num_seqs * k]`.
    pub draft_tokens: Vec<i32>,
    /// Candidate token IDs `[num_seqs * k * top_k]` (`-1` for unused slots).
    pub ids: Vec<i32>,
    /// Normalized draft probabilities `[num_seqs * k * top_k]` (`sum == 1.0` per row).
    pub probs: Vec<f32>,
    /// Number of candidate slots per `(seq, step)` row.
    pub top_k: usize,
}

/// A complete proposal for one scheduler row. Copied IDs still need target verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyDraft {
    pub row: usize,
    pub ids: Vec<i32>,
}

/// Host-side descriptor for one MTP k-step speculative draft + target verify round.
#[derive(Debug, Clone)]
pub struct MtpRoundInput {
    /// Shared by the coordinator and the four ranks only on a timed request.
    pub clock: Option<std::sync::Arc<crate::blocks::round_clock::Ticket>>,
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Last already-accepted token per sequence (`[num_seqs]`, target verify token 0).
    pub last_accepted_tokens: Vec<i32>,
    /// Logical KV length BEFORE this verify round (`[num_seqs]`, verify positions are `L..=L+K`).
    pub base_kv_lens: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` physical KV slots for logical positions `L..=L+K`.
    pub verify_slot_mapping: Vec<i32>,
    /// Row-major `[num_seqs, max_blocks_per_seq]`.
    pub block_table: Vec<i32>,
    pub max_blocks_per_seq: i32,
    pub max_kv_len: i32,
    /// Committed input GDN state slot per sequence (`[num_seqs]`).
    pub state_slots: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` candidate output GDN state slots per verify token.
    pub out_state_slots: Vec<i32>,
    /// Stable per-sequence MTP hidden/draft0 slot index (`[num_seqs]`).
    pub mtp_seq_slots: Vec<i32>,
    /// When `true`, materialize exact `[num_seqs * (K + 1), local_vocab]` FP16 target verify
    /// logits into `runner.logits_ptr()` instead of running greedy-only quantized LM-head argmax.
    pub materialize_logits: bool,
    /// Optional per-sequence 1D M-RoPE position delta (`rope_pos = base_kv_len + delta + offset`)
    /// for multimodal speculative draft & verify rounds. Empty when all deltas are 0.
    pub rope_pos_deltas: Vec<i32>,
    /// Optional per-sequence sampling spec (`[num_seqs]`) for lossless stochastic draft proposal `q`.
    /// Empty for pure-greedy rounds (zero overhead).
    pub draft_sampling: Vec<DraftSamplingSpec>,
    /// Sparse overrides in strictly increasing live row order. Empty on the ordinary path.
    pub copy_drafts: Vec<CopyDraft>,
}

/// Host-side descriptor for post-verify MTP KV & hidden-state sync.
#[derive(Debug, Clone)]
pub struct MtpSyncInput {
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Row-major `[num_seqs, K + 1]` shifted target tokens (`[v_0..=v_j, 0..]`).
    pub sync_tokens: Vec<i32>,
    /// Index `j in 0..=K` of the last accepted token per sequence (`[num_seqs]`).
    pub accept_indices: Vec<i32>,
    /// Stable per-sequence MTP slot index (`[num_seqs]`; `< 0` skips saving finished seqs).
    pub mtp_seq_slots: Vec<i32>,
    /// Active bucket size used during the immediately preceding Target Verify.
    pub bucket_size: Option<usize>,
}

/// Host-side descriptor for one Same-GPU Mini-PD Prefill Lane chunk executed concurrently
/// on a CUDA Green Context SM partition.
#[derive(Debug, Clone)]
pub struct PrefillLaneChunkInput {
    pub step: StepInput,
    /// Optional GDN prefix-cache restores `(src_prefix_slot, dst_active_logical_slot)` run on
    /// the lane stream BEFORE this chunk (first chunk after a prefix hit).
    pub restore_gdn_copies: Vec<(i32, i32)>,
    /// Optional post-forward recurrent/GDN prefix-snapshot saves `(src_active_logical_slot,
    /// dst_prefix_slot)` run on the lane stream AFTER this chunk finishes on a checkpoint boundary.
    pub save_gdn_copies: Vec<(i32, i32)>,
}

/// Concurrent per-rank Same-GPU Mini-PD Prefill Lane runner bound to a dedicated `Session`
/// (separate `cublasHandle_t` + workspace) and optional dedicated TP `Comm`, sharing read-only
/// weights and disjoint-slot KV/GDN arenas with the rank's main `ModelRunner`.
pub trait PrefillLaneRunner: Send {
    fn execute_lane_chunk(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        chunk: &PrefillLaneChunkInput,
        stream: OnecatStream,
    ) -> Result<()>;

    fn warmup_lane(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        Ok(())
    }

    fn max_chunk_tokens(&self) -> usize;
}

/// Lightweight metadata describing one GPU-resident dynamic LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterSummary {
    pub name: String,
    pub slot_id: i32,
    pub rank: usize,
    pub alpha: f32,
    pub path: String,
}

#[derive(Debug, Clone, Copy)]
pub struct GraphCaptureDims {
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub max_kv_len: i32,
    pub max_blocks_per_seq: i32,
}

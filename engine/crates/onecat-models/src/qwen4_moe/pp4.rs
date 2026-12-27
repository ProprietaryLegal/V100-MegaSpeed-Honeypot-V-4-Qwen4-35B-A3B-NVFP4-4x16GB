// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A local segment runs the ordinary TP1 layer loop. An observed TP1 run
//! continues directly across each cut without reading back its observations.
use anyhow::{Context, Result, ensure};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session, mem};
use onecat_plan::qwen4_pp::CUTS;
use onecat_weights::WeightArena;
use std::time::{Duration, Instant};

use super::Qwen4MoeRank;
use super::shared::{Qwen4ExecView, Qwen4Scratch};
use crate::{GraphCaptureDims, ModelRunner, StepInput};

#[path = "pp4_history.rs"]
mod history;
#[path = "pp4_kv.rs"]
mod kv;
#[path = "pp4_packets.rs"]
mod pin;
pub use history::history_bytes;
pub use kv::kv_bytes;
pub(super) use pin::Packets;
#[path = "pp4_replay.rs"]
mod replay;
pub use replay::Replay;
#[path = "pp4_round.rs"]
mod round;
pub use round::Verify;

const TAPS: [usize; 5] = [20, 24, 28, 32, 36];

fn check_taps(cut: usize, n: usize, taps: &[impl AsRef<[u8]>]) -> Result<()> {
    let count = TAPS.iter().filter(|&&layer| layer < cut).count();
    ensure!(
        taps.len() == count && taps.iter().all(|t| t.as_ref().len() == 4096 * n),
        "PP4 layer {cut} needs {count} causal inputs of {n} rows"
    );
    Ok(())
}

pub enum Transfer<T> {
    Relay(Boundary),
    Final(T),
}

// The presence of the replay pool selects gdn_forward_vk even on a
// non-speculative step. The first stages have no draft weights of their own.
pub(super) fn replay_steps(pp4: bool, planned: usize, local: usize) -> usize {
    if pp4 { planned } else { local }
}

pub(super) fn validate_plan(
    arena: &WeightArena,
    plan: &onecat_plan::SM70ExecutionPlan,
) -> Result<bool> {
    let pp4 = plan.qwen4_stages.is_some();
    ensure!(
        arena.header.pp_size as usize == plan.pp_size && pp4 == (plan.pp_size == 4),
        "Qwen4 stage plan and pack disagree"
    );
    Ok(pp4)
}

pub(super) fn shared_blocks(
    planned: usize,
    stride: usize,
    available: usize,
    live_stride: usize,
) -> Result<usize> {
    ensure!(
        stride == live_stride,
        "PP4 KV page has {live_stride} bytes, plan requires {stride}"
    );
    ensure!(
        planned >= 64 && available >= planned,
        "PP4 needs {planned} shared KV pages but this stage fits {available}"
    );
    Ok(planned)
}

pub(super) fn layer_range(arena: &WeightArena, layers: usize) -> Result<std::ops::Range<usize>> {
    let h = arena.header;
    if h.pp_size == 1 {
        return Ok(0..layers);
    }
    let s = h.reserved as usize;
    ensure!(
        h.pp_size == 4 && h.tp_size == 1 && h.rank == 0 && s < 4 && layers == CUTS[4],
        "expected a Qwen4 TP1/PP4 pack with a valid stage"
    );
    Ok(CUTS[s]..CUTS[s + 1])
}

struct Shape {
    residual: usize,
    block: usize,
    injection: usize,
}

impl Shape {
    fn new(rows: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows),
            "PP4 needs 1 to 4096 rows, got {rows}"
        );
        Ok(Self {
            residual: rows * 4 * 2048 * 2,
            block: rows * 2048 * 2,
            injection: rows * 4 * 2,
        })
    }
    fn bytes(&self) -> usize {
        self.residual + self.block + self.injection
    }
}

/// Host-owned FP16 operands immediately before the post-MLP combine.
pub struct Boundary {
    cut: usize,
    rows: usize,
    storage: pin::Storage,
    tap_count: usize,
}

impl Boundary {
    pub fn cut(&self) -> usize {
        self.cut
    }
    pub fn bytes(&self) -> &[u8] {
        self.storage.bytes()
    }

    pub fn payload_bytes(&self) -> usize {
        self.bytes().len() + self.tap_count * self.rows * 4096
    }

    fn validate(&self, start: usize, rows: usize) -> Result<Shape> {
        let shape = Shape::new(rows)?;
        ensure!(
            self.rows == rows && self.cut == start && self.bytes().len() == shape.bytes(),
            "PP4 layer {start} expected {rows} rows, got layer {}, {} rows, {} bytes",
            self.cut,
            self.rows,
            self.bytes().len()
        );
        Ok(shape)
    }
}

pub enum StepResult {
    Relay(Boundary),
    Head {
        token: i32,
        hidden: Vec<u8>,
        logits: Vec<u8>,
        // Filled only by the unsplit observer. PP4 emits one Relay per cut.
        observed: Vec<Boundary>,
    },
}

/// Host elapsed times bracket stream completion, including staging cost.
/// The fence before the clock belongs to the preceding computation.
#[derive(Default, Clone, Copy, Debug)]
pub struct Crossing {
    pub to_device: Duration,
    pub to_host: Duration,
    pub upload_bytes: usize,
    pub download_bytes: usize,
}

fn copy_start(clock: &Option<Crossing>, stream: OnecatStream) -> Result<Option<Instant>> {
    if clock.is_none() {
        return Ok(None);
    }
    mem::stream_sync(stream)?;
    Ok(Some(Instant::now()))
}

// Do not drop a host packet while any earlier plane is still in flight,
// including when enqueueing a later plane fails.
fn finish_copies(queued: Result<()>, drain: impl FnOnce() -> Result<()>) -> Result<()> {
    let sync = drain();
    match (queued, sync) {
        (Err(e), Err(s)) => Err(e.context(format!("PP4 copy drain also failed: {s:#}"))),
        (first, second) => first.and(second),
    }
}

pub(super) struct Passage {
    clock: Option<Crossing>,
    start: usize,
    end: usize,
    incoming: Option<Boundary>,
    observed: Vec<Boundary>,
    outgoing: Option<pin::Storage>,
    taps: Option<usize>,
}

impl Passage {
    fn new(
        range: std::ops::Range<usize>,
        mut incoming: Option<Boundary>,
        draft: bool,
        n: usize,
        packets: &Packets,
    ) -> Result<Self> {
        let mut outgoing = (range.end < CUTS[4]).then(|| packets.take()).transpose()?;
        let mut count = 0;
        if let Some(p) = &mut incoming {
            p.validate(range.start, n)?;
            ensure!(
                matches!(p.storage, pin::Storage::Crossing(_)),
                "TP1 observation sent as a PP4 packet"
            );
            if draft {
                check_taps(range.start, n, p.storage.taps())?;
                count = p.storage.taps().len();
                ensure!(count == p.tap_count, "wrong number of PP4 input taps");
                if let Some(dst) = &mut outgoing {
                    dst.forward(&mut p.storage)?;
                }
            } else {
                ensure!(p.tap_count == 0, "unexpected draft inputs");
            }
        }
        Ok(Self {
            clock: None,
            start: range.start,
            end: range.end,
            incoming,
            observed: Vec::new(),
            outgoing,
            taps: draft.then_some(count),
        })
    }

    // Early ranks have no drafter. Carry these exact FP16 rows forward
    // with the ordinary host packet until the owner uploads them.
    pub(super) fn causal_input(
        &mut self,
        local: usize,
        src: DevicePtr,
        n: i32,
        stream: OnecatStream,
    ) -> Result<usize> {
        let global = self.start + local;
        if let Some(taps) = &mut self.taps {
            if TAPS[..3].contains(&global) {
                ensure!(
                    TAPS.get(*taps) == Some(&global),
                    "out-of-order DFlash2 input at {global}"
                );
                let begin = copy_start(&self.clock, stream)?;
                let dst = self
                    .outgoing
                    .as_mut()
                    .context("PP4 tap without destination")?
                    .write_tap(*taps, n as usize * 4096)?;
                finish_copies(mem::memcpy_d2h_slice_async(dst, src, stream), || {
                    mem::stream_sync(stream)
                })?;
                *taps += 1;
                if let (Some(clock), Some(t)) = (&mut self.clock, begin) {
                    clock.to_host += t.elapsed();
                    clock.download_bytes += n as usize * 4096;
                }
            }
            return Ok(global);
        }
        Ok(local)
    }

    pub(super) fn receive(
        &mut self,
        view: &Qwen4ExecView<'_>,
        n: i32,
        stream: OnecatStream,
    ) -> Result<(bool, bool)> {
        let Some(p) = self.incoming.as_ref() else {
            ensure!(
                self.start == 0,
                "missing PP4 input for layer {}",
                self.start
            );
            return Ok((false, false));
        };
        let shape = p.validate(self.start, n as usize)?;
        let begin = copy_start(&self.clock, stream)?;
        let sc = view.scratch;
        let mut upload = p.bytes().len();
        let queued = (|| -> Result<()> {
            if self.end == CUTS[4] && self.taps.is_some() {
                let dst = view
                    .df_aux_taps
                    .context("PP4 missing draft input buffers")?;
                ensure!(dst.len() == TAPS.len(), "wrong PP4 tap buffer count");
                for (plane, buf) in p.storage.taps().iter().zip(dst) {
                    let src = plane.as_ref();
                    buf.copy_from_host_slice(src, stream)?;
                    upload += src.len();
                }
            }
            let (residual, rest) = p.bytes().split_at(shape.residual);
            let (block, inj) = rest.split_at(shape.block);
            sc.d_hyper.copy_from_host_slice(residual, stream)?;
            sc.d_hidden.copy_from_host_slice(block, stream)?;
            sc.d_hc_inj.copy_from_host_slice(inj, stream)?;
            Ok(())
        })();
        // A later layer may fail before its own synchronization. The
        // incoming lease must never return while H2D still reads it.
        finish_copies(queued, || mem::stream_sync(stream))?;
        if let (Some(clock), Some(t)) = (&mut self.clock, begin) {
            clock.to_device += t.elapsed();
            clock.upload_bytes += upload;
        }
        let next = view
            .shared
            .layers
            .first()
            .and_then(|l| l.attn_hc.as_ref())
            .context("PP4 boundary needs the receiving layer's attention mixer")?;
        // Preserve TP1's combined FP16 update, normalization and (when applicable)
        // injection. The returned flags tell hc_mix_fast what is already done.
        view.all_reduce_and_hc_combine_from(
            None,
            DevicePtr::from_buf(&sc.d_hidden),
            Some(next),
            n,
            stream,
        )
    }

    pub(super) fn after_mlp(
        &mut self,
        local: usize,
        sc: &Qwen4Scratch,
        src: DevicePtr,
        n: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let cut = self.start + local + 1;
        if !CUTS[1..4].contains(&cut) {
            return Ok(false);
        }
        let rows = n as usize;
        let s = Shape::new(rows)?;
        let begin = copy_start(&self.clock, stream)?;
        let mut storage = if self.end == cut {
            self.outgoing
                .take()
                .context("missing PP4 pinned destination")?
        } else {
            ensure!(
                self.start == 0 && self.end == CUTS[4],
                "unexpected internal PP4 cut"
            );
            pin::Storage::Observation(vec![0; s.bytes()])
        };
        let bytes = storage.write(s.bytes())?;
        let (x, rest) = bytes.split_at_mut(s.residual);
        let (block, inj) = rest.split_at_mut(s.block);
        let queued = [
            (x, DevicePtr::from_buf(&sc.d_hyper)),
            (block, src),
            (inj, DevicePtr::from_buf(&sc.d_hc_inj)),
        ]
        .into_iter()
        .try_for_each(|(dst, ptr)| mem::memcpy_d2h_slice_async(dst, ptr, stream));
        finish_copies(queued, || mem::stream_sync(stream))?;
        if let (Some(clock), Some(t)) = (&mut self.clock, begin) {
            clock.to_host += t.elapsed();
            clock.download_bytes += bytes.len();
        }
        if let Some(count) = self.taps {
            check_taps(cut, rows, storage.taps())?;
            ensure!(
                count == storage.taps().len(),
                "wrong number of PP4 output taps"
            );
        }
        self.observed.push(Boundary {
            cut,
            rows,
            storage,
            tap_count: self.taps.unwrap_or_default(),
        });
        Ok(cut == self.end)
    }
}

impl Qwen4MoeRank {
    /// Install before any stage can submit work or share the model.
    pub fn pp4_set_page_order(&mut self) -> Result<()> {
        use onecat_plan::qwen4_pp::PageOrder;
        let order = PageOrder::load()?;
        if order == PageOrder::Ascending {
            let sh = std::sync::Arc::get_mut(&mut self.shared)
                .context("set PP4 page order before sharing the rank")?;
            ensure!(
                sh.tp_size == 1
                    && sh.dcp_size == 1
                    && sh.tiered_kv.is_none()
                    && sh.kv_arena.kv_codec_kind == onecat_plan::KvCodecKind::Int8PerTokenHead
                    && sh.qsa_topk_num_pages == 129
                    && sh.has_qsa_indexer
                    && !sh.qsa_index.mode().is_sharded(),
                "ordered PP4 requires a local INT8 cache and 129 full-index pages"
            );
            sh.pp4_page_order = order;
            tracing::info!("ONECAT_Q4_PP_ORDERED=1 ascending QSA pages");
        }
        Ok(())
    }

    /// One eager text step. The controller owns positions and block allocation.
    pub fn pp4_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        incoming: Option<Boundary>,
    ) -> Result<StepResult> {
        let (token, observed) = match self.pp4_text(sess, input, incoming, false, None)? {
            Transfer::Relay(p) => return Ok(StepResult::Relay(p)),
            Transfer::Final(v) => v,
        };
        let stream = sess.compute_stream();
        let hidden = mem::read_device_vec(
            DevicePtr::from_buf(&self.scratch.d_hidden),
            input.num_tokens as usize * 4096,
            stream,
        )?;
        let logits = mem::read_device_vec(
            DevicePtr::from_buf(&self.lm_head.d_logits),
            248320 * 2,
            stream,
        )?;
        Ok(StepResult::Head {
            token,
            hidden,
            logits,
            observed,
        })
    }

    pub fn pp4_prefill(
        &mut self,
        sess: &Session,
        input: &StepInput,
        incoming: Option<Boundary>,
    ) -> Result<Transfer<i32>> {
        self.pp4_chunk(sess, input, incoming, None)
    }

    pub fn pp4_chunk(
        &mut self,
        sess: &Session,
        input: &StepInput,
        incoming: Option<Boundary>,
        clock: Option<&mut Crossing>,
    ) -> Result<Transfer<i32>> {
        match self.pp4_text(sess, input, incoming, true, clock)? {
            Transfer::Relay(p) => Ok(Transfer::Relay(p)),
            Transfer::Final((token, _)) => {
                let stream = sess.compute_stream();
                self.mtp_prefill_sync_impl(sess, None, input, &[token], stream)?;
                mem::stream_sync(stream)?;
                Ok(Transfer::Final(token))
            }
        }
    }

    fn pp4_text(
        &mut self,
        sess: &Session,
        input: &StepInput,
        incoming: Option<Boundary>,
        draft: bool,
        clock: Option<&mut Crossing>,
    ) -> Result<Transfer<(i32, Vec<Boundary>)>> {
        let sh = &self.shared;
        let n = input.num_tokens as usize;
        Shape::new(n)?;
        ensure!(
            sh.tp_size == 1
                && sh.hidden_size == 2048
                && sh.hc_count == 4
                && sh.hc_lowrank == 256
                && sh.use_hc
                && self.lm_head.vocab_size == 248320
                && input.num_seqs == 1
                && input.vision_inputs.is_empty()
                && input.logit_token_indices == [input.num_tokens - 1],
            "PP4 greedy forward needs one Qwen4-35B-A3B text sequence"
        );
        let pages = self.usable_kv_blocks();
        ensure!(
            input.max_blocks_per_seq > 0
                && input.max_blocks_per_seq as usize <= pages
                && input
                    .block_table
                    .iter()
                    .all(|&b| b >= 0 && (b as usize) < pages),
            "PP4 step requests a page outside the {pages} usable KV blocks"
        );
        ensure!(
            sh.gdn_pool.verify_replay_enabled(),
            "PP4 needs the TP1 recurrent state layout"
        );
        let range = layer_range(&sh._arena, CUTS[4])?;
        ensure!(
            sh.layers.len() == range.len()
                && (range.start == 0) == incoming.is_none()
                && (range.end == CUTS[4]) == self.lm_head.is_active(),
            "PP4 stage ownership mismatch"
        );
        let oracle = draft && range.len() == CUTS[4];
        let mut pass = Passage::new(
            range.clone(),
            incoming,
            draft && !oracle,
            n,
            &self.pp4_packets,
        )?;
        pass.clock = clock.as_ref().map(|_| Crossing::default());
        let stream = sess.compute_stream();
        self.prepare_step(sess, input, stream)?;
        let result = self.forward_eager(
            sess,
            None,
            input.forward_dims(),
            Some(&input.logit_token_indices),
            None,
            (!oracle).then_some(&mut pass),
            stream,
        )?;
        ensure!(
            matches!(result, crate::ForwardOutcome::Completed(_)),
            "PP4 step aborted"
        );
        if let Some(dst) = clock {
            *dst = pass.clock.context("missing crossing clock")?;
        }
        if range.end != CUTS[4] {
            ensure!(
                pass.observed.len() == 1,
                "PP4 step did not produce exactly one crossing"
            );
            let packet = pass.observed.pop().context("missing PP4 packet")?;
            packet.validate(range.end, n)?;
            return Ok(Transfer::Relay(packet));
        }
        // All input IDs have been consumed on this stream. Reuse word zero.
        let ids = DeviceMutPtr::from_buf(&self.step_io.d_token_ids);
        self.greedy_argmax_prepared(None, 1, ids.as_typed_mut_ptr(), stream)?;
        let token =
            mem::read_device_vec::<i32>(DevicePtr::from_buf(&self.step_io.d_token_ids), 1, stream)?
                [0];
        ensure!(
            (0..self.lm_head.vocab_size).contains(&token),
            "invalid greedy token {token}"
        );
        Ok(Transfer::Final((token, pass.observed)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_eager(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<crate::StepCancelContext<'_>>,
        passage: Option<&mut Passage>,
        stream: OnecatStream,
    ) -> Result<crate::ForwardOutcome> {
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        let ptrs = self.resolve_target_step_ptrs(false, DevicePtr::null())?;
        let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
        let sp_hc_graph_safe = self.dflash2.is_some() || self.mtp.is_some();
        let split = self.split.take();
        let mut view = self.exec_view(sp_hc_graph_safe);
        view.split = split;
        let embed = passage.as_ref().is_none_or(|p| p.start == 0);
        let finish = passage.as_ref().is_none_or(|p| p.end == CUTS[4]);
        let completed = view.forward_target_layers_range_with_ptrs(
            sess,
            comm,
            p2p_ll,
            &ptrs,
            0,
            self.shared.layers.len(),
            embed,
            finish,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            cancel,
            passage,
            stream,
        )?;
        self.vision.clear_pending();
        if !completed {
            return Ok(crate::ForwardOutcome::Aborted);
        }

        if finish && (self.lm_head.is_sharded() || self.shared.rank == 0) {
            let (lm_input, lm_rows) = self.lm_head.select_lm_input(
                &self.scratch.d_hidden,
                num_seqs,
                num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            self.lm_head.project_and_local_argmax(
                sess,
                lm_input,
                lm_rows,
                DeviceMutPtr::from_buf(&self.scratch.d_workspace),
                self.scratch.d_workspace.len(),
                8,
                0,
                stream,
            )?;
        }
        Ok(crate::ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }
}

#[cfg(test)]
#[path = "pp4_tests.rs"]
mod tests;

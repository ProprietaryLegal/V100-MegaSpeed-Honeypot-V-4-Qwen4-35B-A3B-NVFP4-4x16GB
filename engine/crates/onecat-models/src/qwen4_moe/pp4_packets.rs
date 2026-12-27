// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One producer owns each pool. Moving a lease transfers exclusive use of
//! all its planes. Returning a packet never waits on another stage.
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use anyhow::{Context, Result, ensure};
use onecat_ops::PinnedBuf;
use onecat_plan::SM70ExecutionPlan;
use onecat_weights::WeightArena;

use super::{CUTS, Shape};

pub(super) struct Bank<T> {
    sender: SyncSender<T>,
    available: Receiver<T>,
}

impl<T: Default> Bank<T> {
    pub(super) fn new(slots: Vec<T>) -> Result<Self> {
        ensure!((1..=8).contains(&slots.len()), "invalid PP4 packet count");
        let (sender, available) = sync_channel(slots.len());
        for slot in slots {
            sender
                .try_send(slot)
                .map_err(|_| anyhow::anyhow!("initializing PP4 packet pool"))?;
        }
        Ok(Self { sender, available })
    }

    pub(super) fn take(&self) -> Result<Lease<T>> {
        Ok(Lease {
            slot: self
                .available
                .try_recv()
                .context("PP4 cut out of pinned packets")?,
            owner: self.sender.clone(),
        })
    }
}

pub(super) struct Lease<T: Default> {
    slot: T,
    owner: SyncSender<T>,
}

impl<T> Lease<Vec<T>> {
    pub(super) fn as_ref(&self) -> Result<&[T]> {
        ensure!(!self.slot.is_empty(), "empty PP4 packet");
        Ok(&self.slot)
    }
}

impl<T: Default> Drop for Lease<T> {
    fn drop(&mut self) {
        // The only source of slots is take(). A closed worker no longer
        // needs this packet and the failed send drops its storage here.
        let _ = self.owner.try_send(std::mem::take(&mut self.slot));
    }
}

pub(super) struct Plane {
    data: PinnedBuf<u8>,
    len: usize,
}

impl Plane {
    fn new(size: usize) -> Result<Self> {
        Ok(Self {
            data: PinnedBuf::zeroed(size)?,
            len: 0,
        })
    }

    fn begin(&mut self, len: usize) -> Result<&mut [u8]> {
        let dst = self
            .data
            .get_mut(..len)
            .context("PP4 pinned plane too small")?;
        self.len = len;
        Ok(dst)
    }
}

impl AsRef<[u8]> for Plane {
    fn as_ref(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

/// Only the unsplit TP1 cut observer ever needs a pageable copy. It
/// writes a local reference file and sends no packet to a second device.
pub(super) enum Storage {
    Observation(Vec<u8>),
    Crossing(Lease<Vec<Plane>>),
}

impl Storage {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::Observation(bytes) => bytes,
            Self::Crossing(lease) => lease.slot[0].as_ref(),
        }
    }

    pub(super) fn write(&mut self, len: usize) -> Result<&mut [u8]> {
        match self {
            Self::Observation(bytes) => Ok(bytes),
            Self::Crossing(lease) => lease.slot[0].begin(len),
        }
    }

    pub(super) fn taps(&self) -> &[Plane] {
        match self {
            Self::Observation(_) => &[],
            Self::Crossing(lease) => &lease.slot[1..],
        }
    }

    fn taps_mut(&mut self) -> Result<&mut [Plane]> {
        let Self::Crossing(lease) = self else {
            anyhow::bail!("TP1 observation cannot carry PP4 taps");
        };
        Ok(&mut lease.slot[1..])
    }

    pub(super) fn write_tap(&mut self, index: usize, len: usize) -> Result<&mut [u8]> {
        self.taps_mut()?
            .get_mut(index)
            .context("unplanned PP4 tap")?
            .begin(len)
    }

    // Carry layer 20 onward by exchanging its buffer for an empty,
    // equally sized one. The first owner then gets a full slot back.
    pub(super) fn forward(&mut self, from: &mut Self) -> Result<()> {
        let src = from.taps_mut()?;
        let dst = self
            .taps_mut()?
            .get_mut(..src.len())
            .context("excess PP4 taps")?;
        ensure!(
            src.iter()
                .zip(dst.iter())
                .all(|(a, b)| a.data.len() == b.data.len()),
            "PP4 tap capacities differ"
        );
        dst.swap_with_slice(src);
        Ok(())
    }
}

pub(in crate::qwen4_moe) struct Packets(Option<Bank<Vec<Plane>>>);

impl Packets {
    pub(in crate::qwen4_moe) fn new(plan: &SM70ExecutionPlan, arena: &WeightArena) -> Result<Self> {
        if plan.qwen4_stages.is_none() {
            return Ok(Self(None));
        }
        let budget = plan
            .qwen4_chunks
            .context("missing PP4 pinned packet budget")?;
        let stage = arena.header.reserved as usize;
        ensure!(
            stage < 4
                && (1..=8).contains(&budget.buffers_per_cut)
                && budget.host_bytes
                    == budget.packet_bytes.iter().sum::<usize>() * budget.buffers_per_cut
                && budget.added_device_bytes == 0,
            "invalid PP4 pinned packet plan"
        );
        if stage == 3 {
            return Ok(Self(None));
        }
        let rows = plan.prefill_chunk.max(plan.mtp_steps + 1);
        let size = Shape::new(rows)?.bytes();
        let taps = if plan.mtp_steps == 0 {
            0
        } else {
            [0, 1, 3][stage]
        };
        let capacity = size + taps * rows * 4096;
        ensure!(
            capacity == budget.packet_bytes[stage],
            "wrong PP4 pinned packet capacity"
        );
        let mut slots = Vec::with_capacity(budget.buffers_per_cut);
        for _ in 0..budget.buffers_per_cut {
            let mut planes = vec![Plane::new(size)?];
            for _ in 0..taps {
                planes.push(Plane::new(rows * 4096)?);
            }
            slots.push(planes);
        }
        tracing::info!(
            stage,
            cut = CUTS[stage + 1],
            packets = slots.len(),
            pinned_bytes = capacity * slots.len(),
            "PP4 pinned host packets ready"
        );
        Ok(Self(Some(Bank::new(slots)?)))
    }

    pub(super) fn take(&self) -> Result<Storage> {
        let mut lease = self.0.as_ref().context("missing PP4 packet pool")?.take()?;
        lease.as_ref()?;
        for plane in &mut lease.slot {
            plane.len = 0;
        }
        Ok(Storage::Crossing(lease))
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What Qwen4-MoE switches on in the communicator when the cards have no NVLink
//! (`onecat_plan::q4_links`).

use anyhow::{Context, Result};
use onecat_ops::{Comm, CommRoute, Session};
use onecat_plan::SM70ExecutionPlan;
use onecat_plan::q4_links::copy_path_call_bytes;
use tracing::{info, warn};

pub(super) fn step_shape(plan: &SM70ExecutionPlan, steps: usize) -> (usize, usize) {
    onecat_plan::q4_links::step_shape(
        crate::blocks::resolve_max_batch(plan),
        plan.prefill_chunk,
        steps,
        plan.vram.total_vram_bytes,
    )
}

fn reserved_rows(plan: &SM70ExecutionPlan, hidden: usize) -> usize {
    if plan.q4_links.any_host_sum() {
        let (tokens, chats) = step_shape(plan, plan.mtp_steps);
        plan.q4_links.reservation_rows(tokens, chats, hidden)
    } else {
        plan.prefill_chunk
    }
}

fn check_processors() {
    static CHECK: std::sync::Once = std::sync::Once::new();
    CHECK.call_once(|| match std::thread::available_parallelism() {
        Ok(n) if n.get() < 8 => warn!(
            "ONECAT_Q4_HOST_SUM can use only {n} processors, fewer than 8. Keep two free to avoid delaying sums"
        ),
        Err(error) => warn!(%error, "ONECAT_Q4_HOST_SUM processor count INCONCLUSIVE"),
        Ok(_) => {}
    });
}

/// Card memory the switches take on this plan's cards once they are on.
pub(super) fn planned_link_bytes(plan: &SM70ExecutionPlan, hidden_size: usize) -> usize {
    plan.q4_links
        .stage_bytes(plan.tp_size, reserved_rows(plan, hidden_size), hidden_size)
}

/// Switches the copy engines on and allocates their buffers. Every rank calls it once, after its
/// weights and before its runner: the runner sizes the KV cache by the card memory that is free
/// then, so the buffers are counted, and no prompt allocates.
pub fn arm_links(
    sess: &Session,
    comm: Option<&Comm>,
    plan: &SM70ExecutionPlan,
    hidden_size: usize,
) -> Result<()> {
    let links = plan.q4_links;
    let Some(comm) = comm.filter(|_| links.copy_path || links.copy_scatter || links.any_host_sum())
    else {
        return Ok(());
    };
    let route = comm.route();
    if links.any_host_sum() {
        match route {
            CommRoute::Host if hidden_size == 2048 => {
                comm.set_host_sum_routes(links.host_sum, links.host_sum_long)?;
                if comm.rank() == 0 {
                    if links.host_sum {
                        check_processors();
                    }
                    info!(
                        short = links.host_sum,
                        long = links.host_sum_long,
                        "ONECAT_Q4_HOST_SUM routes on four host-mapped ranks"
                    );
                }
                if !links.host_sum_long && !links.copy_path && !links.copy_scatter {
                    return Ok(());
                }
            }
            CommRoute::Peer => {
                if comm.rank() == 0 {
                    warn!("ONECAT_Q4_HOST_SUM inactive, direct peer access");
                }
                if !links.copy_scatter && !links.copy_path {
                    return Ok(());
                }
            }
            _ => anyhow::bail!(
                "ONECAT_Q4_HOST_SUM needs host-mapped TP4 with 2048 columns, got {route:?}, {hidden_size}"
            ),
        }
    }
    let name = match (links.copy_scatter, route) {
        (true, CommRoute::Host | CommRoute::Peer) => {
            comm.set_copy_scatter(true)?;
            "ONECAT_Q4_COPY_SCATTER"
        }
        (false, CommRoute::Host) if links.copy_path => {
            comm.set_copy_path(true)?;
            "ONECAT_Q4_COPY_PATH"
        }
        (false, CommRoute::Host) if links.host_sum_long => "ONECAT_Q4_HOST_SUM_LONG",
        _ => {
            if comm.rank() == 0 {
                warn!(
                    ?route,
                    "the copy engines stay off: ONECAT_Q4_COPY_PATH is for cards that meet in host \
                     RAM, ONECAT_Q4_COPY_SCATTER for any without NVLink"
                );
            }
            return Ok(());
        }
    };
    let call = copy_path_call_bytes(reserved_rows(plan, hidden_size), hidden_size);
    comm.reserve_copy_path(call, sess.compute_stream())
        .with_context(|| format!("{name}: no room for the staging buffers"))?;
    if comm.rank() == 0 {
        info!(
            ?route,
            card_mib = planned_link_bytes(plan, hidden_size) >> 20,
            host_mib_per_card = if route == CommRoute::Host {
                call >> 20
            } else {
                0
            },
            "{name} on: the large exchanges of a prompt use the copy engines"
        );
    }
    Ok(())
}

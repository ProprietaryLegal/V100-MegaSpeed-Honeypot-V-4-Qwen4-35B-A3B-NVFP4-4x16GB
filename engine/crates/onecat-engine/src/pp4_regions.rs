// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Disjoint contiguous PP4 KV ranges. The same physical pages carry the
//! target, its index quartets and the last stage's unwrapped draft KV.

use anyhow::{Context, Result, ensure};
use onecat_plan::SM70ExecutionPlan;

const PAGE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region {
    pub slot: usize,
    /// Physical page, added to the block table. Positions stay chat-relative.
    pub first_page: usize,
    /// Exact token limit, excluding final page padding.
    pub context: usize,
}

pub(super) fn regions(plan: &SM70ExecutionPlan) -> Result<Vec<Region>> {
    ensure!(
        plan.pp_size == 4 && plan.tp_size == 1 && plan.block_size == PAGE,
        "PP4 regions require four TP1 stages with 16-token pages"
    );
    let stages = plan
        .qwen4_stages
        .as_ref()
        .context("missing PP4 KV budgets")?;
    // The stage loader requires its planned count, then KV arena reserves
    // the final page as a dummy. Page zero is available on every stage.
    let mut common = plan.vram.num_kv_blocks;
    for stage in stages {
        common = common.min(stage.num_kv_blocks);
    }
    partition(
        plan.max_concurrency,
        plan.max_context,
        common.checked_sub(1).context("empty PP4 KV arena")?,
    )
}

fn partition(chats: usize, context: usize, usable: usize) -> Result<Vec<Region>> {
    ensure!(
        (1..=4).contains(&chats) && (4096..=262144).contains(&context),
        "invalid PP4 region count {chats} or context {context}"
    );
    // Keep one full-length region available for a long document. Divide
    // spare pages evenly, shortest first, for smallest-fitting admission.
    let longest = context.div_ceil(PAGE);
    ensure!(
        usable >= longest + chats - 1,
        "{usable} usable PP4 pages cannot hold a {context}-token chat and {} other chats",
        chats - 1
    );
    let mut remaining = usable.min(chats * longest) - longest;
    let mut first_page = 0;
    let mut out = Vec::with_capacity(chats);
    for slot in 0..chats - 1 {
        let pages = remaining / (chats - 1 - slot);
        out.push(Region {
            slot,
            first_page,
            context: context.min(pages * PAGE),
        });
        first_page += pages;
        remaining -= pages;
    }
    out.push(Region {
        slot: chats - 1,
        first_page,
        context,
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp4_rounds::{Checkpoint, Cursor, Key};

    #[test]
    fn pp4_regions_keep_one_full_context_and_balance_the_rest() -> Result<()> {
        // Measured four-chat hold16 plan, 42,156 pages including one dummy.
        // 42,155 - 16,384 = 25,771 pages. The remainder goes to slot 2.
        let ranges = partition(4, 262144, 42155)?;
        assert_eq!(
            ranges
                .iter()
                .map(|r| (r.slot, r.first_page, r.context))
                .collect::<Vec<_>>(),
            [
                (0, 0, 137440),
                (1, 8590, 137440),
                (2, 17180, 137456),
                (3, 25771, 262144)
            ]
        );
        assert!(partition(4, 262144, 16386).is_err());
        assert!(partition(1, 262144, 16383).is_err());
        assert!(partition(5, 4096, 42155).is_err());
        assert!(partition(0, 4096, 42155).is_err());
        Ok(())
    }

    #[test]
    fn pp4_regions_reserve_page_padding_without_extending_context() -> Result<()> {
        for n in 1..=4 {
            let ranges = partition(n, 4097, 42155)?;
            assert_eq!(ranges.len(), n);
            for (i, region) in ranges.iter().enumerate() {
                assert_eq!(
                    (region.slot, region.first_page, region.context),
                    (i, i * 257, 4097)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn pp4_regions_offset_physical_pages_only() -> Result<()> {
        let ranges = partition(4, 262144, 42155)?;
        let region = ranges[3];
        let key = Key {
            slot: region.slot,
            generation: 3,
        };
        let mut cursor = Cursor {
            base: 0,
            logical: 27,
        };
        let prompt = cursor.prompt(key, region.first_page, &[248045, 846], region.context)?;
        assert_eq!(prompt.positions, [0, 1]);
        assert_eq!(prompt.block_table, [25771]);
        assert_eq!(prompt.slot_mapping, [412336, 412337]);
        assert_eq!(prompt.reset_state_slots, [27]);
        cursor.base = 262136;
        let cp = Checkpoint {
            key,
            page: cursor,
            anchor: 760,
        };
        let row = cp.row(region.first_page, region.context)?;
        assert_eq!(row.base_kv_lens, [262136]);
        assert_eq!(row.block_table.last(), Some(&42154));
        assert_eq!(
            row.verify_slot_mapping,
            (674472..674480).collect::<Vec<_>>()
        );
        assert_eq!(row.out_state_slots, (28..36).collect::<Vec<_>>());
        assert_eq!(row.mtp_seq_slots, [3]);
        assert!(
            cp.advance(1)?
                .last_sample(key, region.first_page, 803, region.context)
                .is_ok()
        );
        assert!(
            cp.advance(8)?
                .last_sample(key, region.first_page, 803, region.context)
                .is_err()
        );
        Ok(())
    }
}

// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use super::*;

/// An idle region that keeps a chat, `hit` rows of it usable.
fn kept(hit: usize) -> Option<Offer> {
    Some(Offer { hit, empty: false })
}

/// The regions of four chats at a context of 262,144 on four 16,144 MiB cards.
const REGIONS: [usize; 4] = [137_152, 137_152, 137_168, 262_144];
const CONTEXT: usize = 262_144;
/// The start folder's limit for a request that names none.
const LIMIT: usize = 32_768;

struct Region {
    capacity: usize,
    last_use: usize,
    chat: Option<(usize, usize)>,
}

/// Chats in turn, one request at a time: `turns` are (chat, prompt rows).
/// Returns the rows read in each turn. A region keeps the last chat it served.
fn read_in_turn(turns: &[(usize, usize)]) -> Vec<usize> {
    let mut regions = REGIONS.map(|capacity| Region {
        capacity,
        last_use: 0,
        chat: None,
    });
    let mut read = Vec::new();
    for (time, &(chat, rows)) in turns.iter().enumerate() {
        let needed = demand(rows, LIMIT, CONTEXT);
        regions.sort_by_key(|r| r.last_use); // as `admit` does
        let offers = regions.iter().map(|r| {
            let hit = r.chat.map_or(0, |(id, n)| if id == chat { n } else { 0 });
            let empty = r.chat.is_none();
            (r.capacity, Some(Offer { hit, empty }))
        });
        let Placement::Run(index) = choose(needed, offers) else {
            panic!("chat {chat} found no region for {needed} rows");
        };
        let region = &mut regions[index];
        let hit = region
            .chat
            .map_or(0, |(id, n)| if id == chat { n } else { 0 });
        read.push(rows - hit);
        region.last_use = time + 1;
        region.chat = Some((chat, rows));
    }
    read
}

/// `rounds` turns of each chat in order, each 1,000 rows longer than the last.
fn in_order(starts: &[usize], rounds: usize) -> Vec<(usize, usize)> {
    (0..rounds)
        .flat_map(|r| {
            starts
                .iter()
                .enumerate()
                .map(move |(i, n)| (i, n + 1000 * r))
        })
        .collect()
}

fn expect_kept(starts: &[usize]) {
    let read = read_in_turn(&in_order(starts, 4));
    let mut want = starts.to_vec();
    want.resize(starts.len() * 4, 1000);
    assert_eq!(read, want, "chats of {starts:?} rows");
}

#[test]
fn pp4_slots_three_chats_in_turn_keep_their_regions() {
    expect_kept(&[50_000; 3]);
}

#[test]
fn pp4_slots_four_chats_in_turn_keep_their_regions() {
    expect_kept(&[50_000; 4]);
}

#[test]
fn pp4_slots_a_long_chat_beside_three_keeps_the_large_region() {
    // 150,000 rows and the limit fit the region of 262,144 only.
    assert!(demand(150_000, LIMIT, CONTEXT) > 137_168);
    for starts in [
        [150_000, 50_000, 50_000, 50_000],
        [50_000, 50_000, 150_000, 50_000],
        [50_000, 50_000, 50_000, 150_000],
    ] {
        expect_kept(&starts);
    }
}

/// A server that has run for a while: every region keeps a chat nobody goes on with.
#[test]
fn pp4_slots_live_chats_in_turn_replace_four_old_ones() {
    for live in [
        &[50_000; 3][..],
        &[50_000; 4],
        &[150_000, 50_000, 50_000],
        &[50_000, 50_000, 50_000, 150_000],
    ] {
        let old = [50_000; 4];
        let mut turns = in_order(&old, 1);
        turns.extend(in_order(live, 4).into_iter().map(|(id, n)| (id + 4, n)));
        let mut want = old.to_vec();
        want.extend(live);
        want.resize(4 + live.len() * 4, 1000);
        assert_eq!(read_in_turn(&turns), want, "live chats of {live:?} rows");
    }
}

#[test]
fn pp4_slots_a_fifth_chat_takes_the_region_longest_unused() {
    let mut turns = in_order(&[50_000; 4], 1);
    turns.extend([
        (4, 50_000),
        (1, 51_000),
        (2, 51_000),
        (3, 51_000),
        (0, 51_000),
    ]);
    // The fifth replaced chat 0. The other three were kept.
    let mut want = vec![50_000; 5];
    want.extend([1000, 1000, 1000, 51_000]);
    assert_eq!(read_in_turn(&turns), want);
}

#[test]
fn pp4_slots_keep_longest_valid_hit_then_smallest_empty_then_longest_unused() {
    // The measured turn repeats 57,078 rows and appends 658. Reserve the
    // 262,144-row slot for long chats unless it owns a better checkpoint.
    let needed = demand(57_078 + 658, 400, 262_144);
    assert_eq!(needed, 58_136);
    assert_eq!(
        choose(needed, [(262_144, kept(57_078)), (65_536, kept(4096))]),
        Placement::Run(0),
    );
    let empty = Some(Offer {
        hit: 0,
        empty: true,
    });
    assert_eq!(
        choose(needed, [(262_144, empty), (65_536, empty)]),
        Placement::Run(1),
    );
    // Two old chats: the first is the one longest unused.
    assert_eq!(
        choose(needed, [(262_144, kept(0)), (65_536, kept(0))]),
        Placement::Run(0),
    );
    assert_eq!(
        choose(needed, [(65_536, kept(0)), (262_144, empty)]),
        Placement::Run(1),
    );
    assert_eq!(
        choose(needed, [(262_144, kept(0)), (57_736, kept(57_078))]),
        Placement::Run(0),
    );
}

#[test]
fn pp4_slots_never_split_a_request_or_starve_a_free_slot() {
    let slots = [
        (262_144, None),
        (65_536, kept(0)),
        (65_536, None),
        (65_536, None),
    ];
    assert_eq!(choose(106_000, slots), Placement::Wait);
    assert_eq!(choose(4239, slots), Placement::Run(1));
    assert_eq!(choose(262_145, slots), Placement::TooLarge);
    assert_eq!(choose(65_536, [(65_536, None); 4]), Placement::Wait);
    assert_eq!(demand(65_535, usize::MAX, 65_536), 65_536);
    assert_eq!(demand(65_537, 1, 65_536), 65_537);
}

#[test]
fn pp4_slots_full_context_counts_only_individually_large_enough_regions() -> Result<()> {
    let caps = [262_144, 131_072, 131_072, 131_072];
    assert_eq!(caps.iter().sum::<usize>() / 262_144, 2);
    assert_eq!(super::super::full_slots(262_144, caps)?, 1);
    assert_eq!(super::super::full_slots(131_072, caps)?, 4);
    assert!(super::super::full_slots(262_144, [131_072; 2]).is_err());
    Ok(())
}

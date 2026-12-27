// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn each_context_tap_has_its_place_after_the_mix() {
    let mut p = vec![
        Hc, HcGather, Tap, GdnIn, Recurrent, GdnOut, HcReduce, Hc, HcGather, Router, Shared,
        Experts, HcReduce,
    ];
    for i in [20, 24, 28, 32, 36] {
        assert!(layer_ok(i, &p));
    }
    assert!(!layer_ok(16, &p));
    p.swap(1, 2);
    assert!(!layer_ok(20, &p));
}

#[test]
fn only_whole_nonfinal_rows_cover_the_four_questions() {
    for (request, start) in [
        (0, 0),
        (60_000, 57_344),
        (120_000, 118_784),
        (230_000, 229_376),
    ] {
        assert_eq!(selected(start, 4096, start + 4096, false), Some(request));
        assert_eq!(selected(start + 1, 4096, start + 4097, false), None);
        assert_eq!(selected(start, 4095, start + 4095, false), None);
        assert_eq!(selected(start, 4096, start + 4095, false), None);
        assert_eq!(selected(start, 4096, start + 4096, true), None);
    }
    assert_eq!(selected(4096, 4096, 8192, false), None);
}

#[test]
fn pair_wait_and_four_way_wait_are_different_and_additive() {
    let t = [3., 7., 10., 16.];
    // Pairs 0/1 and 2/3. 4 + 6 excess us on four cards.
    assert_eq!(divide(QueryExchange, t), (6.5, 2.5));
    assert_eq!(divide(HcGather, t), (3., 6.));
    assert_eq!(divide(Experts, t), (9., 0.));
    assert_eq!(divide(IndexGather, t), (3., 6.));
}

#[test]
fn repeated_score_tiles_must_each_have_their_page_selection() {
    let mut p = vec![
        Hc,
        HcGather,
        AttentionIn,
        Keys,
        IndexPrep,
        IndexScore,
        IndexTop,
        IndexScore,
        IndexTop,
        IndexGather,
        QueryExchange,
        Pages,
        ReturnExchange,
        Combine,
        AttentionOut,
        HcReduce,
        Hc,
        HcGather,
        Router,
        Shared,
        Experts,
        HcReduce,
    ];
    assert!(layer_ok(3, &p));
    assert!(!layer_ok(2, &p));
    p.remove(6);
    assert!(!layer_ok(3, &p));
}

#[test]
fn two_reductions_and_a_router_per_layer_are_required() {
    let p = [
        Hc, HcGather, GdnIn, Recurrent, GdnOut, HcReduce, Hc, HcGather, Router, Shared, Experts,
        HcReduce,
    ];
    assert!(layer_ok(2, &p));
    for i in 0..p.len() {
        let mut spoiled = p.to_vec();
        spoiled.remove(i);
        assert!(!layer_ok(2, &spoiled), "missing {:?}", p[i]);
    }
    assert!(layer_ok(
        0,
        &[
            Hc, GdnIn, Recurrent, GdnOut, AllReduce, Hc, Router, Shared, Experts, AllReduce, Hc
        ]
    ));
}

// Arithmetic reference for the full 40-layer schedule with one score tile
// per attention layer. These are unit intervals, not claimed device times.
fn schedule() -> Vec<Part> {
    let mut p = vec![
        Setup,
        WordLookup,
        WordSubmit,
        EmbedLookup,
        EmbedReduce,
        Embed,
    ];
    for i in 0..40 {
        p.push(Gate(i));
        if i == 1 {
            p.extend([WordWait, WordMix]);
        }
        let mix = if i == 0 {
            &[Hc][..]
        } else {
            &[Hc, HcGather][..]
        };
        let reduction = if i == 0 { AllReduce } else { HcReduce };
        p.extend(mix);
        if [20, 24, 28, 32, 36].contains(&i) {
            p.push(Tap);
        }
        if (i + 1) % 4 == 0 {
            p.extend([
                AttentionIn,
                Keys,
                IndexPrep,
                IndexScore,
                IndexTop,
                IndexGather,
                QueryExchange,
                Pages,
                ReturnExchange,
                Combine,
                AttentionOut,
            ]);
        } else {
            p.extend([GdnIn, Recurrent, GdnOut]);
        }
        p.push(reduction);
        p.extend(mix);
        p.extend([Router, Shared, Experts, reduction]);
        if i == 0 {
            p.push(Hc);
        }
    }
    p.extend([Gate(40), Hc, HcGather, State, ContextKv]);
    p
}

#[test]
fn real_geometry_closes_and_rejects_a_lost_rank_or_mark() -> Result<()> {
    let ticket = Ticket {
        target: 60_000,
        pages: 3840,
        start: 57344,
        mode: ReadMode::Parts,
        ranks: Mutex::new(vec![]),
        sent: Instant::now(),
    };
    // 6 setup, 41 gates, 2 PLE, layer 0, 29 GDN, 10 attention, 5 taps, 4 tail.
    let n = 6 + 41 + 2 + 11 + 29 * 12 + 10 * 20 + 5 + 4;
    assert_eq!(schedule().len(), n);
    let mut rows = (0..4)
        .map(|rank| {
            let unit = rank as f64 + 1.;
            let gpu = unit * n as f64;
            Row {
                rank,
                dispatch: 3.,
                done: gpu + 10.,
                cut: Some(Cut {
                    workspace: 160 * 1024 * 1024,
                    gpu,
                    copy: 120.,
                    lookup: 32.,
                    ahead: 17.,
                    parts: schedule().into_iter().map(|x| (x, unit)).collect(),
                }),
            }
        })
        .collect::<Vec<_>>();
    let data = report(&ticket, &rows)?;
    assert_eq!(data["marks"], 620);
    eprintln!("ARITHMETIC {data}");
    assert!(report::validate(&schedule(), 2).is_err());
    let mut two = vec![];
    for part in schedule() {
        two.push(part);
        if part == IndexTop {
            two.extend([IndexScore, IndexTop]);
        }
    }
    report::validate(&two, 2)?;
    assert!(report::validate(&two, 1).is_err());
    assert_eq!(two.len() + 3, 640);
    let p = &data["parts_us"];
    assert_eq!(p["Experts"], 100.);
    assert_eq!(p["HostResidual"], 7.);
    assert_eq!(p["Recurrent"], 75.);
    assert_eq!(p["HcGather"], 79.);
    assert_eq!(data["layer0_inclusive_us"], 27.5);
    let sum = p
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_f64().unwrap())
        .sum::<f64>();
    assert_eq!(sum, (4 * n + 10) as f64);
    assert!(report(&ticket, &rows[..3]).is_err());
    rows[3].rank = 2;
    assert!(report(&ticket, &rows).is_err());
    rows[3].rank = 3;
    let c = rows[1].cut.as_mut().unwrap();
    c.gpu *= 1.1;
    assert!(report(&ticket, &rows).is_err());
    let c = rows[1].cut.as_mut().unwrap();
    c.gpu = (2 * n) as f64;
    c.parts[15].0 = Tap;
    assert!(report(&ticket, &rows).is_err());
    Ok(())
}

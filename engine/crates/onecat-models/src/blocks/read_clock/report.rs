// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::collections::BTreeMap;

use super::*;
use serde_json::{Value, json};

pub(super) fn validate(tags: &[Part], score_passes: usize) -> Result<()> {
    let mut rest = tags
        .strip_prefix(&[
            Setup,
            WordLookup,
            WordSubmit,
            EmbedLookup,
            EmbedReduce,
            Embed,
        ])
        .context("setup or embedding")?;
    for i in 0..40 {
        rest = rest
            .strip_prefix(&[Gate(i)])
            .context("missing layer boundary")?;
        if i == 1 {
            rest = rest
                .strip_prefix(&[WordWait, WordMix])
                .context("word table")?;
        }
        let end = rest
            .iter()
            .position(|&p| p == Gate(i + 1))
            .context("missing layer end")?;
        let layer = &rest[..end];
        if i % 4 == 3 {
            ensure!(
                layer.iter().filter(|&&p| p == IndexScore).count() == score_passes,
                "layer {i} needs {score_passes} index score passes"
            );
        }
        ensure!(layer_ok(i, layer), "layer {i} unexpected path {layer:?}");
        rest = &rest[end..];
    }
    ensure!(
        rest == [Gate(40), Hc, HcGather, State, ContextKv],
        "end of target or drafter {rest:?}"
    );
    Ok(())
}

fn mean(t: [f64; 4]) -> f64 {
    t.iter().sum::<f64>() / 4.
}

pub(super) fn report(ticket: &Ticket, rows: &[Row]) -> Result<Value> {
    let rows: &[Row; 4] = rows.try_into().ok().context("need four ranks")?;
    let done = rows.each_ref().map(|r| r.done);
    let dispatch = rows.each_ref().map(|r| r.dispatch);
    let wall = done.into_iter().fold(0., f64::max);
    ensure!(
        rows.iter().enumerate().all(|(i, r)| r.rank == i
            && r.done > r.dispatch
            && r.done.is_finite()
            && r.dispatch.is_finite()
            && r.dispatch >= 0.),
        "rank or host timing"
    );
    let mut data = json!({
        "pages":ticket.pages,"arm":ticket.mode,"target":ticket.target,"start":ticket.start,"rows":ROWS,
        "wall_us":wall,"done_us":done,"dispatch_us":dispatch
    });
    if ticket.mode == ReadMode::Bare {
        ensure!(rows.iter().all(|r| r.cut.is_none()), "marked bare control");
        return Ok(data);
    }
    let [Some(a), Some(b), Some(c), Some(d)] = rows.each_ref().map(|r| r.cut.as_ref()) else {
        anyhow::bail!("incomplete device coverage")
    };
    let cuts = [a, b, c, d];
    let tags: Vec<_> = a.parts.iter().map(|v| v.0).collect();
    // Four FP32 scores per 16-token page, only a quarter of the
    // queries local. The workspace also reserves 4096 bytes of padding.
    ensure!(
        ticket.pages > 0 && ticket.pages <= 1_048_576 && a.workspace > 4096,
        "index shape"
    );
    let capacity = (a.workspace - 4096) / (ticket.pages as usize * 16);
    ensure!(capacity > 0, "no index row fits");
    let passes = 1024usize.div_ceil(capacity);
    validate(&tags, passes)?;
    data["score_passes_per_layer"] = json!(passes);
    data["workspace_bytes"] = json!(a.workspace);
    for (r, cut) in rows.iter().zip(cuts) {
        ensure!(
            cut.workspace == a.workspace && cut.parts.iter().map(|v| v.0).eq(tags.iter().copied()),
            "rank path diverged"
        );
        let sum = cut.parts.iter().map(|v| v.1).sum::<f64>();
        ensure!(
            cut.gpu > 0.
                && cut.gpu.is_finite()
                && cut.copy > 0.
                && cut.copy.is_finite()
                && cut.parts.iter().all(|v| v.1 >= 0. && v.1.is_finite())
                && (sum - cut.gpu).abs() <= cut.gpu * 0.001
                && cut.gpu <= (r.done - r.dispatch) * 1.001,
            "rank {} event sum {sum}, stream {}, worker {}",
            r.rank,
            cut.gpu,
            r.done - r.dispatch
        );
    }
    let mut costs = BTreeMap::<Part, f64>::new();
    let mut layer0 = 0.;
    let mut layer = None;
    let mut skew = 0.;
    let mut exchange = BTreeMap::<String, [f64; 2]>::new();
    for (i, mut tag) in tags.iter().copied().enumerate() {
        if let Gate(n) = tag {
            layer = Some(n);
            tag = Gate(0);
        }
        let times = cuts.map(|c| c.parts[i].1);
        if layer == Some(0) && tag != Gate(0) {
            layer0 += mean(times);
        }
        let (common, wait) = divide(tag, times);
        *costs.entry(tag).or_default() += common;
        skew += wait;
        if matches!(
            tag,
            QueryExchange
                | ReturnExchange
                | EmbedReduce
                | HcGather
                | HcReduce
                | AllReduce
                | IndexGather
        ) {
            let entry = exchange.entry(format!("{tag:?}")).or_default();
            entry[0] += common;
            entry[1] += wait;
        }
    }
    let mut parts = BTreeMap::new();
    for (p, v) in costs {
        let key = if p == Gate(0) {
            "LayerBoundary".to_string()
        } else {
            format!("{p:?}")
        };
        parts.insert(key, v);
    }
    let gpu = cuts.map(|c| c.gpu);
    // Worker wall beyond the two outside events. It includes the cost
    // of enqueueing the first stamp and returning from the existing sync.
    let outside = mean(done) - mean(dispatch) - mean(gpu);
    parts.insert("Dispatch".into(), mean(dispatch));
    parts.insert("HostResidual".into(), outside);
    parts.insert("PeerSkew".into(), skew);
    parts.insert("LastRank".into(), wall - mean(done));
    data["parts_us"] = json!(parts);
    data["marks"] = json!(tags.len() + 3);
    data["gpu_us"] = json!(gpu);
    data["exchange_common_skew_us"] = json!(exchange);
    data["layer0_inclusive_us"] = json!(layer0);
    data["word_copy_us"] = json!(cuts.map(|c| c.copy));
    data["word_cpu_us"] = json!(cuts.map(|c| c.lookup));
    data["ahead_cpu_us"] = json!(cuts.map(|c| c.ahead));
    Ok(data)
}

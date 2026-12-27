// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which kernels of a decode layer run as their small programs (safe Rust).
//
// The programs one Qwen4 decode layer launches are larger together than the 128 KB
// instruction cache of a V100 SM, so every layer fetches part of them again. Each switch
// replaces one of them by a smaller program with the same bytes out.

use anyhow::Result;
use onecat_plan::switches::parse_switch;
use onecat_plan::{KvCodecKind, ModelConfig, SM70ExecutionPlan};
use tracing::{info, warn};

/// The switches, read once when the model is built. All off by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SmallPrograms {
    /// `ONECAT_Q4_SLIM_HC`: one program for both hyper-connection steps of a layer.
    pub(super) hc: bool,
    /// `ONECAT_Q4_HC_OVERLAP`: normalize during the low-rank exchange.
    overlap: bool,
    /// `ONECAT_Q4_SLIM_W13`: the rolled gate and up projection of the experts.
    pub(super) w13: bool,
    /// Single-chat VEC4 down projection with one row group per expert.
    pub(super) solo_w2: bool,
    /// `ONECAT_Q4_SLIM_GDN`: the verify step of a GDN layer with one convolution body.
    pub(super) gdn: bool,
    /// Split a short verification batch by query in dense DCP attention.
    pub(super) dcp_tiles: bool,
    /// Prepare three rotary tables and one shared slot map in a single pass.
    pub(super) join_step: bool,
}

/// Rows of a full round: the last word and seven guesses. Both round programs serve only these.
const ROUND_ROWS: i32 = 8;
/// KV length the graph of a short round is recorded for.
const SHORT_KV: i32 = 2048;
/// Two FP32 partials (values and one weight) of 8 rows x 8 heads x 16 splits.
const TILES_WORKSPACE: usize = 8 * 8 * 16 * (256 + 1) * 4;

/// What of the model and of this start decides whether the two round programs can work.
#[derive(Debug, Clone, Copy)]
pub(super) struct RoundLayout {
    kv_codec: KvCodecKind,
    tp_size: usize,
    dcp_size: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    block_size: usize,
    max_context: usize,
    graphs: bool,
    guesses: usize,
    indexer: bool,
    step_rope: bool,
    workspace_bytes: usize,
}

impl RoundLayout {
    pub(super) fn new(
        plan: &SM70ExecutionPlan,
        model: &ModelConfig,
        guesses: usize,
        indexer: bool,
        step_rope: bool,
        workspace_bytes: usize,
    ) -> Self {
        Self {
            kv_codec: plan.kv_codec,
            tp_size: plan.tp_size,
            dcp_size: plan.dcp_size,
            q_heads: model.num_attention_heads / plan.tp_size,
            kv_heads: (model.num_key_value_heads / plan.tp_size).max(1),
            head_dim: model.head_dim,
            rotary_dim: model.rotary_dim,
            block_size: plan.block_size,
            max_context: plan.max_context,
            graphs: plan.enable_cudagraph,
            guesses,
            indexer,
            step_rope,
            workspace_bytes,
        }
    }

    /// Why `ONECAT_Q4_DCP_TILES` can do nothing here. The kernel refuses any other layout
    /// (`dispatch_tiles` in dcp_paged_attn.cu), so the old attention has to run it.
    fn tiles_blocked(&self) -> Option<&'static str> {
        let heads = (self.q_heads, self.kv_heads, self.head_dim);
        if self.kv_codec != KvCodecKind::Int8PerTokenHead {
            Some("it reads INT8 KV only (--kv-codec int8)")
        } else if self.dcp_size != 2 || heads != (4, 1, 256) || self.block_size != 16 {
            Some("it needs pairs of cards with 4 query heads and 1 KV head of width 256 each")
        } else if self.guesses != 7 {
            Some("it needs rounds of seven guesses")
        } else if !self.graphs || self.max_context < SHORT_KV as usize {
            Some("it needs the recorded graph of a round within 2,048 tokens")
        } else if self.workspace_bytes < TILES_WORKSPACE {
            Some("the work space is too small")
        } else {
            None
        }
    }

    /// Why `ONECAT_Q4_JOIN_STEP` can do nothing here.
    fn join_blocked(&self) -> Option<&'static str> {
        if !self.step_rope {
            Some("it joins the rotary rows of a step, and ONECAT_Q4_STEP_ROPE is off")
        } else if (self.tp_size, self.dcp_size) != (4, 2) || self.block_size != 16 {
            Some("it needs four cards in pairs")
        } else if !self.indexer || self.rotary_dim != 64 {
            Some("it needs the attention index and rotary rows of width 64")
        } else if self.guesses != 7 {
            Some("it needs rounds of seven guesses")
        } else {
            None
        }
    }
}

impl SmallPrograms {
    pub(super) fn from_env() -> Result<Self> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// What of the switches works in this layout. The forward pass sees only this.
    pub(super) fn applied(self, layout: &RoundLayout) -> Self {
        Self {
            solo_w2: self.solo_w2 && layout.tp_size == 1,
            dcp_tiles: self.dcp_tiles && layout.tiles_blocked().is_none(),
            join_step: self.join_step && layout.join_blocked().is_none(),
            ..self
        }
    }

    /// Whether this attention call runs as query tiles.
    pub(super) fn tiles_at(self, seqs: i32, tokens: i32, max_q: i32, max_kv: i32) -> bool {
        self.dcp_tiles && (seqs, tokens, max_q, max_kv) == (1, ROUND_ROWS, ROUND_ROWS, SHORT_KV)
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let on = |name: &str| parse_switch(name, lookup(name).as_deref());
        Ok(Self {
            hc: on("ONECAT_Q4_SLIM_HC")?,
            overlap: on("ONECAT_Q4_HC_OVERLAP")?,
            solo_w2: on("ONECAT_Q4_SOLO_W2")?,
            w13: on("ONECAT_Q4_SLIM_W13")?,
            gdn: on("ONECAT_Q4_SLIM_GDN")?,
            dcp_tiles: on("ONECAT_Q4_DCP_TILES")?,
            join_step: on("ONECAT_Q4_JOIN_STEP")?,
        })
    }

    // Only full writing rounds, never an eight-row remainder of a prompt.
    pub(super) fn hc_program(self, rows: i32, mode: i32) -> i32 {
        if self.overlap && rows == 8 && matches!(mode, 1 | 3) {
            2
        } else {
            i32::from(self.hc)
        }
    }

    /// One line for each round program asked for: `Ok` when it works here, `Err` when it cannot
    /// and why. `NAME=1` stands only in an `Ok` line, so that a reader of the log can count on it.
    fn round_lines(self, layout: &RoundLayout) -> Vec<Result<&'static str, String>> {
        let line = |on: &'static str, name: &str, blocked: Option<&str>| match blocked {
            None => Ok(on),
            Some(why) => Err(format!("{name} inactive: {why}")),
        };
        let mut lines = Vec::new();
        if self.solo_w2 {
            lines.push(line(
                "ONECAT_Q4_SOLO_W2=1 TP1 four/eight-row expert down projection",
                "ONECAT_Q4_SOLO_W2",
                (layout.tp_size != 1).then_some("requires TP1"),
            ));
        }
        if self.join_step {
            lines.push(line(
                "ONECAT_Q4_JOIN_STEP=1 joined rotary rows and target slots",
                "ONECAT_Q4_JOIN_STEP",
                layout.join_blocked(),
            ));
        }
        if self.dcp_tiles {
            lines.push(line(
                "ONECAT_Q4_DCP_TILES=1 short DCP, one query per block",
                "ONECAT_Q4_DCP_TILES",
                layout.tiles_blocked(),
            ));
        }
        lines
    }

    /// Says in the log which switches are on; silent when none is asked for.
    pub(super) fn log(self, layout: &RoundLayout, rank: usize) {
        for line in self.round_lines(layout) {
            match line {
                Ok(on) => info!(rank, "{on}"),
                Err(off) => warn!(rank, "{off}"),
            }
        }
        if self.overlap {
            info!(rank, "ONECAT_Q4_HC_OVERLAP=1 eight-row TP4 HC exchange");
        }
        if self.hc || self.w13 || self.gdn {
            info!(
                rank,
                hc = self.hc,
                w13 = self.w13,
                gdn = self.gdn,
                "small decode programs on (ONECAT_Q4_SLIM_*)"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(set: &[(&str, &str)]) -> Result<SmallPrograms> {
        SmallPrograms::from_lookup(|name| {
            set.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| (*v).to_string())
        })
    }

    #[test]
    fn joined_step_is_independent_and_strict() -> Result<()> {
        let key = "ONECAT_Q4_JOIN_STEP";
        let off = read(&[])?;
        assert_eq!(off, read(&[(key, "0")])?);
        assert_eq!(
            read(&[(key, "1")])?,
            SmallPrograms {
                join_step: true,
                ..off
            }
        );
        assert!(read(&[(key, "true")]).is_err());
        Ok(())
    }

    #[test]
    fn tile_switch_is_independent_and_strict() -> Result<()> {
        let key = "ONECAT_Q4_DCP_TILES";
        assert_eq!(read(&[])?, read(&[(key, "0")])?);
        assert_eq!(
            read(&[(key, "1")])?,
            SmallPrograms {
                dcp_tiles: true,
                ..read(&[])?
            }
        );
        assert!(read(&[(key, "true")]).is_err());
        Ok(())
    }

    /// Four cards, Qwen4-35B-A3B, INT8 KV, seven guesses, 262,144 tokens.
    fn layout() -> RoundLayout {
        RoundLayout {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            tp_size: 4,
            dcp_size: 2,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 256,
            rotary_dim: 64,
            block_size: 16,
            max_context: 262_144,
            graphs: true,
            guesses: 7,
            indexer: true,
            step_rope: true,
            workspace_bytes: 1_052_672,
        }
    }

    /// The kernel takes INT8 only. A short
    /// round over any other KV has to be recorded with the old attention.
    #[test]
    fn short_rounds_run_as_tiles_over_int8_kv_only() -> Result<()> {
        let on = read(&[("ONECAT_Q4_DCP_TILES", "1")])?;
        let taken = |kv_codec| {
            let used = on.applied(&RoundLayout {
                kv_codec,
                ..layout()
            });
            used.tiles_at(1, 8, 8, 2048)
        };
        let got = [
            KvCodecKind::Int8PerTokenHead,
            KvCodecKind::Fp16,
            KvCodecKind::Fp8E4m3,
            KvCodecKind::Tq4Nc,
        ]
        .map(taken);
        assert_eq!(got, [true, false, false, false], "int8, fp16, fp8, tq4_nc");
        Ok(())
    }

    #[test]
    fn the_log_says_on_only_where_a_round_program_works() -> Result<()> {
        type Change = fn(&mut RoundLayout);
        const JOIN: &str = "ONECAT_Q4_JOIN_STEP";
        const TILES: &str = "ONECAT_Q4_DCP_TILES";
        let asked = read(&[(JOIN, "1"), (TILES, "1")])?;
        // What changes, whether each still works, and a word the reason must have.
        let cases: [(Change, bool, bool, &str); 14] = [
            (|_| {}, true, true, ""),
            (|l| l.step_rope = false, false, true, "ONECAT_Q4_STEP_ROPE"),
            (|l| l.kv_codec = KvCodecKind::Fp16, true, false, "INT8"),
            (|l| l.kv_codec = KvCodecKind::Fp8E4m3, true, false, "INT8"),
            (|l| l.indexer = false, false, true, "index"),
            (|l| l.rotary_dim = 128, false, true, "rotary"),
            (|l| l.q_heads = 6, true, false, "query heads"),
            (|l| l.head_dim = 128, true, false, "256"),
            (|l| l.graphs = false, true, false, "graph"),
            (|l| l.max_context = 2047, true, false, "2,048"),
            (|l| l.workspace_bytes -= 1, true, false, "work space"),
            (|l| l.block_size = 8, false, false, "pairs"),
            (|l| l.guesses = 5, false, false, "seven"),
            (|l| (l.tp_size, l.q_heads) = (2, 8), false, false, "pairs"),
        ];
        for (n, (change, join, tiles, word)) in cases.into_iter().enumerate() {
            let mut l = layout();
            change(&mut l);
            let used = asked.applied(&l);
            assert_eq!((used.join_step, used.dcp_tiles), (join, tiles), "case {n}");
            let lines = asked.round_lines(&l);
            assert_eq!(lines.len(), 2, "case {n}");
            for (line, name, works) in [(&lines[0], JOIN, join), (&lines[1], TILES, tiles)] {
                let text = match line {
                    Ok(on) => (*on).to_string(),
                    Err(off) => off.clone(),
                };
                // The words tests/pair.sh looks for.
                assert_eq!(
                    text.contains(&format!("{name}=1")),
                    works,
                    "case {n}: {text}"
                );
                assert_eq!(line.is_ok(), works, "case {n}: {text}");
                if !works {
                    assert!(text.starts_with(&format!("{name} inactive: ")), "{text}");
                    assert!(text.contains(word) && !text.contains("=1"), "{text}");
                }
            }
        }
        // Not asked for: nothing said, nothing on.
        assert!(read(&[])?.round_lines(&layout()).is_empty());
        assert_eq!(read(&[])?.applied(&layout()), read(&[])?);
        Ok(())
    }

    #[test]
    fn overlap_is_only_for_a_full_eight_row_mix() -> Result<()> {
        let key = "ONECAT_Q4_HC_OVERLAP";
        assert!(read(&[(key, "yes")]).is_err());
        for slim in ["0", "1"] {
            let normal = i32::from(slim == "1");
            let off = read(&[("ONECAT_Q4_SLIM_HC", slim)])?;
            assert_eq!(off, read(&[("ONECAT_Q4_SLIM_HC", slim), (key, "0")])?);
            let on = read(&[("ONECAT_Q4_SLIM_HC", slim), (key, "1")])?;
            for rows in [1, 7, 8, 9, 64, 72] {
                for mode in [0, 1, 3, 4] {
                    assert_eq!(off.hc_program(rows, mode), normal);
                    let full = rows == 8 && matches!(mode, 1 | 3);
                    assert_eq!(on.hc_program(rows, mode), if full { 2 } else { normal });
                }
            }
        }
        Ok(())
    }

    #[test]
    fn solo_w2_needs_a_single_card_and_valid_switch() -> Result<()> {
        let name = "ONECAT_Q4_SOLO_W2";
        assert!(read(&[(name, "bad")]).is_err());
        assert_eq!(read(&[(name, "0")])?, read(&[])?);
        let opt = read(&[(name, "1")])?;
        assert_eq!(opt.applied(&layout()), read(&[])?);
        let single = RoundLayout {
            tp_size: 1,
            ..layout()
        };
        assert_ne!(opt.applied(&single), read(&[])?);
        Ok(())
    }

    #[test]
    fn nothing_set_is_todays_path() {
        let off = SmallPrograms {
            hc: false,
            overlap: false,
            w13: false,
            solo_w2: false,
            gdn: false,
            dcp_tiles: false,
            join_step: false,
        };
        assert_eq!(read(&[]).unwrap(), off);
        for zero in ["", "0", " 0 "] {
            assert_eq!(read(&[("ONECAT_Q4_SLIM_HC", zero)]).unwrap(), off);
        }
    }

    #[test]
    fn each_switch_turns_on_its_own_program_only() {
        let hc = read(&[("ONECAT_Q4_SLIM_HC", "1")]).unwrap();
        assert_eq!((hc.hc, hc.w13, hc.gdn), (true, false, false));
        let w13 = read(&[("ONECAT_Q4_SLIM_W13", "1")]).unwrap();
        assert_eq!((w13.hc, w13.w13, w13.gdn), (false, true, false));
        let gdn = read(&[("ONECAT_Q4_SLIM_GDN", "1")]).unwrap();
        assert_eq!((gdn.hc, gdn.w13, gdn.gdn), (false, false, true));
    }

    #[test]
    fn a_value_that_is_neither_0_nor_1_stops_the_start() {
        for bad in ["2", "on", "true", "-1"] {
            let err = read(&[("ONECAT_Q4_SLIM_W13", bad)]).unwrap_err();
            assert!(err.to_string().contains("ONECAT_Q4_SLIM_W13"), "{err}");
        }
    }
}

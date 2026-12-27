// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Values of the `ONECAT_Q4_*` switches.

use anyhow::{Result, bail};

/// `1` is on, `0`, empty or unset is off. Anything else is an error, so that a run never
/// measures the old path under the name of the new one.
pub fn parse_switch(name: &str, value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("{name}={other}: expected 0 or 1"),
    }
}

/// One extra set of one-chat graph executables with timing nodes. Allow 64 KiB
/// per slot, including the short and long verify graphs. TP1 has separate
/// HC and W2 stages. The mutually exclusive read clock is TP4 only.
pub const fn clock_reserve_bytes(enabled: bool, tp: usize) -> usize {
    match (enabled, tp) {
        (false, _) => 0,
        (true, 1) => 1536 * 65536,
        (true, _) => 1024 * 65536,
    }
}

/// A read control has exactly the timing run's KV budget and dispatch span.
/// Only Parts records CUDA events. Both use the existing stream fence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ReadMode {
    #[default]
    Off,
    Bare,
    Parts,
}

impl ReadMode {
    pub fn is_off(&self) -> bool {
        *self == Self::Off
    }

    pub(crate) fn check_prompt(
        self,
        chunk: usize,
        dcp: usize,
        scheduler: &crate::SchedulerPolicyConfig,
        kv: crate::KvCodecKind,
    ) -> Result<()> {
        if !self.is_off()
            && (chunk != 4096
                || dcp != 2
                || scheduler.prefill_lane
                || scheduler.qsa_index.is_sharded()
                || kv != crate::KvCodecKind::Int8PerTokenHead)
        {
            bail!(
                "ONECAT_Q4_READ_CLOCK needs 4096 main rows, DCP2, INT8 KV and a replicated index"
            );
        }
        Ok(())
    }

    fn resolve(read: bool, bare: bool, round: bool) -> Result<Self> {
        match (read, bare, round) {
            (false, false, _) => Ok(Self::Off),
            (false, true, _) => bail!("ONECAT_Q4_READ_BARE requires ONECAT_Q4_READ_CLOCK=1"),
            (true, _, true) => {
                bail!("ONECAT_Q4_READ_CLOCK and ONECAT_Q4_ROUND_CLOCK need separate runs")
            }
            (true, true, false) => Ok(Self::Bare),
            (true, false, false) => Ok(Self::Parts),
        }
    }
}

fn clock_layout(
    tp: usize,
    mesh: bool,
    round: bool,
    k: usize,
    dynamic: bool,
    kv: crate::KvCodecKind,
) -> bool {
    match (tp, k) {
        (1, 3 | 7) => round && !dynamic && kv == crate::KvCodecKind::Int8PerTokenHead,
        (4, 7) => mesh,
        _ => false,
    }
}

pub(crate) fn validated_clocks(
    config: &crate::EngineConfig,
    model: &crate::ModelConfig,
    mesh: bool,
    spec: (crate::SpecAccelPolicy, usize),
    dynamic: bool,
    kv: crate::KvCodecKind,
) -> Result<(bool, ReadMode)> {
    let (round, read) = clocks(model.family)?;
    if (round || !read.is_off())
        && !(config.enable_cudagraph
            && config.pp_size == 1
            && spec.0 == crate::SpecAccelPolicy::DFlash2Parallel
            && model.num_hidden_layers == 40
            && clock_layout(config.tp_size, mesh, round, spec.1, dynamic, kv))
    {
        bail!(
            "Q4 clocks need PP1, 40 layers, graphs and DFlash2 on TP4 NVLink with 7 guesses or ONECAT_Q4_ROUND_CLOCK on TP1 INT8 KV with 3 or 7 fixed guesses"
        );
    }
    Ok((round, read))
}

fn clocks(family: crate::ModelFamily) -> Result<(bool, ReadMode)> {
    if family != crate::ModelFamily::Qwen4Moe {
        return Ok((false, ReadMode::Off));
    }
    static SWITCH: std::sync::OnceLock<Result<(bool, ReadMode), String>> =
        std::sync::OnceLock::new();
    SWITCH
        .get_or_init(|| {
            let enabled = |name| {
                let word = std::env::var_os(name).map(|v| v.to_string_lossy().into_owned());
                parse_switch(name, word.as_deref()).map_err(|e| e.to_string())
            };
            let round = enabled("ONECAT_Q4_ROUND_CLOCK")?;
            let read = ReadMode::resolve(
                enabled("ONECAT_Q4_READ_CLOCK")?,
                enabled("ONECAT_Q4_READ_BARE")?,
                round,
            )
            .map_err(|e| e.to_string())?;
            Ok((round, read))
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::{ReadMode, parse_switch};

    #[test]
    fn only_solo_writing_adds_a_timing_layout() {
        use super::clock_layout;
        use crate::KvCodecKind::{Fp16, Int8PerTokenHead as I};
        for k in [3, 7] {
            assert!(clock_layout(1, false, true, k, false, I));
            assert!(!clock_layout(1, false, true, k, true, I));
            assert!(!clock_layout(1, false, true, k, false, Fp16));
            assert!(!clock_layout(1, false, false, k, false, I));
        }
        assert!(!clock_layout(1, false, true, 1, false, I));
        assert!(!clock_layout(4, false, true, 7, false, I));
        assert!(clock_layout(4, true, false, 7, false, I));
    }

    #[test]
    fn read_control_requires_an_explicit_clock() {
        assert_eq!(
            ReadMode::resolve(false, false, false).unwrap(),
            ReadMode::Off
        );
        assert_eq!(
            ReadMode::resolve(true, true, false).unwrap(),
            ReadMode::Bare
        );
        assert_eq!(
            ReadMode::resolve(true, false, false).unwrap(),
            ReadMode::Parts
        );
        assert!(ReadMode::resolve(false, true, false).is_err());
        assert!(ReadMode::resolve(true, false, true).is_err());
        assert!(ReadMode::resolve(true, true, true).is_err());
    }

    #[test]
    fn only_0_and_1_are_values() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(!parse_switch("ONECAT_Q4_X", off).unwrap());
        }
        assert!(parse_switch("ONECAT_Q4_X", Some("1")).unwrap());
        for bad in ["2", "on", "true", "yes", "enabled", "-1"] {
            let err = parse_switch("ONECAT_Q4_X", Some(bad)).unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("ONECAT_Q4_X={bad}: expected 0 or 1")
            );
        }
    }
}

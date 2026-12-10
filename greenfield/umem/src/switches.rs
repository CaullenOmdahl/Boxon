//! Runtime switches: A/B switches that may change while the game runs, so one session can
//! alternate the arms of an A/B (`<scratch>/coord/gpu-docs/ROADMAP.md` R7/R8, toggle-ab.sh) with no load
//! in between and the same streaming state.
//!
//! A switch starts from its environment variable (read on first use) and can be set later through
//! `<VKB_LIVE_SHOT>.toggle` (vkback live.rs, `vkback::switches::apply`). Reading one is a relaxed
//! atomic load, cheap enough for a per-draw check.
//!
//! Adding a switch (owner of the A/B):
//! 1. Check that the code reading it gives a correct result when the value changes between two
//!    reads: no state that was built under the old value and is wrong under the new one (pipelines
//!    already made, images already filled, a half-recorded pass). Write that reason at the static.
//! 2. Define it as a `static` [`Switch`] next to the code that reads it (one place, AGENTS.md rule
//!    3), with the owner, reason and removal condition (rule 2), and replace the env read by
//!    `on()`/`get()`.
//! 3. Add it to `ALL` of its crate (this file's for umem, `vkback::switches::ALL` for vkback).
//! 4. Set its toggles.txt line's `runtime` column to `yes` (vkback tests/policy.rs checks both).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How a switch's text value maps to its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `0` is off (0), anything else on (1): the `VAR=0` convention of every ab switch.
    Flag,
    /// A decimal number (`VKB_PIPE_BUDGET_MS=50`); text that doesn't parse is refused.
    Num,
}

/// Not read from the environment yet.
const UNSET: u64 = u64::MAX;

/// One runtime switch.
pub struct Switch {
    pub name: &'static str,
    pub kind: Kind,
    /// Value when the environment variable is not set.
    pub default: u64,
    v: AtomicU64,
}

impl Switch {
    pub const fn new(name: &'static str, kind: Kind, default: u64) -> Switch {
        Switch { name, kind, default, v: AtomicU64::new(UNSET) }
    }

    /// The text value as a number, or None when it doesn't parse (`Num`).
    pub fn parse(&self, text: &str) -> Option<u64> {
        let t = text.trim();
        match self.kind {
            Kind::Flag => Some(u64::from(t != "0")),
            Kind::Num => t.parse().ok().filter(|&v| v != UNSET),
        }
    }

    pub fn get(&self) -> u64 {
        let v = self.v.load(Relaxed);
        if v != UNSET {
            return v;
        }
        // Two threads may both read the environment here; both store the same value.
        let v = std::env::var(self.name).ok().and_then(|t| self.parse(&t)).unwrap_or(self.default);
        let _ = self.v.compare_exchange(UNSET, v, Relaxed, Relaxed);
        self.v.load(Relaxed)
    }

    pub fn on(&self) -> bool {
        self.get() != 0
    }

    /// Sets the switch from text; returns the old value, or Err when the text doesn't parse.
    // reason: `Err(())` is the established "text did not parse" signal for callers.
    #[allow(clippy::result_unit_err)]
    pub fn set(&self, text: &str) -> Result<u64, ()> {
        let new = self.parse(text).ok_or(())?;
        let old = self.get();
        self.v.store(new, Relaxed);
        Ok(old)
    }
}

/// umem's runtime switches (see the head of this file for adding one).
pub static ALL: &[&Switch] = &[];

/// One `NAME=VALUE` line applied to the first switch of `all` with that name. Ok: (name, old, new);
/// Err: why the line was refused (unknown name, not runtime, unparsable value, no `=`).
pub fn apply_line(all: &[&[&Switch]], line: &str) -> Result<(&'static str, u64, u64), String> {
    let (name, value) = line.split_once('=').ok_or_else(|| format!("{line:?}: no NAME=VALUE"))?;
    let (name, value) = (name.trim(), value.trim());
    let s = all.iter().flat_map(|a| a.iter()).find(|s| s.name == name).ok_or_else(|| format!("{name}: not a runtime switch (toggles.txt runtime column)"))?;
    let old = s.set(value).map_err(|()| format!("{name}={value}: not a number"))?;
    Ok((s.name, old, s.get()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_and_parse() {
        static F: Switch = Switch::new("UMEM_TEST_FLAG_UNSET", Kind::Flag, 1);
        static N: Switch = Switch::new("UMEM_TEST_NUM_UNSET", Kind::Num, 500);
        assert!(F.on());
        assert_eq!(N.get(), 500);
        let all: &[&[&Switch]] = &[&[&F, &N]];
        assert_eq!(apply_line(all, "UMEM_TEST_FLAG_UNSET=0"), Ok(("UMEM_TEST_FLAG_UNSET", 1, 0)));
        assert!(!F.on());
        assert_eq!(apply_line(all, " UMEM_TEST_NUM_UNSET = 50 "), Ok(("UMEM_TEST_NUM_UNSET", 500, 50)));
        assert_eq!(N.get(), 50);
        assert!(apply_line(all, "UMEM_TEST_NUM_UNSET=x").is_err());
        assert_eq!(N.get(), 50, "a refused value leaves the switch as it was");
        assert!(apply_line(all, "UMEM_OTHER=1").is_err());
        assert!(apply_line(all, "UMEM_TEST_FLAG_UNSET").is_err());
        assert_eq!(apply_line(all, "UMEM_TEST_FLAG_UNSET=yes"), Ok(("UMEM_TEST_FLAG_UNSET", 0, 1)));
    }
}

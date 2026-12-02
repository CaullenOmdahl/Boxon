//! Cheap time stamps for the CPU profile (`pf`): the TSC instead of `Instant`.
//!
//! The renderer thread takes ~35,000 timed sections a frame in the world (perf-2 p7: 2.1 M per
//! 60 presents), two clock reads each. `Instant::now` (vDSO `clock_gettime`) was 6.3 % of
//! vkback-live's samples there; "live: call other" alone timed 1.13 M calls with 29 ms of work in
//! them. `rdtsc` is one instruction.
//!
//! Assumption: an invariant TSC, synchronised across cores (every x86-64 CPU this runs on: Zen
//! and later, Intel since Nehalem; the kernel picks `tsc` as clocksource only then, and it does
//! here). Not proven for every host; a non-invariant TSC would skew the profile's times, nothing
//! else. Other targets fall back to `Instant`.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// A point in time for `pf` and short `elapsed` checks.
#[derive(Clone, Copy, Debug)]
pub struct Tick(#[cfg(target_arch = "x86_64")] u64, #[cfg(not(target_arch = "x86_64"))] Instant);

impl Tick {
    #[inline]
    pub fn now() -> Tick {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: rdtsc has no preconditions on x86-64.
            Tick(unsafe { core::arch::x86_64::_rdtsc() })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Tick(Instant::now())
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        #[cfg(target_arch = "x86_64")]
        {
            let d = Tick::now().0.saturating_sub(self.0);
            Duration::from_nanos((d as f64 * ns_per_tick()) as u64)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.0.elapsed()
        }
    }
}

/// Nanoseconds per TSC tick, measured once against `Instant` over 5 ms (precision ~1e-4).
#[cfg(target_arch = "x86_64")]
fn ns_per_tick() -> f64 {
    static NS: OnceLock<f64> = OnceLock::new();
    *NS.get_or_init(|| {
        let (i0, t0) = (Instant::now(), Tick::now().0);
        while i0.elapsed() < Duration::from_millis(5) {
            std::hint::spin_loop();
        }
        let (ns, t1) = (i0.elapsed().as_nanos() as f64, Tick::now().0);
        ns / (t1.saturating_sub(t0).max(1)) as f64
    })
}

/// Calibrates now (backend creation), so the first `elapsed` in a frame does not spin 5 ms.
pub fn calibrate() {
    #[cfg(target_arch = "x86_64")]
    let _ = ns_per_tick();
}

impl Tick {
    /// This point on the profile clock, in nanoseconds since an arbitrary origin (the TSC's, or the
    /// first call's off x86-64): the common clock on which `pf` finds which labels nest.
    #[inline]
    pub fn ns(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            (self.0 as f64 * ns_per_tick()) as u64
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            static BASE: OnceLock<Instant> = OnceLock::new();
            self.0.saturating_duration_since(*BASE.get_or_init(Instant::now)).as_nanos() as u64
        }
    }

    /// Time since `self`, and now on the profile clock (`ns`), from one clock read.
    #[inline]
    fn span(&self) -> (Duration, u64) {
        let now = Tick::now();
        #[cfg(target_arch = "x86_64")]
        let d = Duration::from_nanos((now.0.saturating_sub(self.0) as f64 * ns_per_tick()) as u64);
        #[cfg(not(target_arch = "x86_64"))]
        let d = now.0.saturating_duration_since(self.0);
        (d, now.ns())
    }
}

/// What `pf` takes: an `Instant` (rare labels) or a `Tick` (per-op labels).
pub trait Stamp {
    fn since(&self) -> Duration {
        self.span().0
    }
    /// Time since the stamp, and the end (now) on the profile clock ([`Tick::ns`]).
    fn span(&self) -> (Duration, u64);
}

impl Stamp for Instant {
    #[inline]
    fn span(&self) -> (Duration, u64) {
        (self.elapsed(), Tick::now().ns())
    }
}

impl Stamp for Tick {
    #[inline]
    fn span(&self) -> (Duration, u64) {
        Tick::span(self)
    }
}

#[cfg(test)]
mod tests {
    use super::Tick;
    use std::time::{Duration, Instant};

    #[test]
    fn tick_matches_instant() {
        super::calibrate();
        let (i, t) = (Instant::now(), Tick::now());
        std::thread::sleep(Duration::from_millis(20));
        let (a, b) = (i.elapsed().as_secs_f64(), t.elapsed().as_secs_f64());
        assert!((a - b).abs() < 0.002, "instant {a} tick {b}");
    }
}

//! Closed-loop Dynamic Profile governor core (#211): a pure, deterministic controller that turns
//! per-present timing samples into render-scale, RCAS sharpening, detile budget and mip-drop
//! decisions.
//!
//! Ownership and threading: a [`Governor`] is plain owned state with no clocks, atomics, locks,
//! Vulkan handles or environment reads. The caller owns one per live session, feeds it one
//! [`FrameSample`] per present through [`Governor::tick`] and applies the returned
//! [`GovernorDecision`] itself. Time enters only as the sample count, so the same sample stream
//! always yields the same decision stream (tested).
//!
//! Dataflow per tick: reject an invalid sample (non-finite or non-positive frame time) without
//! touching any state; push `(frame_ms, cpu_ms)` into a 45-frame ring; take the outlier-trimmed
//! (`p10..p90`) means of the last 12 frames (fast window) and of all 45 (slow window); then run
//! the three axes of the issue's classifier:
//!
//! - **Axis A, render scale (DRS) and RCAS:** step one entry of [`SCALE_STEPS`] down after
//!   [`SUSTAIN_DOWN`] consecutive frames of a GPU-bound overload (fast trimmed frame time
//!   `> 1.06 * T` with fast trimmed CPU time `< 0.75 *` that frame time), one entry up after
//!   [`SUSTAIN_UP`] consecutive frames of slow trimmed frame time `< 0.84 * T` while the fast
//!   window is not over budget (a lagging slow window never steps the scale up into an
//!   overload). Nothing moves inside the `[0.84 T, 1.06 T]` deadband. Sharpening follows the scale
//!   ([`coupled_sharpen`]). Runs only when a live scale hook exists
//!   ([`GovernorConfig::scale_hook`]).
//! - **Axis B, detile pacing (`REFRESH_MB`):** while the streaming backlog is non-empty, step the
//!   budget down the [`REFRESH_LADDER`] when the fast trimmed frame time is over `1.05 * T` and
//!   burst it to the top when under `0.85 * T`, at most one change per [`DETILE_DWELL`] frames;
//!   return to the user's baseline as soon as the backlog drains.
//! - **Axis C, VRAM headroom (`MIP_DROP`):** engage a mip drop of 1 after [`VRAM_ENGAGE_FRAMES`]
//!   frames over 92 % of the budget, release it after [`VRAM_RELEASE_FRAMES`] frames under 82 %.
//!
//! Fidelity floors (AGENTS.md rule 8) are constants, not tuning: the scale never goes below
//! [`SCALE_FLOOR`] whatever the configuration says, the detile budget never goes below the
//! bottom of [`REFRESH_LADDER`] (or the user's own lower baseline), and the dynamic mip drop
//! never exceeds [`MIP_DROP_DYNAMIC_MAX`]. Stage attribution (rule 17, the `max(A, B)` trap):
//! a CPU-bound overload never lowers the scale, because a smaller GPU load would not move a
//! frame whose ceiling is the CPU.
//!
//! Wiring status: wired end-to-end into `config_overlay` (`overlay.conf`, `VKB_DYNAMIC_PROFILE`,
//! and the `F10 -> Display` row), `present/menu` (Mini-HUD status), `live/present`
//! (`LiveGovernor`), and the PE scale-hook capability gate (`boxon_core::live_config::has_scale_hook`
//! over `OP_LIVE_OVERLAY` cmd 3). Strictly opt-in (`off` by default) and force-disabled in locked
//! Series S/X and PortWatch profiles (AGENTS.md rules 8, 10, 15).

/// Render-scale steps the governor moves along, lowest first (the issue's quantized table).
pub const SCALE_STEPS: [f32; 8] = [0.67, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00];
/// The lowest render scale the governor may ever request (AGENTS.md rule 8, FSR's `>= 0.67`).
pub const SCALE_FLOOR: f32 = SCALE_STEPS[0];
/// Frames in the slow (recovery) window.
pub const WINDOW_SLOW: usize = 45;
/// Frames in the fast (overload) window.
pub const WINDOW_FAST: usize = 12;
/// Overload bound of the deadband, as a fraction of the frame budget.
pub const OVERLOAD: f32 = 1.06;
/// Headroom bound of the deadband, as a fraction of the frame budget.
pub const HEADROOM: f32 = 0.84;
/// A frame whose CPU time is at least this fraction of its frame time is CPU-bound.
pub const CPU_BOUND_RATIO: f32 = 0.75;
/// Consecutive GPU-bound overload frames before one scale step down.
pub const SUSTAIN_DOWN: u32 = 15;
/// Consecutive headroom frames before one scale step up.
pub const SUSTAIN_UP: u32 = 120;
/// Sharpening added per unit of scale below 1.0.
pub const SHARPEN_GAIN: f32 = 0.8;
/// The most sharpening the scale coupling may produce.
pub const SHARPEN_MAX: f32 = 0.5;
/// Detile budgets the governor moves along (MiB, `config_overlay::REFRESH_MB_CHOICES`).
pub const REFRESH_LADDER: [u32; 4] = crate::config_overlay::REFRESH_MB_CHOICES;
/// Over this fraction of the budget a backlog throttles the detile budget.
pub const DETILE_OVER: f32 = 1.05;
/// Under this fraction of the budget a backlog bursts the detile budget.
pub const DETILE_UNDER: f32 = 0.85;
/// Minimum frames between two detile budget changes.
pub const DETILE_DWELL: u32 = 15;
/// VRAM use over budget that starts the engage count.
pub const VRAM_ENGAGE: f64 = 0.92;
/// VRAM use over budget under which the release count runs.
pub const VRAM_RELEASE: f64 = 0.82;
/// Consecutive frames over [`VRAM_ENGAGE`] before the mip drop engages.
pub const VRAM_ENGAGE_FRAMES: u32 = 8;
/// Consecutive frames under [`VRAM_RELEASE`] before the mip drop releases.
pub const VRAM_RELEASE_FRAMES: u32 = 180;
/// The largest mip drop the governor adds on its own (the issue's `0 -> 1`).
pub const MIP_DROP_DYNAMIC_MAX: u32 = 1;

/// The governor's inputs that do not change per frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GovernorConfig {
    /// Frames per second the governor aims at (`T = 1000 / target_fps`); clamped to `1..=1000`.
    pub target_fps: u32,
    /// Lowest scale the user allows; raised to [`SCALE_FLOOR`] and snapped up to a step.
    pub min_scale: f32,
    /// Highest scale the user allows; snapped down to a step, at most `1.0`.
    pub max_scale: f32,
    /// Scale to start from; snapped to the nearest step inside `[min_scale, max_scale]`.
    pub initial_scale: f32,
    /// The user's own sharpening (`0.0..=1.0`): the coupling never returns less.
    pub base_sharpen: f32,
    /// The user's own detile budget in MiB, returned to whenever the backlog drains.
    pub base_refresh_mb: u32,
    /// The user's own mip drop, returned to when the VRAM guard releases.
    pub base_mip_drop: u32,
    /// Whether a live scale hook exists. Without one Axis A never acts and
    /// [`GovernorDecision::scale`] is `None` (the issue's capability gate).
    pub scale_hook: bool,
}

impl Default for GovernorConfig {
    fn default() -> Self {
        Self {
            target_fps: 60,
            min_scale: SCALE_FLOOR,
            max_scale: 1.0,
            initial_scale: 1.0,
            base_sharpen: 0.0,
            base_refresh_mb: 64,
            base_mip_drop: 0,
            scale_hook: true,
        }
    }
}

impl GovernorConfig {
    /// The frame budget `T` in milliseconds.
    pub fn target_ms(&self) -> f32 {
        1000.0 / self.target_fps.clamp(1, 1000) as f32
    }
}

/// One present's measurements, injected by the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSample {
    /// Present-to-present time.
    pub frame_ms: f32,
    /// The live thread's CPU preparation time for the frame (clamped to `0..=frame_ms`).
    pub cpu_ms: f32,
    /// Textures waiting to stream (`dirty` plus `paced_slots`).
    pub stream_backlog: u32,
    /// VRAM in use, bytes.
    pub vram_used: u64,
    /// VRAM budget, bytes; `0` means unknown and leaves Axis C untouched.
    pub vram_budget: u64,
}

/// What the fast window says limits the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The fast window is not full yet.
    Warmup,
    /// Inside or under the deadband.
    Within,
    /// Over budget with the CPU under [`CPU_BOUND_RATIO`] of the frame: the GPU limits it.
    Gpu,
    /// Over budget with the CPU at or over [`CPU_BOUND_RATIO`] of the frame.
    Cpu,
}

/// The actuator values after one tick, and what changed in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GovernorDecision {
    /// Render scale to apply, or `None` when there is no scale hook (leave the scale alone).
    pub scale: Option<f32>,
    /// Present sharpening, `0.0..=1.0`.
    pub sharpen: f32,
    /// Detile budget, MiB.
    pub refresh_mb: u32,
    /// Mip drop for newly created placed views.
    pub mip_drop: u32,
    /// The fast window's classification.
    pub bound: Bound,
    /// `(from, to)` when the scale changed this tick.
    pub scale_step: Option<(f32, f32)>,
    /// `(from, to)` when the detile budget changed this tick.
    pub refresh_step: Option<(u32, u32)>,
    /// `(from, to)` when the mip drop changed this tick.
    pub mip_drop_step: Option<(u32, u32)>,
    /// Fast-window trimmed frame time, when the window is full.
    pub fast_ms: Option<f32>,
    /// Slow-window trimmed frame time, when the window is full.
    pub slow_ms: Option<f32>,
}

/// Sharpening that compensates a render scale: `clamp(base + (1 - scale) * 0.8, 0, 0.5)`, the
/// issue's formula, and never less than `base` itself (a user sharpening above
/// [`SHARPEN_MAX`] is kept, not cut).
pub fn coupled_sharpen(base: f32, scale: f32) -> f32 {
    let base = if base.is_finite() {
        base.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let comp = (base + (1.0 - scale.clamp(0.0, 1.0)) * SHARPEN_GAIN).clamp(0.0, SHARPEN_MAX);
    base.max(comp)
}

/// Outlier-trimmed mean: drops `len / 10` samples from each end (45 -> 4, 12 -> 1), the
/// issue's `p10..p90`. `None` for an empty slice.
pub fn trimmed_mean(samples: &[f32]) -> Option<f32> {
    if samples.is_empty() {
        return None;
    }
    let mut v = [0.0_f32; WINDOW_SLOW];
    let n = samples.len().min(WINDOW_SLOW);
    v[..n].copy_from_slice(&samples[samples.len() - n..]);
    let v = &mut v[..n];
    v.sort_unstable_by(f32::total_cmp);
    let k = n / 10;
    let kept = &v[k..n - k];
    Some(kept.iter().sum::<f32>() / kept.len() as f32)
}

/// Fixed ring of the last [`WINDOW_SLOW`] `(frame_ms, cpu_ms)` samples.
#[derive(Clone, Debug)]
struct Ring {
    frame: [f32; WINDOW_SLOW],
    cpu: [f32; WINDOW_SLOW],
    head: usize,
    len: usize,
}

impl Ring {
    fn push(&mut self, frame: f32, cpu: f32) {
        self.frame[self.head] = frame;
        self.cpu[self.head] = cpu;
        self.head = (self.head + 1) % WINDOW_SLOW;
        self.len = (self.len + 1).min(WINDOW_SLOW);
    }

    /// The last `n` entries of `src`, oldest first, into `out`.
    fn last<'a>(
        &self,
        src: &[f32; WINDOW_SLOW],
        n: usize,
        out: &'a mut [f32; WINDOW_SLOW],
    ) -> &'a [f32] {
        let n = n.min(self.len);
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = src[(self.head + WINDOW_SLOW - n + i) % WINDOW_SLOW];
        }
        &out[..n]
    }
}

/// The governor state machine. See the module docs for the control law.
#[derive(Clone, Debug)]
pub struct Governor {
    cfg: GovernorConfig,
    min_idx: usize,
    max_idx: usize,
    idx: usize,
    ring: Ring,
    over_gpu: u32,
    under: u32,
    refresh_mb: u32,
    since_refresh: u32,
    vram_engaged: bool,
    vram_hi: u32,
    vram_lo: u32,
}

/// Index of the lowest step `>= v`, or the top step.
fn step_at_or_above(v: f32) -> usize {
    SCALE_STEPS
        .iter()
        .position(|&s| s >= v - 1e-4)
        .unwrap_or(SCALE_STEPS.len() - 1)
}

/// Index of the highest step `<= v`, or the bottom step.
fn step_at_or_below(v: f32) -> usize {
    SCALE_STEPS
        .iter()
        .rposition(|&s| s <= v + 1e-4)
        .unwrap_or(0)
}

impl Governor {
    /// A governor for `cfg`; out-of-range or non-finite bounds fall back to the floor / `1.0`.
    pub fn new(cfg: GovernorConfig) -> Self {
        let fin = |v: f32, d: f32| if v.is_finite() { v } else { d };
        // INVARIANT (#211): the scale floor is a constant, never configuration: a user or
        // profile `min_scale` below SCALE_FLOOR is raised to it (AGENTS.md rule 8).
        let min_idx = step_at_or_above(fin(cfg.min_scale, SCALE_FLOOR).max(SCALE_FLOOR));
        let max_idx = step_at_or_below(fin(cfg.max_scale, 1.0).min(1.0)).max(min_idx);
        let init = fin(cfg.initial_scale, 1.0);
        let idx = (0..SCALE_STEPS.len())
            .min_by(|&a, &b| {
                (SCALE_STEPS[a] - init)
                    .abs()
                    .total_cmp(&(SCALE_STEPS[b] - init).abs())
            })
            .unwrap_or(max_idx)
            .clamp(min_idx, max_idx);
        Self {
            cfg,
            min_idx,
            max_idx,
            idx,
            ring: Ring {
                frame: [0.0; WINDOW_SLOW],
                cpu: [0.0; WINDOW_SLOW],
                head: 0,
                len: 0,
            },
            over_gpu: 0,
            under: 0,
            refresh_mb: cfg.base_refresh_mb,
            since_refresh: DETILE_DWELL,
            vram_engaged: false,
            vram_hi: 0,
            vram_lo: 0,
        }
    }

    /// The configuration this governor was built with.
    pub fn config(&self) -> &GovernorConfig {
        &self.cfg
    }

    /// The effective `[min, max]` scale bounds after the floor and step snapping.
    pub fn scale_bounds(&self) -> (f32, f32) {
        (SCALE_STEPS[self.min_idx], SCALE_STEPS[self.max_idx])
    }

    /// The current decision without consuming a sample.
    pub fn current(&self) -> GovernorDecision {
        self.decision(Bound::Warmup, None, None, None, None, None)
    }

    fn mip_drop(&self) -> u32 {
        if self.vram_engaged {
            self.cfg.base_mip_drop.max(MIP_DROP_DYNAMIC_MAX)
        } else {
            self.cfg.base_mip_drop
        }
    }

    fn decision(
        &self,
        bound: Bound,
        scale_step: Option<(f32, f32)>,
        refresh_step: Option<(u32, u32)>,
        mip_drop_step: Option<(u32, u32)>,
        fast_ms: Option<f32>,
        slow_ms: Option<f32>,
    ) -> GovernorDecision {
        let scale = self.cfg.scale_hook.then_some(SCALE_STEPS[self.idx]);
        let sharpen = match scale {
            Some(s) => coupled_sharpen(self.cfg.base_sharpen, s),
            None => coupled_sharpen(self.cfg.base_sharpen, 1.0),
        };
        GovernorDecision {
            scale,
            sharpen,
            refresh_mb: self.refresh_mb,
            mip_drop: self.mip_drop(),
            bound,
            scale_step,
            refresh_step,
            mip_drop_step,
            fast_ms,
            slow_ms,
        }
    }

    /// Consumes one present's sample and returns the actuator values to apply.
    ///
    /// Precondition: none; a sample with a non-finite or non-positive `frame_ms` is an outlier
    /// and is dropped without changing any state or counter. Postcondition: the scale moves by
    /// at most one [`SCALE_STEPS`] entry and stays inside [`Governor::scale_bounds`]; the detile
    /// budget stays at or above `min(REFRESH_LADDER[0], base_refresh_mb)`.
    pub fn tick(&mut self, s: FrameSample) -> GovernorDecision {
        if !s.frame_ms.is_finite() || s.frame_ms <= 0.0 {
            return self.current();
        }
        let cpu = if s.cpu_ms.is_finite() {
            s.cpu_ms.clamp(0.0, s.frame_ms)
        } else {
            0.0
        };
        self.ring.push(s.frame_ms, cpu);
        let t = self.cfg.target_ms();

        let mut buf = [0.0_f32; WINDOW_SLOW];
        let fast_ms = (self.ring.len >= WINDOW_FAST)
            .then(|| trimmed_mean(self.ring.last(&self.ring.frame, WINDOW_FAST, &mut buf)))
            .flatten();
        let fast_cpu = (self.ring.len >= WINDOW_FAST)
            .then(|| trimmed_mean(self.ring.last(&self.ring.cpu, WINDOW_FAST, &mut buf)))
            .flatten();
        let slow_ms = (self.ring.len >= WINDOW_SLOW)
            .then(|| trimmed_mean(self.ring.last(&self.ring.frame, WINDOW_SLOW, &mut buf)))
            .flatten();

        let bound = match (fast_ms, fast_cpu) {
            (Some(f), Some(c)) if f > OVERLOAD * t => {
                // INVARIANT (#211): stage attribution (AGENTS.md rule 17, `max(A, B)`): only a
                // frame whose CPU share is under CPU_BOUND_RATIO counts as GPU-bound; a
                // CPU-bound overload must never lower the render scale.
                if c < CPU_BOUND_RATIO * f {
                    Bound::Gpu
                } else {
                    Bound::Cpu
                }
            }
            (Some(_), Some(_)) => Bound::Within,
            _ => Bound::Warmup,
        };

        let scale_step = self.axis_scale(bound, slow_ms, t);
        let refresh_step = self.axis_detile(s.stream_backlog, fast_ms, t);
        let mip_drop_step = self.axis_vram(s.vram_used, s.vram_budget);
        self.decision(
            bound,
            scale_step,
            refresh_step,
            mip_drop_step,
            fast_ms,
            slow_ms,
        )
    }

    /// Axis A: one step down after a sustained GPU-bound overload, one step up after a sustained
    /// headroom, nothing inside the deadband.
    ///
    /// Postcondition: a step up never happens on a tick whose fast window is over budget
    /// ([`Bound::Gpu`] or [`Bound::Cpu`]).
    fn axis_scale(&mut self, bound: Bound, slow_ms: Option<f32>, t: f32) -> Option<(f32, f32)> {
        if !self.cfg.scale_hook {
            return None;
        }
        self.over_gpu = if bound == Bound::Gpu {
            self.over_gpu.saturating_add(1)
        } else {
            0
        };
        // INVARIANT (#211): the slow window lags a load jump by ~10 frames, so it can still read
        // headroom while the fast window is already over budget. A headroom frame only counts
        // while the fast window agrees (`Within`); otherwise a recovery count built before the
        // jump steps the scale up into the overload and the next SUSTAIN_DOWN frames step it
        // straight back down (ping-pong).
        self.under = match slow_ms {
            Some(m) if m < HEADROOM * t && bound == Bound::Within => self.under.saturating_add(1),
            _ => 0,
        };
        let from = SCALE_STEPS[self.idx];
        if self.over_gpu >= SUSTAIN_DOWN && self.idx > self.min_idx {
            // INVARIANT (#211): one quantized step per SUSTAIN_DOWN frames, never below
            // min_idx (>= SCALE_FLOOR); both counters restart so the next decision sees only
            // frames rendered at the new scale.
            self.idx -= 1;
            self.over_gpu = 0;
            self.under = 0;
            return Some((from, SCALE_STEPS[self.idx]));
        }
        if self.under >= SUSTAIN_UP && self.idx < self.max_idx {
            self.idx += 1;
            self.under = 0;
            self.over_gpu = 0;
            return Some((from, SCALE_STEPS[self.idx]));
        }
        None
    }

    /// Axis B: pace the detile budget while textures are waiting, baseline once they drain.
    fn axis_detile(&mut self, backlog: u32, fast_ms: Option<f32>, t: f32) -> Option<(u32, u32)> {
        let base = self.cfg.base_refresh_mb;
        let from = self.refresh_mb;
        self.since_refresh = self.since_refresh.saturating_add(1);
        let to = if backlog == 0 {
            base
        } else if self.since_refresh < DETILE_DWELL {
            from
        } else {
            match fast_ms {
                Some(f) if f > DETILE_OVER * t => {
                    // INVARIANT (#211): pacing floor: never below the ladder's bottom (or the
                    // user's own lower baseline), AGENTS.md rule 8.
                    let floor = REFRESH_LADDER[0].min(base);
                    REFRESH_LADDER
                        .iter()
                        .rev()
                        .copied()
                        .find(|&m| m < from)
                        .unwrap_or(floor)
                        .max(floor)
                }
                Some(f) if f < DETILE_UNDER * t => {
                    REFRESH_LADDER[REFRESH_LADDER.len() - 1].max(base)
                }
                _ => from,
            }
        };
        if to == from {
            return None;
        }
        self.refresh_mb = to;
        self.since_refresh = 0;
        Some((from, to))
    }

    /// Axis C: hysteresis-guarded mip drop under VRAM pressure.
    fn axis_vram(&mut self, used: u64, budget: u64) -> Option<(u32, u32)> {
        if budget == 0 {
            self.vram_hi = 0;
            self.vram_lo = 0;
            return None;
        }
        let ratio = used as f64 / budget as f64;
        let from = self.mip_drop();
        // INVARIANT (#211): two thresholds with separate consecutive-frame counts; a ratio
        // hovering around either threshold resets its count and cannot chatter.
        if self.vram_engaged {
            self.vram_lo = if ratio < VRAM_RELEASE {
                self.vram_lo + 1
            } else {
                0
            };
            if self.vram_lo >= VRAM_RELEASE_FRAMES {
                self.vram_engaged = false;
                self.vram_lo = 0;
            }
        } else {
            self.vram_hi = if ratio > VRAM_ENGAGE {
                self.vram_hi + 1
            } else {
                0
            };
            if self.vram_hi >= VRAM_ENGAGE_FRAMES {
                self.vram_engaged = true;
                self.vram_hi = 0;
            }
        }
        let to = self.mip_drop();
        (to != from).then_some((from, to))
    }
}

/// Per-session runtime adapter owned by `Live` (`live/present.rs`, #211).
///
/// Zero-cost when `config_overlay::dynamic_profile_enabled()` is false (one relaxed atomic load).
/// When enabled, caches the VRAM budget query at 50 ms intervals, rebuilds the inner [`Governor`]
/// whenever `config_overlay::dynamic_epoch()` changes, pushes each [`GovernorDecision`] to the
/// live actuator atomics without clobbering saved user baselines, and formats a 60-present
/// transition summary for `vk.log`.
#[derive(Default)]
pub struct LiveGovernor {
    gov: Option<Governor>,
    last_epoch: u64,
    last_busy_us: u64,
    vram_cached: (Option<std::time::Instant>, u64, u64),
    no_hook_logged: bool,
    window_steps: u32,
    last_transition: Option<String>,
}

impl LiveGovernor {
    /// Runs one present tick on `vkback-live`.
    pub fn at_present<F, L>(
        &mut self,
        frame_ms: f32,
        busy_us: u64,
        stream_backlog: u32,
        now: std::time::Instant,
        vram_query: F,
        log: &mut L,
    ) where
        F: FnOnce() -> (u64, u64),
        L: FnMut(&str) + ?Sized,
    {
        let cpu_ms = busy_us.saturating_sub(self.last_busy_us) as f32 / 1000.0;
        self.last_busy_us = busy_us;

        if !crate::config_overlay::dynamic_profile_enabled() {
            if self.gov.take().is_some() {
                crate::config_overlay::clear_governor_decision();
                self.no_hook_logged = false;
                self.window_steps = 0;
                self.last_transition = None;
            }
            return;
        }

        let epoch = crate::config_overlay::dynamic_epoch();
        if self.gov.is_none() || self.last_epoch != epoch {
            let cfg = crate::config_overlay::governor_config();
            if !cfg.scale_hook && !self.no_hook_logged {
                log("governor: DRS unavailable (no scale hook); pacing streaming/VRAM only");
                self.no_hook_logged = true;
            } else if cfg.scale_hook {
                self.no_hook_logged = false;
            }
            let g = Governor::new(cfg);
            let cur = g.current();
            crate::config_overlay::apply_governor_decision(&cur);
            self.gov = Some(g);
            self.last_epoch = epoch;
        }

        let (vram_used, vram_budget) = match self.vram_cached.0 {
            Some(ts) if now.duration_since(ts).as_millis() < 50 => (self.vram_cached.1, self.vram_cached.2),
            _ => {
                let (used, budget) = vram_query();
                self.vram_cached = (Some(now), used, budget);
                (used, budget)
            }
        };

        let Some(g) = self.gov.as_mut() else { return };
        let d = g.tick(FrameSample {
            frame_ms,
            cpu_ms,
            stream_backlog,
            vram_used,
            vram_budget,
        });
        crate::config_overlay::apply_governor_decision(&d);

        if let Some((from, to)) = d.scale_step {
            self.window_steps += 1;
            let t = g.config().target_ms();
            let (metric, cmp, bound) = if to < from {
                (d.fast_ms.unwrap_or(frame_ms), ">", format!("{:.1} ms, gpu-bound", OVERLOAD * t))
            } else {
                (d.slow_ms.unwrap_or(frame_ms), "<", format!("{:.1} ms, headroom", HEADROOM * t))
            };
            self.last_transition = Some(format!(
                "scale {from:.2} -> {to:.2} (trimmed {metric:.1} ms {cmp} {bound})"
            ));
        } else if let Some((from, to)) = d.refresh_step {
            self.window_steps += 1;
            self.last_transition = Some(format!("detile {from} -> {to} MiB (backlog={stream_backlog})"));
        } else if let Some((from, to)) = d.mip_drop_step {
            self.window_steps += 1;
            self.last_transition = Some(format!("mip_drop {from} -> {to}"));
        }
    }

    /// Formats the 60-present `vk.log` summary line when the governor is active, and resets the
    /// window transition counter.
    pub fn take_window_line(&mut self) -> Option<String> {
        let g = self.gov.as_ref()?;
        let steps = std::mem::take(&mut self.window_steps);
        let trans = self.last_transition.take();
        let cur = g.current();
        let target = g.config().target_fps;
        if let Some(t) = trans {
            Some(format!("governor: {t}, steps={steps} (target {target} fps)"))
        } else {
            match cur.scale {
                Some(sc) => Some(format!(
                    "governor: active target={target} fps scale={sc:.2} sharpen={:.1} detile={}M mip_drop={} steps=0",
                    cur.sharpen, cur.refresh_mb, cur.mip_drop
                )),
                None => Some(format!(
                    "governor: active target={target} fps scale=n/a (no hook) detile={}M mip_drop={} steps=0",
                    cur.refresh_mb, cur.mip_drop
                )),
            }
        }
    }
}

#[cfg(test)]
mod tests;

//! Pure mouse-to-right-stick camera filter, tear-free raw delta accumulation,
//! and hitch-safe mouse button edge latching (`#515`).
//!
//! Ownership and dataflow:
//! * Pure, OS-independent logic shared between `boxon-hle` (Win32 `WM_INPUT` +
//!   `gameinput.rs` 8 ms poll) and `boxon-gui` / `boxon-ui` configuration.
//! * [`AtomicPair`] packs `(dx: i32, dy: i32)` into one `AtomicU64` with a
//!   `100 ms` stale-delta cutoff so the 8 ms poll thread never observes a torn
//!   diagonal or a post-hitch / post-alt-tab camera whip.
//! * [`MouseButtons`] latches down-edges for `Mouse1..Mouse5` with a bounded
//!   `500 ms` expiry so quick clicks between 8 ms polls never drop, while focus
//!   loss or overlay open clears all held and latched bits immediately.
//! * [`MouseStickState`] maps per-poll `(dx, dy)` to console right-stick axes
//!   `[-1.0, 1.0]` with sensitivity, ADS scaling, inner-deadzone compensation,
//!   response curve exponent, smoothing, Y inversion, and zero-drift decay.
//!
//! Threading: [`AtomicPair`] and [`MouseButtons`] are lock-free `Sync` statics;
//! [`MouseStickConfig`], [`MouseStickState`], and [`SprintToggle`] are plain
//! values owned by the poll loop.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Unconsumed raw mouse deltas older than this are discarded so a frame hitch
/// or Alt+Tab resume never produces a sudden camera whip.
pub const STALE_CUTOFF_MS: u64 = 100;

/// Maximum lifetime of a latched mouse down-edge across a frame hitch before
/// it expires automatically.
pub const LATCH_EXPIRY_MS: u64 = 500;

/// Bitmask constants for `Mouse1..Mouse5` in [`MouseButtons`].
pub const BTN_MOUSE1: u32 = 1 << 0;
pub const BTN_MOUSE2: u32 = 1 << 1;
pub const BTN_MOUSE3: u32 = 1 << 2;
pub const BTN_MOUSE4: u32 = 1 << 3;
pub const BTN_MOUSE5: u32 = 1 << 4;

/// Sensitivity bounds for live adjustment and config validation.
pub const MIN_SENSITIVITY: f32 = 0.10;
pub const MAX_SENSITIVITY: f32 = 5.00;
pub const MIN_ADS_SCALE: f32 = 0.10;
pub const MAX_ADS_SCALE: f32 = 2.00;
pub const MIN_DEADZONE_COMP: f32 = 0.0;
pub const MAX_DEADZONE_COMP: f32 = 0.45;
pub const MIN_EXPONENT: f32 = 0.40;
pub const MAX_EXPONENT: f32 = 2.00;
pub const MIN_SMOOTHING_MS: f32 = 0.0;
pub const MAX_SMOOTHING_MS: f32 = 50.0;

/// Reference raw counts per 8 ms poll that map to full-deflection stick velocity
/// at `sensitivity = 1.0` (calibrated for 800-1600 DPI desktop mice).
const BASE_COUNTS_PER_8MS: f32 = 42.0;

/// Packs `(dx, dy)` into one `u64` (low 32 bits = `dx`, high 32 bits = `dy`).
#[inline]
fn pack_i32_pair(x: i32, y: i32) -> u64 {
    (u64::from(x as u32)) | (u64::from(y as u32) << 32)
}

/// Unpacks `(dx, dy)` from one `u64`.
#[inline]
fn unpack_i32_pair(packed: u64) -> (i32, i32) {
    (packed as u32 as i32, (packed >> 32) as u32 as i32)
}

/// Tear-free lock-free accumulator for paired 2D integer deltas (`#515`).
///
/// INVARIANT (#515): `dx` and `dy` are packed into a single `AtomicU64` updated
/// via CAS and drained via `swap(0, AcqRel)` so a reader never observes a torn
/// diagonal between `dx` and `dy`. Unconsumed deltas older than
/// [`STALE_CUTOFF_MS`] are discarded on drain.
pub struct AtomicPair {
    packed: AtomicU64,
    last_ms: AtomicU64,
}

impl Default for AtomicPair {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicPair {
    /// Creates a zeroed accumulator.
    pub const fn new() -> Self {
        Self {
            packed: AtomicU64::new(0),
            last_ms: AtomicU64::new(0),
        }
    }

    /// Atomically adds `(dx, dy)` with saturation and records `now_ms`.
    pub fn add(&self, dx: i32, dy: i32, now_ms: u64) {
        if dx == 0 && dy == 0 {
            return;
        }
        let mut cur = self.packed.load(Ordering::Relaxed);
        loop {
            let (cx, cy) = unpack_i32_pair(cur);
            let next = pack_i32_pair(cx.saturating_add(dx), cy.saturating_add(dy));
            match self
                .packed
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
        self.last_ms.store(now_ms, Ordering::Release);
    }

    /// Atomically drains the accumulated `(dx, dy)`. Returns `(0, 0)` if empty
    /// or if the last sample is older than [`STALE_CUTOFF_MS`].
    pub fn drain(&self, now_ms: u64) -> (i32, i32) {
        let raw = self.packed.swap(0, Ordering::AcqRel);
        if raw == 0 {
            return (0, 0);
        }
        let last = self.last_ms.load(Ordering::Acquire);
        if now_ms.saturating_sub(last) > STALE_CUTOFF_MS {
            return (0, 0);
        }
        unpack_i32_pair(raw)
    }

    /// Clears all pending deltas immediately (focus loss, overlay open).
    pub fn clear(&self) {
        self.packed.store(0, Ordering::Release);
        self.last_ms.store(0, Ordering::Release);
    }
}

/// Hitch-safe mouse button state (`Mouse1..Mouse5`) with bounded click-edge
/// latching (`#515`).
///
/// INVARIANT (#515): Quick clicks that press and release between 8 ms polls are
/// preserved via `latched_down` for at most [`LATCH_EXPIRY_MS`], and
/// [`MouseButtons::clear`] wipes both held and latched bits immediately on
/// focus loss or overlay open so stale clicks never leak.
pub struct MouseButtons {
    held: AtomicU32,
    latched_down: AtomicU32,
    latch_deadline_ms: AtomicU64,
}

impl Default for MouseButtons {
    fn default() -> Self {
        Self::new()
    }
}

impl MouseButtons {
    /// Creates an empty button state.
    pub const fn new() -> Self {
        Self {
            held: AtomicU32::new(0),
            latched_down: AtomicU32::new(0),
            latch_deadline_ms: AtomicU64::new(0),
        }
    }

    /// Records a raw down transition for button mask `bits`.
    pub fn set_down(&self, bits: u32, now_ms: u64) {
        if bits == 0 {
            return;
        }
        self.held.fetch_or(bits, Ordering::AcqRel);
        self.latched_down.fetch_or(bits, Ordering::AcqRel);
        self.latch_deadline_ms
            .store(now_ms.saturating_add(LATCH_EXPIRY_MS), Ordering::Release);
    }

    /// Records a raw up transition for button mask `bits`.
    pub fn set_up(&self, bits: u32) {
        if bits == 0 {
            return;
        }
        self.held.fetch_and(!bits, Ordering::AcqRel);
    }

    /// Samples currently held buttons OR'd with any unexpired latched down-edges
    /// and clears the latched edges.
    pub fn sample_and_drain(&self, now_ms: u64) -> u32 {
        let held = self.held.load(Ordering::Acquire);
        let latched = self.latched_down.swap(0, Ordering::AcqRel);
        if latched == 0 {
            return held;
        }
        let deadline = self.latch_deadline_ms.load(Ordering::Acquire);
        if now_ms <= deadline {
            held | latched
        } else {
            held
        }
    }

    /// Clears all held and latched button bits immediately.
    pub fn clear(&self) {
        self.held.store(0, Ordering::Release);
        self.latched_down.store(0, Ordering::Release);
        self.latch_deadline_ms.store(0, Ordering::Release);
    }
}

/// Tunable parameters for virtual right-stick mouse look and sprint mode (`#515`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MouseStickConfig {
    /// Enables virtual right-stick mouse camera look when cursor is captured.
    pub enabled: bool,
    /// Base sensitivity multiplier (`0.10..=5.00`, default `1.0`).
    pub sensitivity: f32,
    /// Multiplier applied while ADS / Left Trigger is active (`0.10..=2.00`).
    pub ads_sensitivity_scale: f32,
    /// Inner deadzone compensation (`0.0..=0.45`, default `0.18`).
    pub deadzone_comp: f32,
    /// Response curve exponent (`0.40..=2.00`, default `0.85`).
    pub exponent: f32,
    /// Exponential smoothing time constant in milliseconds (`0.0..=50.0`).
    pub smoothing_ms: f32,
    /// Inverts vertical look axis when `true`.
    pub invert_y: bool,
    /// `true` for toggle sprint (`L3`), `false` for hold sprint.
    pub sprint_toggle: bool,
}

impl Default for MouseStickConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            sensitivity: 1.0,
            ads_sensitivity_scale: 0.65,
            deadzone_comp: 0.18,
            exponent: 0.85,
            smoothing_ms: 12.0,
            invert_y: false,
            sprint_toggle: false,
        }
    }
}

impl MouseStickConfig {
    /// Clamps every numeric field into its documented safe range.
    pub fn sanitized(mut self) -> Self {
        let clamp_f = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let d = Self::default();
        self.sensitivity = clamp_f(self.sensitivity, MIN_SENSITIVITY, MAX_SENSITIVITY, d.sensitivity);
        self.ads_sensitivity_scale = clamp_f(
            self.ads_sensitivity_scale,
            MIN_ADS_SCALE,
            MAX_ADS_SCALE,
            d.ads_sensitivity_scale,
        );
        self.deadzone_comp = clamp_f(
            self.deadzone_comp,
            MIN_DEADZONE_COMP,
            MAX_DEADZONE_COMP,
            d.deadzone_comp,
        );
        self.exponent = clamp_f(self.exponent, MIN_EXPONENT, MAX_EXPONENT, d.exponent);
        self.smoothing_ms = clamp_f(
            self.smoothing_ms,
            MIN_SMOOTHING_MS,
            MAX_SMOOTHING_MS,
            d.smoothing_ms,
        );
        self
    }

    /// Reads overrides from `BOXON_MOUSE_*` and `BOXON_SPRINT_MODE` environment
    /// variables (falling back to [`Default`] for missing/unparseable values).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        let parse_bool = |name: &str| -> Option<bool> {
            let v = crate::env::var(name)?;
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Some(true),
                "0" | "false" | "no" | "off" => Some(false),
                _ => None,
            }
        };
        let parse_f32 = |name: &str| -> Option<f32> {
            crate::env::var(name)?.trim().parse::<f32>().ok()
        };
        if let Some(b) = parse_bool("MOUSE_CAMERA") {
            cfg.enabled = b;
        }
        if let Some(v) = parse_f32("MOUSE_SENS") {
            cfg.sensitivity = v;
        }
        if let Some(v) = parse_f32("MOUSE_ADS_SCALE") {
            cfg.ads_sensitivity_scale = v;
        }
        if let Some(v) = parse_f32("MOUSE_DEADZONE") {
            cfg.deadzone_comp = v;
        }
        if let Some(v) = parse_f32("MOUSE_CURVE") {
            cfg.exponent = v;
        }
        if let Some(v) = parse_f32("MOUSE_SMOOTHING_MS") {
            cfg.smoothing_ms = v;
        }
        if let Some(b) = parse_bool("MOUSE_INVERT_Y") {
            cfg.invert_y = b;
        }
        if let Some(mode) = crate::env::var("SPRINT_MODE") {
            cfg.sprint_toggle = mode.trim().eq_ignore_ascii_case("toggle");
        }
        cfg.sanitized()
    }

    /// Adjusts `current` sensitivity by `-15%` or `+15%` for live `[` / `]`
    /// ergonomic hotkeys, clamped to `[MIN_SENSITIVITY, MAX_SENSITIVITY]`.
    pub fn step_sensitivity(current: f32, increase: bool) -> f32 {
        let factor = if increase { 1.15 } else { 0.85 };
        let raw = if current.is_finite() {
            current * factor
        } else {
            1.0
        };
        ((raw.clamp(MIN_SENSITIVITY, MAX_SENSITIVITY)) * 100.0).round() / 100.0
    }
}

/// Stateful per-poll filter turning raw mouse `(dx, dy)` into console right
/// stick `(right_x, right_y)` in `[-1.0, 1.0]` (`#515`).
///
/// INVARIANT (#515): When the mouse stops (`dx == 0 && dy == 0`), the output
/// decays cleanly to exact `(0.0, 0.0)` within 2 ticks with zero residual drift.
#[derive(Clone, Copy, Debug, Default)]
pub struct MouseStickState {
    smooth_x: f32,
    smooth_y: f32,
    idle_ticks: u8,
}

impl MouseStickState {
    /// Resets smoothed state to exact zero (e.g. on focus loss or overlay open).
    pub fn reset(&mut self) {
        self.smooth_x = 0.0;
        self.smooth_y = 0.0;
        self.idle_ticks = 0;
    }

    /// Advances the filter by one poll tick (`dt_ms` milliseconds) and returns
    /// `(right_x, right_y)` clamped to `[-1.0, 1.0]`.
    pub fn update(
        &mut self,
        dx: i32,
        dy: i32,
        dt_ms: f32,
        ads: bool,
        cfg: &MouseStickConfig,
    ) -> (f32, f32) {
        if !cfg.enabled {
            self.reset();
            return (0.0, 0.0);
        }
        let cfg = cfg.sanitized();
        let dt = if dt_ms.is_finite() {
            dt_ms.clamp(4.0, 33.3)
        } else {
            8.0
        };

        let (target_x, target_y) = if dx == 0 && dy == 0 {
            self.idle_ticks = self.idle_ticks.saturating_add(1);
            if self.idle_ticks >= 2 {
                self.smooth_x = 0.0;
                self.smooth_y = 0.0;
                return (0.0, 0.0);
            }
            (0.0, 0.0)
        } else {
            self.idle_ticks = 0;
            let scale = cfg.sensitivity * if ads { cfg.ads_sensitivity_scale } else { 1.0 };
            // Normalize delta to an 8 ms reference tick so poll jitter doesn't
            // skew turn speed.
            let time_norm = 8.0 / dt;
            let nx = (dx as f32 * time_norm * scale) / BASE_COUNTS_PER_8MS;
            // Raw Win32 mouse dy is positive downward; console right_y is positive upward.
            let raw_y = if cfg.invert_y { dy as f32 } else { -(dy as f32) };
            let ny = (raw_y * time_norm * scale) / BASE_COUNTS_PER_8MS;

            let mag = (nx * nx + ny * ny).sqrt();
            if mag <= f32::EPSILON {
                (0.0, 0.0)
            } else {
                let clamped_mag = mag.min(1.0);
                let curved = clamped_mag.powf(cfg.exponent);
                let lifted = (cfg.deadzone_comp + (1.0 - cfg.deadzone_comp) * curved).min(1.0);
                let factor = lifted / mag;
                (
                    (nx * factor).clamp(-1.0, 1.0),
                    (ny * factor).clamp(-1.0, 1.0),
                )
            }
        };

        if cfg.smoothing_ms <= 0.01 {
            self.smooth_x = target_x;
            self.smooth_y = target_y;
        } else {
            let alpha = 1.0 - (-dt / cfg.smoothing_ms).exp();
            self.smooth_x += (target_x - self.smooth_x) * alpha;
            self.smooth_y += (target_y - self.smooth_y) * alpha;
        }

        if self.smooth_x.abs() < 0.005 && self.smooth_y.abs() < 0.005 && dx == 0 && dy == 0 {
            self.smooth_x = 0.0;
            self.smooth_y = 0.0;
        }
        (
            self.smooth_x.clamp(-1.0, 1.0),
            self.smooth_y.clamp(-1.0, 1.0),
        )
    }
}

/// Hold-vs-toggle state for PC sprint (`L3` / Left Stick Click, `#515`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SprintToggle {
    prev_pressed: bool,
    active: bool,
}

impl SprintToggle {
    /// Clears toggle state (e.g. on overlay open or focus loss).
    pub fn reset(&mut self) {
        self.prev_pressed = false;
        self.active = false;
    }

    /// Computes whether sprint is active this tick.
    ///
    /// In hold mode (`!toggle_mode`), returns `pressed`. In toggle mode, a
    /// rising edge of `pressed` flips the latch, and stopping movement
    /// (`!moving`) automatically disengages sprint.
    pub fn update(&mut self, pressed: bool, moving: bool, toggle_mode: bool) -> bool {
        if !toggle_mode {
            self.prev_pressed = pressed;
            self.active = false;
            return pressed;
        }
        let rising = pressed && !self.prev_pressed;
        self.prev_pressed = pressed;
        if rising {
            self.active = !self.active;
        }
        if !moving && !pressed {
            self.active = false;
        }
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_pair_accumulates_drains_and_drops_stale_deltas_515() {
        let pair = AtomicPair::new();
        pair.add(10, -20, 1_000);
        pair.add(-3, 7, 1_010);
        assert_eq!(pair.drain(1_050), (7, -13));
        assert_eq!(pair.drain(1_050), (0, 0));

        // Stale cutoff (> 100 ms) discards old deltas so alt-tab/hitch never whips.
        pair.add(150, -90, 2_000);
        assert_eq!(pair.drain(2_000 + STALE_CUTOFF_MS + 1), (0, 0));

        // Clear wipes immediately.
        pair.add(5, 5, 3_000);
        pair.clear();
        assert_eq!(pair.drain(3_001), (0, 0));
    }

    #[test]
    fn mouse_buttons_latch_quick_clicks_expire_and_clear_515() {
        let btns = MouseButtons::new();
        // Quick click pressed and released before poll.
        btns.set_down(BTN_MOUSE1, 1_000);
        btns.set_up(BTN_MOUSE1);
        assert_eq!(btns.sample_and_drain(1_008), BTN_MOUSE1);
        // Next poll sees released state.
        assert_eq!(btns.sample_and_drain(1_016), 0);

        // Latched edge past LATCH_EXPIRY_MS is discarded.
        btns.set_down(BTN_MOUSE2, 2_000);
        btns.set_up(BTN_MOUSE2);
        assert_eq!(btns.sample_and_drain(2_000 + LATCH_EXPIRY_MS + 1), 0);

        // Held button remains active until released or cleared.
        btns.set_down(BTN_MOUSE4, 3_000);
        assert_eq!(btns.sample_and_drain(3_008), BTN_MOUSE4);
        assert_eq!(btns.sample_and_drain(3_800), BTN_MOUSE4);
        btns.clear();
        assert_eq!(btns.sample_and_drain(3_808), 0);
    }

    #[test]
    fn mouse_stick_filter_sensitivity_ads_deadzone_invert_and_zero_drift_515() {
        let mut st = MouseStickState::default();
        let cfg = MouseStickConfig {
            smoothing_ms: 0.0,
            ..Default::default()
        };

        // Small non-zero movement lifts past inner deadzone.
        let (x, y) = st.update(2, 0, 8.0, false, &cfg);
        assert!(x >= cfg.deadzone_comp && x <= 1.0, "x={x}");
        assert_eq!(y, 0.0);

        // ADS scales movement down compared to hipfire.
        let (hip_x, _) = st.update(12, 0, 8.0, false, &cfg);
        let (ads_x, _) = st.update(12, 0, 8.0, true, &cfg);
        assert!(ads_x < hip_x, "ads={ads_x} hip={hip_x}");

        // Upward mouse movement (dy < 0) maps to positive right_y unless inverted.
        let (_, up_y) = st.update(0, -10, 8.0, false, &cfg);
        assert!(up_y > 0.0, "up_y={up_y}");
        let inv_cfg = MouseStickConfig {
            invert_y: true,
            ..cfg
        };
        let (_, inv_y) = st.update(0, -10, 8.0, false, &inv_cfg);
        assert!(inv_y < 0.0, "inv_y={inv_y}");

        // Huge delta clamps cleanly to unit circle [-1.0, 1.0].
        let (cx, cy) = st.update(10_000, -10_000, 8.0, false, &cfg);
        assert!(cx.abs() <= 1.0 && cy.abs() <= 1.0);
        assert!((cx * cx + cy * cy).sqrt() <= 1.0001);

        // Zero-drift invariant: stationary mouse decays to exact (0.0, 0.0) within 2 ticks.
        let smooth_cfg = MouseStickConfig {
            smoothing_ms: 20.0,
            ..Default::default()
        };
        let _ = st.update(25, -15, 8.0, false, &smooth_cfg);
        let _ = st.update(0, 0, 8.0, false, &smooth_cfg);
        assert_eq!(st.update(0, 0, 8.0, false, &smooth_cfg), (0.0, 0.0));
    }

    #[test]
    fn sensitivity_step_and_sprint_toggle_515() {
        assert_eq!(MouseStickConfig::step_sensitivity(1.0, true), 1.15);
        assert_eq!(MouseStickConfig::step_sensitivity(1.0, false), 0.85);
        assert_eq!(MouseStickConfig::step_sensitivity(5.0, true), MAX_SENSITIVITY);
        assert_eq!(MouseStickConfig::step_sensitivity(0.1, false), MIN_SENSITIVITY);

        let mut sprint = SprintToggle::default();
        // Hold mode mirrors pressed.
        assert!(sprint.update(true, true, false));
        assert!(!sprint.update(false, true, false));
        // Toggle mode latches on rising edge while moving, clears when stopping.
        assert!(sprint.update(true, true, true));
        assert!(sprint.update(false, true, true));
        assert!(!sprint.update(false, false, true));
    }
}

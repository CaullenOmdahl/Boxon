//! Live configuration bridge shared across `boxon-hle`, `boxon-gpu-vk`, and `boxon-loader`.
//!
//! Holds lock-free atomics for overlay open state (zero-cost relaxed check in `gameinput.rs`),
//! intentional process shutdown (`#513`), live render scale, live FPS limit / frame pacing
//! interval, and `overlay.conf` startup defaults.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

static OVERLAY_OPEN: AtomicBool = AtomicBool::new(false);
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static RENDER_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
static FPS_LIMIT: AtomicU32 = AtomicU32::new(u32::MAX);
static FRAME_INTERVAL_NS: AtomicU64 = AtomicU64::new(u64::MAX);
static FRAME_INTERVAL_EPOCH: AtomicU64 = AtomicU64::new(0);
static UPSCALER_KIND: AtomicU32 = AtomicU32::new(6);
static BORDERLESS_STATE: AtomicBool = AtomicBool::new(false);
static F10_WNDPROC_MS: AtomicU64 = AtomicU64::new(0);
static OVERLAY_IO_DISABLED: AtomicBool = AtomicBool::new(false);

static SCALE_HOOK: AtomicUsize = AtomicUsize::new(0);
static FPS_HOOK: AtomicUsize = AtomicUsize::new(0);
static FULLSCREEN_HOOK: AtomicUsize = AtomicUsize::new(0);
static QUIT_HOOK: AtomicUsize = AtomicUsize::new(0);

fn monotonic_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Records that a top-level Win32 window procedure handled a `VK_F10` overlay toggle.
pub fn note_d3d12_f10_wndproc() {
    F10_WNDPROC_MS.store(monotonic_ms(), Ordering::Release);
}

/// Returns `true` if a Win32 window procedure already handled `VK_F10` within the last 100 ms.
pub fn f10_handled_by_wndproc_recently() -> bool {
    let last = F10_WNDPROC_MS.load(Ordering::Acquire);
    last != 0 && monotonic_ms().saturating_sub(last) <= 100
}

/// Returns whether the live configuration overlay is currently open.
#[inline]
pub fn is_overlay_open() -> bool {
    OVERLAY_OPEN.load(Ordering::Relaxed)
}

/// Updates whether the live configuration overlay is currently open.
pub fn set_overlay_open(open: bool) {
    OVERLAY_OPEN.store(open, Ordering::Relaxed);
}

/// Marks that intentional process shutdown (`lifecycle::end`) has begun (#513).
///
/// INVARIANT (#513): Must be set before `before_process_end()` / `unixgate::close()` so
/// still-running title threads and crash handlers recognize shutdown-phase teardown and
/// exit cleanly with code `0` instead of emitting false `0x80000003` crash reports.
pub fn mark_shutting_down() {
    SHUTTING_DOWN.store(true, Ordering::Release);
}

/// Returns `true` once intentional process shutdown has begun (#513).
#[inline]
pub fn is_shutting_down() -> bool {
    SHUTTING_DOWN.load(Ordering::Acquire)
}

/// Registers the loader hook called when render scale changes live mid-scene.
pub fn register_scale_hook(hook: fn(f32)) {
    SCALE_HOOK.store(hook as usize, Ordering::Release);
}

/// Whether a live render-scale hook has been registered by the loader (#211 capability gate).
#[inline]
pub fn has_scale_hook() -> bool {
    SCALE_HOOK.load(Ordering::Acquire) != 0
}

/// Registers the loader hook called when FPS limit changes live mid-scene.
pub fn register_fps_hook(hook: fn(u32)) {
    FPS_HOOK.store(hook as usize, Ordering::Release);
}

/// Registers the HLE lifecycle hook invoked when the in-game Quick Menu requests a clean exit
/// (`#397`), allowing the title's suspend/save-flush routines to run instead of aborting from
/// the present thread.
pub fn register_quit_hook(hook: fn()) {
    QUIT_HOOK.store(hook as usize, Ordering::Release);
}

/// Invokes the registered clean-quit hook, if any (`#397`). Returns `true` if a hook was called.
pub fn trigger_quit_hook() -> bool {
    let addr = QUIT_HOOK.load(Ordering::Acquire);
    if addr != 0 {
        // SAFETY: `addr` was stored from a `fn()` via `register_quit_hook`.
        let hook: fn() = unsafe { std::mem::transmute(addr) };
        hook();
        return true;
    }
    false
}

/// Active upscaler kind (`6` = title's own, `7` = AMD FidelityFX).
pub fn set_upscaler_kind(kind: u32) {
    UPSCALER_KIND.store(kind, Ordering::Relaxed);
}

pub fn upscaler_kind() -> u32 {
    UPSCALER_KIND.load(Ordering::Relaxed)
}

/// Sets the live render scale and notifies any registered loader hook.
pub fn set_live_render_scale(scale: f32) {
    let clamped = scale.clamp(0.5, 1.0);
    let prev = RENDER_SCALE_BITS.swap(clamped.to_bits(), Ordering::Relaxed);
    if prev != clamped.to_bits() {
        let addr = SCALE_HOOK.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: `addr` was stored from a `fn(f32)` via `register_scale_hook`.
            let hook: fn(f32) = unsafe { std::mem::transmute(addr) };
            hook(clamped);
        }
    }
}

/// Current live render scale if set (`None` before first live sync).
pub fn live_render_scale() -> Option<f32> {
    let bits = RENDER_SCALE_BITS.load(Ordering::Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

/// Sentinel FPS limit indicating un-overridden title-native `SetFrameIntervalX` pacing (`#218`).
pub const FPS_LIMIT_TITLE_NATIVE: u32 = u32::MAX;

/// Converts an FPS cap (`0` = uncapped, `> 0` = target Hz) to an exact rounded nanosecond frame
/// interval (`60 -> 16_666_667` ns, `0 -> 0` ns).
#[inline]
pub fn fps_to_interval_ns(fps: u32) -> u64 {
    if fps == 0 {
        0
    } else {
        (1_000_000_000 + u64::from(fps) / 2) / u64::from(fps)
    }
}

/// Directly sets or clears (`None` = title-native `SetFrameIntervalX`) the live frame-interval
/// override in nanoseconds (`Some(0)` = uncapped `Duration::ZERO`), bumping the clock epoch on
/// change (`#218`).
pub fn set_live_frame_interval_ns(ns: Option<u64>) {
    // INVARIANT (#218): `FRAME_INTERVAL_NS == u64::MAX` encodes `None` (title-native
    // `SetFrameIntervalX`); `0` encodes uncapped (`Duration::ZERO`); positive values encode exact
    // nanosecond frame intervals.
    match ns.filter(|&v| v != u64::MAX) {
        Some(val) => {
            let approx_fps = (1_000_000_000 + val / 2).checked_div(val).map_or(0, |fps| fps.clamp(1, 1000) as u32);
            let prev_fps = FPS_LIMIT.swap(approx_fps, Ordering::Relaxed);
            let prev_ns = FRAME_INTERVAL_NS.swap(val, Ordering::Relaxed);
            if prev_ns != val || prev_fps != approx_fps {
                FRAME_INTERVAL_EPOCH.fetch_add(1, Ordering::Release);
            }
        }
        None => {
            let prev_fps = FPS_LIMIT.swap(FPS_LIMIT_TITLE_NATIVE, Ordering::Relaxed);
            let prev_ns = FRAME_INTERVAL_NS.swap(u64::MAX, Ordering::Relaxed);
            if prev_ns != u64::MAX || prev_fps != FPS_LIMIT_TITLE_NATIVE {
                FRAME_INTERVAL_EPOCH.fetch_add(1, Ordering::Release);
            }
        }
    }
}

/// Sets the live FPS cap (`0` = uncapped, `u32::MAX` = title-native, `> 0` = capped FPS) and
/// notifies hooks + frame pacer (`#218`).
pub fn set_live_fps_limit(fps: u32) {
    if fps == FPS_LIMIT_TITLE_NATIVE {
        set_live_frame_interval_ns(None);
        return;
    }
    let prev = FPS_LIMIT.swap(fps, Ordering::Relaxed);
    let ns = fps_to_interval_ns(fps);
    let prev_ns = FRAME_INTERVAL_NS.swap(ns, Ordering::Relaxed);
    if prev != fps || prev_ns != ns {
        FRAME_INTERVAL_EPOCH.fetch_add(1, Ordering::Release);
        let addr = FPS_HOOK.load(Ordering::Acquire);
        if addr != 0 {
            // SAFETY: `addr` was stored from a `fn(u32)` via `register_fps_hook`.
            let hook: fn(u32) = unsafe { std::mem::transmute(addr) };
            hook(fps);
        }
    }
}

/// Live frame interval override in nanoseconds (`Some(0)` = uncapped, `None` = no live override).
pub fn frame_interval_override() -> Option<(u64, u64)> {
    let ns = FRAME_INTERVAL_NS.load(Ordering::Relaxed);
    if ns == u64::MAX {
        return None;
    }
    Some((ns, FRAME_INTERVAL_EPOCH.load(Ordering::Acquire)))
}

/// Live mouse-camera / sprint settings shared between `overlay.conf` reloads, Quick Menu,
/// and `boxon-hle::modules::{mouse,gameinput}` (`#515`).
static MOUSE_INIT: AtomicBool = AtomicBool::new(false);
static MOUSE_ENABLED: AtomicBool = AtomicBool::new(true);
static MOUSE_SENS_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static MOUSE_ADS_BITS: AtomicU32 = AtomicU32::new(0.65f32.to_bits());
static MOUSE_DEADZONE_BITS: AtomicU32 = AtomicU32::new(0.18f32.to_bits());
static MOUSE_CURVE_BITS: AtomicU32 = AtomicU32::new(0.85f32.to_bits());
static MOUSE_SMOOTH_BITS: AtomicU32 = AtomicU32::new(12.0f32.to_bits());
static MOUSE_INVERT_Y: AtomicBool = AtomicBool::new(false);
static MOUSE_SPRINT_TOGGLE: AtomicBool = AtomicBool::new(false);
static MOUSE_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Initializes the live [`crate::mouse_stick::MouseStickConfig`] atomics once at startup.
pub fn init_mouse_stick(cfg: crate::mouse_stick::MouseStickConfig) {
    if !MOUSE_INIT.swap(true, Ordering::AcqRel) {
        store_mouse_stick(cfg);
    }
}

/// Applies an updated [`crate::mouse_stick::MouseStickConfig`] live (e.g. after Quick Menu
/// writes `overlay.conf` or `[` / `]` hotkeys step sensitivity) and bumps [`mouse_stick_epoch`].
pub fn apply_mouse_stick(cfg: crate::mouse_stick::MouseStickConfig) {
    MOUSE_INIT.store(true, Ordering::Release);
    store_mouse_stick(cfg);
    MOUSE_EPOCH.fetch_add(1, Ordering::Release);
}

fn store_mouse_stick(cfg: crate::mouse_stick::MouseStickConfig) {
    let c = cfg.sanitized();
    MOUSE_ENABLED.store(c.enabled, Ordering::Relaxed);
    MOUSE_SENS_BITS.store(c.sensitivity.to_bits(), Ordering::Relaxed);
    MOUSE_ADS_BITS.store(c.ads_sensitivity_scale.to_bits(), Ordering::Relaxed);
    MOUSE_DEADZONE_BITS.store(c.deadzone_comp.to_bits(), Ordering::Relaxed);
    MOUSE_CURVE_BITS.store(c.exponent.to_bits(), Ordering::Relaxed);
    MOUSE_SMOOTH_BITS.store(c.smoothing_ms.to_bits(), Ordering::Relaxed);
    MOUSE_INVERT_Y.store(c.invert_y, Ordering::Relaxed);
    MOUSE_SPRINT_TOGGLE.store(c.sprint_toggle, Ordering::Relaxed);
}

/// Reads the current live [`crate::mouse_stick::MouseStickConfig`], lazily initializing from
/// `MouseStickConfig::from_env()` if [`init_mouse_stick`] has not run yet.
pub fn mouse_stick_config() -> crate::mouse_stick::MouseStickConfig {
    if !MOUSE_INIT.load(Ordering::Acquire) {
        init_mouse_stick(crate::mouse_stick::MouseStickConfig::from_env());
    }
    crate::mouse_stick::MouseStickConfig {
        enabled: MOUSE_ENABLED.load(Ordering::Relaxed),
        sensitivity: f32::from_bits(MOUSE_SENS_BITS.load(Ordering::Relaxed)),
        ads_sensitivity_scale: f32::from_bits(MOUSE_ADS_BITS.load(Ordering::Relaxed)),
        deadzone_comp: f32::from_bits(MOUSE_DEADZONE_BITS.load(Ordering::Relaxed)),
        exponent: f32::from_bits(MOUSE_CURVE_BITS.load(Ordering::Relaxed)),
        smoothing_ms: f32::from_bits(MOUSE_SMOOTH_BITS.load(Ordering::Relaxed)),
        invert_y: MOUSE_INVERT_Y.load(Ordering::Relaxed),
        sprint_toggle: MOUSE_SPRINT_TOGGLE.load(Ordering::Relaxed),
    }
    .sanitized()
}

/// Monotonic counter incremented whenever [`apply_mouse_stick`] updates the live config.
pub fn mouse_stick_epoch() -> u64 {
    MOUSE_EPOCH.load(Ordering::Acquire)
}

/// Parses mouse-camera and sprint keys from `overlay.conf` text on top of `base` (`#515`).
pub fn parse_mouse_overlay_conf(
    text: &str,
    mut base: crate::mouse_stick::MouseStickConfig,
) -> crate::mouse_stick::MouseStickConfig {
    let parse_bool = |v: &str| match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    };
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim();
        match k.trim() {
            "mouse_camera" => {
                if let Some(b) = parse_bool(v) {
                    base.enabled = b;
                }
            }
            "mouse_sensitivity" => {
                if let Ok(x) = v.parse::<f32>()
                    && x.is_finite()
                {
                    base.sensitivity = x;
                }
            }
            "mouse_ads_scale" => {
                if let Ok(x) = v.parse::<f32>()
                    && x.is_finite()
                {
                    base.ads_sensitivity_scale = x;
                }
            }
            "mouse_deadzone" => {
                if let Ok(x) = v.parse::<f32>()
                    && x.is_finite()
                {
                    base.deadzone_comp = x;
                }
            }
            "mouse_curve" => {
                if let Ok(x) = v.parse::<f32>()
                    && x.is_finite()
                {
                    base.exponent = x;
                }
            }
            "mouse_smoothing_ms" => {
                if let Ok(x) = v.parse::<f32>()
                    && x.is_finite()
                {
                    base.smoothing_ms = x;
                }
            }
            "mouse_invert_y" => {
                if let Some(b) = parse_bool(v) {
                    base.invert_y = b;
                }
            }
            "sprint_mode" => match v.to_ascii_lowercase().as_str() {
                "toggle" => base.sprint_toggle = true,
                "hold" => base.sprint_toggle = false,
                _ => {}
            },
            _ => {}
        }
    }
    base.sanitized()
}

/// Live rumble gain in dB (`[-30.0, +6.0]`, with `<= -30.0` = true mute) shared between
/// `overlay.conf` reloads, Quick Menu, and `boxon-hle::modules::dualsense_output` (`#540`).
static HAPTICS_GAIN_INIT: AtomicBool = AtomicBool::new(false);
static HAPTICS_GAIN_DB_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
static HAPTICS_EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
fn sanitize_haptics_gain_db(gain_db: f32) -> f32 {
    if !gain_db.is_finite() {
        0.0
    } else {
        gain_db.clamp(-30.0, 6.0)
    }
}

/// Initializes the live rumble gain in dB once at startup.
pub fn init_haptics_gain_db(gain_db: f32) {
    if !HAPTICS_GAIN_INIT.swap(true, Ordering::AcqRel) {
        HAPTICS_GAIN_DB_BITS.store(sanitize_haptics_gain_db(gain_db).to_bits(), Ordering::Relaxed);
    }
}

/// Applies an updated rumble gain in dB live (e.g. after Quick Menu toggles Vibration or updates
/// `overlay.conf`) and bumps [`haptics_epoch`] (`#540`).
pub fn apply_haptics_gain_db(gain_db: f32) {
    HAPTICS_GAIN_INIT.store(true, Ordering::Release);
    HAPTICS_GAIN_DB_BITS.store(sanitize_haptics_gain_db(gain_db).to_bits(), Ordering::Relaxed);
    HAPTICS_EPOCH.fetch_add(1, Ordering::Release);
}

/// Reads the current live rumble gain in dB, lazily seeding from `BOXON_HAPTICS_GAIN_DB` if
/// [`init_haptics_gain_db`] has not run yet (`#540`).
pub fn haptics_gain_db() -> f32 {
    if !HAPTICS_GAIN_INIT.load(Ordering::Acquire) {
        let seeded = crate::env::var("BOXON_HAPTICS_GAIN_DB")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.0);
        init_haptics_gain_db(seeded);
    }
    sanitize_haptics_gain_db(f32::from_bits(HAPTICS_GAIN_DB_BITS.load(Ordering::Relaxed)))
}

/// Monotonic counter incremented whenever [`apply_haptics_gain_db`] updates the live gain.
pub fn haptics_epoch() -> u64 {
    HAPTICS_EPOCH.load(Ordering::Acquire)
}

/// Parses `rumble_gain_db` from `overlay.conf` text on top of `base_gain_db` (`#540`).
pub fn parse_haptics_overlay_conf(text: &str, mut base_gain_db: f32) -> f32 {
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        if k.trim() == "rumble_gain_db" {
            let v = v.trim();
            if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("mute") {
                base_gain_db = -30.0;
            } else if let Ok(db) = v.parse::<f32>()
                && db.is_finite()
            {
                base_gain_db = db;
            }
        }
    }
    sanitize_haptics_gain_db(base_gain_db)
}

/// Startup defaults parsed from `~/.config/boxon/overlay.conf`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlayDefaults {
    pub output_resolution: Option<(u32, u32)>,
    pub console_profile: Option<String>,
    /// `series-s` / `series-x` when the launcher wrote a locked native profile,
    /// `whiskey` for the non-1:1 max-FPS profile (#457), `custom` otherwise.
    /// `None` for an older or hand-written file.
    pub profile_mode: Option<String>,
    pub render_scale: Option<f32>,
    pub fps_limit: Option<u32>,
    pub fps_limit_native: bool,
}

/// Converts a host Unix path (`/home/...`) to Wine `Z:\...` under `cfg(windows)`.
pub fn resolve_host_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = path.to_str()
        && s.starts_with('/')
        && !s.starts_with("//")
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    path.to_path_buf()
}

/// Path to `~/.config/boxon/overlay.conf` (respecting `XDG_CONFIG_HOME`, falling back to
/// `%LOCALAPPDATA%\Boxon\overlay.conf` when `XDG_CONFIG_HOME` and `HOME` are unset).
pub fn overlay_conf_path() -> Option<PathBuf> {
    overlay_conf_path_with(|k| std::env::var_os(k).filter(|v| !v.is_empty()))
}

fn overlay_conf_path_with(
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty());
    if let Some(xdg) = non_empty("XDG_CONFIG_HOME") {
        return Some(
            resolve_host_path(&PathBuf::from(xdg))
                .join("boxon")
                .join("overlay.conf"),
        );
    }
    if let Some(home) = non_empty("HOME") {
        let base = PathBuf::from(home).join(".config");
        return Some(resolve_host_path(&base).join("boxon").join("overlay.conf"));
    }
    non_empty("LOCALAPPDATA")
        .map(|local| PathBuf::from(local).join("Boxon").join("overlay.conf"))
}

/// Parses `overlay.conf` text into startup defaults.
pub fn parse_overlay_conf(text: &str) -> OverlayDefaults {
    let mut out = OverlayDefaults::default();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        match k {
            "output_resolution" => {
                if let Some((w, h)) = v.split_once(['x', 'X'])
                    && let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>())
                {
                    out.output_resolution = Some((w, h));
                }
            }
            "console_profile" => {
                let lower = v.to_ascii_lowercase();
                if matches!(lower.as_str(), "series-s" | "series-x") {
                    out.console_profile = Some(lower);
                }
            }
            "profile_mode" => {
                let lower = v.to_ascii_lowercase();
                if matches!(lower.as_str(), "series-s" | "series-x" | "whiskey" | "custom") {
                    out.profile_mode = Some(lower);
                }
            }
            "render_scale" => {
                if let Ok(s) = v.parse::<f32>()
                    && (0.5..=1.0).contains(&s)
                {
                    out.render_scale = Some(s);
                }
            }
            "fps_limit" => {
                if matches!(v.to_ascii_lowercase().as_str(), "native" | "title") {
                    out.fps_limit = None;
                    out.fps_limit_native = true;
                } else if v.eq_ignore_ascii_case("uncapped") || v == "0" {
                    out.fps_limit = Some(0);
                    out.fps_limit_native = false;
                } else if let Ok(fps) = v.parse::<u32>()
                    && (1..=1000).contains(&fps)
                {
                    out.fps_limit = Some(fps);
                    out.fps_limit_native = false;
                }
            }
            _ => {}
        }
    }
    out
}

/// Loads `~/.config/boxon/overlay.conf` once in non-test builds.
pub fn load_overlay_defaults() -> OverlayDefaults {
    if cfg!(test) || OVERLAY_IO_DISABLED.load(Ordering::Relaxed) {
        return OverlayDefaults::default();
    }
    let Some(path) = overlay_conf_path() else {
        return OverlayDefaults::default();
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return OverlayDefaults::default();
    };
    parse_overlay_conf(&text)
}

/// Resolves the startup frame-interval override in nanoseconds from environment variables and
/// `overlay.conf` defaults (`#218`).
///
/// Precedence:
/// 1. `BOXON_FPS_LIMIT` (`"0"`/`"uncapped"` -> `Some(0)`, `"1..=1000"` -> `Some(fps_to_interval_ns)`, `"native"`/`"title"` -> `None`)
/// 2. `BOXON_FRAME_INTERVAL_MS` (`"0"` -> `Some(0)`, `ms > 0` -> `Some((ms * 1_000_000.0).round())`, `"native"`/`"title"` -> `None`)
/// 3. `overlay.conf` `fps_limit` (`fps_limit_native` -> `None`, `Some(fps)` -> `Some(fps_to_interval_ns)`)
/// 4. `None` (title-native `SetFrameIntervalX`).
pub fn resolve_startup_frame_interval_ns(
    fps_limit_env: Option<&str>,
    frame_interval_ms_env: Option<&str>,
    defaults: &OverlayDefaults,
) -> Option<u64> {
    if let Some(raw) = fps_limit_env.map(str::trim).filter(|s| !s.is_empty()) {
        if matches!(raw.to_ascii_lowercase().as_str(), "native" | "title") {
            return None;
        }
        if raw.eq_ignore_ascii_case("uncapped") || raw == "0" {
            return Some(0);
        }
        if let Ok(fps) = raw.parse::<u32>()
            && (1..=1000).contains(&fps)
        {
            return Some(fps_to_interval_ns(fps));
        }
    }
    if let Some(raw) = frame_interval_ms_env.map(str::trim).filter(|s| !s.is_empty()) {
        if matches!(raw.to_ascii_lowercase().as_str(), "native" | "title") {
            return None;
        }
        if raw.eq_ignore_ascii_case("uncapped") {
            return Some(0);
        }
        if let Ok(ms) = raw.parse::<f64>()
            && ms.is_finite()
            && ms >= 0.0
        {
            return Some(if ms == 0.0 {
                0
            } else {
                (ms * 1_000_000.0).round() as u64
            });
        }
    }
    if defaults.fps_limit_native {
        return None;
    }
    defaults.fps_limit.map(fps_to_interval_ns)
}

/// Seeds [`FRAME_INTERVAL_NS`] once at startup from `BOXON_FPS_LIMIT`, `BOXON_FRAME_INTERVAL_MS`,
/// or `overlay.conf` before title code executes `SetFrameIntervalX` (`#218`).
pub fn init_frame_interval_from_env_or_conf() -> Option<u64> {
    static INIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *INIT.get_or_init(|| {
        let fps_env = crate::env::var("BOXON_FPS_LIMIT");
        let ms_env = crate::env::var("BOXON_FRAME_INTERVAL_MS");
        let conf = load_overlay_defaults();
        let resolved =
            resolve_startup_frame_interval_ns(fps_env.as_deref(), ms_env.as_deref(), &conf);
        // INVARIANT (#218): Seed `FRAME_INTERVAL_NS` before the guest's first `SetFrameIntervalX`
        // so `FPS Limit = 0` (`Uncapped`) or `60` applies on frame 1 instead of locking to 30 Hz.
        set_live_frame_interval_ns(resolved);
        resolved
    })
}

const NAV_TOGGLE: u64 = 1;
const NAV_UP: u64 = 2;
const NAV_DOWN: u64 = 3;
const NAV_LEFT: u64 = 4;
const NAV_RIGHT: u64 = 5;
const NAV_CONFIRM: u64 = 6;
const NAV_BACK: u64 = 7;
const NAV_PREV_TAB: u64 = 8;
const NAV_NEXT_TAB: u64 = 9;

const D3D12_ROW_COUNT: usize = 4;
const D3D12_FPS_CHOICES: [u32; 6] = [0, 30, 45, 60, 90, 120];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct D3d12OverlaySnapshot {
    pub render_scale: f32,
    pub fps_limit: u32,
    pub borderless: bool,
    pub console_series_s: bool,
    pub cursor: usize,
}

struct D3d12OverlayState {
    initialized: bool,
    cursor: usize,
    console_series_s: bool,
    render_scale_default: f32,
    fps_default: u32,
}

impl D3d12OverlayState {
    const fn new() -> Self {
        Self {
            initialized: false,
            cursor: 0,
            console_series_s: false,
            render_scale_default: 2.0 / 3.0,
            fps_default: 0,
        }
    }

    fn ensure_init(&mut self) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        let defaults = load_overlay_defaults();
        if let Some(scale) = defaults.render_scale {
            self.render_scale_default = scale;
        }
        if let Some(fps) = defaults.fps_limit {
            self.fps_default = fps;
        }
        if let Some(profile) = defaults.console_profile.as_deref() {
            self.console_series_s = profile == "series-s";
        } else if !cfg!(test)
            && crate::env::var_result("BOXON_CONSOLE")
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("series-s"))
        {
            self.console_series_s = true;
        }
    }

    fn effective_render_scale(&self) -> f32 {
        live_render_scale().unwrap_or(self.render_scale_default)
    }

    fn effective_fps_limit(&self) -> u32 {
        let live = FPS_LIMIT.load(Ordering::Relaxed);
        if live != u32::MAX {
            live
        } else {
            self.fps_default
        }
    }
}

static D3D12_STATE: Mutex<D3d12OverlayState> = Mutex::new(D3d12OverlayState::new());

/// Registers the Win32 window fullscreen toggle callback (`fn() -> bool`, returning the new borderless state).
pub fn register_fullscreen_hook(hook: fn() -> bool) {
    FULLSCREEN_HOOK.store(hook as usize, Ordering::Release);
}

/// Invokes the registered fullscreen hook if present and updates `borderless` state.
pub fn trigger_fullscreen_toggle() -> bool {
    let addr = FULLSCREEN_HOOK.load(Ordering::Acquire);
    if addr != 0 {
        // SAFETY: `addr` was stored from a `fn() -> bool` via `register_fullscreen_hook`.
        let hook: fn() -> bool = unsafe { std::mem::transmute(addr) };
        let next = hook();
        BORDERLESS_STATE.store(next, Ordering::Release);
        next
    } else {
        !BORDERLESS_STATE.fetch_xor(true, Ordering::AcqRel)
    }
}

/// Updates cached borderless state when toggled via `Alt+Enter` or `F11` directly on the window.
pub fn set_borderless_state(borderless: bool) {
    BORDERLESS_STATE.store(borderless, Ordering::Release);
}

fn step_render_scale(cur: f32, dir: i32, confirm: bool) -> f32 {
    let scaled = cur.clamp(0.5, 1.0) * 20.0;
    let rounded = scaled.round();
    let on_grid = (scaled - rounded).abs() < 1e-3;
    let next_step = if on_grid {
        let s = rounded as i32;
        if confirm && dir > 0 && s >= 20 {
            10
        } else {
            (s + dir).clamp(10, 20)
        }
    } else if dir < 0 {
        (scaled.floor() as i32).clamp(10, 20)
    } else {
        (scaled.ceil() as i32).clamp(10, 20)
    };
    (next_step as f32) / 20.0
}

fn step_fps_limit(cur: u32, dir: i32) -> u32 {
    let idx = D3D12_FPS_CHOICES.iter().position(|&f| f == cur).unwrap_or(0);
    let len = D3D12_FPS_CHOICES.len();
    let next = if dir < 0 {
        (idx + len - 1) % len
    } else {
        (idx + 1) % len
    };
    D3D12_FPS_CHOICES[next]
}

fn merge_overlay_conf_text(
    existing: Option<&str>,
    render_scale: f32,
    fps_limit: Option<u32>,
    console_series_s: bool,
) -> String {
    let console_val = if console_series_s {
        "series-s"
    } else {
        "series-x"
    };
    let fps_str = fps_limit.map(|f| {
        if f == 0 {
            "uncapped".to_owned()
        } else {
            f.to_string()
        }
    });
    let mut seen_scale = false;
    let mut seen_fps = false;
    let mut seen_console = false;
    let mut lines: Vec<String> = Vec::new();
    if let Some(src) = existing {
        for raw in src.lines() {
            let trimmed = raw.split('#').next().unwrap_or("").trim();
            if let Some((k, _)) = trimmed.split_once('=') {
                match k.trim() {
                    "render_scale" => {
                        lines.push(format!("render_scale = {render_scale:.2}"));
                        seen_scale = true;
                        continue;
                    }
                    "fps_limit" => {
                        if let Some(ref f) = fps_str {
                            lines.push(format!("fps_limit = {f}"));
                            seen_fps = true;
                            continue;
                        }
                    }
                    "console_profile" => {
                        lines.push(format!("console_profile = {console_val}"));
                        seen_console = true;
                        continue;
                    }
                    _ => {}
                }
            }
            lines.push(raw.to_owned());
        }
    } else {
        lines.push("# Boxon live overlay configuration".to_owned());
    }
    if !seen_scale {
        lines.push(format!("render_scale = {render_scale:.2}"));
    }
    if !seen_fps && let Some(ref f) = fps_str {
        lines.push(format!("fps_limit = {f}"));
    }
    if !seen_console {
        lines.push(format!("console_profile = {console_val}"));
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn persist_d3d12_conf_to(state: &D3d12OverlayState, path: &Path) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let existing = std::fs::read_to_string(path).ok();
    let fps_val = FPS_LIMIT.load(Ordering::Relaxed);
    let fps_opt = (fps_val != u32::MAX).then_some(fps_val);
    let content = merge_overlay_conf_text(
        existing.as_deref(),
        state.effective_render_scale(),
        fps_opt,
        state.console_series_s,
    );
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("tmp");
    let tmp = path.with_file_name(format!(".{name}.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, content).and_then(|()| std::fs::rename(&tmp, path)).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn persist_d3d12_conf(state: &D3d12OverlayState) {
    if cfg!(test) || OVERLAY_IO_DISABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(path) = overlay_conf_path() else {
        return;
    };
    persist_d3d12_conf_to(state, &path);
}

/// Handles `NAV_*` actions (`1` = Toggle, `2` = Up, `3` = Down, `4` = Left, `5` = Right,
/// `6` = Confirm, `7` = Back, `8` = PrevTab, `9` = NextTab) for the Windows D3D12 backend
/// and returns whether the overlay is now open.
pub fn overlay_d3d12_nav(action: u64) -> bool {
    let mut state = D3D12_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.ensure_init();
    if action == NAV_TOGGLE {
        let next = !is_overlay_open();
        set_overlay_open(next);
        return next;
    }
    if !is_overlay_open() {
        return false;
    }
    match action {
        NAV_BACK => {
            set_overlay_open(false);
            return false;
        }
        NAV_UP => {
            state.cursor = (state.cursor + D3D12_ROW_COUNT - 1) % D3D12_ROW_COUNT;
        }
        NAV_DOWN => {
            state.cursor = (state.cursor + 1) % D3D12_ROW_COUNT;
        }
        NAV_PREV_TAB | NAV_NEXT_TAB => {}
        NAV_LEFT | NAV_RIGHT | NAV_CONFIRM => {
            let dir = if action == NAV_LEFT { -1 } else { 1 };
            let confirm = action == NAV_CONFIRM;
            match state.cursor % D3D12_ROW_COUNT {
                0 => {
                    let next = step_render_scale(state.effective_render_scale(), dir, confirm);
                    set_live_render_scale(next);
                }
                1 => {
                    let next = step_fps_limit(state.effective_fps_limit(), dir);
                    set_live_fps_limit(next);
                }
                2 => {
                    drop(state);
                    let _ = trigger_fullscreen_toggle();
                    let state = D3D12_STATE.lock().unwrap_or_else(|e| e.into_inner());
                    persist_d3d12_conf(&state);
                    return is_overlay_open();
                }
                3 => {
                    state.console_series_s = !state.console_series_s;
                }
                _ => {}
            }
            persist_d3d12_conf(&state);
        }
        _ => {}
    }
    is_overlay_open()
}

/// Returns a snapshot of the D3D12 live overlay state for rendering.
pub fn overlay_d3d12_snapshot() -> D3d12OverlaySnapshot {
    let mut state = D3D12_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.ensure_init();
    D3d12OverlaySnapshot {
        render_scale: state.effective_render_scale(),
        fps_limit: state.effective_fps_limit(),
        borderless: BORDERLESS_STATE.load(Ordering::Acquire),
        console_series_s: state.console_series_s,
        cursor: state.cursor % D3D12_ROW_COUNT,
    }
}

/// Resets D3D12 overlay global state and disables `overlay.conf` disk I/O for cross-crate tests.
#[doc(hidden)]
pub fn reset_d3d12_overlay_for_test() {
    OVERLAY_IO_DISABLED.store(true, Ordering::Relaxed);
    set_overlay_open(false);
    RENDER_SCALE_BITS.store(0, Ordering::Relaxed);
    FPS_LIMIT.store(u32::MAX, Ordering::Relaxed);
    FRAME_INTERVAL_NS.store(u64::MAX, Ordering::Relaxed);
    FRAME_INTERVAL_EPOCH.store(0, Ordering::Relaxed);
    FULLSCREEN_HOOK.store(0, Ordering::Release);
    BORDERLESS_STATE.store(false, Ordering::Release);
    SCALE_HOOK.store(0, Ordering::Release);
    FPS_HOOK.store(0, Ordering::Release);
    let mut st = D3D12_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *st = D3d12OverlayState::new();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset_d3d12_state_for_test() {
        reset_d3d12_overlay_for_test();
    }

    #[test]
    fn parses_overlay_conf_defaults() {
        let conf = "
# comment
output_resolution = 2560x1440
console_profile = series-s
render_scale = 0.75
fps_limit = 60
";
        let d = parse_overlay_conf(conf);
        assert_eq!(d.output_resolution, Some((2560, 1440)));
        assert_eq!(d.console_profile.as_deref(), Some("series-s"));
        assert_eq!(d.render_scale, Some(0.75));
        assert_eq!(d.fps_limit, Some(60));
        assert_eq!(parse_overlay_conf("fps_limit = uncapped").fps_limit, Some(0));
    }

    #[test]
    fn parses_locked_profile_mode_and_auto_render_scale() {
        let d = parse_overlay_conf(
            "console_profile = series-s\nprofile_mode = series-s\nrender_scale = auto\nfps_limit = native\n",
        );
        assert_eq!(d.console_profile.as_deref(), Some("series-s"));
        assert_eq!(d.profile_mode.as_deref(), Some("series-s"));
        assert_eq!(d.render_scale, None);
        assert!(d.fps_limit_native);
        assert_eq!(
            parse_overlay_conf("profile_mode = CUSTOM").profile_mode.as_deref(),
            Some("custom")
        );
        assert_eq!(parse_overlay_conf("profile_mode = nonsense").profile_mode, None);
    }

    #[test]
    fn parses_whiskey_profile_mode_and_preserves_series_s_console_457() {
        let d = parse_overlay_conf(
            "console_profile = series-s\n\
             profile_mode = whiskey\n\
             output_resolution = 1920x1080\n\
             render_scale = 0.50\n\
             fps_limit = uncapped\n",
        );
        assert_eq!(d.console_profile.as_deref(), Some("series-s"));
        assert_eq!(d.profile_mode.as_deref(), Some("whiskey"));
        assert_eq!(d.output_resolution, Some((1920, 1080)));
        assert_eq!(d.render_scale, Some(0.50));
        assert_eq!(d.fps_limit, Some(0));
        assert!(!d.fps_limit_native);
        assert_eq!(
            parse_overlay_conf("profile_mode = WHISKEY").profile_mode.as_deref(),
            Some("whiskey")
        );
    }

    #[test]
    fn overlay_conf_path_respects_xdg_home_and_localappdata_fallback() {
        let xdg = overlay_conf_path_with(|k| match k {
            "XDG_CONFIG_HOME" => Some(OsString::from("/xdg/cfg")),
            "HOME" => Some(OsString::from("/home/u")),
            "LOCALAPPDATA" => Some(OsString::from(r"C:\Users\u\AppData\Local")),
            _ => None,
        });
        assert_eq!(
            xdg,
            Some(resolve_host_path(Path::new("/xdg/cfg")).join("boxon").join("overlay.conf"))
        );

        let home = overlay_conf_path_with(|k| match k {
            "XDG_CONFIG_HOME" => Some(OsString::new()),
            "HOME" => Some(OsString::from("/home/u")),
            "LOCALAPPDATA" => Some(OsString::from(r"C:\Users\u\AppData\Local")),
            _ => None,
        });
        assert_eq!(
            home,
            Some(
                resolve_host_path(Path::new("/home/u/.config"))
                    .join("boxon")
                    .join("overlay.conf")
            )
        );

        let local = overlay_conf_path_with(|k| match k {
            "XDG_CONFIG_HOME" => Some(OsString::new()),
            "HOME" => Some(OsString::new()),
            "LOCALAPPDATA" => Some(OsString::from(r"C:\Users\u\AppData\Local")),
            _ => None,
        });
        assert_eq!(
            local,
            Some(PathBuf::from(r"C:\Users\u\AppData\Local").join("Boxon").join("overlay.conf"))
        );

        assert_eq!(overlay_conf_path_with(|_| None), None);
        assert_eq!(overlay_conf_path_with(|_| Some(OsString::new())), None);
    }

    #[test]
    fn d3d12_nav_toggles_moves_cursor_and_updates_settings() {
        let _guard = test_guard();
        reset_d3d12_state_for_test();

        // Closed initially: non-toggle actions are ignored.
        assert!(!is_overlay_open());
        assert!(!overlay_d3d12_nav(NAV_DOWN));
        assert!(!overlay_d3d12_nav(NAV_RIGHT));

        // Open overlay.
        assert!(overlay_d3d12_nav(NAV_TOGGLE));
        assert!(is_overlay_open());

        // Row 0: Render Scale steps by 0.05 and updates live_render_scale().
        assert!(overlay_d3d12_nav(NAV_RIGHT)); // from 2/3 -> 0.70
        let snap = overlay_d3d12_snapshot();
        assert_eq!(snap.cursor, 0);
        assert!((snap.render_scale - 0.70).abs() < 1e-4);
        assert!((live_render_scale().unwrap() - 0.70).abs() < 1e-4);

        assert!(overlay_d3d12_nav(NAV_LEFT)); // 0.70 -> 0.65
        assert!((overlay_d3d12_snapshot().render_scale - 0.65).abs() < 1e-4);

        for _ in 0..10 {
            overlay_d3d12_nav(NAV_LEFT);
        }
        assert!((overlay_d3d12_snapshot().render_scale - 0.50).abs() < 1e-4);

        for _ in 0..15 {
            overlay_d3d12_nav(NAV_RIGHT);
        }
        assert!((overlay_d3d12_snapshot().render_scale - 1.00).abs() < 1e-4);
        assert!(overlay_d3d12_nav(NAV_CONFIRM)); // wraps 1.00 -> 0.50
        assert!((overlay_d3d12_snapshot().render_scale - 0.50).abs() < 1e-4);

        // Row 1: FPS Limit cycles [0, 30, 45, 60, 90, 120].
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert_eq!(overlay_d3d12_snapshot().cursor, 1);
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 0);
        assert!(overlay_d3d12_nav(NAV_RIGHT));
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 30);
        assert_eq!(frame_interval_override().map(|(ns, _)| ns), Some(1_000_000_000 / 30));
        assert!(overlay_d3d12_nav(NAV_RIGHT));
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 45);
        assert!(overlay_d3d12_nav(NAV_RIGHT));
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 60);
        assert!(overlay_d3d12_nav(NAV_LEFT));
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 45);
        assert!(overlay_d3d12_nav(NAV_LEFT));
        overlay_d3d12_nav(NAV_LEFT);
        assert_eq!(overlay_d3d12_snapshot().fps_limit, 0);
        assert_eq!(frame_interval_override().map(|(ns, _)| ns), Some(0));

        // Row 2: Display Mode calls registered fullscreen hook & updates borderless.
        static HOOK_STATE: AtomicBool = AtomicBool::new(false);
        fn test_hook() -> bool {
            !HOOK_STATE.fetch_xor(true, Ordering::AcqRel)
        }
        HOOK_STATE.store(false, Ordering::Release);
        register_fullscreen_hook(test_hook);
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert_eq!(overlay_d3d12_snapshot().cursor, 2);
        assert!(!overlay_d3d12_snapshot().borderless);
        assert!(overlay_d3d12_nav(NAV_CONFIRM));
        assert!(overlay_d3d12_snapshot().borderless);
        set_borderless_state(false);
        assert!(!overlay_d3d12_snapshot().borderless);

        // Row 3: Console Profile toggles series-x / series-s, NAV_DOWN wraps to 0.
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert_eq!(overlay_d3d12_snapshot().cursor, 3);
        assert!(!overlay_d3d12_snapshot().console_series_s);
        assert!(overlay_d3d12_nav(NAV_RIGHT));
        assert!(overlay_d3d12_snapshot().console_series_s);
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert_eq!(overlay_d3d12_snapshot().cursor, 0);
        assert!(overlay_d3d12_nav(NAV_UP));
        assert_eq!(overlay_d3d12_snapshot().cursor, 3);

        // Back closes overlay.
        assert!(!overlay_d3d12_nav(NAV_BACK));
        assert!(!is_overlay_open());

        reset_d3d12_state_for_test();
    }

    #[test]
    fn merge_overlay_conf_preserves_other_keys() {
        let existing = "\
# Boxon live overlay configuration
present_mode = mailbox
output_resolution = 2560x1440
render_scale = 0.75
console_profile = series-x
";
        let merged = merge_overlay_conf_text(Some(existing), 0.85, Some(60), true);
        assert!(merged.contains("present_mode = mailbox\n"));
        assert!(merged.contains("output_resolution = 2560x1440\n"));
        assert!(merged.contains("render_scale = 0.85\n"));
        assert!(merged.contains("fps_limit = 60\n"));
        assert!(merged.contains("console_profile = series-s\n"));
    }

    #[test]
    fn d3d12_nav_persists_overlay_conf_changes() {
        let _guard = test_guard();
        reset_d3d12_state_for_test();

        assert!(overlay_d3d12_nav(NAV_TOGGLE));
        assert!(overlay_d3d12_nav(NAV_RIGHT)); // 0.70
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert!(overlay_d3d12_nav(NAV_RIGHT)); // 30 fps
        assert!(overlay_d3d12_nav(NAV_RIGHT)); // 45 fps
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert!(overlay_d3d12_nav(NAV_DOWN));
        assert!(overlay_d3d12_nav(NAV_CONFIRM)); // series-s

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("overlay.conf");
        std::fs::write(&path, "present_mode = immediate\nrender_scale = 0.50\n").unwrap();
        {
            let st = D3D12_STATE.lock().unwrap_or_else(|e| e.into_inner());
            persist_d3d12_conf_to(&st, &path);
        }
        let persisted = std::fs::read_to_string(&path).unwrap();
        let parsed = parse_overlay_conf(&persisted);
        assert_eq!(parsed.render_scale, Some(0.70));
        assert_eq!(parsed.fps_limit, Some(45));
        assert_eq!(parsed.console_profile.as_deref(), Some("series-s"));
        assert!(persisted.contains("present_mode = immediate\n"));

        reset_d3d12_state_for_test();
    }

    #[test]
    fn startup_frame_interval_precedence_and_live_override_wiring() {
        let _guard = test_guard();
        reset_d3d12_state_for_test();

        let conf_60 = parse_overlay_conf("fps_limit = 60\n");
        let conf_uncapped = parse_overlay_conf("fps_limit = uncapped\n");
        let conf_native = parse_overlay_conf("fps_limit = native\n");
        assert_eq!(conf_60.fps_limit, Some(60));
        assert_eq!(conf_uncapped.fps_limit, Some(0));
        assert!(conf_native.fps_limit_native);

        // 1. BOXON_FPS_LIMIT wins over BOXON_FRAME_INTERVAL_MS and overlay.conf.
        assert_eq!(
            resolve_startup_frame_interval_ns(Some("0"), Some("33.333"), &conf_60),
            Some(0)
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(Some("60"), Some("33.333"), &conf_uncapped),
            Some(16_666_667)
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(Some("native"), Some("16.667"), &conf_60),
            None
        );

        // 2. BOXON_FRAME_INTERVAL_MS wins over overlay.conf.
        assert_eq!(
            resolve_startup_frame_interval_ns(None, Some("0"), &conf_60),
            Some(0)
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(None, Some("16.667"), &conf_uncapped),
            Some(16_667_000)
        );

        // 3. overlay.conf fallback -> None when unconfigured or native.
        assert_eq!(
            resolve_startup_frame_interval_ns(None, None, &conf_60),
            Some(16_666_667)
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(None, None, &conf_uncapped),
            Some(0)
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(None, None, &conf_native),
            None
        );
        assert_eq!(
            resolve_startup_frame_interval_ns(None, None, &OverlayDefaults::default()),
            None
        );

        // Live atomic round-trip: Some(0), Some(16_666_667), and None (title-native).
        set_live_frame_interval_ns(Some(0));
        assert_eq!(frame_interval_override().map(|(ns, _)| ns), Some(0));
        set_live_fps_limit(60);
        assert_eq!(frame_interval_override().map(|(ns, _)| ns), Some(16_666_667));
        set_live_fps_limit(FPS_LIMIT_TITLE_NATIVE);
        assert_eq!(frame_interval_override(), None);

        // Scale-hook capability gate (#211).
        SCALE_HOOK.store(0, Ordering::Release);
        assert!(!has_scale_hook());
        fn dummy_scale(_: f32) {}
        register_scale_hook(dummy_scale);
        assert!(has_scale_hook());
        SCALE_HOOK.store(0, Ordering::Release);

        reset_d3d12_state_for_test();
    }

    #[test]
    fn quit_hook_registers_and_fires_cleanly_397() {
        static CALLS: AtomicU32 = AtomicU32::new(0);
        fn dummy_quit() {
            CALLS.fetch_add(1, Ordering::Relaxed);
        }

        QUIT_HOOK.store(0, Ordering::Release);
        assert!(!trigger_quit_hook());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);

        register_quit_hook(dummy_quit);
        assert!(trigger_quit_hook());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);

        QUIT_HOOK.store(0, Ordering::Release);
    }

    #[test]
    fn shutdown_flag_starts_false_and_transitions_on_mark_513() {
        SHUTTING_DOWN.store(false, Ordering::Release);
        assert!(!is_shutting_down());
        mark_shutting_down();
        assert!(is_shutting_down());
        SHUTTING_DOWN.store(false, Ordering::Release);
    }

    #[test]
    fn mouse_stick_live_config_parses_and_updates_epoch_515() {
        let base = crate::mouse_stick::MouseStickConfig::default();
        let conf = "\
mouse_camera = false
mouse_sensitivity = 1.75
mouse_ads_scale = 0.50
mouse_deadzone = 0.25
mouse_curve = 1.25
mouse_smoothing_ms = 8.0
mouse_invert_y = true
sprint_mode = toggle
";
        let parsed = parse_mouse_overlay_conf(conf, base);
        assert!(!parsed.enabled);
        assert!((parsed.sensitivity - 1.75).abs() < 1e-4);
        assert!((parsed.ads_sensitivity_scale - 0.50).abs() < 1e-4);
        assert!((parsed.deadzone_comp - 0.25).abs() < 1e-4);
        assert!((parsed.exponent - 1.25).abs() < 1e-4);
        assert!((parsed.smoothing_ms - 8.0).abs() < 1e-4);
        assert!(parsed.invert_y);
        assert!(parsed.sprint_toggle);

        let before = mouse_stick_epoch();
        apply_mouse_stick(parsed);
        assert!(mouse_stick_epoch() > before);
        assert_eq!(mouse_stick_config(), parsed);
        apply_mouse_stick(base);
    }

    #[test]
    fn haptics_live_config_parses_and_updates_epoch_540() {
        let prev = haptics_gain_db();
        let before = haptics_epoch();
        let muted = parse_haptics_overlay_conf("rumble_gain_db = -30.0\n", 0.0);
        assert_eq!(muted, -30.0);
        apply_haptics_gain_db(muted);
        assert!(haptics_epoch() > before);
        assert_eq!(haptics_gain_db(), -30.0);

        let boosted = parse_haptics_overlay_conf("rumble_gain_db = 99.0\n", -30.0);
        assert_eq!(boosted, 6.0);
        let word_mute = parse_haptics_overlay_conf("rumble_gain_db = off\n", 0.0);
        assert_eq!(word_mute, -30.0);
        let preserved = parse_haptics_overlay_conf("present_mode = mailbox\n", -6.0);
        assert_eq!(preserved, -6.0);

        apply_haptics_gain_db(prev);
    }
}

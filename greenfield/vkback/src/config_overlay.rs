//! In-game quality & graphics configuration overlay state, persistence, and live settings.
//!
//! Tier 1 (`vkback` live): PresentMode, Forced Anisotropic Filtering, Mip LOD Bias, RCAS Present
//! Sharpening (scene plane only, before the UI plane, #216), Present Scaling Filter (`scale` = linear
//! area / Catmull-Rom, `blit` = bilinear; #216), Streaming Detile Budget (`VKB_REFRESH_MB`), and
//! Mini-HUD (`Off`/`Compact`/`Detailed`). Both present rows are read by `present.rs` at every present
//! (`present::compose`), so an F10 change applies on the next frame.
//! Tier 2 (`boxon-loader` / `boxon-gpu-vk` live + `[Restart]`): live Render Scale (`0.50..=1.00`,
//! clamped `>= 0.67` on FSR Upscaler 7), live FPS Limit (`30`/`40`/`45`/`48`/`60`/`90`/`120`/
//! `Uncapped`/`Title Native`), plus `[Restart]` Output Resolution and Console Profile persisted
//! to `~/.config/boxon/overlay.conf`.
//! `streaming_budget_mb` is stored as one `u32` (`0` = `auto`, else MiB; `auto`/`AUTO`/`0` parse
//! alike, `streambudget::parse_mb`) and resolved against the device's VRAM by
//! `streambudget::resolve` (#272).
//! Tier 3 (`ExternalConfig`): optional, schema-driven atomic config editor for D3D12.X custom
//! software and homebrew test workloads, loaded dynamically from `BOXON_OVERLAY_SCHEMA` or
//! `~/.local/share/boxon/profiles/<title_id>.overlay.{toml,json}`.

mod schema;
mod target;
mod toml_parse;
mod types;

pub use types::*;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static OPEN: AtomicBool = AtomicBool::new(false);
static LAST_INPUT_KEYBOARD: AtomicBool = AtomicBool::new(false);
static CONTROL_LEGEND: AtomicBool = AtomicBool::new(false);
static MINI_HUD: AtomicU8 = AtomicU8::new(0);
static PRESENT_MODE: AtomicU8 = AtomicU8::new(0);
static SWAPCHAIN_DIRTY: AtomicBool = AtomicBool::new(false);
static ANISO: AtomicU8 = AtomicU8::new(0);
static MIP_BIAS_STEPS: AtomicI8 = AtomicI8::new(0);
static SAMPLER_EPOCH: AtomicU64 = AtomicU64::new(1);
static SHARPEN_TENTHS: AtomicU8 = AtomicU8::new(0);
/// [`PresentFilter`] as u8 (#216).
static PRESENT_FILTER: AtomicU8 = AtomicU8::new(0);
static REFRESH_MB: AtomicU32 = AtomicU32::new(64);
static MIP_DROP: AtomicU8 = AtomicU8::new(0);
static MAX_TEX_DIM: AtomicU32 = AtomicU32::new(0);
static SHADOW_SCALE_PCT: AtomicU8 = AtomicU8::new(100);
static STREAMING_BUDGET_MB: AtomicU32 = AtomicU32::new(0);
static RT_ENABLED: AtomicBool = AtomicBool::new(true);
/// `vrs_mode` (`crate::dev::vrs::VrsMode` as u8: 0 native, 1 off) and whether the device has variable rate shading
/// (`set_vrs_supported`, from the backend at start): the F10 row is disabled without it (#214, rule 15).
static VRS_MODE: AtomicU8 = AtomicU8::new(0);
static VRS_SUPPORTED: AtomicBool = AtomicBool::new(false);
/// 2x2 quad sample fades (`OMSetSampleMaskX`, #215): the title's per-pixel dither masks apply. On by
/// default (console native); off pushes all-ones masks, today's behaviour, with no pipeline rebuild.
static QUAD_SAMPLE_FADES: AtomicBool = AtomicBool::new(true);
static RENDER_SCALE_BITS: AtomicU32 = AtomicU32::new((2.0_f32 / 3.0).to_bits());
static RENDER_SCALE_OVERRIDDEN: AtomicBool = AtomicBool::new(false);
/// A launcher-written locked 1:1 console profile (`series-s` / `series-x`): the title keeps its
/// own scale and the tuning rows stay native (the launcher's Custom and Whiskey modes do not set
/// this lock).
static PROFILE_LOCKED: AtomicBool = AtomicBool::new(false);
/// INVARIANT (#457): Only 1:1 console profiles (`series-s` | `series-x`) enable `PROFILE_LOCKED`;
/// `whiskey` clears `PROFILE_LOCKED` and sets `PROFILE_WHISKEY` so non-1:1 knobs stay active.
fn apply_profile_mode(v: &str) {
    match v.trim().to_ascii_lowercase().as_str() {
        "series-s" | "series-x" => { PROFILE_LOCKED.store(true, Ordering::Relaxed); PROFILE_WHISKEY.store(false, Ordering::Relaxed); }
        "whiskey" => { PROFILE_LOCKED.store(false, Ordering::Relaxed); PROFILE_WHISKEY.store(true, Ordering::Relaxed); }
        "custom" => { PROFILE_LOCKED.store(false, Ordering::Relaxed); PROFILE_WHISKEY.store(false, Ordering::Relaxed); }
        _ => {}
    }
}

/// Non-1:1 max-FPS `whiskey` profile marker (#457) for `overlay.conf` round-trip.
static PROFILE_WHISKEY: AtomicBool = AtomicBool::new(false);
/// Opt-in closed-loop Dynamic Profile governor configuration (#211). Always disabled when
/// `PROFILE_LOCKED` is true (Series S/X and PortWatch presets) and off by default.
static DYNAMIC_PROFILE: AtomicBool = AtomicBool::new(false);
static DYNAMIC_TARGET_FPS: AtomicU32 = AtomicU32::new(60);
static DYNAMIC_MIN_SCALE_BITS: AtomicU32 = AtomicU32::new(crate::governor::SCALE_FLOOR.to_bits());
static DYNAMIC_MAX_SCALE_BITS: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
/// Reported by the PE loader via `OP_LIVE_OVERLAY` cmd 3 once a live scale hook is registered (#211).
static SCALE_HOOK_AVAILABLE: AtomicBool = AtomicBool::new(false);
static DYNAMIC_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Live governor actuator outputs (#211): kept separate from user baselines (`SHARPEN_TENTHS`,
/// `REFRESH_MB`, `MIP_DROP`, `RENDER_SCALE_BITS`) so saving `overlay.conf` never clobbers the
/// user's baseline settings and disabling the governor restores them on the next present.
static GOV_ACTIVE: AtomicBool = AtomicBool::new(false);
static GOV_SCALE_VALID: AtomicBool = AtomicBool::new(false);
static GOV_SCALE_BITS: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static GOV_SHARPEN_TENTHS: AtomicU8 = AtomicU8::new(0);
static GOV_REFRESH_MB: AtomicU32 = AtomicU32::new(64);
static GOV_MIP_DROP: AtomicU8 = AtomicU8::new(0);
static FPS_LIMIT: AtomicU32 = AtomicU32::new(u32::MAX);
static FPS_NATIVE_EXPLICIT: AtomicBool = AtomicBool::new(false);
static UPSCALER: AtomicU32 = AtomicU32::new(6);
static UI_EPOCH: AtomicU64 = AtomicU64::new(1);
static INIT_DONE: AtomicBool = AtomicBool::new(false);
static QUIT_REQUESTED: AtomicBool = AtomicBool::new(false);

struct OverlayState {
    initialized: bool,
    tab: Tab,
    selected: usize,
    scroll: usize,
    output_idx: usize,
    console_profile: u8,
    ext_schema: Option<schema::ExternalConfigSchema>,
    ext_schema_path_override: Option<PathBuf>,
    ext_target_path_override: Option<PathBuf>,
    ext_values: Vec<String>,
    ext_preset_idx: usize,
    ext_loaded: bool,
    ext_target_exists: bool,
    ext_target_path: Option<PathBuf>,
    storage_hint: Option<String>,
    status: Option<String>,
    conf_path_override: Option<PathBuf>,
    /// `hdr_mode`, `hdr_peak_nits` as `overlay.conf` holds them (#217): the
    /// fallback of `hdr::Settings` when the launcher's `BOXON_HDR*` variables are not set (a CLI run),
    /// kept verbatim through F10 saves. Not F10 rows: the title's HDR answer is latched for the run.
    hdr: [Option<String>; 2],
    /// KB+M mouse/sprint and live haptics keys (`mouse_camera`, `mouse_sensitivity`,
    /// `mouse_ads_scale`, `mouse_deadzone`, `mouse_curve`, `mouse_smoothing_ms`,
    /// `mouse_invert_y`, `sprint_mode`, `rumble_gain_db`) preserved verbatim across `vkback`
    /// F10 saves (`#515`, `#540`).
    kbm: [Option<String>; 9],
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            initialized: false,
            tab: Tab::Renderer,
            selected: 0,
            scroll: 0,
            output_idx: 4, // 3840x2160
            console_profile: 0, // series-x
            ext_schema: None,
            ext_schema_path_override: None,
            ext_target_path_override: None,
            ext_values: Vec::new(),
            ext_preset_idx: 0,
            ext_loaded: false,
            ext_target_exists: false,
            ext_target_path: None,
            storage_hint: None,
            status: None,
            conf_path_override: None,
            hdr: [None, None],
            kbm: std::array::from_fn(|_| None),
        }
    }
}

static STATE: OnceLock<Mutex<OverlayState>> = OnceLock::new();

fn state() -> &'static Mutex<OverlayState> {
    STATE.get_or_init(|| Mutex::new(OverlayState::default()))
}

/// Reloads live settings from `overlay.conf` on disk after the external Quick Menu saves a change
/// and bumps `OverlayShm::config_epoch` (#393).
///
/// Unlike `ensure_init`, this intentionally does **not** re-apply launch-time `BOXON_*` / `VKB_*`
/// environment overrides so explicit mid-session user edits take effect immediately in both
/// `vkback` (`fps_limit`, `present_mode`, `sharpen`, `aniso`, etc.) and `boxon_core::live_config`
/// (via `OP_LIVE_FRAME` / `OP_LIVE_OVERLAY`).
///
/// Returns `true` when `overlay.conf` was read and applied, `false` if unavailable.
pub fn reload_from_disk() -> bool {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    ensure_init(&mut s);
    let conf_path = s.conf_path_override.clone().or_else(default_conf_path);
    let Some(p) = conf_path else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(&p) else {
        return false;
    };
    let prev_present_mode = PRESENT_MODE.load(Ordering::Relaxed);
    let prev_aniso = ANISO.load(Ordering::Relaxed);
    let prev_mip_bias = MIP_BIAS_STEPS.load(Ordering::Relaxed);
    // INVARIANT (#393, #539): Re-apply `overlay.conf` without re-clobbering by launch-time env vars so
    // mid-session Quick Menu edits immediately reach `FPS_LIMIT`, `RENDER_SCALE_BITS`, and live
    // renderer atomics, and trigger `SWAPCHAIN_DIRTY` / `SAMPLER_EPOCH` whenever `present_mode`,
    // `aniso`, or `mip_lod_bias` actually changes.
    apply_conf_text(&mut s, &text);
    if PRESENT_MODE.load(Ordering::Relaxed) != prev_present_mode {
        SWAPCHAIN_DIRTY.store(true, Ordering::Release);
    }
    if ANISO.load(Ordering::Relaxed) != prev_aniso
        || MIP_BIAS_STEPS.load(Ordering::Relaxed) != prev_mip_bias
    {
        SAMPLER_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
    true
}

fn ensure_init(s: &mut OverlayState) {
    if s.initialized {
        return;
    }
    s.initialized = true;
    let conf_path = s.conf_path_override.clone().or_else(default_conf_path);
    if let Some(p) = conf_path
        && let Ok(text) = std::fs::read_to_string(&p)
    {
        apply_conf_text(s, &text);
    }
    if let Ok(v) = std::env::var("VKB_PRESENT_MODE")
        && let Some(m) = PresentModeChoice::parse(&v)
    {
        PRESENT_MODE.store(m as u8, Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("VKB_REFRESH_MB")
        && let Ok(mb) = v.trim().parse::<u32>()
    {
        REFRESH_MB.store(mb.clamp(16, 1024), Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("BOXON_UPSCALER")
        && let Ok(k) = v.trim().parse::<u32>()
        && matches!(k, 6 | 7)
    {
        UPSCALER.store(k, Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("BOXON_RENDER_SCALE")
        && let Ok(sc) = v.trim().parse::<f32>()
        && (0.5..=1.0).contains(&sc)
    {
        RENDER_SCALE_BITS.store(sc.to_bits(), Ordering::Relaxed);
        RENDER_SCALE_OVERRIDDEN.store(true, Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("BOXON_PROFILE_MODE") {
        apply_profile_mode(&v);
    }
    // `VKB_VRS_MODE=native|off` (#214): the launcher exports it next to `overlay.conf`'s `vrs_mode`.
    if let Ok(v) = std::env::var("VKB_VRS_MODE")
        && let Some(m) = crate::dev::vrs::VrsMode::parse(&v)
    {
        VRS_MODE.store(m as u8, Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("BOXON_RT") {
        let off = matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off");
        RT_ENABLED.store(!off, Ordering::Relaxed);
    }
    if let Ok(v) = std::env::var("VKB_QUAD_SAMPLE_FADES") {
        apply_quad_sample_fades(v.trim());
    }
    if let Ok(v) = std::env::var("VKB_DYNAMIC_PROFILE") {
        apply_dynamic_profile_env(v.trim());
    }
    // INVARIANT (#218): Honor CLI/launcher `BOXON_FRAME_INTERVAL_MS` and `BOXON_FPS_LIMIT`
    // overrides over `overlay.conf` in `vkback` so `OP_LIVE_FRAME` / `OP_LIVE_OVERLAY` never
    // clobber `boxon_core::live_config` back to a stale `overlay.conf` `fps_limit` on frame 1.
    if let Ok(v) = std::env::var("BOXON_FRAME_INTERVAL_MS") {
        apply_env_frame_interval_ms(&v);
    }
    if let Ok(v) = std::env::var("BOXON_FPS_LIMIT") {
        apply_env_fps_limit(&v);
    }
    if let Ok(v) = std::env::var("BOXON_CONTROL_LEGEND") {
        apply_control_legend(v.trim());
    }
    if let Ok(v) = std::env::var("BOXON_CONSOLE") {
        match v.trim().to_ascii_lowercase().as_str() {
            "series-s" | "s" | "seriess" => s.console_profile = 1,
            "series-x" | "x" | "seriesx" => s.console_profile = 0,
            _ => {}
        }
    }
    if !cfg!(test) {
        frame::tiling::set_series_s_tiling(s.console_profile == 1);
    }
    INIT_DONE.store(true, Ordering::Release);
}

fn apply_conf_text(s: &mut OverlayState, text: &str) {
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        match k {
            "present_mode" => if let Some(m) = PresentModeChoice::parse(v) { PRESENT_MODE.store(m as u8, Ordering::Relaxed); },
            "aniso" => match v.to_ascii_lowercase().as_str() {
                "off" | "0" => ANISO.store(0, Ordering::Relaxed),
                "4" | "4x" => ANISO.store(4, Ordering::Relaxed),
                "8" | "8x" => ANISO.store(8, Ordering::Relaxed),
                "16" | "16x" => ANISO.store(16, Ordering::Relaxed),
                _ => {}
            },
            "mip_lod_bias" => if let Ok(b) = v.parse::<f32>() && b.is_finite() {
                MIP_BIAS_STEPS.store((b * 4.0).round().clamp(-8.0, 4.0) as i8, Ordering::Relaxed);
            },
            "sharpen" => if v.eq_ignore_ascii_case("off") {
                SHARPEN_TENTHS.store(0, Ordering::Relaxed);
            } else if let Ok(sh) = v.parse::<f32>() && sh.is_finite() {
                SHARPEN_TENTHS.store(if sh <= 0.05 { 0 } else { ((sh * 10.0).round() as u8).clamp(2, 10) }, Ordering::Relaxed);
            },
            "present_filter" => if let Some(f) = PresentFilter::parse(v) { PRESENT_FILTER.store(f as u8, Ordering::Relaxed); },
            "hdr_mode" => s.hdr[0] = Some(v.to_owned()),
            "hdr_peak_nits" => s.hdr[1] = Some(v.to_owned()),
            "refresh_mb" => if let Ok(mb) = v.parse::<u32>() && REFRESH_MB_CHOICES.contains(&mb) { REFRESH_MB.store(mb, Ordering::Relaxed); },
            "mip_drop" => if let Ok(md) = v.parse::<u8>() { MIP_DROP.store(md.min(3), Ordering::Relaxed); },
            "max_tex_dim" => if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("auto") || v == "0" {
                MAX_TEX_DIM.store(0, Ordering::Relaxed);
            } else if let Ok(dim) = v.parse::<u32>() && (256..=8192).contains(&dim) {
                MAX_TEX_DIM.store(dim, Ordering::Relaxed);
            },
            "shadow_scale" => match v.to_ascii_lowercase().as_str() {
                "quarter" | "25" => SHADOW_SCALE_PCT.store(25, Ordering::Relaxed),
                "half" | "50" => SHADOW_SCALE_PCT.store(50, Ordering::Relaxed),
                "native" | "100" => SHADOW_SCALE_PCT.store(100, Ordering::Relaxed),
                _ => {}
            },
            // `auto` and `0` are the same setting (`streambudget::parse_mb`, #272).
            "streaming_budget_mb" => if let Some(mb) = crate::streambudget::parse_mb(v) {
                STREAMING_BUDGET_MB.store(mb, Ordering::Relaxed);
            },
            "rt_enabled" => match v.to_ascii_lowercase().as_str() {
                "0" | "false" | "off" => RT_ENABLED.store(false, Ordering::Relaxed),
                "1" | "true" | "on" => RT_ENABLED.store(true, Ordering::Relaxed),
                _ => {}
            },
            "vrs_mode" => if let Some(m) = crate::dev::vrs::VrsMode::parse(v) { VRS_MODE.store(m as u8, Ordering::Relaxed); },
            "quad_sample_fades" => apply_quad_sample_fades(v),
            "dynamic_profile" => apply_dynamic_profile_env(v),
            "dynamic_target_fps" => if let Ok(fps) = v.parse::<u32>() && (1..=1000).contains(&fps) {
                DYNAMIC_TARGET_FPS.store(fps, Ordering::Relaxed);
                DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
            },
            "dynamic_min_scale" => if let Ok(sc) = v.parse::<f32>() && sc.is_finite() && (0.5..=1.0).contains(&sc) {
                DYNAMIC_MIN_SCALE_BITS.store(sc.max(crate::governor::SCALE_FLOOR).to_bits(), Ordering::Relaxed);
                DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
            },
            "dynamic_max_scale" => if let Ok(sc) = v.parse::<f32>() && sc.is_finite() && (0.5..=1.0).contains(&sc) {
                DYNAMIC_MAX_SCALE_BITS.store(sc.to_bits(), Ordering::Relaxed);
                DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
            },
            "mini_hud" => if let Some(m) = MiniHudMode::parse(v) { MINI_HUD.store(m as u8, Ordering::Relaxed); },
            "control_legend" => apply_control_legend(v),
            "mouse_camera" => s.kbm[0] = Some(v.to_owned()),
            "mouse_sensitivity" => s.kbm[1] = Some(v.to_owned()),
            "mouse_ads_scale" => s.kbm[2] = Some(v.to_owned()),
            "mouse_deadzone" => s.kbm[3] = Some(v.to_owned()),
            "mouse_curve" => s.kbm[4] = Some(v.to_owned()),
            "mouse_smoothing_ms" => s.kbm[5] = Some(v.to_owned()),
            "mouse_invert_y" => s.kbm[6] = Some(v.to_owned()),
            "sprint_mode" => s.kbm[7] = Some(v.to_owned()),
            "rumble_gain_db" => s.kbm[8] = Some(v.to_owned()),
            "render_scale" => if v.eq_ignore_ascii_case("auto") {
                RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
            } else if let Ok(sc) = v.parse::<f32>() && (0.5..=1.0).contains(&sc) {
                RENDER_SCALE_BITS.store(sc.to_bits(), Ordering::Relaxed);
                RENDER_SCALE_OVERRIDDEN.store(true, Ordering::Relaxed);
            },
            "profile_mode" => apply_profile_mode(v),
            "fps_limit" => apply_env_fps_limit(v),
            "output_resolution" => if let Some((w, h)) = v.split_once(['x', 'X'])
                && let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>())
                && let Some(idx) = OUTPUT_MODES.iter().position(|&m| m == (w, h))
            {
                s.output_idx = idx;
            },
            "console_profile" => match v.to_ascii_lowercase().as_str() {
                "series-x" => s.console_profile = 0,
                "series-s" => s.console_profile = 1,
                _ => {}
            },
            _ => {}
        }
    }
}

fn format_conf(s: &OverlayState) -> String {
    let aniso = match ANISO.load(Ordering::Relaxed) { 4 => "4x", 8 => "8x", 16 => "16x", _ => "off" };
    let bias = mip_lod_bias();
    let sharpen = match SHARPEN_TENTHS.load(Ordering::Relaxed) {
        0 => "off".to_owned(),
        t => format!("{:.1}", f32::from(t) * 0.1),
    };
    let (ow, oh) = OUTPUT_MODES[s.output_idx];
    let console = if s.console_profile == 1 { "series-s" } else { "series-x" };
    let scale = f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed));
    let scale = if RENDER_SCALE_OVERRIDDEN.load(Ordering::Relaxed) {
        format!("{scale:.2}")
    } else {
        "auto".to_owned()
    };
    let profile_mode = if PROFILE_LOCKED.load(Ordering::Relaxed) { console } else if PROFILE_WHISKEY.load(Ordering::Relaxed) { "whiskey" } else { "custom" };
    let mut out = format!(
        "# Boxon in-game overlay configuration\n\
         present_mode = {}\n\
         aniso = {aniso}\n\
         mip_lod_bias = {bias:.2}\n\
         sharpen = {sharpen}\n\
         refresh_mb = {}\n\
         mini_hud = {}\n\
         render_scale = {scale}\n\
         output_resolution = {ow}x{oh}\n\
         console_profile = {console}\n\
         profile_mode = {profile_mode}\n",
        present_mode().as_str(),
        REFRESH_MB.load(Ordering::Relaxed),
        mini_hud_mode().as_str(),
    );
    let fps = FPS_LIMIT.load(Ordering::Relaxed);
    if fps != u32::MAX {
        let fps_str = if fps == 0 { "uncapped".to_owned() } else { fps.to_string() };
        out.push_str(&format!("fps_limit = {fps_str}\n"));
    } else if FPS_NATIVE_EXPLICIT.load(Ordering::Relaxed) {
        out.push_str("fps_limit = native\n");
    }
    let drop = u32::from(MIP_DROP.load(Ordering::Relaxed).min(3));
    if drop > 0 {
        out.push_str(&format!("mip_drop = {drop}\n"));
    }
    let max_dim = max_tex_dim();
    if max_dim > 0 {
        out.push_str(&format!("max_tex_dim = {max_dim}\n"));
    }
    let shadow = shadow_scale_pct();
    if shadow == 25 {
        out.push_str("shadow_scale = quarter\n");
    } else if shadow != 100 {
        out.push_str("shadow_scale = half\n");
    }
    let budget = streaming_budget_mb();
    if budget > 0 {
        out.push_str(&format!("streaming_budget_mb = {budget}\n"));
    }
    if !RT_ENABLED.load(Ordering::Relaxed) {
        out.push_str("rt_enabled = false\n");
    }
    if CONTROL_LEGEND.load(Ordering::Relaxed) {
        out.push_str("control_legend = true\n");
    }
    out.push_str(&format!("vrs_mode = {}\n", crate::dev::vrs::VrsMode::from_u8(VRS_MODE.load(Ordering::Relaxed)).as_str()));
    out.push_str(if QUAD_SAMPLE_FADES.load(Ordering::Relaxed) { "quad_sample_fades = on\n" } else { "quad_sample_fades = off\n" });
    out.push_str(&format!("present_filter = {}\n", PresentFilter::from_u8(PRESENT_FILTER.load(Ordering::Relaxed)).as_str()));
    let dyn_on = DYNAMIC_PROFILE.load(Ordering::Relaxed);
    let dyn_fps = DYNAMIC_TARGET_FPS.load(Ordering::Relaxed);
    let dyn_min = f32::from_bits(DYNAMIC_MIN_SCALE_BITS.load(Ordering::Relaxed));
    let dyn_max = f32::from_bits(DYNAMIC_MAX_SCALE_BITS.load(Ordering::Relaxed));
    out.push_str(if dyn_on { "dynamic_profile = on\n" } else { "dynamic_profile = off\n" });
    if dyn_on
        || dyn_fps != 60
        || (dyn_min - crate::governor::SCALE_FLOOR).abs() > 1e-4
        || (dyn_max - 1.0).abs() > 1e-4
    {
        out.push_str(&format!(
            "dynamic_target_fps = {dyn_fps}\ndynamic_min_scale = {dyn_min:.2}\ndynamic_max_scale = {dyn_max:.2}\n"
        ));
    }
    for (key, v) in ["hdr_mode", "hdr_peak_nits"].iter().zip(&s.hdr)
    {
        if let Some(v) = v {
            out.push_str(&format!("{key} = {v}\n"));
        }
    }
    for (key, v) in [
        "mouse_camera",
        "mouse_sensitivity",
        "mouse_ads_scale",
        "mouse_deadzone",
        "mouse_curve",
        "mouse_smoothing_ms",
        "mouse_invert_y",
        "sprint_mode",
        "rumble_gain_db",
    ]
    .iter()
    .zip(&s.kbm)
    {
        if let Some(v) = v {
            out.push_str(&format!("{key} = {v}\n"));
        }
    }
    out
}

/// `overlay.conf`'s HDR keys (#217): `[hdr_mode, hdr_peak_nits]`, unvalidated (`hdr::Settings::parse`
/// validates). Each is the fallback for its `BOXON_HDR*` variable. A leftover `hdr_paper_white_nits`
/// line (the removed paper-white control) is ignored and dropped at the next save.
pub fn hdr_conf() -> [Option<String>; 2] {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    g.hdr.clone()
}

/// Sets [`CONTROL_LEGEND`] from an `overlay.conf` / `BOXON_CONTROL_LEGEND` value (`on|off`, `1|0`, `true|false`).
fn apply_control_legend(v: &str) {
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => CONTROL_LEGEND.store(false, Ordering::Relaxed),
        "1" | "true" | "on" => CONTROL_LEGEND.store(true, Ordering::Relaxed),
        _ => {}
    }
}

/// Sets [`QUAD_SAMPLE_FADES`] from an `overlay.conf` / `VKB_QUAD_SAMPLE_FADES` value (`on|off`, `1|0`,
/// `true|false`); anything else leaves it.
fn apply_quad_sample_fades(v: &str) {
    match v.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => QUAD_SAMPLE_FADES.store(false, Ordering::Relaxed),
        "1" | "true" | "on" => QUAD_SAMPLE_FADES.store(true, Ordering::Relaxed),
        _ => {}
    }
}

/// Parses `dynamic_profile` / `VKB_DYNAMIC_PROFILE` (`off|on|30|45|60`; numeric values enable the
/// governor at that target FPS, #211).
fn apply_dynamic_profile_env(v: &str) {
    match v.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => {
            DYNAMIC_PROFILE.store(false, Ordering::Relaxed);
            DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
        }
        "1" | "true" | "on" => {
            DYNAMIC_PROFILE.store(true, Ordering::Relaxed);
            DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
        }
        other => {
            if let Ok(fps) = other.parse::<u32>() && (1..=1000).contains(&fps) {
                DYNAMIC_TARGET_FPS.store(fps, Ordering::Relaxed);
                DYNAMIC_PROFILE.store(true, Ordering::Relaxed);
                DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn apply_env_fps_limit(raw: &str) {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("native") || t.eq_ignore_ascii_case("title") {
        FPS_LIMIT.store(u32::MAX, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(true, Ordering::Relaxed);
    } else if t.eq_ignore_ascii_case("uncapped") || t == "0" {
        FPS_LIMIT.store(0, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
    } else if let Ok(fps) = t.parse::<u32>()
        && (1..=1000).contains(&fps)
    {
        FPS_LIMIT.store(fps, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
    }
}

fn apply_env_frame_interval_ms(raw: &str) {
    let t = raw.trim();
    if t.eq_ignore_ascii_case("native") || t.eq_ignore_ascii_case("title") {
        FPS_LIMIT.store(u32::MAX, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(true, Ordering::Relaxed);
    } else if t.eq_ignore_ascii_case("uncapped") || t == "0" {
        FPS_LIMIT.store(0, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
    } else if let Ok(ms) = t.parse::<f64>()
        && ms.is_finite()
        && ms >= 0.0
    {
        if ms == 0.0 {
            FPS_LIMIT.store(0, Ordering::Relaxed);
        } else {
            let fps = (1000.0 / ms).round().clamp(1.0, 1000.0) as u32;
            FPS_LIMIT.store(fps, Ordering::Relaxed);
        }
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
    }
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

fn default_conf_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)).join("boxon"))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".config").join("boxon")));
    #[cfg(windows)]
    let base = base.or_else(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Boxon")));
    Some(base?.join("overlay.conf"))
}

fn save_conf(s: &OverlayState) {
    if cfg!(test) && s.conf_path_override.is_none() {
        return;
    }
    let Some(path) = s.conf_path_override.clone().or_else(default_conf_path) else {
        return;
    };
    let _ = target::write_atomic(&path, &format_conf(s));
}

fn clamp_external_selection(s: &mut OverlayState) {
    if s.tab == Tab::ExternalConfig {
        let count = row_count(s);
        if s.selected >= count {
            s.selected = count.saturating_sub(1);
        }
        s.scroll = s.scroll.min(count.saturating_sub(VISIBLE_ROWS));
        keep_visible(s, count);
    }
}

fn ensure_external_loaded(s: &mut OverlayState) {
    if s.ext_loaded {
        return;
    }
    s.ext_loaded = true;
    let loaded = schema::discover_and_load_schema(s.storage_hint.as_deref(), s.ext_schema_path_override.as_deref());
    let Some((_schema_path, schema)) = loaded else {
        s.ext_schema = None;
        s.ext_values.clear();
        s.ext_preset_idx = 0;
        s.ext_target_exists = false;
        s.ext_target_path = None;
        s.status = Some("No external config schema loaded".to_owned());
        clamp_external_selection(s);
        return;
    };
    let target_path = s
        .ext_target_path_override
        .clone()
        .or_else(|| schema::resolve_target_path(&schema, s.storage_hint.as_deref()));
    if let Some(path) = target_path.as_ref()
        && let Ok(text) = std::fs::read_to_string(path)
    {
        s.ext_values = schema.load_values(&text);
        s.ext_target_exists = true;
        s.status = Some(format!("Loaded {}", path.file_name().unwrap_or_default().to_string_lossy()));
    } else {
        s.ext_values = schema.default_values();
        s.ext_target_exists = false;
        let name = target_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| schema.target_rel_path.display().to_string());
        s.status = Some(format!("{name}: absent (schema defaults)"));
    }
    s.ext_preset_idx = 0;
    s.ext_target_path = target_path;
    s.ext_schema = Some(schema);
    clamp_external_selection(s);
}

fn save_external(s: &mut OverlayState) {
    let Some(schema) = s.ext_schema.as_ref() else {
        s.status = Some("No external config schema loaded".to_owned());
        return;
    };
    if cfg!(test) && s.ext_target_path.is_none() && s.ext_target_path_override.is_none() {
        return;
    }
    let Some(path) = s
        .ext_target_path
        .clone()
        .or_else(|| s.ext_target_path_override.clone())
        .or_else(|| schema::resolve_target_path(schema, s.storage_hint.as_deref()))
    else {
        s.status = Some("External target config path unknown".to_owned());
        return;
    };
    s.ext_target_path = Some(path.clone());
    let existing = std::fs::read_to_string(&path).ok();
    let rendered = schema.apply_to_target(existing.as_deref(), &s.ext_values);
    match target::write_atomic(&path, &rendered) {
        Ok(()) => {
            s.ext_target_exists = true;
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            s.status = Some(format!("Saved {name} [Restart]"));
        }
        Err(e) => s.status = Some(format!("Save failed: {e}")),
    }
}

pub fn init_once() {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
}

#[inline]
pub fn is_open() -> bool {
    if crate::present::ext_overlay::is_active() {
        let open = crate::present::ext_overlay::is_open();
        OPEN.store(open, Ordering::Relaxed);
        return open;
    }
    OPEN.load(Ordering::Relaxed)
}

pub fn set_open(open: bool) {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    if open && g.tab == Tab::ExternalConfig {
        ensure_external_loaded(&mut g);
    }
    OPEN.store(open, Ordering::Relaxed);
    if crate::present::ext_overlay::is_active() {
        crate::present::ext_overlay::sync_open(open);
    }
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
}

pub fn toggle() -> bool {
    toggle_with_origin(false)
}

/// Toggles the overlay and records whether the toggle came from keyboard (`F10`) vs gamepad (#515).
pub fn toggle_with_origin(from_keyboard: bool) -> bool {
    LAST_INPUT_KEYBOARD.store(from_keyboard, Ordering::Relaxed);
    let next = !is_open();
    set_open(next);
    if crate::present::ext_overlay::is_active() {
        let code = if from_keyboard {
            NAV_TOGGLE | NAV_ORIGIN_KEYBOARD
        } else {
            NAV_TOGGLE
        };
        crate::present::ext_overlay::push_nav(code);
    }
    next
}

/// Returns whether the most recent overlay toggle/nav input originated from keyboard (#515).
#[inline]
pub fn last_input_keyboard() -> bool {
    LAST_INPUT_KEYBOARD.load(Ordering::Relaxed)
}

/// Returns whether the on-screen KB+M Control Legend HUD (`F8`) is currently visible (#515).
#[inline]
pub fn control_legend() -> bool {
    CONTROL_LEGEND.load(Ordering::Relaxed)
}

/// Sets the on-screen KB+M Control Legend HUD visibility (#515).
pub fn set_control_legend(on: bool) {
    CONTROL_LEGEND.store(on, Ordering::Relaxed);
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// Toggles the on-screen KB+M Control Legend HUD (`F8`) and returns the new state (#515).
pub fn toggle_control_legend() -> bool {
    let next = !CONTROL_LEGEND.load(Ordering::Relaxed);
    CONTROL_LEGEND.store(next, Ordering::Relaxed);
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
    next
}

#[inline]
pub fn mini_hud_mode() -> MiniHudMode {
    MiniHudMode::from_u8(MINI_HUD.load(Ordering::Relaxed))
}

pub fn present_mode() -> PresentModeChoice {
    PresentModeChoice::from_u8(PRESENT_MODE.load(Ordering::Relaxed))
}

pub fn take_swapchain_dirty() -> bool {
    SWAPCHAIN_DIRTY.swap(false, Ordering::AcqRel)
}

#[inline]
pub fn aniso_override() -> u8 {
    ANISO.load(Ordering::Relaxed)
}

#[inline]
pub fn mip_lod_bias() -> f32 {
    f32::from(MIP_BIAS_STEPS.load(Ordering::Relaxed)) * 0.25
}

#[inline]
pub fn sampler_epoch() -> u64 {
    SAMPLER_EPOCH.load(Ordering::Relaxed)
}

#[inline]
fn governor_active() -> bool {
    GOV_ACTIVE.load(Ordering::Relaxed) && !PROFILE_LOCKED.load(Ordering::Relaxed)
}

#[inline]
pub fn sharpen() -> f32 {
    let t = if governor_active() {
        GOV_SHARPEN_TENTHS.load(Ordering::Relaxed)
    } else {
        SHARPEN_TENTHS.load(Ordering::Relaxed)
    };
    if t == 0 { 0.0 } else { f32::from(t) * 0.1 }
}

/// Returns `true` while a locked 1:1 console profile (`series-s` / `series-x`) is active.
#[inline]
pub fn is_profile_locked() -> bool {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    PROFILE_LOCKED.load(Ordering::Relaxed)
}

/// The present scaling filter (#216), read at every present. A locked Series S/X profile is always
/// [`PresentFilter::Scale`] (console-authentic linear-light scaling, AGENTS.md rule 8).
#[inline]
pub fn present_filter() -> PresentFilter {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    if PROFILE_LOCKED.load(Ordering::Relaxed) {
        return PresentFilter::Scale;
    }
    PresentFilter::from_u8(PRESENT_FILTER.load(Ordering::Relaxed))
}

#[inline]
pub fn refresh_mb() -> u32 {
    if governor_active() {
        GOV_REFRESH_MB.load(Ordering::Relaxed)
    } else {
        REFRESH_MB.load(Ordering::Relaxed)
    }
}

#[inline]
pub fn refresh_budget_bytes() -> u64 {
    u64::from(refresh_mb()) << 20
}

#[inline]
pub fn mip_drop() -> u32 {
    let raw = if governor_active() {
        GOV_MIP_DROP.load(Ordering::Relaxed)
    } else {
        MIP_DROP.load(Ordering::Relaxed)
    };
    u32::from(raw.min(3))
}

#[inline]
pub fn max_tex_dim() -> u32 {
    MAX_TEX_DIM.load(Ordering::Relaxed)
}

#[inline]
pub fn shadow_scale_pct() -> u8 {
    match SHADOW_SCALE_PCT.load(Ordering::Relaxed) {
        25 => 25,
        50 => 50,
        _ => 100,
    }
}

/// The stored `streaming_budget_mb`: MiB, or `0` for `auto` (resolved per device by
/// [`crate::streambudget::resolve`]).
#[inline]
pub fn streaming_budget_mb() -> u32 {
    STREAMING_BUDGET_MB.load(Ordering::Relaxed).min(crate::streambudget::MAX_EXPLICIT_MB)
}

#[inline]
pub fn rt_enabled() -> bool {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    RT_ENABLED.load(Ordering::Relaxed)
}

/// The effective Variable Rate Shading mode (#214), read at every draw, so an F10 change is live.
///
/// A locked Series S/X profile (and so a PortWatch run, which the launcher writes as a locked
/// profile) is always `Native`: it is the console's shading-rate behaviour, not a quality knob
/// (AGENTS.md rule 8). `Off` forces `1x1` + `[KEEP, KEEP]` and no attachment (`dev::vrs`).
#[inline]
pub fn vrs_mode() -> crate::dev::vrs::VrsMode {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    if PROFILE_LOCKED.load(Ordering::Relaxed) {
        return crate::dev::vrs::VrsMode::Native;
    }
    crate::dev::vrs::VrsMode::from_u8(VRS_MODE.load(Ordering::Relaxed))
}

/// The backend reports whether the device has variable rate shading (`VrsCaps::supported`), once at
/// start: the F10 row and the launcher's control are disabled without it.
pub fn set_vrs_supported(on: bool) {
    VRS_SUPPORTED.store(on, Ordering::Relaxed);
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
}

/// Whether the title's 2x2 quad sample masks (`OMSetSampleMaskX`, #215) apply: the setting, and always
/// in a locked Series S/X profile (the console's own behaviour). Read per graphics draw
/// (`draw.rs`, `execworker/draw.rs`): a change takes effect on the next draw, with no pipeline rebuild.
#[inline]
pub fn quad_sample_fades() -> bool {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    QUAD_SAMPLE_FADES.load(Ordering::Relaxed) || PROFILE_LOCKED.load(Ordering::Relaxed)
}

pub fn apply_low_vram_preset() {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    MIP_DROP.store(1, Ordering::Relaxed);
    REFRESH_MB.store(32, Ordering::Relaxed);
    STREAMING_BUDGET_MB.store(1024, Ordering::Relaxed);
    SHADOW_SCALE_PCT.store(50, Ordering::Relaxed);
    RENDER_SCALE_BITS.store(0.75_f32.to_bits(), Ordering::Relaxed);
    RENDER_SCALE_OVERRIDDEN.store(true, Ordering::Relaxed);
    RT_ENABLED.store(false, Ordering::Relaxed);
    // INVARIANT (#466): Low-VRAM preset diverges from Whiskey (0.75 vs 0.50 scale).
    PROFILE_WHISKEY.store(false, Ordering::Relaxed);
    save_conf(&g);
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn fps_limit() -> u32 {
    let f = FPS_LIMIT.load(Ordering::Relaxed);
    if f == u32::MAX { 0 } else { f }
}

#[inline]
pub fn ui_epoch() -> u64 {
    UI_EPOCH.load(Ordering::Relaxed)
}

/// Records that the external Quick Menu requested a clean title shutdown (#397).
pub fn set_quit_requested() {
    QUIT_REQUESTED.store(true, Ordering::Release);
}

/// Returns whether a clean title shutdown has been requested by the Quick Menu (#397).
#[inline]
pub fn quit_requested() -> bool {
    QUIT_REQUESTED.load(Ordering::Acquire) || crate::present::ext_overlay::peek_quit_requested()
}

/// Reports whether the PE loader registered a live render-scale hook (`OP_LIVE_OVERLAY` cmd 3,
/// #211 Axis A capability gate).
pub fn set_scale_hook_available(on: bool) {
    if SCALE_HOOK_AVAILABLE.swap(on, Ordering::Relaxed) != on {
        DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
        UI_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether a live render-scale hook is available for Dynamic Profile Axis A (#211).
#[inline]
pub fn scale_hook_available() -> bool {
    SCALE_HOOK_AVAILABLE.load(Ordering::Relaxed)
}

/// Whether the closed-loop Dynamic Profile governor is enabled for this session (#211).
///
/// INVARIANT (#211): strictly opt-in and force-disabled in locked Series S/X and PortWatch
/// profiles (AGENTS.md Rule 8 & Rule 10) so deterministic benchmark/hardware presets are never
/// altered by dynamic scaling.
#[inline]
pub fn dynamic_profile_enabled() -> bool {
    if !INIT_DONE.load(Ordering::Acquire) {
        let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
        ensure_init(&mut g);
    }
    DYNAMIC_PROFILE.load(Ordering::Relaxed) && !PROFILE_LOCKED.load(Ordering::Relaxed)
}

/// Monotonic revision bumped whenever Dynamic Profile settings, user baselines, or scale-hook
/// availability change (#211).
#[inline]
pub fn dynamic_epoch() -> u64 {
    DYNAMIC_EPOCH.load(Ordering::Relaxed)
}

/// Builds the current [`crate::governor::GovernorConfig`] from user baselines and Dynamic Profile
/// settings (#211).
pub fn governor_config() -> crate::governor::GovernorConfig {
    let base_sh = SHARPEN_TENTHS.load(Ordering::Relaxed);
    let base_sharpen = if base_sh == 0 { 0.0 } else { f32::from(base_sh) * 0.1 };
    let initial_scale = if RENDER_SCALE_OVERRIDDEN.load(Ordering::Relaxed) {
        f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed))
    } else {
        1.0
    };
    crate::governor::GovernorConfig {
        target_fps: DYNAMIC_TARGET_FPS.load(Ordering::Relaxed).clamp(1, 1000),
        min_scale: f32::from_bits(DYNAMIC_MIN_SCALE_BITS.load(Ordering::Relaxed)),
        max_scale: f32::from_bits(DYNAMIC_MAX_SCALE_BITS.load(Ordering::Relaxed)),
        initial_scale,
        base_sharpen,
        base_refresh_mb: REFRESH_MB.load(Ordering::Relaxed),
        base_mip_drop: u32::from(MIP_DROP.load(Ordering::Relaxed).min(3)),
        scale_hook: SCALE_HOOK_AVAILABLE.load(Ordering::Relaxed),
    }
}

/// Publishes one [`crate::governor::GovernorDecision`] to the live actuator atomics (#211).
pub fn apply_governor_decision(d: &crate::governor::GovernorDecision) {
    match d.scale {
        Some(sc) => {
            GOV_SCALE_BITS.store(sc.to_bits(), Ordering::Relaxed);
            GOV_SCALE_VALID.store(true, Ordering::Relaxed);
        }
        None => GOV_SCALE_VALID.store(false, Ordering::Relaxed),
    }
    let sh_tenths = if d.sharpen <= 0.05 {
        0
    } else {
        ((d.sharpen * 10.0).round() as u8).clamp(1, 10)
    };
    GOV_SHARPEN_TENTHS.store(sh_tenths, Ordering::Relaxed);
    GOV_REFRESH_MB.store(d.refresh_mb, Ordering::Relaxed);
    GOV_MIP_DROP.store(d.mip_drop.min(3) as u8, Ordering::Relaxed);
    GOV_ACTIVE.store(true, Ordering::Release);
}

/// Clears active governor overrides so `sharpen()`, `refresh_mb()`, `mip_drop()`, and
/// `live_pe_outputs()` immediately return the user's saved baselines (#211).
pub fn clear_governor_decision() {
    GOV_ACTIVE.store(false, Ordering::Release);
    GOV_SCALE_VALID.store(false, Ordering::Relaxed);
}

/// Short Mini-HUD status line while the Dynamic Profile governor is active (#211).
pub fn governor_hud_summary() -> Option<String> {
    if !governor_active() {
        return None;
    }
    let target = DYNAMIC_TARGET_FPS.load(Ordering::Relaxed);
    let detile = GOV_REFRESH_MB.load(Ordering::Relaxed);
    let sh = sharpen();
    if GOV_SCALE_VALID.load(Ordering::Relaxed) {
        let sc = f32::from_bits(GOV_SCALE_BITS.load(Ordering::Relaxed));
        Some(format!("DRS {sc:.2}x ({target}t)  RCAS {sh:.1}  DETILE {detile}M"))
    } else {
        Some(format!("DYN (NO DRS)  DETILE {detile}M"))
    }
}

pub fn live_pe_outputs() -> (u64, u64, u64) {
    let scale_bits = if governor_active() && GOV_SCALE_VALID.load(Ordering::Relaxed) {
        u64::from(GOV_SCALE_BITS.load(Ordering::Relaxed))
    } else if RENDER_SCALE_OVERRIDDEN.load(Ordering::Relaxed) {
        u64::from(RENDER_SCALE_BITS.load(Ordering::Relaxed))
    } else {
        0
    };
    let fps = u64::from(FPS_LIMIT.load(Ordering::Relaxed));
    let upscaler = u64::from(UPSCALER.load(Ordering::Relaxed));
    (scale_bits, fps, upscaler)
}

pub fn set_storage_hint(hint: &str) {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    g.storage_hint = Some(hint.to_owned());
    g.ext_loaded = false;
    g.ext_target_path = None;
    if is_open() && g.tab == Tab::ExternalConfig {
        ensure_external_loaded(&mut g);
        UI_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
}

pub fn nav(action: u64) {
    let from_keyboard = (action & NAV_ORIGIN_KEYBOARD) != 0;
    let base = action & NAV_CODE_MASK;
    LAST_INPUT_KEYBOARD.store(from_keyboard, Ordering::Relaxed);
    // INVARIANT (#339, #515): When an external Slint overlay SHM is active (`VKB_OVERLAY_SHM`),
    // forward toggle and navigation events (with keyboard/gamepad origin tag) directly to the
    // SHM ring instead of mutating the built-in F10 bitmap menu; keep standalone CLI bitmap menu
    // behavior 100% identical when `ext_overlay::is_active()` is false.
    if crate::present::ext_overlay::is_active() {
        if base == NAV_TOGGLE {
            toggle_with_origin(from_keyboard);
        } else if is_open() {
            crate::present::ext_overlay::push_nav(action);
        }
        return;
    }
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    if base == NAV_TOGGLE {
        let next = !OPEN.load(Ordering::Relaxed);
        OPEN.store(next, Ordering::Relaxed);
        if next && g.tab == Tab::ExternalConfig {
            ensure_external_loaded(&mut g);
        }
        UI_EPOCH.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if !OPEN.load(Ordering::Relaxed) {
        return;
    }
    match base {
        NAV_BACK => {
            OPEN.store(false, Ordering::Relaxed);
        }
        NAV_PREV_TAB => {
            g.tab = Tab::from_usize((g.tab as usize + 2) % 3);
            g.selected = 0;
            g.scroll = 0;
            if g.tab == Tab::ExternalConfig {
                ensure_external_loaded(&mut g);
            }
        }
        NAV_NEXT_TAB => {
            g.tab = Tab::from_usize((g.tab as usize + 1) % 3);
            g.selected = 0;
            g.scroll = 0;
            if g.tab == Tab::ExternalConfig {
                ensure_external_loaded(&mut g);
            }
        }
        NAV_UP => {
            let count = row_count(&g);
            g.selected = if g.selected == 0 { count - 1 } else { g.selected - 1 };
            keep_visible(&mut g, count);
        }
        NAV_DOWN => {
            let count = row_count(&g);
            g.selected = (g.selected + 1) % count;
            keep_visible(&mut g, count);
        }
        NAV_LEFT => adjust_row(&mut g, -1, false),
        NAV_RIGHT => adjust_row(&mut g, 1, false),
        NAV_CONFIRM => adjust_row(&mut g, 1, true),
        _ => {}
    }
    UI_EPOCH.fetch_add(1, Ordering::Relaxed);
}

pub const VISIBLE_ROWS: usize = 12;

fn keep_visible(g: &mut OverlayState, _count: usize) {
    if g.selected < g.scroll {
        g.scroll = g.selected;
    } else if g.selected >= g.scroll + VISIBLE_ROWS {
        g.scroll = g.selected + 1 - VISIBLE_ROWS;
    }
}

/// Rows of the Renderer tab (`snapshot`); every one is reachable by `NAV_UP` / `NAV_DOWN`.
const RENDERER_ROWS: usize = 10;

fn row_count(g: &OverlayState) -> usize {
    match g.tab {
        Tab::Renderer => RENDERER_ROWS,
        Tab::Display => 5,
        Tab::ExternalConfig => match &g.ext_schema {
            None => 1,
            Some(schema) => usize::from(!schema.presets.is_empty()) + schema.fields.len() + 1,
        },
    }
}

fn cycle_index(len: usize, cur: usize, dir: i32) -> usize {
    if dir < 0 {
        (cur + len - 1) % len
    } else {
        (cur + 1) % len
    }
}

fn adjust_row(g: &mut OverlayState, dir: i32, confirm: bool) {
    if PROFILE_LOCKED.load(Ordering::Relaxed) {
        // The locked Series S/X profiles are the hardware spec: aniso, mip bias,
        // sharpen, mip drop, VRS, LOD fades, the present filter, and every Display row
        // stay native. Host-only rows (present mode, detile budget, mini-HUD) remain adjustable.
        let locked = match g.tab {
            Tab::Renderer => matches!(g.selected, 1 | 2 | 3 | 6 | 7 | 8 | 9),
            Tab::Display => true,
            Tab::ExternalConfig => false,
        };
        if locked {
            return;
        }
    }
    match g.tab {
        Tab::Renderer => {
            match g.selected {
                0 => {
                    let cur = PRESENT_MODE.load(Ordering::Relaxed) as usize;
                    let next = cycle_index(3, cur, dir) as u8;
                    PRESENT_MODE.store(next, Ordering::Relaxed);
                    SWAPCHAIN_DIRTY.store(true, Ordering::Release);
                }
                1 => {
                    let cur = ANISO.load(Ordering::Relaxed);
                    let idx = ANISO_CHOICES.iter().position(|&a| a == cur).unwrap_or(0);
                    let next = ANISO_CHOICES[cycle_index(ANISO_CHOICES.len(), idx, dir)];
                    ANISO.store(next, Ordering::Relaxed);
                    SAMPLER_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                2 => {
                    let cur = MIP_BIAS_STEPS.load(Ordering::Relaxed);
                    let next = if confirm && cur == 4 { -8 } else { (cur + dir as i8).clamp(-8, 4) };
                    MIP_BIAS_STEPS.store(next, Ordering::Relaxed);
                    SAMPLER_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                3 => {
                    let cur = SHARPEN_TENTHS.load(Ordering::Relaxed);
                    let next = if dir < 0 {
                        if cur <= 2 { 0 } else { cur - 1 }
                    } else if cur == 0 {
                        2
                    } else if cur >= 10 {
                        if confirm { 0 } else { 10 }
                    } else {
                        cur + 1
                    };
                    SHARPEN_TENTHS.store(next, Ordering::Relaxed);
                    DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                4 => {
                    let cur = REFRESH_MB.load(Ordering::Relaxed);
                    let idx = REFRESH_MB_CHOICES.iter().position(|&m| m == cur).unwrap_or(1);
                    let next = REFRESH_MB_CHOICES[cycle_index(REFRESH_MB_CHOICES.len(), idx, dir)];
                    REFRESH_MB.store(next, Ordering::Relaxed);
                    DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                5 => {
                    let cur = MINI_HUD.load(Ordering::Relaxed) as usize;
                    MINI_HUD.store(cycle_index(3, cur, dir) as u8, Ordering::Relaxed);
                }
                6 => {
                    let cur = MIP_DROP.load(Ordering::Relaxed).min(2) as usize;
                    MIP_DROP.store(cycle_index(3, cur, dir) as u8, Ordering::Relaxed);
                    DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                // Variable Rate Shading (#214): disabled (no change, no save) on a device without it.
                7 => {
                    if !VRS_SUPPORTED.load(Ordering::Relaxed) {
                        return;
                    }
                    let cur = VRS_MODE.load(Ordering::Relaxed) as usize;
                    VRS_MODE.store(cycle_index(2, cur, dir) as u8, Ordering::Relaxed);
                }
                // LOD dither fades (#215).
                8 => {
                    let on = QUAD_SAMPLE_FADES.load(Ordering::Relaxed);
                    QUAD_SAMPLE_FADES.store(!on, Ordering::Relaxed);
                }
                // Present scaling filter (#216).
                9 => {
                    let cur = PRESENT_FILTER.load(Ordering::Relaxed) as usize;
                    PRESENT_FILTER.store(cycle_index(2, cur.min(1), dir) as u8, Ordering::Relaxed);
                }
                _ => {}
            }
            // INVARIANT (#466): Non-host-only renderer rows transition Whiskey -> Custom.
            if !matches!(g.selected, 4 | 5) { PROFILE_WHISKEY.store(false, Ordering::Relaxed); }
            save_conf(g);
        }
        Tab::Display => {
            match g.selected {
                0 => {
                    RENDER_SCALE_OVERRIDDEN.store(true, Ordering::Relaxed);
                    let cur_pct = (f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed)) * 100.0).round() as u32;
                    let min_pct = if UPSCALER.load(Ordering::Relaxed) == 7 { 67 } else { 50 };
                    let valid: Vec<u32> = RENDER_SCALE_STEPS.iter().copied().filter(|&p| p >= min_pct).collect();
                    let idx = valid.iter().position(|&p| p >= cur_pct).unwrap_or(0);
                    let next_idx = if dir < 0 {
                        if idx == 0 { if confirm { valid.len() - 1 } else { 0 } } else { idx - 1 }
                    } else if idx + 1 >= valid.len() {
                        if confirm { 0 } else { valid.len() - 1 }
                    } else {
                        idx + 1
                    };
                    let pct = valid[next_idx];
                    let val = if pct == 67 { 2.0_f32 / 3.0 } else { pct as f32 / 100.0 };
                    RENDER_SCALE_BITS.store(val.to_bits(), Ordering::Relaxed);
                    RENDER_SCALE_OVERRIDDEN.store(true, Ordering::Relaxed);
                    DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                1 => {
                    let cur = FPS_LIMIT.load(Ordering::Relaxed);
                    let idx = FPS_CHOICES.iter().position(|&f| f == cur).unwrap_or(0);
                    let next = FPS_CHOICES[cycle_index(FPS_CHOICES.len(), idx, dir)];
                    FPS_LIMIT.store(next, Ordering::Relaxed);
                    FPS_NATIVE_EXPLICIT.store(next == u32::MAX, Ordering::Relaxed);
                }
                2 => {
                    g.output_idx = cycle_index(OUTPUT_MODES.len(), g.output_idx, dir);
                }
                3 => {
                    g.console_profile = cycle_index(2, g.console_profile as usize, dir) as u8;
                }
                // Closed-loop Dynamic Profile governor (#211): Off / Target 30 / Target 45 / Target 60.
                4 => {
                    let cur_slot = if !DYNAMIC_PROFILE.load(Ordering::Relaxed) {
                        0usize
                    } else {
                        let fps = DYNAMIC_TARGET_FPS.load(Ordering::Relaxed);
                        DYNAMIC_TARGET_CHOICES
                            .iter()
                            .position(|&t| t == fps)
                            .map_or(3, |i| i + 1)
                    };
                    let next_slot = cycle_index(DYNAMIC_TARGET_CHOICES.len() + 1, cur_slot, dir);
                    if next_slot == 0 {
                        DYNAMIC_PROFILE.store(false, Ordering::Relaxed);
                    } else {
                        DYNAMIC_TARGET_FPS.store(DYNAMIC_TARGET_CHOICES[next_slot - 1], Ordering::Relaxed);
                        DYNAMIC_PROFILE.store(true, Ordering::Relaxed);
                    }
                    DYNAMIC_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            // INVARIANT (#466): Mutating any Display row in F10 transitions Whiskey to Custom.
            PROFILE_WHISKEY.store(false, Ordering::Relaxed);
            save_conf(g);
        }
        Tab::ExternalConfig => {
            ensure_external_loaded(g);
            let Some(schema) = g.ext_schema.clone() else {
                g.status = Some("No external config schema loaded".to_owned());
                return;
            };
            let has_presets = !schema.presets.is_empty();
            let save_row = usize::from(has_presets) + schema.fields.len();
            if has_presets && g.selected == 0 {
                if !confirm {
                    g.ext_preset_idx = cycle_index(schema.presets.len(), g.ext_preset_idx, dir);
                }
                g.ext_values = schema.apply_preset(g.ext_preset_idx);
                save_external(g);
            } else if g.selected == save_row {
                if confirm || dir != 0 {
                    save_external(g);
                }
            } else if let Some(field_idx) = g.selected.checked_sub(usize::from(has_presets))
                && let Some(field) = schema.fields.get(field_idx)
            {
                let cur = g.ext_values.get(field_idx).map_or(field.default.as_str(), String::as_str);
                let next = schema::step_value(field, cur, dir);
                if let Some(slot) = g.ext_values.get_mut(field_idx) {
                    *slot = next;
                }
                if g.ext_target_exists {
                    save_external(g);
                } else {
                    g.status = Some("Edited (use Save Config to create target file)".to_owned());
                }
            }
        }
    }
}

/// The Renderer tab's Variable Rate Shading row: the mode, `(locked)` on a Series S/X profile (always
/// native), and an `Unsupported by GPU` badge on a device without `VK_KHR_fragment_shading_rate`.
fn vrs_row(locked: bool) -> MenuRow {
    let label = if locked { "Variable Rate Shading (locked)" } else { "Variable Rate Shading" };
    let value = if VRS_SUPPORTED.load(Ordering::Relaxed) { vrs_mode().label().to_owned() } else { "Unsupported by GPU".to_owned() };
    MenuRow { label: label.into(), value, restart_required: false }
}

pub fn snapshot() -> MenuSnapshot {
    let mut g = state().lock().unwrap_or_else(|p| p.into_inner());
    ensure_init(&mut g);
    let open = OPEN.load(Ordering::Relaxed);
    if open && g.tab == Tab::ExternalConfig {
        ensure_external_loaded(&mut g);
    }
    let rows = match g.tab {
        Tab::Renderer => vec![
            MenuRow { label: "Present Mode".into(), value: present_mode().label().into(), restart_required: false },
            MenuRow { label: "Forced Aniso".into(), value: match aniso_override() { 0 => "Off".into(), a => format!("{a}x") }, restart_required: false },
            MenuRow { label: "Mip LOD Bias".into(), value: format!("{:+.2}", mip_lod_bias()), restart_required: false },
            MenuRow { label: "RCAS Sharpen (Scene)".into(), value: match SHARPEN_TENTHS.load(Ordering::Relaxed) { 0 => "Off".into(), t => format!("{:.1}", f32::from(t) * 0.1) }, restart_required: false },
            MenuRow { label: "Detile Budget".into(), value: format!("{} MiB", refresh_mb()), restart_required: false },
            MenuRow { label: "Mini-HUD".into(), value: mini_hud_mode().label().into(), restart_required: false },
            MenuRow {
                label: "Mip Drop (Low-VRAM)".into(),
                value: match mip_drop() {
                    1 => "-1 mip".into(),
                    2 => "-2 mips".into(),
                    _ => "Off (Native)".into(),
                },
                restart_required: false,
            },
            vrs_row(PROFILE_LOCKED.load(Ordering::Relaxed)),
            MenuRow {
                label: if PROFILE_LOCKED.load(Ordering::Relaxed) { "LOD Dither Fades (locked)".into() } else { "LOD Dither Fades".into() },
                value: if quad_sample_fades() { "On (Console Native)".into() } else { "Off".into() },
                restart_required: false,
            },
            MenuRow {
                label: if PROFILE_LOCKED.load(Ordering::Relaxed) { "Present Filter (locked)".into() } else { "Present Filter".into() },
                value: present_filter().label().into(),
                restart_required: false,
            },
        ],
        Tab::Display => {
            let scale = f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed));
            let fps = FPS_LIMIT.load(Ordering::Relaxed);
            let fps_val = match fps {
                u32::MAX => "Title Native".into(),
                0 => "Uncapped".into(),
                f => format!("{f} FPS"),
            };
            let (ow, oh) = OUTPUT_MODES[g.output_idx];
            let console = if g.console_profile == 1 { "series-s" } else { "series-x" };
            let fsr_tag = if UPSCALER.load(Ordering::Relaxed) == 7 { " (FSR>=.67)" } else { "" };
            let lock_tag = if PROFILE_LOCKED.load(Ordering::Relaxed) {
                " (locked)"
            } else {
                ""
            };
            let scale = if RENDER_SCALE_OVERRIDDEN.load(Ordering::Relaxed) {
                format!("{scale:.2}")
            } else {
                "Native".to_owned()
            };
            let dyn_val = if !dynamic_profile_enabled() {
                "Off".to_owned()
            } else {
                format!("Target {} FPS", DYNAMIC_TARGET_FPS.load(Ordering::Relaxed))
            };
            vec![
                MenuRow { label: format!("Render Scale{fsr_tag}{lock_tag}"), value: scale, restart_required: false },
                MenuRow { label: "FPS Limit".into(), value: fps_val, restart_required: false },
                MenuRow { label: "Output Res".into(), value: format!("{ow}x{oh}"), restart_required: true },
                MenuRow { label: "Console Profile".into(), value: console.into(), restart_required: true },
                MenuRow { label: format!("Dynamic Governor{lock_tag}"), value: dyn_val, restart_required: false },
            ]
        }
        Tab::ExternalConfig => match g.ext_schema.as_ref() {
            None => {
                return MenuSnapshot {
                    open,
                    tab: g.tab,
                    selected: 0,
                    scroll: 0,
                    rows: vec![MenuRow { label: "Schema".into(), value: "None loaded".into(), restart_required: false }],
                    status: Some("No external config schema loaded".to_owned()),
                    epoch: UI_EPOCH.load(Ordering::Relaxed),
                    last_input_keyboard: LAST_INPUT_KEYBOARD.load(Ordering::Relaxed),
                };
            }
            Some(schema) => {
                let mut v = Vec::with_capacity(schema.fields.len() + 2);
                if !schema.presets.is_empty() {
                    let pname = schema.presets.get(g.ext_preset_idx).map_or("Custom", |p| p.name.as_str());
                    v.push(MenuRow { label: "Preset".into(), value: pname.into(), restart_required: true });
                }
                for (i, field) in schema.fields.iter().enumerate() {
                    let val = g.ext_values.get(i).cloned().unwrap_or_else(|| field.default.clone());
                    v.push(MenuRow { label: field.label.clone(), value: val, restart_required: field.restart_required });
                }
                let save_val = if g.ext_target_exists { "[Write]" } else { "[Create]" };
                v.push(MenuRow { label: "Save Config".into(), value: save_val.into(), restart_required: true });
                v
            }
        },
    };
    MenuSnapshot {
        open,
        tab: g.tab,
        selected: g.selected,
        scroll: g.scroll,
        rows,
        status: if g.tab == Tab::ExternalConfig { g.status.clone() } else { None },
        epoch: UI_EPOCH.load(Ordering::Relaxed),
        last_input_keyboard: LAST_INPUT_KEYBOARD.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

    const TEST_SCHEMA_TOML: &str = r#"
[schema]
title = "Homebrew Test Workload"
format = "xml_value_attr"
target_rel_path = "config/workload.xml"
root_tag = "Config"
section_tag = "graphics"

[[presets]]
name = "Baseline"
values = { dynamicShadows = false, lodScale = 1.0 }

[[presets]]
name = "High"
values = { dynamicShadows = true, lodScale = 1.5 }

[[fields]]
key = "dynamicShadows"
label = "Dynamic Shadows"
kind = "bool"
default = "false"

[[fields]]
key = "lodScale"
label = "LOD Scale"
kind = "float"
default = "1.0"
min = 0.5
max = 2.0
step = 0.25
precision = 2
"#;

    /// `vrs_mode` (#214): parsed from `overlay.conf`, written back, forced native by a locked profile, and
    /// shown as "Unsupported by GPU" where the device has no variable rate shading.
    #[test]
    fn vrs_mode_round_trips_locks_and_reports_unsupported() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        INIT_DONE.store(true, Ordering::Release);
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        let mut st = OverlayState { initialized: true, ..Default::default() };
        apply_conf_text(&mut st, "vrs_mode = off\n");
        assert_eq!(vrs_mode(), crate::dev::vrs::VrsMode::Off);
        assert!(format_conf(&st).contains("vrs_mode = off\n"));
        apply_conf_text(&mut st, "vrs_mode = bogus\n");
        assert_eq!(vrs_mode(), crate::dev::vrs::VrsMode::Off, "an unknown value changes nothing");
        PROFILE_LOCKED.store(true, Ordering::Relaxed);
        assert_eq!(vrs_mode(), crate::dev::vrs::VrsMode::Native, "a Series profile locks native");
        assert!(vrs_row(true).label.contains("locked"));
        set_vrs_supported(false);
        assert_eq!(vrs_row(false).value, "Unsupported by GPU");
        set_vrs_supported(true);
        assert_eq!(vrs_row(true).value, "Native (Console)");
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        apply_conf_text(&mut st, "vrs_mode = native\n");
        assert_eq!(vrs_mode(), crate::dev::vrs::VrsMode::Native);
        set_vrs_supported(false);
    }

    #[test]
    fn state_machine_nav_clamping_absent_schema_and_external_persistence() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = std::env::temp_dir().join(format!("vkback-overlay-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let conf_path = dir.join("overlay.conf");
        let schema_path = dir.join("workload.overlay.toml");
        let target_path = dir.join("workload.xml");
        std::fs::write(&schema_path, TEST_SCHEMA_TOML).unwrap();

        {
            let mut g = state().lock().unwrap();
            *g = OverlayState {
                initialized: true,
                conf_path_override: Some(conf_path.clone()),
                ..Default::default()
            };
        }
        OPEN.store(false, Ordering::Relaxed);
        UPSCALER.store(7, Ordering::Relaxed); // FSR: scale clamped >= 0.67
        RENDER_SCALE_BITS.store((0.67_f32).to_bits(), Ordering::Relaxed);

        // Toggle open
        nav(NAV_TOGGLE);
        assert!(is_open());

        // Move to Display & Pacing tab, try stepping Render Scale down under FSR=7 -> clamped >= 0.67
        nav(NAV_NEXT_TAB);
        assert_eq!(snapshot().tab, Tab::Display);
        nav(NAV_LEFT);
        let scale = f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed));
        assert!(scale >= 0.666, "FSR scale must stay >= 0.67, got {scale}");

        // Move to Output Res (row 2) and Console Profile (row 3) and persist
        nav(NAV_DOWN);
        nav(NAV_DOWN);
        nav(NAV_RIGHT);
        nav(NAV_DOWN);
        nav(NAV_RIGHT);
        let conf_text = std::fs::read_to_string(&conf_path).unwrap();
        assert!(conf_text.contains("output_resolution = "));
        assert!(conf_text.contains("console_profile = series-s"));

        // Move to Tab 3 (External Config) with NO schema loaded -> clean absent state, zero writes
        nav(NAV_NEXT_TAB);
        let snap = snapshot();
        assert_eq!(snap.tab, Tab::ExternalConfig);
        assert_eq!(snap.rows.len(), 1);
        assert_eq!(snap.rows[0].label, "Schema");
        assert_eq!(snap.rows[0].value, "None loaded");
        assert_eq!(snap.status.as_deref(), Some("No external config schema loaded"));
        nav(NAV_RIGHT);
        assert!(!target_path.exists());

        // Now attach external schema + target path override and verify reload + preset write
        {
            let mut g = state().lock().unwrap();
            g.ext_schema_path_override = Some(schema_path.clone());
            g.ext_target_path_override = Some(target_path.clone());
            g.ext_loaded = false;
        }
        nav(NAV_PREV_TAB);
        nav(NAV_NEXT_TAB);
        let loaded_snap = snapshot();
        assert_eq!(loaded_snap.rows[0].label, "Preset");
        assert_eq!(loaded_snap.rows[1].label, "Dynamic Shadows");
        assert_eq!(loaded_snap.rows[3].label, "Save Config");
        assert!(loaded_snap.status.as_deref().unwrap_or("").contains("absent"));

        nav(NAV_RIGHT); // Preset -> High (writes target XML atomically)
        assert!(target_path.is_file());
        let xml = std::fs::read_to_string(&target_path).unwrap();
        assert!(xml.contains("<dynamicShadows value=\"true\" />"));
        assert!(xml.contains("<lodScale value=\"1.50\" />"));

        // Step field row directly and verify updated value persists
        nav(NAV_DOWN); // Dynamic Shadows (row 1)
        nav(NAV_RIGHT); // true -> false
        let xml_after_field = std::fs::read_to_string(&target_path).unwrap();
        assert!(xml_after_field.contains("<dynamicShadows value=\"false\" />"));

        // Close with Back
        nav(NAV_BACK);
        assert!(!is_open());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_config_scroll_clamps_when_switching_to_smaller_schema() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = std::env::temp_dir().join(format!("vkback-scroll-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let conf_path = dir.join("overlay.conf");
        let large_schema_path = dir.join("large.overlay.toml");
        let small_schema_path = dir.join("small.overlay.toml");

        let mut large_toml = String::from("[schema]\ntitle = \"Large\"\nformat = \"xml_value_attr\"\ntarget_rel_path = \"cfg.xml\"\n");
        for i in 0..16 {
            large_toml.push_str(&format!("[[fields]]\nkey = \"k{i}\"\nkind = \"bool\"\ndefault = false\n"));
        }
        std::fs::write(&large_schema_path, large_toml).unwrap();
        std::fs::write(&small_schema_path, TEST_SCHEMA_TOML).unwrap();

        {
            let mut g = state().lock().unwrap();
            *g = OverlayState {
                initialized: true,
                tab: Tab::ExternalConfig,
                conf_path_override: Some(conf_path),
                ext_schema_path_override: Some(large_schema_path),
                ..Default::default()
            };
        }
        OPEN.store(true, Ordering::Relaxed);
        let s0 = snapshot();
        assert_eq!(s0.rows.len(), 17); // 16 fields + Save Config

        for _ in 0..15 {
            nav(NAV_DOWN);
        }
        let s_scrolled = snapshot();
        assert_eq!(s_scrolled.selected, 15);
        assert!(s_scrolled.scroll > 0);

        {
            let mut g = state().lock().unwrap();
            g.ext_schema_path_override = Some(small_schema_path);
            g.ext_loaded = false;
        }
        let s_small = snapshot();
        assert_eq!(s_small.rows.len(), 4);
        assert_eq!(s_small.selected, 3);
        assert_eq!(s_small.scroll, 0);

        OPEN.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `quad_sample_fades` (#215): on by default, set by `overlay.conf` and written back, toggled by the
    /// F10 Renderer row, and always on in a locked Series S/X profile (that row does not move).
    #[test]
    fn quad_sample_fades_setting_roundtrips_toggles_and_is_locked_by_a_profile() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut st = state().lock().unwrap_or_else(|p| p.into_inner());
            st.initialized = true;
            st.conf_path_override = None;
            INIT_DONE.store(true, Ordering::Release);
        }
        QUAD_SAMPLE_FADES.store(true, Ordering::Relaxed);
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        assert!(quad_sample_fades(), "on by default");
        let mut g = OverlayState { initialized: true, ..Default::default() };
        apply_conf_text(&mut g, "quad_sample_fades = off\n");
        assert!(!quad_sample_fades());
        assert!(format_conf(&g).contains("quad_sample_fades = off"));
        apply_conf_text(&mut g, "quad_sample_fades = on\n");
        assert!(quad_sample_fades());
        assert!(format_conf(&g).contains("quad_sample_fades = on"));
        apply_conf_text(&mut g, "quad_sample_fades = maybe\n");
        assert!(quad_sample_fades(), "an unknown value leaves it");

        // The F10 Renderer row (the last one) toggles it live.
        g.tab = Tab::Renderer;
        g.selected = 8;
        adjust_row(&mut g, 1, false);
        assert!(!quad_sample_fades());
        adjust_row(&mut g, 1, false);
        assert!(quad_sample_fades());

        // A locked Series S/X profile keeps it on and the row does not move.
        PROFILE_LOCKED.store(true, Ordering::Relaxed);
        adjust_row(&mut g, 1, false);
        assert!(QUAD_SAMPLE_FADES.load(Ordering::Relaxed), "the locked row did not move");
        QUAD_SAMPLE_FADES.store(false, Ordering::Relaxed);
        assert!(quad_sample_fades(), "a locked profile is console native whatever the setting");
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        QUAD_SAMPLE_FADES.store(true, Ordering::Relaxed);
    }

    /// `present_filter` (#216): parsed from `overlay.conf` and written back, cycled by the F10
    /// Renderer row (every row reachable), and locked to `scale` by a Series S/X profile.
    /// #217: the HDR keys survive an `overlay.conf` round trip verbatim (an F10 save keeps them) and
    /// are what `hdr::Settings` falls back to without `BOXON_HDR*`.
    #[test]
    fn hdr_keys_round_trip_through_overlay_conf() {
        let mut st = OverlayState::default();
        assert_eq!(st.hdr, [None, None]);
        assert!(
            !format_conf(&st).contains("hdr_"),
            "absent keys are not invented"
        );
        apply_conf_text(
            &mut st,
            "hdr_mode = hdr10\nhdr_peak_nits = 1400\n",
        );
        let text = format_conf(&st);
        assert!(
            text.contains("hdr_mode = hdr10\nhdr_peak_nits = 1400\n"),
            "{text}"
        );
        let [m, p] = st.hdr.clone();
        let parsed = crate::hdr::Settings::parse(m.as_deref(), p.as_deref());
        assert_eq!(
            (parsed.mode, parsed.peak_nits),
            (crate::hdr::Mode::Hdr10, 1400.0)
        );
        // Migration: a config from before the paper-white control was removed still loads; the
        // retired key is ignored and not written back.
        let mut old = OverlayState::default();
        apply_conf_text(
            &mut old,
            "hdr_mode = hdr10\nhdr_peak_nits = 1400\nhdr_paper_white_nits = 250\n",
        );
        let text = format_conf(&old);
        assert!(
            text.contains("hdr_mode = hdr10\nhdr_peak_nits = 1400\n")
                && !text.contains("paper_white"),
            "{text}"
        );
        assert_eq!(old.hdr, st.hdr);
    }

    #[test]
    fn present_filter_roundtrips_cycles_and_is_locked_by_a_profile() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut st = state().lock().unwrap_or_else(|p| p.into_inner());
            st.initialized = true;
            st.conf_path_override = None;
            st.tab = Tab::Renderer;
            INIT_DONE.store(true, Ordering::Release);
        }
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        PRESENT_FILTER.store(0, Ordering::Relaxed);
        assert_eq!(present_filter(), PresentFilter::Scale, "scale by default");
        let mut g = OverlayState { initialized: true, ..Default::default() };
        apply_conf_text(&mut g, "present_filter = blit\n");
        assert_eq!(present_filter(), PresentFilter::Blit);
        assert!(format_conf(&g).contains("present_filter = blit\n"));
        apply_conf_text(&mut g, "present_filter = nonsense\n");
        assert_eq!(present_filter(), PresentFilter::Blit, "an unknown value leaves it");
        apply_conf_text(&mut g, "present_filter = scale\n");
        assert!(format_conf(&g).contains("present_filter = scale\n"));

        // Every Renderer row is reachable and the last one is the filter.
        assert_eq!(snapshot().rows.len(), RENDERER_ROWS);
        assert_eq!(row_count(&g), RENDERER_ROWS);
        assert!(snapshot().rows[9].label.starts_with("Present Filter"));
        assert!(snapshot().rows[3].label.starts_with("RCAS Sharpen"));
        g.tab = Tab::Renderer;
        g.selected = 9;
        adjust_row(&mut g, 1, false);
        assert_eq!(present_filter(), PresentFilter::Blit);
        adjust_row(&mut g, -1, false);
        assert_eq!(present_filter(), PresentFilter::Scale);

        // A locked profile: the row does not move and the effective filter is `scale`.
        PRESENT_FILTER.store(1, Ordering::Relaxed);
        PROFILE_LOCKED.store(true, Ordering::Relaxed);
        assert_eq!(present_filter(), PresentFilter::Scale, "a Series profile is console native");
        adjust_row(&mut g, 1, false);
        assert_eq!(PRESENT_FILTER.load(Ordering::Relaxed), 1, "the locked row did not move");
        assert!(snapshot().rows[9].label.contains("locked"));
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        PRESENT_FILTER.store(0, Ordering::Relaxed);
    }

    #[test]
    fn mip_drop_defaults_zero_cycles_and_roundtrips() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        {
            let mut st = state().lock().unwrap_or_else(|p| p.into_inner());
            st.initialized = true;
            st.conf_path_override = None;
            INIT_DONE.store(true, Ordering::Release);
        }
        MIP_DROP.store(0, Ordering::Relaxed);
        MAX_TEX_DIM.store(0, Ordering::Relaxed);
        REFRESH_MB.store(64, Ordering::Relaxed);
        SHADOW_SCALE_PCT.store(100, Ordering::Relaxed);
        STREAMING_BUDGET_MB.store(0, Ordering::Relaxed);
        RT_ENABLED.store(true, Ordering::Relaxed);
        assert_eq!(mip_drop(), 0);
        assert_eq!(max_tex_dim(), 0);
        assert_eq!(shadow_scale_pct(), 100);
        assert_eq!(streaming_budget_mb(), 0);
        assert!(rt_enabled());
        assert_eq!(FPS_CHOICES, [30, 40, 45, 48, 60, 90, 120, 0, u32::MAX]);

        let mut g = OverlayState { initialized: true, ..Default::default() };
        apply_conf_text(
            &mut g,
            "mip_drop = 2\nmax_tex_dim = 512\nfps_limit = 48\nshadow_scale = quarter\nstreaming_budget_mb = 1024\nrt_enabled = false\n",
        );
        assert_eq!(mip_drop(), 2);
        assert_eq!(max_tex_dim(), 512);
        assert_eq!(fps_limit(), 48);
        assert_eq!(shadow_scale_pct(), 25);
        assert_eq!(streaming_budget_mb(), 1024);
        assert!(!rt_enabled());
        let text = format_conf(&g);
        assert!(text.contains("mip_drop = 2"));
        assert!(text.contains("max_tex_dim = 512"));
        assert!(text.contains("fps_limit = 48"));
        assert!(text.contains("shadow_scale = quarter"));
        assert!(text.contains("streaming_budget_mb = 1024"));
        assert!(text.contains("rt_enabled = false"));

        // `auto` (any case) and `0` both mean auto; numbers clamp; junk leaves the key unchanged (#272).
        apply_conf_text(&mut g, "streaming_budget_mb = AUTO\n");
        assert_eq!(streaming_budget_mb(), 0);
        apply_conf_text(&mut g, "streaming_budget_mb = 2048\n");
        assert_eq!(streaming_budget_mb(), 2048);
        apply_conf_text(&mut g, "streaming_budget_mb = bogus\n");
        assert_eq!(streaming_budget_mb(), 2048);
        apply_conf_text(&mut g, "streaming_budget_mb = 0\n");
        assert_eq!(streaming_budget_mb(), 0);
        apply_conf_text(&mut g, "streaming_budget_mb = 99999\n");
        assert_eq!(streaming_budget_mb(), 16384);
        apply_conf_text(&mut g, "streaming_budget_mb = 1024\n");

        apply_low_vram_preset();
        assert_eq!(mip_drop(), 1);
        assert_eq!(refresh_mb(), 32);
        assert_eq!(streaming_budget_mb(), 1024);
        assert_eq!(shadow_scale_pct(), 50);
        assert!(!rt_enabled());
        assert!((f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed)) - 0.75).abs() < 0.001);

        MIP_DROP.store(0, Ordering::Relaxed);
        MAX_TEX_DIM.store(0, Ordering::Relaxed);
        REFRESH_MB.store(64, Ordering::Relaxed);
        SHADOW_SCALE_PCT.store(100, Ordering::Relaxed);
        STREAMING_BUDGET_MB.store(0, Ordering::Relaxed);
        RT_ENABLED.store(true, Ordering::Relaxed);
        RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
        FPS_LIMIT.store(u32::MAX, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
    }

    #[test]
    fn dynamic_profile_defaults_off_locks_under_series_profile_and_preserves_baselines_211() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        INIT_DONE.store(true, Ordering::Release);
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        DYNAMIC_PROFILE.store(false, Ordering::Relaxed);
        DYNAMIC_TARGET_FPS.store(60, Ordering::Relaxed);
        DYNAMIC_MIN_SCALE_BITS.store(crate::governor::SCALE_FLOOR.to_bits(), Ordering::Relaxed);
        DYNAMIC_MAX_SCALE_BITS.store(1.0_f32.to_bits(), Ordering::Relaxed);
        SCALE_HOOK_AVAILABLE.store(false, Ordering::Relaxed);
        SHARPEN_TENTHS.store(2, Ordering::Relaxed);
        REFRESH_MB.store(64, Ordering::Relaxed);
        MIP_DROP.store(0, Ordering::Relaxed);
        RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
        clear_governor_decision();

        // Off by default.
        assert!(!dynamic_profile_enabled());
        assert_eq!(governor_hud_summary(), None);

        // Round-trip overlay.conf keys.
        let mut g = OverlayState { initialized: true, ..Default::default() };
        apply_conf_text(
            &mut g,
            "dynamic_profile = on\ndynamic_target_fps = 45\ndynamic_min_scale = 0.70\ndynamic_max_scale = 0.95\n",
        );
        assert!(dynamic_profile_enabled());
        let cfg = governor_config();
        assert_eq!(cfg.target_fps, 45);
        assert!((cfg.min_scale - 0.70).abs() < 1e-4);
        assert!((cfg.max_scale - 0.95).abs() < 1e-4);
        assert!(!cfg.scale_hook);
        set_scale_hook_available(true);
        assert!(governor_config().scale_hook);

        // Active governor decision drives live getters without clobbering saved baselines.
        let dec = crate::governor::GovernorDecision {
            scale: Some(0.80),
            sharpen: 0.4,
            refresh_mb: 32,
            mip_drop: 1,
            bound: crate::governor::Bound::Gpu,
            scale_step: Some((0.85, 0.80)),
            refresh_step: None,
            mip_drop_step: None,
            fast_ms: Some(25.0),
            slow_ms: Some(24.0),
        };
        apply_governor_decision(&dec);
        assert!((sharpen() - 0.4).abs() < 1e-4);
        assert_eq!(refresh_mb(), 32);
        assert_eq!(mip_drop(), 1);
        assert_eq!(live_pe_outputs().0, u64::from(0.80_f32.to_bits()));
        assert!(governor_hud_summary().unwrap().contains("DRS 0.80x (45t)"));

        let saved = format_conf(&g);
        assert!(saved.contains("sharpen = 0.2\n"));
        assert!(saved.contains("refresh_mb = 64\n"));
        assert!(!saved.contains("mip_drop = 1"));
        assert!(saved.contains("dynamic_profile = on\n"));
        assert!(saved.contains("dynamic_target_fps = 45\n"));

        // Locked Series S/X profile force-disables the governor and its outputs (Rule 8 & Rule 10).
        PROFILE_LOCKED.store(true, Ordering::Relaxed);
        assert!(!dynamic_profile_enabled());
        assert!((sharpen() - 0.2).abs() < 1e-4);
        assert_eq!(refresh_mb(), 64);
        assert_eq!(mip_drop(), 0);
        assert_eq!(live_pe_outputs().0, 0);
        assert_eq!(governor_hud_summary(), None);

        // Clearing the governor restores baselines immediately under Custom mode too.
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        clear_governor_decision();
        assert!((sharpen() - 0.2).abs() < 1e-4);
        assert_eq!(refresh_mb(), 64);
        assert_eq!(mip_drop(), 0);
        assert_eq!(live_pe_outputs().0, 0);

        // F10 Display tab row 4 cycles Off -> 30 -> 45 -> 60 -> Off.
        DYNAMIC_PROFILE.store(false, Ordering::Relaxed);
        {
            let mut st = state().lock().unwrap();
            *st = OverlayState { initialized: true, tab: Tab::Display, selected: 4, ..Default::default() };
        }
        OPEN.store(true, Ordering::Relaxed);
        nav(NAV_RIGHT);
        assert!(dynamic_profile_enabled() && DYNAMIC_TARGET_FPS.load(Ordering::Relaxed) == 30);
        nav(NAV_RIGHT);
        assert!(dynamic_profile_enabled() && DYNAMIC_TARGET_FPS.load(Ordering::Relaxed) == 45);
        nav(NAV_RIGHT);
        assert!(dynamic_profile_enabled() && DYNAMIC_TARGET_FPS.load(Ordering::Relaxed) == 60);
        nav(NAV_RIGHT);
        assert!(!dynamic_profile_enabled());

        // Restore defaults for other tests.
        OPEN.store(false, Ordering::Relaxed);
        DYNAMIC_PROFILE.store(false, Ordering::Relaxed);
        DYNAMIC_TARGET_FPS.store(60, Ordering::Relaxed);
        DYNAMIC_MIN_SCALE_BITS.store(crate::governor::SCALE_FLOOR.to_bits(), Ordering::Relaxed);
        DYNAMIC_MAX_SCALE_BITS.store(1.0_f32.to_bits(), Ordering::Relaxed);
        SCALE_HOOK_AVAILABLE.store(false, Ordering::Relaxed);
        SHARPEN_TENTHS.store(0, Ordering::Relaxed);
        REFRESH_MB.store(64, Ordering::Relaxed);
        MIP_DROP.store(0, Ordering::Relaxed);
        clear_governor_decision();
    }

    #[test]
    fn toggle_opens_builtin_menu_when_ext_overlay_inactive_396() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!crate::present::ext_overlay::is_active());
        OPEN.store(false, Ordering::Relaxed);
        {
            let mut st = state().lock().unwrap();
            *st = OverlayState { initialized: true, ..Default::default() };
        }
        nav(NAV_TOGGLE);
        assert!(is_open(), "NAV_TOGGLE must open built-in F10 menu when ext_overlay is inactive");
        nav(NAV_BACK);
        assert!(!is_open(), "NAV_BACK must close built-in F10 menu when ext_overlay is inactive");
    }

    #[test]
    fn reload_from_disk_updates_fps_limit_and_render_scale_393() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "vkback-cfg-reload-393-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let conf_path = dir.join("overlay.conf");
        std::fs::write(&conf_path, "fps_limit = 60\nrender_scale = 0.85\nprofile_mode = custom\n").unwrap();

        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            *st = OverlayState {
                initialized: true,
                conf_path_override: Some(conf_path.clone()),
                ..Default::default()
            };
        }
        FPS_LIMIT.store(u32::MAX, Ordering::Relaxed);
        FPS_NATIVE_EXPLICIT.store(false, Ordering::Relaxed);
        RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
        PROFILE_LOCKED.store(false, Ordering::Relaxed);

        assert!(reload_from_disk());
        assert_eq!(fps_limit(), 60);
        assert!(RENDER_SCALE_OVERRIDDEN.load(Ordering::Relaxed));
        assert!((f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed)) - 0.85).abs() < 1e-4);

        // Update overlay.conf mid-session and reload again -> new values take effect immediately.
        std::fs::write(&conf_path, "fps_limit = 45\nrender_scale = 0.70\nprofile_mode = custom\n").unwrap();
        assert!(reload_from_disk());
        assert_eq!(fps_limit(), 45);
        assert!((f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed)) - 0.70).abs() < 1e-4);

        // Uncapped ("uncapped" -> 0) and native ("native" -> u32::MAX in PE outputs, 0 in pacer).
        std::fs::write(&conf_path, "fps_limit = uncapped\n").unwrap();
        assert!(reload_from_disk());
        assert_eq!(fps_limit(), 0);
        assert_eq!(live_pe_outputs().1, 0);

        std::fs::write(&conf_path, "fps_limit = native\n").unwrap();
        assert!(reload_from_disk());
        assert_eq!(fps_limit(), 0);
        assert_eq!(live_pe_outputs().1, u64::from(u32::MAX));

        // Restore clean test state.
        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.conf_path_override = None;
        }
        RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn whiskey_profile_mode_preserves_non_1_to_1_knobs_457() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "vkback-cfg-whiskey-457-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let conf_path = dir.join("overlay.conf");
        std::fs::write(
            &conf_path,
            "console_profile = series-s\n\
             profile_mode = whiskey\n\
             output_resolution = 1920x1080\n\
             render_scale = 0.50\n\
             fps_limit = uncapped\n\
             present_mode = immediate\n\
             present_filter = blit\n\
             rt_enabled = false\n\
             shadow_scale = half\n\
             mip_drop = 1\n\
             quad_sample_fades = off\n\
             vrs_mode = native\n",
        )
        .unwrap();

        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            *st = OverlayState {
                initialized: true,
                conf_path_override: Some(conf_path.clone()),
                ..Default::default()
            };
        }
        INIT_DONE.store(true, Ordering::Release);
        // Start from locked state to prove `profile_mode = whiskey` unlocks 1:1 overrides.
        PROFILE_LOCKED.store(true, Ordering::Relaxed);
        PROFILE_WHISKEY.store(false, Ordering::Relaxed);

        assert!(reload_from_disk());
        assert!(!PROFILE_LOCKED.load(Ordering::Relaxed), "whiskey must not enable 1:1 PROFILE_LOCKED");
        assert!(PROFILE_WHISKEY.load(Ordering::Relaxed));
        assert!(!rt_enabled(), "whiskey must preserve rt_enabled = false");
        assert_eq!(shadow_scale_pct(), 50, "whiskey must preserve shadow_scale = half");
        assert_eq!(mip_drop(), 1, "whiskey must preserve mip_drop = 1");
        assert!(!quad_sample_fades(), "whiskey must preserve quad_sample_fades = off");
        assert_eq!(present_filter(), PresentFilter::Blit, "whiskey must preserve present_filter = blit");
        assert_eq!(present_mode(), PresentModeChoice::Immediate);
        assert_eq!(vrs_mode(), crate::dev::vrs::VrsMode::Native);
        assert_eq!(fps_limit(), 0);
        assert!((f32::from_bits(RENDER_SCALE_BITS.load(Ordering::Relaxed)) - 0.50).abs() < 1e-4);

        let formatted = {
            let st = state().lock().unwrap_or_else(|e| e.into_inner());
            format_conf(&st)
        };
        assert!(formatted.contains("profile_mode = whiskey\n"), "{formatted}");
        assert!(formatted.contains("console_profile = series-s\n"), "{formatted}");

        // #466: Host-only F10 rows (mini-HUD) keep `whiskey`, while mutating a Whiskey-controlled
        // renderer/display row or applying low-VRAM preset clears `PROFILE_WHISKEY` -> `custom`.
        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.tab = Tab::Renderer;
            st.selected = 5; // mini_hud (host-only)
            adjust_row(&mut st, 1, false);
            assert!(PROFILE_WHISKEY.load(Ordering::Relaxed));
            st.selected = 6; // mip_drop (Whiskey-controlled)
            adjust_row(&mut st, 1, false);
            assert!(!PROFILE_WHISKEY.load(Ordering::Relaxed));
            let after_mut = format_conf(&st);
            assert!(after_mut.contains("profile_mode = custom\n"), "{after_mut}");
        }
        PROFILE_WHISKEY.store(true, Ordering::Relaxed);
        apply_low_vram_preset();
        assert!(
            !PROFILE_WHISKEY.load(Ordering::Relaxed),
            "apply_low_vram_preset must clear PROFILE_WHISKEY"
        );

        // Restore clean test state.
        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.conf_path_override = None;
        }
        PROFILE_LOCKED.store(false, Ordering::Relaxed);
        PROFILE_WHISKEY.store(false, Ordering::Relaxed);
        RT_ENABLED.store(true, Ordering::Relaxed);
        SHADOW_SCALE_PCT.store(100, Ordering::Relaxed);
        MIP_DROP.store(0, Ordering::Relaxed);
        QUAD_SAMPLE_FADES.store(true, Ordering::Relaxed);
        PRESENT_FILTER.store(PresentFilter::Scale as u8, Ordering::Relaxed);
        RENDER_SCALE_OVERRIDDEN.store(false, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_from_disk_sets_swapchain_dirty_and_bumps_sampler_epoch_on_change_539() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "vkback-cfg-reload-539-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let conf_path = dir.join("overlay.conf");
        std::fs::write(
            &conf_path,
            "present_mode = mailbox\naniso = off\nmip_lod_bias = 0.00\n",
        )
        .unwrap();

        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            *st = OverlayState {
                initialized: true,
                conf_path_override: Some(conf_path.clone()),
                ..Default::default()
            };
        }
        INIT_DONE.store(true, Ordering::Release);
        PRESENT_MODE.store(PresentModeChoice::Mailbox as u8, Ordering::Relaxed);
        ANISO.store(0, Ordering::Relaxed);
        MIP_BIAS_STEPS.store(0, Ordering::Relaxed);
        let _ = take_swapchain_dirty();
        let base_epoch = sampler_epoch();

        // 1. Unchanged reload must not spuriously dirty swapchain or bump sampler epoch.
        assert!(reload_from_disk());
        assert!(!take_swapchain_dirty());
        assert_eq!(sampler_epoch(), base_epoch);

        // 2. Changing present_mode marks SWAPCHAIN_DIRTY without bumping SAMPLER_EPOCH.
        std::fs::write(
            &conf_path,
            "present_mode = immediate\naniso = off\nmip_lod_bias = 0.00\n",
        )
        .unwrap();
        assert!(reload_from_disk());
        assert_eq!(present_mode(), PresentModeChoice::Immediate);
        assert!(take_swapchain_dirty());
        assert_eq!(sampler_epoch(), base_epoch);

        // 3. Changing aniso bumps SAMPLER_EPOCH without dirtying SWAPCHAIN_DIRTY.
        std::fs::write(
            &conf_path,
            "present_mode = immediate\naniso = 16x\nmip_lod_bias = 0.00\n",
        )
        .unwrap();
        assert!(reload_from_disk());
        assert_eq!(aniso_override(), 16);
        assert!(!take_swapchain_dirty());
        assert_eq!(sampler_epoch(), base_epoch + 1);

        // 4. Changing mip_lod_bias bumps SAMPLER_EPOCH without dirtying SWAPCHAIN_DIRTY.
        std::fs::write(
            &conf_path,
            "present_mode = immediate\naniso = 16x\nmip_lod_bias = -0.50\n",
        )
        .unwrap();
        assert!(reload_from_disk());
        assert!((mip_lod_bias() - (-0.50)).abs() < 1e-4);
        assert!(!take_swapchain_dirty());
        assert_eq!(sampler_epoch(), base_epoch + 2);

        // Restore clean test state.
        {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            st.conf_path_override = None;
        }
        PRESENT_MODE.store(PresentModeChoice::Immediate as u8, Ordering::Relaxed);
        ANISO.store(0, Ordering::Relaxed);
        MIP_BIAS_STEPS.store(0, Ordering::Relaxed);
        let _ = take_swapchain_dirty();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

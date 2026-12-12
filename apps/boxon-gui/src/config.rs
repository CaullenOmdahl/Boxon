//! Global launcher settings and per-title override inheritance.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Default runtime configuration shared across all discovered titles.
///
/// Vulkan is the sole graphics backend; legacy `backend = "..."` keys in saved TOML
/// files are accepted for backward compatibility and normalized to `"vulkan"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalConfig {
    pub library_root: String,
    pub runtime_path: String,
    pub wine_path: String,
    #[serde(
        default = "default_vulkan_backend",
        deserialize_with = "deserialize_vulkan_backend"
    )]
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    #[serde(default)]
    pub fps_title_native: bool,
    pub cache_dir: String,
    pub data_dir: String,
    pub dark_theme: bool,
    pub setup_completed: bool,
    pub developer_mode: bool,
    pub extra_args: Vec<String>,
    pub mini_hud: String,
    pub shader_overlay: bool,
    pub present_mode: String,
    pub output_resolution: String,
    pub aniso: String,
    pub sharpen: f32,
    pub refresh_mb: u32,
    pub diagnostic_log: bool,
    pub use_gamescope: bool,
    pub window_mode: String,
    pub launch_mode: String,
    #[serde(deserialize_with = "deserialize_upscaler")]
    pub upscaler: String,
    pub render_scale_auto: bool,
    pub mip_drop: u8,
    pub streaming_budget_mb: u32,
    pub shadow_scale: String,
    pub rt_enabled: bool,
    /// Variable Rate Shading (#214): `native` (the title's own rates) or `off` (forced 1x1). Series profiles lock `native`.
    pub vrs_mode: String,
    /// `LOD Dither Fades (Quad Mask)`: the title's 2x2 quad sample masks (`OMSetSampleMaskX`, #215)
    /// apply. On is the console's behaviour and what the locked Series S/X profiles require;
    /// Custom may turn it off. Written to `overlay.conf` and `VKB_QUAD_SAMPLE_FADES`.
    pub quad_sample_fades: bool,
    /// Present scaling filter (#216): `scale` (linear-light area / Catmull-Rom, the console-authentic
    /// default the Series S/X profiles lock) or `blit` (bilinear). Written to `overlay.conf`
    /// `present_filter`, read by vkback at every present (also settable live from F10, Renderer).
    pub present_filter: String,
    /// Dynamic range (#217): `auto` (HDR10 when the display offers it: what Series S / X lock),
    /// `hdr10` (HDR10 (ST.2084 PQ) whenever the display offers it, refused otherwise) or `sdr` (Force
    /// SDR; PortWatch). Exported as `BOXON_HDR` and written to `overlay.conf` `hdr_mode`.
    pub hdr_mode: String,
    /// HDR peak brightness in nits (400..=2000, step 100; #217): what the title is told as its
    /// tone-map peak and the HDR10 mastering metadata. `BOXON_HDR_NITS`, `overlay.conf`
    /// `hdr_peak_nits`. Series profiles lock 1000.
    pub hdr_peak_nits: u32,
    /// HDR paper white in nits (80..=400; #217): where SDR content and the UI plane land in HDR10.
    /// `BOXON_HDR_PAPER_WHITE`, `overlay.conf` `hdr_paper_white_nits`. Series profiles lock 203.
    pub hdr_paper_white_nits: u32,
}

/// HDR10 defaults (#217): the Series profiles' values, matching vkback `hdr.rs`.
pub const HDR_PEAK_NITS_DEFAULT: u32 = 1000;
pub const HDR_PAPER_WHITE_DEFAULT: u32 = 203;

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            library_root: String::new(),
            runtime_path: String::new(),
            wine_path: String::new(),
            backend: "vulkan".to_owned(),
            console_profile: "series-x".to_owned(),
            gpu_selector: String::new(),
            render_scale: 1.0,
            fps_limit: 60,
            fps_title_native: false,
            cache_dir: String::new(),
            data_dir: String::new(),
            dark_theme: true,
            setup_completed: false,
            developer_mode: false,
            extra_args: Vec::new(),
            mini_hud: "off".to_owned(),
            shader_overlay: true,
            present_mode: "immediate".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            aniso: "off".to_owned(),
            sharpen: 0.0,
            refresh_mb: 64,
            diagnostic_log: false,
            use_gamescope: false,
            window_mode: "borderless".to_owned(),
            launch_mode: "normal".to_owned(),
            upscaler: "auto".to_owned(),
            render_scale_auto: true,
            mip_drop: 0,
            streaming_budget_mb: 0,
            shadow_scale: "native".to_owned(),
            rt_enabled: true,
            vrs_mode: "native".to_owned(),
            quad_sample_fades: true,
            present_filter: "scale".to_owned(),
            hdr_mode: "auto".to_owned(),
            hdr_peak_nits: HDR_PEAK_NITS_DEFAULT,
            hdr_paper_white_nits: HDR_PAPER_WHITE_DEFAULT,
        }
    }
}

impl GlobalConfig {
    /// The locked console profile this configuration represents, or `None` for Custom.
    ///
    /// A locked profile is the console's base hardware spec and nothing else: its
    /// native internal render scale and external output mode, native frame pacing,
    /// no present sharpening or forced anisotropy, and native mips/shadows. Any
    /// tuning knob moved from those values means the user is in Custom.
    pub fn locked_profile(&self) -> Option<&'static str> {
        locked_profile(
            &self.console_profile,
            self.rt_enabled,
            self.render_scale_auto,
            self.render_scale,
            self.fps_title_native,
            &self.present_mode,
            &self.shadow_scale,
            self.mip_drop,
            self.streaming_budget_mb,
            self.sharpen,
            &self.aniso,
            &self.upscaler,
            &self.output_resolution,
            &self.vrs_mode,
            self.quad_sample_fades,
            &self.present_filter,
            HdrChoice::of(
                &self.hdr_mode,
                self.hdr_peak_nits,
                self.hdr_paper_white_nits,
            ),
        )
    }
}

/// Optional per-title overrides layered over [`GlobalConfig`].
///
/// Legacy `backend = "..."` keys in saved override TOML files are accepted on read and
/// ignored so Vulkan remains the sole backend.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TitleOverrideConfig {
    #[serde(default, deserialize_with = "deserialize_ignored_backend", skip_serializing)]
    pub backend: Option<String>,
    pub console_profile: Option<String>,
    pub render_scale: Option<f32>,
    pub fps_limit: Option<u32>,
    #[serde(default)]
    pub fps_title_native: Option<bool>,
    pub cache_dir: Option<String>,
    pub data_dir: Option<String>,
    pub extra_args: Option<Vec<String>>,
}

/// Resolved launch configuration computed from global defaults and per-title overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveConfig {
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub fps_title_native: bool,
    pub cache_dir: String,
    pub data_dir: String,
    pub extra_args: Vec<String>,
    pub mini_hud: String,
    pub shader_overlay: bool,
    pub present_mode: String,
    pub output_resolution: String,
    pub diagnostic_log: bool,
    pub use_gamescope: bool,
    pub window_mode: String,
    pub launch_mode: String,
    pub upscaler: String,
    pub render_scale_auto: bool,
    /// Global-only (no per-title override): present sharpening and anisotropy.
    pub sharpen: f32,
    pub aniso: String,
    pub mip_drop: u8,
    pub streaming_budget_mb: u32,
    pub shadow_scale: String,
    pub rt_enabled: bool,
    pub vrs_mode: String,
    /// Global-only (no per-title override): the 2x2 quad sample fades (#215).
    pub quad_sample_fades: bool,
    /// Global-only (no per-title override): the present scaling filter (#216).
    pub present_filter: String,
    /// Global-only (no per-title override): dynamic range, peak and paper white (#217), normalized.
    pub hdr_mode: String,
    pub hdr_peak_nits: u32,
    pub hdr_paper_white_nits: u32,
    pub monitor_size: Option<(u32, u32)>,
}

impl EffectiveConfig {
    /// Resolves effective runtime settings, letting non-empty per-title overrides win over global values.
    ///
    /// Always normalizes `backend` to `"vulkan"`.
    pub fn resolve(global: &GlobalConfig, per_title: Option<&TitleOverrideConfig>) -> Self {
        let ov = per_title.cloned().unwrap_or_default();
        let render_scale_auto = if ov.render_scale.is_some() {
            false
        } else {
            global.render_scale_auto
        };
        let fps_title_native = if ov.fps_limit.is_some() {
            ov.fps_title_native.unwrap_or(false)
        } else {
            ov.fps_title_native.unwrap_or(global.fps_title_native)
        };
        Self {
            backend: default_vulkan_backend(),
            console_profile: ov
                .console_profile
                .unwrap_or_else(|| global.console_profile.clone()),
            gpu_selector: global.gpu_selector.clone(),
            render_scale: ov.render_scale.unwrap_or(global.render_scale).clamp(0.5, 1.0),
            fps_limit: ov.fps_limit.unwrap_or(global.fps_limit),
            fps_title_native,
            cache_dir: ov.cache_dir.unwrap_or_else(|| global.cache_dir.clone()),
            data_dir: ov.data_dir.unwrap_or_else(|| global.data_dir.clone()),
            extra_args: ov.extra_args.unwrap_or_else(|| global.extra_args.clone()),
            mini_hud: global.mini_hud.clone(),
            shader_overlay: global.shader_overlay,
            present_mode: global.present_mode.clone(),
            output_resolution: global.output_resolution.clone(),
            diagnostic_log: global.diagnostic_log,
            use_gamescope: global.use_gamescope,
            window_mode: global.window_mode.clone(),
            launch_mode: global.launch_mode.clone(),
            upscaler: normalize_upscaler(&global.upscaler),
            render_scale_auto,
            sharpen: global.sharpen,
            aniso: global.aniso.clone(),
            mip_drop: global.mip_drop.min(2),
            streaming_budget_mb: global.streaming_budget_mb.min(16384),
            shadow_scale: global.shadow_scale.clone(),
            rt_enabled: global.rt_enabled,
            vrs_mode: normalize_vrs_mode(&global.vrs_mode).to_owned(),
            quad_sample_fades: global.quad_sample_fades,
            present_filter: normalize_present_filter(&global.present_filter).to_owned(),
            hdr_mode: normalize_hdr_mode(&global.hdr_mode).to_owned(),
            hdr_peak_nits: normalize_hdr_peak_nits(global.hdr_peak_nits),
            hdr_paper_white_nits: normalize_hdr_paper_white(global.hdr_paper_white_nits),
            monitor_size: None,
        }
    }
}

impl EffectiveConfig {
    /// The locked console profile this configuration represents, or `None` for Custom.
    pub fn locked_profile(&self) -> Option<&'static str> {
        locked_profile(
            &self.console_profile,
            self.rt_enabled,
            self.render_scale_auto,
            self.render_scale,
            self.fps_title_native,
            &self.present_mode,
            &self.shadow_scale,
            self.mip_drop,
            self.streaming_budget_mb,
            self.sharpen,
            &self.aniso,
            &self.upscaler,
            &self.output_resolution,
            &self.vrs_mode,
            self.quad_sample_fades,
            &self.present_filter,
            HdrChoice::of(
                &self.hdr_mode,
                self.hdr_peak_nits,
                self.hdr_paper_white_nits,
            ),
        )
    }
}

/// Applies non-persistent per-launch overrides (Diagnostic / PortWatch modes) before writing `overlay.conf`.
pub fn effective_overlay_config(global: &GlobalConfig, eff: &EffectiveConfig) -> GlobalConfig {
    let mut out = global.clone();
    out.backend = default_vulkan_backend();
    if eff.launch_mode.eq_ignore_ascii_case("diagnostic") {
        out.mini_hud = "detailed".to_owned();
    } else if eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_on")
        || eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_off")
    {
        out.console_profile = "series-x".to_owned();
        out.output_resolution = "3840x2160".to_owned();
        out.render_scale = 0.67;
        out.sharpen = 0.0;
        out.aniso = "off".to_owned();
        out.mip_drop = 0;
        out.streaming_budget_mb = 0;
        out.shadow_scale = "native".to_owned();
        out.rt_enabled = eff.launch_mode.eq_ignore_ascii_case("portwatch_rt_on");
        // PortWatch measures the console's own shading (#214): VRS stays native.
        out.vrs_mode = "native".to_owned();
        // ... and the console's own present scaling (#216).
        out.present_filter = "scale".to_owned();
        // INVARIANT (#217): PortWatch captures stay deterministic 8-bit sRGB on every host.
        out.hdr_mode = "sdr".to_owned();
        // INVARIANT (#218): PortWatch benchmark runs execute uncapped (`fps_limit = 0`) so guest
        // frame-token waits never throttle benchmark throughput.
        out.fps_limit = 0;
        out.fps_title_native = false;
        if out.mini_hud.trim().is_empty() || out.mini_hud.eq_ignore_ascii_case("off") {
            out.mini_hud = "compact".to_owned();
        }
    }
    out
}

/// Returns the canonical dynamic-range mode (`auto`, `hdr10`, `sdr`); unknown values become `auto`
/// (vkback `hdr::Mode::parse` reads the same words).
pub fn normalize_hdr_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hdr10" | "hdr" | "pq" => "hdr10",
        "sdr" | "off" => "sdr",
        _ => "auto",
    }
}

/// HDR peak nits on the GUI's grid: 400..=2000 in steps of 100.
pub fn normalize_hdr_peak_nits(v: u32) -> u32 {
    (v.clamp(400, 2000) + 50) / 100 * 100
}

/// HDR paper white nits: 80..=400.
pub fn normalize_hdr_paper_white(v: u32) -> u32 {
    v.clamp(80, 400)
}

/// The HDR settings a locked profile checks (#217).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdrChoice<'a> {
    pub mode: &'a str,
    pub peak_nits: u32,
    pub paper_white_nits: u32,
}

impl<'a> HdrChoice<'a> {
    pub fn of(mode: &'a str, peak_nits: u32, paper_white_nits: u32) -> Self {
        HdrChoice {
            mode,
            peak_nits,
            paper_white_nits,
        }
    }

    /// The Series S / X values: `auto` at 1000 nits peak, 203 nits paper white (#217).
    fn native(self) -> bool {
        normalize_hdr_mode(self.mode) == "auto"
            && normalize_hdr_peak_nits(self.peak_nits) == HDR_PEAK_NITS_DEFAULT
            && normalize_hdr_paper_white(self.paper_white_nits) == HDR_PAPER_WHITE_DEFAULT
    }
}

/// Returns the canonical present filter id (`scale`, `blit`); unknown values become `scale`.
pub fn normalize_present_filter(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("blit") {
        "blit"
    } else {
        "scale"
    }
}

/// Returns the canonical VRS mode id (`native`, `off`); unknown values become `native`.
pub fn normalize_vrs_mode(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("off") {
        "off"
    } else {
        "native"
    }
}

/// Returns the canonical upscaler id (`auto`, `fsr`, `spatial`, `bilinear`); unknown values become `auto`.
pub fn normalize_upscaler(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fsr" => "fsr",
        "spatial" => "spatial",
        "bilinear" => "bilinear",
        _ => "auto",
    }
    .to_owned()
}

fn deserialize_upscaler<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Option::<String>::deserialize(deserializer)?;
    Ok(normalize_upscaler(raw.as_deref().unwrap_or("auto")))
}

fn default_vulkan_backend() -> String {
    "vulkan".to_owned()
}

fn deserialize_vulkan_backend<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<String>::deserialize(deserializer)?;
    Ok(default_vulkan_backend())
}

fn deserialize_ignored_backend<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<String>::deserialize(deserializer)?;
    Ok(None)
}

/// Loads [`GlobalConfig`] from TOML, returning defaults if the file is absent.
pub fn load_global_config(path: &Path) -> Result<GlobalConfig> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("parsing global config {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(GlobalConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading global config {}", path.display())),
    }
}

/// Atomically writes [`GlobalConfig`] as TOML.
pub fn save_global_config(path: &Path, cfg: &GlobalConfig) -> Result<()> {
    write_toml_atomic(path, cfg)
}

/// Loads per-title overrides for `title_id` from `<dir>/<TITLE_ID>.toml`.
pub fn load_title_override(dir: &Path, title_id: &str) -> Result<TitleOverrideConfig> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::read_to_string(&path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("parsing title override {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(TitleOverrideConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading title override {}", path.display())),
    }
}

/// Atomically writes per-title overrides for `title_id` into `<dir>/<TITLE_ID>.toml`.
pub fn save_title_override(dir: &Path, title_id: &str, ov: &TitleOverrideConfig) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    write_toml_atomic(&path, ov)
}

/// Deletes any saved per-title override file so `title_id` inherits global defaults again.
pub fn reset_title_override(dir: &Path, title_id: &str) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing title override {}", path.display())),
    }
}

fn write_toml_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let text = toml::to_string_pretty(value)?;
    write_text_atomic(path, &text)
}

fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .with_context(|| format!("writing {}", path.display()))
}

/// Whether these settings are exactly one of the locked console profiles.
///
/// The locked profiles are the console's base hardware spec: native internal
/// render scale and external output mode, native frame pacing, no present
/// sharpening or forced anisotropy, and native mips/shadows. Changing any of
/// those moves the user to Custom.
#[allow(clippy::too_many_arguments)]
pub fn locked_profile(
    console: &str,
    rt_enabled: bool,
    render_scale_auto: bool,
    render_scale: f32,
    fps_title_native: bool,
    present_mode: &str,
    shadow_scale: &str,
    mip_drop: u8,
    streaming_budget_mb: u32,
    sharpen: f32,
    aniso: &str,
    upscaler: &str,
    output_resolution: &str,
    vrs_mode: &str,
    quad_sample_fades: bool,
    present_filter: &str,
    hdr: HdrChoice<'_>,
) -> Option<&'static str> {
    let native = rt_enabled
        && quad_sample_fades
        && hdr.native()
        && normalize_present_filter(present_filter) == "scale"
        && fps_title_native
        && present_mode.trim().eq_ignore_ascii_case("mailbox")
        && shadow_scale.trim().eq_ignore_ascii_case("native")
        && mip_drop == 0
        && streaming_budget_mb == 0
        && sharpen <= 0.05
        && aniso.trim().eq_ignore_ascii_case("off")
        && upscaler.trim().eq_ignore_ascii_case("auto")
        && normalize_vrs_mode(vrs_mode) == "native";
    if !native {
        return None;
    }
    // Internal render scale and external display output are separate. The game's
    // FSR DLL measures Quality as a 1.5x upscale (0.67 internal): 1280x720 ->
    // 1920x1080 on Series S, 2560x1440 -> 3840x2160 on Series X. The `max`
    // preset (4K internal) is a benchmark, not the console's native mode.
    let quality = !render_scale_auto && (render_scale - 0.67).abs() <= 0.015;
    match (console.trim(), output_resolution.trim()) {
        ("series-s", "1920x1080") if quality => Some("series-s"),
        ("series-x", "3840x2160") if quality => Some("series-x"),
        _ => None,
    }
}

/// Atomically writes `<config_dir>/overlay.conf` in the `vkback` overlay format.
pub fn write_overlay_conf(config_dir: &Path, cfg: &GlobalConfig) -> Result<()> {
    let present_mode = match cfg.present_mode.trim().to_ascii_lowercase().as_str() {
        "mailbox" => "mailbox",
        "fifo" => "fifo",
        _ => "immediate",
    };
    let aniso = match cfg.aniso.trim().to_ascii_lowercase().as_str() {
        "4x" => "4x",
        "8x" => "8x",
        "16x" => "16x",
        _ => "off",
    };
    let sharpen = if cfg.sharpen <= 0.05 {
        "off".to_owned()
    } else {
        format!("{:.1}", cfg.sharpen.clamp(0.1, 1.0))
    };
    let refresh_mb = match cfg.refresh_mb {
        32 | 64 | 128 | 256 => cfg.refresh_mb,
        _ => 64,
    };
    let mini_hud = match cfg.mini_hud.trim().to_ascii_lowercase().as_str() {
        "compact" => "compact",
        "detailed" => "detailed",
        _ => "off",
    };
    let output_res = if cfg.output_resolution.trim().is_empty() {
        "1920x1080"
    } else {
        cfg.output_resolution.trim()
    };
    let console = if cfg.console_profile == "series-s" {
        "series-s"
    } else {
        "series-x"
    };
    let fps_str = if cfg.fps_title_native {
        "native".to_owned()
    } else if cfg.fps_limit == 0 {
        "uncapped".to_owned()
    } else {
        cfg.fps_limit.to_string()
    };
    let profile_mode = cfg.locked_profile().unwrap_or("custom");
    let scale = if cfg.render_scale_auto {
        "auto".to_owned()
    } else {
        format!("{:.2}", cfg.render_scale.clamp(0.5, 1.0))
    };
    let mip_drop = cfg.mip_drop.min(2);
    let streaming_budget_mb = cfg.streaming_budget_mb.min(16384);
    let shadow_scale = if cfg.shadow_scale.trim().eq_ignore_ascii_case("half") {
        "half"
    } else {
        "native"
    };
    let rt_enabled = if cfg.rt_enabled { "true" } else { "false" };
    let vrs_mode = normalize_vrs_mode(&cfg.vrs_mode);
    let quad_sample_fades = if cfg.quad_sample_fades { "on" } else { "off" };
    let present_filter = normalize_present_filter(&cfg.present_filter);
    let hdr_mode = normalize_hdr_mode(&cfg.hdr_mode);
    let hdr_peak_nits = normalize_hdr_peak_nits(cfg.hdr_peak_nits);
    let hdr_paper_white_nits = normalize_hdr_paper_white(cfg.hdr_paper_white_nits);
    let body = format!(
        "# Boxon in-game overlay configuration\n\
         present_mode = {present_mode}\n\
         aniso = {aniso}\n\
         mip_lod_bias = 0.00\n\
         sharpen = {sharpen}\n\
         refresh_mb = {refresh_mb}\n\
         mini_hud = {mini_hud}\n\
         render_scale = {scale}\n\
         output_resolution = {output_res}\n\
         console_profile = {console}\n\
         profile_mode = {profile_mode}\n\
         fps_limit = {fps_str}\n\
         mip_drop = {mip_drop}\n\
         streaming_budget_mb = {streaming_budget_mb}\n\
         shadow_scale = {shadow_scale}\n\
         rt_enabled = {rt_enabled}\n\
         vrs_mode = {vrs_mode}\n\
         quad_sample_fades = {quad_sample_fades}\n\
         present_filter = {present_filter}\n\
         hdr_mode = {hdr_mode}\n\
         hdr_peak_nits = {hdr_peak_nits}\n\
         hdr_paper_white_nits = {hdr_paper_white_nits}\n"
    );
    write_text_atomic(&config_dir.join("overlay.conf"), &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inheritance_global_defaults_and_per_title_overrides_and_reset() {
        let dir = tempfile::tempdir().unwrap();
        let global_path = dir.path().join("boxon-gui.toml");
        let titles_dir = dir.path().join("titles");

        let global = GlobalConfig {
            backend: "vulkan".to_owned(),
            console_profile: "series-x".to_owned(),
            render_scale: 0.85,
            fps_limit: 60,
            extra_args: vec!["--global-flag".to_owned()],
            ..GlobalConfig::default()
        };
        save_global_config(&global_path, &global).unwrap();
        let loaded_global = load_global_config(&global_path).unwrap();
        assert_eq!(loaded_global, global);

        let ov = TitleOverrideConfig {
            fps_limit: Some(120),
            console_profile: Some("series-s".to_owned()),
            ..TitleOverrideConfig::default()
        };
        save_title_override(&titles_dir, "CAFE1111", &ov).unwrap();
        let loaded_ov = load_title_override(&titles_dir, "CAFE1111").unwrap();

        let eff = EffectiveConfig::resolve(&loaded_global, Some(&loaded_ov));
        assert_eq!(eff.backend, "vulkan");
        assert_eq!(eff.render_scale, 0.85);
        assert_eq!(eff.fps_limit, 120);
        assert_eq!(eff.console_profile, "series-s");
        assert_eq!(eff.extra_args, vec!["--global-flag"]);

        reset_title_override(&titles_dir, "CAFE1111").unwrap();
        let after_reset = load_title_override(&titles_dir, "CAFE1111").unwrap();
        let eff_reset = EffectiveConfig::resolve(&loaded_global, Some(&after_reset));
        assert_eq!(eff_reset.fps_limit, 60);
        assert_eq!(eff_reset.console_profile, "series-x");
    }

    #[test]
    fn write_overlay_conf_formats_keys_and_uncapped_fps() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            mini_hud: "detailed".to_owned(),
            present_mode: "mailbox".to_owned(),
            output_resolution: "2560x1440".to_owned(),
            aniso: "8x".to_owned(),
            sharpen: 0.4,
            refresh_mb: 128,
            fps_limit: 0,
            render_scale_auto: false,
            render_scale: 0.85,
            console_profile: "series-s".to_owned(),
            ..GlobalConfig::default()
        };
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("present_mode = mailbox"));
        assert!(body.contains("aniso = 8x"));
        assert!(body.contains("sharpen = 0.4"));
        assert!(body.contains("refresh_mb = 128"));
        assert!(body.contains("mini_hud = detailed"));
        assert!(body.contains("render_scale = 0.85"));
        assert!(body.contains("output_resolution = 2560x1440"));
        assert!(body.contains("console_profile = series-s"));
        assert!(body.contains("fps_limit = uncapped"));
        assert!(body.contains("profile_mode = custom"));
        assert!(body.contains("quad_sample_fades = on"));

        cfg.sharpen = 0.0;
        cfg.fps_limit = 60;
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body_off = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body_off.contains("sharpen = off"));
        assert!(body_off.contains("fps_limit = 60"));

        cfg.fps_title_native = true;
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body_native = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body_native.contains("fps_limit = native"));
    }

    #[test]
    fn locked_console_profiles_write_native_scale_and_profile_mode() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-s".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            present_mode: "mailbox".to_owned(),
            shadow_scale: "native".to_owned(),
            render_scale_auto: false,
            render_scale: 0.67,
            fps_title_native: true,
            sharpen: 0.0,
            aniso: "off".to_owned(),
            upscaler: "auto".to_owned(),
            ..GlobalConfig::default()
        };
        assert_eq!(cfg.locked_profile(), Some("series-s"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("render_scale = 0.67"));
        assert!(body.contains("fps_limit = native"));
        assert!(body.contains("profile_mode = series-s"));
        assert!(body.contains("sharpen = off"));
        assert!(body.contains("aniso = off"));

        // Changing any native knob moves the user to Custom.
        cfg.sharpen = 0.3;
        assert_eq!(cfg.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("profile_mode = custom"));
        assert!(body.contains("sharpen = 0.3"));

        cfg.sharpen = 0.0;
        cfg.output_resolution = "3840x2160".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        cfg.console_profile = "series-x".to_owned();
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        cfg.render_scale = 1.0;
        assert_eq!(cfg.locked_profile(), None, "4K internal is the max preset, not native");
        cfg.render_scale = 0.67;
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("render_scale = 0.67"));
        assert!(body.contains("profile_mode = series-x"));
        assert!(body.contains("vrs_mode = native"));

        // VRS (#214): `off` is a Custom-only choice; the Series profiles lock `native`.
        cfg.vrs_mode = "off".to_owned();
        assert_eq!(cfg.locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("vrs_mode = off") && body.contains("profile_mode = custom"));
        cfg.vrs_mode = "bogus".to_owned();
        assert_eq!(cfg.locked_profile(), Some("series-x"), "an unknown value is native");
        assert_eq!(normalize_vrs_mode(" OFF "), "off");
    }

    #[test]
    fn portwatch_forces_vrs_native() {
        let global = GlobalConfig { launch_mode: "portwatch_rt_on".to_owned(), vrs_mode: "off".to_owned(), ..GlobalConfig::default() };
        let eff = EffectiveConfig::resolve(&global, None);
        assert_eq!(eff.vrs_mode, "off");
        assert_eq!(effective_overlay_config(&global, &eff).vrs_mode, "native");
    }

    /// #215: the locked Series S/X profiles carry the quad sample fades on; turning them off is Custom
    /// and `overlay.conf` says so.
    #[test]
    fn quad_sample_fades_is_locked_on_by_a_profile_and_off_means_custom() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-s".to_owned(),
            output_resolution: "1920x1080".to_owned(),
            present_mode: "mailbox".to_owned(),
            shadow_scale: "native".to_owned(),
            render_scale_auto: false,
            render_scale: 0.67,
            fps_title_native: true,
            sharpen: 0.0,
            aniso: "off".to_owned(),
            upscaler: "auto".to_owned(),
            ..GlobalConfig::default()
        };
        assert!(cfg.quad_sample_fades, "on by default");
        assert_eq!(cfg.locked_profile(), Some("series-s"));
        cfg.quad_sample_fades = false;
        assert_eq!(cfg.locked_profile(), None);
        assert_eq!(EffectiveConfig::resolve(&cfg, None).locked_profile(), None);
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("quad_sample_fades = off") && body.contains("profile_mode = custom"));
        // An older config file without the key loads as on.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert!(old.quad_sample_fades);
    }

    /// `present_filter` (#216): `scale` by default and locked by the Series profiles (and
    /// PortWatch), `blit` means Custom, written to `overlay.conf` for vkback's present.
    /// #217: `hdr_mode` / peak / paper white: `auto` / 1000 / 203 by default and locked by the
    /// Series profiles, anything else is Custom, PortWatch forces SDR, all three go to `overlay.conf`
    /// normalized, and an older config file without the keys loads as the defaults.
    #[test]
    fn hdr_settings_lock_normalize_and_reach_overlay_conf() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-x".to_owned(),
            output_resolution: "3840x2160".to_owned(),
            present_mode: "mailbox".to_owned(),
            render_scale_auto: false,
            render_scale: 0.67,
            fps_title_native: true,
            ..GlobalConfig::default()
        };
        assert_eq!(
            (
                cfg.hdr_mode.as_str(),
                cfg.hdr_peak_nits,
                cfg.hdr_paper_white_nits
            ),
            ("auto", 1000, 203)
        );
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("hdr_mode = auto\nhdr_peak_nits = 1000\nhdr_paper_white_nits = 203\n"),
            "{body}"
        );
        for (mode, peak, white) in [
            ("hdr10", 1000, 203),
            ("sdr", 1000, 203),
            ("auto", 1400, 203),
            ("auto", 1000, 250),
        ] {
            cfg.hdr_mode = mode.to_owned();
            cfg.hdr_peak_nits = peak;
            cfg.hdr_paper_white_nits = white;
            assert_eq!(
                cfg.locked_profile(),
                None,
                "{mode} {peak} {white} is Custom"
            );
        }
        cfg.hdr_mode = "PQ".to_owned();
        cfg.hdr_peak_nits = 1449;
        cfg.hdr_paper_white_nits = 9000;
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(
            (
                eff.hdr_mode.as_str(),
                eff.hdr_peak_nits,
                eff.hdr_paper_white_nits
            ),
            ("hdr10", 1400, 400)
        );
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            body.contains("hdr_mode = hdr10\nhdr_peak_nits = 1400\nhdr_paper_white_nits = 400\n"),
            "{body}"
        );
        assert_eq!(normalize_hdr_mode("nonsense"), "auto");
        assert_eq!(
            (normalize_hdr_peak_nits(0), normalize_hdr_peak_nits(99_999)),
            (400, 2000)
        );
        // PortWatch is SDR whatever the setting.
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(effective_overlay_config(&cfg, &eff).hdr_mode, "sdr");
        // An older config file without the keys loads as the defaults.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert_eq!(
            (
                old.hdr_mode.as_str(),
                old.hdr_peak_nits,
                old.hdr_paper_white_nits
            ),
            ("auto", 1000, 203)
        );
    }

    #[test]
    fn present_filter_is_locked_scale_by_a_profile_and_written_to_overlay_conf() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig {
            console_profile: "series-x".to_owned(),
            output_resolution: "3840x2160".to_owned(),
            present_mode: "mailbox".to_owned(),
            render_scale_auto: false,
            render_scale: 0.67,
            fps_title_native: true,
            ..GlobalConfig::default()
        };
        assert_eq!(cfg.present_filter, "scale");
        assert_eq!(cfg.locked_profile(), Some("series-x"));
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("present_filter = scale\n") && body.contains("profile_mode = series-x"));
        cfg.present_filter = "blit".to_owned();
        assert_eq!(cfg.locked_profile(), None, "bilinear is a Custom choice");
        assert_eq!(EffectiveConfig::resolve(&cfg, None).present_filter, "blit");
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("present_filter = blit\n") && body.contains("profile_mode = custom"));
        cfg.present_filter = "nonsense".to_owned();
        assert_eq!(EffectiveConfig::resolve(&cfg, None).present_filter, "scale");
        // PortWatch runs the console's own present scaling.
        cfg.present_filter = "blit".to_owned();
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        let eff = EffectiveConfig::resolve(&cfg, None);
        assert_eq!(effective_overlay_config(&cfg, &eff).present_filter, "scale");
        // An older config file without the key loads as scale.
        let old: GlobalConfig = toml::from_str("console_profile = \"series-s\"\n").unwrap();
        assert_eq!(old.present_filter, "scale");
    }

    #[test]
    fn portwatch_overlay_config_forces_aniso_off_and_preserves_non_off_hud() {
        let global = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            console_profile: "series-s".to_owned(),
            output_resolution: "1280x720".to_owned(),
            render_scale: 1.0,
            aniso: "16x".to_owned(),
            sharpen: 0.5,
            mini_hud: "off".to_owned(),
            ..GlobalConfig::default()
        };
        let eff = EffectiveConfig::resolve(&global, None);
        let ov_compact = effective_overlay_config(&global, &eff);
        assert_eq!(ov_compact.console_profile, "series-x");
        assert_eq!(ov_compact.output_resolution, "3840x2160");
        assert_eq!(ov_compact.render_scale, 0.67);
        assert_eq!(ov_compact.aniso, "off");
        assert_eq!(ov_compact.sharpen, 0.0);
        assert_eq!(ov_compact.mini_hud, "compact");

        let mut detailed_global = global.clone();
        detailed_global.mini_hud = "detailed".to_owned();
        let ov_detailed = effective_overlay_config(&detailed_global, &eff);
        assert_eq!(ov_detailed.mini_hud, "detailed");
    }

    #[test]
    fn overlay_conf_writes_low_vram_and_rt_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = GlobalConfig {
            mip_drop: 1,
            streaming_budget_mb: 1024,
            shadow_scale: "half".to_owned(),
            rt_enabled: false,
            ..GlobalConfig::default()
        };
        write_overlay_conf(dir.path(), &cfg).unwrap();
        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("mip_drop = 1"));
        assert!(body.contains("streaming_budget_mb = 1024"));
        assert!(body.contains("shadow_scale = half"));
        assert!(body.contains("rt_enabled = false"));
    }

    #[test]
    fn portwatch_effective_overlay_forces_matching_rt_enabled() {
        let global_on = GlobalConfig {
            launch_mode: "portwatch_rt_off".to_owned(),
            rt_enabled: true,
            ..GlobalConfig::default()
        };
        let eff_off = EffectiveConfig::resolve(&global_on, None);
        let ov_off = effective_overlay_config(&global_on, &eff_off);
        assert!(!ov_off.rt_enabled);

        let global_off = GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            rt_enabled: false,
            ..GlobalConfig::default()
        };
        let eff_on = EffectiveConfig::resolve(&global_off, None);
        let ov_on = effective_overlay_config(&global_off, &eff_on);
        assert!(ov_on.rt_enabled);
    }

    #[test]
    fn legacy_d3d12_backend_toml_normalizes_to_vulkan() {
        let dir = tempfile::tempdir().unwrap();
        let global_path = dir.path().join("boxon-gui.toml");
        std::fs::write(&global_path, "backend = \"d3d12\"\nfps_limit = 90\n").unwrap();
        let loaded = load_global_config(&global_path).unwrap();
        assert_eq!(loaded.backend, "vulkan");
        assert_eq!(loaded.fps_limit, 90);

        let titles_dir = dir.path().join("titles");
        std::fs::create_dir_all(&titles_dir).unwrap();
        std::fs::write(
            titles_dir.join("CAFE2222.toml"),
            "backend = \"d3d12\"\nfps_limit = 120\n",
        )
        .unwrap();
        let ov = load_title_override(&titles_dir, "CAFE2222").unwrap();
        assert_eq!(ov.backend, None);
        assert_eq!(ov.fps_limit, Some(120));

        let eff = EffectiveConfig::resolve(&loaded, Some(&ov));
        assert_eq!(eff.backend, "vulkan");
        assert_eq!(eff.fps_limit, 120);
    }
}

//! Portable tuning presets (#339): the built-in Series S / Series X presets, the user's own saved
//! presets, and the shareable `.boxon-preset.toml` import / export format.
//!
//! # Ownership and data flow
//!
//! * [`GlobalConfig`] (`config.rs`) is the live source of truth. A [`PortablePreset`] is a
//!   *snapshot of its tuning fields*: [`PortablePreset::from_config`] reads it,
//!   [`apply_preset`] writes it back, [`find_matching_preset_id`] compares the two.
//! * Built-in presets are generated from `GlobalConfig::apply_locked_profile`, so they can never
//!   drift from the locked profiles `GlobalConfig::locked_profile` recognises.
//! * User presets live as one TOML file each under `<config_dir>/presets/<id>.boxon-preset.toml`,
//!   written atomically. The file stem is the preset's id (the `id` key inside is advisory).
//! * Importing is two-step so the UI can ask first: [`import_preset_preview`] parses, validates and
//!   explains (hardware warnings + a diff against the current settings) without touching disk;
//!   [`commit_imported_preset`] then saves it under a fresh, non-colliding id.
//!
//! # Threading
//!
//! Everything here is synchronous file I/O on the calling thread; nothing keeps state.
//!
//! INVARIANT (#339): a preset is **portable**. It never contains a host-local field
//! (`library_root`, `runtime_path`, `wine_path`, `cache_dir`, `data_dir`, `gpu_selector`,
//! `skipped_update_version`, telemetry endpoint, key bindings, controller mappings). That is
//! guaranteed by construction (`PortablePreset` has no such field) and by
//! `export_strips_host_local_fields` / `apply_preserves_host_local_fields`; adding a host-local
//! field to the struct would leak one person's paths into a shared file.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::{
    GlobalConfig, LOCKED_RENDER_SCALE, canonical_profile_summary, normalize_controller_lightbar,
    normalize_dynamic_profile, normalize_hdr_mode, normalize_hdr_peak_nits, normalize_rumble_gain,
    normalize_scaling_filter, normalize_trigger_haptics, normalize_vrs_mode, write_text_atomic,
};

/// File schema version this build reads and writes.
pub const PRESET_SCHEMA_VERSION: u32 = 1;

/// File suffix of a saved preset: `<id>.boxon-preset.toml`.
pub const PRESET_FILE_SUFFIX: &str = ".boxon-preset.toml";

/// Largest preset file `import_preset_preview` reads (a real preset is under 2 KiB).
const MAX_PRESET_FILE_BYTES: u64 = 256 * 1024;

/// Ids of the built-in presets; a user preset can never take one.
const BUILT_IN_IDS: [&str; 3] = ["series-s", "series-x", "whiskey"];

/// Returns whether `id` identifies a built-in read-only preset.
pub fn is_built_in_id(id: &str) -> bool {
    BUILT_IN_IDS.contains(&id)
}

/// Keys of a `GlobalConfig` that never travel in a preset; spotted in an imported file only to
/// tell the user they were ignored.
const HOST_LOCAL_KEYS: [&str; 9] = [
    "library_root",
    "runtime_path",
    "wine_path",
    "cache_dir",
    "data_dir",
    "gpu_selector",
    "skipped_update_version",
    "skipped_update_versions",
    "telemetry_endpoint",
];

/// Where a preset came from, shown as a badge next to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PresetOrigin {
    /// Ships with Boxon (Series S, Series X); read-only.
    BuiltIn,
    /// Saved or imported by the user.
    Yours,
    /// Produced by a measurement (auto-tune / benchmark) on some machine.
    Measured,
}

/// One shareable bundle of tuning choices.
///
/// Every field after `boxon_version` mirrors a [`GlobalConfig`] field of the same name. Missing
/// keys in a file read as the launcher defaults; [`PortablePreset::normalize`] clamps the values
/// the way the launcher does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PortablePreset {
    /// File schema version, always [`PRESET_SCHEMA_VERSION`] when written.
    pub schema_version: u32,
    /// Stable slug (`series-s`, `my-1440p`); the file stem of a saved preset.
    pub id: String,
    /// Display name.
    pub name: String,
    /// One-line plain-English description of what the preset sets.
    pub summary: String,
    /// Where the preset came from.
    pub origin: PresetOrigin,
    /// Version of Boxon that wrote it (informational; newer files raise a warning on import).
    pub boxon_version: String,

    pub console_profile: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub fps_title_native: bool,
    pub present_mode: String,
    pub output_resolution: String,
    pub scaling_filter: String,
    pub sharpen: f32,
    pub aniso: String,
    pub mip_drop: u8,
    #[serde(default, deserialize_with = "crate::config::deserialize_max_tex_dim")]
    pub max_tex_dim: u32,
    #[serde(deserialize_with = "crate::config::deserialize_streaming_budget_mb")]
    pub streaming_budget_mb: u32,
    pub shadow_scale: String,
    pub rt_enabled: bool,
    pub vrs_mode: String,
    pub dynamic_profile: String,
    pub quad_sample_fades: bool,
    pub hdr_mode: String,
    pub hdr_peak_nits: u32,
    pub trigger_haptics: String,
    pub controller_lightbar: String,
    pub xdsp_reverb: bool,
    pub rumble_gain_db: f32,
    pub refresh_mb: u32,
}

impl Default for PortablePreset {
    /// The launcher defaults (the safe Series S profile), named "Preset".
    fn default() -> Self {
        let mut p = Self::from_config(
            "preset",
            "Preset",
            PresetOrigin::Yours,
            &GlobalConfig::default(),
        );
        p.summary = describe(&p);
        p
    }
}

impl PortablePreset {
    /// Snapshots the tuning fields of `cfg` under `id` / `name`, with a generated summary.
    pub fn from_config(id: &str, name: &str, origin: PresetOrigin, cfg: &GlobalConfig) -> Self {
        let mut p = Self {
            schema_version: PRESET_SCHEMA_VERSION,
            id: id.to_owned(),
            name: name.to_owned(),
            summary: String::new(),
            origin,
            boxon_version: env!("CARGO_PKG_VERSION").to_owned(),
            console_profile: cfg.console_profile.clone(),
            render_scale: cfg.render_scale,
            fps_limit: cfg.fps_limit,
            fps_title_native: cfg.fps_title_native,
            present_mode: cfg.present_mode.clone(),
            output_resolution: cfg.output_resolution.clone(),
            scaling_filter: cfg.resolved_scaling_filter().to_owned(),
            sharpen: cfg.sharpen,
            aniso: cfg.aniso.clone(),
            mip_drop: cfg.mip_drop,
            max_tex_dim: cfg.max_tex_dim,
            streaming_budget_mb: cfg.streaming_budget_mb,
            shadow_scale: cfg.shadow_scale.clone(),
            rt_enabled: cfg.rt_enabled,
            vrs_mode: cfg.vrs_mode.clone(),
            dynamic_profile: cfg.dynamic_profile.clone(),
            quad_sample_fades: cfg.quad_sample_fades,
            hdr_mode: cfg.hdr_mode.clone(),
            hdr_peak_nits: cfg.hdr_peak_nits,
            trigger_haptics: cfg.trigger_haptics.clone(),
            controller_lightbar: cfg.controller_lightbar.clone(),
            xdsp_reverb: cfg.xdsp_reverb,
            rumble_gain_db: cfg.rumble_gain_db,
            refresh_mb: cfg.refresh_mb,
        };
        p.normalize();
        p.summary = describe(&p);
        p
    }

    /// Clamps every value to what the launcher accepts (the same grammar `write_overlay_conf` and
    /// `EffectiveConfig::resolve` use), so a hand-edited or foreign file cannot smuggle in a value
    /// the runtime would misread. Idempotent.
    pub fn normalize(&mut self) {
        self.schema_version = PRESET_SCHEMA_VERSION;
        self.console_profile = if self.console_profile.trim().eq_ignore_ascii_case("series-s") {
            "series-s".to_owned()
        } else {
            "series-x".to_owned()
        };
        self.render_scale = if self.render_scale.is_finite() {
            self.render_scale.clamp(0.5, 1.0)
        } else {
            LOCKED_RENDER_SCALE
        };
        self.fps_limit = self.fps_limit.min(1000);
        self.present_mode = match self.present_mode.trim().to_ascii_lowercase().as_str() {
            "mailbox" => "mailbox",
            "fifo" => "fifo",
            _ => "immediate",
        }
        .to_owned();
        if parse_resolution(&self.output_resolution).is_none() {
            self.output_resolution = "1920x1080".to_owned();
        } else {
            self.output_resolution = self.output_resolution.trim().to_owned();
        }
        self.scaling_filter = normalize_scaling_filter(&self.scaling_filter).to_owned();
        self.sharpen = if self.sharpen.is_finite() {
            self.sharpen.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.aniso = match self.aniso.trim().to_ascii_lowercase().as_str() {
            "4x" => "4x",
            "8x" => "8x",
            "16x" => "16x",
            _ => "off",
        }
        .to_owned();
        self.mip_drop = self.mip_drop.min(3);
        self.max_tex_dim = crate::config::normalize_max_tex_dim(self.max_tex_dim);
        self.streaming_budget_mb = self.streaming_budget_mb.min(16384);
        self.shadow_scale = crate::config::normalize_shadow_scale(&self.shadow_scale).to_owned();
        self.vrs_mode = normalize_vrs_mode(&self.vrs_mode).to_owned();
        self.dynamic_profile = normalize_dynamic_profile(&self.dynamic_profile).to_owned();
        self.hdr_mode = normalize_hdr_mode(&self.hdr_mode).to_owned();
        self.hdr_peak_nits = normalize_hdr_peak_nits(self.hdr_peak_nits);
        self.trigger_haptics = normalize_trigger_haptics(&self.trigger_haptics).to_owned();
        self.controller_lightbar =
            normalize_controller_lightbar(&self.controller_lightbar).to_owned();
        self.rumble_gain_db = normalize_rumble_gain(self.rumble_gain_db);
        if !matches!(self.refresh_mb, 32 | 64 | 128 | 256) {
            self.refresh_mb = 64;
        }
    }

    /// The `(field, label, value)` triples a diff and a summary are built from, in display order.
    ///
    /// Values are human-readable; two presets differ in a row exactly when the user would see a
    /// different value. `fps_limit` is folded into "Frame pacing" and hidden while the title's own
    /// pacing is on (where it has no effect).
    fn rows(&self) -> Vec<(&'static str, &'static str, String)> {
        let pacing = if self.fps_title_native {
            "Title Native".to_owned()
        } else if self.fps_limit == 0 {
            "Uncapped".to_owned()
        } else {
            format!("{} FPS cap", self.fps_limit)
        };
        let filter = match self.scaling_filter.as_str() {
            "spatial" => "Catmull-Rom + RCAS",
            "blit" => "Bilinear Blit",
            _ => "Linear Area / Catmull-Rom",
        };
        let sharpen = if self.sharpen <= 0.05 {
            "Off".to_owned()
        } else {
            format!("{:.1}", self.sharpen)
        };
        let hdr = match self.hdr_mode.as_str() {
            "sdr" => "SDR".to_owned(),
            "hdr10" => format!("HDR10 ({} nits)", self.hdr_peak_nits),
            _ => format!("HDR10 Auto ({} nits)", self.hdr_peak_nits),
        };
        let on_off = |b: bool| if b { "On" } else { "Off" }.to_owned();
        vec![
            (
                "console_profile",
                "Console profile",
                if self.console_profile == "series-s" {
                    "Series S"
                } else {
                    "Series X"
                }
                .to_owned(),
            ),
            (
                "output_resolution",
                "Output resolution",
                self.output_resolution.clone(),
            ),
            (
                "render_scale",
                "Render scale",
                format!("{:.2}×", self.render_scale),
            ),
            ("fps_limit", "Frame pacing", pacing),
            (
                "present_mode",
                "Present mode",
                title_case(&self.present_mode),
            ),
            ("scaling_filter", "Scaling filter", filter.to_owned()),
            ("sharpen", "Sharpening", sharpen),
            ("aniso", "Anisotropic filtering", title_case(&self.aniso)),
            (
                "mip_drop",
                "Texture detail",
                match self.mip_drop {
                    0 => "Native".to_owned(),
                    n => format!("Drop {n} mip level{}", if n == 1 { "" } else { "s" }),
                },
            ),
            (
                "max_tex_dim",
                "Max texture size",
                match self.max_tex_dim {
                    0 => "Off (Native)".to_owned(),
                    dim => format!("{dim} px"),
                },
            ),
            (
                "streaming_budget_mb",
                "Texture streaming budget",
                match self.streaming_budget_mb {
                    0 => "Auto".to_owned(),
                    mb => format!("{mb} MiB"),
                },
            ),
            (
                "shadow_scale",
                "Shadow resolution",
                title_case(&self.shadow_scale),
            ),
            ("rt_enabled", "Ray tracing", on_off(self.rt_enabled)),
            (
                "vrs_mode",
                "Variable rate shading",
                title_case(&self.vrs_mode),
            ),
            (
                "dynamic_profile",
                "Dynamic governor",
                if self.dynamic_profile == "off" {
                    "Off".to_owned()
                } else {
                    format!("Target {} FPS", self.dynamic_profile)
                },
            ),
            (
                "quad_sample_fades",
                "LOD dither fades",
                on_off(self.quad_sample_fades),
            ),
            ("hdr_mode", "Dynamic range", hdr),
            (
                "trigger_haptics",
                "Trigger haptics",
                title_case(&self.trigger_haptics),
            ),
            (
                "controller_lightbar",
                "Controller lightbar",
                title_case(&self.controller_lightbar),
            ),
            (
                "xdsp_reverb",
                "Hardware convolution reverb",
                on_off(self.xdsp_reverb),
            ),
            (
                "rumble_gain_db",
                "Rumble gain",
                format!("{:+.0} dB", self.rumble_gain_db),
            ),
            (
                "refresh_mb",
                "Shader refresh budget",
                format!("{} MB", self.refresh_mb),
            ),
        ]
    }
}

/// One setting that would change if a preset were applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresetDiffItem {
    /// `GlobalConfig` field name (`render_scale`; `fps_limit` stands for "Frame pacing").
    pub field: String,
    /// Plain-English label.
    pub label: String,
    /// The current value, as shown to the user.
    pub from: String,
    /// The value the preset would set.
    pub to: String,
}

/// What importing a file would do, shown before anything is saved.
#[derive(Debug, Clone, PartialEq)]
pub struct PresetImportPreview {
    /// The parsed, normalized preset (not yet saved; its id is advisory until commit).
    pub preset: PortablePreset,
    /// Plain-English concerns about this machine or the file.
    pub warnings: Vec<String>,
    /// Settings that would change if the preset were applied to the current configuration.
    pub changes: Vec<PresetDiffItem>,
}

/// Parses `WxH` (3..=5 digits each) into a size.
fn parse_resolution(raw: &str) -> Option<(u32, u32)> {
    let (w, h) = raw.trim().split_once('x')?;
    let ok = |s: &str| (3..=5).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    if !ok(w) || !ok(h) {
        return None;
    }
    Some((w.parse().ok()?, h.parse().ok()?))
}

/// `"mailbox"` -> `"Mailbox"`.
fn title_case(raw: &str) -> String {
    let mut chars = raw.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

/// One-line summary of a preset's headline choices.
fn describe(p: &PortablePreset) -> String {
    let pacing = if p.fps_title_native {
        "Title Native pacing".to_owned()
    } else if p.fps_limit == 0 {
        "Uncapped".to_owned()
    } else {
        format!("{} FPS cap", p.fps_limit)
    };
    let hdr = match p.hdr_mode.as_str() {
        "sdr" => "SDR".to_owned(),
        "hdr10" => format!("HDR10 ({} nits)", p.hdr_peak_nits),
        _ => format!("HDR10 Auto ({} nits)", p.hdr_peak_nits),
    };
    let mut parts = vec![
        p.output_resolution.clone(),
        format!("{:.2}× scale", p.render_scale),
        pacing,
        format!("RT {}", if p.rt_enabled { "On" } else { "Off" }),
        hdr,
        title_case(&p.present_mode),
    ];
    match p.scaling_filter.as_str() {
        "spatial" => parts.push("RCAS".to_owned()),
        "blit" => parts.push("Bilinear".to_owned()),
        _ => {}
    }
    if p.dynamic_profile != "off" {
        parts.push(format!("Dynamic {} FPS", p.dynamic_profile));
    }
    parts.join(" · ")
}

/// Lowercase ASCII slug: letters and digits kept, every other run becomes one `-`, trimmed, at most
/// 48 characters; `preset` when nothing is left.
fn slugify(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_end_matches('-');
    let mut slug: String = trimmed.chars().take(48).collect();
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "preset".to_owned()
    } else {
        slug
    }
}

/// Whether `id` is already a canonical slug (so it is safe as a file stem).
fn is_safe_id(id: &str) -> bool {
    !id.is_empty() && id == slugify(id)
}

fn presets_dir(config_dir: &Path) -> PathBuf {
    config_dir.join("presets")
}

fn preset_path(config_dir: &Path, id: &str) -> PathBuf {
    presets_dir(config_dir).join(format!("{id}{PRESET_FILE_SUFFIX}"))
}

/// An id derived from `name` that no built-in uses and, when `reuse_existing` is false, no saved
/// preset uses either. With `reuse_existing` a saved preset of the same slug is overwritten
/// ("saving under the same name updates it").
fn unique_id(config_dir: &Path, name: &str, reuse_existing: bool) -> String {
    let base = slugify(name);
    let taken = |id: &str| {
        BUILT_IN_IDS.contains(&id) || (!reuse_existing && preset_path(config_dir, id).exists())
    };
    if !taken(&base) {
        return base;
    }
    let stem: String = base.chars().take(44).collect();
    (2..)
        .map(|n| format!("{stem}-{n}"))
        .find(|id| !taken(id))
        .expect("an unused numeric suffix exists")
}

/// The preset's TOML text: a short header comment, then the portable fields.
fn to_file_text(preset: &PortablePreset) -> Result<String> {
    let body = toml::to_string_pretty(preset).context("serializing preset")?;
    Ok(format!(
        "# Boxon portable preset (schema {PRESET_SCHEMA_VERSION}).\n\
         # Tuning only: no paths, GPU choice or personal settings. Import it from Boxon's\n\
         # Presets screen.\n{body}"
    ))
}

/// The built-in presets: `series-s`, `series-x` (locked 1:1 console profiles), and `whiskey`
/// (non-1:1 max-FPS profile, #457). Each satisfies `GlobalConfig::locked_profile`.
pub fn built_in_presets() -> Vec<PortablePreset> {
    BUILT_IN_IDS
        .iter()
        .map(|&id| {
            let mut cfg = GlobalConfig::default();
            let locked = cfg.apply_locked_profile(id);
            debug_assert!(locked, "built-in id {id} is a built-in profile");
            let name = match id {
                "series-s" => "Series S",
                "series-x" => "Series X",
                "whiskey" => "Whiskey — Max FPS (non-1:1)",
                _ => id,
            };
            let mut p = PortablePreset::from_config(id, name, PresetOrigin::BuiltIn, &cfg);
            p.summary = canonical_profile_summary(id).unwrap_or_else(|| describe(&p));
            p
        })
        .collect()
}

/// Reads one saved preset file. The id is always the file stem (so a hand-edited `id` key can never
/// make delete / apply disagree with the file on disk) and a `built-in` origin is demoted to `yours`.
fn read_user_preset(path: &Path) -> Result<PortablePreset> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut p: PortablePreset =
        toml::from_str(&text).with_context(|| format!("parsing preset {}", path.display()))?;
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(PRESET_FILE_SUFFIX))
        .unwrap_or_default();
    if !is_safe_id(stem) {
        bail!("{} is not a preset file name", path.display());
    }
    p.id = stem.to_owned();
    if p.origin == PresetOrigin::BuiltIn {
        p.origin = PresetOrigin::Yours;
    }
    p.normalize();
    if p.name.trim().is_empty() {
        p.name = stem.to_owned();
    }
    Ok(p)
}

/// The built-in presets followed by the user's saved ones (`<config_dir>/presets/*.boxon-preset.toml`,
/// by name). A missing folder is an empty list; an unreadable or invalid file is skipped so one bad
/// file never hides the rest.
pub fn list_presets(config_dir: &Path) -> Result<Vec<PortablePreset>> {
    let mut out = built_in_presets();
    let dir = presets_dir(config_dir);
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e).with_context(|| format!("listing {}", dir.display())),
    };
    let mut user: Vec<PortablePreset> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(PRESET_FILE_SUFFIX))
        })
        .filter_map(|p| read_user_preset(&p).ok())
        .filter(|p| !BUILT_IN_IDS.contains(&p.id.as_str()))
        .collect();
    user.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.id.cmp(&b.id))
    });
    out.extend(user);
    Ok(out)
}

/// Writes `preset` as a user preset under its own (sanitized) id, overwriting a saved preset of
/// that id. This is what Undo of a delete calls with the preset [`delete_user_preset`] returned.
/// The origin is never `built-in`. Returns what was written.
pub fn write_user_preset(config_dir: &Path, preset: &PortablePreset) -> Result<PortablePreset> {
    let mut p = preset.clone();
    p.id = if is_safe_id(&p.id) && !BUILT_IN_IDS.contains(&p.id.as_str()) {
        p.id
    } else {
        unique_id(config_dir, &p.name, true)
    };
    if p.origin == PresetOrigin::BuiltIn {
        p.origin = PresetOrigin::Yours;
    }
    if p.name.trim().is_empty() {
        p.name = p.id.clone();
    }
    p.normalize();
    write_text_atomic(&preset_path(config_dir, &p.id), &to_file_text(&p)?)?;
    Ok(p)
}

/// Saves the tuning fields of `cfg` as the user preset `name` (atomic TOML write). The id is the
/// slug of `name`; saving the same name again updates that preset, and a name that would take a
/// built-in id gets a numeric suffix. `origin` of `BuiltIn` is recorded as `Yours`.
pub fn save_user_preset(
    config_dir: &Path,
    name: &str,
    cfg: &GlobalConfig,
    origin: PresetOrigin,
) -> Result<PortablePreset> {
    let name = name.trim();
    if name.is_empty() {
        bail!("give the preset a name");
    }
    let id = unique_id(config_dir, name, true);
    let origin = if origin == PresetOrigin::BuiltIn {
        PresetOrigin::Yours
    } else {
        origin
    };
    let preset = PortablePreset::from_config(&id, name, origin, cfg);
    write_user_preset(config_dir, &preset)
}

/// Deletes the saved preset `id` and returns it, so the caller can offer Undo by passing it to
/// [`write_user_preset`]. Built-in presets cannot be deleted.
pub fn delete_user_preset(config_dir: &Path, id: &str) -> Result<PortablePreset> {
    if BUILT_IN_IDS.contains(&id) {
        bail!("built-in presets can't be deleted");
    }
    if !is_safe_id(id) {
        bail!("{id:?} is not a preset id");
    }
    let path = preset_path(config_dir, id);
    let preset = read_user_preset(&path).with_context(|| format!("no saved preset {id:?}"))?;
    std::fs::remove_file(&path).with_context(|| format!("deleting {}", path.display()))?;
    Ok(preset)
}

/// Applies the preset's tuning fields and records it as `active_preset_id`. Host-local settings
/// (library, runtime and Wine paths, caches, GPU choice, update state, key bindings, controller
/// mappings, launcher UI preferences) are left exactly as they were.
pub fn apply_preset(cfg: &mut GlobalConfig, preset: &PortablePreset) {
    let mut p = preset.clone();
    p.normalize();
    cfg.console_profile = p.console_profile;
    cfg.render_scale = p.render_scale;
    cfg.fps_limit = p.fps_limit;
    cfg.fps_title_native = p.fps_title_native;
    cfg.present_mode = p.present_mode;
    cfg.output_resolution = p.output_resolution;
    cfg.scaling_filter = p.scaling_filter;
    cfg.legacy_upscaler = None;
    cfg.legacy_present_filter = None;
    cfg.sharpen = p.sharpen;
    cfg.aniso = p.aniso;
    cfg.mip_drop = p.mip_drop;
    cfg.max_tex_dim = p.max_tex_dim;
    cfg.streaming_budget_mb = p.streaming_budget_mb;
    cfg.shadow_scale = p.shadow_scale;
    cfg.rt_enabled = p.rt_enabled;
    cfg.vrs_mode = p.vrs_mode;
    cfg.dynamic_profile = p.dynamic_profile;
    cfg.quad_sample_fades = p.quad_sample_fades;
    cfg.hdr_mode = p.hdr_mode;
    cfg.hdr_peak_nits = p.hdr_peak_nits;
    cfg.trigger_haptics = p.trigger_haptics;
    cfg.controller_lightbar = p.controller_lightbar;
    cfg.xdsp_reverb = p.xdsp_reverb;
    cfg.rumble_gain_db = p.rumble_gain_db;
    cfg.refresh_mb = p.refresh_mb;
    cfg.active_preset_id = p.id;
}

/// Whether two presets set the same tuning (ignoring identity fields). The frame-rate cap only
/// counts while the title's own pacing is off, where it has an effect.
fn same_tuning(a: &PortablePreset, b: &PortablePreset) -> bool {
    let close = |x: f32, y: f32| (x - y).abs() < 0.005;
    a.console_profile == b.console_profile
        && close(a.render_scale, b.render_scale)
        && a.fps_title_native == b.fps_title_native
        && (a.fps_title_native || a.fps_limit == b.fps_limit)
        && a.present_mode == b.present_mode
        && a.output_resolution == b.output_resolution
        && a.scaling_filter == b.scaling_filter
        && close(a.sharpen, b.sharpen)
        && a.aniso == b.aniso
        && a.mip_drop == b.mip_drop
        && a.max_tex_dim == b.max_tex_dim
        && a.streaming_budget_mb == b.streaming_budget_mb
        && a.shadow_scale == b.shadow_scale
        && a.rt_enabled == b.rt_enabled
        && a.vrs_mode == b.vrs_mode
        && a.dynamic_profile == b.dynamic_profile
        && a.quad_sample_fades == b.quad_sample_fades
        && a.hdr_mode == b.hdr_mode
        && a.hdr_peak_nits == b.hdr_peak_nits
        && a.trigger_haptics == b.trigger_haptics
        && a.controller_lightbar == b.controller_lightbar
        && a.xdsp_reverb == b.xdsp_reverb
        && close(a.rumble_gain_db, b.rumble_gain_db)
        && a.refresh_mb == b.refresh_mb
}

/// The id of the preset whose tuning `cfg` currently has, if any. A configuration that is a locked
/// console profile (`GlobalConfig::locked_profile`) matches that built-in preset; otherwise the
/// first preset in `presets` with identical tuning wins.
pub fn find_matching_preset_id(presets: &[PortablePreset], cfg: &GlobalConfig) -> Option<String> {
    if let Some(locked) = cfg.locked_profile()
        && presets
            .iter()
            .any(|p| p.id == locked && p.origin == PresetOrigin::BuiltIn)
    {
        return Some(locked.to_owned());
    }
    let live = PortablePreset::from_config("", "", PresetOrigin::Yours, cfg);
    presets
        .iter()
        .find(|p| same_tuning(p, &live))
        .map(|p| p.id.clone())
}

/// Writes `preset` to `dest_path` as a clean, shareable `.boxon-preset.toml`.
///
/// A built-in preset is exported as a user preset (`origin = "yours"`, id `<id>-custom`) so that
/// importing it elsewhere can never collide with the importer's own built-ins. Only portable
/// fields exist on the type, so nothing host-local can be written.
pub fn export_preset(preset: &PortablePreset, dest_path: &Path) -> Result<()> {
    let mut p = preset.clone();
    if p.origin == PresetOrigin::BuiltIn || BUILT_IN_IDS.contains(&p.id.as_str()) {
        p.origin = PresetOrigin::Yours;
        p.id = format!("{}-custom", p.id);
    }
    p.normalize();
    write_text_atomic(dest_path, &to_file_text(&p)?)
}

/// Reads and checks a preset file without saving anything: validates the schema, normalizes the
/// values, explains in plain English what this machine may not support
/// (`hw_vram_mb`: device-local VRAM if known; `hdr_supported`: an HDR display is connected;
/// `rt_supported`: the GPU reports ray tracing) and lists what would change against `current`.
pub fn import_preset_preview(
    src_path: &Path,
    current: &GlobalConfig,
    hw_vram_mb: Option<u64>,
    hdr_supported: bool,
    rt_supported: bool,
) -> Result<PresetImportPreview> {
    let meta = std::fs::metadata(src_path)
        .with_context(|| format!("couldn't open {}", src_path.display()))?;
    if meta.len() > MAX_PRESET_FILE_BYTES {
        bail!("this file is too large to be a Boxon preset");
    }
    let text = std::fs::read_to_string(src_path)
        .with_context(|| format!("couldn't read {}", src_path.display()))?;
    let value: toml::Value =
        toml::from_str(&text).context("this file isn't a valid preset (it isn't readable TOML)")?;
    let toml::Value::Table(table) = &value else {
        bail!("this file isn't a Boxon preset");
    };
    match table.get("schema_version") {
        Some(toml::Value::Integer(1)) => {}
        Some(toml::Value::Integer(n)) => bail!(
            "this preset uses format version {n}; this Boxon reads version {PRESET_SCHEMA_VERSION}. \
             Update Boxon to import it"
        ),
        _ => bail!("this file isn't a Boxon preset (no format version)"),
    }
    let mut preset: PortablePreset = value
        .clone()
        .try_into()
        .map_err(|e| anyhow::anyhow!("this preset has an invalid setting: {e}"))?;
    let mut warnings = Vec::new();

    let ignored: Vec<&str> = HOST_LOCAL_KEYS
        .iter()
        .copied()
        .filter(|k| table.contains_key(*k))
        .collect();
    if !ignored.is_empty() {
        warnings.push(format!(
            "This file contains settings that belong to one computer ({}). They were ignored.",
            ignored.join(", ")
        ));
    }
    if let (Ok(theirs), Ok(ours)) = (
        semver::Version::parse(preset.boxon_version.trim_start_matches('v')),
        semver::Version::parse(env!("CARGO_PKG_VERSION")),
    ) && theirs > ours
    {
        warnings.push(format!(
            "This preset was made with a newer Boxon ({theirs}); you have {ours}. Settings this \
             version doesn't know were ignored."
        ));
    }

    let before = preset.clone();
    preset.normalize();
    if preset.origin == PresetOrigin::BuiltIn {
        preset.origin = PresetOrigin::Yours;
    }
    if before.scaling_filter.trim().eq_ignore_ascii_case("fsr") {
        warnings.push(
            "FSR upscaling is no longer supported; the console-native filter will be used."
                .to_owned(),
        );
    }
    let stem = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| {
            n.strip_suffix(PRESET_FILE_SUFFIX)
                .or_else(|| n.strip_suffix(".toml"))
                .unwrap_or(n)
        })
        .unwrap_or("preset");
    // A file without a `name` / `id` (hand-written) is named after itself; the default values the
    // struct fills in for missing keys must not stand in for them.
    let text_key = |key: &str| {
        table
            .get(key)
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
    };
    if text_key("name").is_none() {
        preset.name = stem.to_owned();
    }
    preset.id = slugify(text_key("id").unwrap_or(&preset.name));
    preset.summary = describe(&preset);

    if preset.hdr_mode == "hdr10" && !hdr_supported {
        warnings.push(
            "This preset asks for HDR10, but no HDR display was detected. HDR10 will be refused \
             until you connect an HDR display."
                .to_owned(),
        );
    }
    if preset.rt_enabled && !rt_supported {
        warnings.push(
            "This preset turns ray tracing on, but your graphics card or driver doesn't report \
             ray-tracing support. Expect it to be unavailable or very slow."
                .to_owned(),
        );
    }
    if let Some(vram) = hw_vram_mb {
        let gb = vram as f64 / 1024.0;
        let four_k = parse_resolution(&preset.output_resolution).is_some_and(|(w, _)| w >= 3840);
        if vram <= 8192 && four_k {
            warnings.push(format!(
                "This preset outputs {} (4K). Your graphics card has about {gb:.0} GB of video \
                 memory, which a 4K setup can run out of.",
                preset.output_resolution
            ));
        }
        if vram <= 8192 && preset.streaming_budget_mb >= 4096 {
            warnings.push(format!(
                "This preset reserves {} MiB for texture streaming, a large share of your graphics \
                 card's {gb:.0} GB.",
                preset.streaming_budget_mb
            ));
        } else if preset.streaming_budget_mb > 0 && u64::from(preset.streaming_budget_mb) > vram {
            warnings.push(format!(
                "This preset reserves {} MiB for texture streaming, more than your graphics \
                 card's {vram} MiB of video memory.",
                preset.streaming_budget_mb
            ));
        }
    }

    let now = PortablePreset::from_config("", "", PresetOrigin::Yours, current).rows();
    let changes = now
        .into_iter()
        .zip(preset.rows())
        .filter(|(a, b)| a.2 != b.2)
        .map(|(a, b)| PresetDiffItem {
            field: a.0.to_owned(),
            label: a.1.to_owned(),
            from: a.2,
            to: b.2,
        })
        .collect();
    Ok(PresetImportPreview {
        preset,
        warnings,
        changes,
    })
}

/// Saves a previewed import as a user preset under a fresh id that collides with neither a built-in
/// nor a saved preset (an existing preset is never overwritten), and returns what was written.
pub fn commit_imported_preset(
    config_dir: &Path,
    preview: &PresetImportPreview,
) -> Result<PortablePreset> {
    let mut p = preview.preset.clone();
    p.id = unique_id(config_dir, &p.id, false);
    p.origin = match p.origin {
        PresetOrigin::Measured => PresetOrigin::Measured,
        _ => PresetOrigin::Yours,
    };
    write_user_preset(config_dir, &p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::HDR_PEAK_NITS_DEFAULT;

    /// A configuration full of one person's host-local settings.
    fn host_cfg() -> GlobalConfig {
        GlobalConfig {
            library_root: "/home/alice/Games/Library".to_owned(),
            runtime_path: "/home/alice/boxon/runtime".to_owned(),
            wine_path: "/opt/wine-alice/bin/wine".to_owned(),
            cache_dir: "/home/alice/.cache/boxon-alice".to_owned(),
            data_dir: "/home/alice/saves-alice".to_owned(),
            gpu_selector: "10de:2684-alice".to_owned(),
            skipped_update_version: "v9.9.9-alice".to_owned(),
            telemetry_endpoint: "https://alice.example/telemetry".to_owned(),
            ..GlobalConfig::default()
        }
    }

    fn custom_cfg() -> GlobalConfig {
        GlobalConfig {
            render_scale: 0.85,
            fps_limit: 90,
            fps_title_native: false,
            present_mode: "fifo".to_owned(),
            output_resolution: "2560x1440".to_owned(),
            scaling_filter: "spatial".to_owned(),
            sharpen: 0.4,
            aniso: "8x".to_owned(),
            streaming_budget_mb: 3072,
            rt_enabled: false,
            hdr_mode: "sdr".to_owned(),
            rumble_gain_db: -3.0,
            ..host_cfg()
        }
    }

    #[test]
    fn built_in_presets_match_the_locked_profiles() {
        let presets = built_in_presets();
        assert_eq!(
            presets.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            ["series-s", "series-x", "whiskey"]
        );
        for p in &presets {
            assert_eq!(p.origin, PresetOrigin::BuiltIn);
            assert_eq!(p.schema_version, 1);
            let mut cfg = GlobalConfig::default();
            apply_preset(&mut cfg, p);
            assert_eq!(cfg.locked_profile(), Some(p.id.as_str()), "{}", p.id);
            assert_eq!(cfg.active_preset_id, p.id);
            assert_eq!(Some(p.summary.clone()), canonical_profile_summary(&p.id));
            assert_eq!(p.hdr_peak_nits, HDR_PEAK_NITS_DEFAULT);
            if p.id == "whiskey" {
                assert!(p.summary.contains("non-1:1"), "{}", p.summary);
                assert_eq!(p.scaling_filter, "blit");
                assert!(!p.rt_enabled);
            } else {
                assert!(!p.summary.contains("FPS"), "{}", p.summary);
                assert_eq!(p.scaling_filter, "scale");
            }
        }
        assert_eq!(presets[0].output_resolution, "1920x1080");
        assert_eq!(presets[1].output_resolution, "3840x2160");
        assert_eq!(presets[2].output_resolution, "1920x1080");
    }

    #[test]
    fn matching_finds_locked_profiles_and_saved_presets() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = GlobalConfig::default();
        cfg.apply_locked_profile("series-x");
        cfg.fps_limit = 30; // no effect under Title Native pacing
        let presets = list_presets(dir.path()).unwrap();
        assert_eq!(
            find_matching_preset_id(&presets, &cfg).as_deref(),
            Some("series-x")
        );
        cfg.sharpen = 0.3;
        assert_eq!(find_matching_preset_id(&presets, &cfg), None);

        let saved =
            save_user_preset(dir.path(), "My 1440p", &custom_cfg(), PresetOrigin::Yours).unwrap();
        let presets = list_presets(dir.path()).unwrap();
        assert_eq!(
            find_matching_preset_id(&presets, &custom_cfg()).as_deref(),
            Some(saved.id.as_str())
        );
        let mut other = custom_cfg();
        other.fps_limit = 144;
        assert_eq!(
            find_matching_preset_id(&presets, &other),
            None,
            "the cap counts without native pacing"
        );
    }

    #[test]
    fn save_list_and_overwrite_user_presets() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(list_presets(dir.path()).unwrap().len(), 3, "built-ins only");
        let saved = save_user_preset(
            dir.path(),
            "  My 1440p!  ",
            &custom_cfg(),
            PresetOrigin::Yours,
        )
        .unwrap();
        assert_eq!(saved.id, "my-1440p");
        assert_eq!(saved.name, "My 1440p!");
        assert_eq!(saved.origin, PresetOrigin::Yours);
        assert!(
            saved.summary.contains("2560x1440") && saved.summary.contains("90 FPS cap"),
            "{}",
            saved.summary
        );
        assert!(
            dir.path()
                .join("presets/my-1440p.boxon-preset.toml")
                .is_file()
        );
        assert!(
            std::fs::read_dir(dir.path().join("presets"))
                .unwrap()
                .all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp")),
            "the atomic write leaves no temp file"
        );

        // Same name updates it; a built-in's name gets a suffix; BuiltIn origin is demoted.
        let mut changed = custom_cfg();
        changed.sharpen = 0.8;
        let again =
            save_user_preset(dir.path(), "My 1440p", &changed, PresetOrigin::Measured).unwrap();
        assert_eq!(again.id, "my-1440p");
        assert_eq!(again.origin, PresetOrigin::Measured);
        let clash =
            save_user_preset(dir.path(), "Series S", &custom_cfg(), PresetOrigin::BuiltIn).unwrap();
        assert_eq!(clash.id, "series-s-2");
        assert_eq!(clash.origin, PresetOrigin::Yours);

        let all = list_presets(dir.path()).unwrap();
        assert_eq!(all.len(), 5);
        assert_eq!(all[3].id, "my-1440p");
        assert!((all[3].sharpen - 0.8).abs() < 1e-6);
        assert!(save_user_preset(dir.path(), "   ", &custom_cfg(), PresetOrigin::Yours).is_err());
    }

    #[test]
    fn a_bad_preset_file_never_hides_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        save_user_preset(dir.path(), "good", &custom_cfg(), PresetOrigin::Yours).unwrap();
        let p = dir.path().join("presets");
        std::fs::write(p.join("broken.boxon-preset.toml"), "not = [toml").unwrap();
        std::fs::write(
            p.join("series-s.boxon-preset.toml"),
            "name = \"fake built-in\"\n",
        )
        .unwrap();
        std::fs::write(p.join("notes.txt"), "hello").unwrap();
        let ids: Vec<String> = list_presets(dir.path())
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(ids, ["series-s", "series-x", "whiskey", "good"]);
    }

    #[test]
    fn delete_returns_a_preset_that_undo_can_restore() {
        let dir = tempfile::tempdir().unwrap();
        let saved =
            save_user_preset(dir.path(), "Undo me", &custom_cfg(), PresetOrigin::Yours).unwrap();
        assert!(
            delete_user_preset(dir.path(), "series-s").is_err(),
            "built-ins stay"
        );
        assert!(delete_user_preset(dir.path(), "../escape").is_err());
        assert!(delete_user_preset(dir.path(), "missing").is_err());

        let deleted = delete_user_preset(dir.path(), &saved.id).unwrap();
        assert_eq!(deleted, saved);
        assert!(
            !dir.path()
                .join("presets/undo-me.boxon-preset.toml")
                .exists()
        );
        assert_eq!(list_presets(dir.path()).unwrap().len(), 3);

        let back = write_user_preset(dir.path(), &deleted).unwrap();
        assert_eq!(back, saved, "Undo restores the very same preset");
        assert_eq!(list_presets(dir.path()).unwrap().last().unwrap(), &saved);
    }

    #[test]
    fn export_strips_host_local_fields() {
        let dir = tempfile::tempdir().unwrap();
        let saved =
            save_user_preset(dir.path(), "Mine", &custom_cfg(), PresetOrigin::Yours).unwrap();
        let out = dir.path().join("share").join("mine.boxon-preset.toml");
        export_preset(&saved, &out).unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        for key in HOST_LOCAL_KEYS {
            assert!(!text.contains(key), "{key} leaked into\n{text}");
        }
        for value in ["alice", "/home", "/opt", "10de:2684"] {
            assert!(!text.contains(value), "{value} leaked into\n{text}");
        }
        assert!(
            text.contains("schema_version = 1") && text.contains("scaling_filter = \"spatial\""),
            "{text}"
        );
        // Also what is saved in the config folder.
        let on_disk =
            std::fs::read_to_string(dir.path().join("presets/mine.boxon-preset.toml")).unwrap();
        assert!(!on_disk.contains("alice"), "{on_disk}");

        // A built-in exports as a user preset that can't collide with the importer's built-ins.
        let built_in = built_in_presets().remove(0);
        let out = dir.path().join("series-s.boxon-preset.toml");
        export_preset(&built_in, &out).unwrap();
        let preview =
            import_preset_preview(&out, &GlobalConfig::default(), None, true, true).unwrap();
        assert_eq!(preview.preset.origin, PresetOrigin::Yours);
        assert_eq!(preview.preset.id, "series-s-custom");
    }

    #[test]
    fn apply_preserves_host_local_fields() {
        let mut cfg = host_cfg();
        cfg.dark_theme = false;
        cfg.ui_nits = 300;
        let before = cfg.clone();
        let preset = PortablePreset::from_config("x", "X", PresetOrigin::Yours, &custom_cfg());
        apply_preset(&mut cfg, &preset);
        assert_eq!(cfg.active_preset_id, "x");
        assert_eq!(
            (cfg.render_scale, cfg.fps_limit, cfg.scaling_filter.as_str()),
            (0.85, 90, "spatial")
        );
        assert_eq!(cfg.output_resolution, "2560x1440");
        for (a, b) in [
            (&cfg.library_root, &before.library_root),
            (&cfg.runtime_path, &before.runtime_path),
            (&cfg.wine_path, &before.wine_path),
            (&cfg.cache_dir, &before.cache_dir),
            (&cfg.data_dir, &before.data_dir),
            (&cfg.gpu_selector, &before.gpu_selector),
            (&cfg.skipped_update_version, &before.skipped_update_version),
            (&cfg.telemetry_endpoint, &before.telemetry_endpoint),
        ] {
            assert_eq!(a, b);
        }
        assert!(!cfg.dark_theme && cfg.ui_nits == 300);
        assert_eq!(cfg.controller, before.controller);
        // Applying then snapshotting round-trips the tuning.
        let again = PortablePreset::from_config("x", "X", PresetOrigin::Yours, &cfg);
        assert!(same_tuning(&again, &preset));
    }

    #[test]
    fn import_round_trips_and_diffs_against_the_current_settings() {
        let dir = tempfile::tempdir().unwrap();
        let saved =
            save_user_preset(dir.path(), "Shared", &custom_cfg(), PresetOrigin::Measured).unwrap();
        let file = dir.path().join("shared.boxon-preset.toml");
        export_preset(&saved, &file).unwrap();

        let mut cfg = GlobalConfig::default();
        cfg.apply_locked_profile("series-s");
        let preview = import_preset_preview(&file, &cfg, Some(16384), true, true).unwrap();
        assert!(preview.warnings.is_empty(), "{:?}", preview.warnings);
        assert_eq!(preview.preset.name, "Shared");
        assert_eq!(preview.preset.origin, PresetOrigin::Measured);
        let get = |f: &str| preview.changes.iter().find(|c| c.field == f).unwrap();
        assert_eq!(
            (
                get("render_scale").from.as_str(),
                get("render_scale").to.as_str()
            ),
            ("0.67×", "0.85×")
        );
        assert_eq!(get("fps_limit").to, "90 FPS cap");
        assert_eq!(get("fps_limit").from, "Title Native");
        assert_eq!(get("scaling_filter").label, "Scaling filter");
        assert_eq!(get("output_resolution").to, "2560x1440");
        assert!(preview.changes.iter().all(|c| c.from != c.to));
        assert!(
            !preview.changes.iter().any(|c| c.field == "console_profile"),
            "unchanged rows are dropped"
        );

        // Importing what is already set changes nothing.
        let mut same = GlobalConfig::default();
        apply_preset(&mut same, &saved);
        let preview = import_preset_preview(&file, &same, None, true, true).unwrap();
        assert!(preview.changes.is_empty(), "{:?}", preview.changes);

        // Commit never overwrites and never takes a built-in id.
        let one = commit_imported_preset(dir.path(), &preview).unwrap();
        assert_eq!(one.id, "shared-2", "`shared` is already saved");
        let two = commit_imported_preset(dir.path(), &preview).unwrap();
        assert_eq!(two.id, "shared-3");
        assert_eq!(one.origin, PresetOrigin::Measured);
        let ids: Vec<String> = list_presets(dir.path())
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(
            ids,
            [
                "series-s",
                "series-x",
                "whiskey",
                "shared",
                "shared-2",
                "shared-3"
            ]
        );

        let mut claims_built_in = preview.clone();
        claims_built_in.preset.id = "series-x".to_owned();
        claims_built_in.preset.origin = PresetOrigin::BuiltIn;
        let c = commit_imported_preset(dir.path(), &claims_built_in).unwrap();
        assert_eq!(
            (c.id.as_str(), c.origin),
            ("series-x-2", PresetOrigin::Yours)
        );
    }

    #[test]
    fn import_rejects_corrupt_and_unsupported_files() {
        let dir = tempfile::tempdir().unwrap();
        let cur = GlobalConfig::default();
        let try_import = |name: &str, body: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, body).unwrap();
            import_preset_preview(&p, &cur, None, true, true)
                .map(drop)
                .map_err(|e| format!("{e:#}"))
        };
        let e = try_import("a.toml", "this is [not toml").unwrap_err();
        assert!(e.contains("isn't a valid preset"), "{e}");
        let e = try_import("b.toml", "name = \"no version\"\n").unwrap_err();
        assert!(e.contains("no format version"), "{e}");
        let e = try_import("c.toml", "schema_version = 2\nname = \"future\"\n").unwrap_err();
        assert!(
            e.contains("format version 2") && e.contains("Update Boxon"),
            "{e}"
        );
        let e = try_import("d.toml", "schema_version = \"1\"\n").unwrap_err();
        assert!(e.contains("no format version"), "{e}");
        let e = try_import("e.toml", "schema_version = 1\nrender_scale = \"huge\"\n").unwrap_err();
        assert!(e.contains("invalid setting"), "{e}");
        assert!(
            import_preset_preview(&dir.path().join("missing.toml"), &cur, None, true, true)
                .is_err()
        );
        let big = dir.path().join("big.toml");
        std::fs::write(&big, "x".repeat(300 * 1024)).unwrap();
        assert!(import_preset_preview(&big, &cur, None, true, true).is_err());
        assert!(
            list_presets(dir.path()).unwrap().len() == 3,
            "a failed import saves nothing"
        );
    }

    #[test]
    fn import_warns_in_plain_english_about_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("heavy.boxon-preset.toml");
        std::fs::write(
            &p,
            "schema_version = 1\nname = \"Heavy\"\noutput_resolution = \"3840x2160\"\n\
             hdr_mode = \"hdr10\"\nrt_enabled = true\nstreaming_budget_mb = 6144\n\
             boxon_version = \"999.0.0\"\nlibrary_root = \"/home/bob/Games\"\ngpu_selector = \"x\"\n\
             scaling_filter = \"fsr\"\n",
        )
        .unwrap();
        let cur = GlobalConfig::default();
        let all = |w: &PresetImportPreview| w.warnings.join("\n");

        let weak = import_preset_preview(&p, &cur, Some(8192), false, false).unwrap();
        let text = all(&weak);
        assert!(
            text.contains("HDR10") && text.contains("no HDR display"),
            "{text}"
        );
        assert!(
            text.contains("ray tracing") && text.contains("ray-tracing support"),
            "{text}"
        );
        assert!(text.contains("4K") && text.contains("8 GB"), "{text}");
        assert!(text.contains("6144 MiB"), "{text}");
        assert!(text.contains("newer Boxon (999.0.0)"), "{text}");
        assert!(
            text.contains("library_root")
                && text.contains("gpu_selector")
                && text.contains("ignored"),
            "{text}"
        );
        assert!(text.contains("FSR"), "{text}");
        assert_eq!(weak.preset.scaling_filter, "scale", "FSR is dropped");
        assert_eq!(weak.preset.id, "heavy");

        let strong = import_preset_preview(&p, &cur, Some(24576), true, true).unwrap();
        let text = all(&strong);
        assert!(
            !text.contains("HDR display") && !text.contains("ray-tracing") && !text.contains("4K"),
            "{text}"
        );
        assert!(
            text.contains("newer Boxon"),
            "version warning is hardware independent"
        );

        let tiny = import_preset_preview(&p, &cur, Some(4096), true, true).unwrap();
        assert!(
            all(&tiny).contains("6144 MiB") && all(&tiny).contains("4 GB"),
            "{}",
            all(&tiny)
        );
        let unknown = import_preset_preview(&p, &cur, None, true, true).unwrap();
        assert!(
            !all(&unknown).contains("4K"),
            "no VRAM figure, no VRAM warning"
        );
        // Nothing host-local reaches the saved copy.
        let saved = commit_imported_preset(dir.path(), &strong).unwrap();
        let text = std::fs::read_to_string(
            dir.path()
                .join(format!("presets/{}.boxon-preset.toml", saved.id)),
        )
        .unwrap();
        assert!(
            !text.contains("bob") && !text.contains("gpu_selector"),
            "{text}"
        );
    }

    #[test]
    fn values_are_normalized_like_the_launcher_does() {
        let mut p = PortablePreset {
            console_profile: "bogus".to_owned(),
            render_scale: f32::NAN,
            fps_limit: 5_000_000,
            present_mode: "weird".to_owned(),
            output_resolution: "huge".to_owned(),
            scaling_filter: "Bilinear".to_owned(),
            sharpen: 7.0,
            aniso: "2x".to_owned(),
            mip_drop: 9,
            streaming_budget_mb: 99_999,
            shadow_scale: "tiny".to_owned(),
            vrs_mode: "x".to_owned(),
            hdr_mode: "PQ".to_owned(),
            hdr_peak_nits: 1449,
            trigger_haptics: "low".to_owned(),
            controller_lightbar: "nope".to_owned(),
            rumble_gain_db: 99.0,
            refresh_mb: 7,
            ..PortablePreset::default()
        };
        p.normalize();
        assert_eq!(
            (
                p.console_profile.as_str(),
                p.render_scale,
                p.fps_limit,
                p.present_mode.as_str()
            ),
            ("series-x", 0.67, 1000, "immediate")
        );
        assert_eq!(
            (
                p.output_resolution.as_str(),
                p.scaling_filter.as_str(),
                p.sharpen,
                p.aniso.as_str()
            ),
            ("1920x1080", "blit", 1.0, "off")
        );
        assert_eq!(
            (p.mip_drop, p.max_tex_dim, p.streaming_budget_mb, p.shadow_scale.as_str()),
            (3, 0, 16384, "native")
        );
        assert_eq!(
            (
                p.vrs_mode.as_str(),
                p.hdr_mode.as_str(),
                p.hdr_peak_nits,
                p.trigger_haptics.as_str()
            ),
            ("native", "hdr10", 1400, "weak")
        );
        assert_eq!(
            (
                p.controller_lightbar.as_str(),
                p.rumble_gain_db,
                p.refresh_mb
            ),
            ("dynamic", 6.0, 64)
        );
        let again = p.clone();
        p.normalize();
        assert_eq!(p, again, "normalize is idempotent");
        assert_eq!(slugify("  Hello, World!! "), "hello-world");
        assert_eq!(slugify("***"), "preset");
        assert!(is_safe_id("my-1440p") && !is_safe_id("../x") && !is_safe_id("A b"));
    }

    #[test]
    fn auto_streaming_budget_reads_as_a_word() {
        let p: PortablePreset =
            toml::from_str("schema_version = 1\nstreaming_budget_mb = \"auto\"\n").unwrap();
        assert_eq!(p.streaming_budget_mb, 0);
        let text = toml::to_string(&p).unwrap();
        assert_eq!(toml::from_str::<PortablePreset>(&text).unwrap(), p);
    }
}

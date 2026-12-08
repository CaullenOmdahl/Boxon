//! External TOML `TitleProfile` registry keyed by `(title_id, pe_blake3)`.
//!
//! Modeled on Xenia `.patch.toml` / RPCS3 `patch.yml` external patch files:
//! zero target binary RVAs, `.text` slices, hashes, or proprietary metadata are
//! embedded in the repository. Standard GDK and homebrew D3D12.X target
//! binaries run cleanly with `load_profile(...) -> Ok(None)`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current supported `TitleProfile` schema version.
pub const PROFILE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("reading profile {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parsing profile {}: {source}", path.display())]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("invalid profile {}: {reason}", path.display())]
    Invalid { path: PathBuf, reason: String },
}

/// External TOML profile describing optional startup checks and runtime patches
/// for a specific D3D12.X target binary.
#[derive(Debug, Clone, PartialEq)]
pub struct TitleProfile {
    pub schema_version: u32,
    pub label: String,
    pub title_id: Option<u32>,
    pub pe_blake3: Option<String>,
    pub startup: Option<StartupSpec>,
    pub watchdog_patches: Vec<CodePatchSpec>,
    pub descriptor_sites: Vec<DescriptorSiteSpec>,
    pub frame_rate: Option<FrameRateSpec>,
    pub resolution: Option<ResolutionSpec>,
    pub title_patches: Option<TitlePatchSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupSpec {
    pub archive: String,
    pub magic: Option<[u8; 4]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodePatchSpec {
    pub what: String,
    pub rva: usize,
    pub expect: Vec<Option<u8>>,
    pub new: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DescriptorStoreKind {
    #[default]
    SingleSib,
    FourUnrolled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptorSiteSpec {
    pub window_rva: usize,
    pub store_offset: usize,
    pub store_len: usize,
    pub kind: DescriptorStoreKind,
    pub base_reg: u8,
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameRateSiteKind {
    Load,
    SimRate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRateSiteSpec {
    pub rva: usize,
    pub kind: FrameRateSiteKind,
    pub sim_resume_offset: usize,
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRateSpec {
    pub default_fps: u32,
    pub frame_us_rva: Option<usize>,
    pub limiter_on_rva: Option<usize>,
    pub timers: Vec<usize>,
    pub sites: Vec<FrameRateSiteSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteBytesSpec {
    pub rva: usize,
    pub what: String,
    pub prefix_len: usize,
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputSiteSpec {
    pub rva: usize,
    pub what: String,
    pub settings_width_offset: u32,
    pub settings_height_offset: u32,
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolCheckSiteSpec {
    pub rva: usize,
    pub what: String,
    pub jump_byte_offset: usize,
    pub jump_opcode: u8,
    pub patch_len: usize,
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfxScaleSiteSpec {
    pub rva: usize,
    pub what: String,
    pub load_offsets: [usize; 2],
    pub slot_offset: usize,
    pub live_window: [usize; 2],
    pub expect: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolutionSpec {
    pub modes: Vec<(u32, u32)>,
    pub valid_upscaler_kinds: Vec<u32>,
    pub set_screen_size_rva: Option<usize>,
    pub screen_height_rva: Option<usize>,
    pub height_changed_rva: Option<usize>,
    pub upscaler_scale_field_offset: u32,
    pub upscaler_max_field_offset: u32,
    pub ffx_min_scale: f32,
    pub output_site: Option<OutputSiteSpec>,
    pub pool_check_site: Option<PoolCheckSiteSpec>,
    pub own_scale_site: Option<SiteBytesSpec>,
    pub ffx_scale_site: Option<FfxScaleSiteSpec>,
    pub picker_site: Option<SiteBytesSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PickerAobSpec {
    pub what: String,
    pub pattern: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FfxScaleAobSpec {
    pub what: String,
    pub pattern: String,
    pub span: usize,
    pub load_offsets: [usize; 2],
    pub slot_offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TitlePatchSpec {
    pub upscaler_picker: Option<PickerAobSpec>,
    pub ffx_scale: Option<FfxScaleAobSpec>,
}

impl TitleProfile {
    /// Parses and validates a `TitleProfile` from TOML text.
    pub fn from_toml_str(text: &str, path: &Path) -> Result<Self, ProfileError> {
        let raw: RawTitleProfile = toml::from_str(text).map_err(|source| ProfileError::Parse {
            path: path.to_path_buf(),
            source,
        })?;
        raw.into_profile(path)
    }

    /// Reads, parses, and validates a `TitleProfile` from `path`.
    pub fn from_path(path: &Path) -> Result<Self, ProfileError> {
        let text = std::fs::read_to_string(path).map_err(|source| ProfileError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&text, path)
    }

    /// Returns `true` when this profile matches `(title_id, pe_blake3)`.
    pub fn matches(&self, title_id: Option<u32>, pe_blake3: &str) -> bool {
        if let Some(expected_id) = self.title_id
            && title_id != Some(expected_id)
        {
            return false;
        }
        if let Some(expected_hash) = &self.pe_blake3 {
            if !pe_blake3.is_ascii() {
                return false;
            }
            if !pe_blake3
                .as_bytes()
                .get(..expected_hash.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(expected_hash.as_bytes()))
            {
                return false;
            }
        }
        true
    }
}

/// Resolves the default user profiles directory without falling back to any legacy paths.
///
/// Order: `%LOCALAPPDATA%\Boxon\profiles`, else `$XDG_DATA_HOME/boxon/profiles`,
/// else `$HOME/.local/share/boxon/profiles`. If the primary directory does not exist on
/// disk (for example, an unused Wine `LOCALAPPDATA`), returns the first subsequent candidate
/// directory that does exist.
pub fn default_profiles_dir() -> Option<PathBuf> {
    default_profiles_dir_with(|k| std::env::var_os(k).filter(|v| !v.is_empty()))
}

fn default_profiles_dir_with(env: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let dirs = default_profiles_dirs_with(env);
    let first = dirs.first()?.clone();
    if !first.is_dir()
        && let Some(existing) = dirs.iter().skip(1).find(|d| d.is_dir())
    {
        return Some(existing.clone());
    }
    Some(first)
}

fn default_profiles_dirs_with(env: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty());
    let mut dirs = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !dirs.contains(&path) {
            dirs.push(path);
        }
    };
    if let Some(local) = non_empty("LOCALAPPDATA") {
        push_unique(PathBuf::from(local).join("Boxon").join("profiles"));
    }
    if let Some(xdg) = non_empty("XDG_DATA_HOME") {
        push_unique(
            boxon_core::live_config::resolve_host_path(&PathBuf::from(xdg))
                .join("boxon")
                .join("profiles"),
        );
    }
    if let Some(home) = non_empty("HOME") {
        let base = PathBuf::from(home).join(".local").join("share");
        push_unique(
            boxon_core::live_config::resolve_host_path(&base)
                .join("boxon")
                .join("profiles"),
        );
    }
    dirs
}

/// Looks up a matching `TitleProfile` from external profile storage.
///
/// Resolution order:
/// 1. `BOXON_PROFILE_PATH` (file or directory, host-path resolved for Wine/Windows)
/// 2. `BOXON_PROFILES_DIR` (directory, host-path resolved)
/// 3. `%LOCALAPPDATA%\Boxon\profiles`, `$XDG_DATA_HOME/boxon/profiles`,
///    `$HOME/.local/share/boxon/profiles`
///
/// Returns `Ok(None)` cleanly when no profiles directory or matching profile exists.
pub fn load_profile(
    title_id: Option<u32>,
    pe_blake3: &str,
) -> Result<Option<TitleProfile>, ProfileError> {
    load_profile_with(title_id, pe_blake3, |k| {
        let val = match k {
            "BOXON_PROFILE_PATH" | "BOXON_PROFILES_DIR" => boxon_core::env::var_os(k),
            _ => std::env::var_os(k),
        };
        val.filter(|v| !v.is_empty())
    })
}

fn load_profile_with(
    title_id: Option<u32>,
    pe_blake3: &str,
    env: impl Fn(&str) -> Option<OsString>,
) -> Result<Option<TitleProfile>, ProfileError> {
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty());
    if let Some(raw_path) = non_empty("BOXON_PROFILE_PATH") {
        let path = boxon_core::live_config::resolve_host_path(&PathBuf::from(raw_path));
        if path.is_file() {
            let profile = TitleProfile::from_path(&path)?;
            return Ok(profile.matches(title_id, pe_blake3).then_some(profile));
        }
        if path.is_dir() {
            return search_profiles_dir(&path, title_id, pe_blake3);
        }
        tracing::debug!(path = %path.display(), "BOXON_PROFILE_PATH does not exist; continuing without profile");
        return Ok(None);
    }

    if let Some(raw_dir) = non_empty("BOXON_PROFILES_DIR") {
        let dir = boxon_core::live_config::resolve_host_path(&PathBuf::from(raw_dir));
        if dir.is_dir() {
            return search_profiles_dir(&dir, title_id, pe_blake3);
        }
        tracing::debug!(dir = %dir.display(), "BOXON_PROFILES_DIR does not exist; continuing without profile");
        return Ok(None);
    }

    let dirs = default_profiles_dirs_with(non_empty);

    for dir in dirs {
        if dir.is_dir()
            && let Some(found) = search_profiles_dir(&dir, title_id, pe_blake3)?
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

fn search_profiles_dir(
    dir: &Path,
    title_id: Option<u32>,
    pe_blake3: &str,
) -> Result<Option<TitleProfile>, ProfileError> {
    let mut probed = Vec::new();
    if let Some(id) = title_id {
        probed.push(dir.join(format!("{id:08X}.toml")));
        probed.push(dir.join(format!("{id:08x}.toml")));
    }
    if pe_blake3.is_ascii() && pe_blake3.bytes().all(|b| b.is_ascii_hexdigit()) {
        if let Some(prefix_bytes) = pe_blake3.as_bytes().get(..16) {
            let prefix = std::str::from_utf8(prefix_bytes)
                .unwrap_or_default()
                .to_ascii_lowercase();
            probed.push(dir.join(format!("{prefix}.toml")));
        }
        if !pe_blake3.is_empty() {
            let full = pe_blake3.to_ascii_lowercase();
            probed.push(dir.join(format!("{full}.toml")));
        }
    }

    for candidate in &probed {
        if candidate.is_file() {
            match TitleProfile::from_path(candidate) {
                Ok(profile) => {
                    if profile.matches(title_id, pe_blake3) {
                        return Ok(Some(profile));
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        path = %candidate.display(),
                        error = %err,
                        "skipping invalid or unreadable profile"
                    );
                }
            }
        }
    }

    let entries = std::fs::read_dir(dir).map_err(|source| ProfileError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| ProfileError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        if path.is_file()
            && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("toml"))
            && !probed.contains(&path)
        {
            paths.push(path);
        }
    }
    paths.sort();

    for path in paths {
        match TitleProfile::from_path(&path) {
            Ok(profile) => {
                if profile.matches(title_id, pe_blake3) {
                    return Ok(Some(profile));
                }
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "skipping invalid or unreadable profile"
                );
            }
        }
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// Raw TOML schema & flexible deserializers
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTitleProfile {
    schema_version: Option<u32>,
    label: String,
    #[serde(default, deserialize_with = "de_opt_title_id")]
    title_id: Option<u32>,
    pe_blake3: Option<String>,
    startup: Option<RawStartupSpec>,
    #[serde(default)]
    watchdog_patches: Vec<RawCodePatchSpec>,
    #[serde(default)]
    descriptor_sites: Vec<RawDescriptorSiteSpec>,
    frame_rate: Option<RawFrameRateSpec>,
    resolution: Option<RawResolutionSpec>,
    title_patches: Option<RawTitlePatchSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStartupSpec {
    archive: String,
    #[serde(default, deserialize_with = "de_opt_magic")]
    magic: Option<[u8; 4]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCodePatchSpec {
    what: String,
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    #[serde(deserialize_with = "de_masked_bytes")]
    expect: Vec<Option<u8>>,
    #[serde(deserialize_with = "de_hex_bytes")]
    new: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDescriptorSiteSpec {
    #[serde(deserialize_with = "de_usize")]
    window_rva: usize,
    #[serde(deserialize_with = "de_usize")]
    store_offset: usize,
    #[serde(deserialize_with = "de_usize")]
    store_len: usize,
    #[serde(default)]
    kind: DescriptorStoreKind,
    #[serde(default = "default_rbx_reg")]
    base_reg: u8,
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFrameRateSiteSpec {
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    kind: FrameRateSiteKind,
    sim_resume_offset: Option<usize>,
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFrameRateSpec {
    default_fps: Option<u32>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    frame_us_rva: Option<usize>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    limiter_on_rva: Option<usize>,
    #[serde(default, deserialize_with = "de_usize_vec")]
    timers: Vec<usize>,
    #[serde(default)]
    sites: Vec<RawFrameRateSiteSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSiteBytesSpec {
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    what: Option<String>,
    prefix_len: Option<usize>,
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawOutputSiteSpec {
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    what: Option<String>,
    #[serde(deserialize_with = "de_u32")]
    settings_width_offset: u32,
    #[serde(deserialize_with = "de_u32")]
    settings_height_offset: u32,
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPoolCheckSiteSpec {
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    what: Option<String>,
    jump_byte_offset: usize,
    #[serde(default = "default_jmp_opcode", deserialize_with = "de_u8")]
    jump_opcode: u8,
    patch_len: Option<usize>,
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFfxScaleSiteSpec {
    #[serde(deserialize_with = "de_usize")]
    rva: usize,
    what: Option<String>,
    load_offsets: [usize; 2],
    slot_offset: usize,
    live_window: [usize; 2],
    #[serde(deserialize_with = "de_hex_bytes")]
    expect: Vec<u8>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawResolutionSpec {
    #[serde(default)]
    modes: Vec<[u32; 2]>,
    #[serde(default)]
    valid_upscaler_kinds: Vec<u32>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    set_screen_size_rva: Option<usize>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    screen_height_rva: Option<usize>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    height_changed_rva: Option<usize>,
    #[serde(default, deserialize_with = "de_opt_u32")]
    upscaler_scale_field_offset: Option<u32>,
    #[serde(default, deserialize_with = "de_opt_u32")]
    upscaler_max_field_offset: Option<u32>,
    ffx_min_scale: Option<f32>,
    output_site: Option<RawOutputSiteSpec>,
    pool_check_site: Option<RawPoolCheckSiteSpec>,
    own_scale_site: Option<RawSiteBytesSpec>,
    ffx_scale_site: Option<RawFfxScaleSiteSpec>,
    picker_site: Option<RawSiteBytesSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPickerAobSpec {
    what: Option<String>,
    pattern: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFfxScaleAobSpec {
    what: Option<String>,
    pattern: String,
    span: usize,
    load_offsets: [usize; 2],
    slot_offset: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTitlePatchSpec {
    upscaler_picker: Option<RawPickerAobSpec>,
    ffx_scale: Option<RawFfxScaleAobSpec>,
}

fn default_rbx_reg() -> u8 {
    3
}

fn default_jmp_opcode() -> u8 {
    0xeb
}

impl RawTitleProfile {
    fn into_profile(self, path: &Path) -> Result<TitleProfile, ProfileError> {
        let invalid = |reason: String| ProfileError::Invalid {
            path: path.to_path_buf(),
            reason,
        };
        let schema_version = self.schema_version.unwrap_or(PROFILE_SCHEMA_VERSION);
        if schema_version != PROFILE_SCHEMA_VERSION {
            return Err(invalid(format!(
                "unsupported schema_version {schema_version} (expected {PROFILE_SCHEMA_VERSION})"
            )));
        }
        if self.title_id.is_none() && self.pe_blake3.is_none() {
            return Err(invalid(
                "profile must specify at least one of `title_id` or `pe_blake3`".to_owned(),
            ));
        }
        let pe_blake3 = match self.pe_blake3 {
            Some(raw) => {
                let norm = raw.trim().to_ascii_lowercase();
                if norm.len() < 16 || norm.len() > 64 || !norm.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(invalid(
                        "`pe_blake3` must be 16..=64 hexadecimal characters".to_owned(),
                    ));
                }
                Some(norm)
            }
            None => None,
        };

        let startup = self
            .startup
            .map(|s| {
                if s.archive.trim().is_empty() {
                    return Err(invalid("`startup.archive` must not be empty".to_owned()));
                }
                Ok(StartupSpec {
                    archive: s.archive,
                    magic: s.magic,
                })
            })
            .transpose()?;

        let mut watchdog_patches = Vec::with_capacity(self.watchdog_patches.len());
        for p in self.watchdog_patches {
            if p.expect.is_empty() || p.expect.len() != p.new.len() {
                return Err(invalid(format!(
                    "watchdog patch `{}`: expect ({}) and new ({}) lengths must match and be non-empty",
                    p.what,
                    p.expect.len(),
                    p.new.len()
                )));
            }
            watchdog_patches.push(CodePatchSpec {
                what: p.what,
                rva: p.rva,
                expect: p.expect,
                new: p.new,
            });
        }

        let mut descriptor_sites = Vec::with_capacity(self.descriptor_sites.len());
        for d in self.descriptor_sites {
            if d.store_len < 5
                || d.store_offset
                    .checked_add(d.store_len)
                    .is_none_or(|end| end > d.expect.len())
            {
                return Err(invalid(format!(
                    "descriptor site {:#x}: store slice out of bounds of `expect`",
                    d.window_rva
                )));
            }
            if d.kind == DescriptorStoreKind::FourUnrolled && (d.base_reg >= 16 || d.base_reg == 4)
            {
                return Err(invalid(format!(
                    "descriptor site {:#x}: invalid `base_reg` {}",
                    d.window_rva, d.base_reg
                )));
            }
            descriptor_sites.push(DescriptorSiteSpec {
                window_rva: d.window_rva,
                store_offset: d.store_offset,
                store_len: d.store_len,
                kind: d.kind,
                base_reg: d.base_reg,
                expect: d.expect,
            });
        }

        let frame_rate = self
            .frame_rate
            .map(|fr| {
                let mut sites = Vec::with_capacity(fr.sites.len());
                for s in fr.sites {
                    let sim_resume_offset = s.sim_resume_offset.unwrap_or(20);
                    match s.kind {
                        FrameRateSiteKind::Load if s.expect.len() < 6 => {
                            return Err(invalid(format!(
                                "frame_rate load site {:#x}: `expect` must be at least 6 bytes",
                                s.rva
                            )));
                        }
                        FrameRateSiteKind::SimRate
                            if sim_resume_offset < 14 || sim_resume_offset > s.expect.len() =>
                        {
                            return Err(invalid(format!(
                                "frame_rate sim_rate site {:#x}: invalid `sim_resume_offset` {sim_resume_offset}",
                                s.rva
                            )));
                        }
                        _ => {}
                    }
                    sites.push(FrameRateSiteSpec {
                        rva: s.rva,
                        kind: s.kind,
                        sim_resume_offset,
                        expect: s.expect,
                    });
                }
                Ok(FrameRateSpec {
                    default_fps: fr.default_fps.unwrap_or(30),
                    frame_us_rva: fr.frame_us_rva,
                    limiter_on_rva: fr.limiter_on_rva,
                    timers: fr.timers,
                    sites,
                })
            })
            .transpose()?;

        let resolution = self
            .resolution
            .map(|res| {
                if let Some(pool) = &res.pool_check_site {
                    let patch_len = pool.patch_len.unwrap_or_else(|| pool.expect.len().saturating_sub(1));
                    if patch_len == 0
                        || patch_len > pool.expect.len()
                        || pool.jump_byte_offset >= patch_len
                    {
                        return Err(invalid(
                            "resolution `pool_check_site` offsets are out of bounds".to_owned(),
                        ));
                    }
                }
                if let Some(own) = &res.own_scale_site {
                    let prefix_len = own.prefix_len.unwrap_or(6);
                    if own.expect.len() < 5
                        || prefix_len
                            .checked_add(4)
                            .is_none_or(|end| end > own.expect.len())
                    {
                        return Err(invalid(
                            "resolution `own_scale_site` `expect`/`prefix_len` out of bounds"
                                .to_owned(),
                        ));
                    }
                }
                if let Some(ffx) = &res.ffx_scale_site {
                    let [win_start, win_end] = ffx.live_window;
                    if win_end.checked_sub(win_start).is_none_or(|len| len < 14)
                        || win_end > ffx.expect.len()
                        || ffx
                            .slot_offset
                            .checked_add(4)
                            .is_none_or(|end| end > ffx.expect.len())
                        || ffx
                            .load_offsets
                            .iter()
                            .any(|&l| l.checked_add(8).is_none_or(|end| end > ffx.expect.len()))
                    {
                        return Err(invalid(
                            "resolution `ffx_scale_site` offsets are out of bounds".to_owned(),
                        ));
                    }
                }
                if res.output_site.is_some()
                    && (res.set_screen_size_rva.is_none()
                        || res.screen_height_rva.is_none()
                        || res.height_changed_rva.is_none())
                {
                    return Err(invalid(
                        "`resolution.output_site` requires `set_screen_size_rva`, `screen_height_rva`, and `height_changed_rva`"
                            .to_owned(),
                    ));
                }
                let ffx_min_scale = match res.ffx_min_scale {
                    Some(v) if !v.is_finite() => {
                        return Err(invalid("`resolution.ffx_min_scale` must be finite".to_owned()));
                    }
                    Some(v) => v.clamp(0.5, 1.0),
                    None => 0.67,
                };
                Ok(ResolutionSpec {
                    modes: res.modes.into_iter().map(|[w, h]| (w, h)).collect(),
                    valid_upscaler_kinds: res.valid_upscaler_kinds,
                    set_screen_size_rva: res.set_screen_size_rva,
                    screen_height_rva: res.screen_height_rva,
                    height_changed_rva: res.height_changed_rva,
                    upscaler_scale_field_offset: res.upscaler_scale_field_offset.unwrap_or(0x90),
                    upscaler_max_field_offset: res.upscaler_max_field_offset.unwrap_or(0x94),
                    ffx_min_scale,
                    output_site: res.output_site.map(|o| OutputSiteSpec {
                        rva: o.rva,
                        what: o
                            .what
                            .unwrap_or_else(|| "settings' output size applied".to_owned()),
                        settings_width_offset: o.settings_width_offset,
                        settings_height_offset: o.settings_height_offset,
                        expect: o.expect,
                    }),
                    pool_check_site: res.pool_check_site.map(|p| {
                        let patch_len = p.patch_len.unwrap_or_else(|| p.expect.len().saturating_sub(1));
                        PoolCheckSiteSpec {
                            rva: p.rva,
                            what: p
                                .what
                                .unwrap_or_else(|| "back buffer pool check".to_owned()),
                            jump_byte_offset: p.jump_byte_offset,
                            jump_opcode: p.jump_opcode,
                            patch_len,
                            expect: p.expect,
                        }
                    }),
                    own_scale_site: res.own_scale_site.map(|s| SiteBytesSpec {
                        rva: s.rva,
                        what: s
                            .what
                            .unwrap_or_else(|| "upscaler render scale".to_owned()),
                        prefix_len: s.prefix_len.unwrap_or(6),
                        expect: s.expect,
                    }),
                    ffx_scale_site: res.ffx_scale_site.map(|f| FfxScaleSiteSpec {
                        rva: f.rva,
                        what: f.what.unwrap_or_else(|| "FidelityFX render scale".to_owned()),
                        load_offsets: f.load_offsets,
                        slot_offset: f.slot_offset,
                        live_window: f.live_window,
                        expect: f.expect,
                    }),
                    picker_site: res.picker_site.map(|p| SiteBytesSpec {
                        rva: p.rva,
                        what: p.what.unwrap_or_else(|| "upscaler picker".to_owned()),
                        prefix_len: p.prefix_len.unwrap_or(0),
                        expect: p.expect,
                    }),
                })
            })
            .transpose()?;

        let title_patches = self
            .title_patches
            .map(|tp| {
                if let Some(ffx) = &tp.ffx_scale
                    && (ffx
                        .slot_offset
                        .checked_add(4)
                        .is_none_or(|end| end > ffx.span)
                        || ffx
                            .load_offsets
                            .iter()
                            .any(|&l| l.checked_add(8).is_none_or(|end| end > ffx.span)))
                {
                    return Err(invalid(
                        "`title_patches.ffx_scale` offsets exceed `span`".to_owned(),
                    ));
                }
                Ok(TitlePatchSpec {
                    upscaler_picker: tp.upscaler_picker.map(|p| PickerAobSpec {
                        what: p.what.unwrap_or_else(|| "upscaler picker".to_owned()),
                        pattern: p.pattern,
                    }),
                    ffx_scale: tp.ffx_scale.map(|f| FfxScaleAobSpec {
                        what: f.what.unwrap_or_else(|| "FidelityFX render scale".to_owned()),
                        pattern: f.pattern,
                        span: f.span,
                        load_offsets: f.load_offsets,
                        slot_offset: f.slot_offset,
                    }),
                })
            })
            .transpose()?;

        Ok(TitleProfile {
            schema_version,
            label: self.label,
            title_id: self.title_id,
            pe_blake3,
            startup,
            watchdog_patches,
            descriptor_sites,
            frame_rate,
            resolution,
            title_patches,
        })
    }
}

fn parse_u64_flexible(value: &toml::Value) -> Result<u64, String> {
    match value {
        toml::Value::Integer(i) => u64::try_from(*i).map_err(|_| format!("negative integer {i}")),
        toml::Value::String(s) => {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("invalid hex `{trimmed}`"));
                }
                u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex `{trimmed}`: {e}"))
            } else {
                if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(format!("invalid integer `{trimmed}`"));
                }
                trimmed
                    .parse::<u64>()
                    .map_err(|e| format!("invalid integer `{trimmed}`: {e}"))
            }
        }
        other => Err(format!("expected integer or hex string, got {other:?}")),
    }
}

fn de_opt_title_id<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    let Some(val) = Option::<toml::Value>::deserialize(d)? else {
        return Ok(None);
    };
    let n = match val {
        toml::Value::Integer(i) => u32::try_from(i).map_err(de::Error::custom)?,
        toml::Value::String(s) => {
            let trimmed = s.trim();
            let hex = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .unwrap_or(trimmed);
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(de::Error::custom(format!("invalid hex title_id `{trimmed}`")));
            }
            u32::from_str_radix(hex, 16).map_err(de::Error::custom)?
        }
        other => {
            return Err(de::Error::custom(format!(
                "title_id must be hex string or integer, got {other:?}"
            )));
        }
    };
    Ok(Some(n))
}

fn de_usize<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    let val = toml::Value::deserialize(d)?;
    let n = parse_u64_flexible(&val).map_err(de::Error::custom)?;
    usize::try_from(n).map_err(de::Error::custom)
}

fn de_opt_usize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    let Some(val) = Option::<toml::Value>::deserialize(d)? else {
        return Ok(None);
    };
    let n = parse_u64_flexible(&val).map_err(de::Error::custom)?;
    usize::try_from(n).map(Some).map_err(de::Error::custom)
}

fn de_usize_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<usize>, D::Error> {
    let vals = Vec::<toml::Value>::deserialize(d)?;
    vals.into_iter()
        .map(|v| {
            let n = parse_u64_flexible(&v).map_err(de::Error::custom)?;
            usize::try_from(n).map_err(de::Error::custom)
        })
        .collect()
}

fn de_u32<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    let val = toml::Value::deserialize(d)?;
    let n = parse_u64_flexible(&val).map_err(de::Error::custom)?;
    u32::try_from(n).map_err(de::Error::custom)
}

fn de_opt_u32<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    let Some(val) = Option::<toml::Value>::deserialize(d)? else {
        return Ok(None);
    };
    let n = parse_u64_flexible(&val).map_err(de::Error::custom)?;
    u32::try_from(n).map(Some).map_err(de::Error::custom)
}

fn de_u8<'de, D: Deserializer<'de>>(d: D) -> Result<u8, D::Error> {
    let val = toml::Value::deserialize(d)?;
    let n = parse_u64_flexible(&val).map_err(de::Error::custom)?;
    u8::try_from(n).map_err(de::Error::custom)
}

fn de_hex_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    let val = toml::Value::deserialize(d)?;
    match val {
        toml::Value::String(s) => parse_hex_byte_string(&s).map_err(de::Error::custom),
        toml::Value::Array(arr) => arr
            .into_iter()
            .map(|v| {
                let n = parse_u64_flexible(&v).map_err(de::Error::custom)?;
                u8::try_from(n).map_err(de::Error::custom)
            })
            .collect(),
        other => Err(de::Error::custom(format!(
            "expected hex string or byte array, got {other:?}"
        ))),
    }
}

fn de_masked_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Option<u8>>, D::Error> {
    let val = toml::Value::deserialize(d)?;
    match val {
        toml::Value::String(s) => parse_masked_byte_string(&s).map_err(de::Error::custom),
        toml::Value::Array(arr) => arr
            .into_iter()
            .map(|v| match v {
                toml::Value::String(tok) if matches!(tok.trim(), "?" | "??") => Ok(None),
                other => {
                    let n = parse_u64_flexible(&other).map_err(de::Error::custom)?;
                    u8::try_from(n).map(Some).map_err(de::Error::custom)
                }
            })
            .collect(),
        other => Err(de::Error::custom(format!(
            "expected masked hex pattern or array, got {other:?}"
        ))),
    }
}

fn de_opt_magic<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[u8; 4]>, D::Error> {
    let Some(val) = Option::<toml::Value>::deserialize(d)? else {
        return Ok(None);
    };
    let bytes = match val {
        toml::Value::String(s) => {
            if s.len() == 4 && !s.starts_with("0x") {
                s.as_bytes().to_vec()
            } else {
                parse_hex_byte_string(&s).map_err(de::Error::custom)?
            }
        }
        toml::Value::Array(arr) => arr
            .into_iter()
            .map(|v| {
                let n = parse_u64_flexible(&v).map_err(de::Error::custom)?;
                u8::try_from(n).map_err(de::Error::custom)
            })
            .collect::<Result<Vec<u8>, _>>()?,
        other => {
            return Err(de::Error::custom(format!(
                "magic must be 4-char ASCII, hex string, or 4-byte array, got {other:?}"
            )));
        }
    };
    let magic: [u8; 4] = bytes
        .try_into()
        .map_err(|_| de::Error::custom("`startup.magic` must be exactly 4 bytes"))?;
    Ok(Some(magic))
}

fn parse_hex_byte_string(s: &str) -> Result<Vec<u8>, String> {
    let clean: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let clean = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
        .unwrap_or(&clean);
    if !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid hex byte string `{s}`"));
    }
    if !clean.len().is_multiple_of(2) {
        return Err(format!("odd number of hex digits in `{s}`"));
    }
    (0..clean.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&clean[i..i + 2], 16)
                .map_err(|e| format!("invalid hex byte `{}`: {e}", &clean[i..i + 2]))
        })
        .collect()
}

fn parse_masked_byte_string(s: &str) -> Result<Vec<Option<u8>>, String> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        if matches!(tok, "?" | "??") {
            out.push(None);
        } else if tok.len() == 2 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            let b = u8::from_str_radix(tok, 16)
                .map_err(|e| format!("invalid hex byte `{tok}`: {e}"))?;
            out.push(Some(b));
        } else {
            return Err(format!("masked byte token `{tok}` must be 2 hex digits or ??"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYNTH_HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn synthetic_profile_toml() -> &'static str {
        r#"
schema_version = 1
label = "Homebrew Demo 0.1"
title_id = "00001234"
pe_blake3 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

[startup]
archive = "assets/pack0.bin"
magic = "DEMO"

[[watchdog_patches]]
what = "synthetic watchdog skip"
rva = 0x1000
expect = "48 8B ?? ?? ?? ?? ?? 90"
new = "EB 06 90 90 90 90 90 90"

[[descriptor_sites]]
window_rva = 0x2000
store_offset = 6
store_len = 5
kind = "single_sib"
expect = "81 E1 E0 7F 00 00 C5 FC 11 04 31"

[frame_rate]
default_fps = 60
frame_us_rva = 0x8000
limiter_on_rva = 0x8010
timers = [0x9000, 0x9020]

[[frame_rate.sites]]
rva = 0x3000
kind = "load"
expect = "8B 87 20 00 00 00 89 05 00 00 00 00"

[resolution]
modes = [[1280, 720], [1920, 1080]]
valid_upscaler_kinds = [1, 2]
set_screen_size_rva = 0x4000
screen_height_rva = 0x8100
height_changed_rva = 0x4100
upscaler_scale_field_offset = 0x20
upscaler_max_field_offset = 0x24
ffx_min_scale = 0.65

[resolution.own_scale_site]
rva = 0x5000
prefix_len = 6
expect = "C7 81 20 00 00 00 00 00 80 3F"

[title_patches.upscaler_picker]
what = "synthetic picker"
pattern = "48 83 EC 28 ?? ?? C3"

[title_patches.ffx_scale]
what = "synthetic scale"
pattern = "90 90 C5 FA 10 05 ?? ?? ?? ?? 90 90 C5 FA 10 05 ?? ?? ?? ?? CC CC CC CC"
span = 24
load_offsets = [2, 12]
slot_offset = 20
"#
    }

    #[test]
    fn parses_synthetic_profile_and_matches_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("00001234.toml");
        std::fs::write(&path, synthetic_profile_toml()).unwrap();

        let profile = TitleProfile::from_path(&path).unwrap();
        assert_eq!(profile.label, "Homebrew Demo 0.1");
        assert_eq!(profile.title_id, Some(0x1234));
        assert!(profile.matches(Some(0x1234), SYNTH_HASH));
        assert!(profile.matches(Some(0x1234), &SYNTH_HASH.to_ascii_uppercase()));
        assert!(!profile.matches(Some(0x9999), SYNTH_HASH));
        assert!(!profile.matches(None, SYNTH_HASH));
        assert!(!profile.matches(Some(0x1234), "ffffffffffffffffffffffffffffffff"));

        let startup = profile.startup.as_ref().unwrap();
        assert_eq!(startup.archive, "assets/pack0.bin");
        assert_eq!(startup.magic, Some(*b"DEMO"));
        assert_eq!(profile.watchdog_patches[0].rva, 0x1000);
        assert_eq!(profile.watchdog_patches[0].expect[2], None);
        assert_eq!(profile.descriptor_sites[0].kind, DescriptorStoreKind::SingleSib);
        assert_eq!(profile.frame_rate.as_ref().unwrap().default_fps, 60);
        assert_eq!(
            profile.resolution.as_ref().unwrap().modes,
            vec![(1280, 720), (1920, 1080)]
        );
    }

    #[test]
    fn returns_none_when_profiles_dir_missing_or_empty() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("does-not-exist");
        let found = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "BOXON_PROFILES_DIR" => Some(missing.as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(found.is_none());

        let empty = tempfile::tempdir().unwrap();
        let found = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "BOXON_PROFILES_DIR" => Some(empty.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(found.is_none());
    }

    #[test]
    fn loads_profile_by_title_id_and_prefix_and_override() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("custom-name.toml");
        std::fs::write(&file, synthetic_profile_toml()).unwrap();

        // Directory scan picks up `custom-name.toml`.
        let found = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "BOXON_PROFILES_DIR" => Some(dir.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(found.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));

        // Mismatched hash returns Ok(None).
        let mismatch = load_profile_with(Some(0x1234), &"a".repeat(64), |k| match k {
            "BOXON_PROFILES_DIR" => Some(dir.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(mismatch.is_none());

        // Direct BOXON_PROFILE_PATH file override works.
        let by_file = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "BOXON_PROFILE_PATH" => Some(file.as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(by_file.is_some());
    }

    #[test]
    fn default_profiles_dir_never_falls_back_to_victory() {
        let win = default_profiles_dir_with(|k| match k {
            "LOCALAPPDATA" => Some(OsString::from(r"C:\Users\Test\AppData\Local")),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            win,
            PathBuf::from(r"C:\Users\Test\AppData\Local")
                .join("Boxon")
                .join("profiles")
        );

        let xdg = default_profiles_dir_with(|k| match k {
            "XDG_DATA_HOME" => Some(OsString::from("/tmp/xdg-data")),
            "HOME" => Some(OsString::from("/tmp/home")),
            _ => None,
        })
        .unwrap();
        assert!(xdg.ends_with(Path::new("boxon/profiles")) || xdg.ends_with(Path::new(r"boxon\profiles")));

        let home = default_profiles_dir_with(|k| match k {
            "HOME" => Some(OsString::from("/home/tester")),
            _ => None,
        })
        .unwrap();
        assert!(
            home.ends_with(Path::new(".local/share/boxon/profiles"))
                || home.ends_with(Path::new(r".local\share\boxon\profiles"))
        );
    }

    #[test]
    fn rejects_malformed_or_unsupported_profiles() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.toml");
        std::fs::write(&bad, "schema_version = 99\nlabel = \"x\"\ntitle_id = \"00000001\"\n")
            .unwrap();
        assert!(matches!(
            TitleProfile::from_path(&bad),
            Err(ProfileError::Invalid { .. })
        ));

        std::fs::write(&bad, "not = [valid toml").unwrap();
        assert!(matches!(
            TitleProfile::from_path(&bad),
            Err(ProfileError::Parse { .. })
        ));
    }

    #[test]
    fn load_profile_resolves_default_user_directories() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        const KEYS: [&str; 5] = [
            "BOXON_PROFILE_PATH",
            "BOXON_PROFILES_DIR",
            "LOCALAPPDATA",
            "XDG_DATA_HOME",
            "HOME",
        ];

        struct EnvGuard(Vec<(&'static str, Option<OsString>)>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                for (k, v) in &self.0 {
                    // SAFETY: guarded by `ENV_LOCK` for test serialization.
                    unsafe {
                        match v {
                            Some(val) => std::env::set_var(k, val),
                            None => std::env::remove_var(k),
                        }
                    }
                }
            }
        }

        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved: Vec<_> = KEYS.iter().map(|&k| (k, std::env::var_os(k))).collect();
        let _restore = EnvGuard(saved);

        let clear_all = || {
            for k in KEYS {
                // SAFETY: guarded by `ENV_LOCK` for test serialization.
                unsafe { std::env::remove_var(k) };
            }
        };

        // 1. $HOME/.local/share/boxon/profiles
        clear_all();
        let home_root = tempfile::tempdir().unwrap();
        let home_profiles = home_root.path().join(".local").join("share").join("boxon").join("profiles");
        std::fs::create_dir_all(&home_profiles).unwrap();
        std::fs::write(home_profiles.join("00001234.toml"), synthetic_profile_toml()).unwrap();
        // SAFETY: guarded by `ENV_LOCK` for test serialization.
        unsafe { std::env::set_var("HOME", home_root.path()) };
        let from_home = load_profile(Some(0x1234), SYNTH_HASH).unwrap();
        assert_eq!(from_home.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));

        // 2. $XDG_DATA_HOME/boxon/profiles takes precedence over $HOME
        clear_all();
        let xdg_root = tempfile::tempdir().unwrap();
        let xdg_profiles = xdg_root.path().join("boxon").join("profiles");
        std::fs::create_dir_all(&xdg_profiles).unwrap();
        std::fs::write(xdg_profiles.join("00001234.toml"), synthetic_profile_toml()).unwrap();
        // SAFETY: guarded by `ENV_LOCK` for test serialization.
        unsafe {
            std::env::set_var("HOME", home_root.path());
            std::env::set_var("XDG_DATA_HOME", xdg_root.path());
        }
        let from_xdg = load_profile(Some(0x1234), SYNTH_HASH).unwrap();
        assert_eq!(from_xdg.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));

        // 3. %LOCALAPPDATA%\Boxon\profiles takes precedence over $XDG_DATA_HOME and $HOME
        clear_all();
        let local_root = tempfile::tempdir().unwrap();
        let local_profiles = local_root.path().join("Boxon").join("profiles");
        std::fs::create_dir_all(&local_profiles).unwrap();
        std::fs::write(local_profiles.join("00001234.toml"), synthetic_profile_toml()).unwrap();
        // SAFETY: guarded by `ENV_LOCK` for test serialization.
        unsafe {
            std::env::set_var("HOME", home_root.path());
            std::env::set_var("XDG_DATA_HOME", xdg_root.path());
            std::env::set_var("LOCALAPPDATA", local_root.path());
        }
        let from_local = load_profile(Some(0x1234), SYNTH_HASH).unwrap();
        assert_eq!(from_local.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));
    }

    #[test]
    fn wine_empty_localappdata_does_not_shadow_host_home_profiles() {
        let home_root = tempfile::tempdir().unwrap();
        let home_profiles = home_root.path().join(".local").join("share").join("boxon").join("profiles");
        std::fs::create_dir_all(&home_profiles).unwrap();
        std::fs::write(home_profiles.join("00001234.toml"), synthetic_profile_toml()).unwrap();

        // Case A: Wine LOCALAPPDATA exists as a root dir, but Boxon/profiles does not exist inside it.
        let wine_local_missing = tempfile::tempdir().unwrap();
        let env_missing = |k: &str| match k {
            "LOCALAPPDATA" => Some(wine_local_missing.path().as_os_str().to_os_string()),
            "HOME" => Some(home_root.path().as_os_str().to_os_string()),
            _ => None,
        };
        assert_eq!(default_profiles_dir_with(env_missing).as_deref(), Some(home_profiles.as_path()));
        let found_missing = load_profile_with(Some(0x1234), SYNTH_HASH, env_missing).unwrap();
        assert_eq!(found_missing.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));

        // Case B: Wine LOCALAPPDATA/Boxon/profiles exists as an empty dir; load_profile still falls through to HOME.
        let wine_local_empty = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(wine_local_empty.path().join("Boxon").join("profiles")).unwrap();
        let env_empty = |k: &str| match k {
            "LOCALAPPDATA" => Some(wine_local_empty.path().as_os_str().to_os_string()),
            "HOME" => Some(home_root.path().as_os_str().to_os_string()),
            _ => None,
        };
        let found_empty = load_profile_with(Some(0x1234), SYNTH_HASH, env_empty).unwrap();
        assert_eq!(found_empty.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));
    }

    #[test]
    fn empty_xdg_data_home_falls_through_to_home_profiles() {
        let home_root = tempfile::tempdir().unwrap();
        let home_profiles = home_root.path().join(".local").join("share").join("boxon").join("profiles");
        std::fs::create_dir_all(&home_profiles).unwrap();
        std::fs::write(home_profiles.join("00001234.toml"), synthetic_profile_toml()).unwrap();

        let xdg_root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(xdg_root.path().join("boxon").join("profiles")).unwrap();

        let found = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "XDG_DATA_HOME" => Some(xdg_root.path().as_os_str().to_os_string()),
            "HOME" => Some(home_root.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(found.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));
    }

    #[test]
    fn search_profiles_dir_skips_broken_or_future_profiles() {
        let dir = tempfile::tempdir().unwrap();
        let broken = dir.path().join("broken.toml");
        std::fs::write(&broken, "not = [valid toml").unwrap();
        std::fs::write(
            dir.path().join("future.toml"),
            "schema_version = 99\nlabel = \"future\"\ntitle_id = \"00007777\"\n",
        )
        .unwrap();
        // Corrupt candidate matching probed `<title_id>.toml` should also be skipped
        // so a valid fallback profile in the same directory can still match.
        std::fs::write(dir.path().join("00001234.toml"), "not = [valid toml").unwrap();
        std::fs::write(dir.path().join("z_valid.toml"), synthetic_profile_toml()).unwrap();

        let env = |k: &str| match k {
            "BOXON_PROFILES_DIR" => Some(dir.path().as_os_str().to_os_string()),
            _ => None,
        };

        // Unmatched target returns Ok(None) despite broken.toml and future.toml.
        assert!(load_profile_with(Some(0x9999), &"b".repeat(64), env).unwrap().is_none());

        // Valid target still loads despite broken.toml, future.toml, and corrupt 00001234.toml.
        let found = load_profile_with(Some(0x1234), SYNTH_HASH, env).unwrap();
        assert_eq!(found.as_ref().map(|p| p.label.as_str()), Some("Homebrew Demo 0.1"));

        // Direct BOXON_PROFILE_PATH pointing at broken.toml still returns Err.
        let direct_err = load_profile_with(Some(0x1234), SYNTH_HASH, |k| match k {
            "BOXON_PROFILE_PATH" => Some(broken.as_os_str().to_os_string()),
            _ => None,
        });
        assert!(matches!(direct_err, Err(ProfileError::Parse { .. })));
    }

    #[test]
    fn non_ascii_pe_blake3_does_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("valid.toml"), synthetic_profile_toml()).unwrap();
        let profile = TitleProfile::from_path(&dir.path().join("valid.toml")).unwrap();

        // Byte 16 splits the 2-byte UTF-8 character 'é' (bytes 15..17).
        let non_ascii_hash = "0123456789abcdeéf0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(!profile.matches(Some(0x1234), non_ascii_hash));

        let found = load_profile_with(Some(0x1234), non_ascii_hash, |k| match k {
            "BOXON_PROFILES_DIR" => Some(dir.path().as_os_str().to_os_string()),
            _ => None,
        })
        .unwrap();
        assert!(found.is_none());
    }

    #[test]
    fn rejects_non_finite_ffx_min_scale() {
        let base = "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[resolution]\n";
        for bad_val in ["nan", "inf", "-inf"] {
            let toml_text = format!("{base}ffx_min_scale = {bad_val}\n");
            assert!(
                matches!(
                    TitleProfile::from_toml_str(&toml_text, Path::new("nan.toml")),
                    Err(ProfileError::Invalid { .. })
                ),
                "expected Invalid for ffx_min_scale = {bad_val}"
            );
        }
    }

    #[test]
    fn rejects_plus_sign_in_hex_and_integer_fields() {
        let cases = [
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"+1234\"\n",
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"0x+1234\"\n",
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[[watchdog_patches]]\nwhat = \"w\"\nrva = \"+8\"\nexpect = \"90\"\nnew = \"90\"\n",
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[[watchdog_patches]]\nwhat = \"w\"\nrva = \"0x+8\"\nexpect = \"90\"\nnew = \"90\"\n",
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[[watchdog_patches]]\nwhat = \"w\"\nrva = 0x10\nexpect = \"+8\"\nnew = \"90\"\n",
            "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[[watchdog_patches]]\nwhat = \"w\"\nrva = 0x10\nexpect = \"90\"\nnew = \"+8\"\n",
        ];
        for toml_text in cases {
            assert!(
                matches!(
                    TitleProfile::from_toml_str(toml_text, Path::new("plus.toml")),
                    Err(ProfileError::Parse { .. })
                ),
                "expected Parse error for:\n{toml_text}"
            );
        }
    }

    #[test]
    fn rejects_incomplete_output_site_rvas() {
        let header = "schema_version = 1\nlabel = \"x\"\ntitle_id = \"00001234\"\n[resolution]\n";
        let site = "[resolution.output_site]\nrva = 0x100\nsettings_width_offset = 0x10\nsettings_height_offset = 0x14\nexpect = \"90 90\"\n";

        let missing_set = format!("{header}screen_height_rva = 0x200\nheight_changed_rva = 0x300\n{site}");
        let missing_height = format!("{header}set_screen_size_rva = 0x100\nheight_changed_rva = 0x300\n{site}");
        let missing_changed = format!("{header}set_screen_size_rva = 0x100\nscreen_height_rva = 0x200\n{site}");
        for text in [missing_set, missing_height, missing_changed] {
            assert!(matches!(
                TitleProfile::from_toml_str(&text, Path::new("out.toml")),
                Err(ProfileError::Invalid { .. })
            ));
        }

        let complete = format!(
            "{header}set_screen_size_rva = 0x100\nscreen_height_rva = 0x200\nheight_changed_rva = 0x300\n{site}"
        );
        assert!(TitleProfile::from_toml_str(&complete, Path::new("out.toml")).is_ok());
    }

    #[test]
    fn rejects_usize_max_offsets_without_overflow() {
        let path = Path::new("max.toml");
        let base = || RawTitleProfile {
            schema_version: Some(1),
            label: "max".to_owned(),
            title_id: Some(1),
            pe_blake3: None,
            startup: None,
            watchdog_patches: Vec::new(),
            descriptor_sites: Vec::new(),
            frame_rate: None,
            resolution: None,
            title_patches: None,
        };

        let mut own = base();
        own.resolution = Some(RawResolutionSpec {
            modes: Vec::new(),
            valid_upscaler_kinds: Vec::new(),
            set_screen_size_rva: None,
            screen_height_rva: None,
            height_changed_rva: None,
            upscaler_scale_field_offset: None,
            upscaler_max_field_offset: None,
            ffx_min_scale: None,
            output_site: None,
            pool_check_site: None,
            own_scale_site: Some(RawSiteBytesSpec {
                rva: 0x100,
                what: None,
                prefix_len: Some(usize::MAX),
                expect: vec![0x90; 10],
            }),
            ffx_scale_site: None,
            picker_site: None,
        });
        assert!(matches!(own.into_profile(path), Err(ProfileError::Invalid { .. })));

        let mut ffx = base();
        ffx.resolution = Some(RawResolutionSpec {
            modes: Vec::new(),
            valid_upscaler_kinds: Vec::new(),
            set_screen_size_rva: None,
            screen_height_rva: None,
            height_changed_rva: None,
            upscaler_scale_field_offset: None,
            upscaler_max_field_offset: None,
            ffx_min_scale: None,
            output_site: None,
            pool_check_site: None,
            own_scale_site: None,
            ffx_scale_site: Some(RawFfxScaleSiteSpec {
                rva: 0x100,
                what: None,
                load_offsets: [usize::MAX, 0],
                slot_offset: usize::MAX,
                live_window: [0, usize::MAX],
                expect: vec![0x90; 32],
            }),
            picker_site: None,
        });
        assert!(matches!(ffx.into_profile(path), Err(ProfileError::Invalid { .. })));

        let mut tp = base();
        tp.title_patches = Some(RawTitlePatchSpec {
            upscaler_picker: None,
            ffx_scale: Some(RawFfxScaleAobSpec {
                what: None,
                pattern: "90 90".to_owned(),
                span: 32,
                load_offsets: [usize::MAX, 0],
                slot_offset: usize::MAX,
            }),
        });
        assert!(matches!(tp.into_profile(path), Err(ProfileError::Invalid { .. })));
    }
}

//! Launch-time `plugins.lock.json` schema (`PluginLockfile`), keybind collision detector, and
//! Wine PE64 guest path translation (`guest_visible_path`).
//!
//! # Ownership & Threading
//! All lockfile models ([`PluginLockfile`], [`LockedPlugin`], [`LockedEntrypoint`],
//! [`EffectiveKeybind`], [`KeybindConflictWarning`]) are self-contained owned values
//! (`Clone + Send + Sync`) safe for concurrent sharing across loader and UI threads.
//!
//! # Dataflow
//! [`crate::resolver::resolve_plugins_to_lockfile`] populates [`PluginLockfile`] with `"VANILLA"`
//! or `"MODDED"` state, a canonical `state_sha256` fingerprint, and keybind collision warnings
//! computed via [`detect_keybind_conflicts`]. Inside Wine PE64 (`cfg!(windows)`), guest consumers
//! call [`guest_visible_path`] (or [`LockedEntrypoint::guest_resolved_path`]) to map Unix `/home/...`
//! paths to `Z:\home\...`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use semver::Version;
use serde::{Deserialize, Serialize};

use crate::archive::sha256_hex;
use crate::manifest::{
    CompatStatus, EntrypointKind, EntrypointPlane, LoadStage, Permissions, PluginAbi,
    SCHEMA_VERSION_V1,
};

/// Overall runtime modification state recorded in `plugins.lock.json` and crash reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PluginState {
    /// Zero plugins enabled for this title launch.
    #[serde(rename = "VANILLA")]
    Vanilla,
    /// One or more plugins enabled for this title launch.
    #[serde(rename = "MODDED")]
    Modded,
}

/// Effective keyboard and gamepad binding for one plugin action after applying profile overrides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveKeybind {
    /// Plugin-local action ID.
    pub id: String,
    /// UI display label.
    pub label: String,
    /// Active keyboard chord (empty if unbound).
    pub key: String,
    /// Manifest default keyboard chord.
    pub default_key: String,
    /// Active gamepad chord, if bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord_gamepad: Option<String>,
    /// Manifest default gamepad chord, if declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_chord_gamepad: Option<String>,
    /// Optional action description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Single plugin action participating in a [`KeybindConflictWarning`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindClaimant {
    /// Plugin identifier.
    pub plugin_id: String,
    /// Plugin-local keybind action ID.
    pub action_id: String,
    /// Human-readable action label.
    pub label: String,
}

/// Warning emitted when multiple enabled plugins bind the same keyboard or gamepad chord.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindConflictWarning {
    /// `"keyboard"` or `"gamepad"`.
    pub input_kind: String,
    /// Normalized uppercase chord string (e.g. `"F4"`, `"L3+R3"`).
    pub binding: String,
    /// Ordered list of plugin actions claiming `binding`.
    pub claimants: Vec<KeybindClaimant>,
}

/// Resolved per-slot entrypoint written into `plugins.lock.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedEntrypoint {
    /// Slot name within the plugin.
    pub slot: String,
    /// Entrypoint payload kind (`native`, `patch`, `vfs_loose`, `vfs_pack`).
    pub kind: EntrypointKind,
    /// Binary ABI tag (`xmp-c11-v1`, `vise-v1.1`, `raw-pe-dll`, `none`).
    pub abi: PluginAbi,
    /// Execution plane (`guest`, `host`, `portable`).
    pub plane: EntrypointPlane,
    /// Archive-relative path inside `install_dir`.
    pub relative_path: String,
    /// Host filesystem path to the extracted entrypoint file.
    pub resolved_path: PathBuf,
    /// Verified lowercase 64-hex SHA-256 digest.
    pub sha256: String,
    /// Winning slot priority.
    pub priority: i32,
}

impl LockedEntrypoint {
    /// Returns `self.resolved_path` mapped for the active execution environment via [`guest_visible_path`].
    pub fn guest_resolved_path(&self) -> PathBuf {
        guest_visible_path(&self.resolved_path)
    }
}

/// Resolved plugin record inside [`PluginLockfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LockedPlugin {
    /// Reverse-DNS plugin ID.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Resolved semantic version.
    pub version: Version,
    /// Lifecycle execution stage.
    pub stage: LoadStage,
    /// Evaluated compatibility status (`compatible` or `untested`).
    pub compat_status: CompatStatus,
    /// Immutable store extraction directory (`store/<id>@<version>`).
    pub install_dir: PathBuf,
    /// Isolated writable per-title plugin data directory (`data/<title_id>/<id>`).
    pub data_dir: PathBuf,
    /// Granted capability permissions.
    pub permissions: Permissions,
    /// Winning per-slot entrypoints for the target runner.
    pub entrypoints: Vec<LockedEntrypoint>,
    /// Effective settings (manifest defaults overlaid with title profile overrides).
    pub settings: BTreeMap<String, serde_json::Value>,
    /// Effective keybinds (manifest defaults overlaid with title profile overrides).
    pub keybinds: Vec<EffectiveKeybind>,
}

impl LockedPlugin {
    /// Returns `self.install_dir` mapped for Wine PE64 guests when running on Windows (`Z:\...`).
    pub fn guest_install_dir(&self) -> PathBuf {
        guest_visible_path(&self.install_dir)
    }

    /// Returns `self.data_dir` mapped for Wine PE64 guests when running on Windows (`Z:\...`).
    pub fn guest_data_dir(&self) -> PathBuf {
        guest_visible_path(&self.data_dir)
    }
}

/// Launch-time `plugins.lock.json` (`schema_version = "1.0"`) consumed by `boxon-loader` and `boxon-hle`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginLockfile {
    /// Lockfile schema version (`"1.0"`).
    pub schema_version: String,
    /// Target title ID (e.g. `"00000001"`).
    pub title_id: String,
    /// Optional title version string at resolution time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_version: Option<String>,
    /// `"VANILLA"` when `plugins` is empty, `"MODDED"` otherwise.
    pub plugin_state: PluginState,
    /// Deterministic 64-hex SHA-256 over the resolved plugin graph, hashes, settings, and keybinds.
    pub state_sha256: String,
    /// Topologically ordered enabled plugins.
    pub plugins: Vec<LockedPlugin>,
    /// Non-blocking keybind collision warnings across enabled plugins.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keybind_warnings: Vec<KeybindConflictWarning>,
}

impl PluginLockfile {
    /// Serializes this lockfile to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserializes a [`PluginLockfile`] from JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }
}

/// Converts a POSIX absolute path (`/home/...`) to a Wine `Z:\home\...` path string.
/// Returns `None` if `raw` does not begin with a single POSIX root `'/'`.
pub fn unix_to_wine_z_path_str(raw: &str) -> Option<String> {
    if !raw.starts_with('/') || raw.starts_with("//") {
        return None;
    }
    let rest = raw.trim_start_matches('/');
    if rest.is_empty() {
        Some("Z:\\".to_string())
    } else {
        Some(format!("Z:\\{}", rest.replace('/', "\\")))
    }
}

/// Maps a filesystem path from `plugins.lock.json` into a path visible inside the current process.
///
/// When compiled for Windows/Wine PE64 (`cfg!(windows)`), a host Unix path such as `/home/user/...`
/// is automatically translated to `Z:\home\user\...`. On native Unix hosts, `path` is returned as-is.
pub fn guest_visible_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str()
            && let Some(mapped) = unix_to_wine_z_path_str(s)
        {
            return PathBuf::from(mapped);
        }
    }
    path.to_path_buf()
}

/// Detects keyboard and gamepad chord collisions across a slice of `(plugin_id, effective_keybinds)` pairs.
pub fn detect_keybind_conflicts(
    enabled_binds: &[(String, Vec<EffectiveKeybind>)],
) -> Vec<KeybindConflictWarning> {
    let mut kb_map: BTreeMap<String, Vec<KeybindClaimant>> = BTreeMap::new();
    let mut gp_map: BTreeMap<String, Vec<KeybindClaimant>> = BTreeMap::new();

    for (plugin_id, binds) in enabled_binds {
        for kb in binds {
            if let Some(norm) = normalize_chord(&kb.key) {
                kb_map.entry(norm).or_default().push(KeybindClaimant {
                    plugin_id: plugin_id.clone(),
                    action_id: kb.id.clone(),
                    label: kb.label.clone(),
                });
            }
            if let Some(gp) = kb.chord_gamepad.as_deref().and_then(normalize_chord) {
                gp_map.entry(gp).or_default().push(KeybindClaimant {
                    plugin_id: plugin_id.clone(),
                    action_id: kb.id.clone(),
                    label: kb.label.clone(),
                });
            }
        }
    }

    let mut warnings = Vec::new();
    for (kind, map) in [("keyboard", kb_map), ("gamepad", gp_map)] {
        for (binding, claimants) in map {
            let distinct: BTreeSet<&str> = claimants.iter().map(|c| c.plugin_id.as_str()).collect();
            if distinct.len() > 1 {
                warnings.push(KeybindConflictWarning {
                    input_kind: kind.to_string(),
                    binding,
                    claimants,
                });
            }
        }
    }
    warnings
}

pub(crate) fn compute_lockfile_sha256(
    title_id: &str,
    game_version: Option<&str>,
    state: PluginState,
    plugins: &[LockedPlugin],
) -> String {
    #[derive(Serialize)]
    struct CanonicalEp<'a> {
        slot: &'a str,
        kind: &'a EntrypointKind,
        abi: &'a PluginAbi,
        plane: EntrypointPlane,
        relative_path: &'a str,
        sha256: &'a str,
    }
    #[derive(Serialize)]
    struct CanonicalPlugin<'a> {
        id: &'a str,
        version: &'a Version,
        stage: LoadStage,
        entrypoints: Vec<CanonicalEp<'a>>,
        settings: &'a BTreeMap<String, serde_json::Value>,
        keybinds: &'a [EffectiveKeybind],
    }
    #[derive(Serialize)]
    struct CanonicalPayload<'a> {
        schema_version: &'static str,
        title_id: &'a str,
        game_version: Option<&'a str>,
        state: PluginState,
        plugins: Vec<CanonicalPlugin<'a>>,
    }

    let payload = CanonicalPayload {
        schema_version: SCHEMA_VERSION_V1,
        title_id,
        game_version,
        state,
        plugins: plugins
            .iter()
            .map(|p| CanonicalPlugin {
                id: &p.id,
                version: &p.version,
                stage: p.stage,
                entrypoints: p
                    .entrypoints
                    .iter()
                    .map(|e| CanonicalEp {
                        slot: &e.slot,
                        kind: &e.kind,
                        abi: &e.abi,
                        plane: e.plane,
                        relative_path: &e.relative_path,
                        sha256: &e.sha256,
                    })
                    .collect(),
                settings: &p.settings,
                keybinds: &p.keybinds,
            })
            .collect(),
    };
    let json = serde_json::to_vec(&payload).expect("canonical lockfile serialization cannot fail");
    sha256_hex(&json)
}

fn normalize_chord(raw: &str) -> Option<String> {
    let parts: Vec<String> = raw
        .split('+')
        .map(|p| p.trim().to_ascii_uppercase())
        .filter(|p| !p.is_empty())
        .collect();
    (!parts.is_empty()).then(|| parts.join("+"))
}

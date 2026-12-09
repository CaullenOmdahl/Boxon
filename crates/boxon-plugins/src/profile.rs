//! Per-title plugin profile (`profiles/<title_id>/plugins.toml`), setting/keybind override
//! merging, and title inventory view models (`TitlePluginsView`).
//!
//! # Ownership & Threading
//! [`TitlePluginProfile`], [`KeybindOverride`], [`TitlePluginEntry`], and [`TitlePluginsView`] are
//! self-contained owned values (`Clone + Send + Sync`) with no shared mutable state.
//!
//! # Dataflow
//! [`crate::store::PluginStore`] deserializes `profiles/<title_id>/plugins.toml` into
//! [`TitlePluginProfile`], merges overrides on top of [`crate::manifest::Manifest`] defaults via
//! [`merge_settings`] and [`merge_keybinds`], and assembles [`TitlePluginsView`] for UI/CLI layers.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

use semver::Version;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::lockfile::{EffectiveKeybind, KeybindConflictWarning};
use crate::manifest::{CompatReport, KeybindSpec, Manifest, Permissions};

/// User override for a single plugin keybind inside `profiles/<title_id>/plugins.toml`.
///
/// Deserializes from either a shorthand keyboard chord string (`"F5"`) or a full table
/// (`{ key = "F5", chord_gamepad = "L3+R3" }`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct KeybindOverride {
    /// Overridden keyboard chord (`Some("")` explicitly unbinds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Overridden gamepad chord (`Some("")` explicitly unbinds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord_gamepad: Option<String>,
}

impl<'de> Deserialize<'de> for KeybindOverride {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct OverrideVisitor;
        impl<'de> Visitor<'de> for OverrideVisitor {
            type Value = KeybindOverride;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a keybind string or { key = ..., chord_gamepad = ... } table")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(KeybindOverride {
                    key: Some(v.to_string()),
                    chord_gamepad: None,
                })
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut key = None;
                let mut chord_gamepad = None;
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "key" => key = map.next_value()?,
                        "chord_gamepad" => chord_gamepad = map.next_value()?,
                        _ => {
                            let _: toml::Value = map.next_value()?;
                        }
                    }
                }
                Ok(KeybindOverride { key, chord_gamepad })
            }
        }
        deserializer.deserialize_any(OverrideVisitor)
    }
}

/// Per-title configuration persisted at `profiles/<title_id>/plugins.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TitlePluginProfile {
    /// Enabled plugin IDs (e.g. `["acme.camera-mod", "acme.hud-toggle"]`).
    #[serde(default)]
    pub enabled: Vec<String>,
    /// Optional explicit version pins (`plugin_id -> version`) when multiple versions are stored.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned_versions: BTreeMap<String, Version>,
    /// Per-plugin setting overrides (`plugin_id -> { setting_key -> value }`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub settings: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    /// Per-plugin keybind overrides (`plugin_id -> { bind_id -> override }`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keybinds: BTreeMap<String, BTreeMap<String, KeybindOverride>>,
}

/// Rich per-plugin presentation entry returned by [`crate::store::PluginStore::list_for_title`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TitlePluginEntry {
    /// Package identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Installed semantic version.
    pub version: Version,
    /// Whether this exact `(id, version)` is currently enabled for the title.
    pub enabled: bool,
    /// Immutable extraction directory in `store/`.
    pub install_dir: PathBuf,
    /// Isolated writable per-title data directory (`data/<title_id>/<id>`).
    pub data_dir: PathBuf,
    /// Full validated manifest.
    pub manifest: Manifest,
    /// Evaluated compatibility report for the title and runner.
    pub compatibility: CompatReport,
    /// Requested capability flags.
    pub permissions: Permissions,
    /// Effective keybinds after applying title profile overrides.
    pub keybinds: Vec<EffectiveKeybind>,
    /// Keybind collision warnings involving this plugin (when enabled).
    pub keybind_warnings: Vec<KeybindConflictWarning>,
    /// Parsed `config.schema.json` (or `manifest.settings.schema`) if bundled.
    pub config_schema: Option<serde_json::Value>,
    /// Effective settings map (manifest defaults overlaid with title profile overrides).
    pub effective_settings: BTreeMap<String, serde_json::Value>,
}

/// Complete title-scoped plugin inventory returned by [`crate::store::PluginStore::list_for_title`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TitlePluginsView {
    /// Canonical title ID.
    pub title_id: String,
    /// Optional title build version evaluated.
    pub game_version: Option<String>,
    /// All installed plugins annotated with title state.
    pub plugins: Vec<TitlePluginEntry>,
    /// All active keybind collision warnings across enabled plugins.
    pub keybind_warnings: Vec<KeybindConflictWarning>,
}

/// Overlays per-title user `overrides` onto `defaults`, returning the effective settings map.
pub fn merge_settings(
    defaults: &BTreeMap<String, serde_json::Value>,
    overrides: Option<&BTreeMap<String, serde_json::Value>>,
) -> BTreeMap<String, serde_json::Value> {
    let mut out = defaults.clone();
    if let Some(ov) = overrides {
        for (k, v) in ov {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

/// Overlays per-title user [`KeybindOverride`]s onto manifest [`KeybindSpec`] defaults.
pub fn merge_keybinds(
    specs: &[KeybindSpec],
    overrides: Option<&BTreeMap<String, KeybindOverride>>,
) -> Vec<EffectiveKeybind> {
    specs
        .iter()
        .map(|spec| {
            let ov = overrides.and_then(|m| m.get(&spec.id));
            let key = ov
                .and_then(|o| o.key.clone())
                .unwrap_or_else(|| spec.default.clone());
            let chord_gamepad = match ov.and_then(|o| o.chord_gamepad.as_ref()) {
                Some(s) if s.is_empty() => None,
                Some(s) => Some(s.clone()),
                None => spec.chord_gamepad.clone(),
            };
            EffectiveKeybind {
                id: spec.id.clone(),
                label: spec.label.clone(),
                key,
                default_key: spec.default.clone(),
                chord_gamepad,
                default_chord_gamepad: spec.chord_gamepad.clone(),
                description: spec.description.clone(),
            }
        })
        .collect()
}

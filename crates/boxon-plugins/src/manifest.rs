//! XMP v1.0 (`manifest.toml`) schema, deserializers, and structural validation.
//!
//! # Ownership & Threading
//! All types in this module are owned, immutable-by-convention value types (`Clone + Send + Sync`)
//! with zero global state or interior mutability.
//!
//! # Dataflow
//! Raw `manifest.toml` UTF-8 text is parsed via [`Manifest::from_toml_str`], structurally validated
//! via [`Manifest::validate`], and evaluated against a [`RunnerContext`] via
//! [`Manifest::evaluate_compatibility`] or consumed by [`crate::resolver`] during lockfile generation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use semver::{Version, VersionReq};
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};
use thiserror::Error;

use crate::archive::validate_archive_path;
pub use crate::compat::{CompatReport, CompatStatus, RunnerContext};
use crate::compat::{evaluate_manifest_compatibility, matches_entrypoint};

/// Supported XMP manifest schema version.
pub const SCHEMA_VERSION_V1: &str = "1.0";

/// Errors produced when parsing or validating an XMP `manifest.toml`.
#[derive(Debug, Error)]
pub enum ManifestError {
    /// Underlying TOML syntax or type error.
    #[error("failed to parse manifest.toml: {0}")]
    TomlParse(#[from] toml::de::Error),
    /// Unsupported `schema_version` field.
    #[error("unsupported manifest schema_version '{found}' (expected '{SCHEMA_VERSION_V1}')")]
    UnsupportedSchemaVersion {
        /// Version string encountered in `manifest.toml`.
        found: String,
    },
    /// Invalid reverse-DNS package identifier.
    #[error(
        "invalid package.id '{0}': must be non-empty ASCII [a-zA-Z0-9._-] without '..' or path separators"
    )]
    InvalidPackageId(String),
    /// Required string field was empty or whitespace-only.
    #[error("manifest field '{0}' must not be empty")]
    EmptyField(&'static str),
    /// Duplicate keybind identifier within `[[keybinds]]`.
    #[error("duplicate keybind id '{0}' in manifest")]
    DuplicateKeybindId(String),
    /// Invalid entrypoint or schema archive-relative path.
    #[error("invalid archive path '{path}': {reason}")]
    InvalidPath {
        /// Offending relative path string.
        path: String,
        /// Validation failure description.
        reason: String,
    },
    /// Malformed hexadecimal SHA-256 digest.
    #[error("invalid sha256 '{value}' on {context}: expected 64 hex characters")]
    InvalidSha256 {
        /// Context describing which field failed validation.
        context: String,
        /// Offending digest string.
        value: String,
    },
}

/// Top-level XMP v1.0 `manifest.toml` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Schema version string; must equal `"1.0"`.
    pub schema_version: String,
    /// Core package identity and descriptive metadata.
    pub package: PackageMeta,
    /// Runner, graphics API, ABI, and title compatibility constraints.
    #[serde(default)]
    pub compatibility: Compatibility,
    /// Hard plugin dependencies (`plugin_id -> semver requirement`).
    #[serde(default)]
    pub dependencies: BTreeMap<String, VersionReq>,
    /// Soft dependencies (`plugin_id -> semver requirement`); ordered before this plugin when enabled.
    #[serde(default)]
    pub optional_dependencies: BTreeMap<String, VersionReq>,
    /// Mutually exclusive plugins (`plugin_id -> semver requirement`, or list of plugin IDs).
    #[serde(default, deserialize_with = "deserialize_req_map_or_list")]
    pub conflicts: BTreeMap<String, VersionReq>,
    /// Execution stage and relative topological ordering hints.
    #[serde(default)]
    pub load_order: LoadOrder,
    /// Capability flags requested by the plugin.
    #[serde(default)]
    pub permissions: Permissions,
    /// Declarative keyboard and gamepad keybind definitions.
    #[serde(default)]
    pub keybinds: Vec<KeybindSpec>,
    /// Platform- and slot-tagged binary, patch, or VFS entrypoints.
    #[serde(default)]
    pub entrypoints: Vec<Entrypoint>,
    /// Declarative user settings schema reference and default values.
    #[serde(default)]
    pub settings: SettingsSpec,
}

impl Manifest {
    /// Parses an XMP `manifest.toml` string and runs full structural validation.
    pub fn from_toml_str(raw: &str) -> Result<Self, ManifestError> {
        let manifest: Self = toml::from_str(raw)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serializes this manifest into pretty-printed TOML.
    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    /// Validates schema version, package identifier, paths, keybinds, and SHA-256 digests.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema_version.trim() != SCHEMA_VERSION_V1 {
            return Err(ManifestError::UnsupportedSchemaVersion {
                found: self.schema_version.clone(),
            });
        }
        if !is_valid_plugin_id(&self.package.id) {
            return Err(ManifestError::InvalidPackageId(self.package.id.clone()));
        }
        if self.package.name.trim().is_empty() {
            return Err(ManifestError::EmptyField("package.name"));
        }
        for title in &self.compatibility.titles {
            if title.title_id.trim().is_empty() {
                return Err(ManifestError::EmptyField("compatibility.titles[].title_id"));
            }
            for digest in &title.image_sha256 {
                if !is_valid_sha256_hex(digest) {
                    return Err(ManifestError::InvalidSha256 {
                        context: format!("compatibility.titles[{}].image_sha256", title.title_id),
                        value: digest.clone(),
                    });
                }
            }
        }
        let mut seen_binds = BTreeSet::new();
        for kb in &self.keybinds {
            if kb.id.trim().is_empty() {
                return Err(ManifestError::EmptyField("keybinds[].id"));
            }
            if kb.label.trim().is_empty() {
                return Err(ManifestError::EmptyField("keybinds[].label"));
            }
            if !seen_binds.insert(kb.id.clone()) {
                return Err(ManifestError::DuplicateKeybindId(kb.id.clone()));
            }
        }
        for ep in &self.entrypoints {
            if ep.slot.trim().is_empty() {
                return Err(ManifestError::EmptyField("entrypoints[].slot"));
            }
            validate_archive_path(&ep.path).map_err(|e| ManifestError::InvalidPath {
                path: ep.path.clone(),
                reason: e.to_string(),
            })?;
            if !is_valid_sha256_hex(&ep.sha256) {
                return Err(ManifestError::InvalidSha256 {
                    context: format!("entrypoints[{}].sha256", ep.path),
                    value: ep.sha256.clone(),
                });
            }
        }
        if let Some(schema_path) = &self.settings.schema {
            validate_archive_path(schema_path).map_err(|e| ManifestError::InvalidPath {
                path: schema_path.clone(),
                reason: e.to_string(),
            })?;
        }
        Ok(())
    }

    /// Evaluates compatibility of this manifest against a concrete [`RunnerContext`].
    pub fn evaluate_compatibility(&self, ctx: &RunnerContext) -> CompatReport {
        evaluate_manifest_compatibility(self, ctx)
    }
}

/// `[package]` metadata section of an XMP manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageMeta {
    /// Reverse-DNS unique identifier (e.g. `"acme.camera-mod"`).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Semantic version of the package.
    pub version: Version,
    /// SPDX license expression.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Package authors or maintainers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authors: Vec<String>,
    /// Short single-line summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Source repository URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repository: Option<String>,
    /// Project homepage URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homepage: Option<String>,
    /// UI filter/tag categories.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub categories: Vec<String>,
    /// Optional metadata update feed URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update_url: Option<String>,
}

/// `[compatibility]` constraints section of an XMP manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Compatibility {
    /// Required plugin ABI version range (e.g. `"^1.0"`) or ABI identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_abi: Option<String>,
    /// Required host/guest graphics API (e.g. `"any"`, `"vulkan"`, `"d3d12_swapchain"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_graphics_api: Option<String>,
    /// Supported runner names and version constraints.
    #[serde(default, deserialize_with = "deserialize_req_map_or_list")]
    pub runners: BTreeMap<String, VersionReq>,
    /// Title-level compatibility declarations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub titles: Vec<TitleCompatibility>,
}

/// Per-title compatibility entry inside `[compatibility].titles`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TitleCompatibility {
    /// Canonical title identifier (e.g. `"00000001"`) or `"*"` for universal plugins.
    pub title_id: String,
    /// Tested title versions or semver ranges.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub game_versions: Vec<String>,
    /// Tested executable SHA-256 digests (accepts a single string or an array in TOML).
    #[serde(
        default,
        deserialize_with = "deserialize_string_or_vec",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub image_sha256: Vec<String>,
}

/// Lifecycle execution stage for plugin initialization and patching.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum LoadStage {
    /// Runs before the guest PE image is finalized/relocated (declarative patches & VFS mounts).
    PreLoader,
    /// Runs after the PE image is mapped and imports resolved, prior to `TargetEntry`.
    #[default]
    PostLoader,
    /// Runs immediately after engine/runtime core initialization completes.
    PostInit,
    /// Runs dynamically during steady-state execution.
    Runtime,
}

/// `[load_order]` stage and relative ordering hints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadOrder {
    /// Execution stage in the loader lifecycle.
    #[serde(default)]
    pub stage: LoadStage,
    /// Plugin IDs that should load *after* this plugin when both are enabled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub before: Vec<String>,
    /// Plugin IDs that should load *before* this plugin when both are enabled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<String>,
}

/// `[permissions]` capability flags declared by an XMP package.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Permissions {
    /// Allows patching guest code or read-only data pages.
    #[serde(default)]
    pub memory_patch: bool,
    /// Allows invoking guest engine functions through the native invoker bridge.
    #[serde(default)]
    pub native_invoker: bool,
    /// Allows reading or intercepting keyboard, mouse, or gamepad input.
    #[serde(default)]
    pub input_capture: bool,
    /// Allows drawing overlay UI layers.
    #[serde(default)]
    pub overlay_ui: bool,
    /// Allows querying or adjusting display/HDR output parameters.
    #[serde(default)]
    pub display_hdr: bool,
    /// Allows overriding loose files in the virtual filesystem.
    #[serde(default)]
    pub vfs_loose_file: bool,
    /// Allows overriding entries inside packed archive containers.
    #[serde(default)]
    pub vfs_pack_entry: bool,
    /// Allows mutating title save data or co-save state.
    #[serde(default)]
    pub save_mutation: bool,
    /// Allows outbound or local network socket access.
    #[serde(default)]
    pub network: bool,
    /// Allows accessing host filesystem paths outside `plugin_data_dir`.
    #[serde(default)]
    pub host_fs: bool,
}

impl Permissions {
    /// Returns the canonical snake_case names of all permissions set to `true`.
    pub fn granted_list(&self) -> Vec<&'static str> {
        [
            (self.memory_patch, "memory_patch"),
            (self.native_invoker, "native_invoker"),
            (self.input_capture, "input_capture"),
            (self.overlay_ui, "overlay_ui"),
            (self.display_hdr, "display_hdr"),
            (self.vfs_loose_file, "vfs_loose_file"),
            (self.vfs_pack_entry, "vfs_pack_entry"),
            (self.save_mutation, "save_mutation"),
            (self.network, "network"),
            (self.host_fs, "host_fs"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect()
    }
}

/// `[[keybinds]]` action binding specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybindSpec {
    /// Plugin-local action identifier (e.g. `"toggle_freecam"`).
    pub id: String,
    /// Human-readable label shown in the keybind configuration UI.
    pub label: String,
    /// Default keyboard key or chord (e.g. `"F4"`, `"Ctrl+Shift+C"`).
    #[serde(default)]
    pub default: String,
    /// Optional default gamepad chord (e.g. `"L3+R3"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chord_gamepad: Option<String>,
    /// Optional longer tooltip description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Execution plane for an [`Entrypoint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum EntrypointPlane {
    /// Executes inside the guest address space (e.g. PE64 DLL under Boxon/Wine).
    #[default]
    Guest,
    /// Executes natively in the host runner process (e.g. Linux ELF64 shared library).
    Host,
    /// Architecture-neutral declarative payload (TOML memory patches, VFS assets).
    Portable,
}

/// Kind of payload referenced by an [`Entrypoint`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum EntrypointKind {
    /// Native shared library (`.dll` or `.so`).
    Native,
    /// Declarative TOML binary patch set (`patches/*.toml`).
    Patch,
    /// Virtual filesystem loose-file directory or mapping.
    VfsLoose,
    /// Virtual filesystem pack entry override bundle.
    VfsPack,
    /// Forward-compatible custom entrypoint kind.
    Custom(String),
}

impl EntrypointKind {
    /// Canonical string representation stored in TOML/JSON.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Native => "native",
            Self::Patch => "patch",
            Self::VfsLoose => "vfs_loose",
            Self::VfsPack => "vfs_pack",
            Self::Custom(s) => s.as_str(),
        }
    }
}

impl From<&str> for EntrypointKind {
    fn from(raw: &str) -> Self {
        match raw.trim() {
            "native" | "dll" | "native_dll" | "shared_lib" => Self::Native,
            "patch" | "patches" | "declarative_patch" | "toml_patch" => Self::Patch,
            "vfs_loose" | "vfs" | "loose_files" => Self::VfsLoose,
            "vfs_pack" | "pack_override" => Self::VfsPack,
            other => Self::Custom(other.to_string()),
        }
    }
}

impl Serialize for EntrypointKind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for EntrypointKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(|s| Self::from(s.as_str()))
    }
}

/// Binary ABI contract declared by an [`Entrypoint`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum PluginAbi {
    /// XMP C11 v1 host/guest table ABI (requires `xmp_plugin_init` export).
    XmpC11V1,
    /// VISE v1.1 compatibility ABI (requires `vise_plugin_init` export).
    ViseV1_1,
    /// Standard Win32 PE64 DLL initialized via `DllMain` without custom export requirement.
    RawPeDll,
    /// No binary ABI (used by declarative `patch` and `vfs_*` entrypoints).
    #[default]
    None,
    /// Forward-compatible custom ABI tag.
    Custom(String),
}

impl PluginAbi {
    /// Canonical string representation stored in TOML/JSON.
    pub fn as_str(&self) -> &str {
        match self {
            Self::XmpC11V1 => "xmp-c11-v1",
            Self::ViseV1_1 => "vise-v1.1",
            Self::RawPeDll => "raw-pe-dll",
            Self::None => "none",
            Self::Custom(s) => s.as_str(),
        }
    }
}

impl From<&str> for PluginAbi {
    fn from(raw: &str) -> Self {
        match raw.trim() {
            "" | "none" | "declarative-toml" | "portable" => Self::None,
            "xmp-c11-v1" => Self::XmpC11V1,
            "vise-v1.1" => Self::ViseV1_1,
            "raw-pe-dll" => Self::RawPeDll,
            other => Self::Custom(other.to_string()),
        }
    }
}

impl Serialize for PluginAbi {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for PluginAbi {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(|s| Self::from(s.as_str()))
    }
}

fn default_slot() -> String {
    "main".to_string()
}

/// `[[entrypoints]]` multi-platform artifact selector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entrypoint {
    /// Logical slot name; at most one winning entrypoint is selected per slot.
    #[serde(default = "default_slot")]
    pub slot: String,
    /// Payload kind (`native`, `patch`, `vfs_loose`, `vfs_pack`).
    pub kind: EntrypointKind,
    /// ABI contract for native entrypoints (`xmp-c11-v1`, `vise-v1.1`, `raw-pe-dll`, `none`).
    #[serde(default)]
    pub abi: PluginAbi,
    /// Execution plane (`guest`, `host`, `portable`).
    #[serde(default)]
    pub plane: EntrypointPlane,
    /// Target binary formats (e.g. `["pe-x86_64"]`, `["elf-x86_64"]`, `["portable"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<String>,
    /// Platform or graphics tags (e.g. `["windows-x86_64", "vulkan"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub platforms: Vec<String>,
    /// Compatible runner names (empty means any runner).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runners: Vec<String>,
    /// Selection priority within the same `slot` (higher value wins).
    #[serde(default)]
    pub priority: i32,
    /// Normalized relative path inside the `.xmp` archive.
    pub path: String,
    /// Expected lowercase 64-hex SHA-256 digest of the artifact at `path`.
    pub sha256: String,
}

impl Entrypoint {
    /// Checks whether this entrypoint can run under `ctx`, returning a specificity score on match.
    pub fn matches_context(&self, ctx: &RunnerContext) -> Option<i32> {
        matches_entrypoint(self, ctx)
    }
}

/// `[settings]` configuration schema reference and default key-value map.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SettingsSpec {
    /// Optional path to a JSON Schema file inside the `.xmp` archive (e.g. `"config.schema.json"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// Default setting values merged underneath per-title user overrides.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub defaults: BTreeMap<String, serde_json::Value>,
}

/// Returns `true` if `id` is a safe plugin or profile identifier (`[a-zA-Z0-9._-]`, no `..`).
pub fn is_valid_plugin_id(id: &str) -> bool {
    !id.is_empty()
        && !id.starts_with('.')
        && !id.ends_with('.')
        && !id.starts_with('-')
        && !id.contains("..")
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Returns `true` if `s` is an exact 64-character ASCII hexadecimal digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn deserialize_string_or_vec<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    struct StrOrVec;
    impl<'de> Visitor<'de> for StrOrVec {
        type Value = Vec<String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a string or list of strings")
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(vec![v.to_string()])
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(item) = seq.next_element::<String>()? {
                out.push(item);
            }
            Ok(out)
        }
    }
    d.deserialize_any(StrOrVec)
}

fn deserialize_req_map_or_list<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, VersionReq>, D::Error> {
    struct MapOrList;
    impl<'de> Visitor<'de> for MapOrList {
        type Value = BTreeMap<String, VersionReq>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map of id -> semver requirement or a list of ids")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut out = BTreeMap::new();
            while let Some((k, v)) = map.next_entry::<String, VersionReq>()? {
                out.insert(k, v);
            }
            Ok(out)
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some(item) = seq.next_element::<String>()? {
                out.insert(item, VersionReq::STAR);
            }
            Ok(out)
        }
    }
    d.deserialize_any(MapOrList)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn sample_manifest_toml(gfx: &str) -> String {
        format!(
            r#"
schema_version = "1.0"

[package]
id = "acme.camera-mod"
name = "Camera Utilities"
version = "1.2.0"
license = "MIT"
authors = ["Acme Dev"]
summary = "Synthetic camera adjustment plugin"
categories = ["camera", "utility"]

[compatibility]
plugin_abi = "^1.0"
requires_graphics_api = "{gfx}"
runners = {{ boxon = ">=0.1.0" }}

[[compatibility.titles]]
title_id = "00000001"
game_versions = ["1.0.0", "1.1.0"]
image_sha256 = "{SAMPLE_SHA}"

[dependencies]
"acme.core-lib" = "^1.0"

[conflicts]
"acme.legacy-cam" = "*"

[load_order]
stage = "post_init"
after = ["acme.core-lib"]

[permissions]
memory_patch = true
input_capture = true

[[keybinds]]
id = "toggle_cam"
label = "Toggle Free Camera"
default = "F4"
chord_gamepad = "L3+R3"

[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
platforms = ["windows-x86_64", "vulkan"]
priority = 10
path = "bin/camera_mod.dll"
sha256 = "{SAMPLE_SHA}"

[settings]
schema = "config.schema.json"

[settings.defaults]
fov = 90.0
smooth = true
"#
        )
    }

    #[test]
    fn parses_full_v1_manifest_and_evaluates_compatibility() {
        let m = Manifest::from_toml_str(&sample_manifest_toml("vulkan")).expect("valid manifest");
        assert_eq!(m.package.id, "acme.camera-mod");
        assert_eq!(m.load_order.stage, LoadStage::PostInit);
        assert_eq!(
            m.permissions.granted_list(),
            vec!["memory_patch", "input_capture"]
        );

        let mut ctx = RunnerContext::boxon_default().with_title("00000001", Some("1.0.0"));
        ctx.image_sha256 = Some(SAMPLE_SHA.to_string());
        let report = m.evaluate_compatibility(&ctx);
        assert_eq!(report.status, CompatStatus::Compatible);

        let untested_ctx = ctx.with_title("00000001", Some("2.0.0"));
        assert_eq!(
            m.evaluate_compatibility(&untested_ctx).status,
            CompatStatus::Untested
        );

        let other_title_ctx = ctx.with_title("00000002", Some("1.0.0"));
        assert_eq!(
            m.evaluate_compatibility(&other_title_ctx).status,
            CompatStatus::Incompatible
        );
    }

    #[test]
    fn d3d12_swapchain_requirement_is_incompatible_on_vulkan_runner() {
        let raw = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.swapchain-overlay"
name = "Swapchain Overlay"
version = "0.1.0"
[compatibility]
requires_graphics_api = "d3d12_swapchain"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "raw-pe-dll"
plane = "guest"
targets = ["pe-x86_64"]
path = "bin/overlay.dll"
sha256 = "{SAMPLE_SHA}"
"#
        );
        let m = Manifest::from_toml_str(&raw).expect("valid manifest");
        let ctx = RunnerContext::boxon_default();
        let report = m.evaluate_compatibility(&ctx);
        assert_eq!(report.status, CompatStatus::Incompatible);
        assert!(
            report
                .reasons
                .iter()
                .any(|r| r.contains("d3d12_swapchain") && r.contains("vulkan"))
        );
    }
}

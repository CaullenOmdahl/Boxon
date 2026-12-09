//! Local XMP plugin store (`store/`), per-title profiles (`profiles/`), isolated plugin data
//! (`data/`), atomic installation, title view queries, and lockfile orchestration.
//!
//! # Ownership & Threading
//! [`PluginStore`] holds only an owned root `PathBuf` (`Clone + Send + Sync`). Filesystem mutations
//! (`install_xmp`, `save_profile`, `resolve_and_write_lockfile`) stage writes into sibling temporary
//! files or directories inside the target filesystem and atomically rename them into place.
//!
//! # Dataflow
//! ```text
//! .xmp file ──► PluginStore::install_xmp (manifest + SHA-256 + PE64/ELF64 lint + patch check)
//!                   └──► <data_dir>/plugins/store/<id>@<version>/
//! <data_dir>/plugins/profiles/<title_id>/plugins.toml
//!                   ├──► PluginStore::list_for_title ──► TitlePluginsView (UI / CLI)
//!                   └──► PluginStore::resolve_lockfile ──► PluginLockfile (plugins.lock.json)
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use semver::Version;
use tempfile::{Builder as TempBuilder, NamedTempFile};
use thiserror::Error;

use crate::archive::{ArchiveError, XmpArchive, validate_archive_path};
use crate::linter::{LintFinding, lint_entrypoint_binary};
use crate::manifest::{
    EntrypointKind, Manifest, ManifestError, PluginAbi, RunnerContext, is_valid_plugin_id,
};
use crate::patch::{PatchError, PatchFile};
pub use crate::profile::{KeybindOverride, TitlePluginEntry, TitlePluginProfile, TitlePluginsView};
use crate::profile::{merge_keybinds, merge_settings};
use crate::resolver::{
    PluginLockfile, ResolutionCandidate, ResolveError, detect_keybind_conflicts,
    resolve_plugins_to_lockfile,
};

/// Errors produced by [`PluginStore`] operations.
#[derive(Debug, Error)]
pub enum StoreError {
    /// Filesystem I/O failure.
    #[error("plugin store I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Archive extraction or integrity error.
    #[error(transparent)]
    Archive(#[from] ArchiveError),
    /// Manifest parse or validation failure.
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    /// Declarative patch syntax error inside package.
    #[error(transparent)]
    Patch(#[from] PatchError),
    /// Dependency, compatibility, or topological load-order resolution failure.
    #[error(transparent)]
    Resolve(#[from] ResolveError),
    /// Profile TOML parse failure.
    #[error("failed to parse title plugins.toml: {0}")]
    ProfileParse(#[from] toml::de::Error),
    /// Profile TOML serialization failure.
    #[error("failed to serialize title plugins.toml: {0}")]
    ProfileSerialize(#[from] toml::ser::Error),
    /// JSON schema or lockfile parse/serialize failure.
    #[error("JSON error in plugin store: {0}")]
    Json(#[from] serde_json::Error),
    /// Invalid title ID, plugin ID, or semver string.
    #[error("invalid identifier '{value}': {reason}")]
    InvalidIdentifier {
        /// Offending identifier value.
        value: String,
        /// Explanation of failure.
        reason: &'static str,
    },
    /// Native entrypoint failed binary linting.
    #[error("binary lint failed for plugin '{plugin_id}': {} error(s)", findings.len())]
    LintFailed {
        /// Rejected plugin identifier.
        plugin_id: String,
        /// All lint findings (errors and warnings).
        findings: Vec<LintFinding>,
    },
    /// Target plugin (or specific version) was not found during uninstall.
    #[error("plugin '{id}' (version: {version:?}) is not installed")]
    NotInstalled {
        /// Plugin identifier.
        id: String,
        /// Optional requested version string.
        version: Option<String>,
    },
}

/// Summary of an installed plugin version inside `<data_dir>/plugins/store/<id>@<version>/`.
#[derive(Debug, Clone, PartialEq)]
pub struct InstalledPlugin {
    /// Reverse-DNS package ID.
    pub id: String,
    /// Installed semantic version.
    pub version: Version,
    /// Absolute path to `store/<id>@<version>/`.
    pub install_dir: PathBuf,
    /// Validated `Manifest`.
    pub manifest: Manifest,
    /// Non-fatal lint warnings recorded during `install_xmp`.
    pub lint_warnings: Vec<LintFinding>,
}

/// Filesystem-backed XMP plugin manager rooted at `<data_dir>/plugins/`.
#[derive(Debug, Clone)]
pub struct PluginStore {
    root: PathBuf,
}

impl PluginStore {
    /// Creates a [`PluginStore`] rooted at `<data_dir>/plugins/`.
    pub fn new(data_dir: impl Into<PathBuf>) -> Self {
        Self {
            root: data_dir.into().join("plugins"),
        }
    }

    /// Creates a [`PluginStore`] directly from an explicit `plugins/` root directory.
    pub fn from_plugins_root(plugins_root: impl Into<PathBuf>) -> Self {
        Self {
            root: plugins_root.into(),
        }
    }

    /// Returns `<data_dir>/plugins`.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns `<data_dir>/plugins/store`.
    pub fn store_dir(&self) -> PathBuf {
        self.root.join("store")
    }

    /// Returns `<data_dir>/plugins/profiles/<title_id>/plugins.toml`.
    pub fn profile_toml_path(&self, title_id: &str) -> Result<PathBuf, StoreError> {
        validate_safe_id(title_id)?;
        Ok(self
            .root
            .join("profiles")
            .join(title_id)
            .join("plugins.toml"))
    }

    /// Returns `<data_dir>/plugins/profiles/<title_id>/plugins.lock.json`.
    pub fn lockfile_path(&self, title_id: &str) -> Result<PathBuf, StoreError> {
        validate_safe_id(title_id)?;
        Ok(self
            .root
            .join("profiles")
            .join(title_id)
            .join("plugins.lock.json"))
    }

    /// Returns `<data_dir>/plugins/data/<title_id>/<plugin_id>` without creating it.
    pub fn plugin_data_dir(&self, title_id: &str, plugin_id: &str) -> Result<PathBuf, StoreError> {
        validate_safe_id(title_id)?;
        validate_safe_id(plugin_id)?;
        Ok(self.root.join("data").join(title_id).join(plugin_id))
    }

    /// Ensures `<data_dir>/plugins/data/<title_id>/<plugin_id>` exists on disk and returns it.
    pub fn ensure_plugin_data_dir(
        &self,
        title_id: &str,
        plugin_id: &str,
    ) -> Result<PathBuf, StoreError> {
        let dir = self.plugin_data_dir(title_id, plugin_id)?;
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Validates, lints, verifies SHA-256 digests, and atomically extracts `xmp_path` into
    /// `store/<id>@<version>/`.
    pub fn install_xmp(&self, xmp_path: &Path) -> Result<InstalledPlugin, StoreError> {
        let archive = XmpArchive::open(xmp_path)?;
        let manifest = archive.read_manifest()?;
        archive.verify_entrypoints(&manifest)?;

        if let Some(schema_rel) = &manifest.settings.schema {
            let raw = archive.read_entry(schema_rel)?;
            let _: serde_json::Value = serde_json::from_slice(&raw)?;
        } else if archive.contains("config.schema.json") {
            let raw = archive.read_entry("config.schema.json")?;
            let _: serde_json::Value = serde_json::from_slice(&raw)?;
        }

        let archive_files = archive.entry_set();
        let mut all_errors = Vec::new();
        let mut lint_warnings = Vec::new();

        for ep in &manifest.entrypoints {
            let bytes = archive.read_entry(&ep.path)?;
            if ep.kind == EntrypointKind::Native || ep.abi != PluginAbi::None {
                let report = lint_entrypoint_binary(ep, &bytes, &archive_files);
                for finding in report.findings {
                    match finding.severity {
                        crate::linter::LintSeverity::Error => all_errors.push(finding),
                        crate::linter::LintSeverity::Warning => lint_warnings.push(finding),
                    }
                }
            } else if ep.kind == EntrypointKind::Patch {
                let text = std::str::from_utf8(&bytes).map_err(|_| {
                    ArchiveError::InvalidZip("declarative patch TOML is not valid UTF-8")
                })?;
                PatchFile::from_toml_str(text)?;
            }
        }

        if !all_errors.is_empty() {
            all_errors.extend(lint_warnings);
            return Err(StoreError::LintFailed {
                plugin_id: manifest.package.id.clone(),
                findings: all_errors,
            });
        }

        let store_dir = self.store_dir();
        fs::create_dir_all(&store_dir)?;
        let staging = TempBuilder::new()
            .prefix(".staging-")
            .tempdir_in(&store_dir)?;
        archive.extract_to(staging.path())?;

        let dest_dir = store_dir.join(format!(
            "{}@{}",
            manifest.package.id, manifest.package.version
        ));
        let staged_path = staging.keep();

        if dest_dir.exists() {
            let backup = TempBuilder::new().prefix(".old-").tempdir_in(&store_dir)?;
            let backup_path = backup.path().join("prev");
            fs::rename(&dest_dir, &backup_path)?;
            if let Err(err) = fs::rename(&staged_path, &dest_dir) {
                let _ = fs::rename(&backup_path, &dest_dir);
                let _ = fs::remove_dir_all(&staged_path);
                return Err(StoreError::Io(err));
            }
        } else if let Err(err) = fs::rename(&staged_path, &dest_dir) {
            let _ = fs::remove_dir_all(&staged_path);
            return Err(StoreError::Io(err));
        }

        Ok(InstalledPlugin {
            id: manifest.package.id.clone(),
            version: manifest.package.version.clone(),
            install_dir: dest_dir,
            manifest,
            lint_warnings,
        })
    }

    /// Removes `store/<id>@<version>/` (or all installed versions of `id` when `version` is `None`).
    pub fn uninstall(&self, id: &str, version: Option<&str>) -> Result<(), StoreError> {
        validate_safe_id(id)?;
        let store_dir = self.store_dir();
        if !store_dir.exists() {
            return Err(StoreError::NotInstalled {
                id: id.to_string(),
                version: version.map(str::to_string),
            });
        }

        if let Some(ver_str) = version {
            let ver = Version::parse(ver_str).map_err(|_| StoreError::InvalidIdentifier {
                value: ver_str.to_string(),
                reason: "invalid semver version string",
            })?;
            let target = store_dir.join(format!("{id}@{ver}"));
            if !target.exists() {
                return Err(StoreError::NotInstalled {
                    id: id.to_string(),
                    version: Some(ver_str.to_string()),
                });
            }
            fs::remove_dir_all(target)?;
            return Ok(());
        }

        let prefix = format!("{id}@");
        let mut removed = 0usize;
        for entry in fs::read_dir(&store_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(s) = name.to_str()
                && s.starts_with(&prefix)
                && entry.file_type()?.is_dir()
            {
                fs::remove_dir_all(entry.path())?;
                removed += 1;
            }
        }
        if removed == 0 {
            return Err(StoreError::NotInstalled {
                id: id.to_string(),
                version: None,
            });
        }
        Ok(())
    }

    /// Lists every installed plugin version in deterministic `(id, version)` order.
    pub fn list_installed(&self) -> Result<Vec<InstalledPlugin>, StoreError> {
        let store_dir = self.store_dir();
        if !store_dir.exists() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&store_dir)? {
            let entry = entry?;
            let fname = entry.file_name();
            let Some(name_str) = fname.to_str() else {
                continue;
            };
            if name_str.starts_with('.') || !entry.file_type()?.is_dir() {
                continue;
            }
            let manifest_path = entry.path().join("manifest.toml");
            if !manifest_path.is_file() {
                continue;
            }
            let raw = fs::read_to_string(&manifest_path)?;
            let manifest = Manifest::from_toml_str(&raw)?;
            out.push(InstalledPlugin {
                id: manifest.package.id.clone(),
                version: manifest.package.version.clone(),
                install_dir: entry.path(),
                manifest,
                lint_warnings: Vec::new(),
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.version.cmp(&b.version)));
        Ok(out)
    }

    /// Loads `profiles/<title_id>/plugins.toml`, returning a default empty profile if absent.
    pub fn load_profile(&self, title_id: &str) -> Result<TitlePluginProfile, StoreError> {
        let path = self.profile_toml_path(title_id)?;
        if !path.exists() {
            return Ok(TitlePluginProfile::default());
        }
        let raw = fs::read_to_string(&path)?;
        Ok(toml::from_str(&raw)?)
    }

    /// Atomically saves `profile` to `profiles/<title_id>/plugins.toml`.
    pub fn save_profile(
        &self,
        title_id: &str,
        profile: &TitlePluginProfile,
    ) -> Result<PathBuf, StoreError> {
        let path = self.profile_toml_path(title_id)?;
        let text = toml::to_string_pretty(profile)?;
        atomic_write_str(&path, &text)?;
        Ok(path)
    }

    /// Enables or disables `plugin_id` in `profiles/<title_id>/plugins.toml`.
    pub fn set_plugin_enabled(
        &self,
        title_id: &str,
        plugin_id: &str,
        enabled: bool,
    ) -> Result<(), StoreError> {
        validate_safe_id(plugin_id)?;
        let mut profile = self.load_profile(title_id)?;
        if enabled {
            if !profile.enabled.iter().any(|id| id == plugin_id) {
                profile.enabled.push(plugin_id.to_string());
            }
        } else {
            profile.enabled.retain(|id| id != plugin_id);
        }
        self.save_profile(title_id, &profile)?;
        Ok(())
    }

    /// Returns all installed plugins annotated with enabled state, compatibility, permissions,
    /// effective keybinds + conflict warnings, parsed `config.schema.json`, and effective settings.
    pub fn list_for_title(
        &self,
        title_id: &str,
        game_version: Option<&str>,
        ctx: &RunnerContext,
    ) -> Result<TitlePluginsView, StoreError> {
        validate_safe_id(title_id)?;
        let eval_ctx = ctx.with_title(title_id, game_version);
        let installed = self.list_installed()?;
        let profile = self.load_profile(title_id)?;
        let active_versions = select_active_versions(&installed, &profile);

        let mut raw_entries = Vec::with_capacity(installed.len());
        let mut enabled_binds = Vec::new();

        for pkg in installed {
            let is_enabled = active_versions
                .get(&pkg.id)
                .is_some_and(|v| v == &pkg.version);
            let compat = pkg.manifest.evaluate_compatibility(&eval_ctx);
            let effective_settings = merge_settings(
                &pkg.manifest.settings.defaults,
                profile.settings.get(&pkg.id),
            );
            let effective_keybinds =
                merge_keybinds(&pkg.manifest.keybinds, profile.keybinds.get(&pkg.id));
            if is_enabled {
                enabled_binds.push((pkg.id.clone(), effective_keybinds.clone()));
            }
            let config_schema = load_config_schema(&pkg.install_dir, &pkg.manifest)?;
            let data_dir = self.plugin_data_dir(title_id, &pkg.id)?;

            raw_entries.push(TitlePluginEntry {
                id: pkg.id.clone(),
                name: pkg.manifest.package.name.clone(),
                version: pkg.version,
                enabled: is_enabled,
                install_dir: pkg.install_dir,
                data_dir,
                permissions: pkg.manifest.permissions.clone(),
                manifest: pkg.manifest,
                compatibility: compat,
                keybinds: effective_keybinds,
                keybind_warnings: Vec::new(),
                config_schema,
                effective_settings,
            });
        }

        let all_warnings = detect_keybind_conflicts(&enabled_binds);
        for entry in &mut raw_entries {
            if entry.enabled {
                entry.keybind_warnings = all_warnings
                    .iter()
                    .filter(|w| w.claimants.iter().any(|c| c.plugin_id == entry.id))
                    .cloned()
                    .collect();
            }
        }

        Ok(TitlePluginsView {
            title_id: title_id.to_string(),
            game_version: game_version.map(str::to_string),
            plugins: raw_entries,
            keybind_warnings: all_warnings,
        })
    }

    /// Resolves enabled plugins for `title_id` into a [`PluginLockfile`] (`plugins.lock.json`).
    pub fn resolve_lockfile(
        &self,
        title_id: &str,
        game_version: Option<&str>,
        ctx: &RunnerContext,
    ) -> Result<PluginLockfile, StoreError> {
        validate_safe_id(title_id)?;
        let installed = self.list_installed()?;
        let profile = self.load_profile(title_id)?;

        let mut by_id: BTreeMap<String, Vec<InstalledPlugin>> = BTreeMap::new();
        for pkg in installed {
            by_id.entry(pkg.id.clone()).or_default().push(pkg);
        }

        let mut candidates = BTreeMap::new();
        let enabled_set: BTreeSet<&str> = profile.enabled.iter().map(String::as_str).collect();
        for &plugin_id in &enabled_set {
            let Some(versions) = by_id.get(plugin_id) else {
                return Err(StoreError::Resolve(ResolveError::PluginNotInstalled(
                    plugin_id.to_string(),
                )));
            };
            let chosen = if let Some(pin) = profile.pinned_versions.get(plugin_id) {
                versions.iter().find(|p| &p.version == pin).ok_or_else(|| {
                    StoreError::Resolve(ResolveError::PluginNotInstalled(format!(
                        "{plugin_id}@{pin}"
                    )))
                })?
            } else {
                versions
                    .iter()
                    .max_by(|a, b| a.version.cmp(&b.version))
                    .unwrap()
            };

            let effective_settings = merge_settings(
                &chosen.manifest.settings.defaults,
                profile.settings.get(plugin_id),
            );
            let effective_keybinds =
                merge_keybinds(&chosen.manifest.keybinds, profile.keybinds.get(plugin_id));
            let data_dir = self.ensure_plugin_data_dir(title_id, plugin_id)?;

            candidates.insert(
                plugin_id.to_string(),
                ResolutionCandidate {
                    manifest: chosen.manifest.clone(),
                    install_dir: chosen.install_dir.clone(),
                    data_dir,
                    effective_settings,
                    effective_keybinds,
                },
            );
        }

        Ok(resolve_plugins_to_lockfile(
            title_id,
            game_version,
            ctx,
            candidates,
        )?)
    }

    /// Resolves the title lockfile and atomically writes it to `profiles/<title_id>/plugins.lock.json`.
    pub fn resolve_and_write_lockfile(
        &self,
        title_id: &str,
        game_version: Option<&str>,
        ctx: &RunnerContext,
    ) -> Result<(PathBuf, PluginLockfile), StoreError> {
        let lockfile = self.resolve_lockfile(title_id, game_version, ctx)?;
        let path = self.lockfile_path(title_id)?;
        let json = lockfile.to_json_pretty()?;
        atomic_write_str(&path, &json)?;
        Ok((path, lockfile))
    }
}

fn validate_safe_id(id: &str) -> Result<(), StoreError> {
    if is_valid_plugin_id(id) {
        Ok(())
    } else {
        Err(StoreError::InvalidIdentifier {
            value: id.to_string(),
            reason: "must contain only [a-zA-Z0-9._-] without leading '.'/'-' or '..'",
        })
    }
}

fn select_active_versions(
    installed: &[InstalledPlugin],
    profile: &TitlePluginProfile,
) -> BTreeMap<String, Version> {
    let enabled: BTreeSet<&str> = profile.enabled.iter().map(String::as_str).collect();
    let mut best: BTreeMap<String, Version> = BTreeMap::new();
    for pkg in installed {
        if !enabled.contains(pkg.id.as_str()) {
            continue;
        }
        if let Some(pin) = profile.pinned_versions.get(&pkg.id) {
            if &pkg.version == pin {
                best.insert(pkg.id.clone(), pkg.version.clone());
            }
        } else if best.get(&pkg.id).is_none_or(|cur| pkg.version > *cur) {
            best.insert(pkg.id.clone(), pkg.version.clone());
        }
    }
    best
}

fn load_config_schema(
    install_dir: &Path,
    manifest: &Manifest,
) -> Result<Option<serde_json::Value>, StoreError> {
    let rel = manifest
        .settings
        .schema
        .as_deref()
        .unwrap_or("config.schema.json");
    validate_archive_path(rel)?;
    let mut full = install_dir.to_path_buf();
    for seg in rel.split('/') {
        full.push(seg);
    }
    if !full.is_file() {
        return Ok(None);
    }
    let raw = fs::read(&full)?;
    Ok(Some(serde_json::from_slice(&raw)?))
}

fn atomic_write_str(path: &Path, contents: &str) -> Result<(), std::io::Error> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(contents.as_bytes())?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::{XmpWriter, sha256_hex};
    use crate::linter::tests::build_synthetic_pe64_dll;
    use crate::resolver::PluginState;

    fn write_test_xmp(
        dir: &Path,
        filename: &str,
        manifest_toml: &str,
        files: &[(&str, &[u8])],
    ) -> PathBuf {
        let mut w = XmpWriter::new();
        w.add_deflated("manifest.toml", manifest_toml.as_bytes())
            .unwrap();
        for &(p, b) in files {
            w.add_deflated(p, b).unwrap();
        }
        let out = dir.join(filename);
        w.write_to_path(&out).unwrap();
        out
    }

    #[test]
    fn end_to_end_store_install_list_and_lockfile_resolution() {
        let tmp = tempfile::tempdir().unwrap();
        let store = PluginStore::new(tmp.path());
        let ctx = RunnerContext::boxon_default();

        let vanilla = store
            .resolve_lockfile("00000001", Some("1.0.0"), &ctx)
            .unwrap();
        assert_eq!(vanilla.plugin_state, PluginState::Vanilla);
        assert!(vanilla.plugins.is_empty());

        let core_dll = build_synthetic_pe64_dll(&["xmp_plugin_init"], &["kernel32.dll"]);
        let core_sha = sha256_hex(&core_dll);
        let schema_json = br#"{"type":"object","properties":{"log_level":{"type":"string"}}}"#;
        let core_manifest = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.core-lib"
name = "Acme Core Library"
version = "1.0.0"
[[compatibility.titles]]
title_id = "00000001"
game_versions = ["1.0.0"]
[load_order]
stage = "post_loader"
[permissions]
native_invoker = true
[[keybinds]]
id = "menu"
label = "Open Menu"
default = "F4"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
platforms = ["windows-x86_64", "vulkan"]
priority = 20
path = "bin/core_vk.dll"
sha256 = "{core_sha}"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
platforms = ["windows-x86_64", "d3d12"]
priority = 50
path = "bin/core_d3d12.dll"
sha256 = "{core_sha}"
[settings]
schema = "config.schema.json"
[settings.defaults]
log_level = "info"
"#
        );
        let core_xmp = write_test_xmp(
            tmp.path(),
            "core.xmp",
            &core_manifest,
            &[
                ("bin/core_vk.dll", &core_dll),
                ("bin/core_d3d12.dll", &core_dll),
                ("config.schema.json", schema_json),
            ],
        );
        store.install_xmp(&core_xmp).unwrap();

        let cam_dll = build_synthetic_pe64_dll(&["vise_plugin_init"], &["kernel32.dll"]);
        let cam_sha = sha256_hex(&cam_dll);
        let patch_toml = b"[[patches]]\nname = \"fov\"\nrva = 16\nwrite = \"90 90\"\n";
        let patch_sha = sha256_hex(patch_toml);
        let cam_manifest = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.camera-mod"
name = "Camera Mod"
version = "2.1.0"
[[compatibility.titles]]
title_id = "00000001"
[dependencies]
"acme.core-lib" = "^1.0"
[load_order]
stage = "post_loader"
after = ["acme.core-lib"]
[permissions]
memory_patch = true
input_capture = true
[[keybinds]]
id = "toggle"
label = "Toggle Camera"
default = "F4"
[[entrypoints]]
slot = "patches"
kind = "patch"
plane = "portable"
targets = ["portable"]
path = "patches/fov.toml"
sha256 = "{patch_sha}"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "vise-v1.1"
plane = "guest"
targets = ["pe-x86_64"]
path = "bin/cam.dll"
sha256 = "{cam_sha}"
[settings.defaults]
fov = 90
"#
        );
        let cam_xmp = write_test_xmp(
            tmp.path(),
            "cam.xmp",
            &cam_manifest,
            &[("bin/cam.dll", &cam_dll), ("patches/fov.toml", patch_toml)],
        );
        store.install_xmp(&cam_xmp).unwrap();

        let mut profile = TitlePluginProfile {
            enabled: vec!["acme.camera-mod".to_string(), "acme.core-lib".to_string()],
            ..Default::default()
        };
        profile.settings.insert(
            "acme.camera-mod".to_string(),
            BTreeMap::from([("fov".to_string(), serde_json::json!(105))]),
        );
        store.save_profile("00000001", &profile).unwrap();

        let view = store
            .list_for_title("00000001", Some("1.0.0"), &ctx)
            .unwrap();
        assert_eq!(view.plugins.len(), 2);
        assert_eq!(view.keybind_warnings.len(), 1);
        let core_view = view
            .plugins
            .iter()
            .find(|p| p.id == "acme.core-lib")
            .unwrap();
        assert!(core_view.config_schema.is_some());

        let (lock_path, lock) = store
            .resolve_and_write_lockfile("00000001", Some("1.0.0"), &ctx)
            .unwrap();
        assert!(lock_path.is_file());
        assert_eq!(lock.plugin_state, PluginState::Modded);
        assert_eq!(lock.plugins[0].id, "acme.core-lib");
        assert_eq!(lock.plugins[1].id, "acme.camera-mod");
        assert_eq!(lock.plugins[0].entrypoints.len(), 1);
        assert_eq!(
            lock.plugins[0].entrypoints[0].relative_path,
            "bin/core_vk.dll"
        );
        assert_eq!(lock.plugins[1].entrypoints.len(), 2);
        assert_eq!(
            lock.plugins[1].settings.get("fov"),
            Some(&serde_json::json!(105))
        );

        store.uninstall("acme.camera-mod", None).unwrap();
        assert_eq!(store.list_installed().unwrap().len(), 1);
    }

    #[test]
    fn install_rejects_unbundled_dll_import_in_xmp() {
        let tmp = tempfile::tempdir().unwrap();
        let store = PluginStore::new(tmp.path());
        let bad_dll = build_synthetic_pe64_dll(&["xmp_plugin_init"], &["libstdc++-6.dll"]);
        let sha = sha256_hex(&bad_dll);
        let manifest = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.bad-mingw"
name = "Bad MinGW Plugin"
version = "0.1.0"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
path = "bin/bad.dll"
sha256 = "{sha}"
"#
        );
        let xmp = write_test_xmp(
            tmp.path(),
            "bad.xmp",
            &manifest,
            &[("bin/bad.dll", &bad_dll)],
        );
        let err = store.install_xmp(&xmp).unwrap_err();
        assert!(matches!(err, StoreError::LintFailed { .. }));
        assert!(store.list_installed().unwrap().is_empty());
    }
}

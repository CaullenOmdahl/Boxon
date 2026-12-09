//! XMP v1.0 mod & plugin store bridge, Tauri v2 IPC commands, and launch-time lockfile resolution.
//!
//! # Ownership & Threading
//! Each Tauri command acquires `AppState::global_cfg` and `AppState::report` under short-lived
//! `Mutex` guards on the Tauri invoke worker thread, clones the needed paths/metadata, and
//! operates on an owned [`PluginStore`] value (`Clone + Send + Sync`) with no long-lived locks.
//! Filesystem updates inside [`PluginStore`] write to sibling temporary files/directories and
//! atomically rename into `<resolved_data_dir>/plugins/`.
//!
//! # Dataflow
//! 1. **Store Resolution:** [`plugin_store_for`] and [`plugin_store_for_data_dir`] resolve Boxon's
//!    active data directory (`<resolved_data_dir>/plugins`) and enforce Rule #1 via
//!    [`boxon_core::ensure_outside_repo`].
//! 2. **UI Management:** [`list_plugins`], [`install_plugin_package`], [`uninstall_plugin_package`],
//!    [`set_plugin_enabled`], [`save_plugin_settings`], [`save_plugin_keybind`], and
//!    [`get_plugins_dir`] expose XMP package management, three-state compatibility checks against
//!    [`boxon_runner_context`], JSON-schema settings, and keybind collision detection to the frontend.
//! 3. **Launch Lockfile Emission:** Before spawning `boxon`, `backend::launch_title` calls
//!    [`resolve_launch_plugin_plan`], writing `profiles/<title_id>/plugins.lock.json` and returning
//!    its path only when `PluginState::Modded` so `runner::LaunchPlan::build_launch_plan` appends
//!    `--plugin-plan <path>` (omitting the flag entirely for `PluginState::Vanilla`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use boxon_plugins::manifest::is_valid_plugin_id;
use boxon_plugins::{
    EntrypointPlane, LintFinding, Manifest, PluginLockfile, PluginState, PluginStore,
    RunnerContext, TitlePluginsView,
};
use semver::Version;
use serde::Serialize;
use tauri::State;

use crate::backend::{AppState, resolve_data_dir};
use crate::config::GlobalConfig;

/// Internal placeholder profile ID used for read-only listing when zero library titles exist.
const UNASSIGNED_PROFILE_ID: &str = "_unassigned";

/// Serializable summary of an installed `.xmp` package returned over Tauri IPC.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstalledPlugin {
    /// Reverse-DNS package identifier (for example `"acme.sample-mod"`).
    pub id: String,
    /// Installed semantic version.
    pub version: Version,
    /// Absolute path to `<data_dir>/plugins/store/<id>@<version>/`.
    pub install_dir: PathBuf,
    /// Validated XMP v1.0 manifest.
    pub manifest: Manifest,
    /// Non-fatal binary lint warnings recorded during installation.
    pub lint_warnings: Vec<LintFinding>,
}

impl From<boxon_plugins::InstalledPlugin> for InstalledPlugin {
    fn from(pkg: boxon_plugins::InstalledPlugin) -> Self {
        Self {
            id: pkg.id,
            version: pkg.version,
            install_dir: pkg.install_dir,
            manifest: pkg.manifest,
            lint_warnings: pkg.lint_warnings,
        }
    }
}

/// Resolves a [`PluginStore`] rooted at `<resolved_data_dir>/plugins` from [`GlobalConfig`].
pub fn plugin_store_for(cfg: &GlobalConfig) -> Result<PluginStore, String> {
    plugin_store_for_data_dir(&cfg.data_dir)
}

/// Resolves a [`PluginStore`] rooted at `<resolved_data_dir>/plugins` from an explicit or default `data_dir`.
pub fn plugin_store_for_data_dir(custom_data_dir: &str) -> Result<PluginStore, String> {
    let data_dir = resolve_data_dir(custom_data_dir);
    boxon_core::ensure_outside_repo(&data_dir).map_err(|e| e.to_string())?;
    Ok(PluginStore::new(data_dir))
}

/// Returns the canonical [`RunnerContext`] for Boxon (`guest` PE64 + `portable` on `"vulkan"`).
pub fn boxon_runner_context() -> RunnerContext {
    let mut ctx = RunnerContext::boxon_default();
    ctx.runner_name = "boxon".to_owned();
    if let Ok(ver) = Version::parse(env!("CARGO_PKG_VERSION")) {
        ctx.runner_version = ver;
    }
    ctx.plugin_abi_version = Version::new(1, 0, 0);
    ctx.graphics_api = "vulkan".to_owned();
    ctx.guest_target = "pe-x86_64".to_owned();
    ctx.host_platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    ctx.host_target = if cfg!(windows) {
        "pe-x86_64".to_owned()
    } else {
        "elf-x86_64".to_owned()
    };
    if !ctx.allowed_planes.contains(&EntrypointPlane::Guest) {
        ctx.allowed_planes.insert(0, EntrypointPlane::Guest);
    }
    ctx
}

/// Lists all installed plugins in `store`, scoped to `title_id` and optional `game_version` when present.
pub fn list_plugins_in_store(
    store: &PluginStore,
    title_id: Option<&str>,
    game_version: Option<&str>,
) -> Result<TitlePluginsView, String> {
    let ctx = boxon_runner_context();
    let trimmed_tid = title_id.map(str::trim).filter(|s| !s.is_empty());
    let norm_ver = game_version.map(str::trim).filter(|s| !s.is_empty());

    if let Some(tid) = trimmed_tid {
        return store
            .list_for_title(tid, norm_ver, &ctx)
            .map_err(|e| e.to_string());
    }

    let mut view = store
        .list_for_title(UNASSIGNED_PROFILE_ID, None, &ctx)
        .map_err(|e| e.to_string())?;
    view.title_id.clear();
    view.game_version = None;
    for entry in &mut view.plugins {
        entry.compatibility = entry.manifest.evaluate_compatibility(&ctx);
    }
    Ok(view)
}

/// Uninstalls `plugin_id` (or a specific `version`) from `store` and prunes stale profile references.
pub fn uninstall_plugin_in_store(
    store: &PluginStore,
    plugin_id: &str,
    version: Option<&str>,
) -> Result<(), String> {
    let ver_opt = version.map(str::trim).filter(|s| !s.is_empty());
    store
        .uninstall(plugin_id, ver_opt)
        .map_err(|e| e.to_string())?;

    let remaining = store.list_installed().map_err(|e| e.to_string())?;
    let any_version_left = remaining.iter().any(|p| p.id == plugin_id);
    let profiles_dir = store.root().join("profiles");
    if let Ok(entries) = std::fs::read_dir(&profiles_dir) {
        for entry in entries.flatten() {
            let Some(tid) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !entry.path().join("plugins.toml").is_file() || !is_valid_plugin_id(&tid) {
                continue;
            }
            let Ok(mut profile) = store.load_profile(&tid) else {
                continue;
            };
            let mut changed = false;
            if !any_version_left {
                let before = profile.enabled.len();
                profile.enabled.retain(|id| id != plugin_id);
                changed |= profile.enabled.len() != before;
                changed |= profile.pinned_versions.remove(plugin_id).is_some();
            } else if let Some(removed_ver) = ver_opt
                && let Ok(parsed) = Version::parse(removed_ver)
                && profile.pinned_versions.get(plugin_id) == Some(&parsed)
            {
                profile.pinned_versions.remove(plugin_id);
                changed = true;
            }
            if changed {
                let _ = store.save_profile(&tid, &profile);
            }
        }
    }
    Ok(())
}

/// Saves per-title JSON settings overrides for `plugin_id` and returns the refreshed [`TitlePluginsView`].
pub fn update_plugin_settings(
    store: &PluginStore,
    title_id: &str,
    game_version: Option<&str>,
    plugin_id: &str,
    settings: serde_json::Value,
) -> Result<TitlePluginsView, String> {
    if !is_valid_plugin_id(plugin_id) {
        return Err(format!("Invalid plugin identifier '{plugin_id}'."));
    }
    let serde_json::Value::Object(map) = settings else {
        return Err("Plugin settings payload must be a JSON object.".to_owned());
    };
    let mut clean = BTreeMap::new();
    for (k, v) in map {
        if !v.is_null() {
            clean.insert(k, v);
        }
    }
    let mut profile = store.load_profile(title_id).map_err(|e| e.to_string())?;
    if clean.is_empty() {
        profile.settings.remove(plugin_id);
    } else {
        profile.settings.insert(plugin_id.to_owned(), clean);
    }
    store
        .save_profile(title_id, &profile)
        .map_err(|e| e.to_string())?;
    list_plugins_in_store(store, Some(title_id), game_version)
}

/// Saves or resets (`binding == None`) a per-title keyboard binding override for `plugin_id`.
pub fn update_plugin_keybind(
    store: &PluginStore,
    title_id: &str,
    game_version: Option<&str>,
    plugin_id: &str,
    keybind_id: &str,
    binding: Option<String>,
) -> Result<TitlePluginsView, String> {
    if !is_valid_plugin_id(plugin_id) {
        return Err(format!("Invalid plugin identifier '{plugin_id}'."));
    }
    let bind_id = keybind_id.trim();
    if bind_id.is_empty() {
        return Err("Keybind action ID must not be empty.".to_owned());
    }

    let mut profile = store.load_profile(title_id).map_err(|e| e.to_string())?;
    match binding {
        Some(raw) => {
            let plugin_binds = profile.keybinds.entry(plugin_id.to_owned()).or_default();
            let entry = plugin_binds.entry(bind_id.to_owned()).or_default();
            entry.key = Some(raw.trim().to_owned());
        }
        None => {
            if let Some(plugin_binds) = profile.keybinds.get_mut(plugin_id) {
                if let Some(entry) = plugin_binds.get_mut(bind_id) {
                    entry.key = None;
                    if entry.key.is_none() && entry.chord_gamepad.is_none() {
                        plugin_binds.remove(bind_id);
                    }
                }
                if plugin_binds.is_empty() {
                    profile.keybinds.remove(plugin_id);
                }
            }
        }
    }
    store
        .save_profile(title_id, &profile)
        .map_err(|e| e.to_string())?;
    list_plugins_in_store(store, Some(title_id), game_version)
}

/// Resolves and writes `profiles/<title_id>/plugins.lock.json` prior to launching `title_id`.
///
/// Returns `Some(lockfile_path)` when at least one plugin is active ([`PluginState::Modded`]) and
/// `None` when the launch is [`PluginState::Vanilla`].
pub fn resolve_launch_plugin_plan(
    store: &PluginStore,
    title_id: &str,
    game_version: Option<&str>,
) -> Result<(Option<PathBuf>, PluginLockfile), String> {
    let ctx = boxon_runner_context();
    let norm_ver = game_version.map(str::trim).filter(|s| !s.is_empty());
    let (lock_path, lockfile) = store
        .resolve_and_write_lockfile(title_id, norm_ver, &ctx)
        .map_err(|e| e.to_string())?;
    let plan_path = (lockfile.plugin_state == PluginState::Modded).then_some(lock_path);
    Ok((plan_path, lockfile))
}

fn store_from_state(state: &AppState) -> Result<PluginStore, String> {
    let cfg = state
        .global_cfg
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    plugin_store_for(&cfg)
}

fn lookup_title_and_version(
    state: &AppState,
    requested_title_id: Option<&str>,
) -> (Option<String>, Option<String>) {
    let report = state.report.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(req) = requested_title_id.map(str::trim).filter(|s| !s.is_empty()) {
        let ver = report
            .entries
            .iter()
            .find(|e| e.title_id == req)
            .map(|e| e.version.trim().to_owned())
            .filter(|v| !v.is_empty());
        (Some(req.to_owned()), ver)
    } else if let Some(first) = report.entries.first() {
        let ver = Some(first.version.trim().to_owned()).filter(|v| !v.is_empty());
        (Some(first.title_id.clone()), ver)
    } else {
        (None, None)
    }
}

/// Lists installed XMP packages annotated with compatibility, settings, and keybinds for `title_id`.
#[tauri::command]
pub fn list_plugins(
    title_id: Option<String>,
    state: State<'_, AppState>,
) -> Result<TitlePluginsView, String> {
    let store = store_from_state(&state)?;
    let (resolved_tid, game_ver) = lookup_title_and_version(&state, title_id.as_deref());
    list_plugins_in_store(&store, resolved_tid.as_deref(), game_ver.as_deref())
}

/// Verifies, binary-lints, and installs an `.xmp` archive into `<data_dir>/plugins/store/`.
#[tauri::command]
pub fn install_plugin_package(
    path: String,
    state: State<'_, AppState>,
) -> Result<InstalledPlugin, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("Select an .xmp package file to install.".to_owned());
    }
    let store = store_from_state(&state)?;
    let installed = store
        .install_xmp(Path::new(trimmed))
        .map_err(|e| e.to_string())?;
    Ok(InstalledPlugin::from(installed))
}

/// Removes an installed plugin (or a specific semantic version) from `<data_dir>/plugins/store/`.
#[tauri::command]
pub fn uninstall_plugin_package(
    plugin_id: String,
    version: Option<String>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let store = store_from_state(&state)?;
    uninstall_plugin_in_store(&store, plugin_id.trim(), version.as_deref())
}

/// Enables or disables `plugin_id` in `profiles/<title_id>/plugins.toml` and returns the updated view.
#[tauri::command]
pub fn set_plugin_enabled(
    title_id: String,
    plugin_id: String,
    enabled: bool,
    state: State<'_, AppState>,
) -> Result<TitlePluginsView, String> {
    let tid = title_id.trim();
    let pid = plugin_id.trim();
    let store = store_from_state(&state)?;
    store
        .set_plugin_enabled(tid, pid, enabled)
        .map_err(|e| e.to_string())?;
    let (_, game_ver) = lookup_title_and_version(&state, Some(tid));
    list_plugins_in_store(&store, Some(tid), game_ver.as_deref())
}

/// Persists JSON-schema-driven settings overrides for `plugin_id` under `title_id`.
#[tauri::command]
pub fn save_plugin_settings(
    title_id: String,
    plugin_id: String,
    settings: serde_json::Value,
    state: State<'_, AppState>,
) -> Result<TitlePluginsView, String> {
    let tid = title_id.trim();
    let pid = plugin_id.trim();
    let store = store_from_state(&state)?;
    let (_, game_ver) = lookup_title_and_version(&state, Some(tid));
    update_plugin_settings(&store, tid, game_ver.as_deref(), pid, settings)
}

/// Persists or resets (`binding == None`) a keyboard chord override for `keybind_id` on `plugin_id`.
#[tauri::command]
pub fn save_plugin_keybind(
    title_id: String,
    plugin_id: String,
    keybind_id: String,
    binding: Option<String>,
    state: State<'_, AppState>,
) -> Result<TitlePluginsView, String> {
    let tid = title_id.trim();
    let pid = plugin_id.trim();
    let store = store_from_state(&state)?;
    let (_, game_ver) = lookup_title_and_version(&state, Some(tid));
    update_plugin_keybind(&store, tid, game_ver.as_deref(), pid, &keybind_id, binding)
}

/// Ensures `<resolved_data_dir>/plugins` exists on disk and returns its path string.
#[tauri::command]
pub fn get_plugins_dir(state: State<'_, AppState>) -> Result<String, String> {
    let store = store_from_state(&state)?;
    std::fs::create_dir_all(store.root())
        .map_err(|e| format!("Could not create {}: {e}", store.root().display()))?;
    Ok(store.root().display().to_string())
}

/// Helpers exposed within crate unit tests for building synthetic `.xmp` fixtures.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};

    use boxon_plugins::{XmpWriter, sha256_hex};

    /// Builds a minimal valid 64-bit PE32+ (`x86_64`) DLL exporting `xmp_plugin_init`.
    pub(crate) fn synthetic_xmp_pe64_dll() -> Vec<u8> {
        let mut buf = vec![0u8; 0x600];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());

        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        buf[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        buf[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        buf[0x94..0x96].copy_from_slice(&0x00f0u16.to_le_bytes());
        buf[0x96..0x98].copy_from_slice(&0x2022u16.to_le_bytes());

        let opt = 0x98usize;
        buf[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes());
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 24..opt + 32].copy_from_slice(&0x0001_8000_0000u64.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes());
        buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
        buf[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes());
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let sec = opt + 240;
        buf[sec..sec + 6].copy_from_slice(b".rdata");
        buf[sec + 8..sec + 12].copy_from_slice(&0x0400u32.to_le_bytes());
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec + 16..sec + 20].copy_from_slice(&0x0400u32.to_le_bytes());
        buf[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes());
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        buf[0x200] = 0xc3;
        let write_rva = |b: &mut [u8], rva: u32, data: &[u8]| {
            let off = (rva - 0x1000 + 0x200) as usize;
            b[off..off + data.len()].copy_from_slice(data);
        };

        let exp_dir_rva = 0x1010u32;
        let funcs_rva = 0x1038u32;
        let names_rva = 0x103cu32;
        let ords_rva = 0x1040u32;
        let dll_name_rva = 0x1044u32;
        let sym_rva = 0x1054u32;

        write_rva(&mut buf, dll_name_rva, b"sample.dll\0");
        write_rva(&mut buf, sym_rva, b"xmp_plugin_init\0");
        write_rva(&mut buf, funcs_rva, &0x1000u32.to_le_bytes());
        write_rva(&mut buf, names_rva, &sym_rva.to_le_bytes());
        write_rva(&mut buf, ords_rva, &0u16.to_le_bytes());

        let mut exp = [0u8; 40];
        exp[12..16].copy_from_slice(&dll_name_rva.to_le_bytes());
        exp[16..20].copy_from_slice(&1u32.to_le_bytes());
        exp[20..24].copy_from_slice(&1u32.to_le_bytes());
        exp[24..28].copy_from_slice(&1u32.to_le_bytes());
        exp[28..32].copy_from_slice(&funcs_rva.to_le_bytes());
        exp[32..36].copy_from_slice(&names_rva.to_le_bytes());
        exp[36..40].copy_from_slice(&ords_rva.to_le_bytes());
        write_rva(&mut buf, exp_dir_rva, &exp);

        buf[opt + 112..opt + 116].copy_from_slice(&exp_dir_rva.to_le_bytes());
        buf[opt + 116..opt + 120].copy_from_slice(&0x60u32.to_le_bytes());
        buf
    }

    /// Writes a synthetic `.xmp` package containing a guest PE64 DLL, declarative patch, and JSON schema.
    pub(crate) fn write_sample_xmp(dir: &Path, id: &str, title_id: &str) -> PathBuf {
        let dll = synthetic_xmp_pe64_dll();
        let dll_sha = sha256_hex(&dll);
        let patch_bytes = b"[[patches]]\nname = \"nop_test\"\nrva = 32\nwrite = \"90 90\"\n";
        let patch_sha = sha256_hex(patch_bytes);
        let schema_bytes = br#"{
  "type": "object",
  "properties": {
    "fov": { "type": "number", "minimum": 60, "maximum": 120 },
    "hud_enabled": { "type": "boolean" },
    "preset": { "type": "string", "enum": ["balanced", "ultra"] }
  }
}"#;
        let manifest = format!(
            r#"
schema_version = "1.0"
[package]
id = "{id}"
name = "Acme Sample Mod"
version = "1.2.0"
license = "MIT"
authors = ["Acme Lab"]
summary = "Synthetic test plugin package"

[[compatibility.titles]]
title_id = "{title_id}"
game_versions = ["1.0.0"]

[permissions]
memory_patch = true
input_capture = true

[[keybinds]]
id = "toggle_overlay"
label = "Toggle Mod Overlay"
default = "F4"

[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
platforms = ["windows-x86_64", "vulkan"]
path = "bin/sample.dll"
sha256 = "{dll_sha}"

[[entrypoints]]
slot = "patches"
kind = "patch"
plane = "portable"
targets = ["portable"]
path = "patches/sample.toml"
sha256 = "{patch_sha}"

[settings]
schema = "config.schema.json"

[settings.defaults]
fov = 90
hud_enabled = true
preset = "balanced"
"#
        );

        let mut writer = XmpWriter::new();
        writer
            .add_deflated("manifest.toml", manifest.as_bytes())
            .unwrap();
        writer.add_deflated("bin/sample.dll", &dll).unwrap();
        writer
            .add_deflated("patches/sample.toml", patch_bytes)
            .unwrap();
        writer
            .add_deflated("config.schema.json", schema_bytes)
            .unwrap();

        let out = dir.join(format!("{id}.xmp"));
        writer.write_to_path(&out).unwrap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{synthetic_xmp_pe64_dll, write_sample_xmp};
    use super::*;
    use boxon_plugins::{CompatStatus, XmpWriter, sha256_hex};

    #[test]
    fn install_enable_configure_keybinds_and_resolve_lockfile_flow() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = GlobalConfig {
            data_dir: tmp.path().join("data").display().to_string(),
            ..GlobalConfig::default()
        };
        let store = plugin_store_for(&cfg).expect("plugin store outside repo");
        assert_eq!(store.root(), tmp.path().join("data").join("plugins"));

        let ctx = boxon_runner_context();
        assert_eq!(ctx.runner_name, "boxon");
        assert_eq!(ctx.plugin_abi_version, Version::new(1, 0, 0));
        assert_eq!(ctx.guest_target, "pe-x86_64");
        assert_eq!(ctx.graphics_api, "vulkan");

        let (vanilla_plan, vanilla_lock) =
            resolve_launch_plugin_plan(&store, "00000001", Some("1.0.0")).unwrap();
        assert!(vanilla_plan.is_none());
        assert_eq!(vanilla_lock.plugin_state, PluginState::Vanilla);

        let xmp_path = write_sample_xmp(tmp.path(), "acme.sample-mod", "00000001");
        let installed = InstalledPlugin::from(store.install_xmp(&xmp_path).unwrap());
        assert_eq!(installed.id, "acme.sample-mod");
        assert_eq!(installed.version, Version::new(1, 2, 0));

        // Unassigned listing (when zero titles exist in library) preserves compatibility & schema.
        let unassigned = list_plugins_in_store(&store, None, None).unwrap();
        assert_eq!(unassigned.title_id, "");
        assert_eq!(unassigned.plugins.len(), 1);
        assert_eq!(
            unassigned.plugins[0].compatibility.status,
            CompatStatus::Compatible
        );
        assert!(unassigned.plugins[0].config_schema.is_some());

        store
            .set_plugin_enabled("00000001", "acme.sample-mod", true)
            .unwrap();
        let updated = update_plugin_settings(
            &store,
            "00000001",
            Some("1.0.0"),
            "acme.sample-mod",
            serde_json::json!({ "fov": 105, "hud_enabled": false, "ignored": null }),
        )
        .unwrap();
        assert!(updated.plugins[0].enabled);
        assert_eq!(
            updated.plugins[0].compatibility.status,
            CompatStatus::Compatible
        );
        assert_eq!(
            updated.plugins[0].effective_settings.get("fov"),
            Some(&serde_json::json!(105))
        );

        let rebound = update_plugin_keybind(
            &store,
            "00000001",
            Some("1.0.0"),
            "acme.sample-mod",
            "toggle_overlay",
            Some("F6".to_owned()),
        )
        .unwrap();
        assert_eq!(rebound.plugins[0].keybinds[0].key, "F6");

        let reset = update_plugin_keybind(
            &store,
            "00000001",
            Some("1.0.0"),
            "acme.sample-mod",
            "toggle_overlay",
            None,
        )
        .unwrap();
        assert_eq!(reset.plugins[0].keybinds[0].key, "F4");

        let (modded_plan, modded_lock) =
            resolve_launch_plugin_plan(&store, "00000001", Some("1.0.0")).unwrap();
        let plan_path = modded_plan.expect("modded launch must emit lockfile path");
        assert!(plan_path.is_file());
        assert_eq!(modded_lock.plugin_state, PluginState::Modded);
        assert_eq!(modded_lock.plugins.len(), 1);

        // Uninstalling an enabled plugin also prunes the stale enabled entry so subsequent launches remain clean.
        uninstall_plugin_in_store(&store, "acme.sample-mod", None).unwrap();
        let (after_uninstall_plan, after_uninstall_lock) =
            resolve_launch_plugin_plan(&store, "00000001", Some("1.0.0")).unwrap();
        assert!(after_uninstall_plan.is_none());
        assert_eq!(after_uninstall_lock.plugin_state, PluginState::Vanilla);
    }

    #[test]
    fn resolve_launch_plugin_plan_surfaces_missing_dependency_error() {
        let tmp = tempfile::tempdir().unwrap();
        let store = plugin_store_for_data_dir(&tmp.path().join("data").display().to_string())
            .expect("store");
        let dll = synthetic_xmp_pe64_dll();
        let dll_sha = sha256_hex(&dll);
        let manifest = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.dependent-mod"
name = "Dependent Mod"
version = "0.1.0"
[[compatibility.titles]]
title_id = "00000001"
[dependencies]
"acme.missing-core" = "^1.0"
[[entrypoints]]
slot = "main"
kind = "native"
abi = "xmp-c11-v1"
plane = "guest"
targets = ["pe-x86_64"]
path = "bin/dep.dll"
sha256 = "{dll_sha}"
"#
        );
        let mut w = XmpWriter::new();
        w.add_deflated("manifest.toml", manifest.as_bytes())
            .unwrap();
        w.add_deflated("bin/dep.dll", &dll).unwrap();
        let xmp = tmp.path().join("dep.xmp");
        w.write_to_path(&xmp).unwrap();

        store.install_xmp(&xmp).unwrap();
        store
            .set_plugin_enabled("00000001", "acme.dependent-mod", true)
            .unwrap();

        let err = resolve_launch_plugin_plan(&store, "00000001", Some("1.0.0"))
            .expect_err("missing dependency must block launch");
        assert!(
            err.contains("acme.missing-core"),
            "expected missing dependency name in error: {err}"
        );
    }
}

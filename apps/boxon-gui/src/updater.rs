//! SHA-256-verified GitHub Releases auto-updater for `boxon-gui` (#318).
//!
//! Checks `https://api.github.com/repos/<owner>/<repo>/releases/latest` using the `Boxon-Launcher`
//! User-Agent, compares semantic versions (`env!("CARGO_PKG_VERSION")` vs release tag), streams
//! release assets, verifies every asset digest against `SHA256SUMS.txt` before touching any
//! installed file, and refuses to apply updates while a title launch or shader warm is active.

use std::collections::HashMap;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use flate2::read::GzDecoder;
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, State};

use crate::backend::AppState;
use crate::config::save_global_config;
use crate::desktop::open_in_file_manager;

pub const DEFAULT_UPDATE_REPO: &str = "CaullenOmdahl/Boxon";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InstallKind {
    AppImage { path: PathBuf },
    PortableLinux { root: PathBuf, exe: PathBuf },
    LocalCacheLinux { exe: PathBuf, bin_dir: PathBuf },
    Windows { exe: PathBuf },
    SystemPackage { distro_hint: String },
}

impl InstallKind {
    pub fn label(&self) -> String {
        match self {
            Self::AppImage { .. } => "Linux AppImage".to_owned(),
            Self::PortableLinux { .. } => "Portable Linux folder".to_owned(),
            Self::LocalCacheLinux { .. } => "Linux user runtime install".to_owned(),
            Self::Windows { .. } => "Windows portable".to_owned(),
            Self::SystemPackage { distro_hint } => format!("System package ({distro_hint})"),
        }
    }

    pub fn can_self_update(&self) -> bool {
        !matches!(self, Self::SystemPackage { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseAssetDto {
    pub name: String,
    pub browser_download_url: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UpdateCheckDto {
    pub current_version: String,
    pub latest_version: String,
    pub tag_name: String,
    pub update_available: bool,
    pub skipped: bool,
    pub release_url: String,
    pub release_notes: String,
    pub install_kind: InstallKind,
    pub install_label: String,
    pub can_self_update: bool,
    pub target_asset_name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateProgressEvent {
    pub stage: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InstallUpdateResult {
    pub applied: bool,
    pub restart_required: bool,
    pub version: String,
    pub message: String,
    pub downloaded_path: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct GithubReleaseApi {
    tag_name: String,
    html_url: String,
    body: Option<String>,
    draft: bool,
    prerelease: bool,
    assets: Vec<ReleaseAssetDto>,
}

#[tauri::command]
pub async fn check_for_updates(
    state: State<'_, AppState>,
    force: Option<bool>,
) -> Result<UpdateCheckDto, String> {
    let force = force.unwrap_or(false);
    let skipped_ver = state
        .global_cfg
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .skipped_update_version
        .clone();
    let kind = detect_install_kind();
    let repo = update_repo();
    let rel = fetch_latest_release(&repo).await?;

    let latest_clean = normalize_version_str(&rel.tag_name).unwrap_or_else(|| rel.tag_name.clone());
    let newer = is_newer_version(CURRENT_VERSION, &rel.tag_name);
    let skipped = !force && !skipped_ver.is_empty() && skipped_ver == rel.tag_name;
    let selected = select_release_assets(&kind, &rel.assets);

    Ok(UpdateCheckDto {
        current_version: CURRENT_VERSION.to_owned(),
        latest_version: latest_clean,
        tag_name: rel.tag_name,
        update_available: newer && !skipped,
        skipped,
        release_url: rel.html_url,
        release_notes: rel.body.unwrap_or_default(),
        install_label: kind.label(),
        can_self_update: kind.can_self_update(),
        install_kind: kind,
        target_asset_name: selected.map(|s| s.primary.name),
    })
}

/// RAII guard that holds `AppState::updating` for the duration of `install_update` (`#326`).
struct UpdateInProgressGuard(Arc<AtomicBool>);

impl UpdateInProgressGuard {
    fn acquire(flag: &Arc<AtomicBool>) -> Result<Self, String> {
        if flag
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err("An update is already in progress.".to_owned());
        }
        Ok(Self(Arc::clone(flag)))
    }
}

impl Drop for UpdateInProgressGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[tauri::command]
// INVARIANT (#318, #326): Refuse self-updates while a game session or shader warm is active,
// hold `AppState::updating` across the entire download+install lifecycle so `launch_title` and
// `warm_title` cannot race, verify every downloaded asset against `SHA256SUMS.txt`, and hold
// `/tmp/boxon-smoke-gate.lock` across shared Linux cache replacements before touching any binary.
pub async fn install_update(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<InstallUpdateResult, String> {
    let _update_guard = UpdateInProgressGuard::acquire(&state.updating)?;
    if state
        .launch_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_active()
    {
        return Err("Stop the active game or shader preparation before installing an update.".to_owned());
    }

    let kind = detect_install_kind();
    let repo = update_repo();
    emit_progress(&app, "checking", 0, 0, "Fetching latest release metadata...");
    let rel = fetch_latest_release(&repo).await?;
    if !is_newer_version(CURRENT_VERSION, &rel.tag_name) {
        return Ok(InstallUpdateResult {
            applied: false,
            restart_required: false,
            version: CURRENT_VERSION.to_owned(),
            message: format!("Already running the latest release (v{CURRENT_VERSION})."),
            downloaded_path: None,
        });
    }

    let selected = select_release_assets(&kind, &rel.assets)
        .ok_or_else(|| format!("No compatible release archive found for {}.", kind.label()))?;
    let sums_asset = rel
        .assets
        .iter()
        .find(|a| a.name == "SHA256SUMS.txt")
        .ok_or_else(|| "Release is missing SHA256SUMS.txt; refusing unverified update.".to_owned())?;

    let client = build_http_client(Duration::from_secs(300))?;
    emit_progress(&app, "verifying", 0, 0, "Downloading SHA256SUMS.txt...");
    let sums_text = client
        .get(&sums_asset.browser_download_url)
        .send()
        .await
        .map_err(|e| format!("Failed to fetch SHA256SUMS.txt: {e}"))?
        .error_for_status()
        .map_err(|e| format!("SHA256SUMS.txt HTTP error: {e}"))?
        .text()
        .await
        .map_err(|e| format!("Could not read SHA256SUMS.txt: {e}"))?;
    let sums = parse_sha256sums(&sums_text);

    let stage_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let primary_path = download_and_verify(&app, &client, &selected.primary, &sums, stage_dir.path()).await?;

    let mut companions = Vec::new();
    for extra in &selected.companions {
        let p = download_and_verify(&app, &client, extra, &sums, stage_dir.path()).await?;
        companions.push((extra.name.clone(), p));
    }

    if state
        .launch_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_active()
    {
        return Err("A game or shader preparation became active; aborting update before modifying files.".to_owned());
    }
    emit_progress(&app, "installing", 1, 1, "Applying verified update...");
    let version_str = rel.tag_name.clone();
    let res = tauri::async_runtime::spawn_blocking(move || {
        apply_verified_install(&kind, &version_str, &primary_path, &companions)
    })
    .await
    .map_err(|e| e.to_string())??;

    emit_progress(&app, "done", 1, 1, &res.message);
    Ok(res)
}

#[tauri::command]
pub fn skip_update_version(state: State<'_, AppState>, version: String) -> Result<(), String> {
    let mut cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner());
    cfg.skipped_update_version = version.trim().to_owned();
    let path = state.config_dir.join("boxon-gui.toml");
    save_global_config(&path, &cfg).map_err(|e| e.to_string())
}

/// Resolves the executable path to spawn when relaunching after an in-place update (`#326`).
///
/// On Linux, atomically replacing the running binary via `rename` causes `/proc/self/exe` (and
/// therefore `std::env::current_exe()`) to carry a trailing `" (deleted)"` suffix. Stripping that
/// suffix targets the newly installed binary at the original path.
pub fn resolve_relaunch_path(
    appimage_env: Option<&str>,
    current_exe: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = appimage_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(p));
    }
    let exe = current_exe?;
    if exe.as_os_str().is_empty() {
        return None;
    }
    #[cfg(unix)]
    if let Some(s) = exe.to_str()
        && let Some(stripped) = s.strip_suffix(" (deleted)")
    {
        return Some(PathBuf::from(stripped));
    }
    Some(exe.to_path_buf())
}

/// Returns `true` when relaunching an AppImage whose inherited `BOXON_BIN_DIR` points inside
/// the exiting AppImage's `$APPDIR` FUSE mount (which will unmount on exit).
///
/// Clearing `BOXON_BIN_DIR` lets the new `AppRun` populate its fresh `$HERE/usr/lib/boxon`
/// while preserving any explicit user override pointing outside `$APPDIR`.
fn should_clear_appimage_bin_dir(
    appimage_env: Option<&str>,
    appdir_env: Option<&str>,
    bin_dir_env: Option<&str>,
) -> bool {
    let is_appimage = appimage_env.map(str::trim).is_some_and(|s| !s.is_empty());
    if !is_appimage {
        return false;
    }
    let Some(appdir) = appdir_env.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let Some(bin_dir) = bin_dir_env.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    Path::new(bin_dir).starts_with(Path::new(appdir))
}

#[tauri::command]
pub fn relaunch_after_update(app: AppHandle) -> Result<(), String> {
    let appimage = std::env::var("APPIMAGE").ok();
    let appdir = std::env::var("APPDIR").ok();
    let bin_dir = std::env::var("BOXON_BIN_DIR").ok();
    let cur = std::env::current_exe().ok();
    let target = resolve_relaunch_path(appimage.as_deref(), cur.as_deref())
        .ok_or_else(|| "Could not determine launcher executable path.".to_owned())?;
    let mut cmd = Command::new(&target);
    // INVARIANT (#328): `AppRun` exports `BOXON_BIN_DIR="${BOXON_BIN_DIR:-$HERE/usr/lib/boxon}"`;
    // scrub inherited `BOXON_BIN_DIR` when it points inside the exiting AppImage's `$APPDIR` mount
    // so the relaunched AppImage does not inherit a dead FUSE mount path.
    if should_clear_appimage_bin_dir(appimage.as_deref(), appdir.as_deref(), bin_dir.as_deref()) {
        cmd.env_remove("BOXON_BIN_DIR");
    }
    cmd.spawn()
        .map_err(|e| format!("Failed to relaunch {}: {e}", target.display()))?;
    app.exit(0);
    Ok(())
}

/// Removes leftover `*.exe.old` backups from an earlier Windows self-update.
pub fn cleanup_stale_old_exe() {
    #[cfg(windows)]
    if let Ok(cur) = std::env::current_exe() {
        let old = PathBuf::from(format!("{}.old", cur.display()));
        let _ = std::fs::remove_file(&old);
        if let Some(parent) = cur.parent() {
            let _ = std::fs::remove_file(parent.join("boxon-release.exe.old"));
            let _ = std::fs::remove_file(parent.join("boxon.exe.old"));
        }
    }
}

fn update_repo() -> String {
    std::env::var("BOXON_UPDATE_REPO")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_UPDATE_REPO.to_owned())
}

fn build_http_client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(format!("Boxon-Launcher/{CURRENT_VERSION}"))
        .timeout(timeout)
        .build()
        .map_err(|e| format!("Could not create HTTP client: {e}"))
}

async fn fetch_latest_release(repo: &str) -> Result<GithubReleaseApi, String> {
    let client = build_http_client(Duration::from_secs(20))?;
    let url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let rel: GithubReleaseApi = client
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub Releases: {e}"))?
        .error_for_status()
        .map_err(|e| format!("GitHub Releases returned error: {e}"))?
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub release metadata: {e}"))?;
    if rel.draft || rel.prerelease {
        return Err("Latest GitHub release is marked draft/prerelease.".to_owned());
    }
    Ok(rel)
}

async fn download_and_verify(
    app: &AppHandle,
    client: &reqwest::Client,
    asset: &ReleaseAssetDto,
    sums: &HashMap<String, String>,
    dir: &Path,
) -> Result<PathBuf, String> {
    let expected_hex = sums.get(&asset.name).ok_or_else(|| {
        format!(
            "SHA256SUMS.txt does not contain checksum for {}; refusing update.",
            asset.name
        )
    })?;

    let dest = dir.join(&asset.name);
    let mut resp = client
        .get(&asset.browser_download_url)
        .send()
        .await
        .map_err(|e| format!("Failed downloading {}: {e}", asset.name))?
        .error_for_status()
        .map_err(|e| format!("HTTP error downloading {}: {e}", asset.name))?;

    let total = resp.content_length().unwrap_or(asset.size);
    let mut file = std::fs::File::create(&dest).map_err(|e| e.to_string())?;
    let mut downloaded = 0u64;
    let mut last_emit = 0u64;
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        std::io::Write::write_all(&mut file, &chunk).map_err(|e| e.to_string())?;
        downloaded += chunk.len() as u64;
        if downloaded - last_emit >= 256 * 1024 || downloaded == total {
            last_emit = downloaded;
            emit_progress(
                app,
                "downloading",
                downloaded,
                total,
                &format!("Downloading {}...", asset.name),
            );
        }
    }
    drop(file);

    emit_progress(
        app,
        "verifying",
        downloaded,
        total,
        &format!("Verifying SHA-256 checksum for {}...", asset.name),
    );
    if let Err(err) = verify_sha256_file(&dest, expected_hex) {
        let _ = std::fs::remove_file(&dest);
        return Err(err);
    }
    Ok(dest)
}

fn emit_progress(app: &AppHandle, stage: &str, downloaded: u64, total: u64, message: &str) {
    let _ = app.emit(
        "update-progress",
        UpdateProgressEvent {
            stage: stage.to_owned(),
            downloaded_bytes: downloaded,
            total_bytes: total,
            message: message.to_owned(),
        },
    );
}

pub fn normalize_version_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    Version::parse(trimmed).ok().map(|v| v.to_string())
}

pub fn is_newer_version(current: &str, tag_name: &str) -> bool {
    let (Some(cur), Some(lat)) = (
        normalize_version_str(current).and_then(|s| Version::parse(&s).ok()),
        normalize_version_str(tag_name).and_then(|s| Version::parse(&s).ok()),
    ) else {
        return false;
    };
    lat > cur
}

pub fn parse_sha256sums(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let (Some(hex), Some(rest)) = (parts.next(), parts.next()) else {
            continue;
        };
        if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let file = rest.trim().trim_start_matches('*').trim_start_matches("./");
        let name = Path::new(file)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(file);
        if !name.is_empty() {
            map.insert(name.to_owned(), hex.to_ascii_lowercase());
        }
    }
    map
}

pub fn verify_sha256_file(path: &Path, expected_hex: &str) -> Result<(), String> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("Could not open {} for SHA-256 check: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let got = format!("{:x}", hasher.finalize());
    if got != expected_hex.to_ascii_lowercase() {
        return Err(format!(
            "SHA-256 verification failed for {} (expected {}, got {}).",
            path.display(),
            expected_hex,
            got
        ));
    }
    Ok(())
}

/// Resolves the Linux runtime cache bin directory with the same precedence as `runner.rs`
/// (`BOXON_BIN_DIR` -> `$XDG_CACHE_HOME/boxon-vulkan/bin` -> `$HOME/.cache/boxon-vulkan/bin`).
// INVARIANT (#326): Keep precedence identical to `runner::default_runtime_bin_dir` (Rule 10).
pub fn resolve_cache_bin_dir(
    boxon_bin_dir: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&str>,
) -> PathBuf {
    if let Some(p) = boxon_bin_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(p);
    }
    if let Some(xdg) = xdg_cache_home.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(xdg).join("boxon-vulkan/bin");
    }
    if let Some(h) = home.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(h).join(".cache/boxon-vulkan/bin");
    }
    PathBuf::from("/tmp/boxon-vulkan/bin")
}

fn default_cache_bin_dir() -> PathBuf {
    let bin_override = std::env::var("BOXON_BIN_DIR").ok();
    let xdg = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var("HOME").ok();
    resolve_cache_bin_dir(bin_override.as_deref(), xdg.as_deref(), home.as_deref())
}

pub fn detect_install_kind() -> InstallKind {
    let appimage = std::env::var("APPIMAGE").ok();
    let cur = std::env::current_exe().unwrap_or_default();
    let cache = default_cache_bin_dir();
    detect_install_kind_from(cfg!(windows), appimage.as_deref(), &cur, &cache, detect_distro_pkg())
}

fn detect_distro_pkg() -> &'static str {
    if Path::new("/etc/arch-release").exists() || Path::new("/usr/bin/pacman").exists() {
        "arch"
    } else if Path::new("/etc/fedora-release").exists() || Path::new("/etc/redhat-release").exists() {
        "rpm"
    } else if Path::new("/etc/debian_version").exists() {
        "deb"
    } else {
        "tar"
    }
}

pub fn detect_install_kind_from(
    is_windows: bool,
    appimage_env: Option<&str>,
    current_exe: &Path,
    cache_bin_dir: &Path,
    distro_pkg: &str,
) -> InstallKind {
    if is_windows {
        return InstallKind::Windows {
            exe: current_exe.to_path_buf(),
        };
    }
    if let Some(p) = appimage_env.map(str::trim).filter(|s| !s.is_empty()) {
        return InstallKind::AppImage {
            path: PathBuf::from(p),
        };
    }
    if let Some(bin_parent) = current_exe.parent()
        && bin_parent.file_name().and_then(|s| s.to_str()) == Some("bin")
        && let Some(root) = bin_parent.parent()
        && root != Path::new("/usr")
        && root != Path::new("/usr/local")
        && root.join("lib/boxon").is_dir()
    {
        return InstallKind::PortableLinux {
            root: root.to_path_buf(),
            exe: current_exe.to_path_buf(),
        };
    }
    let s = current_exe.display().to_string();
    if s.starts_with("/usr/bin/") || s.starts_with("/usr/local/bin/") || s.starts_with("/opt/") {
        return InstallKind::SystemPackage {
            distro_hint: distro_pkg.to_owned(),
        };
    }
    InstallKind::LocalCacheLinux {
        exe: current_exe.to_path_buf(),
        bin_dir: cache_bin_dir.to_path_buf(),
    }
}

pub struct SelectedAssets {
    pub primary: ReleaseAssetDto,
    pub companions: Vec<ReleaseAssetDto>,
}

pub fn select_release_assets(kind: &InstallKind, assets: &[ReleaseAssetDto]) -> Option<SelectedAssets> {
    let find_exact = |name: &str| assets.iter().find(|a| a.name == name).cloned();
    let find_suffix = |suffix: &str| assets.iter().find(|a| a.name.ends_with(suffix)).cloned();

    match kind {
        InstallKind::AppImage { .. } => find_suffix("-x86_64.AppImage")
            .or_else(|| find_suffix(".AppImage"))
            .map(|primary| SelectedAssets {
                primary,
                companions: Vec::new(),
            }),
        InstallKind::PortableLinux { .. } | InstallKind::LocalCacheLinux { .. } => {
            find_exact("boxon-linux-x86_64.tar.gz").map(|primary| SelectedAssets {
                primary,
                companions: Vec::new(),
            })
        }
        InstallKind::Windows { exe } => {
            let primary = find_exact("boxon-gui-windows-x86_64.exe")?;
            let mut companions = Vec::new();
            if let Some(dir) = exe.parent()
                && (dir.join("boxon-release.exe").exists() || dir.join("boxon.exe").exists())
                && let Some(rt) = find_exact("boxon-windows-x86_64.exe")
            {
                companions.push(rt);
            }
            Some(SelectedAssets {
                primary,
                companions,
            })
        }
        InstallKind::SystemPackage { distro_hint } => {
            let primary = match distro_hint.as_str() {
                "arch" => find_suffix("-x86_64.pkg.tar.zst"),
                "rpm" => find_suffix(".x86_64.rpm"),
                "deb" => find_suffix("_amd64.deb"),
                _ => None,
            }
            .or_else(|| find_exact("boxon-linux-x86_64.tar.gz"))?;
            Some(SelectedAssets {
                primary,
                companions: Vec::new(),
            })
        }
    }
}

fn apply_verified_install(
    kind: &InstallKind,
    version_tag: &str,
    primary_file: &Path,
    companions: &[(String, PathBuf)],
) -> Result<InstallUpdateResult, String> {
    match kind {
        InstallKind::AppImage { path } => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mut perm = std::fs::metadata(primary_file)
                    .map_err(|e| e.to_string())?
                    .permissions();
                perm.set_mode(0o755);
                std::fs::set_permissions(primary_file, perm).map_err(|e| e.to_string())?;
            }
            atomic_replace_file(primary_file, path)?;
            Ok(InstallUpdateResult {
                applied: true,
                restart_required: true,
                version: version_tag.to_owned(),
                message: format!("Updated AppImage to {version_tag}. Restart Boxon to finish."),
                downloaded_path: None,
            })
        }
        InstallKind::PortableLinux { root, .. } => {
            apply_tar_gz_to_dirs(primary_file, &root.join("bin"), &root.join("lib/boxon"), None)?;
            Ok(InstallUpdateResult {
                applied: true,
                restart_required: true,
                version: version_tag.to_owned(),
                message: format!("Updated portable Boxon installation to {version_tag}. Restart Boxon to finish."),
                downloaded_path: None,
            })
        }
        InstallKind::LocalCacheLinux { exe, bin_dir } => {
            let lock_path = Path::new("/tmp/boxon-smoke-gate.lock");
            if let Ok(status) = Command::new("flock")
                .args(["-w", "10", "/tmp/boxon-smoke-gate.lock", "true"])
                .status()
                && !status.success()
                && lock_path.exists()
            {
                return Err(
                    "Another Boxon GPU/build process holds /tmp/boxon-smoke-gate.lock; try again once it finishes."
                        .to_owned(),
                );
            }
            let staging = tempfile::tempdir_in(primary_file.parent().unwrap_or_else(|| Path::new("/tmp")))
                .map_err(|e| e.to_string())?;
            unpack_tar_gz_checked(primary_file, staging.path())?;
            let bin_dst = exe.parent().unwrap_or(bin_dir);

            #[cfg(unix)]
            {
                let bin_src = staging.path().join("bin");
                let lib_src = staging.path().join("lib/boxon");
                // Hold the host GPU/bin lock across runtime replacement when targeting shared cache,
                // atomically replacing every file in `bin/` and `lib/boxon/` (preserving symlinks)
                // without non-atomic in-place `cp -a` overwrites (#326).
                let cmd_res = Command::new("flock")
                    .arg("-w")
                    .arg("10")
                    .arg("/tmp/boxon-smoke-gate.lock")
                    .arg("sh")
                    .arg("-c")
                    .arg(
                        "set -e; src_bin=\"$1\"; src_lib=\"$2\"; dst_bin=\"$3\"; dst_lib=\"$4\"; exe_dst=\"$5\"; \
                         copy_tree_atomic() { \
                           s=\"$1\"; d=\"$2\"; [ -d \"$s\" ] || return 0; mkdir -p \"$d\"; \
                           (cd \"$s\" && find . -mindepth 1) | while IFS= read -r rel; do \
                             rel=\"${rel#./}\"; sp=\"$s/$rel\"; dp=\"$d/$rel\"; \
                             if [ -L \"$sp\" ]; then mkdir -p \"$(dirname \"$dp\")\"; ln -snf \"$(readlink \"$sp\")\" \"$dp\"; \
                             elif [ -d \"$sp\" ]; then mkdir -p \"$dp\"; \
                             elif [ -f \"$sp\" ]; then mkdir -p \"$(dirname \"$dp\")\"; tmp=\"$dp.boxon-upd.$$\"; cp -p \"$sp\" \"$tmp\" && mv -f \"$tmp\" \"$dp\"; fi; \
                           done; \
                         }; \
                         copy_tree_atomic \"$src_bin\" \"$dst_bin\"; \
                         if [ -f \"$src_bin/boxon-gui\" ] && [ \"$exe_dst\" != \"$dst_bin/boxon-gui\" ]; then \
                           mkdir -p \"$(dirname \"$exe_dst\")\"; \
                           tmp=\"$exe_dst.boxon-upd.$$\"; cp -p \"$src_bin/boxon-gui\" \"$tmp\" && chmod 755 \"$tmp\" && mv -f \"$tmp\" \"$exe_dst\"; \
                         fi; \
                         copy_tree_atomic \"$src_lib\" \"$dst_lib\"",
                    )
                    .arg("--")
                    .arg(&bin_src)
                    .arg(&lib_src)
                    .arg(bin_dst)
                    .arg(bin_dir)
                    .arg(exe)
                    .status();
                match cmd_res {
                    Ok(st) if st.success() => {}
                    Ok(st) => {
                        return Err(format!(
                            "Could not acquire /tmp/boxon-smoke-gate.lock or update files atomically (exit {:?}).",
                            st.code()
                        ));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {
                        apply_unpacked_tree(staging.path(), bin_dst, bin_dir, Some(exe))?;
                    }
                    Err(e) => {
                        return Err(format!("Failed running flock for runtime update: {e}"));
                    }
                }
            }
            #[cfg(not(unix))]
            {
                apply_unpacked_tree(staging.path(), bin_dst, bin_dir, Some(exe))?;
            }
            Ok(InstallUpdateResult {
                applied: true,
                restart_required: true,
                version: version_tag.to_owned(),
                message: format!("Updated Boxon launcher and runtime to {version_tag}. Restart Boxon to finish."),
                downloaded_path: None,
            })
        }
        InstallKind::Windows { exe } => {
            replace_file_with_old_backup(primary_file, exe)?;
            if let Some((_, rt_src)) = companions.iter().find(|(n, _)| n == "boxon-windows-x86_64.exe")
                && let Some(dir) = exe.parent()
            {
                let target_rt = if dir.join("boxon-release.exe").exists() {
                    dir.join("boxon-release.exe")
                } else {
                    dir.join("boxon.exe")
                };
                replace_file_with_old_backup(rt_src, &target_rt)?;
            }
            Ok(InstallUpdateResult {
                applied: true,
                restart_required: true,
                version: version_tag.to_owned(),
                message: format!("Updated Boxon to {version_tag}. Restart Boxon to launch the new version."),
                downloaded_path: None,
            })
        }
        InstallKind::SystemPackage { .. } => {
            let downloads = default_downloads_dir();
            std::fs::create_dir_all(&downloads).map_err(|e| e.to_string())?;
            let fname = primary_file
                .file_name()
                .ok_or_else(|| "Missing asset filename.".to_owned())?;
            let dest = downloads.join(fname);
            atomic_replace_file(primary_file, &dest)?;
            let _ = open_in_file_manager(&downloads);
            Ok(InstallUpdateResult {
                applied: false,
                restart_required: false,
                version: version_tag.to_owned(),
                message: format!(
                    "Verified SHA-256 and saved {} to {}. Install it with your package manager.",
                    fname.to_string_lossy(),
                    downloads.display()
                ),
                downloaded_path: Some(dest.display().to_string()),
            })
        }
    }
}

fn default_downloads_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DOWNLOAD_DIR")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join("Downloads");
    }
    PathBuf::from("/tmp")
}

fn atomic_replace_file(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = dst.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::copy(src, &tmp).map_err(|e| format!("Failed copying to {}: {e}", tmp.display()))?;
    #[cfg(unix)]
    if let Ok(meta) = std::fs::metadata(src) {
        let _ = std::fs::set_permissions(&tmp, meta.permissions());
    }
    std::fs::rename(&tmp, dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("Failed replacing {}: {e}", dst.display())
    })
}

/// Unpacks `boxon-linux-x86_64.tar.gz` safely and atomically updates `bin_dst` and `lib_dst`.
pub fn apply_tar_gz_to_dirs(
    tar_gz: &Path,
    bin_dst: &Path,
    lib_dst: &Path,
    gui_exe_override: Option<&Path>,
) -> Result<(), String> {
    let staging = tempfile::tempdir().map_err(|e| e.to_string())?;
    unpack_tar_gz_checked(tar_gz, staging.path())?;
    apply_unpacked_tree(staging.path(), bin_dst, lib_dst, gui_exe_override)
}

fn unpack_tar_gz_checked(tar_gz: &Path, out_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(tar_gz).map_err(|e| e.to_string())?;
    let dec = GzDecoder::new(file);
    let mut ar = tar::Archive::new(dec);
    ar.set_preserve_permissions(true);

    for entry in ar.entries().map_err(|e| e.to_string())? {
        let mut entry = entry.map_err(|e| e.to_string())?;
        let rel = entry.path().map_err(|e| e.to_string())?.into_owned();
        let mut comps = rel.components();
        // Strip top-level archive folder (e.g. `boxon-linux-x86_64/...`) safely.
        let _first = comps.next();
        let stripped: PathBuf = comps.collect();
        if stripped.as_os_str().is_empty() {
            continue;
        }
        for c in stripped.components() {
            match c {
                Component::Normal(_) => {}
                _ => {
                    return Err(format!(
                        "Refusing unsafe path in update archive: {}",
                        rel.display()
                    ));
                }
            }
        }
        let target = out_dir.join(&stripped);
        if entry.header().entry_type().is_dir() {
            std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
        } else if entry.header().entry_type().is_symlink() {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let _ = std::fs::remove_file(&target);
            #[cfg(unix)]
            if let Some(link_target) = entry.link_name().map_err(|e| e.to_string())? {
                std::os::unix::fs::symlink(link_target, &target).map_err(|e| e.to_string())?;
            }
        } else if entry.header().entry_type().is_file() {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out = std::fs::File::create(&target).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            if let Ok(mode) = entry.header().mode() {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(mode));
            }
        }
    }
    Ok(())
}

fn apply_unpacked_tree(
    unpacked: &Path,
    bin_dst: &Path,
    lib_dst: &Path,
    gui_exe_override: Option<&Path>,
) -> Result<(), String> {
    let bin_src = unpacked.join("bin");
    if bin_src.is_dir() {
        copy_tree_atomic(&bin_src, bin_dst)?;
    }
    if let Some(exe_dst) = gui_exe_override {
        let gui_src = bin_src.join("boxon-gui");
        if gui_src.is_file() && exe_dst != bin_dst.join("boxon-gui") {
            atomic_replace_file(&gui_src, exe_dst)?;
        }
    }
    let lib_src = unpacked.join("lib/boxon");
    if lib_src.is_dir() {
        copy_tree_atomic(&lib_src, lib_dst)?;
    }
    Ok(())
}

fn copy_tree_atomic(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        if meta.file_type().is_symlink() {
            #[cfg(unix)]
            {
                let link_target = std::fs::read_link(&path).map_err(|e| e.to_string())?;
                let _ = std::fs::remove_file(&target);
                std::os::unix::fs::symlink(link_target, &target).map_err(|e| e.to_string())?;
            }
        } else if meta.is_dir() {
            copy_tree_atomic(&path, &target)?;
        } else if meta.is_file() {
            atomic_replace_file(&path, &target)?;
        }
    }
    Ok(())
}

/// Replaces `dst` with `src` by moving any existing `dst` aside to `dst.old` first, and restores
/// `dst.old` if copying `src` fails (`#326`).
fn replace_file_with_old_backup(src: &Path, dst: &Path) -> Result<(), String> {
    let old = PathBuf::from(format!("{}.old", dst.display()));
    let _ = std::fs::remove_file(&old);
    let had_existing = dst.exists();
    if had_existing {
        std::fs::rename(dst, &old)
            .map_err(|e| format!("Could not move existing {} aside: {e}", dst.display()))?;
    }
    if let Err(err) = std::fs::copy(src, dst) {
        if had_existing {
            let _ = std::fs::rename(&old, dst);
        }
        return Err(format!("Failed writing updated {}: {err}", dst.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    #[test]
    fn semver_comparison_handles_tags_and_prereleases() {
        assert!(!is_newer_version("0.12.0", "v0.12.0"));
        assert!(is_newer_version("0.12.0", "v0.12.1"));
        assert!(is_newer_version("0.12.0", "v0.13.0"));
        assert!(!is_newer_version("0.12.0", "v0.12.0-rc.1"));
        assert!(!is_newer_version("0.12.0", "v0.11.0"));
        assert!(!is_newer_version("0.12.0", "not-a-version"));
    }

    #[test]
    fn sha256sums_parser_and_verifier_reject_mismatch() {
        let raw = "\
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  ./boxon-linux-x86_64.tar.gz
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa *Boxon-0.13.0-x86_64.AppImage
bad-line
";
        let map = parse_sha256sums(raw);
        assert_eq!(map.len(), 2);
        let tmp = tempfile::tempdir().unwrap();
        let f = tmp.path().join("empty.bin");
        std::fs::write(&f, b"").unwrap();
        verify_sha256_file(&f, &map["boxon-linux-x86_64.tar.gz"]).unwrap();
        let err = verify_sha256_file(&f, &map["Boxon-0.13.0-x86_64.AppImage"]).unwrap_err();
        assert!(err.contains("SHA-256 verification failed"), "{err}");
    }

    #[test]
    fn detect_install_kind_covers_all_five_modes() {
        let tmp = tempfile::tempdir().unwrap();
        let portable_root = tmp.path().join("portable");
        std::fs::create_dir_all(portable_root.join("bin")).unwrap();
        std::fs::create_dir_all(portable_root.join("lib/boxon")).unwrap();

        assert_eq!(
            detect_install_kind_from(true, None, Path::new("C:\\Boxon\\boxon-gui.exe"), tmp.path(), "tar"),
            InstallKind::Windows {
                exe: PathBuf::from("C:\\Boxon\\boxon-gui.exe")
            }
        );
        assert_eq!(
            detect_install_kind_from(false, Some("/opt/Boxon.AppImage"), Path::new("/tmp/.mount/AppRun"), tmp.path(), "arch"),
            InstallKind::AppImage {
                path: PathBuf::from("/opt/Boxon.AppImage")
            }
        );
        assert_eq!(
            detect_install_kind_from(false, None, &portable_root.join("bin/boxon-gui"), tmp.path(), "arch"),
            InstallKind::PortableLinux {
                root: portable_root.clone(),
                exe: portable_root.join("bin/boxon-gui")
            }
        );
        assert_eq!(
            detect_install_kind_from(false, None, Path::new("/usr/bin/boxon-gui"), tmp.path(), "arch"),
            InstallKind::SystemPackage {
                distro_hint: "arch".to_owned()
            }
        );
        assert_eq!(
            detect_install_kind_from(false, None, Path::new("/home/u/.local/bin/boxon-gui"), tmp.path(), "arch"),
            InstallKind::LocalCacheLinux {
                exe: PathBuf::from("/home/u/.local/bin/boxon-gui"),
                bin_dir: tmp.path().to_path_buf()
            }
        );
    }

    #[test]
    fn select_release_assets_matches_real_v012_names() {
        let assets: Vec<ReleaseAssetDto> = [
            "boxon-0.12.0-1-x86_64.pkg.tar.zst",
            "boxon-0.12.0-1.x86_64.rpm",
            "Boxon-0.12.0-x86_64.AppImage",
            "boxon-gui-windows-x86_64.exe",
            "boxon-linux-x86_64.tar.gz",
            "boxon-windows-x86_64.exe",
            "boxon_0.12.0-1_amd64.deb",
            "SHA256SUMS.txt",
        ]
        .iter()
        .map(|n| ReleaseAssetDto {
            name: (*n).to_owned(),
            browser_download_url: format!("https://example.invalid/{n}"),
            size: 1,
        })
        .collect();

        assert_eq!(
            select_release_assets(
                &InstallKind::AppImage {
                    path: PathBuf::from("/a.AppImage")
                },
                &assets
            )
            .unwrap()
            .primary
            .name,
            "Boxon-0.12.0-x86_64.AppImage"
        );
        assert_eq!(
            select_release_assets(
                &InstallKind::SystemPackage {
                    distro_hint: "arch".to_owned()
                },
                &assets
            )
            .unwrap()
            .primary
            .name,
            "boxon-0.12.0-1-x86_64.pkg.tar.zst"
        );
        assert_eq!(
            select_release_assets(
                &InstallKind::SystemPackage {
                    distro_hint: "deb".to_owned()
                },
                &assets
            )
            .unwrap()
            .primary
            .name,
            "boxon_0.12.0-1_amd64.deb"
        );
        assert_eq!(
            select_release_assets(
                &InstallKind::LocalCacheLinux {
                    exe: PathBuf::from("/x"),
                    bin_dir: PathBuf::from("/y")
                },
                &assets
            )
            .unwrap()
            .primary
            .name,
            "boxon-linux-x86_64.tar.gz"
        );
    }

    #[test]
    fn portable_tar_gz_extracts_atomically_and_preserves_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let tar_path = tmp.path().join("boxon-linux-x86_64.tar.gz");
        {
            let f = std::fs::File::create(&tar_path).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = tar::Builder::new(enc);

            let mut h1 = tar::Header::new_gnu();
            let gui_bytes = b"new-gui-binary";
            h1.set_size(gui_bytes.len() as u64);
            h1.set_mode(0o755);
            h1.set_cksum();
            tar.append_data(&mut h1, "boxon-linux-x86_64/bin/boxon-gui", &gui_bytes[..])
                .unwrap();

            let mut h2 = tar::Header::new_gnu();
            let lib_bytes = b"new-vkback-so";
            h2.set_size(lib_bytes.len() as u64);
            h2.set_mode(0o755);
            h2.set_cksum();
            tar.append_data(
                &mut h2,
                "boxon-linux-x86_64/lib/boxon/libvkback_unix.so",
                &lib_bytes[..],
            )
            .unwrap();

            #[cfg(unix)]
            {
                let mut h3 = tar::Header::new_gnu();
                h3.set_entry_type(tar::EntryType::Symlink);
                h3.set_size(0);
                h3.set_mode(0o777);
                h3.set_cksum();
                tar.append_link(
                    &mut h3,
                    "boxon-linux-x86_64/lib/boxon/wine/x86_64-unix/boxon_vkback.so",
                    "../../libvkback_unix.so",
                )
                .unwrap();
            }

            let enc = tar.into_inner().unwrap();
            enc.finish().unwrap();
        }

        let bin_dst = tmp.path().join("install/bin");
        let lib_dst = tmp.path().join("install/lib/boxon");
        apply_tar_gz_to_dirs(&tar_path, &bin_dst, &lib_dst, None).unwrap();
        assert_eq!(std::fs::read(bin_dst.join("boxon-gui")).unwrap(), b"new-gui-binary");
        assert_eq!(std::fs::read(lib_dst.join("libvkback_unix.so")).unwrap(), b"new-vkback-so");
        #[cfg(unix)]
        {
            let link = std::fs::read_link(lib_dst.join("wine/x86_64-unix/boxon_vkback.so")).unwrap();
            assert_eq!(link, PathBuf::from("../../libvkback_unix.so"));
        }
    }

    #[test]
    fn relaunch_path_strips_linux_deleted_suffix_and_prefers_appimage() {
        assert_eq!(
            resolve_relaunch_path(
                Some("/opt/Boxon-0.13.0-x86_64.AppImage"),
                Some(Path::new("/tmp/.mount/AppRun (deleted)"))
            ),
            Some(PathBuf::from("/opt/Boxon-0.13.0-x86_64.AppImage"))
        );
        #[cfg(unix)]
        assert_eq!(
            resolve_relaunch_path(None, Some(Path::new("/home/u/.local/bin/boxon-gui (deleted)"))),
            Some(PathBuf::from("/home/u/.local/bin/boxon-gui"))
        );
        assert_eq!(
            resolve_relaunch_path(None, Some(Path::new("/home/u/.local/bin/boxon-gui"))),
            Some(PathBuf::from("/home/u/.local/bin/boxon-gui"))
        );
        assert_eq!(resolve_relaunch_path(None, None), None);
    }

    #[test]
    fn resolve_cache_bin_dir_matches_runner_precedence() {
        assert_eq!(
            resolve_cache_bin_dir(Some("/tmp/private-bin"), Some("/xdg"), Some("/home/u")),
            PathBuf::from("/tmp/private-bin")
        );
        assert_eq!(
            resolve_cache_bin_dir(Some("  "), Some("/xdg-cache"), Some("/home/u")),
            PathBuf::from("/xdg-cache/boxon-vulkan/bin")
        );
        assert_eq!(
            resolve_cache_bin_dir(None, None, Some("/home/u")),
            PathBuf::from("/home/u/.cache/boxon-vulkan/bin")
        );
        assert_eq!(
            resolve_cache_bin_dir(None, None, None),
            PathBuf::from("/tmp/boxon-vulkan/bin")
        );
    }

    #[test]
    fn update_guard_blocks_concurrent_installs_and_releases_on_drop() {
        let flag = Arc::new(AtomicBool::new(false));
        {
            let _g1 = UpdateInProgressGuard::acquire(&flag).unwrap();
            assert!(flag.load(Ordering::Acquire));
            let err = UpdateInProgressGuard::acquire(&flag).err().unwrap();
            assert!(err.contains("already in progress"), "{err}");
        }
        assert!(!flag.load(Ordering::Acquire));
        assert!(UpdateInProgressGuard::acquire(&flag).is_ok());
    }

    #[test]
    fn replace_file_with_old_backup_rolls_back_on_copy_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dst = tmp.path().join("boxon-release.exe");
        std::fs::write(&dst, b"original-runtime").unwrap();
        let missing_src = tmp.path().join("does-not-exist.exe");

        let err = replace_file_with_old_backup(&missing_src, &dst).unwrap_err();
        assert!(err.contains("Failed writing updated"), "{err}");
        assert_eq!(std::fs::read(&dst).unwrap(), b"original-runtime");
        assert!(!tmp.path().join("boxon-release.exe.old").exists());
    }

    #[test]
    fn appimage_relaunch_clears_stale_appdir_bin_dir_but_keeps_user_override() {
        // INVARIANT (#328): AppImage relaunch scrubs old `$APPDIR` mount path, never user overrides.
        assert!(should_clear_appimage_bin_dir(
            Some("/opt/Boxon-0.13.0-x86_64.AppImage"),
            Some("/tmp/.mount_Boxon123"),
            Some("/tmp/.mount_Boxon123/usr/lib/boxon"),
        ));
        assert!(!should_clear_appimage_bin_dir(
            Some("/opt/Boxon-0.13.0-x86_64.AppImage"),
            Some("/tmp/.mount_Boxon123"),
            Some("/home/user/custom-bin"),
        ));
        assert!(!should_clear_appimage_bin_dir(
            None,
            Some("/tmp/.mount_Boxon123"),
            Some("/tmp/.mount_Boxon123/usr/lib/boxon"),
        ));
        assert!(!should_clear_appimage_bin_dir(
            Some("/opt/Boxon-0.13.0-x86_64.AppImage"),
            None,
            Some("/tmp/.mount_Boxon123/usr/lib/boxon"),
        ));
    }

    #[test]
    fn tauri_conf_version_matches_cargo_pkg_version() {
        // INVARIANT (#328): keep Tauri bundle metadata version locked to workspace `Cargo.toml`.
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).expect("valid tauri.conf.json");
        assert_eq!(
            conf.get("version").and_then(serde_json::Value::as_str),
            Some(CURRENT_VERSION),
            "apps/boxon-gui/tauri.conf.json version must match Cargo.toml workspace version"
        );
    }
}

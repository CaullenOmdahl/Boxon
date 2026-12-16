//! Ed25519-signed channel updater, promote-never-rebuild gate, and persistent rollback for `boxon-gui` (#318, #339).
//!
//! Supports `Stable` and `Beta` channels whose membership is strictly authoritative from a signed
//! [`SignedReleaseManifest`] (never inferred from version digit patterns), verifies every downloaded
//! artifact's SHA-256 checksum before touching any installed file, preserves pre-`1.0.0`
//! `SHA256SUMS.txt` fallback when no signed manifest is published yet, refuses self-updates on
//! `InstallKind::SystemPackage`, and archives the active installation into
//! `<data_dir>/rollback/<version>/` for atomic one-click rollback.

use std::collections::{BTreeMap, HashMap};
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use flate2::read::GzDecoder;
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_UPDATE_REPO: &str = "CaullenOmdahl/Boxon";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SIGNED_MANIFEST_ASSET_NAME: &str = "boxon-release-manifest.json";

/// Embedded Ed25519 release-signing verifying key (`32` bytes).
/// Valid compressed Edwards25519 point; replaced by the production release key for `1.0.0+`.
pub const EMBEDDED_RELEASE_PUBLIC_KEY: [u8; 32] = [
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
];

/// Authoritative update channel selected by the user (#339).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpdateChannel {
    Stable,
    Beta,
}

impl UpdateChannel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Beta => "beta",
        }
    }

    #[allow(dead_code)] // Stage 3 Slint consumer
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("beta") {
            Self::Beta
        } else {
            Self::Stable
        }
    }
}

/// One downloadable artifact entry inside a [`SignedReleaseEntry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestArtifact {
    pub name: String,
    pub sha256: String,
    pub url: String,
    pub size: u64,
}

/// One signed release record inside a [`SignedReleaseManifest`] (#339).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedReleaseEntry {
    pub version: String,
    pub channel: UpdateChannel,
    pub promoted_from_beta: bool,
    pub beta_soak_hours: Option<u32>,
    pub shader_reprep_required: bool,
    pub notes: Vec<String>,
    pub published_at: String,
    pub assets: Vec<ManifestArtifact>,
}

/// Ed25519-signed release catalog listing `Stable` and `Beta` releases (#339).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedReleaseManifest {
    pub schema_version: u32,
    pub releases: Vec<SignedReleaseEntry>,
    pub signature_hex: String,
}

/// Persistent rollback metadata written under `<data_dir>/rollback/<version>/manifest.json` (#339).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackRecord {
    pub version: String,
    pub backed_up_at_unix: u64,
    /// `(original_target_path, archived_relative_filename)` pairs stored in the rollback slot.
    pub files: Vec<(String, String)>,
}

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

    /// Explains why self-updating / rollback is disabled for this install kind, if applicable (#339).
    pub fn disabled_reason(&self) -> Option<&'static str> {
        match self {
            Self::SystemPackage { .. } => {
                Some("Installed by your system package manager; update with your system updates.")
            }
            _ => None,
        }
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
    pub channel: UpdateChannel,
    pub update_available: bool,
    pub skipped: bool,
    pub shader_reprep_required: bool,
    pub release_url: String,
    pub release_notes: String,
    pub install_kind: InstallKind,
    pub install_label: String,
    pub can_self_update: bool,
    pub disabled_reason: Option<String>,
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

/// Computes deterministic canonical bytes covered by the Ed25519 manifest signature (#339).
pub fn canonical_manifest_bytes(
    schema_version: u32,
    releases: &[SignedReleaseEntry],
) -> Result<Vec<u8>, String> {
    #[derive(Serialize)]
    struct CanonicalPayload<'a> {
        schema_version: u32,
        releases: &'a [SignedReleaseEntry],
    }
    let mut out = b"boxon-release-manifest-v1\0".to_vec();
    let json = serde_json::to_vec(&CanonicalPayload {
        schema_version,
        releases,
    })
    .map_err(|e| format!("Failed serializing canonical manifest bytes: {e}"))?;
    out.extend_from_slice(&json);
    Ok(out)
}

/// Signs `releases` with `signing_key`, returning a [`SignedReleaseManifest`] verifiable via
/// [`verify_manifest_with_key`] (#339).
#[allow(dead_code)] // Release tooling & unit tests
pub fn sign_manifest_with_key(
    schema_version: u32,
    releases: Vec<SignedReleaseEntry>,
    signing_key: &SigningKey,
) -> Result<SignedReleaseManifest, String> {
    let msg = canonical_manifest_bytes(schema_version, &releases)?;
    let sig = signing_key.sign(&msg);
    Ok(SignedReleaseManifest {
        schema_version,
        releases,
        signature_hex: encode_hex(&sig.to_bytes()),
    })
}

/// Verifies a [`SignedReleaseManifest`] using the embedded Boxon release verifying key (#339).
pub fn verify_manifest(manifest: &SignedReleaseManifest) -> Result<(), String> {
    verify_manifest_with_key(manifest, &EMBEDDED_RELEASE_PUBLIC_KEY)
}

/// Verifies a [`SignedReleaseManifest`] against an explicit 32-byte Ed25519 verifying key (#339).
///
/// Rejects unknown schema versions, malformed signatures, invalid SHA-256 hex digests, and any
/// tampered manifest bytes via strict Ed25519 verification (`verify_strict`).
pub fn verify_manifest_with_key(
    manifest: &SignedReleaseManifest,
    verifying_key_bytes: &[u8; 32],
) -> Result<(), String> {
    if manifest.schema_version != 1 {
        return Err(format!(
            "Unsupported signed release manifest schema version {}.",
            manifest.schema_version
        ));
    }
    let sig_bytes = decode_hex_fixed::<64>(&manifest.signature_hex)
        .ok_or_else(|| "Release manifest signature is malformed (expected 128 hex chars).".to_owned())?;
    for entry in &manifest.releases {
        for asset in &entry.assets {
            if !is_valid_sha256_hex(&asset.sha256) {
                return Err(format!(
                    "Release manifest asset {} has invalid SHA-256 checksum.",
                    asset.name
                ));
            }
        }
    }
    let vk = VerifyingKey::from_bytes(verifying_key_bytes)
        .map_err(|e| format!("Invalid Ed25519 verifying key: {e}"))?;
    let sig = Signature::from_bytes(&sig_bytes);
    let msg = canonical_manifest_bytes(manifest.schema_version, &manifest.releases)?;
    vk.verify_strict(&msg, &sig)
        .map_err(|_| "Release manifest Ed25519 signature verification failed; refusing update.".to_owned())
}

/// Selects the highest semantic version entry matching `channel` from a verified manifest (#339).
///
/// INVARIANT (#339): Channel membership comes strictly from the signed manifest's `channel` field
/// (`Stable` vs `Beta`), never inferred from version digit patterns (e.g. odd/even minor or tags).
pub fn select_latest_for_channel(
    manifest: &SignedReleaseManifest,
    channel: UpdateChannel,
) -> Option<&SignedReleaseEntry> {
    manifest
        .releases
        .iter()
        .filter(|entry| entry.channel == channel)
        .filter_map(|entry| {
            let parsed = normalize_version_str(&entry.version)
                .and_then(|s| Version::parse(&s).ok())?;
            Some((parsed, entry))
        })
        .max_by(|(a, _), (b, _)| a.cmp(b))
        .map(|(_, entry)| entry)
}

/// Returns `true` when `current_version` is `1.0.0` or higher and strictly requires a signed manifest.
pub fn requires_signed_manifest(current_version: &str) -> bool {
    normalize_version_str(current_version)
        .and_then(|s| Version::parse(&s).ok())
        .is_some_and(|v| v.major >= 1)
}

/// Enforces the promote-never-rebuild gate before promoting a `Beta` release to `Stable` (#339).
///
/// Refuses promotion if `beta` is not on [`UpdateChannel::Beta`], has fewer than `min_soak_hours`
/// of beta soak time, has any `open_crash_reports > 0`, or if ANY artifact SHA-256 checksum in
/// `stable_checksums` differs from `beta.assets` (or asset counts mismatch).
#[allow(dead_code)] // Stage 3 / release promotion consumer
pub fn verify_promotion_gate(
    beta: &SignedReleaseEntry,
    stable_checksums: &BTreeMap<String, String>,
    min_soak_hours: u32,
    open_crash_reports: usize,
) -> Result<(), String> {
    if beta.channel != UpdateChannel::Beta {
        return Err(format!(
            "Cannot promote release {}: expected Beta channel, found {:?}.",
            beta.version, beta.channel
        ));
    }
    let soaked = beta.beta_soak_hours.unwrap_or(0);
    if soaked < min_soak_hours {
        return Err(format!(
            "Beta release {} soaked for {soaked}h, below required {min_soak_hours}h soak gate.",
            beta.version
        ));
    }
    if open_crash_reports > 0 {
        return Err(format!(
            "Cannot promote beta release {} with {open_crash_reports} open crash report(s).",
            beta.version
        ));
    }
    if beta.assets.is_empty() {
        return Err(format!(
            "Cannot promote beta release {} with zero release assets.",
            beta.version
        ));
    }
    if stable_checksums.len() != beta.assets.len() {
        return Err(format!(
            "Promote-never-rebuild checksum count mismatch for {}: beta has {} asset(s), stable candidate has {}.",
            beta.version,
            beta.assets.len(),
            stable_checksums.len()
        ));
    }
    for asset in &beta.assets {
        let Some(stable_hash) = stable_checksums.get(&asset.name) else {
            return Err(format!(
                "Promote-never-rebuild mismatch: artifact {} missing from stable checksums.",
                asset.name
            ));
        };
        if !stable_hash.eq_ignore_ascii_case(&asset.sha256) {
            return Err(format!(
                "Promote-never-rebuild checksum drift for {}: beta={}, stable={}.",
                asset.name, asset.sha256, stable_hash
            ));
        }
    }
    Ok(())
}

/// Checks whether `version` matches any skipped version entry (normalizing leading `v`).
pub fn is_version_skipped(skipped_versions: &[String], version: &str) -> bool {
    let target_norm = normalize_version_str(version);
    skipped_versions.iter().any(|s| {
        let trimmed = s.trim();
        !trimmed.is_empty()
            && (trimmed == version
                || target_norm
                    .as_deref()
                    .is_some_and(|n| normalize_version_str(trimmed).as_deref() == Some(n)))
    })
}

/// Adds `version` to `skipped_versions` if not already present.
#[allow(dead_code)] // Stage 3 Slint rollback consumer
pub fn record_skipped_version(skipped_versions: &mut Vec<String>, version: &str) {
    let v = version.trim();
    if !v.is_empty() && !is_version_skipped(skipped_versions, v) {
        skipped_versions.push(v.to_owned());
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[allow(dead_code)] // Used by `sign_manifest_with_key`
fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_fixed<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let s = hex.trim();
    if s.len() != N * 2 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; N];
    for i in 0..N {
        let hi = (bytes[i * 2] as char).to_digit(16)?;
        let lo = (bytes[i * 2 + 1] as char).to_digit(16)?;
        out[i] = ((hi << 4) | lo) as u8;
    }
    Some(out)
}

/// Resolved candidate release ready for display or verified download.
struct ResolvedReleaseCandidate {
    version: String,
    tag_name: String,
    channel: UpdateChannel,
    shader_reprep_required: bool,
    release_url: String,
    release_notes: String,
    assets: Vec<ReleaseAssetDto>,
    verified_sums: Option<HashMap<String, String>>,
    sums_asset_url: Option<String>,
}

/// Pure-Rust update check usable directly from Slint or Tauri (#339).
///
/// When a signed manifest asset is attached to the release, verifies its Ed25519 signature and
/// selects strictly by `channel`. On pre-`1.0.0` releases without a signed manifest asset, falls
/// back to `SHA256SUMS.txt` verification (rejecting GitHub prereleases on `Stable`).
pub async fn check_for_updates_pure(
    channel: UpdateChannel,
    current_version: &str,
    skipped_versions: &[String],
    force: bool,
    kind: &InstallKind,
    repo: &str,
) -> Result<UpdateCheckDto, String> {
    let candidate = fetch_channel_candidate(repo, channel, current_version).await?;
    let latest_clean =
        normalize_version_str(&candidate.version).unwrap_or_else(|| candidate.version.clone());
    let newer = is_newer_version(current_version, &candidate.version);
    let skipped = !force
        && (is_version_skipped(skipped_versions, &candidate.tag_name)
            || is_version_skipped(skipped_versions, &candidate.version));
    let selected = select_release_assets(kind, &candidate.assets);
    let disabled_reason = kind.disabled_reason().map(str::to_owned);

    Ok(UpdateCheckDto {
        current_version: current_version.to_owned(),
        latest_version: latest_clean,
        tag_name: candidate.tag_name,
        channel: candidate.channel,
        update_available: newer && !skipped && kind.can_self_update(),
        skipped,
        shader_reprep_required: candidate.shader_reprep_required,
        release_url: candidate.release_url,
        release_notes: candidate.release_notes,
        install_label: kind.label(),
        can_self_update: kind.can_self_update(),
        disabled_reason,
        install_kind: kind.clone(),
        target_asset_name: selected.map(|s| s.primary.name),
    })
}

/// Pure-Rust update installer with Ed25519 manifest / SHA-256 verification and persistent rollback
/// backup into `<data_dir>/rollback/<current_version>/` (#339).
#[allow(clippy::too_many_arguments)]
pub async fn install_update_pure<F, A>(
    channel: UpdateChannel,
    current_version: &str,
    kind: &InstallKind,
    repo: &str,
    data_dir: &Path,
    updating_flag: &Arc<AtomicBool>,
    is_session_active: A,
    mut on_progress: F,
) -> Result<InstallUpdateResult, String>
where
    F: FnMut(UpdateProgressEvent),
    A: Fn() -> bool,
{
    if let Some(reason) = kind.disabled_reason() {
        return Err(reason.to_owned());
    }
    let _update_guard = UpdateInProgressGuard::acquire(updating_flag)?;
    if is_session_active() {
        return Err(
            "Stop the active game or shader preparation before installing an update.".to_owned(),
        );
    }

    on_progress(UpdateProgressEvent {
        stage: "checking".to_owned(),
        downloaded_bytes: 0,
        total_bytes: 0,
        message: format!("Fetching {} release metadata...", channel.as_str()),
    });
    let candidate = fetch_channel_candidate(repo, channel, current_version).await?;
    if !is_newer_version(current_version, &candidate.version) {
        return Ok(InstallUpdateResult {
            applied: false,
            restart_required: false,
            version: current_version.to_owned(),
            message: format!("Already running the latest release (v{current_version})."),
            downloaded_path: None,
        });
    }

    let selected = select_release_assets(kind, &candidate.assets)
        .ok_or_else(|| format!("No compatible release archive found for {}.", kind.label()))?;

    let client = build_http_client(Duration::from_secs(300))?;
    let sums = if let Some(verified) = candidate.verified_sums {
        verified
    } else {
        let sums_url = candidate.sums_asset_url.ok_or_else(|| {
            "Release is missing SHA256SUMS.txt; refusing unverified update.".to_owned()
        })?;
        on_progress(UpdateProgressEvent {
            stage: "verifying".to_owned(),
            downloaded_bytes: 0,
            total_bytes: 0,
            message: "Downloading SHA256SUMS.txt...".to_owned(),
        });
        let sums_text = client
            .get(&sums_url)
            .send()
            .await
            .map_err(|e| format!("Failed to fetch SHA256SUMS.txt: {e}"))?
            .error_for_status()
            .map_err(|e| format!("SHA256SUMS.txt HTTP error: {e}"))?
            .text()
            .await
            .map_err(|e| format!("Could not read SHA256SUMS.txt: {e}"))?;
        parse_sha256sums(&sums_text)
    };

    let stage_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let primary_path =
        download_and_verify_pure(&client, &selected.primary, &sums, stage_dir.path(), &mut on_progress)
            .await?;

    let mut companions = Vec::new();
    for extra in &selected.companions {
        let p =
            download_and_verify_pure(&client, extra, &sums, stage_dir.path(), &mut on_progress)
                .await?;
        companions.push((extra.name.clone(), p));
    }

    if is_session_active() {
        return Err(
            "A game or shader preparation became active; aborting update before modifying files."
                .to_owned(),
        );
    }

    on_progress(UpdateProgressEvent {
        stage: "installing".to_owned(),
        downloaded_bytes: 1,
        total_bytes: 1,
        message: "Backing up current version and applying verified update...".to_owned(),
    });
    let res = apply_verified_install_with_rollback(
        kind,
        current_version,
        &candidate.tag_name,
        data_dir,
        &primary_path,
        &companions,
    )?;
    on_progress(UpdateProgressEvent {
        stage: "done".to_owned(),
        downloaded_bytes: 1,
        total_bytes: 1,
        message: res.message.clone(),
    });
    Ok(res)
}

/// Returns the configured GitHub repository slug (`owner/repo`) used for update checks.
pub(crate) fn update_repo() -> String {
    std::env::var("BOXON_UPDATE_REPO")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_UPDATE_REPO.to_owned())
}

/// Computes the fallback relaunch executable path from environment + current binary location.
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

/// Pure-Rust launcher relaunch helper usable by both Slint and Tauri (#328, #339).
pub fn relaunch_launcher_pure() -> Result<(), String> {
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
    Ok(())
}

/// RAII guard that holds the shared updating flag across the entire `install_update_pure` lifecycle (#326).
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

/// Companion files staged beside `boxon-gui.exe` in `boxon-windows-x86_64.zip` (#370).
const WINDOWS_BUNDLE_SIBLINGS: &[&str] = &[
    "boxon-release.exe",
    "boxon.exe",
    "vk-store.exe",
    "translate-dir.exe",
    "rect-gs.exe",
    "dxil-probe.exe",
    "dxil-spirv-c-shared.dll",
];

/// Removes leftover `*.exe.old` / `*.dll.old` backups from an earlier Windows self-update.
pub fn cleanup_stale_old_exe() {
    #[cfg(windows)]
    if let Ok(cur) = std::env::current_exe() {
        let old = PathBuf::from(format!("{}.old", cur.display()));
        let _ = std::fs::remove_file(&old);
        if let Some(parent) = cur.parent() {
            for name in WINDOWS_BUNDLE_SIBLINGS {
                let _ = std::fs::remove_file(parent.join(format!("{name}.old")));
            }
        }
    }
}

fn build_http_client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(format!("Boxon-Launcher/{CURRENT_VERSION}"))
        .timeout(timeout)
        .build()
        .map_err(|e| format!("Could not create HTTP client: {e}"))
}

async fn fetch_channel_candidate(
    repo: &str,
    channel: UpdateChannel,
    current_version: &str,
) -> Result<ResolvedReleaseCandidate, String> {
    let require_signed = requires_signed_manifest(current_version);
    let client = build_http_client(Duration::from_secs(20))?;
    let rel = match channel {
        UpdateChannel::Stable => fetch_latest_release(&client, repo).await?,
        UpdateChannel::Beta => fetch_latest_beta_or_release(&client, repo).await?,
    };

    let manifest_asset = rel
        .assets
        .iter()
        .find(|a| a.name == SIGNED_MANIFEST_ASSET_NAME || a.name == "release-manifest.json");

    if let Some(asset) = manifest_asset {
        let raw = client
            .get(&asset.browser_download_url)
            .send()
            .await
            .map_err(|e| format!("Failed downloading signed release manifest: {e}"))?
            .error_for_status()
            .map_err(|e| format!("Signed release manifest HTTP error: {e}"))?
            .text()
            .await
            .map_err(|e| format!("Could not read signed release manifest: {e}"))?;
        let manifest: SignedReleaseManifest = serde_json::from_str(&raw)
            .map_err(|e| format!("Malformed signed release manifest JSON: {e}"))?;
        // INVARIANT (#339): Never fall back to unsigned metadata when a signed manifest is present.
        verify_manifest(&manifest)?;
        let entry = select_latest_for_channel(&manifest, channel).ok_or_else(|| {
            format!(
                "Signed release manifest contains no release for the {} channel.",
                channel.as_str()
            )
        })?;
        let mut sums = HashMap::new();
        let mut assets = Vec::with_capacity(entry.assets.len());
        for a in &entry.assets {
            sums.insert(a.name.clone(), a.sha256.to_ascii_lowercase());
            assets.push(ReleaseAssetDto {
                name: a.name.clone(),
                browser_download_url: a.url.clone(),
                size: a.size,
            });
        }
        return Ok(ResolvedReleaseCandidate {
            version: entry.version.clone(),
            tag_name: format!("v{}", entry.version.trim_start_matches(['v', 'V'])),
            channel: entry.channel,
            shader_reprep_required: entry.shader_reprep_required,
            release_url: rel.html_url,
            release_notes: entry.notes.join("\n"),
            assets,
            verified_sums: Some(sums),
            sums_asset_url: None,
        });
    }

    if require_signed {
        return Err(
            "Release is missing a signed Ed25519 manifest; refusing unsigned update on 1.0+."
                .to_owned(),
        );
    }

    // Pre-1.0.0 compatibility fallback verified against `SHA256SUMS.txt`.
    let sums_url = rel
        .assets
        .iter()
        .find(|a| a.name == "SHA256SUMS.txt")
        .map(|a| a.browser_download_url.clone());
    Ok(ResolvedReleaseCandidate {
        version: rel.tag_name.clone(),
        tag_name: rel.tag_name,
        channel,
        shader_reprep_required: false,
        release_url: rel.html_url,
        release_notes: rel.body.unwrap_or_default(),
        assets: rel.assets,
        verified_sums: None,
        sums_asset_url: sums_url,
    })
}

async fn fetch_latest_release(client: &reqwest::Client, repo: &str) -> Result<GithubReleaseApi, String> {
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

async fn fetch_latest_beta_or_release(
    client: &reqwest::Client,
    repo: &str,
) -> Result<GithubReleaseApi, String> {
    let url = format!("https://api.github.com/repos/{repo}/releases?per_page=15");
    let rels: Vec<GithubReleaseApi> = client
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub Releases: {e}"))?
        .error_for_status()
        .map_err(|e| format!("GitHub Releases returned error: {e}"))?
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub release list metadata: {e}"))?;
    rels.into_iter()
        .find(|r| !r.draft)
        .ok_or_else(|| "No published GitHub releases found.".to_owned())
}

async fn download_and_verify_pure<F>(
    client: &reqwest::Client,
    asset: &ReleaseAssetDto,
    sums: &HashMap<String, String>,
    dir: &Path,
    on_progress: &mut F,
) -> Result<PathBuf, String>
where
    F: FnMut(UpdateProgressEvent),
{
    let expected_hex = sums.get(&asset.name).ok_or_else(|| {
        format!(
            "Verified checksum manifest does not contain checksum for {}; refusing update.",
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
            on_progress(UpdateProgressEvent {
                stage: "downloading".to_owned(),
                downloaded_bytes: downloaded,
                total_bytes: total,
                message: format!("Downloading {}...", asset.name),
            });
        }
    }
    drop(file);

    on_progress(UpdateProgressEvent {
        stage: "verifying".to_owned(),
        downloaded_bytes: downloaded,
        total_bytes: total,
        message: format!("Verifying SHA-256 checksum for {}...", asset.name),
    });
    if let Err(err) = verify_sha256_file(&dest, expected_hex) {
        let _ = std::fs::remove_file(&dest);
        return Err(err);
    }
    Ok(dest)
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
            // INVARIANT (#370): prefer the self-contained `boxon-windows-x86_64.zip` bundle so
            // `boxon-gui.exe`, `boxon.exe`, and the Windows shader toolchain update in lockstep;
            // fall back to the legacy loose `.exe` assets for older releases.
            if let Some(primary) = find_exact("boxon-windows-x86_64.zip") {
                return Some(SelectedAssets {
                    primary,
                    companions: Vec::new(),
                });
            }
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

/// Archives the active installed files under `<data_dir>/rollback/<current_version>/` and
/// applies a verified update atomically, refusing `InstallKind::SystemPackage` (#339).
pub fn apply_verified_install_with_rollback(
    kind: &InstallKind,
    current_version: &str,
    version_tag: &str,
    data_dir: &Path,
    primary_file: &Path,
    companions: &[(String, PathBuf)],
) -> Result<InstallUpdateResult, String> {
    if let Some(reason) = kind.disabled_reason() {
        return Err(reason.to_owned());
    }
    let _ = backup_current_install_for_rollback(data_dir, kind, current_version, version_tag)?;
    apply_verified_install(kind, version_tag, primary_file, companions)
}

/// Returns the most recent persistent rollback record stored under `<data_dir>/rollback/`, if any (#339).
#[allow(dead_code)] // Stage 3 Slint rollback consumer
pub fn available_rollback(data_dir: &Path) -> Option<RollbackRecord> {
    let (rec, _) = find_latest_rollback_slot(data_dir)?;
    Some(rec)
}

/// Atomically restores the archived pre-update installation from `<data_dir>/rollback/`,
/// removes the consumed rollback record, and returns the replaced version string so the caller
/// can add it to `skipped_versions` (#339).
///
/// Refuses `InstallKind::SystemPackage`, and acquires `flock -w 30 /tmp/boxon-smoke-gate.lock`
/// when modifying the shared Linux cache directory.
#[allow(dead_code)] // Stage 3 Slint rollback consumer
pub fn rollback_update(data_dir: &Path, kind: &InstallKind) -> Result<String, String> {
    if let Some(reason) = kind.disabled_reason() {
        return Err(reason.to_owned());
    }
    let (record, slot_dir) = find_latest_rollback_slot(data_dir)
        .ok_or_else(|| "No rollback backup is available.".to_owned())?;
    if record.files.is_empty() {
        return Err("Rollback manifest contains no archived files.".to_owned());
    }

    let replaced_version = std::fs::read_to_string(slot_dir.join("replaced_version.txt"))
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| CURRENT_VERSION.to_owned());

    // Verify every archived file exists before modifying any target path.
    let mut pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(record.files.len());
    for (orig_path, archived_rel) in &record.files {
        let archived = slot_dir.join(archived_rel);
        if !archived.is_file() {
            return Err(format!(
                "Rollback archive is missing {}; cannot safely restore.",
                archived.display()
            ));
        }
        pairs.push((archived, PathBuf::from(orig_path)));
    }

    match kind {
        InstallKind::LocalCacheLinux { .. } => {
            #[cfg(unix)]
            {
                let mut cmd = Command::new("flock");
                cmd.args([
                    "-w",
                    "30",
                    "/tmp/boxon-smoke-gate.lock",
                    "sh",
                    "-c",
                    "set -e; while [ $# -ge 2 ]; do \
                       src=\"$1\"; dst=\"$2\"; shift 2; \
                       mkdir -p \"$(dirname \"$dst\")\"; \
                       tmp=\"$dst.boxon-rb.$$\"; \
                       cp -p \"$src\" \"$tmp\" && mv -f \"$tmp\" \"$dst\"; \
                     done",
                    "--",
                ]);
                for (src, dst) in &pairs {
                    cmd.arg(src).arg(dst);
                }
                match cmd.status() {
                    Ok(st) if st.success() => {}
                    Ok(st) => {
                        return Err(format!(
                            "Could not acquire /tmp/boxon-smoke-gate.lock or restore rollback files (exit {:?}).",
                            st.code()
                        ));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::NotFound => {
                        for (src, dst) in &pairs {
                            atomic_replace_file(src, dst)?;
                        }
                    }
                    Err(e) => {
                        return Err(format!("Failed running flock for rollback: {e}"));
                    }
                }
            }
            #[cfg(not(unix))]
            {
                for (src, dst) in &pairs {
                    atomic_replace_file(src, dst)?;
                }
            }
        }
        InstallKind::Windows { .. } => {
            for (src, dst) in &pairs {
                replace_file_with_old_backup(src, dst)?;
            }
        }
        InstallKind::AppImage { .. } | InstallKind::PortableLinux { .. } => {
            for (src, dst) in &pairs {
                atomic_replace_file(src, dst)?;
            }
        }
        InstallKind::SystemPackage { .. } => {
            return Err(kind.disabled_reason().unwrap_or("System package").to_owned());
        }
    }

    let _ = std::fs::remove_dir_all(&slot_dir);
    Ok(replaced_version)
}

fn rollback_root(data_dir: &Path) -> PathBuf {
    data_dir.join("rollback")
}

fn sanitize_slot_name(version: &str) -> String {
    let clean: String = version
        .trim()
        .trim_start_matches(['v', 'V'])
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "previous".to_owned()
    } else {
        clean
    }
}

fn collect_backup_targets(kind: &InstallKind) -> Vec<PathBuf> {
    let mut out = Vec::new();
    match kind {
        InstallKind::AppImage { path } => {
            if path.is_file() {
                out.push(path.clone());
            }
        }
        InstallKind::PortableLinux { root, exe } => {
            collect_regular_files(&root.join("bin"), &mut out);
            collect_regular_files(&root.join("lib/boxon"), &mut out);
            if exe.is_file() && !out.contains(exe) {
                out.push(exe.clone());
            }
        }
        InstallKind::LocalCacheLinux { exe, bin_dir } => {
            if exe.is_file() {
                out.push(exe.clone());
            }
            if let Some(exe_dir) = exe.parent() {
                let sibling_gui = exe_dir.join("boxon-gui");
                if sibling_gui.is_file() && !out.contains(&sibling_gui) {
                    out.push(sibling_gui);
                }
            }
            collect_regular_files(bin_dir, &mut out);
        }
        InstallKind::Windows { exe } => {
            if exe.is_file() {
                out.push(exe.clone());
            }
            if let Some(dir) = exe.parent() {
                for name in WINDOWS_BUNDLE_SIBLINGS {
                    let p = dir.join(name);
                    if p.is_file() && !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
        InstallKind::SystemPackage { .. } => {}
    }
    out
}

fn collect_regular_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_regular_files(&path, out);
        } else if meta.is_file() && !out.contains(&path) {
            out.push(path);
        }
    }
}

fn backup_current_install_for_rollback(
    data_dir: &Path,
    kind: &InstallKind,
    current_version: &str,
    new_version: &str,
) -> Result<Option<RollbackRecord>, String> {
    let targets = collect_backup_targets(kind);
    if targets.is_empty() {
        return Ok(None);
    }
    let root = rollback_root(data_dir);
    std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let slot_name = sanitize_slot_name(current_version);
    let slot_dir = root.join(&slot_name);
    let stage_dir = root.join(format!(".staging-{slot_name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stage_dir);
    std::fs::create_dir_all(&stage_dir).map_err(|e| e.to_string())?;

    let mut archived_files = Vec::with_capacity(targets.len());
    for (idx, orig) in targets.iter().enumerate() {
        let base = orig
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file");
        let archived_name = format!("{idx:03}-{base}");
        let dst = stage_dir.join(&archived_name);
        std::fs::copy(orig, &dst).map_err(|e| {
            let _ = std::fs::remove_dir_all(&stage_dir);
            format!("Failed archiving {} for rollback: {e}", orig.display())
        })?;
        #[cfg(unix)]
        if let Ok(meta) = std::fs::metadata(orig) {
            let _ = std::fs::set_permissions(&dst, meta.permissions());
        }
        archived_files.push((orig.display().to_string(), archived_name));
    }

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let record = RollbackRecord {
        version: current_version.trim().to_owned(),
        backed_up_at_unix: now_unix,
        files: archived_files,
    };
    let manifest_json = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
    std::fs::write(stage_dir.join("manifest.json"), manifest_json).map_err(|e| e.to_string())?;
    std::fs::write(stage_dir.join("replaced_version.txt"), new_version.trim())
        .map_err(|e| e.to_string())?;

    // Keep only the most recent rollback slot cleanly.
    if let Ok(rd) = std::fs::read_dir(&root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p != stage_dir && p.is_dir() {
                let _ = std::fs::remove_dir_all(&p);
            }
        }
    }
    std::fs::rename(&stage_dir, &slot_dir).map_err(|e| {
        let _ = std::fs::remove_dir_all(&stage_dir);
        format!("Failed finalizing rollback slot {}: {e}", slot_dir.display())
    })?;
    Ok(Some(record))
}

#[allow(dead_code)] // Used by `available_rollback` and `rollback_update`
fn find_latest_rollback_slot(data_dir: &Path) -> Option<(RollbackRecord, PathBuf)> {
    let root = rollback_root(data_dir);
    let rd = std::fs::read_dir(root).ok()?;
    let mut best: Option<(RollbackRecord, PathBuf)> = None;
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.starts_with('.'))
        {
            continue;
        }
        let manifest_path = path.join("manifest.json");
        let Ok(raw) = std::fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(rec) = serde_json::from_str::<RollbackRecord>(&raw) else {
            continue;
        };
        let replace = match &best {
            None => true,
            Some((prev, _)) => rec.backed_up_at_unix >= prev.backed_up_at_unix,
        };
        if replace {
            best = Some((rec, path));
        }
    }
    best
}

fn apply_verified_install(
    kind: &InstallKind,
    version_tag: &str,
    primary_file: &Path,
    companions: &[(String, PathBuf)],
) -> Result<InstallUpdateResult, String> {
    if let Some(reason) = kind.disabled_reason() {
        return Err(reason.to_owned());
    }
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
                .args(["-w", "30", "/tmp/boxon-smoke-gate.lock", "true"])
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
                    .arg("30")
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
            if is_zip_archive(primary_file) {
                apply_windows_zip_to_dir(primary_file, exe)?;
            } else {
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
            Err(kind.disabled_reason().unwrap_or("System package").to_owned())
        }
    }
}

fn is_zip_archive(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        return true;
    }
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == *b"PK\x03\x04"
}

/// Unpacks a verified `boxon-windows-x86_64.zip` bundle and replaces `exe` and all sibling
/// runtime/toolchain files using `.old` rename-aside backups (#370).
fn apply_windows_zip_to_dir(zip_path: &Path, exe: &Path) -> Result<(), String> {
    let dst_dir = exe
        .parent()
        .ok_or_else(|| format!("Cannot resolve install folder for {}", exe.display()))?;
    let staging = tempfile::tempdir_in(zip_path.parent().unwrap_or(dst_dir))
        .map_err(|e| e.to_string())?;
    unpack_zip_checked(zip_path, staging.path())?;

    let staged_gui = staging.path().join("boxon-gui.exe");
    if !staged_gui.is_file() {
        return Err("Windows update archive is missing boxon-gui.exe.".to_owned());
    }
    replace_file_with_old_backup(&staged_gui, exe)?;

    let rd = std::fs::read_dir(staging.path()).map_err(|e| e.to_string())?;
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        let src = entry.path();
        if !src.is_file() {
            continue;
        }
        let Some(name) = src.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.eq_ignore_ascii_case("boxon-gui.exe") {
            continue;
        }
        let dst = if name.eq_ignore_ascii_case("boxon.exe") && dst_dir.join("boxon-release.exe").exists() {
            dst_dir.join("boxon-release.exe")
        } else {
            dst_dir.join(name)
        };
        replace_file_with_old_backup(&src, &dst)?;
    }
    Ok(())
}

/// Safe, bounds-checked ZIP extractor supporting STORED (0) and DEFLATE (8) entries with CRC32
/// verification, single top-level directory stripping, and Zip-slip path rejection (#370).
fn unpack_zip_checked(zip_path: &Path, out_dir: &Path) -> Result<(), String> {
    let data = std::fs::read(zip_path)
        .map_err(|e| format!("Failed reading ZIP archive {}: {e}", zip_path.display()))?;
    if data.len() < 22 {
        return Err("ZIP archive is truncated.".to_owned());
    }

    // Locate End of Central Directory (EOCD) signature `PK\x05\x06` within the trailing 64 KiB + 22 bytes.
    let min_eocd = data.len().saturating_sub(22 + 65535);
    let eocd_pos = (min_eocd..=data.len() - 22)
        .rev()
        .find(|&i| data[i..i + 4] == *b"PK\x05\x06")
        .ok_or_else(|| "Invalid ZIP archive (missing EOCD record).".to_owned())?;

    let read_u16 = |off: usize| -> Result<u16, String> {
        let b: [u8; 2] = data
            .get(off..off + 2)
            .ok_or_else(|| "Truncated ZIP header.".to_owned())?
            .try_into()
            .map_err(|_| "Truncated ZIP header.".to_owned())?;
        Ok(u16::from_le_bytes(b))
    };
    let read_u32 = |off: usize| -> Result<u32, String> {
        let b: [u8; 4] = data
            .get(off..off + 4)
            .ok_or_else(|| "Truncated ZIP header.".to_owned())?
            .try_into()
            .map_err(|_| "Truncated ZIP header.".to_owned())?;
        Ok(u32::from_le_bytes(b))
    };

    let cd_entries = read_u16(eocd_pos + 10)? as usize;
    let cd_size = read_u32(eocd_pos + 12)? as usize;
    let cd_offset = read_u32(eocd_pos + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| "ZIP central directory offset overflow.".to_owned())?;
    if cd_end > data.len() {
        return Err("ZIP central directory extends past EOF.".to_owned());
    }

    let mut pos = cd_offset;
    for _ in 0..cd_entries {
        if pos + 46 > cd_end || data[pos..pos + 4] != *b"PK\x01\x02" {
            return Err("Corrupt ZIP central directory entry.".to_owned());
        }
        let method = read_u16(pos + 10)?;
        let expected_crc = read_u32(pos + 16)?;
        let comp_size = read_u32(pos + 20)? as usize;
        let uncomp_size = read_u32(pos + 24)? as usize;
        let name_len = read_u16(pos + 28)? as usize;
        let extra_len = read_u16(pos + 30)? as usize;
        let comment_len = read_u16(pos + 32)? as usize;
        let local_off = read_u32(pos + 42)? as usize;

        let name_start = pos + 46;
        let name_end = name_start + name_len;
        if name_end + extra_len + comment_len > cd_end {
            return Err("ZIP central directory entry exceeds directory bounds.".to_owned());
        }
        let raw_name = std::str::from_utf8(&data[name_start..name_end])
            .map_err(|_| "ZIP entry filename is not valid UTF-8.".to_owned())?;
        pos = name_end + extra_len + comment_len;

        // Normalize backslashes and reject any unsafe path component before/after stripping top-level dir.
        let normalized = raw_name.replace('\\', "/");
        if normalized.starts_with('/') || normalized.contains(':') {
            return Err(format!("Refusing unsafe path in ZIP archive: {raw_name}"));
        }
        let raw_path = Path::new(&normalized);
        for c in raw_path.components() {
            if !matches!(c, Component::Normal(_)) {
                return Err(format!("Refusing unsafe path in ZIP archive: {raw_name}"));
            }
        }
        let mut comps = raw_path.components();
        let Some(first) = comps.next() else {
            return Err("Refusing empty path in ZIP archive.".to_owned());
        };
        let rest: PathBuf = comps.collect();
        let stripped = if rest.as_os_str().is_empty() {
            if normalized.ends_with('/') {
                continue;
            }
            PathBuf::from(first.as_os_str())
        } else {
            rest
        };
        if normalized.ends_with('/') {
            std::fs::create_dir_all(out_dir.join(&stripped)).map_err(|e| e.to_string())?;
            continue;
        }

        if local_off + 30 > data.len() || data[local_off..local_off + 4] != *b"PK\x03\x04" {
            return Err(format!("Corrupt ZIP local header for {raw_name}."));
        }
        let local_name_len = read_u16(local_off + 26)? as usize;
        let local_extra_len = read_u16(local_off + 28)? as usize;
        let data_start = local_off
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(|| "ZIP local header offset overflow.".to_owned())?;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| "ZIP entry size overflow.".to_owned())?;
        if data_end > data.len() {
            return Err(format!("ZIP entry {raw_name} extends past EOF."));
        }
        let comp_bytes = &data[data_start..data_end];
        let payload = match method {
            0 => comp_bytes.to_vec(),
            8 => {
                let mut dec = flate2::read::DeflateDecoder::new(comp_bytes);
                let mut out = Vec::with_capacity(uncomp_size.min(64 * 1024 * 1024));
                dec.read_to_end(&mut out)
                    .map_err(|e| format!("Failed inflating ZIP entry {raw_name}: {e}"))?;
                out
            }
            other => {
                return Err(format!(
                    "Unsupported ZIP compression method {other} for {raw_name}."
                ));
            }
        };
        if payload.len() != uncomp_size {
            return Err(format!(
                "ZIP entry {raw_name} size mismatch (expected {uncomp_size}, got {}).",
                payload.len()
            ));
        }
        let mut crc = flate2::Crc::new();
        crc.update(&payload);
        if crc.sum() != expected_crc {
            return Err(format!("ZIP entry {raw_name} CRC32 mismatch."));
        }

        let target = out_dir.join(&stripped);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&target, &payload).map_err(|e| e.to_string())?;
    }
    Ok(())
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

/// Validates that `link_target` resolved lexically from `entry_rel.parent()` never escapes the
/// archive root (rejecting absolute/prefixed paths and `..` traversal above root while permitting
/// intra-archive relative links such as `lib/boxon/wine/x86_64-unix/boxon_vkback.so -> ../../libvkback_unix.so`)
/// (`#538`).
#[cfg(any(unix, test))]
fn validate_tar_symlink_target(entry_rel: &Path, link_target: &Path) -> Result<(), String> {
    if link_target.is_absolute() {
        return Err(format!(
            "Refusing absolute symlink in update archive: {} -> {}",
            entry_rel.display(),
            link_target.display()
        ));
    }
    let mut depth: isize = entry_rel
        .parent()
        .map_or(0, |p| {
            p.components()
                .filter(|c| matches!(c, Component::Normal(_)))
                .count() as isize
        });
    for c in link_target.components() {
        match c {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!(
                        "Refusing symlink escaping update archive root: {} -> {}",
                        entry_rel.display(),
                        link_target.display()
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Refusing unsafe symlink in update archive: {} -> {}",
                    entry_rel.display(),
                    link_target.display()
                ));
            }
        }
    }
    Ok(())
}

/// Ensures no existing ancestor of `stripped` under `out_dir` is a symlink so archive entries
/// cannot traverse through an earlier symlink to write outside `out_dir` (`#538`).
fn ensure_no_symlink_ancestors(out_dir: &Path, stripped: &Path) -> Result<(), String> {
    let mut cur = out_dir.to_path_buf();
    if let Some(parent) = stripped.parent() {
        for comp in parent.components() {
            if let Component::Normal(seg) = comp {
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur)
                    && meta.file_type().is_symlink()
                {
                    return Err(format!(
                        "Refusing archive entry traversing through symlink ancestor: {}",
                        stripped.display()
                    ));
                }
            }
        }
    }
    Ok(())
}

fn unpack_tar_gz_checked(tar_gz: &Path, out_dir: &Path) -> Result<(), String> {
    let file = std::fs::File::open(tar_gz).map_err(|e| e.to_string())?;
    let dec = GzDecoder::new(file);
    let mut ar = tar::Archive::new(dec);
    ar.set_preserve_permissions(true);

    for entry in ar.entries().map_err(|e| e.to_string())? {
        let mut entry = entry.map_err(|e| e.to_string())?;
        let rel = entry.path().map_err(|e| e.to_string())?.into_owned();
        // INVARIANT (#538): Validate EVERY component of `rel` before stripping the top-level
        // archive directory, skipping only leading `./` (`Component::CurDir`) and rejecting any
        // `..`, root, or prefix component anywhere in the path.
        let mut normal_segs = Vec::new();
        for c in rel.components() {
            match c {
                Component::CurDir => {}
                Component::Normal(seg) => normal_segs.push(seg.to_os_string()),
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!(
                        "Refusing unsafe path in update archive: {}",
                        rel.display()
                    ));
                }
            }
        }
        // Strip top-level archive folder (e.g. `boxon-linux-x86_64/...` or `./boxon-linux-x86_64/...`).
        if normal_segs.len() <= 1 {
            continue;
        }
        let stripped: PathBuf = normal_segs.into_iter().skip(1).collect();
        ensure_no_symlink_ancestors(out_dir, &stripped)?;
        let target = out_dir.join(&stripped);
        if entry.header().entry_type().is_dir() {
            std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
        } else if entry.header().entry_type().is_symlink() {
            let link_target = entry
                .link_name()
                .map_err(|e| e.to_string())?
                .ok_or_else(|| {
                    format!(
                        "Refusing symlink without target in update archive: {}",
                        rel.display()
                    )
                })?;
            #[cfg(any(unix, test))]
            validate_tar_symlink_target(&stripped, link_target.as_ref())?;
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let _ = std::fs::remove_file(&target);
            #[cfg(unix)]
            std::os::unix::fs::symlink(link_target.as_ref(), &target)
                .map_err(|e| e.to_string())?;
            #[cfg(not(unix))]
            let _ = link_target;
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

    fn sample_signed_entry(version: &str, channel: UpdateChannel, soak: Option<u32>) -> SignedReleaseEntry {
        SignedReleaseEntry {
            version: version.to_owned(),
            channel,
            promoted_from_beta: channel == UpdateChannel::Stable,
            beta_soak_hours: soak,
            shader_reprep_required: false,
            notes: vec![format!("Release {version}")],
            published_at: "2026-12-14T00:00:00Z".to_owned(),
            assets: vec![ManifestArtifact {
                name: "boxon-linux-x86_64.tar.gz".to_owned(),
                sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
                url: "https://example.invalid/boxon-linux-x86_64.tar.gz".to_owned(),
                size: 1024,
            }],
        }
    }

    #[test]
    fn signed_manifest_verifies_valid_signature_and_rejects_tampering() {
        // Verify embedded key is a valid Ed25519 point.
        assert!(VerifyingKey::from_bytes(&EMBEDDED_RELEASE_PUBLIC_KEY).is_ok());

        let signing_key = SigningKey::from_bytes(&[7u8; 32]);
        let verifying_bytes = signing_key.verifying_key().to_bytes();

        let releases = vec![
            sample_signed_entry("1.2.0", UpdateChannel::Stable, Some(72)),
            sample_signed_entry("1.2.1", UpdateChannel::Beta, Some(12)),
        ];
        let manifest = sign_manifest_with_key(1, releases, &signing_key).unwrap();
        verify_manifest_with_key(&manifest, &verifying_bytes).unwrap();

        // Tampered asset checksum must fail signature verification.
        let mut tampered_checksum = manifest.clone();
        tampered_checksum.releases[0].assets[0].sha256 =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned();
        assert!(verify_manifest_with_key(&tampered_checksum, &verifying_bytes).is_err());

        // Tampered signature must fail.
        let mut tampered_sig = manifest.clone();
        tampered_sig.signature_hex = "00".repeat(64);
        assert!(verify_manifest_with_key(&tampered_sig, &verifying_bytes).is_err());

        // Wrong verifying key must fail.
        let wrong_key = SigningKey::from_bytes(&[9u8; 32]).verifying_key().to_bytes();
        assert!(verify_manifest_with_key(&manifest, &wrong_key).is_err());

        // Pre-1.0.0 vs 1.0+ signature requirement gate.
        assert!(!requires_signed_manifest("0.13.1"));
        assert!(requires_signed_manifest("1.0.0"));
        assert!(requires_signed_manifest("v1.2.3"));
    }

    #[test]
    fn channel_selection_uses_manifest_channel_never_version_digits() {
        let signing_key = SigningKey::from_bytes(&[11u8; 32]);
        // Deliberately give Stable a `-beta.1` / odd minor tag and Beta a clean even `2.0.0` tag:
        // INVARIANT (#339): channel comes ONLY from `entry.channel`, never version string patterns.
        let releases = vec![
            sample_signed_entry("1.3.0-beta.1", UpdateChannel::Stable, Some(72)),
            sample_signed_entry("2.0.0", UpdateChannel::Beta, Some(24)),
        ];
        let manifest = sign_manifest_with_key(1, releases, &signing_key).unwrap();
        let stable = select_latest_for_channel(&manifest, UpdateChannel::Stable).unwrap();
        let beta = select_latest_for_channel(&manifest, UpdateChannel::Beta).unwrap();
        assert_eq!(stable.version, "1.3.0-beta.1");
        assert_eq!(stable.channel, UpdateChannel::Stable);
        assert_eq!(beta.version, "2.0.0");
        assert_eq!(beta.channel, UpdateChannel::Beta);
    }

    #[test]
    fn promotion_gate_rejects_checksum_drift_short_soak_and_open_crashes() {
        let beta = sample_signed_entry("1.1.0", UpdateChannel::Beta, Some(48));
        let mut good_sums = BTreeMap::new();
        good_sums.insert(
            "boxon-linux-x86_64.tar.gz".to_owned(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
        );
        verify_promotion_gate(&beta, &good_sums, 48, 0).unwrap();

        // Insufficient soak hours.
        let err_soak = verify_promotion_gate(&beta, &good_sums, 72, 0).unwrap_err();
        assert!(err_soak.contains("soak gate"), "{err_soak}");

        // Open crash reports.
        let err_crash = verify_promotion_gate(&beta, &good_sums, 48, 2).unwrap_err();
        assert!(err_crash.contains("open crash"), "{err_crash}");

        // Checksum drift (rebuilt instead of promoted).
        let mut drifted = good_sums.clone();
        drifted.insert(
            "boxon-linux-x86_64.tar.gz".to_owned(),
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_owned(),
        );
        let err_drift = verify_promotion_gate(&beta, &drifted, 48, 0).unwrap_err();
        assert!(err_drift.contains("checksum drift"), "{err_drift}");

        // Wrong source channel.
        let stable_entry = sample_signed_entry("1.1.0", UpdateChannel::Stable, Some(72));
        let err_chan = verify_promotion_gate(&stable_entry, &good_sums, 48, 0).unwrap_err();
        assert!(err_chan.contains("expected Beta"), "{err_chan}");
    }

    #[test]
    fn system_package_reports_disabled_reason_and_refuses_install_and_rollback() {
        let sys = InstallKind::SystemPackage {
            distro_hint: "arch".to_owned(),
        };
        assert_eq!(
            sys.disabled_reason(),
            Some("Installed by your system package manager; update with your system updates.")
        );
        assert!(
            InstallKind::AppImage {
                path: PathBuf::from("/opt/Boxon.AppImage")
            }
            .disabled_reason()
            .is_none()
        );

        let tmp = tempfile::tempdir().unwrap();
        let dummy = tmp.path().join("pkg.tar.zst");
        std::fs::write(&dummy, b"pkg").unwrap();
        let err_inst = apply_verified_install_with_rollback(
            &sys,
            "0.13.1",
            "v0.14.0",
            tmp.path(),
            &dummy,
            &[],
        )
        .unwrap_err();
        assert!(err_inst.contains("system package manager"), "{err_inst}");

        let err_rb = rollback_update(tmp.path(), &sys).unwrap_err();
        assert!(err_rb.contains("system package manager"), "{err_rb}");
    }

    #[test]
    fn rollback_round_trip_backs_up_restores_and_tracks_skipped_version() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let appimage_path = tmp.path().join("Boxon.AppImage");
        std::fs::write(&appimage_path, b"old-appimage-v0.13.1").unwrap();

        let new_payload = tmp.path().join("downloaded.AppImage");
        std::fs::write(&new_payload, b"new-appimage-v0.14.0").unwrap();

        let kind = InstallKind::AppImage {
            path: appimage_path.clone(),
        };
        assert!(available_rollback(&data_dir).is_none());

        let res = apply_verified_install_with_rollback(
            &kind,
            "0.13.1",
            "v0.14.0",
            &data_dir,
            &new_payload,
            &[],
        )
        .unwrap();
        assert!(res.applied);
        assert_eq!(std::fs::read(&appimage_path).unwrap(), b"new-appimage-v0.14.0");

        let rec = available_rollback(&data_dir).unwrap();
        assert_eq!(rec.version, "0.13.1");
        assert_eq!(rec.files.len(), 1);

        let replaced = rollback_update(&data_dir, &kind).unwrap();
        assert_eq!(replaced, "v0.14.0");
        assert_eq!(std::fs::read(&appimage_path).unwrap(), b"old-appimage-v0.13.1");
        assert!(available_rollback(&data_dir).is_none());

        let mut skipped = Vec::new();
        record_skipped_version(&mut skipped, &replaced);
        assert!(is_version_skipped(&skipped, "0.14.0"));
        assert!(is_version_skipped(&skipped, "v0.14.0"));
        assert!(!is_version_skipped(&skipped, "0.14.1"));
    }

    fn write_test_zip(path: &Path, entries: &[(&str, &[u8], bool)]) {
        use flate2::{Compression, write::DeflateEncoder};
        use std::io::Write as _;

        let mut buf: Vec<u8> = Vec::new();
        let mut cd: Vec<u8> = Vec::new();
        for &(name, content, deflate) in entries {
            let local_off = buf.len() as u32;
            let mut crc = flate2::Crc::new();
            crc.update(content);
            let crc_val = crc.sum();
            let (method, comp): (u16, Vec<u8>) = if deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(content).unwrap();
                (8, enc.finish().unwrap())
            } else {
                (0, content.to_vec())
            };
            let name_bytes = name.as_bytes();
            // Local file header
            buf.extend_from_slice(b"PK\x03\x04");
            buf.extend_from_slice(&20u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&method.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&crc_val.to_le_bytes());
            buf.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(content.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(&comp);

            // Central directory header
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&crc_val.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(content.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_bytes);
        }
        let cd_off = buf.len() as u32;
        buf.extend_from_slice(&cd);
        // EOCD
        buf.extend_from_slice(b"PK\x05\x06");
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        buf.extend_from_slice(&(cd.len() as u32).to_le_bytes());
        buf.extend_from_slice(&cd_off.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn windows_updater_prefers_self_contained_zip_and_falls_back_to_loose_exe_370() {
        let tmp = tempfile::tempdir().unwrap();
        let gui_exe = tmp.path().join("boxon-gui.exe");
        std::fs::write(&gui_exe, b"gui").unwrap();
        std::fs::write(tmp.path().join("boxon.exe"), b"rt").unwrap();
        let kind = InstallKind::Windows { exe: gui_exe };

        let asset = |name: &str| ReleaseAssetDto {
            name: name.to_owned(),
            browser_download_url: format!("https://example.invalid/{name}"),
            size: 123,
        };

        let with_zip = vec![
            asset("boxon-windows-x86_64.zip"),
            asset("boxon-gui-windows-x86_64.exe"),
            asset("boxon-windows-x86_64.exe"),
        ];
        let sel = select_release_assets(&kind, &with_zip).unwrap();
        assert_eq!(sel.primary.name, "boxon-windows-x86_64.zip");
        assert!(sel.companions.is_empty());

        let legacy_only = vec![
            asset("boxon-gui-windows-x86_64.exe"),
            asset("boxon-windows-x86_64.exe"),
        ];
        let sel_legacy = select_release_assets(&kind, &legacy_only).unwrap();
        assert_eq!(sel_legacy.primary.name, "boxon-gui-windows-x86_64.exe");
        assert_eq!(sel_legacy.companions.len(), 1);
        assert_eq!(sel_legacy.companions[0].name, "boxon-windows-x86_64.exe");
    }

    #[test]
    fn windows_zip_update_unpacks_all_bundle_files_and_rejects_zip_slip_370() {
        let tmp = tempfile::tempdir().unwrap();
        let install_dir = tmp.path().join("install");
        let data_dir = tmp.path().join("data");
        std::fs::create_dir_all(&install_dir).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();

        let gui_exe = install_dir.join("boxon-gui.exe");
        std::fs::write(&gui_exe, b"old-gui").unwrap();
        std::fs::write(install_dir.join("boxon.exe"), b"old-rt").unwrap();
        std::fs::write(install_dir.join("vk-store.exe"), b"old-vkstore").unwrap();

        let zip_path = tmp.path().join("boxon-windows-x86_64.zip");
        write_test_zip(
            &zip_path,
            &[
                ("boxon-windows-x86_64/boxon-gui.exe", b"new-gui-v0.15.1", true),
                ("boxon-windows-x86_64/boxon.exe", b"new-rt-v0.15.1", true),
                ("boxon-windows-x86_64/vk-store.exe", b"new-vkstore", false),
                ("boxon-windows-x86_64/translate-dir.exe", b"new-translate", true),
                ("boxon-windows-x86_64/rect-gs.exe", b"new-rectgs", true),
                ("boxon-windows-x86_64/dxil-probe.exe", b"new-probe", true),
                ("boxon-windows-x86_64/dxil-spirv-c-shared.dll", b"new-dll", true),
                ("boxon-windows-x86_64/README-Windows.txt", b"readme", false),
            ],
        );

        let kind = InstallKind::Windows {
            exe: gui_exe.clone(),
        };
        let res = apply_verified_install_with_rollback(
            &kind,
            "0.15.0",
            "v0.15.1",
            &data_dir,
            &zip_path,
            &[],
        )
        .unwrap();
        assert!(res.applied);
        assert_eq!(std::fs::read(&gui_exe).unwrap(), b"new-gui-v0.15.1");
        assert_eq!(std::fs::read(install_dir.join("boxon.exe")).unwrap(), b"new-rt-v0.15.1");
        assert_eq!(std::fs::read(install_dir.join("vk-store.exe")).unwrap(), b"new-vkstore");
        assert_eq!(std::fs::read(install_dir.join("translate-dir.exe")).unwrap(), b"new-translate");
        assert_eq!(std::fs::read(install_dir.join("rect-gs.exe")).unwrap(), b"new-rectgs");
        assert_eq!(std::fs::read(install_dir.join("dxil-probe.exe")).unwrap(), b"new-probe");
        assert_eq!(std::fs::read(install_dir.join("dxil-spirv-c-shared.dll")).unwrap(), b"new-dll");
        assert_eq!(std::fs::read(install_dir.join("README-Windows.txt")).unwrap(), b"readme");

        // Rollback restores all previously archived binaries cleanly.
        let replaced = rollback_update(&data_dir, &kind).unwrap();
        assert_eq!(replaced, "v0.15.1");
        assert_eq!(std::fs::read(&gui_exe).unwrap(), b"old-gui");
        assert_eq!(std::fs::read(install_dir.join("boxon.exe")).unwrap(), b"old-rt");
        assert_eq!(std::fs::read(install_dir.join("vk-store.exe")).unwrap(), b"old-vkstore");

        // Zip-slip path traversal must be rejected.
        let bad_zip = tmp.path().join("bad.zip");
        write_test_zip(&bad_zip, &[("boxon-windows-x86_64/../escape.exe", b"evil", false)]);
        let err = apply_windows_zip_to_dir(&bad_zip, &gui_exe).unwrap_err();
        assert!(err.contains("unsafe path"), "unexpected error: {err}");
    }

    #[test]
    fn archive_extractors_reject_empty_zip_and_escaping_symlinks_and_allow_dot_slash_538() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. Empty ZIP entry name must return Err (never panic).
        let empty_zip = tmp.path().join("empty-name.zip");
        write_test_zip(&empty_zip, &[("", b"bad", false)]);
        let out_zip = tmp.path().join("out-zip");
        let err = unpack_zip_checked(&empty_zip, &out_zip).unwrap_err();
        assert!(err.contains("empty path"), "unexpected error: {err}");

        // 2. Relative `./boxon-linux-x86_64/...` tarball extracts cleanly instead of stripping `.`.
        let dot_tar = tmp.path().join("dot-slash.tar.gz");
        {
            let f = std::fs::File::create(&dot_tar).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            let bytes = b"gui-bin";
            h.set_size(bytes.len() as u64);
            h.set_mode(0o755);
            h.set_cksum();
            tar.append_data(&mut h, "./boxon-linux-x86_64/bin/boxon-gui", &bytes[..])
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let dot_out = tmp.path().join("dot-out");
        unpack_tar_gz_checked(&dot_tar, &dot_out).unwrap();
        assert_eq!(std::fs::read(dot_out.join("bin/boxon-gui")).unwrap(), b"gui-bin");

        // 3. validate_tar_symlink_target permits intra-archive relative links and rejects escapes.
        assert!(
            validate_tar_symlink_target(
                Path::new("lib/boxon/wine/x86_64-unix/boxon_vkback.so"),
                Path::new("../../libvkback_unix.so")
            )
            .is_ok()
        );
        assert!(
            validate_tar_symlink_target(Path::new("bin/evil"), Path::new("../../etc/passwd"))
                .is_err()
        );
        assert!(
            validate_tar_symlink_target(Path::new("bin/evil"), Path::new("/etc/passwd")).is_err()
        );

        // 4. Tarball containing an escaping symlink is rejected cleanly.
        let bad_sym_tar = tmp.path().join("bad-sym.tar.gz");
        {
            let f = std::fs::File::create(&bad_sym_tar).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut tar = tar::Builder::new(enc);
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_size(0);
            h.set_mode(0o777);
            h.set_cksum();
            tar.append_link(&mut h, "boxon-linux-x86_64/bin/escape", "../../etc/passwd")
                .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let sym_out = tmp.path().join("sym-out");
        let err = unpack_tar_gz_checked(&bad_sym_tar, &sym_out).unwrap_err();
        assert!(
            err.contains("escaping update archive root") || err.contains("unsafe"),
            "unexpected error: {err}"
        );
    }
}

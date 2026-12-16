//! One-click managed Linux Wine/Proton runtime installer for `boxon-gui` (#373).
//!
//! # Ownership and data flow
//!
//! * Probes host Wine/Proton status via [`detect_runtime_status`], distinguishing between a
//!   missing runner, stock Wine / unpatched Steam Proton, and Boxon's managed
//!   `~/.local/share/boxon-proton/proton-custom/` runtime.
//! * Fetches the latest published release from `CaullenOmdahl/boxon-radv-runtime` (overridable
//!   with `BOXON_RUNTIME_REPO`), downloads `SHA256SUMS.txt` and
//!   `boxon-radv-runtime-linux-x86_64.tar.gz` with streaming progress and cooperative
//!   cancellation, verifies the SHA-256 digest via [`crate::updater::verify_sha256_file`],
//!   extracts safely into a sibling staging directory, and atomically swaps it into
//!   `~/.local/share/boxon-proton/proton-custom/`.
//!
//! # Threading
//!
//! * Network I/O, SHA-256 hashing, and archive extraction run on a dedicated background worker
//!   thread (never the Slint UI thread); progress updates are streamed to the UI via callback.
//! * Cancellation is communicated via a shared `Arc<AtomicBool>` polled on every download chunk
//!   and archive entry; an RAII [`StagingGuard`] removes partial temporary directories on any
//!   cancellation or error.

use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use serde::Deserialize;

use crate::runner;
use crate::updater::{CURRENT_VERSION, parse_sha256sums, verify_sha256_file};

/// Default GitHub repository hosting versioned Linux Boxon RADV Proton runtime releases (#373).
pub const DEFAULT_RUNTIME_REPO: &str = "CaullenOmdahl/boxon-radv-runtime";
/// Canonical Linux x86_64 runtime archive asset name.
pub const RUNTIME_ASSET_NAME: &str = "boxon-radv-runtime-linux-x86_64.tar.gz";
/// Checksum manifest asset name matching `updater.rs` conventions.
pub const RUNTIME_SUMS_NAME: &str = "SHA256SUMS.txt";
/// Version stamp written at the root of the managed runtime directory.
pub const RUNTIME_VERSION_MARKER: &str = "boxon-runtime-version.txt";

static STAGING_NONCE: AtomicU64 = AtomicU64::new(1);

/// High-level Linux Wine/Proton runtime availability state surfaced by `boxon-gui` (#373).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManagedRuntimeStatus {
    /// Native Windows host; Wine/Proton is not used.
    NotApplicable,
    /// Linux host with no Wine or Proton runner discovered anywhere.
    Missing,
    /// Linux host with stock Wine or an unpatched Steam/system Proton runner.
    StockOrUnpatched { runner_path: PathBuf },
    /// Linux host running Boxon's managed `proton-custom` runtime.
    ManagedBoxon {
        runner_path: PathBuf,
        version: Option<String>,
    },
}

/// Phase reported during a managed runtime installation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeInstallPhase {
    Checking,
    Downloading,
    Verifying,
    Extracting,
    Installing,
    Complete,
}

/// Progress snapshot streamed from the installer worker to the Slint UI.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeInstallProgress {
    pub phase: RuntimeInstallPhase,
    pub fraction: f32,
    pub message: String,
}

/// Minimal GitHub release asset metadata needed for runtime asset selection.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct RuntimeReleaseAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct GitHubRuntimeRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<RuntimeReleaseAsset>,
}

/// RAII cleanup guard ensuring partial downloads and staging directories are always deleted on
/// error or cancellation (#373).
struct StagingGuard(PathBuf);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.0.exists() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Resolves the GitHub `owner/repo` hosting Boxon RADV runtime releases.
pub fn runtime_repo() -> String {
    std::env::var("BOXON_RUNTIME_REPO")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && s.contains('/'))
        .unwrap_or_else(|| DEFAULT_RUNTIME_REPO.to_owned())
}

/// Computes the canonical managed runtime target directory under `home`:
/// `<home>/.local/share/boxon-proton/proton-custom`.
pub fn managed_runtime_dir_from(home: Option<&Path>) -> Option<PathBuf> {
    home.filter(|h| !h.as_os_str().is_empty())
        .map(|h| h.join(".local/share/boxon-proton/proton-custom"))
}

/// Computes the canonical managed runtime target directory for the current user's `$HOME`.
pub fn managed_runtime_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    managed_runtime_dir_from(Some(Path::new(&home)))
}

/// Pure status classifier so unit tests can verify all runtime states without touching `$HOME`.
pub fn detect_runtime_status_from(
    is_windows: bool,
    home: Option<&Path>,
    discovered_runner: Option<&Path>,
) -> ManagedRuntimeStatus {
    if is_windows {
        return ManagedRuntimeStatus::NotApplicable;
    }
    let Some(runner_path) = discovered_runner else {
        return ManagedRuntimeStatus::Missing;
    };
    let managed_dir = managed_runtime_dir_from(home);
    let in_managed_dir = managed_dir
        .as_deref()
        .is_some_and(|dir| runner_path.starts_with(dir));
    let marker_version = runner_path
        .parent()
        .map(|p| p.join(RUNTIME_VERSION_MARKER))
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    if in_managed_dir || marker_version.is_some() {
        ManagedRuntimeStatus::ManagedBoxon {
            runner_path: runner_path.to_path_buf(),
            version: marker_version,
        }
    } else {
        ManagedRuntimeStatus::StockOrUnpatched {
            runner_path: runner_path.to_path_buf(),
        }
    }
}

/// Probes the current host's Wine/Proton runtime status (#373).
pub fn detect_runtime_status(override_wine: Option<&Path>) -> ManagedRuntimeStatus {
    if cfg!(windows) {
        return ManagedRuntimeStatus::NotApplicable;
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let discovered = runner::discover_wine_runner_only(override_wine);
    detect_runtime_status_from(false, home.as_deref(), discovered.as_deref())
}

/// Selects the Linux x86_64 runtime tarball and `SHA256SUMS.txt` manifest from a release's assets.
pub fn select_runtime_release_assets(
    assets: &[RuntimeReleaseAsset],
) -> Result<(RuntimeReleaseAsset, RuntimeReleaseAsset), String> {
    let tarball = assets
        .iter()
        .find(|a| a.name == RUNTIME_ASSET_NAME)
        .or_else(|| {
            assets.iter().find(|a| {
                a.name.starts_with("boxon-radv-runtime-linux-x86_64")
                    && a.name.ends_with(".tar.gz")
            })
        })
        .cloned()
        .ok_or_else(|| {
            format!(
                "Latest runtime release does not contain `{RUNTIME_ASSET_NAME}`."
            )
        })?;
    let sums = assets
        .iter()
        .find(|a| a.name == RUNTIME_SUMS_NAME)
        .cloned()
        .ok_or_else(|| {
            format!(
                "Latest runtime release does not contain `{RUNTIME_SUMS_NAME}`; refusing unverified install."
            )
        })?;
    Ok((tarball, sums))
}

fn validate_archive_rel_path(path: &Path) -> Result<PathBuf, String> {
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Refusing unsafe runtime archive path `{}`.",
                    path.display()
                ));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Ok(PathBuf::from("."));
    }
    Ok(clean)
}

/// Safely extracts a `.tar.gz` runtime archive into `dest_dir`, rejecting path traversal and
/// unsafe links, polling `cancel` on every entry, and returning the extracted directory containing
/// the `proton` entrypoint (#373).
pub fn extract_tar_gz_safe<F>(
    tarball_path: &Path,
    dest_dir: &Path,
    cancel: &AtomicBool,
    on_progress: &mut F,
) -> Result<PathBuf, String>
where
    F: FnMut(RuntimeInstallProgress),
{
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("Failed creating extraction staging directory: {e}"))?;

    let file = std::fs::File::open(tarball_path)
        .map_err(|e| format!("Failed opening downloaded runtime archive: {e}"))?;
    let decoder = GzDecoder::new(file);
    let mut archive = tar::Archive::new(decoder);
    let entries = archive
        .entries()
        .map_err(|e| format!("Failed reading runtime archive entries: {e}"))?;

    let mut extracted_count: u64 = 0;
    for entry_res in entries {
        if cancel.load(Ordering::Relaxed) {
            return Err("Runtime installation cancelled.".to_owned());
        }
        let mut entry =
            entry_res.map_err(|e| format!("Corrupt entry in runtime archive: {e}"))?;
        let raw_path = entry
            .path()
            .map_err(|e| format!("Invalid path in runtime archive: {e}"))?
            .into_owned();
        let rel = validate_archive_rel_path(&raw_path)?;

        let etype = entry.header().entry_type();
        if etype.is_symlink() || etype.is_hard_link() {
            if let Ok(Some(target)) = entry.link_name() {
                let target_path = target.as_ref();
                if target_path.is_absolute()
                    || target_path
                        .components()
                        .any(|c| matches!(c, Component::ParentDir))
                {
                    return Err(format!(
                        "Refusing unsafe symlink in runtime archive: `{}` -> `{}`.",
                        rel.display(),
                        target_path.display()
                    ));
                }
            } else {
                return Err(format!(
                    "Refusing unreadable link in runtime archive: `{}`.",
                    rel.display()
                ));
            }
        }

        // INVARIANT (#466): Use `entry.unpack_in(dest_dir)` (not `entry.unpack(&out_path)`)
        // so archive hardlinks resolve relative to `dest_dir` rather than the process CWD
        // and `tar` enforces canonical `validate_inside_dst` containment across intermediate
        // directories.
        let unpacked = entry
            .unpack_in(dest_dir)
            .map_err(|e| format!("Failed extracting {}: {e}", rel.display()))?;
        if !unpacked {
            return Err(format!(
                "Refusing unsafe path outside destination in runtime archive: `{}`.",
                rel.display()
            ));
        }

        extracted_count += 1;
        if extracted_count.is_multiple_of(250) {
            on_progress(RuntimeInstallProgress {
                phase: RuntimeInstallPhase::Extracting,
                fraction: 0.78 + (0.18 * (1.0 - 1.0 / (1.0 + extracted_count as f32 / 2000.0))),
                message: format!("Extracting Boxon runtime ({extracted_count} files)..."),
            });
        }
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime installation cancelled.".to_owned());
    }

    let nested = dest_dir.join("proton-custom");
    let root = if nested.join("proton").is_file() {
        nested
    } else if dest_dir.join("proton").is_file() {
        dest_dir.to_path_buf()
    } else {
        return Err(
            "Extracted runtime archive does not contain a `proton` entrypoint.".to_owned(),
        );
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for rel_exec in ["proton", "files/bin/wine", "files/bin/wineserver"] {
            let p = root.join(rel_exec);
            if p.is_file()
                && let Ok(meta) = std::fs::metadata(&p)
            {
                let mut perms = meta.permissions();
                perms.set_mode(perms.mode() | 0o755);
                let _ = std::fs::set_permissions(&p, perms);
            }
        }
    }

    Ok(root)
}

fn unique_sibling_path(target_dir: &Path, prefix: &str) -> Result<PathBuf, String> {
    let parent = target_dir
        .parent()
        .ok_or_else(|| format!("Target runtime path `{}` has no parent directory.", target_dir.display()))?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let nonce = STAGING_NONCE.fetch_add(1, Ordering::Relaxed);
    Ok(parent.join(format!("{prefix}-{}-{ts}-{nonce}", std::process::id())))
}

/// Atomically installs a staged runtime directory into `target_dir` with rollback on failure (#373).
///
/// INVARIANT (#373): `target_dir` is replaced via sibling `std::fs::rename` with an atomic
/// backup of any previous `proton-custom` directory, so a failed or cancelled install never leaves
/// a half-extracted `~/.local/share/boxon-proton/proton-custom/`.
pub fn atomic_install_runtime_dir(staged_root: &Path, target_dir: &Path) -> Result<PathBuf, String> {
    if !staged_root.join("proton").is_file() {
        return Err(format!(
            "Staged runtime directory `{}` is missing `proton`.",
            staged_root.display()
        ));
    }
    let parent = target_dir
        .parent()
        .ok_or_else(|| format!("Target runtime path `{}` has no parent directory.", target_dir.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Failed creating runtime parent directory {}: {e}", parent.display()))?;

    let backup_dir = if target_dir.exists() {
        let bak = unique_sibling_path(target_dir, ".proton-custom-prev")?;
        std::fs::rename(target_dir, &bak).map_err(|e| {
            format!(
                "Failed moving existing runtime {} to backup {}: {e}",
                target_dir.display(),
                bak.display()
            )
        })?;
        Some(bak)
    } else {
        None
    };

    if let Err(err) = std::fs::rename(staged_root, target_dir) {
        if let Some(ref bak) = backup_dir {
            let _ = std::fs::rename(bak, target_dir);
        }
        return Err(format!(
            "Failed installing runtime into {}: {err}",
            target_dir.display()
        ));
    }

    if let Some(bak) = backup_dir {
        let _ = std::fs::remove_dir_all(bak);
    }

    Ok(target_dir.join("proton"))
}

/// Downloads, verifies, extracts, and atomically installs the latest `boxon-radv-runtime` release
/// into `target_dir` (`~/.local/share/boxon-proton/proton-custom/`) (#373).
pub fn install_runtime_from_repo_sync<F>(
    repo: &str,
    target_dir: &Path,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(String, PathBuf), String>
where
    F: FnMut(RuntimeInstallProgress),
{
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed starting async HTTP runtime: {e}"))?;

    rt.block_on(install_runtime_from_repo_async(
        repo,
        target_dir,
        cancel,
        &mut on_progress,
    ))
}

/// Maximum time to wait for the next TCP chunk during runtime download before failing (`#538`).
const DOWNLOAD_STALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Poll slice while awaiting a download chunk so Cancel aborts a stalled stream within <= 250 ms (`#538`).
const DOWNLOAD_CANCEL_POLL: Duration = Duration::from_millis(250);

/// Awaits one chunk from `fut` while polling `cancel` every `poll_interval`, failing cleanly if no
/// bytes arrive within `stall_timeout` (`#538`).
async fn next_chunk_cancellable<T, E, F>(
    fut: F,
    cancel: &AtomicBool,
    poll_interval: Duration,
    stall_timeout: Duration,
) -> Result<Option<T>, String>
where
    F: std::future::Future<Output = Result<Option<T>, E>>,
    E: std::fmt::Display,
{
    let deadline = tokio::time::Instant::now() + stall_timeout;
    let mut fut = std::pin::pin!(fut);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Runtime installation cancelled.".to_owned());
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return Err("Download stalled (timed out waiting for data).".to_owned());
        }
        let step = poll_interval.min(deadline.saturating_duration_since(now));
        match tokio::time::timeout(step, fut.as_mut()).await {
            Ok(Ok(chunk)) => return Ok(chunk),
            Ok(Err(e)) => return Err(format!("Download interrupted: {e}")),
            Err(_) => continue,
        }
    }
}

async fn install_runtime_from_repo_async<F>(
    repo: &str,
    target_dir: &Path,
    cancel: Arc<AtomicBool>,
    on_progress: &mut F,
) -> Result<(String, PathBuf), String>
where
    F: FnMut(RuntimeInstallProgress),
{
    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime installation cancelled.".to_owned());
    }

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Checking,
        fraction: 0.02,
        message: format!("Checking latest release from {repo}..."),
    });

    let client = reqwest::Client::builder()
        .user_agent(format!("boxon-gui/{CURRENT_VERSION}"))
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(DOWNLOAD_STALL_TIMEOUT)
        .build()
        .map_err(|e| format!("Failed creating HTTP client: {e}"))?;

    let api_url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let release: GitHubRuntimeRelease = client
        .get(&api_url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Failed checking latest Boxon runtime release: {e}"))?
        .error_for_status()
        .map_err(|e| format!("GitHub Releases API returned an error for {repo}: {e}"))?
        .json()
        .await
        .map_err(|e| format!("Invalid GitHub release metadata for {repo}: {e}"))?;

    if release.draft {
        return Err("Latest runtime release is still a draft.".to_owned());
    }

    let (tarball_asset, sums_asset) = select_runtime_release_assets(&release.assets)?;

    let parent = target_dir
        .parent()
        .ok_or_else(|| format!("Target runtime path `{}` has no parent.", target_dir.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Failed creating {}: {e}", parent.display()))?;

    let staging_dir = unique_sibling_path(target_dir, ".proton-custom-staging")?;
    std::fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("Failed creating staging directory: {e}"))?;
    let _guard = StagingGuard(staging_dir.clone());

    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime installation cancelled.".to_owned());
    }

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Checking,
        fraction: 0.05,
        message: format!("Fetching {} ({})...", sums_asset.name, release.tag_name),
    });

    let sums_text = client
        .get(&sums_asset.browser_download_url)
        .send()
        .await
        .map_err(|e| format!("Failed downloading {}: {e}", sums_asset.name))?
        .error_for_status()
        .map_err(|e| format!("HTTP error downloading {}: {e}", sums_asset.name))?
        .text()
        .await
        .map_err(|e| format!("Failed reading {}: {e}", sums_asset.name))?;

    let sums = parse_sha256sums(&sums_text);
    let expected_hex = sums.get(&tarball_asset.name).ok_or_else(|| {
        format!(
            "{} does not list a SHA-256 checksum for {}; refusing install.",
            sums_asset.name, tarball_asset.name
        )
    })?;

    let tarball_path = staging_dir.join(&tarball_asset.name);
    let mut resp = client
        .get(&tarball_asset.browser_download_url)
        .send()
        .await
        .map_err(|e| format!("Failed downloading {}: {e}", tarball_asset.name))?
        .error_for_status()
        .map_err(|e| format!("HTTP error downloading {}: {e}", tarball_asset.name))?;

    let total = resp.content_length().unwrap_or(tarball_asset.size);
    let mut out_file = std::fs::File::create(&tarball_path)
        .map_err(|e| format!("Failed creating {}: {e}", tarball_path.display()))?;
    let mut downloaded: u64 = 0;
    let mut last_emit: u64 = 0;

    // INVARIANT (#538): Poll `cancel` every 250 ms while awaiting each chunk so cancelling a
    // stalled download aborts immediately and releases `AppCore::runtime_installing`.
    while let Some(chunk) = next_chunk_cancellable(
        resp.chunk(),
        &cancel,
        DOWNLOAD_CANCEL_POLL,
        DOWNLOAD_STALL_TIMEOUT,
    )
    .await?
    {
        if cancel.load(Ordering::Relaxed) {
            drop(out_file);
            return Err("Runtime installation cancelled.".to_owned());
        }
        out_file
            .write_all(&chunk)
            .map_err(|e| format!("Failed writing runtime download: {e}"))?;
        downloaded += chunk.len() as u64;
        if downloaded.saturating_sub(last_emit) >= 512 * 1024 || (total > 0 && downloaded >= total)
        {
            last_emit = downloaded;
            let dl_frac = if total > 0 {
                (downloaded as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
            let msg = if total > 0 {
                let tot_mb = total as f64 / (1024.0 * 1024.0);
                format!(
                    "Downloading Boxon runtime {} ({dl_mb:.0} / {tot_mb:.0} MB)...",
                    release.tag_name
                )
            } else {
                format!(
                    "Downloading Boxon runtime {} ({dl_mb:.0} MB)...",
                    release.tag_name
                )
            };
            on_progress(RuntimeInstallProgress {
                phase: RuntimeInstallPhase::Downloading,
                fraction: 0.05 + dl_frac * 0.65,
                message: msg,
            });
        }
    }
    drop(out_file);

    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime installation cancelled.".to_owned());
    }

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Verifying,
        fraction: 0.72,
        message: format!("Verifying SHA-256 checksum for {}...", tarball_asset.name),
    });
    verify_sha256_file(&tarball_path, expected_hex)?;

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Extracting,
        fraction: 0.76,
        message: format!("Extracting Boxon runtime {}...", release.tag_name),
    });
    let extract_dir = staging_dir.join("extract");
    let staged_root = extract_tar_gz_safe(&tarball_path, &extract_dir, &cancel, on_progress)?;

    // Stamp version marker if the tarball did not already embed one.
    let marker_path = staged_root.join(RUNTIME_VERSION_MARKER);
    if !marker_path.is_file() {
        let _ = std::fs::write(&marker_path, format!("{}\n", release.tag_name));
    }

    if cancel.load(Ordering::Relaxed) {
        return Err("Runtime installation cancelled.".to_owned());
    }

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Installing,
        fraction: 0.98,
        message: format!("Activating Boxon runtime {}...", release.tag_name),
    });
    let installed_proton = atomic_install_runtime_dir(&staged_root, target_dir)?;

    on_progress(RuntimeInstallProgress {
        phase: RuntimeInstallPhase::Complete,
        fraction: 1.0,
        message: format!("Boxon runtime {} installed.", release.tag_name),
    });

    Ok((release.tag_name, installed_proton))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use sha2::{Digest, Sha256};

    fn make_test_tar_gz(path: &Path, entries: &[(&str, &[u8])]) -> String {
        let f = std::fs::File::create(path).expect("create tar.gz");
        let enc = GzEncoder::new(f, Compression::fast());
        let mut builder = tar::Builder::new(enc);
        for (rel, data) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            builder
                .append_data(&mut header, rel, *data)
                .expect("append entry");
        }
        let enc = builder.into_inner().expect("finish tar");
        enc.finish().expect("finish gzip");

        let bytes = std::fs::read(path).expect("read tar.gz");
        let digest = Sha256::digest(&bytes);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn select_runtime_release_assets_picks_tarball_and_checksums_373() {
        let assets = vec![
            RuntimeReleaseAsset {
                name: "SHA256SUMS.txt".to_owned(),
                browser_download_url: "https://example.invalid/SHA256SUMS.txt".to_owned(),
                size: 105,
            },
            RuntimeReleaseAsset {
                name: "boxon-radv-runtime-linux-x86_64.tar.gz".to_owned(),
                browser_download_url:
                    "https://example.invalid/boxon-radv-runtime-linux-x86_64.tar.gz".to_owned(),
                size: 587_422_098,
            },
        ];
        let (tarball, sums) = select_runtime_release_assets(&assets).expect("must select both");
        assert_eq!(tarball.name, RUNTIME_ASSET_NAME);
        assert_eq!(sums.name, RUNTIME_SUMS_NAME);

        // Missing SHA256SUMS.txt must be refused.
        let no_sums = vec![assets[1].clone()];
        let err = select_runtime_release_assets(&no_sums).expect_err("must reject missing sums");
        assert!(err.contains("SHA256SUMS.txt"));

        // Missing tarball must be refused.
        let no_tar = vec![assets[0].clone()];
        let err = select_runtime_release_assets(&no_tar).expect_err("must reject missing tar");
        assert!(err.contains(RUNTIME_ASSET_NAME));
    }

    #[test]
    fn detect_runtime_status_classifies_missing_stock_and_managed_373() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let home = tmp.path();

        assert_eq!(
            detect_runtime_status_from(true, Some(home), None),
            ManagedRuntimeStatus::NotApplicable
        );
        assert_eq!(
            detect_runtime_status_from(false, Some(home), None),
            ManagedRuntimeStatus::Missing
        );

        let stock_wine = Path::new("/usr/bin/wine64");
        assert_eq!(
            detect_runtime_status_from(false, Some(home), Some(stock_wine)),
            ManagedRuntimeStatus::StockOrUnpatched {
                runner_path: stock_wine.to_path_buf()
            }
        );

        let managed_dir = managed_runtime_dir_from(Some(home)).expect("managed dir");
        std::fs::create_dir_all(&managed_dir).expect("mkdir");
        let proton = managed_dir.join("proton");
        std::fs::write(&proton, "#!/bin/sh\n").expect("write proton");
        std::fs::write(managed_dir.join(RUNTIME_VERSION_MARKER), "v0.1.0-r24\n")
            .expect("write version");

        assert_eq!(
            detect_runtime_status_from(false, Some(home), Some(&proton)),
            ManagedRuntimeStatus::ManagedBoxon {
                runner_path: proton,
                version: Some("v0.1.0-r24".to_owned()),
            }
        );
    }

    #[test]
    fn verify_extract_atomic_swap_and_runner_discovery_373() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let home = tmp.path();
        let target_dir = managed_runtime_dir_from(Some(home)).expect("target dir");

        // Before install, runner probe finds nothing under this isolated HOME.
        let mut searched = Vec::new();
        assert!(runner::find_boxon_proton_from(home, &mut searched).is_none());

        let tarball_path = tmp.path().join(RUNTIME_ASSET_NAME);
        let hex = make_test_tar_gz(
            &tarball_path,
            &[
                ("proton-custom/proton", b"#!/bin/sh\necho ok\n"),
                ("proton-custom/boxon-runtime-version.txt", b"v0.1.0-r24\n"),
                ("proton-custom/files/bin/wine", b"elf"),
            ],
        );

        // SHA-256 verification passes with right digest and rejects mismatch.
        verify_sha256_file(&tarball_path, &hex).expect("valid sha256");
        let bad_hex = "0".repeat(64);
        assert!(verify_sha256_file(&tarball_path, &bad_hex).is_err());

        // Safe extraction + atomic swap into ~/.local/share/boxon-proton/proton-custom.
        let staging = tmp.path().join("staging");
        let cancel = AtomicBool::new(false);
        let mut events = Vec::new();
        let staged_root =
            extract_tar_gz_safe(&tarball_path, &staging, &cancel, &mut |ev| events.push(ev))
                .expect("extract");
        let installed = atomic_install_runtime_dir(&staged_root, &target_dir).expect("swap");
        assert_eq!(installed, target_dir.join("proton"));
        assert!(installed.is_file());

        // Runner immediately discovers the newly installed runtime without a restart.
        let mut searched_after = Vec::new();
        let found = runner::find_boxon_proton_from(home, &mut searched_after)
            .expect("runner must immediately discover installed runtime");
        assert_eq!(found, installed);

        // Status immediately reports ManagedBoxon with version marker.
        assert_eq!(
            detect_runtime_status_from(false, Some(home), Some(&found)),
            ManagedRuntimeStatus::ManagedBoxon {
                runner_path: found,
                version: Some("v0.1.0-r24".to_owned()),
            }
        );

        // Upgrade over existing target_dir cleanly replaces it and leaves no backup directory.
        let upgrade_tar = tmp.path().join("upgrade.tar.gz");
        make_test_tar_gz(
            &upgrade_tar,
            &[
                ("proton-custom/proton", b"#!/bin/sh\necho v2\n"),
                ("proton-custom/boxon-runtime-version.txt", b"v0.2.0-r25\n"),
            ],
        );
        let staging2 = tmp.path().join("staging2");
        let staged_root2 =
            extract_tar_gz_safe(&upgrade_tar, &staging2, &cancel, &mut |_| {}).expect("extract v2");
        atomic_install_runtime_dir(&staged_root2, &target_dir).expect("upgrade swap");
        assert_eq!(
            std::fs::read_to_string(target_dir.join(RUNTIME_VERSION_MARKER))
                .expect("read v2")
                .trim(),
            "v0.2.0-r25"
        );
        let leftovers: Vec<_> = std::fs::read_dir(target_dir.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".proton-custom-prev"))
            .collect();
        assert!(leftovers.is_empty(), "backup dir must be cleaned after swap");
    }

    #[test]
    fn extract_rejects_cancel_and_staging_guard_cleans_temp_dir_373() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tarball_path = tmp.path().join(RUNTIME_ASSET_NAME);
        make_test_tar_gz(
            &tarball_path,
            &[("proton-custom/proton", b"#!/bin/sh\n")],
        );

        let staging = tmp.path().join(".proton-custom-staging-test");
        std::fs::create_dir_all(&staging).expect("mkdir");
        {
            let _guard = StagingGuard(staging.clone());
            let cancel = AtomicBool::new(true);
            let err = extract_tar_gz_safe(&tarball_path, &staging, &cancel, &mut |_| {})
                .expect_err("cancelled extract must fail");
            assert!(err.contains("cancelled"));
        }
        assert!(
            !staging.exists(),
            "StagingGuard must delete partial staging directory on cancel/error"
        );
    }

    #[test]
    fn validate_archive_rel_path_rejects_traversal_373() {
        assert!(validate_archive_rel_path(Path::new("../evil")).is_err());
        assert!(validate_archive_rel_path(Path::new("a/../../evil")).is_err());
        assert!(validate_archive_rel_path(Path::new("/etc/passwd")).is_err());
        assert_eq!(
            validate_archive_rel_path(Path::new("./proton-custom/proton")).unwrap(),
            PathBuf::from("proton-custom/proton")
        );
    }

    #[test]
    fn extract_tar_gz_safe_handles_hardlinks_inside_dest_dir_466() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let tarball_path = tmp.path().join(RUNTIME_ASSET_NAME);
        {
            let file = std::fs::File::create(&tarball_path).expect("create tar.gz");
            let enc = flate2::write::GzEncoder::new(file, flate2::Compression::default());
            let mut builder = tar::Builder::new(enc);

            let body = b"#!/bin/sh\necho hardlink-ok\n";
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(body.len() as u64);
            hdr.set_mode(0o755);
            hdr.set_cksum();
            builder
                .append_data(&mut hdr, "proton-custom/proton", &body[..])
                .expect("append proton");

            let mut link_hdr = tar::Header::new_gnu();
            link_hdr.set_entry_type(tar::EntryType::Link);
            link_hdr.set_size(0);
            link_hdr.set_mode(0o755);
            builder
                .append_link(&mut link_hdr, "proton-custom/proton-link", "proton-custom/proton")
                .expect("append hardlink");

            let enc = builder.into_inner().expect("finish tar");
            enc.finish().expect("finish gz");
        }

        let staging = tmp.path().join("staging");
        let cancel = AtomicBool::new(false);
        let root = extract_tar_gz_safe(&tarball_path, &staging, &cancel, &mut |_| {})
            .expect("hardlink archive must extract cleanly via unpack_in");
        assert!(root.join("proton").is_file());
        assert_eq!(
            std::fs::read_to_string(root.join("proton-link")).expect("read hardlinked file"),
            "#!/bin/sh\necho hardlink-ok\n"
        );
    }

    #[test]
    fn next_chunk_cancellable_aborts_stalled_future_on_cancel_and_timeout_538() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();

        // 1. Setting cancel aborts a stalled future within one poll slice (without waiting for stall timeout).
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let t0 = std::time::Instant::now();
        let res: Result<Option<Vec<u8>>, String> = rt.block_on(async move {
            let trigger = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(30)).await;
                cancel_bg.store(true, Ordering::Relaxed);
            });
            let stalled = std::future::pending::<Result<Option<Vec<u8>>, &str>>();
            let out = next_chunk_cancellable(
                stalled,
                &cancel,
                Duration::from_millis(20),
                Duration::from_secs(10),
            )
            .await;
            let _ = trigger.await;
            out
        });
        assert_eq!(res.unwrap_err(), "Runtime installation cancelled.");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "cancel must abort stalled download promptly (#538)"
        );

        // 2. Without cancel, stall timeout terminates cleanly.
        let cancel_off = AtomicBool::new(false);
        let res_timeout: Result<Option<Vec<u8>>, String> = rt.block_on(next_chunk_cancellable(
            std::future::pending::<Result<Option<Vec<u8>>, &str>>(),
            &cancel_off,
            Duration::from_millis(15),
            Duration::from_millis(60),
        ));
        assert!(res_timeout.unwrap_err().contains("Download stalled"));
    }
}

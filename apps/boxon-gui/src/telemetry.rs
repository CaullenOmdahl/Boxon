//! Opt-in sanitized telemetry and crash/session report builder for `boxon-gui` (#318, #339, #516).
//!
//! Collects hardware capabilities, update channel (`"stable"` | `"beta"`), session configuration,
//! parsed `vk.log` (diagnostic mode) or `session_log` fallback (normal mode when `VKB_LIVE_LOG`
//! is unset) / frame-time metrics, and redacted tail logs strictly after the user reviews
//! and submits (or exports) a report.
//! Crash/non-zero exit or GPU fault detection ([`should_auto_prompt`]) flags `auto_prompt = true`
//! so the UI opens the preview dialog automatically, while background uploads never happen without
//! an explicit user action. Optional per-report screenshots (`screenshot_png_b64`) are strictly
//! gated to the private intake (`submit_report_http`) and never included in GitHub issue URLs,
//! public/offline Markdown summaries, or exported `.tar.gz` bundles (Rule #1).
//! Loaded local reports (e.g. a startup-salvaged launcher crash created before the deferred
//! hardware probe) have their placeholder GPU block backfilled from the current hardware snapshot
//! (`backfill_loaded_gpu`, #474), so a report no longer says `No graphics card detected` on a
//! working adapter.

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde::{Deserialize, Serialize};

use crate::backend::default_data_dir;
use crate::config::{EffectiveConfig, GlobalConfig};
use crate::gpu::HardwareReport;
use crate::library::DiscoveryReport;
use crate::runner::{LaunchStatus, live_log_dir};

pub const DEFAULT_TELEMETRY_ENDPOINT: &str = "https://boxon.dumawtf.com/v1/reports";
pub const MAX_VK_LOG_BYTES: usize = 256 * 1024;
pub const MAX_SESSION_LOG_BYTES: usize = 128 * 1024;
pub const MAX_LOCAL_REPORTS: usize = 20;
/// Maximum raw PNG size (`1.2 MiB`) permitted for opt-in private intake screenshot attachments so
/// base64 + JSON stays well under the telemetry worker's `2 MiB` compressed / `4 MiB` raw caps (#339).
pub const MAX_SCREENSHOT_RAW_BYTES: usize = 1_258_291;

fn default_update_channel() -> String {
    "stable".to_owned()
}

fn normalize_update_channel(raw: &str) -> String {
    if raw.trim().eq_ignore_ascii_case("beta") {
        "beta".to_owned()
    } else {
        "stable".to_owned()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemTelemetry {
    pub os: String,
    pub arch: String,
    pub distro: Option<String>,
    pub cpu_model: String,
    pub cpu_threads: usize,
    pub has_sse4a: bool,
    pub ram_mb: Option<u64>,
    #[serde(default = "default_update_channel")]
    pub update_channel: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub name: String,
    pub vendor: Option<String>,
    pub driver: Option<String>,
    pub vram_mb: Option<u64>,
    pub rebar: Option<bool>,
    pub vrs: Option<bool>,
    pub hdr10: Option<bool>,
    /// Vulkan adapter class (`"discrete"`, `"integrated"`, etc.) (#369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_type: Option<String>,
    /// Whether the adapter is an integrated UMA / APU device (#362, #369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_uma: Option<bool>,
    /// Raw `local_heap_bytes` reported by the Vulkan adapter probe (#362, #369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_heap_bytes: Option<u64>,
    /// Raw `effective_budget_bytes` (carve-out + unified GTT pool on UMA APUs) (#362, #369).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_budget_bytes: Option<u64>,
}

/// Sanitized controller & keyboard configuration snapshot for hardware verification (#369).
///
/// INVARIANT (#369, O80): Contains only generic device family labels and layout/prompt enums —
/// never hardware serial numbers, HID device paths, or raw user paths.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTelemetry {
    pub controller_backend: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connected_controllers: Vec<String>,
    pub prompt_style: String,
    pub keyboard_layout: String,
    pub custom_key_bindings: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingsTelemetry {
    pub console_profile: String,
    pub profile_mode: String,
    pub output_resolution: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub fps_title_native: bool,
    pub present_mode: String,
    pub rt_enabled: bool,
    pub vrs_mode: String,
    pub hdr_mode: String,
    pub launch_mode: String,
    pub diagnostic_log: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionMetrics {
    pub renderer: Option<String>,
    pub frames: Option<u64>,
    pub fps_mean: Option<f64>,
    pub fps_p50: Option<f64>,
    pub fps_p95: Option<f64>,
    pub fps_p99: Option<f64>,
    pub fps_1pct_low: Option<f64>,
    pub vram_used_mb: Option<u64>,
    pub vram_budget_mb: Option<u64>,
    pub gtt_used_mb: Option<u64>,
    pub host_rss_mb: Option<f64>,
    pub streaming_tier: Option<String>,
    pub dropped_lists: Option<u64>,
    pub unresolved_targets: Option<u64>,
    pub translated_shaders: Option<u64>,
    pub faults: Option<u64>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInfoTelemetry {
    pub exit_kind: String,
    pub exit_code: Option<i32>,
    pub auto_prompted: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preflight_warnings: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogsTelemetry {
    pub vk_log: Option<String>,
    pub session_log: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryReport {
    pub schema_version: u32,
    pub local_id: String,
    pub kind: String,
    pub app_version: String,
    pub created_at: String,
    pub summary: String,
    pub user_notes: String,
    pub system: SystemTelemetry,
    pub gpu: GpuTelemetry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<InputTelemetry>,
    pub settings: SettingsTelemetry,
    pub metrics: SessionMetrics,
    pub session: SessionInfoTelemetry,
    pub logs: LogsTelemetry,
    /// Opt-in base64-encoded PNG screenshot strictly for private telemetry intake (#339).
    ///
    /// INVARIANT (#339, Rule #1): Enforced `None` on every new draft and MUST NEVER be included
    /// in `build_github_issue_url`, public/offline Markdown summaries, or exported bundles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_png_b64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalReportSummary {
    pub local_id: String,
    pub created_at: String,
    pub kind: String,
    pub exit_kind: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReportDraftDto {
    pub report: TelemetryReport,
    pub pretty_json: String,
    pub github_issue_url: String,
    pub endpoint: String,
    pub local_reports: Vec<LocalReportSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubmitReportResult {
    pub ok: bool,
    pub report_id: String,
    pub created_at: String,
    pub github_issue_url: String,
    pub endpoint: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportBundleResult {
    pub path: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionReportReadyEvent {
    pub report_id: String,
    pub kind: String,
    pub auto_prompt: bool,
    pub reason: String,
}

/// Snapshot of launcher context gathered without holding `AppState` mutexes across I/O.
pub struct CaptureSnapshot {
    pub cfg: GlobalConfig,
    pub hw: HardwareReport,
    pub library: DiscoveryReport,
    pub launch_status: LaunchStatus,
    pub session_logs: Vec<String>,
    /// Sanitized display family names of currently connected controllers (#369).
    pub connected_controllers: Vec<String>,
}

/// Title metadata used only for local redaction tokens before saving or previewing a report.
pub struct CaptureTitle<'a> {
    pub name: Option<&'a str>,
    pub root: Option<&'a Path>,
    pub exe: Option<&'a Path>,
}

/// Determines whether the launcher should auto-prompt the user with a report preview after a
/// session exits (#339).
///
/// Returns `false` whenever `user_stopped` is `true` or on a clean `exit_code == Some(0)` with
/// no GPU/exception markers. Returns `true` on launch failure, non-zero exit code, or when
/// `vk_log_tail` contains `"VK_ERROR_DEVICE_LOST"`, `"GPU fault"`, or `"Unhandled exception"`.
pub fn should_auto_prompt(
    exit_failed: bool,
    exit_code: Option<i32>,
    user_stopped: bool,
    vk_log_tail: &str,
) -> bool {
    if user_stopped {
        return false;
    }
    if exit_failed || exit_code.is_some_and(|c| c != 0) {
        return true;
    }
    vk_log_tail.contains("VK_ERROR_DEVICE_LOST")
        || vk_log_tail.contains("GPU fault")
        || vk_log_tail.contains("Unhandled exception")
        || vk_log_tail.contains("unhandled exception")
}

/// Encodes arbitrary bytes into standard RFC 4648 base64 (`A-Z`, `a-z`, `0-9`, `+`, `/`, `=`).
#[allow(dead_code)] // Stage 3 Slint private-screenshot consumer
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Attaches an opt-in PNG screenshot strictly for private telemetry intake (`submit_report_http`),
/// enforcing the `1.2 MiB` raw byte ceiling so compressed JSON stays under the worker's `2 MiB` cap (#339).
#[allow(dead_code)] // Stage 3 Slint private-screenshot consumer
pub fn attach_private_screenshot(
    report: &mut TelemetryReport,
    png_bytes: &[u8],
) -> Result<(), String> {
    if png_bytes.is_empty() {
        return Err("Screenshot attachment is empty.".to_owned());
    }
    if png_bytes.len() > MAX_SCREENSHOT_RAW_BYTES {
        return Err(format!(
            "Screenshot exceeds the {:.1} MiB private intake limit ({} bytes).",
            MAX_SCREENSHOT_RAW_BYTES as f64 / (1024.0 * 1024.0),
            png_bytes.len()
        ));
    }
    report.screenshot_png_b64 = Some(encode_base64(png_bytes));
    Ok(())
}

/// Pure-Rust session report capture decoupled from Tauri (`AppHandle` / `State`) (#339).
///
/// Captures, redacts, and persists a local report, returning `Some(SessionReportReadyEvent)` for
/// finished sessions (`Failed`, `Exited`, or `Stopped`). Never uploads automatically.
pub fn capture_session_report_pure(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    user_stopped: bool,
    title: CaptureTitle<'_>,
) -> Option<SessionReportReadyEvent> {
    capture_session_report_in(
        snap,
        data_dir,
        &live_log_dir(),
        update_channel,
        user_stopped,
        title,
    )
}

/// Returns `true` when `runner.rs` exports `VKB_LIVE_LOG` (`vk.log`) for `eff` (`#516`, `#538`).
///
/// INVARIANT (#516, #538): Matches `runner.rs` (`cfg.diagnostic_log || launch_mode == "diagnostic"`),
/// comparing against canonical `"diagnostic"` from `config::normalize_launch_mode` (never `"diag"`).
pub(crate) fn vk_log_expected_for(eff: &EffectiveConfig) -> bool {
    eff.diagnostic_log || eff.launch_mode.eq_ignore_ascii_case("diagnostic")
}

pub(crate) fn capture_session_report_in(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    log_dir: &Path,
    update_channel: &str,
    user_stopped: bool,
    title: CaptureTitle<'_>,
) -> Option<SessionReportReadyEvent> {
    let (exit_failed, exit_code, base_reason) = match &snap.launch_status {
        LaunchStatus::Failed(msg) => (true, None, msg.clone()),
        LaunchStatus::Exited(code) if *code != 0 => {
            (false, Some(*code), format!("Process exited with code {code}."))
        }
        LaunchStatus::Exited(0) => (false, Some(0), "Exited cleanly.".to_owned()),
        LaunchStatus::Stopped => (false, None, "Stopped by user.".to_owned()),
        _ => return None,
    };

    // INVARIANT (#516, #538): `runner.rs` only sets `VKB_LIVE_LOG` (`vk.log`) when
    // `diagnostic_log || launch_mode == "diagnostic"`. In normal mode, ignore any stale `vk.log`
    // on disk and scan `snap.session_logs` (where `libvkback_unix.so` writes stderr summaries).
    let eff = EffectiveConfig::resolve(&snap.cfg, None);
    let vk_log_expected = vk_log_expected_for(&eff);
    let vk_tail = if vk_log_expected {
        read_tail_text(&log_dir.join("vk.log"), MAX_VK_LOG_BYTES)
    } else {
        None
    };
    let session_tail = (!snap.session_logs.is_empty()).then(|| snap.session_logs.join("\n"));
    let scan_tail = vk_tail.as_deref().or(session_tail.as_deref()).unwrap_or("");
    let auto_prompt = should_auto_prompt(exit_failed, exit_code, user_stopped, scan_tail);
    let kind = if auto_prompt { "crash" } else { "session" };
    let reason = if auto_prompt && !exit_failed && exit_code == Some(0) {
        if vk_tail.is_some() {
            "GPU fault or unhandled exception detected in vk.log.".to_owned()
        } else {
            "GPU fault or unhandled exception detected in session log.".to_owned()
        }
    } else {
        base_reason
    };

    let mut extras = collect_redaction_tokens(snap);
    if let Some(n) = title.name
        && !n.trim().is_empty()
    {
        extras.push(n.trim().to_owned());
    }
    if let Some(p) = title.root {
        extras.push(p.display().to_string());
    }
    if let Some(p) = title.exe {
        extras.push(p.display().to_string());
    }

    let report = build_report_from_snapshot_in(
        snap,
        log_dir,
        update_channel,
        kind,
        &reason,
        "",
        true,
        true,
        auto_prompt,
        &extras,
    );
    let report_id = report.local_id.clone();
    if let Err(err) = save_local_report(data_dir, &report) {
        eprintln!("[boxon-gui] could not persist local telemetry report: {err}");
    }
    Some(SessionReportReadyEvent {
        report_id,
        kind: kind.to_owned(),
        auto_prompt,
        reason: report.summary,
    })
}

/// Pure-Rust report draft builder decoupled from Tauri (`screenshot_png_b64` is always `None`) (#339).
#[allow(clippy::too_many_arguments)]
pub fn build_report_draft(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    kind: Option<&str>,
    summary: Option<&str>,
    user_notes: Option<&str>,
    include_vk_log: bool,
    include_session_log: bool,
    local_report_id: Option<&str>,
) -> Result<ReportDraftDto, String> {
    build_draft_sync(
        snap,
        data_dir,
        update_channel,
        kind,
        summary,
        user_notes,
        include_vk_log,
        include_session_log,
        local_report_id,
    )
}

/// Pure-Rust report submission decoupled from Tauri, optionally attaching an opt-in private
/// PNG screenshot (`screenshot_png: Option<&[u8]>`) strictly to the private intake upload (#339).
#[allow(dead_code, clippy::too_many_arguments)] // Stage 3 Slint report consumer
pub async fn submit_report_pure(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    kind: &str,
    summary: &str,
    user_notes: &str,
    include_vk_log: bool,
    include_session_log: bool,
    local_report_id: Option<&str>,
    screenshot_png: Option<&[u8]>,
) -> Result<SubmitReportResult, String> {
    let endpoint = validate_telemetry_endpoint(&snap.cfg.telemetry_endpoint)?;
    let mut report = finalize_report_sync(
        snap,
        data_dir,
        update_channel,
        kind,
        summary,
        user_notes,
        include_vk_log,
        include_session_log,
        local_report_id,
    )?;
    if let Some(png) = screenshot_png {
        attach_private_screenshot(&mut report, png)?;
    }
    submit_report_http(&endpoint, &report).await
}

/// Pure-Rust offline `.tar.gz` bundle exporter decoupled from Tauri (#339).
#[allow(clippy::too_many_arguments)]
pub fn export_report_bundle_pure(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    kind: &str,
    summary: &str,
    user_notes: &str,
    include_vk_log: bool,
    include_session_log: bool,
    local_report_id: Option<&str>,
    dest_dir: &Path,
) -> Result<ExportBundleResult, String> {
    if dest_dir.as_os_str().is_empty() {
        return Err("Choose a destination directory for the telemetry bundle.".to_owned());
    }
    let report = finalize_report_sync(
        snap,
        data_dir,
        update_channel,
        kind,
        summary,
        user_notes,
        include_vk_log,
        include_session_log,
        local_report_id,
    )?;
    let path = export_report_bundle(&report, dest_dir)?;
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    Ok(ExportBundleResult {
        path: path.display().to_string(),
        bytes,
    })
}

pub(crate) fn resolve_reports_base_dir(cfg: &GlobalConfig) -> PathBuf {
    if cfg.data_dir.trim().is_empty() {
        default_data_dir()
    } else {
        PathBuf::from(cfg.data_dir.trim())
    }
}

/// Validates an optional telemetry endpoint override, requiring `https://` when set (`#326`).
pub fn validate_telemetry_endpoint(raw: &str) -> Result<String, String> {
    let custom = raw.trim();
    if custom.is_empty() {
        return Ok(DEFAULT_TELEMETRY_ENDPOINT.to_owned());
    }
    if !custom.starts_with("https://") || custom.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("Telemetry endpoint override must be a valid https:// URL.".to_owned());
    }
    Ok(custom.to_owned())
}

pub fn resolve_endpoint(cfg: &GlobalConfig) -> String {
    validate_telemetry_endpoint(&cfg.telemetry_endpoint)
        .unwrap_or_else(|_| DEFAULT_TELEMETRY_ENDPOINT.to_owned())
}

pub(crate) fn reports_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("reports")
}

fn normalize_kind(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "crash" | "bug" | "perf" | "compat" | "session" => raw.trim().to_ascii_lowercase(),
        _ => "bug".to_owned(),
    }
}

fn insert_path_redaction_variants(set: &mut BTreeSet<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    set.insert(trimmed.to_owned());
    // INVARIANT (#443, Rule #1): Wine launch logs contain `Z:\...` backslash paths derived via
    // `to_wine_path`. Register both native and Wine backslash variants so title paths outside
    // `$HOME` never leak into telemetry logs or GitHub reports.
    if trimmed.starts_with('/') {
        let wine = format!("Z:{}", trimmed.replace('/', "\\"));
        set.insert(wine);
    } else if trimmed.contains('\\') {
        set.insert(trimmed.replace('\\', "/"));
    }
}

pub(crate) fn collect_redaction_tokens(snap: &CaptureSnapshot) -> Vec<String> {
    let mut set = BTreeSet::<String>::new();
    insert_path_redaction_variants(&mut set, &snap.cfg.library_root);
    insert_path_redaction_variants(&mut set, &snap.cfg.data_dir);
    // INVARIANT (#478, Rule #1): During deferred startup salvage (`AppCore::new_deferred`),
    // `snap.library.entries` is still empty. Scan immediate child folder names under
    // `cfg.library_root` so title folder names are redacted even before async discovery completes.
    if snap.library.entries.is_empty() && !snap.cfg.library_root.trim().is_empty() {
        let root = Path::new(snap.cfg.library_root.trim());
        if let Ok(rd) = std::fs::read_dir(root) {
            for ent in rd.flatten().take(256) {
                if let Ok(name) = ent.file_name().into_string()
                    && name.trim().len() >= 3
                {
                    set.insert(name.trim().to_owned());
                }
            }
        }
    }
    for entry in &snap.library.entries {
        if entry.display_name.trim().len() >= 3 {
            set.insert(entry.display_name.trim().to_owned());
        }
        insert_path_redaction_variants(&mut set, &entry.root_dir.display().to_string());
        if let Some(dir_name) = entry.root_dir.file_name().and_then(|s| s.to_str())
            && dir_name.trim().len() >= 3
        {
            set.insert(dir_name.trim().to_owned());
        }
        if let Some(ref exe) = entry.executable {
            insert_path_redaction_variants(&mut set, &exe.display().to_string());
            if let Some(fname) = exe.file_name().and_then(|s| s.to_str()) {
                set.insert(fname.to_owned());
            }
        }
        // INVARIANT (#358, O80): Redact discovered package artwork paths and filenames so local
        // title media paths never leak into telemetry reports or GitHub issue URLs.
        for img in [entry.cover_image.as_ref(), entry.splash_image.as_ref()]
            .into_iter()
            .flatten()
        {
            insert_path_redaction_variants(&mut set, &img.display().to_string());
            if let Some(fname) = img.file_name().and_then(|s| s.to_str())
                && fname.len() >= 4
            {
                set.insert(fname.to_owned());
            }
        }
    }
    set.into_iter().collect()
}

pub(crate) fn active_user_home() -> Option<String> {
    std::env::var("HOME")
        .ok()
        .or_else(|| std::env::var("USERPROFILE").ok())
        .filter(|s| !s.trim().is_empty())
}

pub(crate) fn active_user_name() -> Option<String> {
    std::env::var("USER")
        .ok()
        .or_else(|| std::env::var("USERNAME").ok())
        .filter(|s| !s.trim().is_empty())
}

/// Re-sanitizes a saved local report against the current snapshot's redaction tokens (e.g.
/// library title/folder tokens discovered after deferred startup crash salvage) (#478, Rule #1).
fn resanitize_loaded_report(
    report: &mut TelemetryReport,
    home: Option<&str>,
    user: Option<&str>,
    extras: &[String],
) {
    report.summary = truncate_chars(
        &sanitize_telemetry_text(&report.summary, home, user, extras),
        2000,
    );
    report.user_notes = truncate_chars(
        &sanitize_telemetry_text(&report.user_notes, home, user, extras),
        8000,
    );
    if let Some(ref s) = report.logs.session_log {
        report.logs.session_log = Some(sanitize_telemetry_text(s, home, user, extras));
    }
    if let Some(ref v) = report.logs.vk_log {
        report.logs.vk_log = Some(sanitize_telemetry_text(v, home, user, extras));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_draft_sync(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    kind_opt: Option<&str>,
    summary_opt: Option<&str>,
    user_notes_opt: Option<&str>,
    include_vk_log: bool,
    include_session_log: bool,
    local_report_id: Option<&str>,
) -> Result<ReportDraftDto, String> {
    let home = active_user_home();
    let user = active_user_name();
    let extras = collect_redaction_tokens(snap);
    let mut report = if let Some(id) = local_report_id.map(str::trim).filter(|s| !s.is_empty()) {
        let mut loaded = load_local_report(&reports_dir(data_dir), id)?;
        resanitize_loaded_report(&mut loaded, home.as_deref(), user.as_deref(), &extras);
        // INVARIANT (#474): startup-salvaged reports are built before the deferred hardware
        // probe; backfill their placeholder GPU block when the probe result is available.
        backfill_loaded_gpu(&mut loaded, snap);
        loaded
    } else {
        let default_kind = kind_opt
            .map(normalize_kind)
            .unwrap_or_else(|| match &snap.launch_status {
                LaunchStatus::Failed(_) => "crash".to_owned(),
                LaunchStatus::Exited(c) if *c != 0 => "crash".to_owned(),
                _ => "bug".to_owned(),
            });
        build_report_from_snapshot(
            snap,
            update_channel,
            &default_kind,
            "",
            "",
            include_vk_log,
            include_session_log,
            false,
            &extras,
        )
    };
    let loaded_from_local = local_report_id.map(str::trim).is_some_and(|s| !s.is_empty());
    // INVARIANT (#339, Rule #1): New drafts always start with `screenshot_png_b64 = None`.
    report.screenshot_png_b64 = None;
    // INVARIANT (#500): When drafting from a locally saved report (e.g. a startup-salvaged crash
    // with `kind = "crash"`), a fallback `"manual"` kind from untagged notes must not downgrade
    // the persisted `report.kind` to `"bug"`.
    if let Some(k) = kind_opt
        && !(loaded_from_local && k.trim().eq_ignore_ascii_case("manual"))
    {
        report.kind = normalize_kind(k);
    }
    if let Some(s) = summary_opt {
        let clean = sanitize_telemetry_text(s.trim(), home.as_deref(), user.as_deref(), &extras);
        if !clean.is_empty() {
            report.summary = truncate_chars(&clean, 2000);
        }
    }
    if let Some(n) = user_notes_opt {
        let clean = sanitize_telemetry_text(n.trim(), home.as_deref(), user.as_deref(), &extras);
        report.user_notes = truncate_chars(&clean, 8000);
    }
    if !include_vk_log {
        report.logs.vk_log = None;
    }
    if !include_session_log {
        report.logs.session_log = None;
    }
    let pretty_json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    let github_issue_url = build_github_issue_url(&report, None);
    let endpoint = resolve_endpoint(&snap.cfg);
    let local_reports = list_local_reports_in(&reports_dir(data_dir));
    Ok(ReportDraftDto {
        report,
        pretty_json,
        github_issue_url,
        endpoint,
        local_reports,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_report_sync(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
    kind: &str,
    summary: &str,
    user_notes: &str,
    include_vk_log: bool,
    include_session_log: bool,
    local_report_id: Option<&str>,
) -> Result<TelemetryReport, String> {
    let home = active_user_home();
    let user = active_user_name();
    let extras = collect_redaction_tokens(snap);
    let mut report = if let Some(id) = local_report_id.map(str::trim).filter(|s| !s.is_empty()) {
        let mut loaded = load_local_report(&reports_dir(data_dir), id)?;
        resanitize_loaded_report(&mut loaded, home.as_deref(), user.as_deref(), &extras);
        // INVARIANT (#474): startup-salvaged reports are built before the deferred hardware
        // probe; backfill their placeholder GPU block when the probe result is available.
        backfill_loaded_gpu(&mut loaded, snap);
        loaded
    } else {
        build_report_from_snapshot(
            snap,
            update_channel,
            &normalize_kind(kind),
            summary,
            user_notes,
            include_vk_log,
            include_session_log,
            false,
            &extras,
        )
    };
    let loaded_from_local = local_report_id.map(str::trim).is_some_and(|s| !s.is_empty());
    report.screenshot_png_b64 = None;
    // INVARIANT (#500): Preserve the persisted `kind` of a loaded local report (e.g. `"crash"`)
    // when the caller only inferred the default `"manual"` kind.
    if !(loaded_from_local && kind.trim().eq_ignore_ascii_case("manual")) {
        report.kind = normalize_kind(kind);
    }
    let clean_summary = sanitize_telemetry_text(summary.trim(), home.as_deref(), user.as_deref(), &extras);
    if !clean_summary.is_empty() {
        report.summary = truncate_chars(&clean_summary, 2000);
    }
    let clean_notes = sanitize_telemetry_text(user_notes.trim(), home.as_deref(), user.as_deref(), &extras);
    report.user_notes = truncate_chars(&clean_notes, 8000);
    if !include_vk_log {
        report.logs.vk_log = None;
    }
    if !include_session_log {
        report.logs.session_log = None;
    }
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn build_report_from_snapshot(
    snap: &CaptureSnapshot,
    update_channel: &str,
    kind: &str,
    summary_raw: &str,
    user_notes_raw: &str,
    include_vk_log: bool,
    include_session_log: bool,
    auto_prompted: bool,
    extras: &[String],
) -> TelemetryReport {
    build_report_from_snapshot_in(
        snap,
        &live_log_dir(),
        update_channel,
        kind,
        summary_raw,
        user_notes_raw,
        include_vk_log,
        include_session_log,
        auto_prompted,
        extras,
    )
}

/// Builds the report's GPU telemetry block from a hardware snapshot (`#474`).
///
/// `fallback_budget_mb` supplies `effective_budget_bytes` when the adapter did not report one
/// (the live session log's parsed VRAM budget); loaded reports pass their own metrics value.
fn gpu_telemetry_from_hw(
    hw: &HardwareReport,
    fallback_budget_mb: Option<u64>,
) -> GpuTelemetry {
    let active_gpu = selected_or_primary_gpu(hw);
    let gpu_name = active_gpu
        .map(|g| g.name.clone())
        .unwrap_or_else(|| hw.active_gpu_name());
    let (vendor, driver) = infer_gpu_vendor_driver(&gpu_name);
    let rebar = active_gpu.and_then(|g| {
        if g.detail.contains("Resizable BAR is off") {
            Some(false)
        } else if g.usable {
            Some(true)
        } else {
            None
        }
    });
    let device_type = active_gpu
        .map(|g| g.kind.trim().to_ascii_lowercase())
        .filter(|k| !k.is_empty());
    let is_uma = device_type.as_deref().map(|k| k == "integrated");
    let local_heap_bytes = active_gpu.and_then(|g| g.local_heap_bytes);
    let effective_budget_bytes = active_gpu
        .and_then(|g| g.effective_budget_bytes)
        .or_else(|| fallback_budget_mb.map(|mb| mb << 20));
    GpuTelemetry {
        name: gpu_name,
        vendor,
        driver,
        vram_mb: active_gpu.and_then(|g| g.vram_mb),
        rebar,
        vrs: active_gpu.and_then(|g| g.vrs),
        hdr10: hw.hdr10,
        device_type,
        is_uma,
        local_heap_bytes,
        effective_budget_bytes,
    }
}

/// Backfills a startup-salvaged report's placeholder GPU block once the deferred hardware probe
/// has produced an adapter (`#474`: salvage runs before `refresh_hardware` so the window opens
/// immediately, which used to leave `gpu: No graphics card detected` in launcher crash reports).
/// Only touches the placeholder, never a deliberately recorded adapter.
fn backfill_loaded_gpu(report: &mut TelemetryReport, snap: &CaptureSnapshot) {
    let placeholder =
        report.gpu.name.trim().is_empty() || report.gpu.name == "No graphics card detected";
    if !placeholder || snap.hw.gpus.is_empty() {
        return;
    }
    report.gpu = gpu_telemetry_from_hw(&snap.hw, report.metrics.vram_budget_mb);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_report_from_snapshot_in(
    snap: &CaptureSnapshot,
    log_dir: &Path,
    update_channel: &str,
    kind: &str,
    summary_raw: &str,
    user_notes_raw: &str,
    include_vk_log: bool,
    include_session_log: bool,
    auto_prompted: bool,
    extras: &[String],
) -> TelemetryReport {
    let home = active_user_home();
    let user = active_user_name();
    let eff = EffectiveConfig::resolve(&snap.cfg, None);
    let vk_log_expected = vk_log_expected_for(&eff);
    // INVARIANT (#516, #538): Only read `vk.log` when `VKB_LIVE_LOG` was enabled for this session
    // (`diagnostic_log || launch_mode == "diagnostic"`), and only read `portwatch-frametimes.csv`
    // in PortWatch launch modes. When `vk.log` is absent or not expected, fall back to
    // `snap.session_logs` so normal-mode reports still populate `metrics` without
    // cross-contaminating from stale diagnostic/PortWatch artifacts.
    let vk_raw = if vk_log_expected {
        read_tail_text(&log_dir.join("vk.log"), MAX_VK_LOG_BYTES)
    } else {
        None
    };
    let csv_raw = if crate::overlay_worker::is_portwatch_launch_mode(&eff.launch_mode) {
        read_tail_text(&log_dir.join("portwatch-frametimes.csv"), MAX_VK_LOG_BYTES)
    } else {
        None
    };
    let session_joined = (!snap.session_logs.is_empty()).then(|| snap.session_logs.join("\n"));
    let metrics_src = vk_raw.as_deref().or(session_joined.as_deref());
    let mut metrics = metrics_src
        .map(|v| parse_vk_log_metrics(v, csv_raw.as_deref()))
        .unwrap_or_default();
    if let Some(err) = metrics.last_error.as_mut() {
        *err = sanitize_telemetry_text(err, home.as_deref(), user.as_deref(), extras);
    }

    let vk_log = if include_vk_log {
        vk_raw.as_deref().map(|t| {
            truncate_tail_bytes(
                &sanitize_telemetry_text(t, home.as_deref(), user.as_deref(), extras),
                MAX_VK_LOG_BYTES,
            )
        })
    } else {
        None
    };

    let session_log = if include_session_log {
        session_joined.as_deref().map(|joined| {
            truncate_tail_bytes(
                &sanitize_telemetry_text(joined, home.as_deref(), user.as_deref(), extras),
                MAX_SESSION_LOG_BYTES,
            )
        })
    } else {
        None
    };
    let gpu = gpu_telemetry_from_hw(&snap.hw, metrics.vram_budget_mb);

    let controller_backend = match snap.cfg.controller.input_backend {
        boxon_core::controller::BackendRequest::Auto => {
            if cfg!(target_os = "linux") {
                "sdl3-native".to_owned()
            } else if cfg!(target_os = "windows") {
                "xinput-hid".to_owned()
            } else {
                "native".to_owned()
            }
        }
        boxon_core::controller::BackendRequest::Unixlib => "sdl3-native".to_owned(),
        boxon_core::controller::BackendRequest::Hid => "hid".to_owned(),
        boxon_core::controller::BackendRequest::Native => "native".to_owned(),
    };
    let connected_controllers: Vec<String> = snap
        .connected_controllers
        .iter()
        .map(|c| sanitize_telemetry_text(c.trim(), home.as_deref(), user.as_deref(), extras))
        .filter(|c| !c.is_empty())
        .collect();
    let keyboard_layout = {
        let raw = snap.cfg.key_layout.trim();
        if raw.is_empty() {
            "auto".to_owned()
        } else {
            raw.to_ascii_lowercase()
        }
    };
    let input = Some(InputTelemetry {
        controller_backend,
        connected_controllers,
        prompt_style: snap.cfg.controller.prompt_style.as_str().to_owned(),
        keyboard_layout,
        custom_key_bindings: snap.cfg.key_bindings.len(),
    });

    let preflight_warnings: Vec<String> = snap
        .hw
        .checks
        .iter()
        .filter(|c| !c.ok)
        .map(|c| {
            let msg = format!("{}: {}", c.id, c.why);
            truncate_chars(
                &sanitize_telemetry_text(&msg, home.as_deref(), user.as_deref(), extras),
                300,
            )
        })
        .collect();

    let (exit_kind, exit_code) = match &snap.launch_status {
        LaunchStatus::Idle => ("Idle".to_owned(), None),
        LaunchStatus::Warming => ("Warming".to_owned(), None),
        LaunchStatus::Running => ("Running".to_owned(), None),
        LaunchStatus::Stopped => ("Stopped".to_owned(), None),
        LaunchStatus::Exited(c) => ("Exited".to_owned(), Some(*c)),
        LaunchStatus::Failed(_) => ("Failed".to_owned(), None),
    };

    let clean_summary = if summary_raw.trim().is_empty() {
        default_summary(kind, &exit_kind, exit_code, &metrics)
    } else {
        sanitize_telemetry_text(summary_raw.trim(), home.as_deref(), user.as_deref(), extras)
    };
    let clean_notes = sanitize_telemetry_text(user_notes_raw.trim(), home.as_deref(), user.as_deref(), extras);

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let created_at = format_iso_utc(now_secs);
    let local_id = format!("{}-{:04x}", now_secs, std::process::id() & 0xffff);

    TelemetryReport {
        schema_version: 1,
        local_id,
        kind: normalize_kind(kind),
        app_version: env!("CARGO_PKG_VERSION").to_owned(),
        created_at,
        summary: truncate_chars(&clean_summary, 2000),
        user_notes: truncate_chars(&clean_notes, 8000),
        system: collect_system_info_with_channel(update_channel),
        gpu,
        input,
        settings: SettingsTelemetry {
            console_profile: eff.console_profile,
            profile_mode: snap
                .cfg
                .locked_profile()
                .unwrap_or("custom")
                .to_owned(),
            output_resolution: eff.output_resolution,
            render_scale: eff.render_scale,
            fps_limit: eff.fps_limit,
            fps_title_native: eff.fps_title_native,
            present_mode: snap.cfg.present_mode.clone(),
            rt_enabled: eff.rt_enabled,
            vrs_mode: eff.vrs_mode,
            hdr_mode: eff.hdr_mode,
            launch_mode: eff.launch_mode,
            diagnostic_log: eff.diagnostic_log,
        },
        metrics,
        session: SessionInfoTelemetry {
            exit_kind,
            exit_code,
            auto_prompted,
            preflight_warnings,
        },
        logs: LogsTelemetry {
            vk_log,
            session_log,
        },
        screenshot_png_b64: None,
    }
}

fn default_summary(kind: &str, exit_kind: &str, exit_code: Option<i32>, m: &SessionMetrics) -> String {
    if let Some(ref err) = m.last_error {
        return format!("[{kind}] {err}");
    }
    match exit_code {
        Some(c) => format!("[{kind}] Session {exit_kind} (code {c})"),
        None => format!("[{kind}] Boxon {exit_kind} report"),
    }
}

fn selected_or_primary_gpu(hw: &HardwareReport) -> Option<&crate::gpu::DetectedGpu> {
    if let Some(ref sel) = hw.selected_gpu
        && let Some(found) = hw.gpus.iter().find(|g| g.selector == *sel || g.name == *sel)
    {
        return Some(found);
    }
    hw.gpus.iter().find(|g| g.usable).or_else(|| hw.gpus.first())
}

fn infer_gpu_vendor_driver(name: &str) -> (Option<String>, Option<String>) {
    let low = name.to_ascii_lowercase();
    let vendor = if low.contains("amd") || low.contains("radeon") || low.contains("radv") {
        Some("amd".to_owned())
    } else if low.contains("nvidia") || low.contains("geforce") || low.contains("rtx") || low.contains("gtx") {
        Some("nvidia".to_owned())
    } else if low.contains("intel") || low.contains("arc") || low.contains("iris") {
        Some("intel".to_owned())
    } else {
        None
    };
    let driver = if low.contains("radv") {
        Some("radv".to_owned())
    } else if low.contains("amdvlk") {
        Some("amdvlk".to_owned())
    } else if low.contains("anv") {
        Some("anv".to_owned())
    } else if low.contains("nvk") {
        Some("nvk".to_owned())
    } else {
        None
    };
    (vendor, driver)
}

/// Strips ANSI CSI escape sequences (`ESC [ <params> <intermediates> <final>`) from `text`.
///
/// Preserves all plain ASCII and multi-byte UTF-8 text verbatim, and safely drops truncated or
/// malformed CSI prefixes at end-of-string without panicking.
// INVARIANT (#528): Non-TTY tracing output in `boxon-core::logging` never emits ANSI escapes,
// `sanitize_telemetry_text` strips ANSI CSI sequences, and `LaunchStatus::Failed` non-zero exit
// details prefer the tail fatal/`ERROR` line rather than line 1 of `stderr`.
pub fn strip_ansi_escapes(text: &str) -> String {
    if !text.as_bytes().contains(&0x1b) {
        return text.to_owned();
    }
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut seg_start = 0;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            out.push_str(&text[seg_start..i]);
            i += 2;
            // Parameter bytes: 0x30..=0x3f (0-9:;<=>?)
            while i < bytes.len() && (0x30..=0x3f).contains(&bytes[i]) {
                i += 1;
            }
            // Intermediate bytes: 0x20..=0x2f
            while i < bytes.len() && (0x20..=0x2f).contains(&bytes[i]) {
                i += 1;
            }
            // Final byte: 0x40..=0x7e (@-~)
            if i < bytes.len() && (0x40..=0x7e).contains(&bytes[i]) {
                i += 1;
            }
            seg_start = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&text[seg_start..]);
    out
}

/// Redacts home paths, usernames, explicit title/library strings, and non-Boxon `.exe` filenames,
/// and strips ANSI CSI escape sequences (`#528`).
// INVARIANT (#318): Every telemetry string, metric error, and log excerpt MUST pass through
// `sanitize_telemetry_text` before persisting locally, previewing, uploading, or exporting.
pub fn sanitize_telemetry_text(
    text: &str,
    home_dir: Option<&str>,
    user_name: Option<&str>,
    extra_redactions: &[String],
) -> String {
    let mut out = strip_ansi_escapes(text);

    // Redact longest explicit title/path tokens first so nested paths don't partially leak.
    let mut sorted_extras: Vec<&str> = extra_redactions
        .iter()
        .map(|s| s.trim())
        .filter(|s| s.len() >= 3)
        .collect();
    sorted_extras.sort_by_key(|s| std::cmp::Reverse(s.len()));
    sorted_extras.dedup();
    for tok in sorted_extras {
        let replacement = if tok.contains('/') || tok.contains('\\') {
            if tok.to_ascii_lowercase().ends_with(".exe") {
                "<title-exe>"
            } else {
                "<title-dir>"
            }
        } else {
            "<title>"
        };
        out = replace_ascii_case_insensitive(&out, tok, replacement);
    }

    if let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let clean_home = home.trim_end_matches(['/', '\\']);
        if !clean_home.is_empty() {
            out = replace_ascii_case_insensitive(&out, clean_home, "~");
        }
    }

    out = redact_home_prefix_patterns(&out);

    if let Some(user) = user_name.map(str::trim).filter(|s| s.len() >= 4) {
        let low = user.to_ascii_lowercase();
        let safe_words = [
            "root", "user", "admin", "guest", "boxon", "wine", "proton", "steam", "linux",
            "windows", "vulkan",
        ];
        if !safe_words.contains(&low.as_str()) {
            out = replace_whole_word_ascii_case_insensitive(&out, user, "<user>");
        }
    }

    redact_non_boxon_exes(&out)
}

fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return haystack.to_owned();
    }
    let h_low = haystack.to_ascii_lowercase();
    let n_low = needle.to_ascii_lowercase();
    if h_low.len() != haystack.len() {
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut i = 0;
    while let Some(pos) = h_low[i..].find(&n_low) {
        out.push_str(&haystack[i..i + pos]);
        out.push_str(replacement);
        i += pos + n_low.len();
    }
    out.push_str(&haystack[i..]);
    out
}

fn replace_whole_word_ascii_case_insensitive(
    text: &str,
    word: &str,
    replacement: &str,
) -> String {
    if word.is_empty() {
        return text.to_owned();
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    let bytes = text.as_bytes();
    let t_low = text.to_ascii_lowercase();
    let w_low = word.to_ascii_lowercase();
    let wlen = w_low.len();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while let Some(pos) = t_low[i..].find(&w_low) {
        let start = i + pos;
        let end = start + wlen;
        let left_ok = start == 0 || !is_word(bytes[start - 1]);
        let right_ok = end >= bytes.len() || !is_word(bytes[end]);
        out.push_str(&text[i..start]);
        if left_ok && right_ok {
            out.push_str(replacement);
        } else {
            out.push_str(&text[start..end]);
        }
        i = end;
    }
    out.push_str(&text[i..]);
    out
}

fn redact_home_prefix_patterns(text: &str) -> String {
    let mut s = text.to_owned();
    for prefix in ["/home/", "/Users/"] {
        s = replace_segment_after_prefix(&s, prefix, '~', false);
    }
    s = redact_windows_user_dirs(&s);
    s
}

fn replace_segment_after_prefix(text: &str, prefix: &str, repl: char, backslash: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while let Some(pos) = text[i..].find(prefix) {
        let start = i + pos;
        let seg_start = start + prefix.len();
        let bytes = text.as_bytes();
        let mut seg_end = seg_start;
        while seg_end < bytes.len() {
            let b = bytes[seg_end];
            if b == b'/' || b == b'\\' || b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'<' | b'>') {
                break;
            }
            seg_end += 1;
        }
        if seg_end > seg_start {
            out.push_str(&text[i..start]);
            out.push(repl);
            let _ = backslash;
            i = seg_end;
        } else {
            out.push_str(&text[i..seg_start]);
            i = seg_start;
        }
    }
    out.push_str(&text[i..]);
    out
}

fn redact_windows_user_dirs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 9 < bytes.len()
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
        {
            let rest = &text[i + 3..];
            let matched = ["Users\\", "Users/", "users\\", "users/", "home\\", "home/"]
                .iter()
                .find(|p| rest.starts_with(**p));
            if let Some(p) = matched {
                let seg_start = i + 3 + p.len();
                let mut seg_end = seg_start;
                while seg_end < bytes.len() {
                    let b = bytes[seg_end];
                    if b == b'/' || b == b'\\' || b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'<' | b'>') {
                        break;
                    }
                    seg_end += 1;
                }
                if seg_end > seg_start {
                    out.push('~');
                    i = seg_end;
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_non_boxon_exes(text: &str) -> String {
    const ALLOWED_SYSTEM_EXES: &[&str] = &[
        "wineserver.exe",
        "winedevice.exe",
        "wineboot.exe",
        "explorer.exe",
        "services.exe",
        "rpcss.exe",
        "plugplay.exe",
        "svchost.exe",
        "conhost.exe",
        "cmd.exe",
        "rundll32.exe",
    ];
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let is_exe_char = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.');
    while i < bytes.len() {
        if bytes.len() - i >= 4 && bytes[i..i + 4].eq_ignore_ascii_case(b".exe") {
            let after_end = i + 4;
            let right_boundary = after_end >= bytes.len() || !is_exe_char(bytes[after_end]);
            let mut tok_start = i;
            while tok_start > 0 && is_exe_char(bytes[tok_start - 1]) {
                tok_start -= 1;
            }
            if right_boundary && tok_start < i {
                let tok = &text[tok_start..after_end];
                let low = tok.to_ascii_lowercase();
                if !low.starts_with("boxon") && !ALLOWED_SYSTEM_EXES.contains(&low.as_str()) {
                    // Remove the unredacted prefix already pushed since the last emit checkpoint.
                    let already = tok.len() - 4;
                    if out.len() >= already {
                        let new_len = out.len() - already;
                        out.truncate(new_len);
                        out.push_str("<title.exe>");
                        i = after_end;
                        continue;
                    }
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extracts session GPU, memory, and FPS/fault metrics from `vk.log` (or `session_log`
/// fallback when `VKB_LIVE_LOG` is unset, #516) and optional frame CSV.
pub fn parse_vk_log_metrics(vk_log: &str, frametimes_csv: Option<&str>) -> SessionMetrics {
    let mut m = SessionMetrics::default();
    let mut last_fps: Option<f64> = None;
    let mut fps_samples: Vec<f64> = Vec::new();

    for line in vk_log.lines() {
        if let Some(idx) = line.find("vkback live: renderer up on ") {
            let rest = &line[idx + "vkback live: renderer up on ".len()..];
            let clean = rest
                .split(" (events from")
                .next()
                .unwrap_or(rest)
                .trim();
            if !clean.is_empty() {
                m.renderer = Some(clean.to_owned());
            }
        }
        if let Some(after) = line.split("vkback streaming budget:").nth(1) {
            for part in after.split([';', ',']) {
                if let Some(tier) = part.trim().strip_prefix("tier ") {
                    m.streaming_tier = Some(tier.trim().to_owned());
                }
            }
        }
        if let Some(idx) = line.find("vkback live: ")
            && line[idx..].contains(" fps,")
        {
            let after = &line[idx + "vkback live: ".len()..];
            if let Some(fps_str) = after.split(" fps,").next()
                && let Ok(fps) = fps_str.trim().parse::<f64>()
                && fps.is_finite()
                && fps > 0.0
            {
                last_fps = Some(fps);
                fps_samples.push(fps);
            }
            if let Some(d) = extract_u64_after(line, "dropped ") {
                m.dropped_lists = Some(d);
            }
            if let Some(u) = extract_u64_after(line, "targets unresolved ") {
                m.unresolved_targets = Some(u);
            }
            if let Some(p) = extract_u64_after(line, "presents ") {
                m.frames = Some(p);
            }
        } else if let Some(idx) = line.find("boxon_gpu::host:")
            && line[idx..].contains(" fps,")
        {
            let after = &line[idx + "boxon_gpu::host:".len()..];
            if let Some(fps_str) = after.split(" fps,").next()
                && let Ok(fps) = fps_str.trim().parse::<f64>()
                && fps.is_finite()
                && fps > 0.0
            {
                last_fps = Some(fps);
                fps_samples.push(fps);
            }
        }
        if line.contains("faults=")
            && let Some(f) = extract_u64_after(line, "faults=")
        {
            m.faults = Some(f);
        }
        if line.contains("shaders translated in this run")
            && let Some(idx) = line.find(" shaders translated in this run")
            && let Some(num_str) = line[..idx].split_whitespace().last()
            && let Ok(n) = num_str.parse::<u64>()
        {
            m.translated_shaders = Some(n);
        }
        if let Some(idx) = line.find("VRAM ") {
            let rest = &line[idx + 5..];
            if let Some((used_s, tail)) = rest.split_once('/')
                && let Some(budget_s) = tail.split_whitespace().next()
                && let (Ok(u), Ok(b)) = (used_s.trim().parse::<u64>(), budget_s.trim().parse::<u64>())
            {
                m.vram_used_mb = Some(u);
                m.vram_budget_mb = Some(b);
            }
        }
        if let Some(idx) = line.find("GTT ") {
            let rest = &line[idx + 4..];
            if let Some((used_s, _)) = rest.split_once('/')
                && let Ok(u) = used_s.trim().parse::<u64>()
            {
                m.gtt_used_mb = Some(u);
            }
        }
        if let Some(idx) = line.find("footprint: rss ") {
            let rest = &line[idx + 15..];
            if let Some(val_s) = rest.split_whitespace().next()
                && let Ok(v) = val_s.parse::<f64>()
            {
                m.host_rss_mb = Some(v);
            }
        }
        if line.contains("ERROR") || line.contains("device lost") || line.contains("DeviceLost") {
            m.last_error = Some(strip_ansi_escapes(line.trim()));
        }
    }

    if let Some(csv) = frametimes_csv {
        let mut dts: Vec<f64> = csv
            .lines()
            .filter_map(|l| {
                let (_, ms_s) = l.split_once(',')?;
                let ms: f64 = ms_s.trim().parse().ok()?;
                (ms.is_finite() && ms > 0.0).then_some(ms)
            })
            .collect();
        if !dts.is_empty() {
            m.frames = Some(dts.len() as u64);
            let mean_ms = dts.iter().sum::<f64>() / dts.len() as f64;
            m.fps_mean = Some((1000.0 / mean_ms * 10.0).round() / 10.0);
            dts.sort_by(f64::total_cmp);
            let pct = |p: f64| -> f64 {
                let idx = ((dts.len() - 1) as f64 * p).round() as usize;
                dts[idx]
            };
            let p50_ms = pct(0.50);
            let p95_ms = pct(0.95);
            let p99_ms = pct(0.99);
            let tail_count = (dts.len() / 100).max(1);
            let tail_mean_ms =
                dts[dts.len() - tail_count..].iter().sum::<f64>() / tail_count as f64;
            m.fps_p50 = Some((1000.0 / p50_ms * 10.0).round() / 10.0);
            m.fps_p95 = Some((1000.0 / p95_ms * 10.0).round() / 10.0);
            m.fps_p99 = Some((1000.0 / p99_ms * 10.0).round() / 10.0);
            m.fps_1pct_low = Some((1000.0 / tail_mean_ms * 10.0).round() / 10.0);
        }
    }
    if m.fps_mean.is_none() && !fps_samples.is_empty() {
        let mean = fps_samples.iter().sum::<f64>() / fps_samples.len() as f64;
        m.fps_mean = Some((mean * 10.0).round() / 10.0);
    }
    if m.fps_p50.is_none() {
        m.fps_p50 = last_fps;
    }
    m
}

fn extract_u64_after(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)?;
    let tail = &line[idx + key.len()..];
    tail.split(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?
        .parse()
        .ok()
}

/// Probes host OS, distro, CPU model/threads/SSE4a, and system RAM without unsafe blocks.
#[allow(dead_code)] // Preserved public helper
pub fn collect_system_info() -> SystemTelemetry {
    collect_system_info_with_channel("stable")
}

/// Probes host system telemetry tagged with the active `update_channel` (`"stable"` | `"beta"`) (#339).
pub fn collect_system_info_with_channel(update_channel: &str) -> SystemTelemetry {
    SystemTelemetry {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        distro: read_distro_name(),
        cpu_model: read_cpu_model(),
        cpu_threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        has_sse4a: detect_sse4a(),
        ram_mb: read_ram_mb(),
        update_channel: normalize_update_channel(update_channel),
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_sse4a() -> bool {
    use std::arch::x86_64::__cpuid;
    __cpuid(0x8000_0000).eax >= 0x8000_0001 && (__cpuid(0x8000_0001).ecx & (1 << 6)) != 0
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_sse4a() -> bool {
    false
}

#[cfg(target_os = "linux")]
fn read_distro_name() -> Option<String> {
    let raw = std::fs::read_to_string("/etc/os-release").ok()?;
    for line in raw.lines() {
        if let Some(val) = line.strip_prefix("PRETTY_NAME=") {
            return Some(val.trim_matches('"').trim().to_owned());
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn read_distro_name() -> Option<String> {
    Some(std::env::consts::OS.to_owned())
}

fn read_cpu_model() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
            let bytes: Vec<u8> = (0x8000_0002..=0x8000_0004)
                .flat_map(|leaf| {
                    let r = __cpuid(leaf);
                    [r.eax, r.ebx, r.ecx, r.edx]
                })
                .flat_map(u32::to_le_bytes)
                .collect();
            let trimmed = String::from_utf8_lossy(&bytes)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
    }
    #[cfg(target_os = "linux")]
    if let Ok(raw) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in raw.lines() {
            if let Some((_, val)) = line.split_once(':')
                && line.starts_with("model name")
            {
                return val.trim().to_owned();
            }
        }
    }
    "Unknown CPU".to_owned()
}

#[cfg(target_os = "linux")]
fn read_ram_mb() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn read_ram_mb() -> Option<u64> {
    None
}

pub fn save_local_report(data_dir: &Path, report: &TelemetryReport) -> Result<PathBuf, String> {
    let dir = reports_dir(data_dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("report-{}.json", report.local_id));
    let tmp = dir.join(format!(".report-{}.{}.tmp", report.local_id, std::process::id()));
    let body = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    prune_old_reports(&dir, MAX_LOCAL_REPORTS);
    Ok(path)
}

fn prune_old_reports(dir: &Path, keep: usize) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("report-") && n.ends_with(".json"))
        })
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort();
    for old in &files[..files.len() - keep] {
        let _ = std::fs::remove_file(old);
    }
}

pub fn list_local_reports_in(dir: &Path) -> Vec<LocalReportSummary> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.starts_with("report-") && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    files.reverse();
    files
        .into_iter()
        .take(MAX_LOCAL_REPORTS)
        .filter_map(|p| {
            let raw = std::fs::read_to_string(p).ok()?;
            let r: TelemetryReport = serde_json::from_str(&raw).ok()?;
            Some(LocalReportSummary {
                local_id: r.local_id,
                created_at: r.created_at,
                kind: r.kind,
                exit_kind: r.session.exit_kind,
                summary: r.summary,
            })
        })
        .collect()
}

pub fn load_local_report(dir: &Path, local_id: &str) -> Result<TelemetryReport, String> {
    if !local_id
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Invalid report identifier.".to_owned());
    }
    let path = dir.join(format!("report-{local_id}.json"));
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("Could not read saved report {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("Malformed saved report JSON: {e}"))
}

/// Exports `report` and its redacted log excerpts into a portable `.tar.gz` bundle in `dest_dir`.
pub fn export_report_bundle(report: &TelemetryReport, dest_dir: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;
    let stamp = report
        .created_at
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect::<String>();
    let short_id: String = report
        .local_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect();
    let filename = format!("boxon-report-{stamp}-{short_id}.tar.gz");
    let final_path = dest_dir.join(&filename);
    let tmp_path = dest_dir.join(format!(".{filename}.{}.tmp", std::process::id()));

    let result = (|| -> Result<(), String> {
        let file = std::fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
        let enc = GzEncoder::new(file, Compression::default());
        let mut tar = tar::Builder::new(enc);
        // INVARIANT (#339, Rule #1): Offline/public bundles never include private screenshots.
        let mut clean_report = report.clone();
        clean_report.screenshot_png_b64 = None;
        let json_bytes = serde_json::to_vec_pretty(&clean_report).map_err(|e| e.to_string())?;
        append_tar_bytes(&mut tar, "report.json", &json_bytes)?;
        if let Some(ref vk) = report.logs.vk_log {
            append_tar_bytes(&mut tar, "vk.log", vk.as_bytes())?;
        }
        if let Some(ref sess) = report.logs.session_log {
            append_tar_bytes(&mut tar, "session.log", sess.as_bytes())?;
        }
        let enc = tar.into_inner().map_err(|e| e.to_string())?;
        enc.finish().map_err(|e| e.to_string())?;
        Ok(())
    })();

    if let Err(err) = result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, &final_path).map_err(|e| e.to_string())?;
    Ok(final_path)
}

fn append_tar_bytes<W: std::io::Write>(
    tar: &mut tar::Builder<W>,
    name: &str,
    data: &[u8],
) -> Result<(), String> {
    let mut header = tar::Header::new_gnu();
    header.set_size(data.len() as u64);
    header.set_mode(0o644);
    header.set_cksum();
    tar.append_data(&mut header, name, data)
        .map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct WorkerIngestOk {
    id: String,
    created_at: String,
}

#[derive(Deserialize)]
struct WorkerIngestErr {
    error: Option<String>,
}

/// Gzip-compresses `report` and submits it to `endpoint` with the Boxon User-Agent header.
pub async fn submit_report_http(
    endpoint: &str,
    report: &TelemetryReport,
) -> Result<SubmitReportResult, String> {
    let raw_json = serde_json::to_vec(report).map_err(|e| e.to_string())?;
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw_json).map_err(|e| e.to_string())?;
    let gz_body = enc.finish().map_err(|e| e.to_string())?;

    let ver = env!("CARGO_PKG_VERSION");
    let client = reqwest::Client::builder()
        .user_agent(format!("Boxon-Launcher/{ver}"))
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("Could not initialize HTTP client: {e}"))?;

    let resp = client
        .post(endpoint)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header(reqwest::header::CONTENT_ENCODING, "gzip")
        .header("X-Boxon-Client", format!("boxon-gui/{ver}"))
        .body(gz_body)
        .send()
        .await
        .map_err(|e| format!("Upload failed (you can still export a .tar.gz bundle): {e}"))?;

    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if status.is_success() {
        let parsed: WorkerIngestOk = serde_json::from_str(&text)
            .map_err(|e| format!("Unexpected server response ({status}): {e}"))?;
        let github_issue_url = build_github_issue_url(report, Some(&parsed.id));
        return Ok(SubmitReportResult {
            ok: true,
            report_id: parsed.id,
            created_at: parsed.created_at,
            github_issue_url,
            endpoint: endpoint.to_owned(),
        });
    }

    let detail = serde_json::from_str::<WorkerIngestErr>(&text)
        .ok()
        .and_then(|e| e.error)
        .unwrap_or(text);
    if status.as_u16() == 429 {
        Err(format!(
            "Rate limit reached on telemetry endpoint (max 10/hour): {detail}. Please export a .tar.gz bundle instead."
        ))
    } else if status.as_u16() == 413 {
        Err("Report payload exceeded the 2 MiB server limit; uncheck vk.log or export a .tar.gz bundle.".to_owned())
    } else {
        Err(format!("Server returned HTTP {status}: {detail}"))
    }
}

/// Formats a public/offline Markdown summary for `report`.
///
/// INVARIANT (#339, Rule #1): MUST NEVER include `screenshot_png_b64` or image data — screenshots
/// are strictly limited to the private intake upload (`submit_report_http`).
pub fn build_markdown_summary(report: &TelemetryReport, report_id: Option<&str>) -> String {
    let id_line = report_id
        .map(|id| format!("- **Telemetry Report ID:** `{id}`\n"))
        .unwrap_or_default();
    let fps_line = match (report.metrics.fps_p50, report.metrics.fps_1pct_low) {
        (Some(p50), Some(low)) => format!("- **FPS (p50 / 1% low):** {p50:.1} / {low:.1}\n"),
        (Some(p50), None) => format!("- **FPS (p50):** {p50:.1}\n"),
        _ => String::new(),
    };
    let gpu_extra = match (
        report.gpu.device_type.as_deref(),
        report.gpu.is_uma,
        report.gpu.effective_budget_bytes,
    ) {
        (Some(dt), Some(true), Some(eff)) => {
            format!(" [{dt}, UMA, effective budget {} MB]", eff >> 20)
        }
        (Some(dt), Some(true), None) => format!(" [{dt}, UMA]"),
        (Some(dt), _, _) => format!(" [{dt}]"),
        _ => String::new(),
    };
    let input_line = report
        .input
        .as_ref()
        .map(|inp| {
            let pads = if inp.connected_controllers.is_empty() {
                "none".to_owned()
            } else {
                inp.connected_controllers.join(", ")
            };
            format!(
                "- **Input:** backend={} | controllers={} | prompts={} | keyboard={} ({} custom)\n",
                inp.controller_backend,
                pads,
                inp.prompt_style,
                inp.keyboard_layout,
                inp.custom_key_bindings,
            )
        })
        .unwrap_or_default();
    let warnings_line = if report.session.preflight_warnings.is_empty() {
        String::new()
    } else {
        format!(
            "- **Preflight Warnings:** {}\n",
            report.session.preflight_warnings.join(" ; ")
        )
    };
    let notes = if report.user_notes.trim().is_empty() {
        "(describe what happened)".to_owned()
    } else {
        report.user_notes.clone()
    };
    format!(
        "### Environment\n\
         {id_line}- **Boxon:** v{} ({})\n\
         - **OS / Arch:** {} ({}) / {}\n\
         - **CPU:** {} ({} threads, SSE4a: {})\n\
         - **GPU:** {} ({} MB VRAM){gpu_extra}\n\
         {input_line}\
         - **Profile:** {} | {} @ {:.2}x | RT={}\n\
         - **Session:** {} ({:?})\n\
         {fps_line}{warnings_line}\n\
         ### Summary / Notes\n\
         {}\n",
        report.app_version,
        report.system.update_channel,
        report.system.os,
        report.system.distro.as_deref().unwrap_or("unknown"),
        report.system.arch,
        report.system.cpu_model,
        report.system.cpu_threads,
        report.system.has_sse4a,
        report.gpu.name,
        report.gpu.vram_mb.unwrap_or(0),
        report.settings.console_profile,
        report.settings.output_resolution,
        report.settings.render_scale,
        report.settings.rt_enabled,
        report.session.exit_kind,
        report.session.exit_code,
        notes,
    )
}

/// Builds a pre-filled GitHub issue URL for `report`.
///
/// INVARIANT (#339, Rule #1): Never includes `screenshot_png_b64` or raw image data.
pub fn build_github_issue_url(report: &TelemetryReport, report_id: Option<&str>) -> String {
    let title = format!(
        "[{} v{}] {}",
        report.kind,
        report.app_version,
        truncate_chars(&report.summary, 80)
    );
    let body = build_markdown_summary(report, report_id);
    let url = reqwest::Url::parse_with_params(
        "https://github.com/CaullenOmdahl/Boxon/issues/new",
        &[("title", title.as_str()), ("body", body.as_str())],
    );
    url.map_or_else(
        |_| "https://github.com/CaullenOmdahl/Boxon/issues/new".to_owned(),
        Into::into,
    )
}

pub(crate) fn read_tail_text(path: &Path, max_bytes: usize) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let slice = if bytes.len() > max_bytes {
        let tail = &bytes[bytes.len() - max_bytes..];
        // Drop any partial leading line so CSV/log parsers never see a truncated token (#326).
        match tail.iter().position(|&b| b == b'\n') {
            Some(nl) if nl + 1 < tail.len() => &tail[nl + 1..],
            _ => tail,
        }
    } else {
        &bytes[..]
    };
    Some(String::from_utf8_lossy(slice).into_owned())
}

pub(crate) fn truncate_tail_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) && start < s.len() {
        start += 1;
    }
    s[start..].to_owned()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    s.chars().take(max_chars).collect()
}

/// Converts UNIX epoch seconds to UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) using civil calendar math.
pub(crate) fn format_iso_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::GzDecoder;

    #[test]
    fn sanitize_strips_home_user_title_and_non_boxon_exes() {
        let raw = "Booting /home/exampleuser/Library/ExampleTitle/example_title.exe (ExampleTitle)\n\
                   Windows log: C:\\Users\\exampleuser\\AppData\\Local\\Temp\\crash.log\n\
                   macOS path: /Users/exampleuser/Downloads/example_title.exe\n\
                   Runtime: ~/.cache/boxon-vulkan/bin/boxon-release.exe and explorer.exe\n\
                   User exampleuser hit assertion";
        let extras = vec![
            "/home/exampleuser/Library".to_owned(),
            "/home/exampleuser/Library/ExampleTitle".to_owned(),
            "/home/exampleuser/Library/ExampleTitle/example_title.exe".to_owned(),
            "ExampleTitle".to_owned(),
        ];
        let clean = sanitize_telemetry_text(
            raw,
            Some("/home/exampleuser"),
            Some("exampleuser"),
            &extras,
        );
        assert!(!clean.contains("exampleuser"), "{clean}");
        assert!(!clean.contains("ExampleTitle"), "{clean}");
        assert!(!clean.contains("example_title.exe"), "{clean}");
        assert!(clean.contains("<title-exe>"), "{clean}");
        assert!(clean.contains("<title>"), "{clean}");
        assert!(clean.contains("boxon-release.exe"), "{clean}");
        assert!(clean.contains("explorer.exe"), "{clean}");
        assert!(clean.contains("~\\AppData\\Local\\Temp\\crash.log"), "{clean}");
        assert!(clean.contains("~/Downloads/<title.exe>"), "{clean}");
    }

    #[test]
    fn parse_vk_log_metrics_extracts_live_and_csv_metrics() {
        let vk = "\
vkback live: renderer up on AMD Radeon RX 6800 (RADV NAVI21) (events from the title follow)
vkback streaming budget: auto, tier high; floor 2048 MiB, cap none
memory: VRAM 8927/14210 MB, GTT 6799/31951 MB (use/budget)
footprint: rss 3706.9 MB (peak 3751.4 MB)
shader db tr-1.sqlite: 25779 interfaces, 3 shaders translated in this run; writes 0
vkback live: 32.4 fps, 30.9 ms/frame median | lists run 100 dropped 2 | presents 361 shown 360 | targets unresolved 1
";
        let csv = "0.033,33.3\n0.066,31.2\n0.100,40.0\n0.133,32.0\n";
        let m = parse_vk_log_metrics(vk, Some(csv));
        assert_eq!(m.renderer.as_deref(), Some("AMD Radeon RX 6800 (RADV NAVI21)"));
        assert_eq!(m.streaming_tier.as_deref(), Some("high"));
        assert_eq!((m.vram_used_mb, m.vram_budget_mb, m.gtt_used_mb), (Some(8927), Some(14210), Some(6799)));
        assert_eq!(m.host_rss_mb, Some(3706.9));
        assert_eq!(m.translated_shaders, Some(3));
        assert_eq!(m.dropped_lists, Some(2));
        assert_eq!(m.unresolved_targets, Some(1));
        assert_eq!(m.frames, Some(4));
        assert!(m.fps_mean.unwrap() > 28.0 && m.fps_p50.unwrap() > 29.0);
        // p95 and p99 are stored in FPS (1000 / ms), not raw milliseconds (#326).
        assert_eq!(m.fps_p95, Some(25.0));
        assert_eq!(m.fps_p99, Some(25.0));
        assert!(m.fps_1pct_low.unwrap() <= m.fps_mean.unwrap());
    }

    #[test]
    fn read_tail_text_drops_partial_leading_line_when_truncated() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("frames.csv");
        std::fs::write(&p, "0.016,16.6\n0.033,33.3\n0.066,31.2\n").unwrap();
        // Tail of 16 bytes lands mid-line inside `0.033,33.3\n`; must skip to `0.066,31.2\n`.
        let tail = read_tail_text(&p, 16).unwrap();
        assert_eq!(tail, "0.066,31.2\n");
    }

    #[test]
    fn validate_telemetry_endpoint_requires_https_when_overridden() {
        assert_eq!(
            validate_telemetry_endpoint("").unwrap(),
            DEFAULT_TELEMETRY_ENDPOINT
        );
        assert_eq!(
            validate_telemetry_endpoint("  https://telemetry.example.org/v1/reports  ").unwrap(),
            "https://telemetry.example.org/v1/reports"
        );
        assert!(validate_telemetry_endpoint("http://insecure.example.org/v1/reports").is_err());
        assert!(validate_telemetry_endpoint("https://bad url.example.org").is_err());
    }

    #[test]
    fn build_draft_preserves_saved_kind_and_applies_live_edits_to_github_url() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let saved = sample_test_report("saved01");
        assert_eq!(saved.kind, "crash");
        save_local_report(&data_dir, &saved).unwrap();

        let snap = CaptureSnapshot {
            cfg: GlobalConfig::default(),
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Idle,
            session_logs: Vec::new(),
            connected_controllers: Vec::new(),
        };

        // Selecting a saved report without overriding `kind` preserves `"crash"` (#326).
        let draft = build_draft_sync(
            &snap,
            &data_dir,
            "stable",
            None,
            Some("Edited crash summary"),
            Some("Step 1: boot title"),
            true,
            true,
            Some("saved01"),
        )
        .unwrap();
        assert_eq!(draft.report.kind, "crash");
        assert_eq!(draft.report.summary, "Edited crash summary");
        assert_eq!(draft.report.user_notes, "Step 1: boot title");
        assert!(draft.github_issue_url.contains("Edited+crash+summary"));
        assert!(draft.github_issue_url.contains("Step+1%3A+boot+title"));
    }

    #[test]
    fn save_local_report_enforces_rolling_limit_and_exports_clean_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        for i in 0..25u32 {
            let mut r = sample_test_report(&format!("{:04}", i));
            r.created_at = format!("2026-12-13T10:{:02}:00Z", i);
            save_local_report(&data_dir, &r).unwrap();
        }
        let listed = list_local_reports_in(&reports_dir(&data_dir));
        assert_eq!(listed.len(), MAX_LOCAL_REPORTS);

        let bundle_dir = tmp.path().join("export");
        let latest = load_local_report(&reports_dir(&data_dir), "0024").unwrap();
        let tar_gz = export_report_bundle(&latest, &bundle_dir).unwrap();
        assert!(tar_gz.is_file());

        let f = std::fs::File::open(&tar_gz).unwrap();
        let mut ar = tar::Archive::new(GzDecoder::new(f));
        let names: Vec<String> = ar
            .entries()
            .unwrap()
            .map(|e| e.unwrap().path().unwrap().display().to_string())
            .collect();
        assert_eq!(names, vec!["report.json", "vk.log", "session.log"]);
    }

    #[test]
    fn github_issue_url_preserves_escaping_without_raw_paths() {
        let r = sample_test_report("abc1");
        let url = build_github_issue_url(&r, Some("srv-id-99"));
        assert!(url.starts_with("https://github.com/CaullenOmdahl/Boxon/issues/new?"));
        assert!(url.contains("srv-id-99"));
        assert!(!url.contains("exampleuser"));
    }

    fn sample_test_report(id: &str) -> TelemetryReport {
        TelemetryReport {
            schema_version: 1,
            local_id: id.to_owned(),
            kind: "crash".to_owned(),
            app_version: "0.12.0".to_owned(),
            created_at: "2026-12-13T12:00:00Z".to_owned(),
            summary: "[crash] test failure".to_owned(),
            user_notes: "reproduced at ~/<title>".to_owned(),
            system: SystemTelemetry {
                os: "linux".to_owned(),
                arch: "x86_64".to_owned(),
                distro: Some("Arch Linux".to_owned()),
                cpu_model: "Test CPU".to_owned(),
                cpu_threads: 16,
                has_sse4a: true,
                ram_mb: Some(32768),
                update_channel: "stable".to_owned(),
            },
            gpu: GpuTelemetry {
                name: "AMD Radeon RX 6800 (RADV NAVI21)".to_owned(),
                vendor: Some("amd".to_owned()),
                driver: Some("radv".to_owned()),
                vram_mb: Some(16384),
                rebar: Some(true),
                vrs: Some(true),
                hdr10: Some(false),
                device_type: Some("discrete".to_owned()),
                is_uma: Some(false),
                local_heap_bytes: Some(16384 << 20),
                effective_budget_bytes: None,
            },
            input: Some(InputTelemetry {
                controller_backend: "sdl3-native".to_owned(),
                connected_controllers: vec!["DualSense".to_owned()],
                prompt_style: "auto".to_owned(),
                keyboard_layout: "auto".to_owned(),
                custom_key_bindings: 0,
            }),
            settings: SettingsTelemetry {
                console_profile: "series-x".to_owned(),
                profile_mode: "series-x".to_owned(),
                output_resolution: "3840x2160".to_owned(),
                render_scale: 0.67,
                fps_limit: 30,
                fps_title_native: false,
                present_mode: "mailbox".to_owned(),
                rt_enabled: true,
                vrs_mode: "native".to_owned(),
                hdr_mode: "auto".to_owned(),
                launch_mode: "normal".to_owned(),
                diagnostic_log: false,
            },
            metrics: SessionMetrics::default(),
            session: SessionInfoTelemetry {
                exit_kind: "Failed".to_owned(),
                exit_code: None,
                auto_prompted: true,
                preflight_warnings: Vec::new(),
            },
            logs: LogsTelemetry {
                vk_log: Some("vk.log line".to_owned()),
                session_log: Some("session line".to_owned()),
            },
            screenshot_png_b64: None,
        }
    }

    #[test]
    fn update_channel_is_recorded_and_defaults_to_stable_on_legacy_json() {
        let info_beta = collect_system_info_with_channel("beta");
        assert_eq!(info_beta.update_channel, "beta");
        let info_default = collect_system_info_with_channel("unknown-channel");
        assert_eq!(info_default.update_channel, "stable");

        // Legacy saved SystemTelemetry JSON without `update_channel` deserializes as `"stable"`.
        let legacy = r#"{"os":"linux","arch":"x86_64","distro":null,"cpu_model":"CPU","cpu_threads":8,"has_sse4a":true,"ram_mb":16384}"#;
        let parsed: SystemTelemetry = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.update_channel, "stable");
    }

    #[test]
    fn screenshot_attachment_is_private_only_and_excluded_from_github_markdown_and_exports() {
        let mut r = sample_test_report("shot01");
        assert!(r.screenshot_png_b64.is_none());

        // Over-limit PNG (> 1.2 MiB) is rejected.
        let too_big = vec![0u8; MAX_SCREENSHOT_RAW_BYTES + 1];
        assert!(attach_private_screenshot(&mut r, &too_big).is_err());
        assert!(r.screenshot_png_b64.is_none());

        // Valid PNG payload attaches base64 for private intake serialization.
        let sample_png = b"\x89PNG\r\n\x1a\nFAKE_PRIVATE_FRAME_BYTES_123456";
        attach_private_screenshot(&mut r, sample_png).unwrap();
        let b64 = r.screenshot_png_b64.as_ref().unwrap().clone();
        assert_eq!(b64, encode_base64(sample_png));
        let private_json = serde_json::to_string(&r).unwrap();
        assert!(private_json.contains("screenshot_png_b64"));
        assert!(private_json.contains(&b64));

        // INVARIANT (#339, Rule #1): GitHub issue URL, Markdown summary, and offline export bundle
        // MUST NEVER contain `screenshot_png_b64` or image data.
        let md = build_markdown_summary(&r, Some("srv-1"));
        assert!(!md.contains(&b64), "Markdown summary leaked screenshot data");
        assert!(!md.contains("screenshot_png_b64"));
        let gh_url = build_github_issue_url(&r, Some("srv-1"));
        assert!(!gh_url.contains(&b64), "GitHub URL leaked screenshot data");
        assert!(!gh_url.contains("screenshot_png_b64"));

        let tmp = tempfile::tempdir().unwrap();
        let tar_gz = export_report_bundle(&r, tmp.path()).unwrap();
        let f = std::fs::File::open(&tar_gz).unwrap();
        let mut ar = tar::Archive::new(GzDecoder::new(f));
        for entry in ar.entries().unwrap() {
            let mut e = entry.unwrap();
            let mut content = String::new();
            std::io::Read::read_to_string(&mut e, &mut content).unwrap();
            assert!(!content.contains(&b64), "Offline bundle leaked screenshot data");
            assert!(!content.contains("screenshot_png_b64"));
        }
    }

    #[test]
    fn salvaged_report_backfills_missing_gpu_from_later_hardware_probe_474() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let log_dir = tmp.path().join("logs");
        let empty_snap = CaptureSnapshot {
            cfg: GlobalConfig::default(),
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Failed("failed".to_owned()),
            session_logs: Vec::new(),
            connected_controllers: Vec::new(),
        };
        let saved = build_report_from_snapshot_in(
            &empty_snap,
            &log_dir,
            "stable",
            "crash",
            "",
            "",
            false,
            false,
            true,
            &[],
        );
        assert_eq!(saved.gpu.name, "No graphics card detected");
        let report_id = saved.local_id.clone();
        save_local_report(&data_dir, &saved).unwrap();

        let probed_snap = CaptureSnapshot {
            cfg: GlobalConfig::default(),
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: vec![crate::gpu::DetectedGpu {
                    name: "AMD Radeon RX 7600 (RADV NAVI33)".to_owned(),
                    kind: "Discrete".to_owned(),
                    selector: "pci:0000:03:00.0".to_owned(),
                    usable: true,
                    detail: String::new(),
                    vrs: Some(true),
                    vram_mb: Some(8176),
                    local_heap_bytes: Some(8_573_157_376),
                    effective_budget_bytes: Some(8_573_157_376),
                }],
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: Some(false),
            },
            launch_status: LaunchStatus::Idle,
            session_logs: Vec::new(),
            connected_controllers: Vec::new(),
        };
        let draft = build_report_draft(
            &probed_snap,
            &data_dir,
            "stable",
            Some("manual"),
            None,
            None,
            false,
            false,
            Some(&report_id),
        )
        .unwrap();
        assert_eq!(draft.report.gpu.name, "AMD Radeon RX 7600 (RADV NAVI33)");
        assert_eq!(draft.report.gpu.vendor.as_deref(), Some("amd"));
        assert_eq!(draft.report.gpu.driver.as_deref(), Some("radv"));
        assert_eq!(draft.report.gpu.vram_mb, Some(8176));
        assert_eq!(draft.report.gpu.device_type.as_deref(), Some("discrete"));

        let finalized = finalize_report_sync(
            &probed_snap,
            &data_dir,
            "stable",
            "manual",
            "",
            "",
            false,
            false,
            Some(&report_id),
        )
        .unwrap();
        assert_eq!(finalized.gpu.name, "AMD Radeon RX 7600 (RADV NAVI33)");
    }

    #[test]
    fn should_auto_prompt_handles_user_stop_clean_exit_and_gpu_fault_markers() {
        // User-initiated stop never auto-prompts, even with error markers in tail.
        assert!(!should_auto_prompt(true, Some(1), true, "VK_ERROR_DEVICE_LOST"));
        assert!(!should_auto_prompt(false, Some(0), true, "GPU fault detected"));

        // Clean exit with no fault markers does not auto-prompt.
        assert!(!should_auto_prompt(false, Some(0), false, "vkback live: 60.0 fps"));

        // Failure or non-zero exit code auto-prompts.
        assert!(should_auto_prompt(true, None, false, ""));
        assert!(should_auto_prompt(false, Some(139), false, ""));

        // Fault markers in vk.log auto-prompt even on exit code 0.
        assert!(should_auto_prompt(false, Some(0), false, "fatal: VK_ERROR_DEVICE_LOST on submit"));
        assert!(should_auto_prompt(false, Some(0), false, "vkback: GPU fault ring hang"));
        assert!(should_auto_prompt(false, Some(0), false, "wine: Unhandled exception 0xc0000005"));
    }

    #[test]
    fn hardware_verification_draft_includes_uma_budget_input_and_redacts_pii_369() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let mut cfg = GlobalConfig {
            key_layout: "azerty".to_owned(),
            ..GlobalConfig::default()
        };
        cfg.controller.prompt_style = boxon_core::controller::PromptStyle::PlayStation;
        let snap = CaptureSnapshot {
            cfg,
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: vec![crate::gpu::DetectedGpu {
                    name: "AMD Radeon 8060S".to_owned(),
                    kind: "Integrated".to_owned(),
                    selector: "pci:0000:c5:00.0".to_owned(),
                    usable: true,
                    detail: String::new(),
                    vrs: Some(true),
                    vram_mb: Some(49152),
                    local_heap_bytes: Some(536_870_912),
                    effective_budget_bytes: Some(51_539_607_552),
                }],
                selected_gpu: Some("pci:0000:c5:00.0".to_owned()),
                checks: vec![crate::gpu::SetupHealthCheck {
                    id: "vm_max_map_count".to_owned(),
                    label: "Linux virtual memory map limit".to_owned(),
                    ok: false,
                    why: "low limit for /home/secretuser/Library/SecretTitle.exe".to_owned(),
                    steps: Vec::new(),
                }],
                hdr10: Some(true),
            },
            launch_status: LaunchStatus::Idle,
            session_logs: Vec::new(),
            connected_controllers: vec!["DualSense".to_owned()],
        };
        let draft = build_report_draft(
            &snap,
            &data_dir,
            "stable",
            Some("compat"),
            Some("Hardware & Performance Verification report"),
            Some("[Hardware Verification] APU test at /home/secretuser/Games"),
            false,
            false,
            None,
        )
        .unwrap();

        assert_eq!(draft.report.kind, "compat");
        assert!(draft.report.screenshot_png_b64.is_none());
        assert_eq!(draft.report.gpu.device_type.as_deref(), Some("integrated"));
        assert_eq!(draft.report.gpu.is_uma, Some(true));
        assert_eq!(draft.report.gpu.local_heap_bytes, Some(536_870_912));
        assert_eq!(draft.report.gpu.effective_budget_bytes, Some(51_539_607_552));

        let input = draft.report.input.as_ref().expect("input telemetry");
        assert_eq!(input.connected_controllers, vec!["DualSense".to_owned()]);
        assert_eq!(input.prompt_style, "playstation");
        assert_eq!(input.keyboard_layout, "azerty");

        assert_eq!(draft.report.session.preflight_warnings.len(), 1);
        assert!(
            !draft.pretty_json.contains("secretuser"),
            "PII leaked into preview JSON: {}",
            draft.pretty_json
        );
        assert!(
            !draft.pretty_json.contains("SecretTitle.exe"),
            "non-Boxon exe leaked into preview JSON: {}",
            draft.pretty_json
        );
        let md = build_markdown_summary(&draft.report, None);
        assert!(md.contains("[integrated, UMA, effective budget 49152 MB]"), "{md}");
        assert!(md.contains("controllers=DualSense"), "{md}");
        assert!(md.contains("keyboard=azerty"), "{md}");
        assert!(md.contains("vm_max_map_count"), "{md}");
    }

    #[test]
    fn collect_redaction_tokens_redacts_cover_and_splash_image_paths_358() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let root = PathBuf::from("/mnt/games/SecretPackage");
        let cover = root.join("Assets/secret_cover_480.png");
        let splash = root.join("Assets/secret_splash.png");
        let snap = CaptureSnapshot {
            cfg: GlobalConfig::default(),
            library: DiscoveryReport {
                entries: vec![crate::library::TitleEntry {
                    title_id: "12345678".to_owned(),
                    display_name: "SecretPackage".to_owned(),
                    version: "1.0".to_owned(),
                    root_dir: root.clone(),
                    manifest_path: root.join("MicrosoftGame.config"),
                    executable: Some(root.join("secret.exe")),
                    splash_image: Some(splash.clone()),
                    cover_image: Some(cover.clone()),
                    warnings: Vec::new(),
                }],
                skipped: Vec::new(),
            },
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Idle,
            session_logs: vec![format!(
                "loaded cover={} splash={}",
                cover.display(),
                splash.display()
            )],
            connected_controllers: Vec::new(),
        };
        let draft = build_report_draft(
            &snap,
            &data_dir,
            "stable",
            Some("bug"),
            Some("Artwork log check"),
            Some(&format!("cover file secret_cover_480.png and {}", splash.display())),
            false,
            true,
            None,
        )
        .unwrap();
        assert!(!draft.pretty_json.contains("secret_cover_480.png"), "{}", draft.pretty_json);
        assert!(!draft.pretty_json.contains("secret_splash.png"), "{}", draft.pretty_json);
        assert!(!draft.github_issue_url.contains("secret_cover_480.png"), "{}", draft.github_issue_url);
        assert!(!draft.github_issue_url.contains("secret_splash.png"), "{}", draft.github_issue_url);
    }

    #[test]
    fn telemetry_redacts_wine_z_paths_short_names_and_mixed_case_windows_home_443() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let root = PathBuf::from("/mnt/games/SecretPkgFolder");
        let exe = root.join("game_bin.exe");
        let mut cfg = GlobalConfig {
            library_root: "/mnt/games".to_owned(),
            ..Default::default()
        };
        cfg.controller.input_backend = boxon_core::controller::BackendRequest::Hid;
        let snap = CaptureSnapshot {
            cfg,
            library: DiscoveryReport {
                entries: vec![crate::library::TitleEntry {
                    title_id: "00000001".to_owned(),
                    display_name: "XYZ".to_owned(),
                    version: "1.0".to_owned(),
                    root_dir: root.clone(),
                    manifest_path: root.join("MicrosoftGame.config"),
                    executable: Some(exe),
                    splash_image: None,
                    cover_image: None,
                    warnings: Vec::new(),
                }],
                skipped: Vec::new(),
            },
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Idle,
            session_logs: vec![
                "run: boxon.exe Z:\\mnt\\games\\SecretPkgFolder\\game_bin.exe".to_owned(),
                "title=XYZ folder=SecretPkgFolder".to_owned(),
            ],
            connected_controllers: Vec::new(),
        };
        let draft = build_report_draft(
            &snap,
            &data_dir,
            "stable",
            Some("bug"),
            Some("Wine path redaction"),
            Some("In-game report (XYZ) in SecretPkgFolder"),
            false,
            true,
            None,
        )
        .unwrap();
        assert!(
            !draft.pretty_json.contains("SecretPkgFolder"),
            "Wine Z:\\ path and folder name must be redacted (#443):\n{}",
            draft.pretty_json
        );
        assert!(
            !draft.pretty_json.contains("game_bin.exe"),
            "Wine Z:\\ executable must be redacted (#443):\n{}",
            draft.pretty_json
        );
        assert!(
            !draft.pretty_json.contains("XYZ"),
            "3-char title name must be redacted (#443):\n{}",
            draft.pretty_json
        );
        assert_eq!(
            draft.report.input.as_ref().unwrap().controller_backend,
            "hid",
            "InputTelemetry must report configured controller.input_backend (#443)"
        );

        let mixed = sanitize_telemetry_text(
            "path=c:\\users\\AliceDev\\AppData user=alicedev",
            Some("C:\\Users\\AliceDev"),
            Some("AliceDev"),
            &[],
        );
        assert!(!mixed.to_ascii_lowercase().contains("alicedev"), "mixed={mixed}");
    }

    #[test]
    fn local_crash_report_preserves_crash_kind_on_manual_draft_and_finalize_500() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let snap = CaptureSnapshot {
            cfg: GlobalConfig::default(),
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Idle,
            session_logs: Vec::new(),
            connected_controllers: Vec::new(),
        };
        let mut saved = build_report_from_snapshot(
            &snap,
            "stable",
            "crash",
            "Previous launcher panic",
            "panic at boxon_gui::main",
            false,
            false,
            false,
            &[],
        );
        saved.kind = "crash".to_owned();
        let report_id = saved.local_id.clone();
        save_local_report(&data_dir, &saved).unwrap();

        let draft = build_report_draft(
            &snap,
            &data_dir,
            "stable",
            Some("manual"),
            Some("User edited notes without tag"),
            Some("Happened right after launch"),
            true,
            true,
            Some(&report_id),
        )
        .unwrap();
        assert_eq!(draft.report.kind, "crash");
        assert!(draft.pretty_json.contains("\"kind\": \"crash\""));
        assert!(draft.github_issue_url.contains("crash"));

        let finalized = finalize_report_sync(
            &snap,
            &data_dir,
            "stable",
            "manual",
            "User edited notes without tag",
            "Happened right after launch",
            true,
            true,
            Some(&report_id),
        )
        .unwrap();
        assert_eq!(finalized.kind, "crash");

        // Explicit non-manual tag still overrides when requested.
        let overridden = finalize_report_sync(
            &snap,
            &data_dir,
            "stable",
            "perf",
            "Perf note",
            "[Perf] actually a stutter",
            true,
            true,
            Some(&report_id),
        )
        .unwrap();
        assert_eq!(overridden.kind, "perf");
    }

    #[test]
    fn normal_mode_extracts_metrics_from_session_log_and_ignores_stale_vk_log_516() {
        let tmp = tempfile::tempdir().unwrap();
        let log_dir = tmp.path().join("logs");
        std::fs::create_dir_all(&log_dir).unwrap();
        // Stale vk.log from a previous diagnostic run must NOT contaminate normal-mode metrics.
        std::fs::write(
            log_dir.join("vk.log"),
            "memory: VRAM 9999/16000 MB, GTT 1111/32000 MB (use/budget)\n\
             vkback live: 60.0 fps, 16.7 ms/frame median | lists run 500 dropped 9 | presents 600 shown 600 | targets unresolved 0\n\
             faults=7\n",
        )
        .unwrap();

        let snap = CaptureSnapshot {
            cfg: GlobalConfig {
                diagnostic_log: false,
                launch_mode: "normal".to_owned(),
                ..GlobalConfig::default()
            },
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Exited(0),
            session_logs: vec![
                "vkback live: renderer up on AMD Radeon RX 6600 (RADV NAVI23) (events from the title follow)".to_owned(),
                "memory: VRAM 5247/6334 MB, GTT 8024/15749 MB (use/budget)".to_owned(),
                "2026-12-15T16:58:10.000Z  INFO boxon_gpu::host: 14.9 fps, 67.1 ms/frame (1.2 preparing; 65.0 on the GPU), 400 draws/frame".to_owned(),
                "2026-12-15T16:58:20.000Z  INFO boxon_gpu::host: 15.3 fps, 65.4 ms/frame (1.1 preparing; 64.0 on the GPU), 410 draws/frame".to_owned(),
                "vkback live: 15.1 fps, 66.3 ms/frame median | lists run 120 dropped 2 | presents 240 shown 240 | targets unresolved 0 | faults=0".to_owned(),
            ],
            connected_controllers: Vec::new(),
        };

        let report = build_report_from_snapshot_in(
            &snap,
            &log_dir,
            "stable",
            "session",
            "",
            "",
            true,
            true,
            false,
            &[],
        );
        assert!(report.logs.vk_log.is_none(), "stale vk.log must not attach in normal mode");
        assert!(report.logs.session_log.is_some());
        assert_eq!(report.metrics.renderer.as_deref(), Some("AMD Radeon RX 6600 (RADV NAVI23)"));
        assert_eq!(report.metrics.vram_used_mb, Some(5247));
        assert_eq!(report.metrics.vram_budget_mb, Some(6334));
        assert_eq!(report.metrics.gtt_used_mb, Some(8024));
        assert_eq!(report.metrics.fps_mean, Some(15.1));
        assert_eq!(report.metrics.fps_p50, Some(15.1));
        assert_eq!(report.metrics.faults, Some(0));
        assert_eq!(report.metrics.dropped_lists, Some(2));

        // Diagnostic mode still prefers vk.log when diagnostic_log=true.
        let mut diag_snap = snap;
        diag_snap.cfg.diagnostic_log = true;
        let diag_report = build_report_from_snapshot_in(
            &diag_snap,
            &log_dir,
            "stable",
            "session",
            "",
            "",
            true,
            true,
            false,
            &[],
        );
        assert!(diag_report.logs.vk_log.is_some());
        assert_eq!(diag_report.metrics.vram_used_mb, Some(9999));
        assert_eq!(diag_report.metrics.faults, Some(7));
        assert_eq!(diag_report.metrics.dropped_lists, Some(9));
    }

    #[test]
    fn normal_mode_auto_prompts_on_session_log_faults_and_ignores_stale_vk_log_516() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let log_dir = tmp.path().join("logs");
        std::fs::create_dir_all(&log_dir).unwrap();
        std::fs::write(log_dir.join("vk.log"), "fatal: VK_ERROR_DEVICE_LOST\n").unwrap();

        let clean_snap = CaptureSnapshot {
            cfg: GlobalConfig {
                diagnostic_log: false,
                launch_mode: "normal".to_owned(),
                ..GlobalConfig::default()
            },
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Exited(0),
            session_logs: vec!["2026-12-15T16:58:20.000Z  INFO boxon_gpu::host: 30.0 fps, 33.3 ms/frame".to_owned()],
            connected_controllers: Vec::new(),
        };
        let clean_ev = capture_session_report_in(
            &clean_snap,
            &data_dir,
            &log_dir,
            "stable",
            false,
            CaptureTitle {
                name: None,
                root: None,
                exe: None,
            },
        )
        .unwrap();
        assert!(!clean_ev.auto_prompt, "stale vk.log must not trigger auto-prompt in normal mode");
        assert_eq!(clean_ev.kind, "session");

        // GPU fault / unhandled exception in session_log triggers auto-prompt even with vk.log absent.
        std::fs::remove_file(log_dir.join("vk.log")).unwrap();
        let mut fault_snap = clean_snap;
        fault_snap
            .session_logs
            .push("vkback: GPU fault detected on graphics queue".to_owned());
        let fault_ev = capture_session_report_in(
            &fault_snap,
            &data_dir,
            &log_dir,
            "stable",
            false,
            CaptureTitle {
                name: None,
                root: None,
                exe: None,
            },
        )
        .unwrap();
        assert!(fault_ev.auto_prompt);
        assert_eq!(fault_ev.kind, "crash");
    }

    #[test]
    fn strip_ansi_escapes_handles_sgr_utf8_and_truncated_528() {
        let sgr = "\x1b[2m2026-12-15T19:09:59.848140Z\x1b[0m \x1b[31mERROR\x1b[0m \x1b[2mboxon_loader::thunks\x1b[0m: unimplemented import";
        assert_eq!(
            strip_ansi_escapes(sgr),
            "2026-12-15T19:09:59.848140Z ERROR boxon_loader::thunks: unimplemented import"
        );
        // Plain ASCII and multi-byte UTF-8 pass through unchanged.
        let utf8 = "Boxon: café — 日本語 100% clean";
        assert_eq!(strip_ansi_escapes(utf8), utf8);
        // Truncated/malformed CSI at end of string is dropped safely without panicking.
        assert_eq!(strip_ansi_escapes("hello \x1b[31"), "hello ");
        assert_eq!(strip_ansi_escapes("hello \x1b["), "hello ");
        assert_eq!(strip_ansi_escapes("hello \x1b"), "hello \x1b");
    }

    #[test]
    fn telemetry_summary_and_last_error_strip_ansi_and_surface_fatal_528() {
        let tmp = std::env::temp_dir().join(format!(
            "boxon-telemetry-ansi-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let data_dir = tmp.join("data");
        let log_dir = tmp.join("logs");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&log_dir).unwrap();

        let ansi_err = "\x1b[2m2026-12-15T19:09:59.848140Z\x1b[0m \x1b[31mERROR\x1b[0m boxon_loader::thunks: unimplemented import called dll=VCRUNTIME140.dll symbol=memset";
        let snap = CaptureSnapshot {
            cfg: GlobalConfig {
                diagnostic_log: false,
                launch_mode: "normal".to_owned(),
                ..GlobalConfig::default()
            },
            library: DiscoveryReport::default(),
            hw: HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            },
            launch_status: LaunchStatus::Failed(
                "process exited with code -1073740791: \x1b[31mBoxon: unimplemented import VCRUNTIME140.dll!memset called\x1b[0m"
                    .to_owned(),
            ),
            session_logs: vec![
                "\x1b[2m2026-12-15T19:09:59.778034Z\x1b[0m \x1b[32mINFO\x1b[0m boxon_loader: image mapped".to_owned(),
                ansi_err.to_owned(),
                "Boxon: unimplemented import VCRUNTIME140.dll!memset called".to_owned(),
            ],
            connected_controllers: Vec::new(),
        };

        let ev = capture_session_report_in(
            &snap,
            &data_dir,
            &log_dir,
            "stable",
            false,
            CaptureTitle {
                name: None,
                root: None,
                exe: None,
            },
        )
        .unwrap();
        let saved = load_local_report(&reports_dir(&data_dir), &ev.report_id).unwrap();
        assert!(
            !saved.summary.contains('\x1b'),
            "summary must contain zero ESC bytes: {:?}",
            saved.summary
        );
        assert!(
            saved.summary.contains("VCRUNTIME140.dll!memset"),
            "summary must surface fatal line: {:?}",
            saved.summary
        );
        let last_err = saved.metrics.last_error.as_deref().unwrap_or("");
        assert!(
            !last_err.contains('\x1b'),
            "metrics.last_error must contain zero ESC bytes: {last_err:?}"
        );
        assert!(
            last_err.contains("unimplemented import called"),
            "metrics.last_error must preserve actual ERROR line: {last_err:?}"
        );
        assert!(
            !saved.logs.session_log.as_deref().unwrap_or("").contains('\x1b'),
            "session_log must contain zero ESC bytes"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn diagnostic_launch_mode_reads_vk_log_for_auto_prompt_and_report_538() {
        let tmp = tempfile::tempdir().unwrap();
        let data_dir = tmp.path().join("data");
        let log_dir = tmp.path().join("logs");
        std::fs::create_dir_all(&log_dir).unwrap();
        std::fs::write(
            log_dir.join("vk.log"),
            "vkback: frame 120, 60.0 fps\nVK_ERROR_DEVICE_LOST during submit\n",
        )
        .unwrap();
        std::fs::write(
            log_dir.join("portwatch-frametimes.csv"),
            "frame_idx,frame_ms\n1,10.0\n2,10.0\n",
        )
        .unwrap();

        // Diagnostic launch_mode (with diagnostic_log = false) MUST read vk.log and auto-prompt on faults.
        let make_snap = |mode: &str| {
            let cfg = GlobalConfig {
                launch_mode: mode.to_owned(),
                diagnostic_log: false,
                ..GlobalConfig::default()
            };
            CaptureSnapshot {
                cfg,
                hw: HardwareReport {
                    gpus: Vec::new(),
                    selected_gpu: None,
                    checks: Vec::new(),
                    hdr10: None,
                },
                library: DiscoveryReport::default(),
                launch_status: LaunchStatus::Exited(0),
                session_logs: vec!["clean session line".to_owned()],
                connected_controllers: Vec::new(),
            }
        };
        let empty_title = CaptureTitle {
            name: None,
            root: None,
            exe: None,
        };
        let diag_snap = make_snap("diagnostic");
        let ev = capture_session_report_in(
            &diag_snap,
            &data_dir,
            &log_dir,
            "stable",
            false,
            CaptureTitle { ..empty_title },
        )
        .expect("diagnostic session report");
        assert!(
            ev.auto_prompt,
            "diagnostic launch_mode must scan vk.log for VK_ERROR_DEVICE_LOST (#538)"
        );
        let saved = load_local_report(&reports_dir(&data_dir), &ev.report_id).unwrap();
        assert!(
            saved
                .logs
                .vk_log
                .as_deref()
                .is_some_and(|v| v.contains("VK_ERROR_DEVICE_LOST")),
            "diagnostic report must attach vk.log (#538)"
        );
        assert!(
            saved.metrics.fps_mean.is_none(),
            "stale portwatch-frametimes.csv must not contaminate non-PortWatch reports (#538)"
        );

        // Normal launch_mode with diagnostic_log = false ignores stale vk.log on disk.
        let normal_snap = make_snap("normal");
        let ev_norm = capture_session_report_in(
            &normal_snap,
            &data_dir,
            &log_dir,
            "stable",
            false,
            empty_title,
        )
        .expect("normal session report");
        assert!(!ev_norm.auto_prompt);
        let saved_norm = load_local_report(&reports_dir(&data_dir), &ev_norm.report_id).unwrap();
        assert!(saved_norm.logs.vk_log.is_none());
    }
}

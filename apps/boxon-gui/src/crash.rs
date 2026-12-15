//! Durable launcher/session logging, panic breadcrumbs, unclean-exit sentinels, and startup
//! crash salvage for `boxon-gui` (#474).
//!
//! # Ownership and data flow
//!
//! * **Startup order (INVARIANT #474):** [`salvage_pending_crash`] runs early in `main()` before
//!   [`init_launcher_log`] rotates `launcher.log`, before [`ActiveSessionGuard::enter`] writes the
//!   new process's `active-session.json`, and before any warm/game launch can overwrite
//!   `live_log_dir()/vk.log` or `<data_dir>/logs/last-session.log`.
//! * **Panic capture:** [`install_panic_hook`] writes a redacted JSON breadcrumb to
//!   `<data_dir>/crash/pending-launcher-crash.json` with timestamp, `app_version`, OS/arch, thread
//!   name, location, payload, and forced backtrace before chaining to the previous panic hook.
//! * **Hard-crash detection:** [`ActiveSessionGuard`] writes `<data_dir>/crash/active-session.json`
//!   (PID, start timestamp, version, active launch phase) on startup and removes it on clean exit.
//!   If `boxon-gui` dies via `SIGSEGV`, `SIGABRT`, OOM, or Windows SEH, the next launch sees a dead
//!   PID in `active-session.json` and salvages `vk.log`, `last-session.log`, and `launcher.log`
//!   into a redacted local `kind = "crash"` draft in `reports_dir(data_dir)`.
//! * **Durable session tee:** [`SessionLogWriter`] streams child stdout/stderr lines directly to
//!   `<data_dir>/logs/last-session.log` (truncated only when a new warm/launch session begins).
//!
//! # Threading
//!
//! * All disk I/O in [`salvage_pending_crash`] is strictly bounded tail-reads of at most three
//!   local log files and only runs when a crash breadcrumb or stale sentinel exists.
//! * [`log_launcher_line`] and [`SessionLogWriter::write_line`] are safe to call from any thread
//!   and never panic on I/O errors.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::telemetry::{
    self, CaptureSnapshot, MAX_SESSION_LOG_BYTES, MAX_VK_LOG_BYTES,
};

/// Maximum on-disk byte size of `<data_dir>/logs/launcher.log` per run.
pub const MAX_LAUNCHER_LOG_BYTES: usize = 256 * 1024;
/// Maximum on-disk byte size of `<data_dir>/logs/last-session.log` per launch session.
pub const MAX_LAST_SESSION_LOG_BYTES: usize = 512 * 1024;
/// Maximum backtrace length stored in `pending-launcher-crash.json`.
const MAX_BACKTRACE_BYTES: usize = 64 * 1024;

/// Structured panic or fatal launcher error breadcrumb persisted to
/// `<data_dir>/crash/pending-launcher-crash.json` (#474).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingLauncherCrash {
    pub timestamp: String,
    pub app_version: String,
    pub os: String,
    pub arch: String,
    pub pid: u32,
    pub thread: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    pub payload: String,
    pub backtrace: String,
}

/// Active-session sentinel written to `<data_dir>/crash/active-session.json` on startup and
/// removed on clean shutdown (#474).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveSessionSentinel {
    pub pid: u32,
    pub started_at: String,
    pub app_version: String,
    pub phase: String,
}

/// Summary of a salvaged launcher crash report queued for immediate user confirmation on first
/// open after a crash (#474).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SalvagedCrashReport {
    pub report_id: String,
    pub reason: String,
    pub is_panic: bool,
}

/// Directory storing durable launcher and last-session logs (`<data_dir>/logs`).
pub fn logs_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("logs")
}

/// Path to the durable launcher diagnostic log (`<data_dir>/logs/launcher.log`).
pub fn launcher_log_path(data_dir: &Path) -> PathBuf {
    logs_dir(data_dir).join("launcher.log")
}

/// Path to the previous run's rotated launcher log (`<data_dir>/logs/launcher.prev.log`).
pub fn launcher_prev_log_path(data_dir: &Path) -> PathBuf {
    logs_dir(data_dir).join("launcher.prev.log")
}

/// Path to the durable child-session log (`<data_dir>/logs/last-session.log`).
pub fn last_session_log_path(data_dir: &Path) -> PathBuf {
    logs_dir(data_dir).join("last-session.log")
}

/// Directory storing crash breadcrumbs and active-session sentinels (`<data_dir>/crash`).
pub fn crash_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("crash")
}

/// Path to the pending panic/fatal crash breadcrumb (`<data_dir>/crash/pending-launcher-crash.json`).
pub fn pending_crash_path(data_dir: &Path) -> PathBuf {
    crash_dir(data_dir).join("pending-launcher-crash.json")
}

/// Path to the unclean-exit sentinel (`<data_dir>/crash/active-session.json`).
pub fn active_session_path(data_dir: &Path) -> PathBuf {
    crash_dir(data_dir).join("active-session.json")
}

struct BoundedFileWriter {
    path: PathBuf,
    file: File,
    written: usize,
    max_bytes: usize,
}

impl BoundedFileWriter {
    fn create(path: &Path, max_bytes: usize) -> Option<Self> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .ok()?;
        Some(Self {
            path: path.to_path_buf(),
            file,
            written: 0,
            max_bytes,
        })
    }

    /// Compacts the backing log file to keep its trailing half so long sessions always retain
    /// their crash-time tail without exceeding `max_bytes` (#478).
    fn compact_tail(&mut self, incoming_len: usize) {
        let _ = self.file.flush();
        let marker = b"[boxon-gui] ... rolled older log output ...\n";
        let keep_budget = (self.max_bytes / 2)
            .min(self.max_bytes.saturating_sub(marker.len() + incoming_len));
        let existing = std::fs::read(&self.path).unwrap_or_default();
        let tail: &[u8] = if existing.len() > keep_budget && keep_budget > 0 {
            let start = existing.len() - keep_budget;
            match existing[start..].iter().position(|&b| b == b'\n') {
                Some(nl) if start + nl + 1 < existing.len() => &existing[start + nl + 1..],
                _ => {
                    let mut idx = start;
                    while idx < existing.len() && (existing[idx] & 0xC0) == 0x80 {
                        idx += 1;
                    }
                    &existing[idx..]
                }
            }
        } else if keep_budget == 0 {
            &[]
        } else {
            &existing
        };
        if let Ok(mut fresh) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.path)
        {
            let mut total = 0usize;
            if fresh.write_all(marker).is_ok() {
                total += marker.len();
            }
            if !tail.is_empty() && fresh.write_all(tail).is_ok() {
                total += tail.len();
            }
            let _ = fresh.flush();
            self.file = fresh;
            self.written = total;
        }
    }

    fn write_line(&mut self, line: &str) {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            return;
        }
        // INVARIANT (#478): Roll older lines instead of stopping at the cap so crash-time output
        // at the end of a long Wine/Proton session is always preserved in `last-session.log`.
        let need = trimmed.len() + 1;
        if self.written.saturating_add(need) > self.max_bytes {
            self.compact_tail(need);
            if self.written.saturating_add(need) > self.max_bytes {
                // Single line larger than the remaining budget: keep its trailing slice on a char boundary.
                let avail = self.max_bytes.saturating_sub(self.written + 1);
                if avail == 0 {
                    return;
                }
                let mut start = trimmed.len().saturating_sub(avail);
                while start < trimmed.len() && !trimmed.is_char_boundary(start) {
                    start += 1;
                }
                let slice = &trimmed[start..];
                if writeln!(self.file, "{slice}").is_ok() {
                    self.written += slice.len() + 1;
                    let _ = self.file.flush();
                }
                return;
            }
        }
        if writeln!(self.file, "{trimmed}").is_ok() {
            self.written += need;
            let _ = self.file.flush();
        }
    }
}

static LAUNCHER_LOG: OnceLock<Mutex<Option<BoundedFileWriter>>> = OnceLock::new();

fn now_iso_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    telemetry::format_iso_utc(secs)
}

/// Rotates any previous `launcher.log` to `launcher.prev.log` and opens a fresh bounded
/// `<data_dir>/logs/launcher.log` for this process (#474).
///
/// INVARIANT (#474): Call only **after** [`salvage_pending_crash`] has inspected the previous
/// run's `launcher.log`.
pub fn init_launcher_log(data_dir: &Path) {
    let dir = logs_dir(data_dir);
    let _ = std::fs::create_dir_all(&dir);
    let cur = launcher_log_path(data_dir);
    let prev = launcher_prev_log_path(data_dir);
    if cur.exists() {
        let _ = std::fs::rename(&cur, &prev);
    }
    let writer = BoundedFileWriter::create(&cur, MAX_LAUNCHER_LOG_BYTES);
    let slot = LAUNCHER_LOG.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = slot.lock() {
        *guard = writer;
    }
    log_launcher_line(&format!(
        "boxon-gui v{} started (pid={}, os={}, arch={})",
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
}

/// Appends a timestamped line to `<data_dir>/logs/launcher.log` if initialized (#474).
pub fn log_launcher_line(line: &str) {
    let Some(slot) = LAUNCHER_LOG.get() else {
        return;
    };
    if let Ok(mut guard) = slot.lock()
        && let Some(ref mut writer) = *guard
    {
        writer.write_line(&format!("[{}] {}", now_iso_utc(), line.trim_end()));
    }
}

/// Bounded durable file tee for child warm/game stdout and stderr (`<data_dir>/logs/last-session.log`) (#474).
pub struct SessionLogWriter {
    inner: BoundedFileWriter,
}

impl SessionLogWriter {
    /// Creates or truncates `<data_dir>/logs/last-session.log` when a new warm/game launch starts.
    ///
    /// INVARIANT (#474): Never call during launcher startup — only when a new warm or game launch
    /// begins, so startup crash salvage always sees the previous session's log intact.
    pub fn create(data_dir: &Path) -> Option<Self> {
        BoundedFileWriter::create(&last_session_log_path(data_dir), MAX_LAST_SESSION_LOG_BYTES)
            .map(|inner| Self { inner })
    }

    /// Streams one stdout/stderr line directly to `last-session.log` and flushes it.
    pub fn write_line(&mut self, line: &str) {
        self.inner.write_line(line);
    }
}

/// Builds a redacted [`PendingLauncherCrash`] breadcrumb suitable for writing to disk (#474).
pub fn build_panic_breadcrumb(
    thread: &str,
    location: Option<&str>,
    payload: &str,
    backtrace: &str,
    home: Option<&str>,
    user: Option<&str>,
    extras: &[String],
) -> PendingLauncherCrash {
    let clean_location = location
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| telemetry::sanitize_telemetry_text(s, home, user, extras));
    let clean_payload = telemetry::sanitize_telemetry_text(payload.trim(), home, user, extras);
    let clean_bt = telemetry::truncate_tail_bytes(
        &telemetry::sanitize_telemetry_text(backtrace, home, user, extras),
        MAX_BACKTRACE_BYTES,
    );
    PendingLauncherCrash {
        timestamp: now_iso_utc(),
        app_version: env!("CARGO_PKG_VERSION").to_owned(),
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        pid: std::process::id(),
        thread: if thread.trim().is_empty() {
            "unnamed".to_owned()
        } else {
            thread.trim().to_owned()
        },
        location: clean_location,
        payload: if clean_payload.is_empty() {
            "<empty panic payload>".to_owned()
        } else {
            clean_payload
        },
        backtrace: clean_bt,
    }
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static SESSION_GUARD_ACTIVE: AtomicBool = AtomicBool::new(false);
static SENTINEL_IO_LOCK: Mutex<()> = Mutex::new(());

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(value).map_err(std::io::Error::other)?;
    // INVARIANT (#478): Include a per-process monotonic sequence number in the temp path so
    // concurrent writers in the same process never collide on the same `.tmp` file.
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("json.{}.{}.tmp", std::process::id(), seq));
    if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, path).is_ok() {
        return Ok(());
    }
    let _ = std::fs::remove_file(&tmp);
    std::fs::write(path, &bytes)
}

/// Persists `crash` to `<data_dir>/crash/pending-launcher-crash.json` (best-effort, never panics).
pub fn write_pending_crash(data_dir: &Path, crash: &PendingLauncherCrash) -> std::io::Result<()> {
    write_json_atomic(&pending_crash_path(data_dir), crash)
}

/// Records a non-panic fatal launcher error (e.g. Slint window initialization or event-loop error)
/// so the next launch prompts the user to send the salvaged crash report (#474).
pub fn record_fatal_error(data_dir: &Path, stage: &str, message: &str) {
    log_launcher_line(&format!("FATAL [{stage}]: {message}"));
    let home = telemetry::active_user_home();
    let user = telemetry::active_user_name();
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let crumb = build_panic_breadcrumb(
        stage,
        None,
        message,
        &bt,
        home.as_deref(),
        user.as_deref(),
        &[],
    );
    let _ = write_pending_crash(data_dir, &crumb);
}

/// Installs the global `std::panic::set_hook` that writes a redacted panic breadcrumb to
/// `<data_dir>/crash/pending-launcher-crash.json` and appends to `launcher.log` before chaining
/// to the previous panic hook (#474).
pub fn install_panic_hook(data_dir: PathBuf) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_owned()
        };
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let thread = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_owned();
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let home = telemetry::active_user_home();
        let user = telemetry::active_user_name();
        let crumb = build_panic_breadcrumb(
            &thread,
            location.as_deref(),
            &payload,
            &bt,
            home.as_deref(),
            user.as_deref(),
            &[],
        );
        let _ = write_pending_crash(&data_dir, &crumb);
        log_launcher_line(&format!(
            "PANIC on thread '{}' ({}): {}",
            crumb.thread,
            crumb.location.as_deref().unwrap_or("unknown location"),
            crumb.payload
        ));
        prev(info);
    }));
}

/// Writes or updates `<data_dir>/crash/active-session.json` for the current process (#474).
pub fn write_active_session_sentinel(data_dir: &Path, phase: &str) {
    let _lock = SENTINEL_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sentinel = ActiveSessionSentinel {
        pid: std::process::id(),
        started_at: now_iso_utc(),
        app_version: env!("CARGO_PKG_VERSION").to_owned(),
        phase: phase.to_owned(),
    };
    let _ = write_json_atomic(&active_session_path(data_dir), &sentinel);
}

/// Updates the `phase` field of `<data_dir>/crash/active-session.json` if the sentinel already
/// exists, belongs to the current PID, and `ActiveSessionGuard` has not begun clean-exit teardown
/// (#474, #478).
pub fn update_active_session_phase_if_owned(data_dir: &Path, phase: &str) {
    // INVARIANT (#478): Serialize phase updates with `ActiveSessionGuard::drop` so detached
    // warm/launch threads cannot resurrect `active-session.json` after clean-exit removal.
    if !SESSION_GUARD_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let _lock = SENTINEL_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !SESSION_GUARD_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let path = active_session_path(data_dir);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return;
    };
    if let Ok(mut sentinel) = serde_json::from_str::<ActiveSessionSentinel>(&raw)
        && sentinel.pid == std::process::id()
    {
        sentinel.phase = phase.to_owned();
        let _ = write_json_atomic(&path, &sentinel);
    }
}

/// Removes `<data_dir>/crash/active-session.json` on clean exit if it belongs to the current PID
/// (or is unreadable) (#474).
pub fn remove_active_session_sentinel(data_dir: &Path) {
    let _lock = SENTINEL_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = active_session_path(data_dir);
    let owned_by_self = match std::fs::read_to_string(&path) {
        Ok(raw) => serde_json::from_str::<ActiveSessionSentinel>(&raw)
            .map(|s| s.pid == std::process::id())
            .unwrap_or(true),
        Err(_) => return,
    };
    if owned_by_self {
        let _ = std::fs::remove_file(&path);
    }
}

/// RAII guard that writes `active-session.json` on startup and removes it on clean exit (#474).
pub struct ActiveSessionGuard {
    data_dir: PathBuf,
}

impl ActiveSessionGuard {
    /// Marks this launcher process as active in `<data_dir>/crash/active-session.json`.
    pub fn enter(data_dir: PathBuf) -> Self {
        {
            let _lock = SENTINEL_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            SESSION_GUARD_ACTIVE.store(true, Ordering::Release);
            let sentinel = ActiveSessionSentinel {
                pid: std::process::id(),
                started_at: now_iso_utc(),
                app_version: env!("CARGO_PKG_VERSION").to_owned(),
                phase: "launcher".to_owned(),
            };
            let _ = write_json_atomic(&active_session_path(&data_dir), &sentinel);
        }
        Self { data_dir }
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        log_launcher_line("boxon-gui exiting cleanly");
        let _lock = SENTINEL_IO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SESSION_GUARD_ACTIVE.store(false, Ordering::Release);
        let path = active_session_path(&self.data_dir);
        let owned_by_self = match std::fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<ActiveSessionSentinel>(&raw)
                .map(|s| s.pid == std::process::id())
                .unwrap_or(true),
            Err(_) => false,
        };
        if owned_by_self {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Returns `true` if `pid` currently refers to a live OS process (#474, #478).
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        // INVARIANT (#478): Reject `pid > i32::MAX` so casting to `libc::pid_t` never wraps
        // negative (e.g. `kill(-1, 0)` probing all signalable processes).
        let Ok(raw_pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        if raw_pid <= 0 {
            return false;
        }
        // SAFETY: `kill(raw_pid, 0)` with `raw_pid > 0` checks existence without delivering a signal.
        let rc = unsafe { libc::kill(raw_pid, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        // SAFETY: `OpenProcess` with `PROCESS_QUERY_LIMITED_INFORMATION` returns null or a valid handle.
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let mut exit_code: u32 = 0;
        // SAFETY: `handle` is valid and `exit_code` is writable.
        let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        // SAFETY: `handle` was returned by `OpenProcess`.
        unsafe { CloseHandle(handle) };
        ok != 0 && exit_code == STILL_ACTIVE as u32
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// Runs startup crash recovery against the host's `live_log_dir()` and real OS PID table (#474).
pub fn salvage_pending_crash(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    update_channel: &str,
) -> Option<SalvagedCrashReport> {
    salvage_pending_crash_with(
        snap,
        data_dir,
        &crate::runner::live_log_dir(),
        update_channel,
        is_pid_alive,
    )
}

/// Pure, testable startup crash recovery (#474).
///
/// Inspects `<data_dir>/crash/pending-launcher-crash.json` and
/// `<data_dir>/crash/active-session.json` (using `pid_alive` to distinguish a dead crashed
/// instance from a live sibling instance). When a previous crash or unclean exit is found,
/// snapshots `live_log_dir/vk.log`, `<data_dir>/logs/last-session.log`,
/// `<data_dir>/logs/launcher.log`, and the crash/sentinel metadata into a redacted local
/// `kind = "crash"` report in `reports_dir(data_dir)` and clears the consumed markers.
pub fn salvage_pending_crash_with<F>(
    snap: &CaptureSnapshot,
    data_dir: &Path,
    live_log_dir: &Path,
    update_channel: &str,
    pid_alive: F,
) -> Option<SalvagedCrashReport>
where
    F: Fn(u32) -> bool,
{
    let pending_path = pending_crash_path(data_dir);
    let sentinel_path = active_session_path(data_dir);

    let pending_raw = std::fs::read_to_string(&pending_path).ok();
    let sentinel_raw = std::fs::read_to_string(&sentinel_path).ok();

    let (is_panic, reason, crash_header) = if let Some(raw) = pending_raw {
        let _ = std::fs::remove_file(&pending_path);
        // If an active-session sentinel was left by the crashing process (dead PID), consume it too.
        if let Some(ref sraw) = sentinel_raw {
            let stale = serde_json::from_str::<ActiveSessionSentinel>(sraw)
                .map(|s| !pid_alive(s.pid))
                .unwrap_or(true);
            if stale {
                let _ = std::fs::remove_file(&sentinel_path);
            }
        }
        match serde_json::from_str::<PendingLauncherCrash>(&raw) {
            Ok(crumb) => {
                let loc = crumb
                    .location
                    .as_deref()
                    .map(|l| format!(" at {l}"))
                    .unwrap_or_default();
                let reason = format!(
                    "Launcher panic on thread '{}'{loc}: {}",
                    crumb.thread, crumb.payload
                );
                let header = format!(
                    "=== launcher-crash (panic) ===\ntimestamp: {}\napp_version: {}\nos/arch: {}/{}\npid: {}\nthread: {}\nlocation: {}\npayload: {}\n\n--- backtrace ---\n{}",
                    crumb.timestamp,
                    crumb.app_version,
                    crumb.os,
                    crumb.arch,
                    crumb.pid,
                    crumb.thread,
                    crumb.location.as_deref().unwrap_or("unknown"),
                    crumb.payload,
                    crumb.backtrace
                );
                (true, reason, header)
            }
            Err(_) => (
                true,
                "Launcher crashed (unreadable panic breadcrumb).".to_owned(),
                format!("=== launcher-crash (raw) ===\n{raw}"),
            ),
        }
    } else {
        let sraw = sentinel_raw?;
        match serde_json::from_str::<ActiveSessionSentinel>(&sraw) {
            Ok(sentinel) => {
                // INVARIANT (#478): Startup salvage runs before `ActiveSessionGuard::enter`, so
                // a sentinel bearing our own PID can only be OS PID reuse from a crashed prior
                // instance — never a live sibling launcher.
                if sentinel.pid != std::process::id() && pid_alive(sentinel.pid) {
                    // Another live `boxon-gui` instance owns this sentinel — do not salvage.
                    return None;
                }
                let _ = std::fs::remove_file(&sentinel_path);
                let reason = format!(
                    "Launcher terminated unexpectedly during '{}' phase (stale pid {}, v{}).",
                    sentinel.phase, sentinel.pid, sentinel.app_version
                );
                let header = format!(
                    "=== launcher-crash (unclean exit sentinel) ===\nstarted_at: {}\napp_version: {}\npid: {} (not running)\nphase: {}",
                    sentinel.started_at, sentinel.app_version, sentinel.pid, sentinel.phase
                );
                (false, reason, header)
            }
            Err(_) => {
                let _ = std::fs::remove_file(&sentinel_path);
                (
                    false,
                    "Launcher terminated unexpectedly (corrupt session sentinel).".to_owned(),
                    format!("=== launcher-crash (corrupt sentinel) ===\n{sraw}"),
                )
            }
        }
    };

    let home = telemetry::active_user_home();
    let user = telemetry::active_user_name();
    let extras = telemetry::collect_redaction_tokens(snap);

    let launcher_tail =
        telemetry::read_tail_text(&launcher_log_path(data_dir), 24 * 1024);
    let last_session_tail =
        telemetry::read_tail_text(&last_session_log_path(data_dir), MAX_SESSION_LOG_BYTES);

    // INVARIANT (#478): Budget salvaged sections explicitly so a large `last-session.log` never
    // truncates the leading panic/sentinel `crash_header` or `launcher.log` out of `session_log`.
    let clean_header_full = telemetry::sanitize_telemetry_text(
        &crash_header,
        home.as_deref(),
        user.as_deref(),
        &extras,
    );
    let header_cap = MAX_SESSION_LOG_BYTES / 2;
    let clean_header = if clean_header_full.len() > header_cap {
        let mut end = header_cap;
        while end > 0 && !clean_header_full.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}\n... [header truncated]", &clean_header_full[..end])
    } else {
        clean_header_full
    };

    let mut sections = Vec::new();
    let mut used = clean_header.len();
    sections.push(clean_header);

    if let Some(ref llog) = launcher_tail
        && !llog.trim().is_empty()
    {
        let clean_llog = telemetry::sanitize_telemetry_text(
            llog.trim_end(),
            home.as_deref(),
            user.as_deref(),
            &extras,
        );
        let llog_budget = (24 * 1024).min(MAX_SESSION_LOG_BYTES.saturating_sub(used + 32));
        if llog_budget > 0 {
            let trimmed = telemetry::truncate_tail_bytes(&clean_llog, llog_budget);
            let block = format!("=== launcher.log ===\n{trimmed}");
            used = used.saturating_add(block.len() + 2);
            sections.push(block);
        }
    }

    if let Some(ref slog) = last_session_tail
        && !slog.trim().is_empty()
    {
        let clean_slog = telemetry::sanitize_telemetry_text(
            slog.trim_end(),
            home.as_deref(),
            user.as_deref(),
            &extras,
        );
        let slog_budget = MAX_SESSION_LOG_BYTES.saturating_sub(used + 32);
        if slog_budget > 0 {
            let trimmed = telemetry::truncate_tail_bytes(&clean_slog, slog_budget);
            sections.push(format!("=== last-session.log ===\n{trimmed}"));
        }
    }

    let combined_clean = sections.join("\n\n");

    let mut report = telemetry::build_report_from_snapshot_in(
        snap,
        live_log_dir,
        update_channel,
        "crash",
        &reason,
        "",
        true,
        false,
        true,
        &extras,
    );
    report.session.exit_kind = if is_panic {
        "LauncherPanic".to_owned()
    } else {
        "LauncherCrash".to_owned()
    };
    report.logs.session_log = Some(combined_clean);
    if report.logs.vk_log.is_none()
        && let Some(vk_raw) =
            telemetry::read_tail_text(&live_log_dir.join("vk.log"), MAX_VK_LOG_BYTES)
    {
        report.logs.vk_log = Some(telemetry::truncate_tail_bytes(
            &telemetry::sanitize_telemetry_text(&vk_raw, home.as_deref(), user.as_deref(), &extras),
            MAX_VK_LOG_BYTES,
        ));
    }

    let report_id = report.local_id.clone();
    let summary = report.summary.clone();
    if let Err(err) = telemetry::save_local_report(data_dir, &report) {
        eprintln!("[boxon-gui] could not persist salvaged crash report: {err}");
        return None;
    }

    Some(SalvagedCrashReport {
        report_id,
        reason: summary,
        is_panic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GlobalConfig;
    use crate::gpu::HardwareReport;
    use crate::library::DiscoveryReport;
    use crate::runner::LaunchStatus;

    fn test_snapshot(data_dir: &Path) -> CaptureSnapshot {
        let cfg = GlobalConfig {
            data_dir: data_dir.display().to_string(),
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
            launch_status: LaunchStatus::Idle,
            session_logs: Vec::new(),
            connected_controllers: Vec::new(),
        }
    }

    #[test]
    fn panic_breadcrumb_serializes_and_redacts_home_and_tokens_474() {
        let extras = vec!["SecretTitle".to_owned(), "/mnt/games/SecretTitle".to_owned()];
        let crumb = build_panic_breadcrumb(
            "main",
            Some("/home/alice/dev/boxon/apps/boxon-gui/src/main.rs:42:9"),
            "panic opening /home/alice/SecretTitle/game.exe for alice",
            "0: boxon_gui::main at /home/alice/src/main.rs:42\n1: /mnt/games/SecretTitle/bin.exe",
            Some("/home/alice"),
            Some("alice"),
            &extras,
        );
        let json = serde_json::to_string_pretty(&crumb).expect("serialize breadcrumb");
        let parsed: PendingLauncherCrash =
            serde_json::from_str(&json).expect("deserialize breadcrumb");
        assert_eq!(parsed.thread, "main");
        assert!(!json.contains("/home/alice"), "home leaked: {json}");
        assert!(!json.contains("alice"), "username leaked: {json}");
        assert!(!json.contains("SecretTitle"), "title token leaked: {json}");
        assert!(!json.contains("game.exe"), "non-boxon exe leaked: {json}");
    }

    #[test]
    fn stale_pid_sentinel_triggers_salvage_while_live_pid_does_not_474() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let live_dir = tmp.path().join("live");
        std::fs::create_dir_all(&live_dir).unwrap();
        std::fs::write(live_dir.join("vk.log"), "vkback: VK_ERROR_DEVICE_LOST\n").unwrap();

        let sentinel = ActiveSessionSentinel {
            pid: 999_991,
            started_at: "2026-12-15T10:00:00Z".to_owned(),
            app_version: "0.16.3".to_owned(),
            phase: "running".to_owned(),
        };
        write_json_atomic(&active_session_path(&data_dir), &sentinel).unwrap();

        let snap = test_snapshot(&data_dir);

        // Live PID must NOT trigger salvage or consume the sentinel.
        let live_res = salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| true);
        assert!(live_res.is_none(), "live PID must not trigger crash salvage");
        assert!(
            active_session_path(&data_dir).exists(),
            "live PID sentinel must remain intact"
        );

        // Dead PID MUST trigger salvage and consume the sentinel.
        let dead_res =
            salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| false)
                .expect("dead PID must trigger salvage");
        assert!(!dead_res.is_panic);
        assert!(
            !active_session_path(&data_dir).exists(),
            "stale sentinel must be cleared after salvage"
        );
        let saved = telemetry::load_local_report(&telemetry::reports_dir(&data_dir), &dead_res.report_id)
            .expect("saved crash report");
        assert_eq!(saved.kind, "crash");
        assert_eq!(saved.session.exit_kind, "LauncherCrash");
        assert!(saved.session.auto_prompted);
        assert!(
            saved
                .logs
                .vk_log
                .as_deref()
                .unwrap_or("")
                .contains("VK_ERROR_DEVICE_LOST")
        );
        assert!(
            saved
                .logs
                .session_log
                .as_deref()
                .unwrap_or("")
                .contains("unclean exit sentinel")
        );
    }

    #[test]
    fn startup_salvage_preserves_all_logs_before_subsequent_launch_overwrites_vk_log_474() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let live_dir = tmp.path().join("live");
        std::fs::create_dir_all(logs_dir(&data_dir)).unwrap();
        std::fs::create_dir_all(&live_dir).unwrap();

        // Populate pre-crash logs and panic breadcrumb.
        std::fs::write(
            live_dir.join("vk.log"),
            "vkback: pre-crash marker 0xDEAD\n",
        )
        .unwrap();
        std::fs::write(
            launcher_log_path(&data_dir),
            "[2026-12-15T10:00:00Z] launcher init ok\n",
        )
        .unwrap();
        {
            let mut sw = SessionLogWriter::create(&data_dir).expect("session log writer");
            sw.write_line("[boxon] child stdout before crash");
        }
        let crumb = build_panic_breadcrumb(
            "ui-main",
            Some("apps/boxon-gui/src/ui_controller.rs:100:5"),
            "simulated UI panic",
            "0: boxon_gui::ui_controller::tick",
            None,
            None,
            &[],
        );
        write_pending_crash(&data_dir, &crumb).unwrap();

        let snap = test_snapshot(&data_dir);
        let salvaged =
            salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| false)
                .expect("panic salvage");
        assert!(salvaged.is_panic);
        assert!(
            !pending_crash_path(&data_dir).exists(),
            "pending panic breadcrumb must be consumed"
        );

        // Simulate a subsequent launch overwriting vk.log and last-session.log.
        std::fs::write(live_dir.join("vk.log"), "vkback: brand new session\n").unwrap();
        {
            let mut sw = SessionLogWriter::create(&data_dir).expect("new session log");
            sw.write_line("[boxon] brand new child output");
        }

        // The salvaged report in reports_dir must still retain the pre-crash logs verbatim.
        let saved = telemetry::load_local_report(&telemetry::reports_dir(&data_dir), &salvaged.report_id)
            .expect("load salvaged report");
        assert_eq!(saved.kind, "crash");
        assert_eq!(saved.session.exit_kind, "LauncherPanic");
        let vk = saved.logs.vk_log.as_deref().unwrap_or("");
        let sess = saved.logs.session_log.as_deref().unwrap_or("");
        assert!(vk.contains("pre-crash marker 0xDEAD"), "vk.log lost: {vk}");
        assert!(!vk.contains("brand new session"));
        assert!(sess.contains("simulated UI panic"), "panic missing: {sess}");
        assert!(sess.contains("boxon_gui::ui_controller::tick"), "bt missing: {sess}");
        assert!(sess.contains("launcher init ok"), "launcher.log missing: {sess}");
        assert!(
            sess.contains("child stdout before crash"),
            "last-session.log missing: {sess}"
        );
    }

    #[test]
    fn active_session_guard_removes_sentinel_on_clean_drop_474() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        {
            let _guard = ActiveSessionGuard::enter(data_dir.clone());
            assert!(
                active_session_path(&data_dir).exists(),
                "sentinel must exist while guard is held"
            );
        }
        assert!(
            !active_session_path(&data_dir).exists(),
            "sentinel must be removed on clean guard drop"
        );
    }

    #[test]
    fn salvage_preserves_crash_header_and_launcher_log_when_last_session_exceeds_128kib_478() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let live_dir = tmp.path().join("live");
        std::fs::create_dir_all(logs_dir(&data_dir)).unwrap();
        std::fs::create_dir_all(&live_dir).unwrap();

        std::fs::write(
            launcher_log_path(&data_dir),
            "[2026-12-15T10:00:00Z] launcher important marker\n",
        )
        .unwrap();
        // Write >200 KiB of last-session.log (exceeding MAX_SESSION_LOG_BYTES = 128 KiB).
        let big_line = format!("[boxon] {}\n", "x".repeat(200));
        let mut big_session = big_line.repeat(1100);
        big_session.push_str("[boxon] FINAL_SESSION_CRASH_LINE\n");
        std::fs::write(last_session_log_path(&data_dir), &big_session).unwrap();

        let crumb = build_panic_breadcrumb(
            "ui-main",
            Some("apps/boxon-gui/src/main.rs:42:1"),
            "UNIQUE_PANIC_HEADER_478",
            "0: boxon_gui::unique_bt_frame_478",
            None,
            None,
            &[],
        );
        write_pending_crash(&data_dir, &crumb).unwrap();

        let snap = test_snapshot(&data_dir);
        let salvaged =
            salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| false)
                .expect("panic salvage");
        let saved =
            telemetry::load_local_report(&telemetry::reports_dir(&data_dir), &salvaged.report_id)
                .expect("load salvaged");
        let sess = saved.logs.session_log.as_deref().unwrap_or("");
        assert!(sess.contains("UNIQUE_PANIC_HEADER_478"), "crash header dropped!");
        assert!(sess.contains("unique_bt_frame_478"), "backtrace dropped!");
        assert!(sess.contains("launcher important marker"), "launcher.log dropped!");
        assert!(sess.contains("FINAL_SESSION_CRASH_LINE"), "last-session.log tail dropped!");
        assert!(sess.len() <= MAX_SESSION_LOG_BYTES + 256);
    }

    #[test]
    fn bounded_writer_rolls_tail_and_preserves_crash_end_478() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("last-session.log");
        let mut w = BoundedFileWriter::create(&path, 512).expect("writer");
        for i in 0..80 {
            w.write_line(&format!("line-{i:03} padding-payload-0123456789"));
        }
        w.write_line("FINAL_FATAL_ABORT_MARKER_478");
        drop(w);
        let text = std::fs::read_to_string(&path).expect("read rolled log");
        assert!(text.len() <= 512, "rolled log exceeded cap: {}", text.len());
        assert!(
            text.contains("FINAL_FATAL_ABORT_MARKER_478"),
            "crash-time tail must survive rolling: {text}"
        );
        assert!(
            !text.contains("line-000"),
            "oldest lines should have been rolled out"
        );
    }

    #[test]
    fn sentinel_pid_reuse_and_invalid_pid_and_drop_no_resurrect_478() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let live_dir = tmp.path().join("live");
        std::fs::create_dir_all(&live_dir).unwrap();

        // 1. `is_pid_alive` rejects 0 and > i32::MAX without wrapping to negative pid_t.
        assert!(!is_pid_alive(0));
        #[cfg(unix)]
        assert!(!is_pid_alive(u32::MAX));

        // 2. Stale sentinel bearing std::process::id() (OS PID reuse) MUST still be salvaged.
        let reused = ActiveSessionSentinel {
            pid: std::process::id(),
            started_at: "2026-12-15T00:00:00Z".to_owned(),
            app_version: "0.16.4".to_owned(),
            phase: "launch".to_owned(),
        };
        write_json_atomic(&active_session_path(&data_dir), &reused).unwrap();
        let snap = test_snapshot(&data_dir);
        let salvaged =
            salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| true)
                .expect("PID-reused sentinel must be salvaged before ActiveSessionGuard::enter");
        assert!(!salvaged.is_panic);
        assert!(!active_session_path(&data_dir).exists());

        // 3. After ActiveSessionGuard drops, detached phase updates must not resurrect sentinel.
        {
            let _guard = ActiveSessionGuard::enter(data_dir.clone());
            update_active_session_phase_if_owned(&data_dir, "warm");
            let raw = std::fs::read_to_string(active_session_path(&data_dir)).unwrap();
            assert!(raw.contains("\"warm\""));
        }
        assert!(!active_session_path(&data_dir).exists());
        update_active_session_phase_if_owned(&data_dir, "launch");
        assert!(
            !active_session_path(&data_dir).exists(),
            "phase update after clean guard drop must not resurrect active-session.json"
        );
    }

    #[test]
    fn deferred_salvage_redacts_library_child_folder_and_resanitizes_on_load_478() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let data_dir = tmp.path().join("data");
        let live_dir = tmp.path().join("live");
        let lib_root = tmp.path().join("MyLibrary");
        let title_dir = lib_root.join("SecretSampleTitleFolder");
        std::fs::create_dir_all(&title_dir).unwrap();
        std::fs::create_dir_all(logs_dir(&data_dir)).unwrap();
        std::fs::create_dir_all(&live_dir).unwrap();

        std::fs::write(
            last_session_log_path(&data_dir),
            format!("[boxon] cmd: {}/game.exe\n", title_dir.display()),
        )
        .unwrap();
        let crumb = build_panic_breadcrumb(
            "main",
            None,
            "boom in SecretSampleTitleFolder",
            "",
            None,
            None,
            &[],
        );
        write_pending_crash(&data_dir, &crumb).unwrap();

        // Snapshot with empty `library.entries` (matching `AppCore::new_deferred`).
        let mut snap = test_snapshot(&data_dir);
        snap.cfg.library_root = lib_root.display().to_string();
        let salvaged =
            salvage_pending_crash_with(&snap, &data_dir, &live_dir, "stable", |_| false)
                .expect("salvage");
        let saved =
            telemetry::load_local_report(&telemetry::reports_dir(&data_dir), &salvaged.report_id)
                .expect("load salvaged");
        let sess = saved.logs.session_log.as_deref().unwrap_or("");
        assert!(
            !sess.contains("SecretSampleTitleFolder"),
            "child folder under library_root leaked into salvaged report: {sess}"
        );
    }
}

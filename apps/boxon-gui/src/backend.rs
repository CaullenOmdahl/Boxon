//! Pure-Rust launcher state, hardware/update orchestration, and supervised child execution (#339).
//!
//! # Ownership and data flow
//!
//! * [`AppCore`] owns persistent configuration (`boxon-gui.toml`, `overlay.conf`), library discovery,
//!   hardware reports, shader warm/launch state, and update/telemetry coordination without depending on
//!   any GUI toolkit or runtime.
//! * Long-running operations (Vulkan GPU probe, update check/install, shader warming, and child game
//!   execution with [`OverlayShm`] + [`overlay_worker`]) run on dedicated background threads and notify
//!   the UI thread through [`SessionEvent`] callbacks.
//!
//! # Threading
//!
//! Mutexes are held strictly across short in-memory updates — never across filesystem walks, Vulkan
//! probes, HTTP I/O, or subprocess waits.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;

/// Thread ID of the Slint UI event-loop thread, registered by `main` (#376).
/// Used by [`AppCore::refresh_hardware`] to assert slow Wine/Vulkan probes never run on the UI thread.
static UI_EVENT_LOOP_THREAD: OnceLock<ThreadId> = OnceLock::new();

/// Records the current thread as the Slint UI event-loop thread so blocking probes can assert
/// they are never invoked synchronously from UI callbacks (#376).
pub fn register_ui_event_loop_thread() {
    let _ = UI_EVENT_LOOP_THREAD.set(std::thread::current().id());
}

/// Returns `true` if the caller is running on the registered Slint UI event-loop thread (#376).
pub fn is_on_ui_event_loop_thread() -> bool {
    UI_EVENT_LOOP_THREAD
        .get()
        .is_some_and(|id| *id == std::thread::current().id())
}

use boxon_formats::overlay_shm::OverlayShm;
use boxon_ui::StatusTone;
use serde::{Deserialize, Serialize};

use crate::config::{
    EffectiveConfig, GlobalConfig, effective_overlay_config, load_global_config,
    load_title_override, save_global_config, write_overlay_conf,
};
use crate::desktop::sanitize_home_in_text;
use crate::gpu::{
    AutoTuneReport, HardwareReport, MeasuredGpuProbe, SessionTuneSuggestion, TuneGoal,
    detect_hardware, probe_gpu_throughput_with_progress, probe_system_profile,
    recommend_settings_measured, resolve_selected_gpu, suggest_from_session,
};
use crate::library::{DiscoveryReport, TitleEntry, discover_library};
use crate::presets::{self, PortablePreset, PresetOrigin};
use crate::runner::{
    LaunchController, LaunchPlan, LaunchStatus, RuntimeProbe, WarmProgress, check_x11_display,
    ensure_live_log_dir, live_log_dir, parse_progress_line, plan_needs_host_x11,
    proton_prefix_ready, run_isolated_child_streaming,
};
use crate::runtime_installer::{
    ManagedRuntimeStatus, RuntimeInstallProgress, detect_runtime_status,
    install_runtime_from_repo_sync, managed_runtime_dir, runtime_repo,
};
use crate::telemetry::{
    self, CaptureSnapshot, CaptureTitle, MAX_VK_LOG_BYTES, SessionMetrics, SessionReportReadyEvent,
    parse_vk_log_metrics, resolve_reports_base_dir,
};
use crate::updater::{
    self, CURRENT_VERSION, InstallUpdateResult, UpdateChannel, UpdateCheckDto,
    UpdateProgressEvent, check_for_updates_pure, detect_install_kind, install_update_pure,
    rollback_update, update_repo,
};

/// Asynchronous events emitted by [`AppCore`] background tasks to refresh the Slint UI.
#[derive(Debug, Clone)]
pub enum SessionEvent {
    LaunchStatusChanged,
    WarmProgressChanged,
    GameStarted,
    GameFinished {
        report: Option<SessionReportReadyEvent>,
    },
    Notice {
        tone: StatusTone,
        message: String,
    },
    OverlayConfigChanged,
}

/// Callback sink invoked from background threads when state changes.
pub type EventSink = Arc<dyn Fn(SessionEvent) + Send + Sync>;

/// Executes an async HTTP/update future on an isolated single-threaded Tokio runtime.
pub fn block_on_http<F: Future>(fut: F) -> Result<F::Output, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("Failed initializing async HTTP runtime: {e}"))?;
    Ok(rt.block_on(fut))
}

/// Cache key for [`AppCore::is_title_shader_ready`] preserving Rule 10 `WarmStamp` parity (#377, #433, #538).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShaderReadyCacheKey {
    root_dir: PathBuf,
    runtime_path: String,
    wine_path: String,
    launch_mode: String,
    backend: String,
    aniso: String,
    rt_enabled: bool,
    hw_rt: bool,
    hw_rt_lift: String,
    gpu_selector: String,
    cache_dir: String,
    shader_store: String,
    live_cache: String,
    pipeline_cache: String,
    translate_dir_override: String,
    dxil_probe_override: String,
    vk_store_mtime_secs: u64,
    translate_dir_mtime_secs: u64,
    dxil_probe_mtime_secs: u64,
    stamp_mtime_secs: Option<u64>,
    stamp_len: Option<u64>,
}

/// Shared application core owned by the Slint launcher controller (`ui_controller.rs`).
pub struct AppCore {
    pub config_dir: PathBuf,
    pub global_cfg: Mutex<GlobalConfig>,
    pub report: Mutex<DiscoveryReport>,
    pub hardware: Mutex<HardwareReport>,
    pub measured_probe: Mutex<Option<MeasuredGpuProbe>>,
    pub last_metrics: Mutex<Option<SessionMetrics>>,
    pub session_suggestion: Mutex<Option<SessionTuneSuggestion>>,
    pub update_check: Mutex<Option<UpdateCheckDto>>,
    pub update_installed: Mutex<Option<(String, bool)>>,
    pub update_status: Mutex<(String, StatusTone)>,
    pub launch_state: Arc<Mutex<LaunchStatus>>,
    pub launch_ctrl: Arc<LaunchController>,
    pub warm_progress: Arc<Mutex<WarmProgress>>,
    pub skip_warm: Arc<AtomicBool>,
    pub user_stopped: Arc<AtomicBool>,
    pub session_logs: Arc<Mutex<Vec<String>>>,
    /// Durable file tee for active child stdout/stderr (`<data_dir>/logs/last-session.log`) (#474).
    pub session_log_writer: Arc<Mutex<Option<crate::crash::SessionLogWriter>>>,
    /// Salvaged crash report recovered on startup before any launch can overwrite logs (#474).
    pending_salvaged_crash: Mutex<Option<crate::crash::SalvagedCrashReport>>,
    /// Set while the self-updater is downloading or installing a release so `launch_title` and
    /// `warm_title` cannot race with runtime binary replacement (`#326`).
    pub updating: Arc<AtomicBool>,
    /// Current Linux Wine/Proton runtime availability (`#373`).
    pub runtime_status: Mutex<ManagedRuntimeStatus>,
    /// Set while the managed Linux Wine/Proton runtime installer is running (`#373`).
    pub runtime_installing: Arc<AtomicBool>,
    /// Cooperative cancel signal for an in-flight managed runtime installation (`#373`).
    pub runtime_install_cancel: Arc<AtomicBool>,
    pub selected_title_id: Mutex<Option<String>>,
    /// Per-title shader readiness cache keyed by Rule 10 `WarmStamp` inputs + stamp metadata (#377).
    shader_ready_cache: Mutex<HashMap<String, (ShaderReadyCacheKey, bool)>>,
    /// Backup directory name queued from the in-game Quick Menu to restore once the title exits (#381).
    pending_overlay_restore: Mutex<Option<String>>,
}

impl AppCore {
    /// Initializes configuration synchronously without blocking startup on Wine GPU probes or
    /// recursive library walks; [`crate::ui_controller::GuiController`] runs both on background
    /// threads right after the window is shown (#376).
    pub fn new_deferred() -> Self {
        Self::new_with_dirs_deferred(default_config_dir())
    }

    /// Initializes an [`AppCore`] rooted at `config_dir` without running hardware probes or
    /// recursive library discovery (#376).
    pub fn new_with_dirs_deferred(config_dir: PathBuf) -> Self {
        let mut global_cfg =
            load_global_config(&config_dir.join("boxon-gui.toml")).unwrap_or_default();
        if global_cfg.data_dir.is_empty() {
            global_cfg.data_dir = default_data_dir().display().to_string();
        }
        Self {
            config_dir,
            global_cfg: Mutex::new(global_cfg),
            report: Mutex::new(DiscoveryReport::default()),
            hardware: Mutex::new(HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            }),
            measured_probe: Mutex::new(None),
            last_metrics: Mutex::new(None),
            session_suggestion: Mutex::new(None),
            update_check: Mutex::new(None),
            update_installed: Mutex::new(None),
            update_status: Mutex::new(("Up to date".to_owned(), StatusTone::Ok)),
            launch_state: Arc::new(Mutex::new(LaunchStatus::Idle)),
            launch_ctrl: Arc::new(LaunchController::default()),
            warm_progress: Arc::new(Mutex::new(WarmProgress::default())),
            skip_warm: Arc::new(AtomicBool::new(false)),
            user_stopped: Arc::new(AtomicBool::new(false)),
            session_logs: Arc::new(Mutex::new(Vec::new())),
            session_log_writer: Arc::new(Mutex::new(None)),
            pending_salvaged_crash: Mutex::new(None),
            updating: Arc::new(AtomicBool::new(false)),
            runtime_status: Mutex::new(if cfg!(windows) {
                ManagedRuntimeStatus::NotApplicable
            } else {
                ManagedRuntimeStatus::Missing
            }),
            runtime_installing: Arc::new(AtomicBool::new(false)),
            runtime_install_cancel: Arc::new(AtomicBool::new(false)),
            selected_title_id: Mutex::new(None),
            shader_ready_cache: Mutex::new(HashMap::new()),
            pending_overlay_restore: Mutex::new(None),
        }
    }

    /// Initializes an [`AppCore`] rooted at `config_dir` (allowing tests to skip slow live probes).
    #[cfg(test)]
    pub fn new_with_dirs(config_dir: PathBuf, skip_hw_probe: bool) -> Self {
        let mut global_cfg =
            load_global_config(&config_dir.join("boxon-gui.toml")).unwrap_or_default();
        if global_cfg.data_dir.is_empty() {
            global_cfg.data_dir = default_data_dir().display().to_string();
        }
        let lib_root = PathBuf::from(&global_cfg.library_root);
        let data_path = PathBuf::from(&global_cfg.data_dir);
        let hardware = if skip_hw_probe {
            HardwareReport {
                gpus: Vec::new(),
                selected_gpu: None,
                checks: Vec::new(),
                hdr10: None,
            }
        } else {
            detect_hardware(
                (!global_cfg.runtime_path.is_empty()).then(|| Path::new(&global_cfg.runtime_path)),
                (!global_cfg.wine_path.is_empty()).then(|| Path::new(&global_cfg.wine_path)),
                &lib_root,
                &data_path,
                (!global_cfg.gpu_selector.trim().is_empty())
                    .then_some(global_cfg.gpu_selector.as_str()),
            )
        };
        let report = if global_cfg.library_root.is_empty() {
            DiscoveryReport::default()
        } else {
            discover_library(&lib_root)
        };
        let first_id = report.entries.first().map(|e| e.title_id.clone());
        Self {
            config_dir,
            global_cfg: Mutex::new(global_cfg),
            report: Mutex::new(report),
            hardware: Mutex::new(hardware),
            measured_probe: Mutex::new(None),
            last_metrics: Mutex::new(None),
            session_suggestion: Mutex::new(None),
            update_check: Mutex::new(None),
            update_installed: Mutex::new(None),
            update_status: Mutex::new(("Up to date".to_owned(), StatusTone::Ok)),
            launch_state: Arc::new(Mutex::new(LaunchStatus::Idle)),
            launch_ctrl: Arc::new(LaunchController::default()),
            warm_progress: Arc::new(Mutex::new(WarmProgress::default())),
            skip_warm: Arc::new(AtomicBool::new(false)),
            user_stopped: Arc::new(AtomicBool::new(false)),
            session_logs: Arc::new(Mutex::new(Vec::new())),
            session_log_writer: Arc::new(Mutex::new(None)),
            pending_salvaged_crash: Mutex::new(None),
            updating: Arc::new(AtomicBool::new(false)),
            runtime_status: Mutex::new(if cfg!(windows) {
                ManagedRuntimeStatus::NotApplicable
            } else {
                ManagedRuntimeStatus::Missing
            }),
            runtime_installing: Arc::new(AtomicBool::new(false)),
            runtime_install_cancel: Arc::new(AtomicBool::new(false)),
            selected_title_id: Mutex::new(first_id),
            shader_ready_cache: Mutex::new(HashMap::new()),
            pending_overlay_restore: Mutex::new(None),
        }
    }

    /// Runs startup crash recovery against the host's `live_log_dir()` before any warm/game
    /// launch or `launcher.log` rotation can overwrite pre-crash logs (#474).
    pub fn salvage_pending_crash_on_startup(&self) {
        let snap = self.snapshot_for_telemetry();
        let data_dir = self.data_dir();
        let channel = snap.cfg.update_channel.clone();
        let salvaged = crate::crash::salvage_pending_crash(&snap, &data_dir, &channel);
        *self
            .pending_salvaged_crash
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = salvaged;
    }

    /// Testable variant of [`Self::salvage_pending_crash_on_startup`] accepting an isolated
    /// `live_log_dir` and PID liveness predicate (#474).
    #[cfg(test)]
    pub fn salvage_pending_crash_in(
        &self,
        live_log_dir: &Path,
        pid_alive: impl Fn(u32) -> bool,
    ) {
        let snap = self.snapshot_for_telemetry();
        let data_dir = self.data_dir();
        let channel = snap.cfg.update_channel.clone();
        let salvaged = crate::crash::salvage_pending_crash_with(
            &snap,
            &data_dir,
            live_log_dir,
            &channel,
            pid_alive,
        );
        *self
            .pending_salvaged_crash
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = salvaged;
    }

    /// Takes the salvaged startup crash report so `GuiController` can prompt the user immediately
    /// on first open (#474).
    pub fn take_salvaged_crash(&self) -> Option<crate::crash::SalvagedCrashReport> {
        self.pending_salvaged_crash
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Creates/truncates `<data_dir>/logs/last-session.log` when a new warm or game launch begins
    /// (never during startup, so startup crash salvage preserves the previous session's log) (#474).
    fn reset_session_log_file(&self) {
        let data_dir = self.data_dir();
        *self
            .session_log_writer
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = crate::crash::SessionLogWriter::create(&data_dir);
    }

    /// Toggles a deferred backup restore queued from the in-game Quick Menu (#381).
    /// Returns `true` if `dir_name` is now queued, or `false` if it was cancelled.
    pub fn toggle_pending_overlay_restore(&self, dir_name: &str) -> bool {
        let mut slot = self
            .pending_overlay_restore
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.as_deref() == Some(dir_name) {
            *slot = None;
            false
        } else {
            *slot = Some(dir_name.to_owned());
            true
        }
    }

    /// Returns the backup directory currently queued for restore on game exit (#381).
    pub fn pending_overlay_restore(&self) -> Option<String> {
        self.pending_overlay_restore
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Drains any backup directory queued for restore on game exit (#381).
    pub fn take_pending_overlay_restore(&self) -> Option<String> {
        self.pending_overlay_restore
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    pub fn data_dir(&self) -> PathBuf {
        let cfg = self.global_cfg.lock().unwrap_or_else(|e| e.into_inner());
        resolve_reports_base_dir(&cfg)
    }

    pub fn cache_dir(&self) -> PathBuf {
        let cfg = self.global_cfg.lock().unwrap_or_else(|e| e.into_inner());
        resolve_cache_dir(&cfg.cache_dir)
    }

    pub fn config(&self) -> GlobalConfig {
        self.global_cfg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Resolves the active session's [`EffectiveConfig`] by applying the selected title's
    /// [`TitleOverrideConfig`] (if any) on top of `cfg`.
    pub fn effective_config_for_selected(&self, cfg: &GlobalConfig) -> EffectiveConfig {
        let ov = self.selected_title().and_then(|t| {
            load_title_override(&self.config_dir.join("titles"), &t.title_id).ok()
        });
        EffectiveConfig::resolve(cfg, ov.as_ref())
    }

    /// Normalizes, writes `boxon-gui.toml`, and syncs `overlay.conf` using
    /// [`effective_overlay_config`] for the active/selected title so per-title overrides and
    /// PortWatch locks are never clobbered mid-session by Quick Menu edits (`#443`, Rule 10).
    pub fn save_and_sync_overlay_for_active_session(
        &self,
        mut cfg: GlobalConfig,
    ) -> Result<GlobalConfig, String> {
        cfg.migrate();
        let config_path = self.config_dir.join("boxon-gui.toml");
        save_global_config(&config_path, &cfg).map_err(|e| e.to_string())?;
        let eff = self.effective_config_for_selected(&cfg);
        let overlay_cfg = effective_overlay_config(&cfg, &eff);
        // INVARIANT (#380, #443): surface overlay.conf write errors and preserve active
        // PortWatch / per-title overrides when writing `overlay.conf` from Quick Menu.
        write_overlay_conf(&self.config_dir, &overlay_cfg)
            .map_err(|e| format!("Could not write overlay.conf: {e}"))?;
        *self.global_cfg.lock().unwrap_or_else(|e| e.into_inner()) = cfg.clone();
        self.invalidate_shader_ready_cache();
        Ok(cfg)
    }

    /// Normalizes, writes `boxon-gui.toml` and `overlay.conf`, and stores `cfg`.
    pub fn save_and_sync_overlay(&self, mut cfg: GlobalConfig) -> Result<GlobalConfig, String> {
        cfg.migrate();
        let config_path = self.config_dir.join("boxon-gui.toml");
        save_global_config(&config_path, &cfg).map_err(|e| e.to_string())?;
        // INVARIANT (#380): surface overlay.conf write errors instead of discarding them so
        // callers never show a success toast when runtime config failed to persist.
        write_overlay_conf(&self.config_dir, &cfg)
            .map_err(|e| format!("Could not write overlay.conf: {e}"))?;
        *self.global_cfg.lock().unwrap_or_else(|e| e.into_inner()) = cfg.clone();
        self.invalidate_shader_ready_cache();
        Ok(cfg)
    }

    /// Clears cached per-title shader readiness results so the next query recomputes `WarmStamp`.
    pub fn invalidate_shader_ready_cache(&self) {
        self.shader_ready_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn find_title(&self, title_id: &str) -> Option<TitleEntry> {
        self.report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .iter()
            .find(|e| e.title_id == title_id)
            .cloned()
    }

    pub fn selected_title(&self) -> Option<TitleEntry> {
        let report = self.report.lock().unwrap_or_else(|e| e.into_inner());
        let selected = self
            .selected_title_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        selected
            .as_deref()
            .and_then(|id| report.entries.iter().find(|e| e.title_id == id))
            .or_else(|| report.entries.first())
            .cloned()
    }

    pub fn is_title_shader_ready(&self, title: &TitleEntry) -> bool {
        let cfg = self.config();
        let ov = load_title_override(&self.config_dir.join("titles"), &title.title_id).ok();
        let eff = EffectiveConfig::resolve(&cfg, ov.as_ref());
        let overlay_cfg = effective_overlay_config(&cfg, &eff);
        let stamp_path = warm_stamp_path(&self.config_dir, &title.title_id, overlay_cfg.rt_enabled);
        let stamp_meta = std::fs::metadata(&stamp_path).ok();
        // INVARIANT (#433, #538, Rule 10): derive `hw_rt`, `VKB_*`/`BOXON_HW_RT_LIFT` overrides,
        // and translator binary mtimes identically to `LaunchPlan::build_warm_and_run_commands` so
        // Library readiness matches warm/launch even after rebuilding tools while the GUI stays open.
        let (hw_rt, plan_env) = crate::runner::warm_stamp_env_overrides();
        let rt_override =
            (!cfg.runtime_path.is_empty()).then(|| Path::new(cfg.runtime_path.as_str()));
        let wine_override = (!cfg.wine_path.is_empty()).then(|| Path::new(cfg.wine_path.as_str()));
        let vk_store = RuntimeProbe::find_runtime_for_mode(
            rt_override,
            wine_override,
            eff.launch_mode.eq_ignore_ascii_case("diagnostic"),
        )
        .ok()
        .and_then(|r| r.vk_store_bin);
        let vk_store_mtime_secs = vk_store.as_deref().map_or(0, file_mtime_secs);
        let translate_dir_mtime_secs =
            tool_mtime_secs(vk_store.as_deref(), "translate-dir", "VKB_TRANSLATE_DIR", &plan_env);
        let dxil_probe_mtime_secs =
            tool_mtime_secs(vk_store.as_deref(), "dxil-probe", "VKB_DXIL_PROBE", &plan_env);
        let key = ShaderReadyCacheKey {
            root_dir: title.root_dir.clone(),
            runtime_path: cfg.runtime_path.clone(),
            wine_path: cfg.wine_path.clone(),
            launch_mode: eff.launch_mode.clone(),
            backend: eff.backend.clone(),
            aniso: overlay_cfg.aniso.clone(),
            rt_enabled: overlay_cfg.rt_enabled,
            hw_rt,
            hw_rt_lift: env_override_value(&plan_env, "BOXON_HW_RT_LIFT"),
            gpu_selector: cfg.gpu_selector.clone(),
            cache_dir: eff.cache_dir.clone(),
            shader_store: env_override_value(&plan_env, "VKB_SHADER_STORE"),
            live_cache: env_override_value(&plan_env, "VKB_LIVE_CACHE"),
            pipeline_cache: env_override_value(&plan_env, "VKB_PIPELINE_CACHE"),
            translate_dir_override: env_override_value(&plan_env, "VKB_TRANSLATE_DIR"),
            dxil_probe_override: env_override_value(&plan_env, "VKB_DXIL_PROBE"),
            vk_store_mtime_secs,
            translate_dir_mtime_secs,
            dxil_probe_mtime_secs,
            stamp_mtime_secs: stamp_meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs()),
            stamp_len: stamp_meta.as_ref().map(std::fs::Metadata::len),
        };
        // INVARIANT (#377): Reuse cached shader readiness when all Rule 10 WarmStamp inputs
        // and the stamp file's metadata are unchanged, avoiding depth-4 directory walks on the UI thread.
        if let Some((cached_key, ready)) = self
            .shader_ready_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&title.title_id)
            && *cached_key == key
        {
            return *ready;
        }
        let scan_dir = resolve_shader_scan_dir(&title.root_dir);
        let stamp = compute_warm_stamp(
            &scan_dir,
            vk_store.as_deref(),
            &eff.backend,
            &overlay_cfg.aniso,
            overlay_cfg.rt_enabled,
            hw_rt,
            &cfg.gpu_selector,
            &eff.cache_dir,
            &plan_env,
        );
        let ready = is_warm_stamp_current(&self.config_dir, &title.title_id, &stamp);
        self.shader_ready_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(title.title_id.clone(), (key, ready));
        ready
    }

    pub fn snapshot_for_telemetry(&self) -> CaptureSnapshot {
        let cfg = self.config();
        let detected_pads = crate::controllers::controllers_detect(
            String::new(),
            Some(cfg.controller.input_backend.as_str().to_owned()),
        )
        .devices
        .into_iter()
        .map(|d| d.name)
        .filter(|n| !n.trim().is_empty())
        .collect();
        CaptureSnapshot {
            cfg,
            hw: self
                .hardware
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            library: self
                .report
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            launch_status: self
                .launch_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            session_logs: self
                .session_logs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            // INVARIANT (#443): Populate detected controller labels as a baseline fallback so
            // Quick Menu reports (which do not go through `UiController`'s gamepad poll) still
            // include connected hardware when available.
            connected_controllers: detected_pads,
        }
    }

    pub fn rescan_library(&self, root: String) -> Result<DiscoveryReport, String> {
        let mut cfg = self.config();
        cfg.library_root = root.clone();
        self.save_and_sync_overlay(cfg)?;
        let report = discover_library(Path::new(&root));
        if let Some(first) = report.entries.first() {
            let mut sel = self
                .selected_title_id
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if sel
                .as_deref()
                .is_none_or(|id| !report.entries.iter().any(|e| e.title_id == id))
            {
                *sel = Some(first.title_id.clone());
            }
        }
        *self.report.lock().unwrap_or_else(|e| e.into_inner()) = report.clone();
        self.invalidate_shader_ready_cache();
        Ok(report)
    }

    pub fn refresh_hardware(&self) -> HardwareReport {
        // INVARIANT (#376): `detect_hardware` spawns Wine/Proton (`boxon config --gpu-json`) and
        // must never execute synchronously on the Slint UI event-loop thread.
        debug_assert!(
            !is_on_ui_event_loop_thread(),
            "INVARIANT (#376): refresh_hardware() must not be called on the UI event-loop thread"
        );
        let cfg = self.config();
        let hw = detect_hardware(
            (!cfg.runtime_path.is_empty()).then(|| Path::new(&cfg.runtime_path)),
            (!cfg.wine_path.is_empty()).then(|| Path::new(&cfg.wine_path)),
            Path::new(&cfg.library_root),
            Path::new(&cfg.data_dir),
            (!cfg.gpu_selector.trim().is_empty()).then_some(cfg.gpu_selector.as_str()),
        );
        *self.hardware.lock().unwrap_or_else(|e| e.into_inner()) = hw.clone();
        self.refresh_runtime_status();
        hw
    }

    /// Re-probes host Linux Wine/Proton runtime status (`#373`).
    pub fn refresh_runtime_status(&self) -> ManagedRuntimeStatus {
        let cfg = self.config();
        let override_wine = (!cfg.wine_path.is_empty()).then(|| PathBuf::from(&cfg.wine_path));
        let status = detect_runtime_status(override_wine.as_deref());
        *self
            .runtime_status
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = status.clone();
        status
    }

    /// Requests cooperative cancellation of any active managed runtime installation (`#373`).
    pub fn cancel_runtime_install(&self) {
        self.runtime_install_cancel.store(true, Ordering::Relaxed);
    }

    /// Downloads, verifies, extracts, and atomically installs the recommended Linux Boxon RADV
    /// Proton runtime into `~/.local/share/boxon-proton/proton-custom/`, then immediately
    /// refreshes runtime and hardware discovery without requiring a launcher restart (`#373`).
    pub fn install_managed_runtime_sync(
        &self,
        on_progress: impl FnMut(RuntimeInstallProgress),
    ) -> Result<(String, PathBuf), String> {
        if cfg!(windows) {
            return Err("Managed Linux Wine/Proton runtime is not required on Windows.".to_owned());
        }
        if self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_active()
        {
            return Err("Stop the running game before installing the runtime.".to_owned());
        }
        if self
            .runtime_installing
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err("Runtime installation is already in progress.".to_owned());
        }
        self.runtime_install_cancel.store(false, Ordering::Relaxed);

        struct ResetFlag(Arc<AtomicBool>);
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let _reset = ResetFlag(Arc::clone(&self.runtime_installing));

        let target_dir = managed_runtime_dir().ok_or_else(|| {
            "Could not resolve HOME directory for ~/.local/share/boxon-proton/proton-custom/."
                .to_owned()
        })?;
        let repo = runtime_repo();
        let cancel = Arc::clone(&self.runtime_install_cancel);
        let result = install_runtime_from_repo_sync(&repo, &target_dir, cancel, on_progress)?;

        // Clear any stale explicit wine_path override so the newly installed managed runtime is
        // immediately selected by `RuntimeProbe::find_runtime_for_mode` (#373).
        let mut cfg = self.config();
        if !cfg.wine_path.is_empty() {
            cfg.wine_path.clear();
            let _ = self.save_and_sync_overlay(cfg);
        }

        // Refresh runtime & hardware discovery immediately (no restart required).
        self.refresh_runtime_status();
        self.refresh_hardware();
        Ok(result)
    }

    /// Re-reads the latest live config, merges only Auto-Tune's recommended fields, saves the
    /// `"Measured"` (or `"Hardware Quick-Check"` when unmeasured) preset, and persists the merged config.
    pub(crate) fn finalize_measured_auto_tune(
        &self,
        profile: &crate::gpu::SystemProfile,
        probe: MeasuredGpuProbe,
        goal: TuneGoal,
    ) -> Result<(AutoTuneReport, MeasuredGpuProbe, PortablePreset), String> {
        // INVARIANT (#380): re-read current config after the multi-second probe finishes so
        // concurrent edits made in System or Tune survive Auto-Tune completion.
        let latest_cfg = self.config();
        let report = recommend_settings_measured(&latest_cfg, profile, &probe, goal);

        let (preset_name, preset_origin) = if probe.measured {
            ("Measured", PresetOrigin::Measured)
        } else {
            ("Hardware Quick-Check", PresetOrigin::Yours)
        };
        let saved_preset = presets::save_user_preset(
            &self.config_dir,
            preset_name,
            &report.config,
            preset_origin,
        )
        .map_err(|e| e.to_string())?;
        let mut final_cfg = report.config.clone();
        presets::apply_preset(&mut final_cfg, &saved_preset);
        let final_cfg = self.save_and_sync_overlay(final_cfg)?;
        *self
            .session_suggestion
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;

        Ok((
            AutoTuneReport {
                config: final_cfg,
                ..report
            },
            probe,
            saved_preset,
        ))
    }

    fn resolve_hardware_for_tune(&self) -> HardwareReport {
        let cfg = self.config();
        let preferred_gpu =
            (!cfg.gpu_selector.trim().is_empty()).then_some(cfg.gpu_selector.as_str());
        let mut hw = self
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if hw.gpus.is_empty() {
            hw = detect_hardware(
                (!cfg.runtime_path.is_empty()).then(|| Path::new(&cfg.runtime_path)),
                (!cfg.wine_path.is_empty()).then(|| Path::new(&cfg.wine_path)),
                Path::new(&cfg.library_root),
                Path::new(&cfg.data_dir),
                preferred_gpu,
            );
        }
        hw.selected_gpu = resolve_selected_gpu(&hw.gpus, preferred_gpu);
        *self.hardware.lock().unwrap_or_else(|e| e.into_inner()) = hw.clone();
        hw
    }

    /// Runs an instantaneous hardware/VRAM quick-check (no GPU benchmark) and applies conservative
    /// heuristic settings labeled `"Hardware Quick-Check"` (#483).
    pub fn run_hardware_quick_check(
        &self,
        goal: TuneGoal,
        display_hint: Option<(u32, u32, u32)>,
    ) -> Result<(AutoTuneReport, MeasuredGpuProbe, PortablePreset), String> {
        let hw = self.resolve_hardware_for_tune();
        let probe = MeasuredGpuProbe::default();
        *self
            .measured_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(probe.clone());
        let profile = probe_system_profile(&hw, display_hint);
        self.finalize_measured_auto_tune(&profile, probe, goal)
    }

    /// Runs the multi-stage headless Vulkan GPU benchmark + settings recommendation while streaming
    /// stage progress strings to `on_progress`, saves the `"Measured"` preset, and applies it (#339, #483).
    pub fn run_measured_auto_tune_with_progress(
        &self,
        goal: TuneGoal,
        display_hint: Option<(u32, u32, u32)>,
        on_progress: impl FnMut(&str),
    ) -> Result<(AutoTuneReport, MeasuredGpuProbe, PortablePreset), String> {
        let hw = self.resolve_hardware_for_tune();
        let probe = probe_gpu_throughput_with_progress(hw.selected_gpu.as_deref(), on_progress);
        *self
            .measured_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(probe.clone());

        let profile = probe_system_profile(&hw, display_hint);
        self.finalize_measured_auto_tune(&profile, probe, goal)
    }

    /// Runs the multi-stage headless Vulkan GPU benchmark + settings recommendation without progress
    /// callbacks (#339, #483).
    #[allow(dead_code)] // Convenience wrapper for headless/test callers
    pub fn run_measured_auto_tune(
        &self,
        goal: TuneGoal,
        display_hint: Option<(u32, u32, u32)>,
    ) -> Result<(AutoTuneReport, MeasuredGpuProbe, PortablePreset), String> {
        self.run_measured_auto_tune_with_progress(goal, display_hint, |_| {})
    }

    pub fn clear_shader_cache(&self) -> Result<(usize, u64, String), String> {
        let resolved = self.cache_dir();
        let path_str = resolved.display().to_string();
        let (files, bytes) = clear_shader_cache_dir(&resolved)?;
        clear_all_warm_stamps(&self.config_dir);
        self.invalidate_shader_ready_cache();
        Ok((files, bytes, path_str))
    }

    pub fn build_diagnostics(&self) -> String {
        let cfg = self.config();
        let hw = self
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let report = self
            .report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let launch = self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let mut lines = vec![
            format!("Boxon Launcher Diagnostics (v{CURRENT_VERSION})"),
            format!("OS / Arch: {} / {}", std::env::consts::OS, std::env::consts::ARCH),
            format!("Update Channel: {}", cfg.update_channel),
            format!(
                "Render Scale: {:.2} | FPS Limit: {}",
                cfg.render_scale,
                if cfg.fps_title_native {
                    "Game default".to_owned()
                } else if cfg.fps_limit == 0 {
                    "Unlimited (0)".to_owned()
                } else {
                    cfg.fps_limit.to_string()
                }
            ),
            format!("Active GPU: {}", hw.active_gpu_name()),
            format!("Library Games: {}", report.entries.len()),
            format!("Last Session State: {}", launch.display_label()),
            String::new(),
            "Detected Graphics Adapters:".to_owned(),
        ];
        for g in &hw.gpus {
            lines.push(format!(
                "- {} [{}] (usable={}): {}",
                g.name, g.kind, g.usable, g.detail
            ));
        }
        lines.push(String::new());
        lines.push("Readiness Checks:".to_owned());
        for c in &hw.checks {
            let tag = if c.ok { "OK" } else { "ISSUE" };
            lines.push(format!("- [{tag}] {}: {}", c.label, c.why));
        }
        let home_env = std::env::var("HOME")
            .ok()
            .or_else(|| std::env::var("USERPROFILE").ok());
        sanitize_home_in_text(&lines.join("\n"), home_env.as_deref())
    }

    pub fn check_updates_sync(&self, force: bool) -> Result<UpdateCheckDto, String> {
        let cfg = self.config();
        let channel = UpdateChannel::parse(&cfg.update_channel);
        let skipped = if cfg.skipped_update_version.trim().is_empty() {
            Vec::new()
        } else {
            vec![cfg.skipped_update_version.clone()]
        };
        let kind = detect_install_kind();
        let repo = update_repo();
        let dto = block_on_http(check_for_updates_pure(
            channel,
            CURRENT_VERSION,
            &skipped,
            force,
            &kind,
            &repo,
        ))??;
        *self.update_check.lock().unwrap_or_else(|e| e.into_inner()) = Some(dto.clone());
        let status = if dto.update_available {
            (
                format!("Update ready: {} ({})", dto.latest_version, dto.channel.as_str()),
                StatusTone::Info,
            )
        } else if let Some(ref reason) = dto.disabled_reason {
            (reason.clone(), StatusTone::Info)
        } else {
            (format!("Up to date (v{CURRENT_VERSION})"), StatusTone::Ok)
        };
        *self.update_status.lock().unwrap_or_else(|e| e.into_inner()) = status;
        Ok(dto)
    }

    pub fn install_update_sync(
        &self,
        mut on_progress: impl FnMut(UpdateProgressEvent),
    ) -> Result<InstallUpdateResult, String> {
        let cfg = self.config();
        let channel = UpdateChannel::parse(&cfg.update_channel);
        let kind = detect_install_kind();
        let repo = update_repo();
        let data_dir = self.data_dir();
        let launch_state = Arc::clone(&self.launch_state);
        let res = block_on_http(install_update_pure(
            channel,
            CURRENT_VERSION,
            &kind,
            &repo,
            &data_dir,
            &self.updating,
            move || {
                launch_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_active()
            },
            &mut on_progress,
        ))??;
        if res.applied {
            *self
                .update_installed
                .lock()
                .unwrap_or_else(|e| e.into_inner()) =
                Some((res.version.clone(), res.restart_required));
            *self.update_status.lock().unwrap_or_else(|e| e.into_inner()) =
                (res.message.clone(), StatusTone::Ok);
        }
        Ok(res)
    }

    pub fn rollback_update_sync(&self) -> Result<String, String> {
        let kind = detect_install_kind();
        let data_dir = self.data_dir();
        let replaced = rollback_update(&data_dir, &kind)?;
        let mut cfg = self.config();
        let mut skipped = if cfg.skipped_update_version.trim().is_empty() {
            Vec::new()
        } else {
            vec![cfg.skipped_update_version.clone()]
        };
        updater::record_skipped_version(&mut skipped, &replaced);
        cfg.skipped_update_version = skipped.last().cloned().unwrap_or(replaced.clone());
        self.save_and_sync_overlay(cfg)?;
        Ok(replaced)
    }

    pub fn trigger_diagnostic_capture() -> Result<String, String> {
        let dir = ensure_live_log_dir()
            .map_err(|e| format!("Could not create {}: {e}", live_log_dir().display()))?;
        std::fs::write(dir.join("shot.req"), b"\n")
            .map_err(|e| format!("Could not arm frame screenshot: {e}"))?;
        std::fs::write(dir.join("shot.trace"), b"\n")
            .map_err(|e| format!("Could not arm list trace: {e}"))?;
        Ok(format!(
            "Armed next-frame screenshot & draw trace in {}/.",
            dir.display()
        ))
    }

    /// Removes any armed `shot.req` and `shot.trace` files from `dir` (ignoring missing files).
    pub fn clear_diagnostic_capture_in_dir(dir: &Path) {
        let _ = std::fs::remove_file(dir.join("shot.req"));
        let _ = std::fs::remove_file(dir.join("shot.trace"));
    }

    /// Removes any armed `shot.req` and `shot.trace` files from [`live_log_dir`].
    pub fn clear_diagnostic_capture() {
        Self::clear_diagnostic_capture_in_dir(&live_log_dir());
    }

    pub fn stop_active(&self) {
        self.skip_warm.store(false, Ordering::Release);
        self.user_stopped.store(true, Ordering::Release);
        self.launch_ctrl.request_stop();
    }

    pub fn skip_warm_to_launch(&self) {
        self.skip_warm.store(true, Ordering::Release);
        self.launch_ctrl.request_stop();
    }

    /// Runs offline shader & pipeline preparation for `title_id` on a background thread.
    pub fn warm_title_async(
        self: &Arc<Self>,
        title_id: String,
        on_event: EventSink,
    ) -> Result<(), String> {
        if self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_active()
        {
            return Err("Stop or wait for the active process before preparing shaders.".to_owned());
        }
        let entry = self
            .find_title(&title_id)
            .ok_or_else(|| "Select a game in Library first.".to_owned())?;
        if !entry.root_dir.is_dir() {
            return Err(format!(
                "Game folder for {} is no longer available ({}). Reconnect the drive or rescan Library.",
                entry.display_name,
                entry.root_dir.display()
            ));
        }
        let exe = entry
            .executable
            .clone()
            .unwrap_or_else(|| entry.root_dir.join("game.exe"));

        let cfg = self.config();
        #[cfg(windows)]
        crate::gpu::check_windows_vc_redist()?;
        // INVARIANT (#532, #538): Enforce the unsupported selected-GPU guard in `warm_title_async`
        // too so standalone shader preparation fails fast before spawning `vk-store`.
        if !cfg.gpu_selector.trim().is_empty() {
            let hw_gpus = self
                .hardware
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .gpus
                .clone();
            crate::gpu::validate_selected_gpu(&hw_gpus, Some(cfg.gpu_selector.as_str()))?;
        }
        let scan_dir = resolve_shader_scan_dir(&entry.root_dir);
        let rt_override =
            (!cfg.runtime_path.is_empty()).then(|| Path::new(cfg.runtime_path.as_str()));
        let wine_override = (!cfg.wine_path.is_empty()).then(|| Path::new(cfg.wine_path.as_str()));
        let ov = load_title_override(&self.config_dir.join("titles"), &entry.title_id).ok();
        let eff = EffectiveConfig::resolve(&cfg, ov.as_ref());
        let runtime = RuntimeProbe::find_runtime_for_mode(
            rt_override,
            wine_override,
            eff.launch_mode.eq_ignore_ascii_case("diagnostic"),
        )
        .map_err(|e| e.to_string())?;
        let overlay_cfg = effective_overlay_config(&cfg, &eff);
        write_overlay_conf(&self.config_dir, &overlay_cfg)
            .map_err(|e| format!("Could not write overlay.conf: {e}"))?;
        let mut plan = LaunchPlan::build_warm_and_run_commands(&runtime, &exe, Some(&scan_dir), &eff);
        let expected_stamp = compute_warm_stamp(
            &scan_dir,
            runtime.vk_store_bin.as_deref(),
            &eff.backend,
            &overlay_cfg.aniso,
            overlay_cfg.rt_enabled,
            plan_hw_rt(&plan),
            &cfg.gpu_selector,
            &eff.cache_dir,
            &plan.env,
        );
        let already_seeded =
            is_warm_stamp_current(&self.config_dir, &entry.title_id, &expected_stamp);
        if already_seeded {
            prune_already_seeded_plan(&mut plan);
        }

        {
            let mut lg = self.launch_state.lock().unwrap_or_else(|e| e.into_inner());
            if lg.is_active() {
                return Err(
                    "Stop or wait for the active process before preparing shaders.".to_owned(),
                );
            }
            if self.updating.load(Ordering::Acquire) {
                return Err(
                    "An update is currently being installed; wait for it to finish before preparing shaders."
                        .to_owned(),
                );
            }
            if self.runtime_installing.load(Ordering::Acquire) {
                return Err(
                    "The Boxon runtime is currently being installed; wait for it to finish before preparing shaders."
                        .to_owned(),
                );
            }
            *lg = LaunchStatus::Warming;
        }

        self.skip_warm.store(false, Ordering::Release);
        self.user_stopped.store(false, Ordering::Release);
        self.launch_ctrl.reset();
        self.reset_session_log_file();
        crate::crash::update_active_session_phase_if_owned(&self.data_dir(), "warming");
        let initial_stage = if already_seeded {
            "Checking for new pipelines…"
        } else {
            "Scanning game files…"
        };
        *self.warm_progress.lock().unwrap_or_else(|e| e.into_inner()) =
            WarmProgress::start(&entry.display_name, initial_stage);
        on_event(SessionEvent::WarmProgressChanged);
        on_event(SessionEvent::LaunchStatusChanged);

        let core = Arc::clone(self);
        let title_name = entry.display_name;
        let title_id_stamp = entry.title_id;
        std::thread::spawn(move || {
            let (res, summary) = if plan.warm_cmd.is_some() || !plan.pipeline_steps.is_empty() {
                run_warm_pipeline(
                    &plan,
                    &core.launch_ctrl,
                    &core.warm_progress,
                    &core.session_logs,
                    &core.session_log_writer,
                    &on_event,
                )
            } else {
                let ok = LaunchStatus::Exited(0);
                let msg = "Shaders and pipelines are already ready.".to_owned();
                finalize_warm_progress(&core.warm_progress, &ok, msg.clone());
                on_event(SessionEvent::WarmProgressChanged);
                (ok, msg)
            };
            finish_warm_title_result(
                &core,
                title_id_stamp,
                &title_name,
                Some(&expected_stamp),
                res,
                summary,
                &on_event,
            );
            crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "launcher");
        });

        Ok(())
    }

    /// Launches `title_id` under process-group / Job-Object supervision and spawns the in-game
    /// offscreen Slint overlay compositor (`OverlayShm`) (#339).
    pub fn launch_title_async(
        self: &Arc<Self>,
        title_id: String,
        warm_first: bool,
        monitor_size: Option<(u32, u32)>,
        on_event: EventSink,
    ) -> Result<(), String> {
        if self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_active()
        {
            return Err("Stop the current session before launching another.".to_owned());
        }
        let entry = self
            .find_title(&title_id)
            .ok_or_else(|| "Select a valid title before launching.".to_owned())?;
        if !entry.root_dir.is_dir() {
            return Err(format!(
                "Game folder for {} is no longer available ({}). Reconnect the drive or rescan Library.",
                entry.display_name,
                entry.root_dir.display()
            ));
        }
        let exe = entry
            .executable
            .clone()
            .ok_or_else(|| format!("No executable was found for {}.", entry.display_name))?;
        if !exe.is_file() {
            return Err(format!(
                "Executable for {} is no longer available ({}). Reconnect the drive or rescan Library.",
                entry.display_name,
                exe.display()
            ));
        }

        let cfg = self.config();
        let rt_override =
            (!cfg.runtime_path.is_empty()).then(|| Path::new(cfg.runtime_path.as_str()));
        let wine_override = (!cfg.wine_path.is_empty()).then(|| Path::new(cfg.wine_path.as_str()));
        let ov = load_title_override(&self.config_dir.join("titles"), &entry.title_id).ok();
        let mut eff = EffectiveConfig::resolve(&cfg, ov.as_ref());
        eff.prompt_style_file = crate::controllers::prompt_style_path(&self.config_dir)
            .display()
            .to_string();
        let runtime = RuntimeProbe::find_runtime_for_mode(
            rt_override,
            wine_override,
            eff.launch_mode.eq_ignore_ascii_case("diagnostic"),
        )
        .map_err(|e| e.to_string())?;
        eff.monitor_size = monitor_size;
        let overlay_cfg = effective_overlay_config(&cfg, &eff);
        write_overlay_conf(&self.config_dir, &overlay_cfg)
            .map_err(|e| format!("Could not write overlay.conf: {e}"))?;
        // INVARIANT (#379): clear any leftover shot.req / shot.trace before every launch so
        // stale report requests never trigger an unwanted capture or draw trace in a normal session.
        if let Ok(dir) = ensure_live_log_dir() {
            Self::clear_diagnostic_capture_in_dir(&dir);
        }
        let scan_dir = resolve_shader_scan_dir(&entry.root_dir);
        let shaders_opt = warm_first.then_some(scan_dir.as_path());
        let mut plan = LaunchPlan::build_warm_and_run_commands(&runtime, &exe, shaders_opt, &eff);
        if plan_needs_host_x11(&plan, &runtime) {
            check_x11_display(std::env::var("DISPLAY").ok().as_deref())?;
        }
        #[cfg(windows)]
        crate::gpu::check_windows_vc_redist()?;
        // INVARIANT (#532): Fail fast before spawning `vk-store` when the user's explicit
        // `gpu_selector` targets an adapter reported as `usable == false`.
        if !cfg.gpu_selector.trim().is_empty() {
            let hw_gpus = self
                .hardware
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .gpus
                .clone();
            crate::gpu::validate_selected_gpu(&hw_gpus, Some(cfg.gpu_selector.as_str()))?;
        }
        let pending_stamp = warm_first.then(|| {
            compute_warm_stamp(
                &scan_dir,
                runtime.vk_store_bin.as_deref(),
                &eff.backend,
                &overlay_cfg.aniso,
                overlay_cfg.rt_enabled,
                plan_hw_rt(&plan),
                &cfg.gpu_selector,
                &eff.cache_dir,
                &plan.env,
            )
        });
        let already_seeded = pending_stamp
            .as_ref()
            .is_some_and(|st| is_warm_stamp_current(&self.config_dir, &entry.title_id, st));
        if already_seeded {
            prune_already_seeded_plan(&mut plan);
        }

        let has_warm = plan.warm_cmd.is_some() || !plan.pipeline_steps.is_empty();
        let has_bootstrap = plan.prefix_bootstrap.is_some();
        let initial = if has_warm || has_bootstrap {
            LaunchStatus::Warming
        } else {
            LaunchStatus::Running
        };
        {
            // INVARIANT (#326): Check `updating` under `launch_state` mutex so `install_update`
            // cannot slip between checking `is_active()` and starting binary replacement.
            let mut lg = self.launch_state.lock().unwrap_or_else(|e| e.into_inner());
            if self.updating.load(Ordering::Acquire) {
                return Err(
                    "An update is currently being installed; wait for it to finish before launching."
                        .to_owned(),
                );
            }
            if self.runtime_installing.load(Ordering::Acquire) {
                return Err(
                    "The Boxon runtime is currently being installed; wait for it to finish before launching."
                        .to_owned(),
                );
            }
            if lg.is_active() {
                return Err("Stop the current session before launching another.".to_owned());
            }
            *lg = initial.clone();
        }

        self.skip_warm.store(false, Ordering::Release);
        self.user_stopped.store(false, Ordering::Release);
        self.launch_ctrl.reset();
        self.session_logs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.reset_session_log_file();
        crate::crash::update_active_session_phase_if_owned(
            &self.data_dir(),
            if has_warm || has_bootstrap {
                "warming"
            } else {
                "running"
            },
        );
        push_session_log(
            &self.session_logs,
            &self.session_log_writer,
            &format!("[boxon] cmd: {}", plan.run_cmd.join(" ")),
        );
        if has_warm || has_bootstrap {
            let initial_stage = if has_bootstrap {
                "Preparing Wine prefix\u{2026}"
            } else if already_seeded {
                "Checking for new pipelines…"
            } else {
                "Scanning game files…"
            };
            *self.warm_progress.lock().unwrap_or_else(|e| e.into_inner()) =
                WarmProgress::start(&entry.display_name, initial_stage);
            on_event(SessionEvent::WarmProgressChanged);
        }
        on_event(SessionEvent::LaunchStatusChanged);

        let core = Arc::clone(self);
        let compat_data_dir = runtime.compat_data_path.clone();
        std::thread::spawn(move || {
            run_launch_session(
                core,
                entry,
                exe,
                compat_data_dir,
                plan,
                pending_stamp,
                has_warm,
                on_event,
            );
        });
        Ok(())
    }
}

struct OverlayShmCleanup {
    path: PathBuf,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl Drop for OverlayShmCleanup {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_launch_session(
    core: Arc<AppCore>,
    entry: TitleEntry,
    exe: PathBuf,
    compat_data_dir: Option<PathBuf>,
    mut plan: LaunchPlan,
    pending_stamp: Option<WarmStamp>,
    has_warm: bool,
    on_event: EventSink,
) {
    let capture_title = || CaptureTitle {
        name: Some(entry.display_name.as_str()),
        root: Some(entry.root_dir.as_path()),
        exe: Some(exe.as_path()),
    };

    if let Some(ref dir) = compat_data_dir {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Some((_, prefix)) = plan.env.iter().find(|(k, _)| k == "WINEPREFIX")
        && let Some(parent) = Path::new(prefix).parent()
    {
        let _ = std::fs::create_dir_all(parent);
    }

    if let Some(ref step) = plan.prefix_bootstrap {
        push_session_log(
            &core.session_logs,
            &core.session_log_writer,
            &format!("[boxon] {}: {}", step.label, step.cmd.join(" ")),
        );
        let logs_cb = Arc::clone(&core.session_logs);
        let writer_cb = Arc::clone(&core.session_log_writer);
        let (prog, args) = step.cmd.split_first().expect("bootstrap command");
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let (mut res, _) = run_isolated_child_streaming(
            Path::new(prog),
            &arg_refs,
            &step.env,
            None,
            &core.launch_ctrl,
            move |line| push_session_log(&logs_cb, &writer_cb, line),
        );
        if matches!(res, LaunchStatus::Exited(0))
            && let Some(ref compat) = compat_data_dir
            && !proton_prefix_ready(compat)
        {
            res = LaunchStatus::Failed(format!(
                "Proton did not create a Wine prefix in {}.",
                compat.display()
            ));
        }
        if matches!(res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
            finalize_warm_progress(&core.warm_progress, &res, String::new());
            *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
            crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "launcher");
            on_event(SessionEvent::WarmProgressChanged);
            on_event(SessionEvent::LaunchStatusChanged);
            let report = finish_telemetry(&core, capture_title(), &res);
            on_event(SessionEvent::GameFinished { report });
            return;
        }
    }

    if has_warm {
        let (warm_res, _) = run_warm_pipeline(
            &plan,
            &core.launch_ctrl,
            &core.warm_progress,
            &core.session_logs,
            &core.session_log_writer,
            &on_event,
        );
        if matches!(warm_res, LaunchStatus::Stopped)
            && core.skip_warm.swap(false, Ordering::AcqRel)
        {
            core.launch_ctrl.reset();
            core.user_stopped.store(false, Ordering::Release);
        } else if matches!(warm_res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
            *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = warm_res.clone();
            crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "launcher");
            on_event(SessionEvent::LaunchStatusChanged);
            let report = finish_telemetry(&core, capture_title(), &warm_res);
            on_event(SessionEvent::GameFinished { report });
            return;
        } else if matches!(warm_res, LaunchStatus::Exited(0))
            && let Some(ref stamp) = pending_stamp
        {
            let _ = save_warm_stamp(&core.config_dir, &entry.title_id, stamp);
        }
    }

    // Create the per-session shared-memory panel transport (with a per-session nonce so a
    // previous session's game can never be clobbered) and attach `VKB_OVERLAY_SHM` only after the
    // worker proves it can render and pulses its heartbeat (#396).
    let log_dir = ensure_live_log_dir().unwrap_or_else(|_| live_log_dir());
    static OVERLAY_SHM_NONCE: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(1);
    let shm_nonce = OVERLAY_SHM_NONCE.fetch_add(1, Ordering::Relaxed);
    let shm_path = log_dir.join(format!("overlay-{}-{shm_nonce}.shm", std::process::id()));
    let overlay_stop = Arc::new(AtomicBool::new(false));
    let _cleanup = match OverlayShm::create(&shm_path) {
        Ok(shm) => {
            let (worker, ready_rx) = crate::overlay_worker::spawn_overlay_worker_checked(
                Arc::clone(&core),
                entry.display_name.clone(),
                shm,
                Arc::clone(&overlay_stop),
                Arc::clone(&on_event),
            );
            match ready_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                Ok(Ok(())) => {
                    plan.attach_overlay_shm(&shm_path);
                    Some(OverlayShmCleanup {
                        path: shm_path,
                        stop: overlay_stop,
                        worker: Some(worker),
                    })
                }
                Ok(Err(reason)) => {
                    overlay_stop.store(true, Ordering::Release);
                    let _ = worker.join();
                    let _ = std::fs::remove_file(&shm_path);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Fault,
                        message: format!("{reason}; falling back to built-in F10 menu."),
                    });
                    None
                }
                Err(_) => {
                    overlay_stop.store(true, Ordering::Release);
                    let _ = worker.join();
                    let _ = std::fs::remove_file(&shm_path);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Fault,
                        message: "Quick Menu worker did not become ready in time; falling back to built-in F10 menu.".to_owned(),
                    });
                    None
                }
            }
        }
        Err(e) => {
            on_event(SessionEvent::Notice {
                tone: StatusTone::Fault,
                message: format!(
                    "Could not create Quick Menu shared memory ({e}); falling back to built-in F10 menu."
                ),
            });
            None
        }
    };

    *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Running;
    crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "running");
    on_event(SessionEvent::LaunchStatusChanged);
    on_event(SessionEvent::GameStarted);

    let res = if let Some((prog, args)) = plan.run_cmd.split_first() {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let logs_cb = Arc::clone(&core.session_logs);
        let writer_cb = Arc::clone(&core.session_log_writer);
        let (r, _) = run_isolated_child_streaming(
            Path::new(prog),
            &arg_refs,
            &plan.env,
            None,
            &core.launch_ctrl,
            move |line| push_session_log(&logs_cb, &writer_cb, line),
        );
        r
    } else {
        LaunchStatus::Exited(0)
    };

    drop(_cleanup);
    // INVARIANT (#381): apply any backup restore queued from the in-game Quick Menu only after
    // the title process has exited so live save handles cannot overwrite the restored files.
    if let Some(bak_dir) = core.take_pending_overlay_restore() {
        let data_dir = core.data_dir();
        let backups_root = data_dir.join("backups");
        match crate::saves::restore_backup_safe(
            &data_dir,
            &backups_root.join(&bak_dir),
            &backups_root,
        ) {
            Ok((n, _)) => on_event(SessionEvent::Notice {
                tone: StatusTone::Ok,
                message: format!("Restored {n} save slots from backup."),
            }),
            Err(e) => on_event(SessionEvent::Notice {
                tone: StatusTone::Fault,
                message: format!("Save restore failed: {e}"),
            }),
        }
    }
    *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
    crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "launcher");
    on_event(SessionEvent::LaunchStatusChanged);
    update_post_session_metrics(&core);
    let report = finish_telemetry(&core, capture_title(), &res);
    on_event(SessionEvent::GameFinished { report });
}

fn finish_telemetry(
    core: &Arc<AppCore>,
    title: CaptureTitle<'_>,
    status: &LaunchStatus,
) -> Option<SessionReportReadyEvent> {
    let snap = core.snapshot_for_telemetry();
    let data_dir = core.data_dir();
    let channel = snap.cfg.update_channel.clone();
    let user_stopped =
        core.user_stopped.swap(false, Ordering::AcqRel) || matches!(status, LaunchStatus::Stopped);
    let mut fixed_snap = snap;
    fixed_snap.launch_status = status.clone();
    telemetry::capture_session_report_pure(&fixed_snap, &data_dir, &channel, user_stopped, title)
}

fn update_post_session_metrics(core: &Arc<AppCore>) {
    update_post_session_metrics_in(core, &live_log_dir());
}

/// Refreshes [`AppCore::last_metrics`] and [`AppCore::session_suggestion`] after a game session
/// using the same `#516`/`#517`/`#538` log-source rules as `telemetry.rs`: read `vk.log` only when
/// `VKB_LIVE_LOG` was enabled (`diagnostic_log || launch_mode == "diagnostic"`), read
/// `portwatch-frametimes.csv` only in PortWatch launch modes, and fall back to `session_logs` in
/// normal mode so stale diagnostic artifacts never contaminate post-session metrics.
fn update_post_session_metrics_in(core: &Arc<AppCore>, dir: &Path) {
    let cfg = core.config();
    let eff = EffectiveConfig::resolve(&cfg, None);
    let vk_raw = if telemetry::vk_log_expected_for(&eff) {
        telemetry::read_tail_text(&dir.join("vk.log"), MAX_VK_LOG_BYTES)
    } else {
        None
    };
    let csv_raw = if crate::overlay_worker::is_portwatch_launch_mode(&eff.launch_mode) {
        telemetry::read_tail_text(&dir.join("portwatch-frametimes.csv"), MAX_VK_LOG_BYTES)
    } else {
        None
    };
    let session_joined = {
        let logs = core.session_logs.lock().unwrap_or_else(|e| e.into_inner());
        (!logs.is_empty()).then(|| logs.join("\n"))
    };
    let Some(metrics_text) = vk_raw.as_deref().or(session_joined.as_deref()) else {
        return;
    };
    let metrics = parse_vk_log_metrics(metrics_text, csv_raw.as_deref());
    *core.last_metrics.lock().unwrap_or_else(|e| e.into_inner()) = Some(metrics.clone());
    let goal = if !cfg.fps_title_native && cfg.fps_limit == 30 {
        TuneGoal::Visuals30
    } else {
        TuneGoal::Smoothness60
    };
    *core
        .session_suggestion
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = suggest_from_session(&cfg, goal, &metrics);
}

fn push_session_log(
    logs: &Arc<Mutex<Vec<String>>>,
    writer: &Arc<Mutex<Option<crate::crash::SessionLogWriter>>>,
    line: &str,
) {
    let trimmed = line.trim_end();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut wguard) = writer.lock()
        && let Some(ref mut w) = *wguard
    {
        w.write_line(trimmed);
    }
    let mut guard = logs.lock().unwrap_or_else(|e| e.into_inner());
    guard.push(trimmed.to_owned());
    if guard.len() > 500 {
        let drain = guard.len() - 500;
        guard.drain(..drain);
    }
}

fn finalize_warm_progress(
    progress: &Arc<Mutex<WarmProgress>>,
    status: &LaunchStatus,
    detail: String,
) {
    let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
    p.active = false;
    p.elapsed_secs = p
        .started_at
        .map_or(p.elapsed_secs, |s| s.elapsed().as_secs_f32());
    p.finished_ok = Some(matches!(status, LaunchStatus::Exited(0)));
    match status {
        LaunchStatus::Exited(0) => {
            p.stage = "Shaders & pipelines ready".to_owned();
            p.detail = detail;
        }
        LaunchStatus::Stopped => {
            p.stage = "Preloading stopped".to_owned();
            p.detail = "Stopped by user.".to_owned();
        }
        LaunchStatus::Failed(err) => {
            p.stage = "Preloading failed".to_owned();
            p.detail = err.clone();
        }
        other => {
            p.stage = other.display_label();
            p.detail = detail;
        }
    }
}

fn run_warm_pipeline(
    plan: &LaunchPlan,
    ctrl: &LaunchController,
    progress: &Arc<Mutex<WarmProgress>>,
    logs: &Arc<Mutex<Vec<String>>>,
    writer: &Arc<Mutex<Option<crate::crash::SessionLogWriter>>>,
    on_event: &EventSink,
) -> (LaunchStatus, String) {
    let mut summaries = Vec::new();
    if let Some(ref warm) = plan.warm_cmd
        && let Some((prog, args)) = warm.split_first()
    {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let progress_cb = Arc::clone(progress);
        let logs_cb = Arc::clone(logs);
        let writer_cb = Arc::clone(writer);
        let ev_cb = Arc::clone(on_event);
        let (res, stdout) = run_isolated_child_streaming(
            Path::new(prog),
            &arg_refs,
            &plan.warm_env,
            None,
            ctrl,
            move |line| {
                let changed = {
                    let mut p = progress_cb.lock().unwrap_or_else(|e| e.into_inner());
                    parse_progress_line(line, &mut p)
                };
                if changed {
                    ev_cb(SessionEvent::WarmProgressChanged);
                } else {
                    push_session_log(&logs_cb, &writer_cb, line);
                }
            },
        );
        if matches!(res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
            finalize_warm_progress(progress, &res, String::new());
            on_event(SessionEvent::WarmProgressChanged);
            return (res, String::new());
        }
        summaries.push(summarize_translate_output(&stdout));
    }

    let mut noted_empty_store = false;
    for step in &plan.pipeline_steps {
        if ctrl.is_stop_requested() {
            let st = LaunchStatus::Stopped;
            finalize_warm_progress(progress, &st, String::new());
            on_event(SessionEvent::WarmProgressChanged);
            return (st, String::new());
        }
        {
            let mut p = progress.lock().unwrap_or_else(|e| e.into_inner());
            p.stage = step.label.clone();
            p.files_done = 0;
            p.files_total = 0;
            p.shaders_done = 0;
            p.shaders_total = 0;
            p.current_file.clear();
        }
        on_event(SessionEvent::WarmProgressChanged);

        let Some((prog, args)) = step.cmd.split_first() else {
            continue;
        };
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let progress_cb = Arc::clone(progress);
        let logs_cb = Arc::clone(logs);
        let writer_cb = Arc::clone(writer);
        let ev_cb = Arc::clone(on_event);
        let (step_res, step_stdout) = run_isolated_child_streaming(
            Path::new(prog),
            &arg_refs,
            &step.env,
            None,
            ctrl,
            move |line| {
                let changed = {
                    let mut p = progress_cb.lock().unwrap_or_else(|e| e.into_inner());
                    parse_progress_line(line, &mut p)
                };
                if changed {
                    ev_cb(SessionEvent::WarmProgressChanged);
                }
                push_session_log(&logs_cb, &writer_cb, line);
            },
        );
        match step_res {
            LaunchStatus::Exited(0) => {
                if let Some(sum) = summarize_pipeline_output(&step_stdout) {
                    summaries.push(sum);
                }
            }
            LaunchStatus::Stopped => {
                finalize_warm_progress(progress, &LaunchStatus::Stopped, String::new());
                on_event(SessionEvent::WarmProgressChanged);
                return (LaunchStatus::Stopped, String::new());
            }
            LaunchStatus::Failed(msg) => {
                if is_benign_empty_pipeline_store(&msg) {
                    if !noted_empty_store {
                        summaries.push("no recorded pipelines to bake yet".to_owned());
                        noted_empty_store = true;
                    }
                } else {
                    let st = LaunchStatus::Failed(msg);
                    finalize_warm_progress(progress, &st, String::new());
                    on_event(SessionEvent::WarmProgressChanged);
                    return (st, String::new());
                }
            }
            _ => {}
        }
    }

    let detail = if summaries.is_empty() {
        "Shader & pipeline pre-build finished cleanly.".to_owned()
    } else {
        summaries.join(" | ")
    };
    let ok = LaunchStatus::Exited(0);
    finalize_warm_progress(progress, &ok, detail.clone());
    on_event(SessionEvent::WarmProgressChanged);
    (ok, detail)
}

/// The launcher's config directory (`boxon-gui.toml`, per-title overrides).
pub(crate) fn default_config_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("boxon");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".config").join("boxon");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(local).join("Boxon");
    }
    PathBuf::from(".boxon")
}

/// The launcher's default save/data directory (`boxon/data`, falling back to legacy `boxon/saves`).
pub(crate) fn default_data_dir() -> PathBuf {
    let env = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let legacy = env("XDG_DATA_HOME")
        .map(|xdg| xdg.join("boxon").join("saves"))
        .or_else(|| env("HOME").map(|h| h.join(".local/share/boxon/saves")));
    let shared =
        boxon_core::config::default_data_dir().unwrap_or_else(|_| PathBuf::from(".boxon-data"));
    choose_data_dir(shared, legacy)
}

fn choose_data_dir(shared: PathBuf, legacy: Option<PathBuf>) -> PathBuf {
    let primary_exists = shared.is_dir()
        && shared.file_name().is_some_and(|n| n == "data")
        && shared
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|n| n.eq_ignore_ascii_case("boxon"));
    match legacy {
        Some(legacy) if !primary_exists && legacy.is_dir() => legacy,
        _ => shared,
    }
}

fn default_cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("boxon");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".cache").join("boxon");
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(local).join("Boxon").join("cache");
    }
    PathBuf::from(".boxon-cache")
}

pub(crate) fn resolve_cache_dir(custom: &str) -> PathBuf {
    let trimmed = custom.trim();
    if trimmed.is_empty() {
        default_cache_dir()
    } else {
        PathBuf::from(trimmed)
    }
}

pub(crate) fn clear_shader_cache_dir(dir: &Path) -> Result<(usize, u64), String> {
    if dir.as_os_str().is_empty() || dir.parent().is_none() {
        return Err("Refusing to clear an empty or root directory path.".to_owned());
    }
    if !dir.exists() {
        return Ok((0, 0));
    }
    if !dir.is_dir() {
        return Err(format!("Cache path is not a folder: {}", dir.display()));
    }
    remove_dir_contents(dir)
}

fn remove_dir_contents(dir: &Path) -> Result<(usize, u64), String> {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Could not read cache folder {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| format!("Cache folder error: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            let (f, b) = remove_dir_contents(&path)?;
            files += f;
            bytes += b;
            std::fs::remove_dir(&path)
                .map_err(|e| format!("Could not remove folder {}: {e}", path.display()))?;
        } else {
            let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
            std::fs::remove_file(&path)
                .map_err(|e| format!("Could not remove {}: {e}", path.display()))?;
            files += 1;
            bytes += sz;
        }
    }
    Ok((files, bytes))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_optional_u32_range(
    raw: &str,
    min: u32,
    max: u32,
    label: &str,
) -> Result<Option<u32>, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let val = t
        .parse::<u32>()
        .map_err(|_| format!("{label} must be a whole number between {min} and {max}."))?;
    if val < min || val > max {
        return Err(format!("{label} must be between {min} and {max}."));
    }
    Ok(Some(val))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_optional_f32_range(
    raw: &str,
    min: f32,
    max: f32,
    label: &str,
) -> Result<Option<f32>, String> {
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let val = t
        .parse::<f32>()
        .map_err(|_| format!("{label} must be a number between {min:.2} and {max:.2}."))?;
    if !val.is_finite() || val < min || val > max {
        return Err(format!("{label} must be between {min:.2} and {max:.2}."));
    }
    Ok(Some(val))
}

pub(crate) fn resolve_shader_scan_dir(title_root: &Path) -> PathBuf {
    let sub = title_root.join("shaders");
    if sub.is_dir() {
        sub
    } else {
        title_root.to_path_buf()
    }
}

pub(crate) fn summarize_translate_output(stdout: &str) -> String {
    let mut parts = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("containers") || trimmed.starts_with("programs") {
            let compact: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
            parts.push(compact);
        }
    }
    if parts.is_empty() {
        "Shader pre-build finished cleanly.".to_owned()
    } else {
        parts.join(" | ")
    }
}

/// Whether a failed pipeline-bake step only means the store has nothing recorded yet.
///
/// INVARIANT (#fatal-launch): only the tool's own `no recorded pipelines` message is benign.
fn is_benign_empty_pipeline_store(err: &str) -> bool {
    err.to_ascii_lowercase().contains("no recorded pipelines")
}

fn summarize_pipeline_output(stdout: &str) -> Option<String> {
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if (trimmed.starts_with("vk-store bake-") && trimmed.contains("->"))
            || trimmed.starts_with("warm:")
        {
            return Some(trimmed.to_owned());
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct WarmStamp {
    scan_dir: String,
    file_count: u64,
    newest_mtime_secs: u64,
    vk_store_mtime_secs: u64,
    #[serde(default)]
    translate_dir_mtime_secs: u64,
    #[serde(default)]
    dxil_probe_mtime_secs: u64,
    backend: String,
    #[serde(default)]
    aniso: String,
    #[serde(default)]
    rt_enabled: bool,
    hw_rt: bool,
    #[serde(default)]
    hw_rt_lift: String,
    #[serde(default)]
    gpu_selector: String,
    #[serde(default)]
    cache_dir: String,
    #[serde(default)]
    shader_store: String,
    #[serde(default)]
    live_cache: String,
    #[serde(default)]
    pipeline_cache: String,
}

fn file_mtime_secs(path: &Path) -> u64 {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn env_override_value(plan_env: &[(String, String)], key: &str) -> String {
    plan_env
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        })
        .unwrap_or_default()
}

fn tool_mtime_secs(
    vk_store: Option<&Path>,
    stem: &str,
    env_var: &str,
    plan_env: &[(String, String)],
) -> u64 {
    let override_path = env_override_value(plan_env, env_var);
    if !override_path.is_empty() {
        let p = Path::new(&override_path);
        if p.is_file() {
            return file_mtime_secs(p);
        }
    }
    sibling_tool_mtime_secs(vk_store, stem)
}

fn sibling_tool_mtime_secs(vk_store: Option<&Path>, stem: &str) -> u64 {
    let Some(dir) = vk_store.and_then(|p| p.parent()) else {
        return 0;
    };
    let bin = if cfg!(windows) {
        dir.join(format!("{stem}.exe"))
    } else {
        dir.join(stem)
    };
    file_mtime_secs(&bin)
}

fn walk_dir_stats(dir: &Path, depth: usize, count: &mut u64, max_mtime: &mut u64) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_file() {
            *count += 1;
            if let Ok(modified) = meta.modified()
                && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
            {
                *max_mtime = (*max_mtime).max(dur.as_secs());
            }
        } else if meta.is_dir() {
            walk_dir_stats(&entry.path(), depth + 1, count, max_mtime);
        }
    }
}

fn plan_hw_rt(plan: &LaunchPlan) -> bool {
    plan.env
        .iter()
        .rev()
        .find(|(k, _)| k == "BOXON_HW_RT")
        .is_some_and(|(_, v)| v == "1")
}

#[allow(clippy::too_many_arguments)]
fn compute_warm_stamp(
    scan_dir: &Path,
    vk_store: Option<&Path>,
    backend: &str,
    aniso: &str,
    rt_enabled: bool,
    hw_rt: bool,
    gpu_selector: &str,
    cache_dir: &str,
    plan_env: &[(String, String)],
) -> WarmStamp {
    let mut file_count = 0u64;
    let mut newest_mtime_secs = 0u64;
    walk_dir_stats(scan_dir, 0, &mut file_count, &mut newest_mtime_secs);
    let vk_store_mtime_secs = vk_store.map_or(0, file_mtime_secs);
    let translate_dir_mtime_secs =
        tool_mtime_secs(vk_store, "translate-dir", "VKB_TRANSLATE_DIR", plan_env);
    let dxil_probe_mtime_secs = tool_mtime_secs(vk_store, "dxil-probe", "VKB_DXIL_PROBE", plan_env);
    WarmStamp {
        scan_dir: scan_dir.display().to_string(),
        file_count,
        newest_mtime_secs,
        vk_store_mtime_secs,
        translate_dir_mtime_secs,
        dxil_probe_mtime_secs,
        backend: backend.to_owned(),
        aniso: aniso.to_owned(),
        rt_enabled,
        hw_rt,
        hw_rt_lift: env_override_value(plan_env, "BOXON_HW_RT_LIFT"),
        gpu_selector: gpu_selector.to_owned(),
        cache_dir: cache_dir.trim().to_owned(),
        shader_store: env_override_value(plan_env, "VKB_SHADER_STORE"),
        live_cache: env_override_value(plan_env, "VKB_LIVE_CACHE"),
        pipeline_cache: env_override_value(plan_env, "VKB_PIPELINE_CACHE"),
    }
}

/// Resolves the per-title, per-RT warm-stamp path (`<title_id>-rt1.toml` / `<title_id>-rt0.toml`).
fn warm_stamp_path(config_dir: &Path, title_id: &str, rt_enabled: bool) -> PathBuf {
    config_dir
        .join("warm-stamps")
        .join(format!("{title_id}-rt{}.toml", u8::from(rt_enabled)))
}

fn is_warm_stamp_current(config_dir: &Path, title_id: &str, expected: &WarmStamp) -> bool {
    let path = warm_stamp_path(config_dir, title_id, expected.rt_enabled);
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| toml::from_str::<WarmStamp>(&raw).ok())
        .is_some_and(|saved| saved == *expected)
}

fn save_warm_stamp(config_dir: &Path, title_id: &str, stamp: &WarmStamp) -> Result<(), String> {
    let path = warm_stamp_path(config_dir, title_id, stamp.rt_enabled);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let body = toml::to_string_pretty(stamp).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    std::fs::write(&tmp, body).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

fn clear_all_warm_stamps(config_dir: &Path) {
    let dir = config_dir.join("warm-stamps");
    if dir.exists() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn prune_already_seeded_plan(plan: &mut LaunchPlan) {
    plan.warm_cmd = None;
    plan.pipeline_steps
        .retain(|step| step.cmd.iter().any(|arg| arg == "bake-pipelines"));
}

/// Finalizes a standalone `warm_title_async` run, handing off to `launch_title_async` when the
/// user clicked "Skip to launch" (`skip_warm == true`) during warming (#445).
fn finish_warm_title_result(
    core: &Arc<AppCore>,
    title_id: String,
    title_name: &str,
    expected_stamp: Option<&WarmStamp>,
    res: LaunchStatus,
    summary: String,
    on_event: &EventSink,
) {
    if matches!(res, LaunchStatus::Exited(0))
        && let Some(stamp) = expected_stamp
    {
        let _ = save_warm_stamp(&core.config_dir, &title_id, stamp);
    }
    // INVARIANT (#445): Standalone "Prepare shaders" exposes the same "Skip to launch" primary
    // action (`library.skip` -> `skip_warm_to_launch()`) as launch-time warming. When warming
    // stops with `skip_warm` armed, transition straight into `launch_title_async(warm_first=false)`
    // instead of silently stopping.
    if matches!(res, LaunchStatus::Stopped) && core.skip_warm.swap(false, Ordering::AcqRel) {
        *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Stopped;
        core.launch_ctrl.reset();
        core.user_stopped.store(false, Ordering::Release);
        if let Err(err) = core.launch_title_async(title_id, false, None, on_event.clone()) {
            on_event(SessionEvent::LaunchStatusChanged);
            on_event(SessionEvent::Notice {
                tone: StatusTone::Fault,
                message: err,
            });
        }
        return;
    }
    *core.launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
    crate::crash::update_active_session_phase_if_owned(&core.data_dir(), "launcher");
    on_event(SessionEvent::LaunchStatusChanged);
    let notice = match &res {
        LaunchStatus::Exited(0) => (StatusTone::Ok, format!("{title_name}: {summary}")),
        LaunchStatus::Stopped => (
            StatusTone::Info,
            format!("Stopped preparation for {title_name}."),
        ),
        LaunchStatus::Failed(err) => (StatusTone::Fault, err.clone()),
        other => (StatusTone::Info, other.display_label()),
    };
    on_event(SessionEvent::Notice {
        tone: notice.0,
        message: notice.1,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_shader_cache_deletes_nested_files_and_counts_bytes() {
        let tmp = tempfile::tempdir().unwrap();
        let nested = tmp.path().join("pipelines");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(tmp.path().join("a.bin"), vec![1u8; 64]).unwrap();
        std::fs::write(nested.join("b.spv"), vec![2u8; 128]).unwrap();

        let (count, bytes) =
            clear_shader_cache_dir(tmp.path()).expect("cache clear should succeed");
        assert_eq!(count, 2);
        assert_eq!(bytes, 192);
        assert!(tmp.path().is_dir());
        assert!(!tmp.path().join("a.bin").exists());
        assert!(!nested.exists());
    }

    #[test]
    fn override_input_validation_rejects_bad_values() {
        assert_eq!(parse_optional_u32_range("", 0, 240, "FPS").unwrap(), None);
        assert_eq!(
            parse_optional_u32_range("60", 0, 240, "FPS").unwrap(),
            Some(60)
        );
        assert!(parse_optional_u32_range("999", 0, 240, "FPS").is_err());
        assert!(parse_optional_u32_range("abc", 0, 240, "FPS").is_err());

        assert_eq!(
            parse_optional_f32_range("", 0.5, 1.0, "Scale").unwrap(),
            None
        );
        assert!(parse_optional_f32_range("1.25", 0.5, 1.0, "Scale").is_err());
        assert!(
            parse_optional_f32_range("0.75", 0.5, 1.0, "Scale")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn shader_scan_dir_falls_back_to_game_root() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(resolve_shader_scan_dir(tmp.path()), tmp.path());

        let sub = tmp.path().join("shaders");
        std::fs::create_dir_all(&sub).unwrap();
        assert_eq!(resolve_shader_scan_dir(tmp.path()), sub);
    }

    #[test]
    fn summarize_translate_output_extracts_counts() {
        let out = "containers   14 (2 duplicates skipped)\nprograms     120 of 120 translated\n";
        let summary = summarize_translate_output(out);
        assert!(summary.contains("containers 14"));
        assert!(summary.contains("programs 120"));
        assert!(summarize_translate_output("").contains("finished cleanly"));
    }

    #[test]
    fn warm_stamp_tracks_file_changes_and_prunes_redundant_steps() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let scan_dir = tmp.path().join("game");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::write(scan_dir.join("shader.bin"), b"one").unwrap();
        let vk_store = tmp.path().join("vk-store");
        std::fs::write(&vk_store, b"bin").unwrap();

        let stamp = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "auto",
            "",
            &[],
        );
        assert_eq!(stamp.file_count, 1);
        assert_eq!(
            warm_stamp_path(&cfg_dir, "test-title", true),
            cfg_dir.join("warm-stamps").join("test-title-rt1.toml")
        );
        assert_eq!(
            warm_stamp_path(&cfg_dir, "test-title", false),
            cfg_dir.join("warm-stamps").join("test-title-rt0.toml")
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &stamp));

        save_warm_stamp(&cfg_dir, "test-title", &stamp).unwrap();
        assert!(is_warm_stamp_current(&cfg_dir, "test-title", &stamp));

        let changed_aniso = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "off",
            true,
            false,
            "auto",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_aniso));

        let changed_rt = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            false,
            false,
            "auto",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_rt));
        save_warm_stamp(&cfg_dir, "test-title", &changed_rt).unwrap();
        assert!(is_warm_stamp_current(&cfg_dir, "test-title", &changed_rt));
        assert!(
            is_warm_stamp_current(&cfg_dir, "test-title", &stamp),
            "RT=0 warm stamp must coexist without invalidating RT=1 warm stamp"
        );

        let changed_gpu = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "radv-1",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_gpu));

        let changed_hw = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            true,
            "auto",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_hw));
        let legacy = toml::to_string_pretty(&stamp)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with("hw_rt"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            toml::from_str::<WarmStamp>(&legacy).is_err(),
            "legacy stamp must not parse"
        );

        let changed_cache = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "auto",
            "/tmp/custom-cache",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_cache));
        let changed_store = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "auto",
            "",
            &[("VKB_SHADER_STORE".to_owned(), "/tmp/alt-store.sqlite".to_owned())],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_store));
        let changed_pipe = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "auto",
            "",
            &[("VKB_PIPELINE_CACHE".to_owned(), "/tmp/alt-pipe.bin".to_owned())],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_pipe));

        std::fs::write(scan_dir.join("extra.bin"), b"two").unwrap();
        let updated = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "auto",
            "",
            &[],
        );
        assert_eq!(updated.file_count, 2);
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &updated));

        let step = |sub: &str| crate::runner::PipelineWarmStep {
            label: sub.to_owned(),
            cmd: vec!["vk-store".to_owned(), sub.to_owned()],
            env: Vec::new(),
        };
        let mut plan = LaunchPlan {
            prefix_bootstrap: None,
            warm_cmd: Some(vec!["boxon".to_owned(), "translate".to_owned()]),
            warm_env: Vec::new(),
            pipeline_steps: vec![
                step("seed-game"),
                step("warm"),
                step("bake-compute"),
                step("bake-gpl"),
                step("bake-pipelines"),
            ],
            run_cmd: vec!["boxon.exe".to_owned()],
            env: Vec::new(),
        };
        prune_already_seeded_plan(&mut plan);
        assert!(plan.warm_cmd.is_none());
        assert_eq!(plan.pipeline_steps.len(), 1);
        assert_eq!(plan.pipeline_steps[0].cmd, vec!["vk-store", "bake-pipelines"]);

        clear_all_warm_stamps(&cfg_dir);
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &stamp));
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &changed_rt));
    }

    #[test]
    fn warm_stamp_invalidates_when_sibling_translate_dir_or_dxil_probe_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let scan_dir = tmp.path().join("game");
        std::fs::create_dir_all(&scan_dir).unwrap();
        std::fs::write(scan_dir.join("shader.bin"), b"one").unwrap();
        let vk_store = tmp.path().join("vk-store");
        let translate_dir =
            tmp.path()
                .join(if cfg!(windows) { "translate-dir.exe" } else { "translate-dir" });
        let dxil_probe =
            tmp.path()
                .join(if cfg!(windows) { "dxil-probe.exe" } else { "dxil-probe" });
        std::fs::write(&vk_store, b"vk").unwrap();
        std::fs::write(&translate_dir, b"td1").unwrap();
        std::fs::write(&dxil_probe, b"dp1").unwrap();

        let stamp = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "",
            "",
            &[],
        );
        assert_ne!(stamp.translate_dir_mtime_secs, 0);
        assert_ne!(stamp.dxil_probe_mtime_secs, 0);
        save_warm_stamp(&cfg_dir, "test-title", &stamp).unwrap();
        assert!(is_warm_stamp_current(&cfg_dir, "test-title", &stamp));

        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&translate_dir)
            .unwrap()
            .set_modified(future)
            .unwrap();
        let updated_td = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &updated_td));
        save_warm_stamp(&cfg_dir, "test-title", &updated_td).unwrap();

        let future2 = future + std::time::Duration::from_secs(10);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&dxil_probe)
            .unwrap()
            .set_modified(future2)
            .unwrap();
        let updated_dp = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "",
            "",
            &[],
        );
        assert!(!is_warm_stamp_current(&cfg_dir, "test-title", &updated_dp));

        let alt_td = tmp.path().join("alt-translate-dir");
        std::fs::write(&alt_td, b"td-alt").unwrap();
        let future3 = future2 + std::time::Duration::from_secs(15);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&alt_td)
            .unwrap()
            .set_modified(future3)
            .unwrap();
        let env_override = vec![(
            "VKB_TRANSLATE_DIR".to_owned(),
            alt_td.display().to_string(),
        )];
        let override_stamp = compute_warm_stamp(
            &scan_dir,
            Some(&vk_store),
            "vulkan",
            "16x",
            true,
            false,
            "",
            "",
            &env_override,
        );
        assert_eq!(
            override_stamp.translate_dir_mtime_secs,
            file_mtime_secs(&alt_td)
        );
        assert_ne!(
            override_stamp.translate_dir_mtime_secs,
            updated_dp.translate_dir_mtime_secs
        );
    }

    #[test]
    fn only_the_stores_own_empty_message_is_benign() {
        assert!(is_benign_empty_pipeline_store(
            "process exited with code 1: vk-store: No recorded pipelines in tr-1234.sqlite"
        ));
        for broken in [
            "could not start /usr/lib/boxon/dxil-probe: No such file or directory (os error 2)",
            "could not start /usr/lib/boxon/translate-dir: No such file or directory (os error 2)",
            "process exited with code 1: dxil-probe not found",
            "process exited with code 1: shader store is empty",
            "process exited with code 101: missing translation db",
        ] {
            assert!(!is_benign_empty_pipeline_store(broken), "{broken}");
        }
    }

    #[test]
    fn save_directory_is_the_shared_data_dir_with_a_legacy_saves_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("boxon");
        let data = base.join("data");
        let saves = base.join("saves");

        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), data);
        std::fs::create_dir_all(&saves).unwrap();
        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), saves);
        std::fs::create_dir_all(&data).unwrap();
        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), data);
        let other = tmp.path().join("legacy-name/data");
        std::fs::create_dir_all(&other).unwrap();
        assert_eq!(choose_data_dir(other, Some(saves.clone())), saves);

        let default = default_data_dir();
        let core = boxon_core::config::default_data_dir().ok();
        assert!(
            core.is_none_or(|c| default == c || default.ends_with("boxon/saves")),
            "{}",
            default.display()
        );
    }

    #[test]
    fn shader_ready_cache_respects_rule10_inputs_and_invalidation_377() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let title_dir = tmp.path().join("title-a");
        std::fs::create_dir_all(&title_dir).unwrap();
        std::fs::write(title_dir.join("data.bin"), b"payload").unwrap();

        let core = AppCore::new_with_dirs(cfg_dir.clone(), true);
        let title = TitleEntry {
            title_id: "title-a".to_owned(),
            display_name: "Sample Title A".to_owned(),
            root_dir: title_dir,
            executable: None,
            version: String::new(),
            manifest_path: PathBuf::new(),
            splash_image: None,
            cover_image: None,
            warnings: Vec::new(),
        };

        // Initially not ready, and cached under title_id.
        assert!(!core.is_title_shader_ready(&title));
        assert_eq!(core.shader_ready_cache.lock().unwrap().len(), 1);

        // Save a matching stamp; stamp file metadata change must invalidate the cached `false`.
        let cfg = core.config();
        let eff = EffectiveConfig::resolve(&cfg, None);
        let overlay_cfg = effective_overlay_config(&cfg, &eff);
        let vk_store = RuntimeProbe::find_runtime_for_mode(None, None, false)
            .ok()
            .and_then(|r| r.vk_store_bin);
        let stamp = compute_warm_stamp(
            &resolve_shader_scan_dir(&title.root_dir),
            vk_store.as_deref(),
            &eff.backend,
            &overlay_cfg.aniso,
            overlay_cfg.rt_enabled,
            false,
            &cfg.gpu_selector,
            &eff.cache_dir,
            &[],
        );
        save_warm_stamp(&cfg_dir, &title.title_id, &stamp).unwrap();
        assert!(core.is_title_shader_ready(&title));

        // Changing a Rule 10 input (aniso) invalidates the cached `true`.
        let mut next_cfg = cfg;
        next_cfg.aniso = if next_cfg.aniso == "off" {
            "16x".to_owned()
        } else {
            "off".to_owned()
        };
        core.save_and_sync_overlay(next_cfg).unwrap();
        assert!(!core.is_title_shader_ready(&title));
    }

    #[test]
    fn warm_title_skip_to_launch_hands_off_instead_of_stopping_445() {
        let tmp = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(tmp.path().join("cfg"), true));

        // Normal Stop (skip_warm == false) emits Info notice and does not attempt launch.
        *core.launch_state.lock().unwrap() = LaunchStatus::Warming;
        let events: Arc<Mutex<Vec<(StatusTone, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let ev_clone = Arc::clone(&events);
        let sink: EventSink = Arc::new(move |ev| {
            if let SessionEvent::Notice { tone, message } = ev {
                ev_clone.lock().unwrap().push((tone, message));
            }
        });
        finish_warm_title_result(
            &core,
            "missing-title".to_owned(),
            "Sample",
            None,
            LaunchStatus::Stopped,
            String::new(),
            &sink,
        );
        {
            let notices = events.lock().unwrap();
            assert_eq!(notices.len(), 1);
            assert_eq!(notices[0].0, StatusTone::Info);
            assert!(notices[0].1.contains("Stopped preparation"));
        }

        // Skip to launch (skip_warm == true) consumes the flag and invokes launch_title_async.
        events.lock().unwrap().clear();
        *core.launch_state.lock().unwrap() = LaunchStatus::Warming;
        core.skip_warm_to_launch();
        assert!(core.skip_warm.load(Ordering::Acquire));
        finish_warm_title_result(
            &core,
            "missing-title".to_owned(),
            "Sample",
            None,
            LaunchStatus::Stopped,
            String::new(),
            &sink,
        );
        assert!(
            !core.skip_warm.load(Ordering::Acquire),
            "skip_warm flag must be consumed on handoff (#445)"
        );
        let notices = events.lock().unwrap();
        assert_eq!(notices.len(), 1);
        assert_eq!(
            notices[0].0,
            StatusTone::Fault,
            "expected launch_title_async handoff error, not Stopped preparation (#445)"
        );
        assert!(notices[0].1.contains("Select a valid title before launching"));
    }

    #[test]
    fn warm_title_guards_post_session_fallback_and_warm_stamp_keys_538() {
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let title_dir = dir.path().join("title_a");
        std::fs::create_dir_all(&title_dir).unwrap();
        let exe_path = title_dir.join("game.exe");
        std::fs::write(&exe_path, b"MZ").unwrap();

        {
            let mut rep = core.report.lock().unwrap();
            rep.entries.push(TitleEntry {
                title_id: "53800001".to_owned(),
                display_name: "Test Title".to_owned(),
                version: String::new(),
                root_dir: title_dir.clone(),
                executable: Some(exe_path.clone()),
                manifest_path: title_dir.join("MicrosoftGame.config"),
                splash_image: None,
                cover_image: None,
                warnings: Vec::new(),
            });
        }
        {
            let mut hw = core.hardware.lock().unwrap();
            hw.gpus.push(crate::gpu::DetectedGpu {
                name: "Bad iGPU".to_owned(),
                kind: "Integrated".to_owned(),
                selector: "name:Bad iGPU".to_owned(),
                usable: false,
                detail: "lacks: mesh shaders".to_owned(),
                vrs: None,
                vram_mb: Some(512),
                local_heap_bytes: None,
                effective_budget_bytes: None,
            });
        }
        let mut cfg = core.config();
        cfg.gpu_selector = "name:Bad iGPU".to_owned();
        core.save_and_sync_overlay(cfg).unwrap();

        // 1. warm_title_async must fail fast on a verified unusable GPU (#532, #538).
        let sink: EventSink = Arc::new(|_| {});
        let err = core
            .warm_title_async("53800001".to_owned(), Arc::clone(&sink))
            .unwrap_err();
        assert!(
            err.contains("Bad iGPU"),
            "warm_title_async must enforce validate_selected_gpu: {err}"
        );

        // 2. Removing the title folder must fail cleanly in both warm and launch.
        let mut cfg = core.config();
        cfg.gpu_selector.clear();
        core.save_and_sync_overlay(cfg).unwrap();
        std::fs::remove_dir_all(&title_dir).unwrap();
        let warm_missing = core
            .warm_title_async("53800001".to_owned(), Arc::clone(&sink))
            .unwrap_err();
        assert!(warm_missing.contains("no longer available"), "{warm_missing}");
        let launch_missing = core
            .launch_title_async("53800001".to_owned(), false, None, sink)
            .unwrap_err();
        assert!(launch_missing.contains("no longer available"), "{launch_missing}");

        // 3. update_post_session_metrics_in ignores stale vk.log in normal mode & falls back to session_logs.
        let logs_dir = dir.path().join("live_logs");
        std::fs::create_dir_all(&logs_dir).unwrap();
        std::fs::write(
            logs_dir.join("vk.log"),
            "vkback live: 10.0 fps, 100.0 ms/frame median | lists run 100 dropped 0 | presents 60 shown 60 | targets unresolved 0\n",
        )
        .unwrap();
        {
            let mut sl = core.session_logs.lock().unwrap();
            sl.push(
                "vkback live: 60.0 fps, 16.7 ms/frame median | lists run 100 dropped 0 | presents 361 shown 360 | targets unresolved 0"
                    .to_owned(),
            );
        }
        update_post_session_metrics_in(&core, &logs_dir);
        let m = core.last_metrics.lock().unwrap().clone().expect("metrics from session_logs");
        assert!(
            m.fps_mean.is_some_and(|fps| fps > 50.0),
            "normal mode must use session_logs rather than stale vk.log: {m:?}"
        );

        // 4. WarmStamp tracks BOXON_HW_RT_LIFT and VKB_LIVE_CACHE.
        let scan = dir.path().join("scan");
        std::fs::create_dir_all(&scan).unwrap();
        let st_a = compute_warm_stamp(
            &scan,
            None,
            "vulkan",
            "off",
            true,
            true,
            "",
            "",
            &[("BOXON_HW_RT_LIFT".to_owned(), "1".to_owned())],
        );
        let st_b = compute_warm_stamp(
            &scan,
            None,
            "vulkan",
            "off",
            true,
            true,
            "",
            "",
            &[("BOXON_HW_RT_LIFT".to_owned(), "0".to_owned())],
        );
        let st_c = compute_warm_stamp(
            &scan,
            None,
            "vulkan",
            "off",
            true,
            true,
            "",
            "",
            &[
                ("BOXON_HW_RT_LIFT".to_owned(), "1".to_owned()),
                ("VKB_LIVE_CACHE".to_owned(), "/tmp/alt-cache".to_owned()),
            ],
        );
        assert_ne!(st_a, st_b, "WarmStamp must track BOXON_HW_RT_LIFT (#538)");
        assert_ne!(st_a, st_c, "WarmStamp must track VKB_LIVE_CACHE (#538)");
    }
}

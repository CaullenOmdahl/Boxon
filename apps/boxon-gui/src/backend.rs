//! Tauri v2 backend commands, background launch/warm orchestration, and persistent state.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tauri::{Emitter, State};

use crate::config::{
    EffectiveConfig, GlobalConfig, TitleOverrideConfig, effective_overlay_config,
    load_global_config, load_title_override, reset_title_override, save_global_config,
    save_title_override, write_overlay_conf,
};
use crate::desktop::{
    open_external_url, open_in_file_manager, pick_file, pick_folder, sanitize_home_in_text,
};
use crate::gpu::{
    AutoTuneReport, HardwareReport, detect_hardware, probe_system_profile, recommend_settings,
    resolve_selected_gpu,
};
use crate::library::{DiscoveryReport, TitleEntry, discover_library};
use crate::runner::{
    LaunchController, LaunchPlan, LaunchStatus, RuntimeProbe, WarmProgress, check_x11_display,
    ensure_live_log_dir, live_log_dir, parse_progress_line, plan_needs_host_x11,
    proton_prefix_ready, run_isolated_child_streaming,
};
use crate::saves::{
    backup_save_root, export_container, import_container, inspect_blob_metadata, list_containers,
};
use crate::schema::{TitleProfileDocument, load_profile_doc, save_profile_doc};

#[derive(Debug, Clone, Serialize)]
pub struct LaunchStatusDto {
    pub status: LaunchStatus,
    pub label: String,
    pub active: bool,
}

impl From<&LaunchStatus> for LaunchStatusDto {
    fn from(s: &LaunchStatus) -> Self {
        Self {
            status: s.clone(),
            label: s.display_label(),
            active: s.is_active(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NoticeEvent {
    pub tone: String,
    pub prefix: String,
    pub body: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BootstrapPayload {
    pub app_version: String,
    pub config: GlobalConfig,
    pub library: DiscoveryReport,
    pub hardware: HardwareReport,
    pub launch_status: LaunchStatusDto,
    pub warm_progress: WarmProgress,
    pub resolved_cache_dir: String,
    /// Per-user diagnostic log directory (`live_log_dir()`, e.g. `$XDG_RUNTIME_DIR/boxon` or
    /// `/tmp/boxon-<uid>`), surfaced in the UI so labels never hardcode `/tmp/vkback-live` (#321).
    pub live_log_dir: String,
    pub os_arch: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClearCacheResult {
    pub files: usize,
    pub bytes: u64,
    pub path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SaveBlobDto {
    pub name: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SaveContainerDto {
    pub name: String,
    pub display: String,
    pub version: u64,
    pub dir: PathBuf,
    pub blobs: Vec<SaveBlobDto>,
}

/// Coalesces outgoing `"session-log-batch"` Tauri IPC events to at most one emission per `100 ms`
/// (plus an explicit flush on child exit) so high-volume child stdout/stderr never floods the
/// GTK/WebKit main thread, while `AppState::session_logs` stays synchronously updated.
#[derive(Default)]
pub struct SessionLogBatcher {
    inner: Mutex<LogBatchQueue>,
}

#[derive(Default)]
struct LogBatchQueue {
    pending: Vec<String>,
    worker_active: bool,
}

/// Shared application state managed by Tauri.
pub struct AppState {
    pub config_dir: PathBuf,
    pub global_cfg: Mutex<GlobalConfig>,
    pub report: Mutex<DiscoveryReport>,
    pub hardware: Mutex<HardwareReport>,
    pub launch_state: Arc<Mutex<LaunchStatus>>,
    pub launch_ctrl: Arc<LaunchController>,
    pub warm_progress: Arc<Mutex<WarmProgress>>,
    pub skip_warm: Arc<AtomicBool>,
    pub session_logs: Arc<Mutex<Vec<String>>>,
    pub log_batcher: Arc<SessionLogBatcher>,
    /// Set while the self-updater is downloading or installing a release so `launch_title` and
    /// `warm_title` cannot race with runtime binary replacement (`#326`).
    pub updating: Arc<AtomicBool>,
}

impl AppState {
    /// Initializes configuration, runs initial library discovery, and probes hardware.
    pub fn new() -> Self {
        let config_dir = default_config_dir();
        let mut global_cfg =
            load_global_config(&config_dir.join("boxon-gui.toml")).unwrap_or_default();
        if global_cfg.data_dir.is_empty() {
            global_cfg.data_dir = default_data_dir().display().to_string();
        }
        let lib_root = PathBuf::from(&global_cfg.library_root);
        let data_path = PathBuf::from(&global_cfg.data_dir);
        let hardware = detect_hardware(
            (!global_cfg.runtime_path.is_empty()).then(|| Path::new(&global_cfg.runtime_path)),
            (!global_cfg.wine_path.is_empty()).then(|| Path::new(&global_cfg.wine_path)),
            &lib_root,
            &data_path,
            (!global_cfg.gpu_selector.trim().is_empty()).then_some(global_cfg.gpu_selector.as_str()),
        );
        let report = if global_cfg.library_root.is_empty() {
            DiscoveryReport::default()
        } else {
            discover_library(&lib_root)
        };
        Self {
            config_dir,
            global_cfg: Mutex::new(global_cfg),
            report: Mutex::new(report),
            hardware: Mutex::new(hardware),
            launch_state: Arc::new(Mutex::new(LaunchStatus::Idle)),
            launch_ctrl: Arc::new(LaunchController::default()),
            warm_progress: Arc::new(Mutex::new(WarmProgress::default())),
            skip_warm: Arc::new(AtomicBool::new(false)),
            session_logs: Arc::new(Mutex::new(Vec::new())),
            log_batcher: Arc::new(SessionLogBatcher::default()),
            updating: Arc::new(AtomicBool::new(false)),
        }
    }

    fn find_title(&self, title_id: &str) -> Option<TitleEntry> {
        self.report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .iter()
            .find(|e| e.title_id == title_id)
            .cloned()
    }
}

fn emit_notice(app: &tauri::AppHandle, tone: &str, prefix: &str, body: impl Into<String>) {
    let _ = app.emit(
        "notice",
        NoticeEvent {
            tone: tone.to_owned(),
            prefix: prefix.to_owned(),
            body: body.into(),
        },
    );
}

fn emit_launch_status(app: &tauri::AppHandle, status: &LaunchStatus) {
    let _ = app.emit("launch-status", LaunchStatusDto::from(status));
}

fn emit_warm_progress(app: &tauri::AppHandle, progress: &Arc<Mutex<WarmProgress>>) {
    let snap = progress
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot();
    let _ = app.emit("warm-progress", snap);
}

/// Appends `line` to `logs` (capped at 500 lines) and queues it for 100 ms batched IPC delivery
/// (`"session-log-batch"`).
///
/// // INVARIANT: Never call `app.emit` synchronously per stdout/stderr line; batch emissions to
/// // at most 10 Hz (`100 ms`) with an explicit [`flush_session_logs`] when child processes exit.
fn push_session_log(
    logs: &Arc<Mutex<Vec<String>>>,
    batcher: &Arc<SessionLogBatcher>,
    app: &tauri::AppHandle,
    line: &str,
) {
    let trimmed = line.trim_end();
    if trimmed.is_empty() {
        return;
    }
    let entry = trimmed.to_owned();
    {
        let mut guard = logs.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(entry.clone());
        if guard.len() > 500 {
            let drain = guard.len() - 500;
            guard.drain(..drain);
        }
    }
    let spawn_worker = {
        let mut q = batcher.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.pending.push(entry);
        if q.pending.len() > 500 {
            let drain = q.pending.len() - 500;
            q.pending.drain(..drain);
        }
        if q.worker_active {
            false
        } else {
            q.worker_active = true;
            true
        }
    };
    if spawn_worker {
        let batcher_bg = Arc::clone(batcher);
        let app_bg = app.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let batch = {
                let mut q = batcher_bg.inner.lock().unwrap_or_else(|e| e.into_inner());
                if q.pending.is_empty() {
                    q.worker_active = false;
                    break;
                }
                std::mem::take(&mut q.pending)
            };
            let _ = app_bg.emit("session-log-batch", batch);
        });
    }
}

/// Immediately emits any buffered session log lines (`"session-log-batch"`) when a child process
/// finishes so final diagnostic lines appear without waiting for the next 100 ms tick.
fn flush_session_logs(batcher: &Arc<SessionLogBatcher>, app: &tauri::AppHandle) {
    let batch = {
        let mut q = batcher.inner.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut q.pending)
    };
    if !batch.is_empty() {
        let _ = app.emit("session-log-batch", batch);
    }
}

#[tauri::command]
pub fn get_bootstrap(state: State<'_, AppState>) -> BootstrapPayload {
    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let library = state.report.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let hardware = state.hardware.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let launch = state.launch_state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let warm = state
        .warm_progress
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot();
    let resolved_cache_dir = resolve_cache_dir(&cfg.cache_dir).display().to_string();
    let live_log_dir = live_log_dir().display().to_string();
    BootstrapPayload {
        app_version: env!("CARGO_PKG_VERSION").to_owned(),
        config: cfg,
        library,
        hardware,
        launch_status: LaunchStatusDto::from(&launch),
        warm_progress: warm,
        resolved_cache_dir,
        live_log_dir,
        os_arch: format!("{} / {}", std::env::consts::OS, std::env::consts::ARCH),
    }
}

#[tauri::command]
pub fn open_url(url: String) -> Result<(), String> {
    open_external_url(&url)
}

#[tauri::command]
pub async fn save_config(
    cfg: GlobalConfig,
    state: State<'_, AppState>,
) -> Result<HardwareReport, String> {
    let mut cfg = cfg;
    // #274 / #284: stored as plain scancodes with a known layout id and canonical controller
    // settings, whatever the UI sent.
    cfg.migrate();
    let config_path = state.config_dir.join("boxon-gui.toml");
    save_global_config(&config_path, &cfg).map_err(|e| e.to_string())?;
    let _ = write_overlay_conf(&state.config_dir, &cfg);
    *state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()) = cfg.clone();

    let hw = tauri::async_runtime::spawn_blocking(move || {
        detect_hardware(
            (!cfg.runtime_path.is_empty()).then(|| Path::new(&cfg.runtime_path)),
            (!cfg.wine_path.is_empty()).then(|| Path::new(&cfg.wine_path)),
            Path::new(&cfg.library_root),
            Path::new(&cfg.data_dir),
            (!cfg.gpu_selector.trim().is_empty()).then_some(cfg.gpu_selector.as_str()),
        )
    })
    .await
    .map_err(|e| e.to_string())?;

    *state.hardware.lock().unwrap_or_else(|e| e.into_inner()) = hw.clone();
    Ok(hw)
}

/// Probes host hardware/display off the GTK main thread and persists recommended settings.
#[tauri::command]
pub async fn auto_tune_system(
    window: tauri::Window,
    state: State<'_, AppState>,
) -> Result<AutoTuneReport, String> {
    let monitor = window
        .current_monitor()
        .ok()
        .flatten()
        .or_else(|| window.primary_monitor().ok().flatten());
    let display_hint = monitor.map(|m| {
        let size = m.size();
        (size.width, size.height, 60)
    });

    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let hw = state.hardware.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let config_dir = state.config_dir.clone();

    // INVARIANT: Run blocking GPU/runtime probes and config disk writes inside `spawn_blocking`
    // so the GTK UI thread never triggers `"boxon-gui" Is Not Responding`.
    let (resolved_hw, hw_refreshed, report) = tauri::async_runtime::spawn_blocking(move || {
        let preferred_gpu =
            (!cfg.gpu_selector.trim().is_empty()).then_some(cfg.gpu_selector.as_str());
        let (mut hw, refreshed) = if hw.gpus.is_empty() {
            (
                detect_hardware(
                    (!cfg.runtime_path.is_empty()).then(|| Path::new(&cfg.runtime_path)),
                    (!cfg.wine_path.is_empty()).then(|| Path::new(&cfg.wine_path)),
                    Path::new(&cfg.library_root),
                    Path::new(&cfg.data_dir),
                    preferred_gpu,
                ),
                true,
            )
        } else {
            (hw, false)
        };
        hw.selected_gpu = resolve_selected_gpu(&hw.gpus, preferred_gpu);
        let profile = probe_system_profile(&hw, display_hint);
        let report = recommend_settings(&cfg, &profile);
        let config_path = config_dir.join("boxon-gui.toml");
        save_global_config(&config_path, &report.config).map_err(|e| e.to_string())?;
        let _ = write_overlay_conf(&config_dir, &report.config);
        Ok::<_, String>((hw, refreshed, report))
    })
    .await
    .map_err(|e| e.to_string())??;

    if hw_refreshed {
        *state.hardware.lock().unwrap_or_else(|e| e.into_inner()) = resolved_hw;
    }
    *state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()) = report.config.clone();

    Ok(report)
}

#[tauri::command]
pub async fn rescan_library(
    root: String,
    state: State<'_, AppState>,
) -> Result<DiscoveryReport, String> {
    let mut cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    cfg.library_root = root.clone();
    save_global_config(&state.config_dir.join("boxon-gui.toml"), &cfg)
        .map_err(|e| e.to_string())?;
    *state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()) = cfg;

    let report = tauri::async_runtime::spawn_blocking(move || discover_library(Path::new(&root)))
        .await
        .map_err(|e| e.to_string())?;
    *state.report.lock().unwrap_or_else(|e| e.into_inner()) = report.clone();
    Ok(report)
}

#[tauri::command]
pub async fn refresh_hardware(state: State<'_, AppState>) -> Result<HardwareReport, String> {
    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let hw = tauri::async_runtime::spawn_blocking(move || {
        detect_hardware(
            (!cfg.runtime_path.is_empty()).then(|| Path::new(&cfg.runtime_path)),
            (!cfg.wine_path.is_empty()).then(|| Path::new(&cfg.wine_path)),
            Path::new(&cfg.library_root),
            Path::new(&cfg.data_dir),
            (!cfg.gpu_selector.trim().is_empty()).then_some(cfg.gpu_selector.as_str()),
        )
    })
    .await
    .map_err(|e| e.to_string())?;
    *state.hardware.lock().unwrap_or_else(|e| e.into_inner()) = hw.clone();
    Ok(hw)
}

#[tauri::command]
pub fn get_title_art(
    title_id: String,
    kind: String,
    state: State<'_, AppState>,
) -> Result<tauri::ipc::Response, String> {
    let Some(entry) = state.find_title(&title_id) else {
        return Ok(tauri::ipc::Response::new(Vec::<u8>::new()));
    };
    let path = match kind.as_str() {
        "splash" => entry.splash_image.or(entry.cover_image),
        _ => entry.cover_image.or(entry.splash_image),
    };
    let Some(img_path) = path else {
        return Ok(tauri::ipc::Response::new(Vec::<u8>::new()));
    };
    let bytes = std::fs::read(&img_path).unwrap_or_default();
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
pub fn get_title_override(
    title_id: String,
    state: State<'_, AppState>,
) -> Result<TitleOverrideConfig, String> {
    load_title_override(&state.config_dir.join("titles"), &title_id).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn save_title_override_cmd(
    title_id: String,
    fps: String,
    scale: String,
    state: State<'_, AppState>,
) -> Result<TitleOverrideConfig, String> {
    let fps_val = parse_optional_u32_range(&fps, 0, 240, "FPS limit")?;
    let scale_val = parse_optional_f32_range(&scale, 0.5, 1.0, "Resolution scale")?;
    let mut ov = load_title_override(&state.config_dir.join("titles"), &title_id)
        .unwrap_or_default();
    ov.fps_limit = fps_val;
    ov.render_scale = scale_val;
    save_title_override(&state.config_dir.join("titles"), &title_id, &ov)
        .map_err(|e| e.to_string())?;
    Ok(ov)
}

#[tauri::command]
pub fn reset_title_override_cmd(
    title_id: String,
    state: State<'_, AppState>,
) -> Result<TitleOverrideConfig, String> {
    reset_title_override(&state.config_dir.join("titles"), &title_id).map_err(|e| e.to_string())?;
    Ok(TitleOverrideConfig::default())
}

/// Prepares shaders/pipelines (when `warm_first` is set) and launches `title_id` without blocking
/// the GTK UI thread on disk walks or runtime binary probes.
#[tauri::command]
pub async fn launch_title(
    app: tauri::AppHandle,
    window: tauri::Window,
    title_id: String,
    warm_first: bool,
    state: State<'_, AppState>,
) -> Result<(), String> {
    if state
        .launch_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_active()
    {
        return Err("Stop the current session before launching another.".to_owned());
    }
    let entry = state
        .find_title(&title_id)
        .ok_or_else(|| "Select a valid title before launching.".to_owned())?;
    let exe = entry
        .executable
        .clone()
        .ok_or_else(|| format!("No executable was found for {}.", entry.display_name))?;
    let monitor_size = window
        .current_monitor()
        .ok()
        .flatten()
        .or_else(|| window.primary_monitor().ok().flatten())
        .map(|m| (m.size().width, m.size().height));

    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let launch_state = Arc::clone(&state.launch_state);
    let ctrl = Arc::clone(&state.launch_ctrl);
    let warm_progress = Arc::clone(&state.warm_progress);
    let skip_warm = Arc::clone(&state.skip_warm);
    let session_logs = Arc::clone(&state.session_logs);
    let log_batcher = Arc::clone(&state.log_batcher);
    let config_dir = state.config_dir.clone();
    let config_dir_probe = config_dir.clone();
    let entry_root = entry.root_dir.clone();
    let entry_tid = entry.title_id.clone();
    let telemetry_cfg = cfg.clone();
    let telemetry_hw = state.hardware.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let telemetry_lib = state.report.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let telemetry_root = entry_root.clone();
    let telemetry_exe = exe.clone();

    // INVARIANT: Offload `RuntimeProbe`, `write_overlay_conf`, and `compute_warm_stamp`
    // (`walk_dir_stats`) onto `spawn_blocking` so Play/Launch never freezes the GTK main loop.
    let (compat_data_dir, plan, pending_stamp, already_seeded) =
        tauri::async_runtime::spawn_blocking(move || {
            let rt_override =
                (!cfg.runtime_path.is_empty()).then(|| Path::new(cfg.runtime_path.as_str()));
            let wine_override =
                (!cfg.wine_path.is_empty()).then(|| Path::new(cfg.wine_path.as_str()));
            let ov = load_title_override(&config_dir_probe.join("titles"), &entry_tid).ok();
            let mut eff = EffectiveConfig::resolve(&cfg, ov.as_ref());
            // #284: the runtime publishes the prompt style here; Settings -> Controllers reads it.
            eff.prompt_style_file = crate::controllers::prompt_style_path(&config_dir_probe)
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
            let _ = write_overlay_conf(&config_dir_probe, &overlay_cfg);
            if (eff.diagnostic_log || !eff.launch_mode.eq_ignore_ascii_case("normal"))
                && let Ok(dir) = ensure_live_log_dir()
            {
                let _ = std::fs::remove_file(dir.join("shot.req"));
                let _ = std::fs::remove_file(dir.join("shot.trace"));
            }
            let scan_dir = resolve_shader_scan_dir(&entry_root);
            let shaders_opt = warm_first.then_some(scan_dir.as_path());
            let mut plan =
                LaunchPlan::build_warm_and_run_commands(&runtime, &exe, shaders_opt, &eff);
            // Boxon presents through `winex11`: refuse up front, with the fix, rather than
            // opening a window that never draws.
            if plan_needs_host_x11(&plan, &runtime) {
                check_x11_display(std::env::var("DISPLAY").ok().as_deref())?;
            }
            let overlay_rt = overlay_cfg.rt_enabled;
            let pending_stamp = warm_first.then(|| {
                compute_warm_stamp(
                    &scan_dir,
                    runtime.vk_store_bin.as_deref(),
                    &eff.backend,
                    &overlay_cfg.aniso,
                    overlay_rt,
                    plan_hw_rt(&plan),
                    &cfg.gpu_selector,
                    &eff.cache_dir,
                    &plan.env,
                )
            });
            let already_seeded = pending_stamp
                .as_ref()
                .is_some_and(|st| is_warm_stamp_current(&config_dir_probe, &entry_tid, st));
            if already_seeded {
                prune_already_seeded_plan(&mut plan);
            }
            Ok::<_, String>((
                runtime.compat_data_path.clone(),
                plan,
                pending_stamp,
                already_seeded,
            ))
        })
        .await
        .map_err(|e| e.to_string())??;

    let title_id_for_stamp = entry.title_id.clone();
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
        let mut lg = launch_state.lock().unwrap_or_else(|e| e.into_inner());
        if state.updating.load(Ordering::Acquire) {
            return Err("An update is currently being installed; wait for it to finish before launching.".to_owned());
        }
        if lg.is_active() {
            return Err("Stop the current session before launching another.".to_owned());
        }
        *lg = initial.clone();
    }

    skip_warm.store(false, Ordering::Release);
    ctrl.reset();
    session_logs.lock().unwrap_or_else(|e| e.into_inner()).clear();
    log_batcher
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pending
        .clear();
    push_session_log(
        &session_logs,
        &log_batcher,
        &app,
        &format!("[boxon] cmd: {}", plan.run_cmd.join(" ")),
    );
    if already_seeded {
        push_session_log(
            &session_logs,
            &log_batcher,
            &app,
            "[boxon] Game files unchanged since last scan; skipping full rescan and running incremental pipeline check.",
        );
    }

    if has_warm || has_bootstrap {
        let initial_stage = if has_bootstrap {
            "Preparing Wine prefix\u{2026}"
        } else if already_seeded {
            "Checking for new pipelines..."
        } else {
            "Scanning game files..."
        };
        *warm_progress.lock().unwrap_or_else(|e| e.into_inner()) =
            WarmProgress::start(&entry.display_name, initial_stage);
        emit_warm_progress(&app, &warm_progress);
    }
    emit_launch_status(&app, &initial);
    emit_notice(
        &app,
        "ok",
        "Starting:",
        format!("{} ({}) on Vulkan backend.", entry.display_name, entry.title_id),
    );

    let title_name = entry.display_name.clone();
    std::thread::spawn(move || {
        if let Some(ref dir) = compat_data_dir {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Some((_, prefix)) = plan.env.iter().find(|(k, _)| k == "WINEPREFIX")
            && let Some(parent) = Path::new(prefix).parent()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Some(ref step) = plan.prefix_bootstrap {
            // `proton runinprefix` never runs `setup_prefix()`: create the prefix once first.
            push_session_log(
                &session_logs,
                &log_batcher,
                &app,
                &format!("[boxon] {}: {}", step.label, step.cmd.join(" ")),
            );
            let logs_cb = Arc::clone(&session_logs);
            let batcher_cb = Arc::clone(&log_batcher);
            let app_cb = app.clone();
            let (prog, args) = step.cmd.split_first().expect("bootstrap command has a program");
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let (mut res, _) = run_isolated_child_streaming(
                Path::new(prog),
                &arg_refs,
                &step.env,
                None,
                &ctrl,
                move |line| push_session_log(&logs_cb, &batcher_cb, &app_cb, line),
            );
            flush_session_logs(&log_batcher, &app);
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
                finalize_warm_progress(&warm_progress, &res, String::new());
                emit_warm_progress(&app, &warm_progress);
                *launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
                emit_launch_status(&app, &res);
                if let LaunchStatus::Failed(ref err) = res {
                    emit_notice(&app, "fault", "Wine prefix setup failed:", err.clone());
                    let logs_snap = session_logs.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    crate::telemetry::capture_session_report(
                        &app,
                        telemetry_cfg,
                        telemetry_hw,
                        telemetry_lib,
                        &res,
                        &logs_snap,
                        crate::telemetry::CaptureTitle {
                            name: Some(&title_name),
                            root: Some(&telemetry_root),
                            exe: Some(&telemetry_exe),
                        },
                    );
                }
                return;
            }
            if has_warm {
                warm_progress.lock().unwrap_or_else(|e| e.into_inner()).stage =
                    "Scanning game files...".to_owned();
            } else {
                let mut p = warm_progress.lock().unwrap_or_else(|e| e.into_inner());
                p.active = false;
                p.finished_ok = Some(true);
                p.stage = "Wine prefix ready".to_owned();
                p.detail = "Wine prefix created.".to_owned();
            }
            emit_warm_progress(&app, &warm_progress);
        }
        if has_warm {
            let (warm_res, _) = run_warm_pipeline(
                &plan,
                &ctrl,
                &warm_progress,
                &session_logs,
                &log_batcher,
                &app,
            );
            if matches!(warm_res, LaunchStatus::Stopped) && skip_warm.swap(false, Ordering::AcqRel)
            {
                ctrl.reset();
                emit_notice(
                    &app,
                    "info",
                    "Skipped preparation:",
                    format!("Launching {title_name} immediately..."),
                );
            } else if matches!(warm_res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
                *launch_state.lock().unwrap_or_else(|e| e.into_inner()) = warm_res.clone();
                emit_launch_status(&app, &warm_res);
                if let LaunchStatus::Failed(ref err) = warm_res {
                    emit_notice(&app, "fault", "Preparation failed:", err.clone());
                    let logs_snap = session_logs.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    crate::telemetry::capture_session_report(
                        &app,
                        telemetry_cfg,
                        telemetry_hw,
                        telemetry_lib,
                        &warm_res,
                        &logs_snap,
                        crate::telemetry::CaptureTitle {
                            name: Some(&title_name),
                            root: Some(&telemetry_root),
                            exe: Some(&telemetry_exe),
                        },
                    );
                }
                return;
            } else if matches!(warm_res, LaunchStatus::Exited(0))
                && let Some(ref stamp) = pending_stamp
            {
                let _ = save_warm_stamp(&config_dir, &title_id_for_stamp, stamp);
            }
        }
        *launch_state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Running;
        emit_launch_status(&app, &LaunchStatus::Running);
        if let Some((prog, args)) = plan.run_cmd.split_first() {
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let logs_cb = Arc::clone(&session_logs);
            let batcher_cb = Arc::clone(&log_batcher);
            let app_cb = app.clone();
            let (res, _) = run_isolated_child_streaming(
                Path::new(prog),
                &arg_refs,
                &plan.env,
                None,
                &ctrl,
                move |line| push_session_log(&logs_cb, &batcher_cb, &app_cb, line),
            );
            *launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
            emit_launch_status(&app, &res);
            match &res {
                LaunchStatus::Failed(err) => {
                    push_session_log(
                        &session_logs,
                        &log_batcher,
                        &app,
                        &format!("[boxon] exited: {err}"),
                    );
                    emit_notice(&app, "fault", "Launch failed:", err.clone());
                }
                LaunchStatus::Stopped => {
                    push_session_log(
                        &session_logs,
                        &log_batcher,
                        &app,
                        "[boxon] stopped by user",
                    );
                    emit_notice(&app, "info", "Stopped:", format!("Stopped {title_name}."));
                }
                other => {
                    push_session_log(
                        &session_logs,
                        &log_batcher,
                        &app,
                        &format!("[boxon] finished: {}", other.display_label()),
                    );
                }
            }
            flush_session_logs(&log_batcher, &app);
            let logs_snap = session_logs.lock().unwrap_or_else(|e| e.into_inner()).clone();
            crate::telemetry::capture_session_report(
                &app,
                telemetry_cfg,
                telemetry_hw,
                telemetry_lib,
                &res,
                &logs_snap,
                crate::telemetry::CaptureTitle {
                    name: Some(&title_name),
                    root: Some(&telemetry_root),
                    exe: Some(&telemetry_exe),
                },
            );
        }
    });

    Ok(())
}

/// Synchronizes `overlay.conf`, checks the per-RT `WarmStamp` off the GTK main thread, and runs
/// offline shader/pipeline preparation for `title_id`.
#[tauri::command]
pub async fn warm_title(
    app: tauri::AppHandle,
    title_id: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    if state
        .launch_state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_active()
    {
        return Err("Stop or wait for the active process before preparing shaders.".to_owned());
    }
    let entry = state
        .find_title(&title_id)
        .ok_or_else(|| "Select a game in Library first.".to_owned())?;
    let exe = entry
        .executable
        .clone()
        .unwrap_or_else(|| entry.root_dir.join("game.exe"));

    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let launch_state = Arc::clone(&state.launch_state);
    let ctrl = Arc::clone(&state.launch_ctrl);
    let warm_progress = Arc::clone(&state.warm_progress);
    let session_logs = Arc::clone(&state.session_logs);
    let log_batcher = Arc::clone(&state.log_batcher);
    let skip_warm = Arc::clone(&state.skip_warm);
    let title_name = entry.display_name.clone();
    let config_dir = state.config_dir.clone();
    let config_dir_probe = config_dir.clone();
    let title_id_for_stamp = entry.title_id.clone();
    let entry_tid = entry.title_id.clone();
    let entry_root = entry.root_dir.clone();

    // INVARIANT: Keep `warm_title` in strict parity with `launch_title` (`write_overlay_conf`,
    // per-RT `is_warm_stamp_current`, and `prune_already_seeded_plan`) inside `spawn_blocking`.
    let (scan_dir, plan, expected_stamp, already_seeded) =
        tauri::async_runtime::spawn_blocking(move || {
            let scan_dir = resolve_shader_scan_dir(&entry_root);
            let rt_override =
                (!cfg.runtime_path.is_empty()).then(|| Path::new(cfg.runtime_path.as_str()));
            let wine_override =
                (!cfg.wine_path.is_empty()).then(|| Path::new(cfg.wine_path.as_str()));
            let ov = load_title_override(&config_dir_probe.join("titles"), &entry_tid).ok();
            let eff = EffectiveConfig::resolve(&cfg, ov.as_ref());
            let runtime = RuntimeProbe::find_runtime_for_mode(
                rt_override,
                wine_override,
                eff.launch_mode.eq_ignore_ascii_case("diagnostic"),
            )
            .map_err(|e| e.to_string())?;
            let overlay_cfg = effective_overlay_config(&cfg, &eff);
            let _ = write_overlay_conf(&config_dir_probe, &overlay_cfg);
            let mut plan =
                LaunchPlan::build_warm_and_run_commands(&runtime, &exe, Some(&scan_dir), &eff);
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
                is_warm_stamp_current(&config_dir_probe, &entry_tid, &expected_stamp);
            if already_seeded {
                prune_already_seeded_plan(&mut plan);
            }
            Ok::<_, String>((scan_dir, plan, expected_stamp, already_seeded))
        })
        .await
        .map_err(|e| e.to_string())??;

    {
        let mut lg = launch_state.lock().unwrap_or_else(|e| e.into_inner());
        if lg.is_active() {
            return Err("Stop or wait for the active process before preparing shaders.".to_owned());
        }
        if state.updating.load(Ordering::Acquire) {
            return Err("An update is currently being installed; wait for it to finish before preparing shaders.".to_owned());
        }
        *lg = LaunchStatus::Warming;
    }

    skip_warm.store(false, Ordering::Release);
    ctrl.reset();
    if already_seeded {
        push_session_log(
            &session_logs,
            &log_batcher,
            &app,
            "[boxon] Game files unchanged since last scan; skipping full rescan and running incremental pipeline check.",
        );
    }
    let initial_stage = if already_seeded {
        "Checking for new pipelines..."
    } else {
        "Scanning game files..."
    };
    *warm_progress.lock().unwrap_or_else(|e| e.into_inner()) =
        WarmProgress::start(&title_name, initial_stage);
    emit_warm_progress(&app, &warm_progress);
    emit_launch_status(&app, &LaunchStatus::Warming);
    emit_notice(
        &app,
        "info",
        "Preparing:",
        format!("Scanning {} for {}.", scan_dir.display(), title_name),
    );

    std::thread::spawn(move || {
        let (res, summary) = if plan.warm_cmd.is_some() || !plan.pipeline_steps.is_empty() {
            run_warm_pipeline(
                &plan,
                &ctrl,
                &warm_progress,
                &session_logs,
                &log_batcher,
                &app,
            )
        } else {
            let ok = LaunchStatus::Exited(0);
            let msg = "No shaders or pipelines needed preparation.".to_owned();
            finalize_warm_progress(&warm_progress, &ok, msg.clone());
            emit_warm_progress(&app, &warm_progress);
            (ok, msg)
        };
        if matches!(res, LaunchStatus::Exited(0)) {
            let _ = save_warm_stamp(&config_dir, &title_id_for_stamp, &expected_stamp);
        }
        *launch_state.lock().unwrap_or_else(|e| e.into_inner()) = res.clone();
        emit_launch_status(&app, &res);
        match &res {
            LaunchStatus::Exited(0) => {
                emit_notice(
                    &app,
                    "ok",
                    "Shaders & pipelines ready:",
                    format!("{title_name}: {summary}"),
                );
            }
            LaunchStatus::Stopped => {
                emit_notice(
                    &app,
                    "info",
                    "Stopped:",
                    format!("Stopped preparation for {title_name}."),
                );
            }
            LaunchStatus::Failed(err) => {
                emit_notice(&app, "fault", "Preparation failed:", err.clone());
            }
            other => {
                emit_notice(&app, "info", "Finished:", other.display_label());
            }
        }
    });

    Ok(())
}

#[tauri::command]
pub fn stop_active(app: tauri::AppHandle, state: State<'_, AppState>) {
    state.skip_warm.store(false, Ordering::Release);
    state.launch_ctrl.request_stop();
    emit_notice(&app, "info", "Stopping:", "Requested the active session to stop.");
}

#[tauri::command]
pub fn skip_warm_to_launch(state: State<'_, AppState>) {
    state.skip_warm.store(true, Ordering::Release);
    state.launch_ctrl.request_stop();
}

#[tauri::command]
pub fn get_session_logs(state: State<'_, AppState>) -> Vec<String> {
    state
        .session_logs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

#[tauri::command]
pub fn clear_session_logs(state: State<'_, AppState>) {
    state
        .session_logs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    state
        .log_batcher
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pending
        .clear();
}

#[tauri::command]
pub fn open_diagnostic_log() -> Result<(), String> {
    let dir = ensure_live_log_dir()
        .map_err(|e| format!("Could not create {}: {e}", live_log_dir().display()))?;
    open_in_file_manager(&dir)
}

#[tauri::command]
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

#[tauri::command]
pub async fn clear_shader_cache(state: State<'_, AppState>) -> Result<ClearCacheResult, String> {
    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let resolved = resolve_cache_dir(&cfg.cache_dir);
    let path_str = resolved.display().to_string();
    let config_dir = state.config_dir.clone();
    let (files, bytes) = tauri::async_runtime::spawn_blocking(move || {
        let res = clear_shader_cache_dir(&resolved)?;
        clear_all_warm_stamps(&config_dir);
        Ok::<_, String>(res)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(ClearCacheResult {
        files,
        bytes,
        path: path_str,
    })
}

#[tauri::command]
pub async fn pick_directory(title: String, start_dir: String) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let start = (!start_dir.trim().is_empty()).then(|| Path::new(start_dir.trim()));
        pick_folder(&title, start).map(|p| p.display().to_string())
    })
    .await
    .ok()
    .flatten()
}

#[tauri::command]
pub async fn pick_file_dialog(title: String, start_dir: String) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let start = if start_dir.trim().is_empty() {
            None
        } else {
            let p = Path::new(start_dir.trim());
            if p.is_file() { p.parent() } else { Some(p) }
        };
        pick_file(&title, start).map(|p| p.display().to_string())
    })
    .await
    .ok()
    .flatten()
}

#[tauri::command]
pub fn open_folder(path: String) -> Result<(), String> {
    open_in_file_manager(Path::new(&path))
}

#[tauri::command]
pub fn build_diagnostics(state: State<'_, AppState>) -> String {
    let cfg = state.global_cfg.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let hw = state.hardware.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let report = state.report.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let launch = state.launch_state.lock().unwrap_or_else(|e| e.into_inner()).clone();

    let mut lines = vec![
        "Boxon Launcher Diagnostics".to_owned(),
        format!("OS / Arch: {} / {}", std::env::consts::OS, std::env::consts::ARCH),
        "Backend: vulkan".to_owned(),
        format!(
            "Render Scale: {:.2} | FPS Limit: {}",
            cfg.render_scale,
            if cfg.fps_title_native {
                "Title Native".to_owned()
            } else if cfg.fps_limit == 0 {
                "Uncapped (0)".to_owned()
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
        lines.push(format!("- {} [{}] (usable={}): {}", g.name, g.kind, g.usable, g.detail));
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

#[tauri::command]
pub fn list_saves(root: String) -> Result<Vec<SaveContainerDto>, String> {
    let list = list_containers(Path::new(&root)).map_err(|e| e.to_string())?;
    Ok(list
        .into_iter()
        .map(|c| SaveContainerDto {
            name: c.name,
            display: c.display,
            version: c.version,
            dir: c.dir,
            blobs: c
                .blobs
                .into_iter()
                .map(|(name, size)| SaveBlobDto { name, size })
                .collect(),
        })
        .collect())
}

#[tauri::command]
pub fn backup_saves(root: String, backup_dir: String) -> Result<usize, String> {
    backup_save_root(Path::new(&root), Path::new(&backup_dir)).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn export_save(root: String, name: String, backup_dir: String) -> Result<usize, String> {
    let dest = PathBuf::from(backup_dir.trim()).join(&name);
    export_container(Path::new(&root), &name, &dest)
        .map(|files| files.len())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn import_save(root: String, slot: String, src: String) -> Result<String, String> {
    let ver = import_container(Path::new(&root), &slot, "save.dat", Path::new(&src), None)
        .map_err(|e| e.to_string())?;
    if let Ok(bytes) = std::fs::read(&src)
        && let Ok(meta) = inspect_blob_metadata(None, &bytes)
    {
        Ok(format!("v{ver} (format {}, {} bytes)", meta.format, meta.payload_len))
    } else {
        Ok(format!("Saved slot updated to v{ver}"))
    }
}

#[tauri::command]
pub fn load_profile(path: String) -> Result<TitleProfileDocument, String> {
    load_profile_doc(Path::new(&path)).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn save_profile(path: String, doc: TitleProfileDocument) -> Result<(), String> {
    save_profile_doc(Path::new(&path), &doc).map_err(|e| e.to_string())
}

fn finalize_warm_progress(progress: &Arc<Mutex<WarmProgress>>, status: &LaunchStatus, detail: String) {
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
    batcher: &Arc<SessionLogBatcher>,
    app: &tauri::AppHandle,
) -> (LaunchStatus, String) {
    let mut summaries = Vec::new();
    if let Some(ref warm) = plan.warm_cmd
        && let Some((prog, args)) = warm.split_first()
    {
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let progress_cb = Arc::clone(progress);
        let logs_cb = Arc::clone(logs);
        let batcher_cb = Arc::clone(batcher);
        let app_cb = app.clone();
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
                    emit_warm_progress(&app_cb, &progress_cb);
                } else {
                    push_session_log(&logs_cb, &batcher_cb, &app_cb, line);
                }
            },
        );
        flush_session_logs(batcher, app);
        if matches!(res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
            finalize_warm_progress(progress, &res, String::new());
            emit_warm_progress(app, progress);
            return (res, String::new());
        }
        summaries.push(summarize_translate_output(&stdout));
    }

    let mut noted_empty_store = false;
    for step in &plan.pipeline_steps {
        if ctrl.is_stop_requested() {
            let st = LaunchStatus::Stopped;
            finalize_warm_progress(progress, &st, String::new());
            emit_warm_progress(app, progress);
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
        emit_warm_progress(app, progress);

        let Some((prog, args)) = step.cmd.split_first() else {
            continue;
        };
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let progress_cb = Arc::clone(progress);
        let logs_cb = Arc::clone(logs);
        let batcher_cb = Arc::clone(batcher);
        let app_cb = app.clone();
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
                    emit_warm_progress(&app_cb, &progress_cb);
                }
                push_session_log(&logs_cb, &batcher_cb, &app_cb, line);
            },
        );
        flush_session_logs(batcher, app);
        match step_res {
            LaunchStatus::Exited(0) => {
                if let Some(sum) = summarize_pipeline_output(&step_stdout) {
                    summaries.push(sum);
                }
            }
            LaunchStatus::Stopped => {
                finalize_warm_progress(progress, &LaunchStatus::Stopped, String::new());
                emit_warm_progress(app, progress);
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
                    emit_warm_progress(app, progress);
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
    emit_warm_progress(app, progress);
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

/// The launcher's default save/data directory: the one `boxon-core` (the CLI and the Wine run's
/// `BOXON_DATA_DIR`) resolves, `<XDG data>/boxon/data`, so the Saves panel, the CLI and the title
/// all see the same containers. A launcher that predates the shared path kept them in
/// `<XDG data>/boxon/saves`; that directory is still used (read and written in place, never
/// moved) while the shared one does not exist yet.
pub(crate) fn default_data_dir() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let legacy = env("XDG_DATA_HOME")
        .map(|xdg| xdg.join("boxon").join("saves"))
        .or_else(|| env("HOME").map(|h| h.join(".local/share/boxon/saves")));
    let shared = boxon_core::config::default_data_dir()
        .unwrap_or_else(|_| PathBuf::from(".boxon-data"));
    choose_data_dir(shared, legacy)
}

/// `shared` unless it is not the primary `boxon/data` directory or does not exist yet and the
/// `legacy` launcher `saves` directory does.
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
/// INVARIANT (#fatal-launch): only the tool's own `no recorded pipelines` message is benign. A
/// `could not start .../dxil-probe: No such file or directory`, a missing `translate-dir` or any
/// other "missing" / "not found" / "empty" failure is a broken install, and treating it as an
/// empty store launched the title into a black screen.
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
    /// Hardware ray query / RTAS (`BOXON_HW_RT`, opt-in since v0.9.0). Deliberately *no*
    /// `#[serde(default)]`: a stamp saved before the field existed was warmed with hardware RT on
    /// (the old default) and must fail to parse, so the default-off cache is warmed again.
    hw_rt: bool,
    #[serde(default)]
    gpu_selector: String,
    /// INVARIANT (#320): Track cache/store paths so switching `BOXON_CACHE_DIR` or isolating
    /// `VKB_SHADER_STORE` / `VKB_PIPELINE_CACHE` invalidates any prior warm stamp.
    #[serde(default)]
    cache_dir: String,
    #[serde(default)]
    shader_store: String,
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

/// Resolves the tool mtime for `stem`, honoring an explicit `env_var` override (in `plan_env` or
/// the process environment) before falling back to a sibling next to `vk_store`.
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

/// Whether the launch plan exports `BOXON_HW_RT=1` (hardware ray query / RTAS, opt-in since
/// v0.9.0; `runner.rs` always pushes the explicit value), i.e. which shader-cache key the warm step
/// fills. A missing value reads as the default, off.
fn plan_hw_rt(plan: &LaunchPlan) -> bool {
    plan.env.iter().rev().find(|(k, _)| k == "BOXON_HW_RT").is_some_and(|(_, v)| v == "1")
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
    let dxil_probe_mtime_secs =
        tool_mtime_secs(vk_store, "dxil-probe", "VKB_DXIL_PROBE", plan_env);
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
        gpu_selector: gpu_selector.to_owned(),
        cache_dir: cache_dir.trim().to_owned(),
        shader_store: env_override_value(plan_env, "VKB_SHADER_STORE"),
        pipeline_cache: env_override_value(plan_env, "VKB_PIPELINE_CACHE"),
    }
}

/// Resolves the per-title, per-RT warm-stamp path (`<title_id>-rt1.toml` / `<title_id>-rt0.toml`).
///
/// // INVARIANT: Key warm stamps by `(title_id, rt_enabled)` so `RT=1` and `RT=0` warm stamps
/// // coexist without invalidating each other when toggling ray tracing.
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

        let (count, bytes) = clear_shader_cache_dir(tmp.path()).expect("cache clear should succeed");
        assert_eq!(count, 2);
        assert_eq!(bytes, 192);
        assert!(tmp.path().is_dir());
        assert!(!tmp.path().join("a.bin").exists());
        assert!(!nested.exists());
    }

    #[test]
    fn override_input_validation_rejects_bad_values() {
        assert_eq!(parse_optional_u32_range("", 0, 240, "FPS").unwrap(), None);
        assert_eq!(parse_optional_u32_range("60", 0, 240, "FPS").unwrap(), Some(60));
        assert!(parse_optional_u32_range("999", 0, 240, "FPS").is_err());
        assert!(parse_optional_u32_range("abc", 0, 240, "FPS").is_err());

        assert_eq!(parse_optional_f32_range("", 0.5, 1.0, "Scale").unwrap(), None);
        assert!(parse_optional_f32_range("1.25", 0.5, 1.0, "Scale").is_err());
        assert!(parse_optional_f32_range("0.75", 0.5, 1.0, "Scale").unwrap().is_some());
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

        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): the hardware-RT opt-in keys the warm stamp, and a
        // stamp saved before the field existed (warmed with hardware RT on) is never current.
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
        assert!(toml::from_str::<WarmStamp>(&legacy).is_err(), "legacy stamp must not parse");

        // INVARIANT (#320): switching cache_dir, VKB_SHADER_STORE, or VKB_PIPELINE_CACHE must
        // invalidate the warm stamp.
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
        let translate_dir = tmp.path().join(if cfg!(windows) { "translate-dir.exe" } else { "translate-dir" });
        let dxil_probe = tmp.path().join(if cfg!(windows) { "dxil-probe.exe" } else { "dxil-probe" });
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
        std::fs::OpenOptions::new().write(true).open(&translate_dir).unwrap().set_modified(future).unwrap();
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
        std::fs::OpenOptions::new().write(true).open(&dxil_probe).unwrap().set_modified(future2).unwrap();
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

        // Explicit VKB_TRANSLATE_DIR / VKB_DXIL_PROBE overrides take precedence over sibling tools.
        let alt_td = tmp.path().join("alt-translate-dir");
        std::fs::write(&alt_td, b"td-alt").unwrap();
        let future3 = future2 + std::time::Duration::from_secs(15);
        std::fs::OpenOptions::new().write(true).open(&alt_td).unwrap().set_modified(future3).unwrap();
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
        assert_eq!(override_stamp.translate_dir_mtime_secs, file_mtime_secs(&alt_td));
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
        // A broken install must surface, not pose as an empty store (black screen at launch).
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

        // Nothing exists yet: the shared `boxon/data`, the directory `boxon-core` (CLI, Wine run)
        // resolves, not a launcher-only `saves`.
        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), data);
        // A pre-existing launcher `saves` directory keeps being used until `data` exists.
        std::fs::create_dir_all(&saves).unwrap();
        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), saves);
        std::fs::create_dir_all(&data).unwrap();
        assert_eq!(choose_data_dir(data.clone(), Some(saves.clone())), data);
        // A non-boxon `data` directory does not hide the launcher's `saves`.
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
}

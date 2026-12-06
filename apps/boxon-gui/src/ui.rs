//! Boxon Revision 3 desktop launcher UI (`Setup`, `Library`, `Preparation`, `Overlay & Profiles`, `Saves`, `Settings`, `Problems`).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, RichText, Stroke, Vec2};

use crate::config::{
    EffectiveConfig, GlobalConfig, TitleOverrideConfig, load_global_config, load_title_override,
    reset_title_override, save_global_config, save_title_override,
};
use crate::desktop::{
    PickerOutcome, PickerTarget, open_in_file_manager, sanitize_home_in_text, spawn_picker,
};
use crate::gpu::{HardwareReport, detect_hardware};
use crate::library::{DiscoveryReport, TitleEntry, discover_library};
use crate::runner::{
    LaunchController, LaunchPlan, LaunchStatus, RuntimeProbe, run_isolated_child_cancellable,
    run_isolated_child_with_output,
};
use crate::saves::{
    backup_save_root, export_container, import_container, inspect_blob_metadata, list_containers,
};
use crate::schema::{TitleProfileDocument, load_profile_doc, save_profile_doc};
use crate::theme::{
    Palette, Tone, apply_theme, info_tip, keycap, notice_banner, paint_boxon_brand, panel_frame,
    primary_button, secondary_button, status_pill, stop_button,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    SetupGraphics,
    SetupFolder,
    SetupReady,
    Library,
    Preparation,
    OverlayProfiles,
    Saves,
    Settings,
    Problems,
}

/// Top-level Revision 3 launcher application state.
pub struct BoxonApp {
    view: View,
    config_dir: PathBuf,
    global_cfg: GlobalConfig,
    hardware: HardwareReport,
    report: DiscoveryReport,
    selected_idx: Option<usize>,
    title_override: TitleOverrideConfig,
    override_fps_buf: String,
    override_scale_buf: String,
    profile_path_buf: String,
    profile_doc: Option<TitleProfileDocument>,
    schema_feedback: String,
    save_root_buf: String,
    backup_dir_buf: String,
    import_src_buf: String,
    import_container_buf: String,
    containers: Vec<boxon_hle::modules::xgamesave::SaveContainerSummary>,
    confirm_clear_cache: bool,
    status_tone: Tone,
    status_prefix: String,
    status_line: String,
    launch_state: Arc<Mutex<LaunchStatus>>,
    launch_ctrl: Arc<LaunchController>,
    pending_picker: Arc<Mutex<Option<PickerOutcome>>>,
    hardware_busy: bool,
    pending_hardware: Arc<Mutex<Option<HardwareReport>>>,
    library_busy: bool,
    pending_library: Arc<Mutex<Option<(PathBuf, DiscoveryReport)>>>,
    pending_notice: Arc<Mutex<Option<(Tone, String, String)>>>,
    theme_applied_dark: Option<bool>,
}

impl Default for BoxonApp {
    fn default() -> Self {
        let config_dir = default_config_dir();
        let mut global_cfg =
            load_global_config(&config_dir.join("boxon-gui.toml")).unwrap_or_default();
        if global_cfg.data_dir.is_empty() {
            global_cfg.data_dir = default_data_dir().display().to_string();
        }
        let lib_path = PathBuf::from(&global_cfg.library_root);
        let data_path = PathBuf::from(&global_cfg.data_dir);
        let hardware = detect_hardware(
            (!global_cfg.runtime_path.is_empty()).then(|| Path::new(&global_cfg.runtime_path)),
            (!global_cfg.wine_path.is_empty()).then(|| Path::new(&global_cfg.wine_path)),
            &lib_path,
            &data_path,
        );
        let report = if global_cfg.library_root.is_empty() {
            DiscoveryReport::default()
        } else {
            discover_library(&lib_path)
        };
        let initial_view = if !hardware.all_ok() && global_cfg.setup_completed {
            View::Problems
        } else if global_cfg.setup_completed || !report.entries.is_empty() {
            View::Library
        } else {
            View::SetupGraphics
        };
        let selected_idx = (!report.entries.is_empty()).then_some(0);
        let mut app = Self {
            view: initial_view,
            config_dir,
            global_cfg,
            hardware,
            report,
            selected_idx,
            title_override: TitleOverrideConfig::default(),
            override_fps_buf: String::new(),
            override_scale_buf: String::new(),
            profile_path_buf: String::new(),
            profile_doc: None,
            schema_feedback: String::new(),
            save_root_buf: data_path.display().to_string(),
            backup_dir_buf: String::new(),
            import_src_buf: String::new(),
            import_container_buf: "slot_01".to_owned(),
            containers: Vec::new(),
            confirm_clear_cache: false,
            status_tone: Tone::Info,
            status_prefix: "Ready:".to_owned(),
            status_line: "Boxon detected your hardware and is ready to prepare or run titles."
                .to_owned(),
            launch_state: Arc::new(Mutex::new(LaunchStatus::Idle)),
            launch_ctrl: Arc::new(LaunchController::default()),
            pending_picker: Arc::new(Mutex::new(None)),
            hardware_busy: false,
            pending_hardware: Arc::new(Mutex::new(None)),
            library_busy: false,
            pending_library: Arc::new(Mutex::new(None)),
            pending_notice: Arc::new(Mutex::new(None)),
            theme_applied_dark: None,
        };
        if let Some(idx) = app.selected_idx {
            app.select_title(idx);
        }
        app
    }
}

fn default_config_dir() -> PathBuf {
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

fn default_data_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("boxon").join("saves");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("boxon")
            .join("saves");
    }
    PathBuf::from(".boxon-saves")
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

impl BoxonApp {
    /// Creates a new Revision 3 launcher window state backed by default configuration paths.
    pub fn new() -> Self {
        Self::default()
    }

    fn set_notice(&mut self, tone: Tone, prefix: &str, msg: impl Into<String>) {
        self.status_tone = tone;
        self.status_prefix = prefix.to_owned();
        self.status_line = msg.into();
    }

    fn save_global(&mut self) -> bool {
        match save_global_config(&self.config_dir.join("boxon-gui.toml"), &self.global_cfg) {
            Ok(()) => true,
            Err(e) => {
                self.set_notice(Tone::Fault, "Could not save settings:", e.to_string());
                false
            }
        }
    }

    fn poll_background_tasks(&mut self, ctx: &egui::Context) {
        let picked = self
            .pending_picker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(outcome) = picked {
            let path_str = outcome.path.display().to_string();
            match outcome.target {
                PickerTarget::LibraryRoot => {
                    self.global_cfg.library_root = path_str;
                    let _ = self.save_global();
                    self.rescan_library_async(ctx);
                }
                PickerTarget::SaveRoot => self.save_root_buf = path_str,
                PickerTarget::BackupDir => self.backup_dir_buf = path_str,
                PickerTarget::ImportFile => self.import_src_buf = path_str,
                PickerTarget::ProfileToml => {
                    self.profile_path_buf = path_str;
                    match load_profile_doc(&outcome.path) {
                        Ok(doc) => {
                            self.profile_doc = Some(doc);
                            self.schema_feedback = "Loaded profile file.".to_owned();
                        }
                        Err(e) => self.schema_feedback = format!("Load error: {e}"),
                    }
                }
                PickerTarget::CacheDir => self.global_cfg.cache_dir = path_str,
                PickerTarget::RuntimeBin => self.global_cfg.runtime_path = path_str,
                PickerTarget::WineBin => self.global_cfg.wine_path = path_str,
            }
        }

        let hw_done = self
            .pending_hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(hw) = hw_done {
            self.hardware = hw;
            self.hardware_busy = false;
        }

        let lib_done = self
            .pending_library
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((root, rep)) = lib_done {
            self.report = rep;
            self.library_busy = false;
            self.selected_idx = (!self.report.entries.is_empty()).then_some(0);
            if let Some(idx) = self.selected_idx {
                self.select_title(idx);
            }
            self.set_notice(
                if self.report.entries.is_empty() {
                    Tone::Warn
                } else {
                    Tone::Ok
                },
                "Scan complete:",
                format!(
                    "{} game(s) found in {} ({} skipped).",
                    self.report.entries.len(),
                    root.display(),
                    self.report.skipped.len()
                ),
            );
            self.refresh_hardware_async(ctx);
        }

        let notice = self
            .pending_notice
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((tone, prefix, msg)) = notice {
            self.set_notice(tone, &prefix, msg);
        }
    }

    fn browse_button(
        &self,
        ui: &mut egui::Ui,
        p: &Palette,
        target: PickerTarget,
        is_dir: bool,
        title: &str,
        current_path: &str,
    ) {
        if secondary_button(ui, p, "Browse...").clicked() {
            let start = Path::new(current_path);
            let start_dir = if current_path.is_empty() {
                None
            } else if start.is_file() {
                start.parent()
            } else {
                Some(start)
            };
            spawn_picker(
                target,
                is_dir,
                title,
                start_dir,
                Arc::clone(&self.pending_picker),
                ui.ctx().clone(),
            );
        }
    }

    fn open_folder_button(&mut self, ui: &mut egui::Ui, p: &Palette, label: &str, target: &Path) {
        if secondary_button(ui, p, label).clicked()
            && let Err(err) = open_in_file_manager(target)
        {
            self.set_notice(Tone::Fault, "Could not open folder:", err);
        }
    }

    fn build_diagnostics_report(&self, launch_snapshot: &LaunchStatus) -> String {
        let mut lines = vec![
            "Boxon Launcher Diagnostics".to_owned(),
            format!("OS / Arch: {} / {}", std::env::consts::OS, std::env::consts::ARCH),
            format!("Backend: {}", self.global_cfg.backend),
            format!(
                "Render Scale: {:.2} | FPS Limit: {}",
                self.global_cfg.render_scale, self.global_cfg.fps_limit
            ),
            format!("Active GPU: {}", self.hardware.active_gpu_name()),
            format!("Library Games: {}", self.report.entries.len()),
            format!("Last Session State: {}", launch_snapshot.display_label()),
            String::new(),
            "Detected Graphics Adapters:".to_owned(),
        ];
        for g in &self.hardware.gpus {
            lines.push(format!("- {} [{}] (usable={}): {}", g.name, g.kind, g.usable, g.detail));
        }
        lines.push(String::new());
        lines.push("Readiness Checks:".to_owned());
        for c in &self.hardware.checks {
            let tag = if c.ok { "OK" } else { "ISSUE" };
            lines.push(format!("- [{tag}] {}: {}", c.label, c.why));
        }
        let home_env = std::env::var("HOME")
            .ok()
            .or_else(|| std::env::var("USERPROFILE").ok());
        sanitize_home_in_text(&lines.join("\n"), home_env.as_deref())
    }

    fn copy_diagnostics_button(
        &mut self,
        ui: &mut egui::Ui,
        p: &Palette,
        launch_snapshot: &LaunchStatus,
    ) {
        if secondary_button(ui, p, "Copy diagnostics").clicked() {
            let report = self.build_diagnostics_report(launch_snapshot);
            ui.ctx().copy_text(report);
            self.set_notice(
                Tone::Ok,
                "Copied:",
                "System and runtime diagnostics copied to clipboard.",
            );
        }
    }

    fn refresh_hardware_async(&mut self, ctx: &egui::Context) {
        if self.hardware_busy {
            return;
        }
        self.hardware_busy = true;
        let rt = (!self.global_cfg.runtime_path.is_empty())
            .then(|| PathBuf::from(&self.global_cfg.runtime_path));
        let wine = (!self.global_cfg.wine_path.is_empty())
            .then(|| PathBuf::from(&self.global_cfg.wine_path));
        let lib_root = PathBuf::from(&self.global_cfg.library_root);
        let data_dir = PathBuf::from(&self.global_cfg.data_dir);
        let slot = Arc::clone(&self.pending_hardware);
        let repaint = ctx.clone();
        repaint.request_repaint();
        std::thread::spawn(move || {
            let hw = detect_hardware(rt.as_deref(), wine.as_deref(), &lib_root, &data_dir);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(hw);
            repaint.request_repaint();
        });
    }

    fn selected_entry(&self) -> Option<&TitleEntry> {
        self.selected_idx.and_then(|i| self.report.entries.get(i))
    }

    fn select_title(&mut self, idx: usize) {
        self.selected_idx = Some(idx);
        if let Some(entry) = self.report.entries.get(idx).cloned() {
            let titles_dir = self.config_dir.join("titles");
            self.title_override =
                load_title_override(&titles_dir, &entry.title_id).unwrap_or_default();
            self.override_fps_buf = self
                .title_override
                .fps_limit
                .map(|v| v.to_string())
                .unwrap_or_default();
            self.override_scale_buf = self
                .title_override
                .render_scale
                .map(|v| format!("{v:.2}"))
                .unwrap_or_default();
            self.profile_doc = Some(TitleProfileDocument::empty_for(
                &entry.title_id,
                &entry.display_name,
            ));
            if self.profile_path_buf.trim().is_empty() {
                self.profile_path_buf = self
                    .config_dir
                    .join("profiles")
                    .join(format!("{}.toml", entry.title_id))
                    .display()
                    .to_string();
            }
        }
    }

    fn rescan_library_async(&mut self, ctx: &egui::Context) {
        if self.library_busy {
            return;
        }
        let root = PathBuf::from(&self.global_cfg.library_root);
        self.library_busy = true;
        let slot = Arc::clone(&self.pending_library);
        let repaint = ctx.clone();
        repaint.request_repaint();
        std::thread::spawn(move || {
            let rep = discover_library(&root);
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((root, rep));
            repaint.request_repaint();
        });
    }

    fn launch_selected(&mut self, ctx: &egui::Context, warm_first: bool) {
        if self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_active()
        {
            self.set_notice(
                Tone::Warn,
                "Already running:",
                "Stop the current session before launching another.",
            );
            return;
        }
        let Some(entry) = self.selected_entry().cloned() else {
            self.set_notice(Tone::Warn, "Heads up:", "Select a title before pressing PLAY.");
            return;
        };
        let Some(exe) = entry.executable.clone() else {
            self.set_notice(
                Tone::Fault,
                "Missing file:",
                format!("No executable was found for {}.", entry.display_name),
            );
            return;
        };

        let rt_override = (!self.global_cfg.runtime_path.is_empty())
            .then(|| Path::new(self.global_cfg.runtime_path.as_str()));
        let wine_override = (!self.global_cfg.wine_path.is_empty())
            .then(|| Path::new(self.global_cfg.wine_path.as_str()));

        let runtime = match RuntimeProbe::find_runtime(rt_override, wine_override) {
            Ok(r) => r,
            Err(e) => {
                self.set_notice(Tone::Fault, "Setup check failed:", e.to_string());
                self.refresh_hardware_async(ctx);
                self.view = View::Problems;
                return;
            }
        };

        let eff = EffectiveConfig::resolve(&self.global_cfg, Some(&self.title_override));
        let shaders_dir = entry.root_dir.join("shaders");
        let shaders_opt = (warm_first && shaders_dir.is_dir()).then_some(shaders_dir.as_path());
        let plan = LaunchPlan::build_warm_and_run_commands(&runtime, &exe, shaders_opt, &eff);

        let state = Arc::clone(&self.launch_state);
        let ctrl = Arc::clone(&self.launch_ctrl);
        let repaint = ctx.clone();
        ctrl.reset();
        *state.lock().unwrap_or_else(|e| e.into_inner()) = if plan.warm_cmd.is_some() {
            LaunchStatus::Warming
        } else {
            LaunchStatus::Running
        };
        repaint.request_repaint();

        std::thread::spawn(move || {
            if let Some(ref warm) = plan.warm_cmd
                && let Some((prog, args)) = warm.split_first()
            {
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let warm_res =
                    run_isolated_child_cancellable(Path::new(prog), &arg_refs, &plan.env, None, &ctrl);
                if matches!(warm_res, LaunchStatus::Failed(_) | LaunchStatus::Stopped) {
                    *state.lock().unwrap_or_else(|e| e.into_inner()) = warm_res;
                    repaint.request_repaint();
                    return;
                }
            }
            *state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Running;
            repaint.request_repaint();
            if let Some((prog, args)) = plan.run_cmd.split_first() {
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let res =
                    run_isolated_child_cancellable(Path::new(prog), &arg_refs, &plan.env, None, &ctrl);
                *state.lock().unwrap_or_else(|e| e.into_inner()) = res;
                repaint.request_repaint();
            }
        });

        self.set_notice(
            Tone::Ok,
            "Starting:",
            format!(
                "{} ({}) on {} backend.",
                entry.display_name, entry.title_id, eff.backend
            ),
        );
    }

    fn warm_selected(&mut self, ctx: &egui::Context) {
        if self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_active()
        {
            self.set_notice(
                Tone::Warn,
                "Already busy:",
                "Stop or wait for the active process before preparing shaders.",
            );
            return;
        }
        let Some(entry) = self.selected_entry().cloned() else {
            self.set_notice(Tone::Warn, "Heads up:", "Select a game in Library first.");
            return;
        };
        let scan_dir = resolve_shader_scan_dir(&entry.root_dir);
        let exe = entry
            .executable
            .clone()
            .unwrap_or_else(|| entry.root_dir.join("game.exe"));

        let rt_override = (!self.global_cfg.runtime_path.is_empty())
            .then(|| Path::new(self.global_cfg.runtime_path.as_str()));
        let wine_override = (!self.global_cfg.wine_path.is_empty())
            .then(|| Path::new(self.global_cfg.wine_path.as_str()));

        let runtime = match RuntimeProbe::find_runtime(rt_override, wine_override) {
            Ok(r) => r,
            Err(e) => {
                self.set_notice(Tone::Fault, "Setup check failed:", e.to_string());
                self.refresh_hardware_async(ctx);
                self.view = View::Problems;
                return;
            }
        };

        let eff = EffectiveConfig::resolve(&self.global_cfg, Some(&self.title_override));
        let plan =
            LaunchPlan::build_warm_and_run_commands(&runtime, &exe, Some(&scan_dir), &eff);

        let state = Arc::clone(&self.launch_state);
        let ctrl = Arc::clone(&self.launch_ctrl);
        let notice_slot = Arc::clone(&self.pending_notice);
        let title_name = entry.display_name.clone();
        let repaint = ctx.clone();
        ctrl.reset();
        *state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Warming;
        repaint.request_repaint();

        std::thread::spawn(move || {
            let (res, stdout) = if let Some(ref warm) = plan.warm_cmd
                && let Some((prog, args)) = warm.split_first()
            {
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                run_isolated_child_with_output(Path::new(prog), &arg_refs, &plan.env, None, &ctrl)
            } else {
                (LaunchStatus::Exited(0), String::new())
            };
            let note = match &res {
                LaunchStatus::Exited(0) => (
                    Tone::Ok,
                    "Shaders ready:".to_owned(),
                    format!("{title_name}: {}", summarize_translate_output(&stdout)),
                ),
                LaunchStatus::Stopped => (
                    Tone::Warn,
                    "Stopped:".to_owned(),
                    format!("Stopped shader pre-build for {title_name}."),
                ),
                LaunchStatus::Failed(err) => (
                    Tone::Fault,
                    "Shader build failed:".to_owned(),
                    err.clone(),
                ),
                other => (
                    Tone::Info,
                    "Shader build finished:".to_owned(),
                    other.display_label(),
                ),
            };
            *notice_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(note);
            *state.lock().unwrap_or_else(|e| e.into_inner()) = res;
            repaint.request_repaint();
        });

        self.set_notice(
            Tone::Info,
            "Preparing shaders:",
            format!(
                "Scanning {} and pre-building shader caches for {}.",
                scan_dir.display(),
                entry.display_name
            ),
        );
    }

    fn stop_active_launch(&mut self) {
        self.launch_ctrl.request_stop();
        self.set_notice(Tone::Warn, "Stopping:", "Requested the active session to stop.");
    }

    fn show_sidebar(&mut self, ui: &mut egui::Ui, p: &Palette, launch_snapshot: &LaunchStatus) {
        egui::Panel::left("boxon_sidebar")
            .exact_size(240.0)
            .show_separator_line(true)
            .frame(
                Frame::new()
                    .fill(p.panel)
                    .stroke(Stroke::new(1.0, p.line))
                    .inner_margin(Margin::same(16)),
            )
            .show(ui, |ui| {
                paint_boxon_brand(ui, p);
                ui.add_space(12.0);

                for (target, label) in [
                    (View::Library, "Library"),
                    (View::Preparation, "Preparation"),
                    (View::OverlayProfiles, "Overlay & Profiles"),
                    (View::Saves, "Saves"),
                    (View::Settings, "Settings"),
                ] {
                    self.sidebar_nav_button(ui, p, target, label);
                }

                if !self.hardware.all_ok() {
                    ui.add_space(2.0);
                    self.sidebar_nav_button(ui, p, View::Problems, "Problems");
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .link(RichText::new("Run setup wizard").size(12.0).color(p.signal_text))
                            .clicked()
                        {
                            self.view = View::SetupGraphics;
                        }
                        ui.label(RichText::new("|").color(p.line_control));
                        if ui
                            .link(RichText::new("Check again").size(12.0).color(p.signal_text))
                            .clicked()
                        {
                            self.refresh_hardware_async(ui.ctx());
                        }
                    });
                    ui.add_space(6.0);

                    ui.horizontal(|ui| {
                        let dot_color = if self.hardware.gpus.iter().any(|g| g.usable) {
                            p.ink_muted
                        } else {
                            p.status_fault
                        };
                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                        ui.painter().rect_filled(dot_rect, 0.0, dot_color);
                        let active_name = self.hardware.active_gpu_name();
                        ui.label(
                            RichText::new(format!("Using: {active_name}"))
                                .size(12.0)
                                .color(p.ink_muted),
                        );
                        info_tip(
                            ui,
                            p,
                            "Boxon automatically selects the best Vulkan 1.3 GPU. Machines with multiple GPUs can pick a specific card in Settings > Graphics.",
                        );
                    });
                    ui.add_space(6.0);

                    if !self.hardware.all_ok() {
                        if status_pill(ui, p, Tone::Fault, "Needs attention").clicked() {
                            self.view = View::Problems;
                        }
                    } else if matches!(launch_snapshot, LaunchStatus::Warming) {
                        status_pill(ui, p, Tone::Signal, "Preparing shaders...");
                    } else {
                        ui.horizontal(|ui| {
                            status_pill(ui, p, Tone::Ok, "Ready to play");
                            info_tip(
                                ui,
                                p,
                                "Boxon verified a graphics adapter, folder permissions, and runtime availability.",
                            );
                        });
                    }
                    ui.separator();
                });
            });
    }

    fn sidebar_nav_button(&mut self, ui: &mut egui::Ui, p: &Palette, target: View, label: &str) {
        let active = self.view == target;
        let fill = if active { p.well } else { Color32::TRANSPARENT };
        let stroke = if active {
            Stroke::new(1.0, p.line)
        } else {
            Stroke::NONE
        };
        let text_color = if active { p.ink } else { p.ink_muted };
        let resp = Frame::new()
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(RichText::new(label).size(14.0).strong().color(text_color));
            })
            .response
            .interact(egui::Sense::click());
        if active {
            let bar = egui::Rect::from_min_max(
                resp.rect.left_top(),
                egui::Pos2::new(resp.rect.left() + 3.0, resp.rect.bottom()),
            );
            ui.painter().rect_filled(bar, 0.0, p.ink);
        }
        if resp.clicked() {
            self.view = target;
        }
    }

    fn show_stepper(&self, ui: &mut egui::Ui, p: &Palette, current: usize) {
        ui.horizontal(|ui| {
            paint_boxon_brand(ui, p);
            ui.add_space(20.0);
            for (idx, label) in [(0, "1. GRAPHICS"), (1, "2. FOLDER"), (2, "3. READY")] {
                let active = idx == current;
                let color = if active { p.ink } else { p.ink_muted };
                let r = ui.label(RichText::new(label).size(14.0).strong().color(color));
                if active {
                    let y = r.rect.bottom() + 2.0;
                    ui.painter().line_segment(
                        [egui::Pos2::new(r.rect.left(), y), egui::Pos2::new(r.rect.right(), y)],
                        Stroke::new(2.0, p.ink),
                    );
                }
                ui.add_space(12.0);
            }
        });
        ui.separator();
    }

    fn show_setup_graphics(&mut self, ui: &mut egui::Ui, p: &Palette) {
        self.show_stepper(ui, p, 0);
        ui.heading(RichText::new("GRAPHICS ADAPTER").size(24.0).strong());
        ui.label(
            RichText::new("Boxon inspects your machine and pre-selects the best Vulkan 1.3 GPU.")
                .color(p.ink_muted),
        );
        ui.add_space(8.0);

        panel_frame(p).show(ui, |ui| {
            let multi_gpu = self.hardware.gpus.len() > 1;
            if !multi_gpu && let Some(gpu) = self.hardware.gpus.first() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Detected GPU:").color(p.ink_muted));
                    ui.label(RichText::new(&gpu.name).strong());
                    info_tip(
                        ui,
                        p,
                        "Only one GPU was found, so Boxon hides redundant multi-GPU switches.",
                    );
                });
                ui.label(RichText::new(&gpu.detail).monospace().size(12.0).color(p.ink_muted));
            } else {
                ui.label(
                    RichText::new(
                        "Multiple GPUs detected. Choose which adapter Boxon should target:",
                    )
                    .strong(),
                );
                for g in &self.hardware.gpus {
                    let selected = self.global_cfg.gpu_selector == g.selector
                        || (self.global_cfg.gpu_selector.is_empty()
                            && self.hardware.selected_gpu.as_deref() == Some(&g.selector));
                    Frame::new()
                        .fill(p.well)
                        .stroke(Stroke::new(
                            if selected { 2.0 } else { 1.0 },
                            if selected { p.ink } else { p.line },
                        ))
                        .inner_margin(Margin::same(12))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal(|ui| {
                                if ui.radio(selected, &g.name).clicked() {
                                    self.global_cfg.gpu_selector = g.selector.clone();
                                    self.hardware.selected_gpu = Some(g.selector.clone());
                                }
                                ui.label(
                                    RichText::new(&g.kind)
                                        .monospace()
                                        .size(11.0)
                                        .color(p.ink_muted),
                                );
                            });
                            ui.label(
                                RichText::new(&g.detail)
                                    .monospace()
                                    .size(12.0)
                                    .color(p.ink_muted),
                            );
                        });
                }
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.add_enabled_ui(!self.hardware_busy, |ui| {
                    if secondary_button(ui, p, "Detect graphics again").clicked() {
                        self.refresh_hardware_async(ui.ctx());
                    }
                });
                if self.hardware_busy {
                    ui.spinner();
                    ui.label(RichText::new("Checking hardware...").size(12.0).color(p.ink_muted));
                }
                if primary_button(ui, p, "Continue").clicked() {
                    let _ = self.save_global();
                    self.view = View::SetupFolder;
                }
                if secondary_button(ui, p, "Skip setup").clicked() {
                    self.global_cfg.setup_completed = true;
                    let _ = self.save_global();
                    self.view = View::Library;
                }
            });
        });
    }

    fn show_setup_folder(&mut self, ui: &mut egui::Ui, p: &Palette) {
        self.show_stepper(ui, p, 1);
        ui.heading(RichText::new("CHOOSE LIBRARY FOLDER").size(24.0).strong());
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Choose the main folder where your games are stored.")
                    .color(p.ink_muted),
            );
            info_tip(
                ui,
                p,
                "Each game subfolder needs a MicrosoftGame.config manifest and its Windows game executable.",
            );
        });
        ui.add_space(8.0);

        panel_frame(p).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Games folder:");
                ui.text_edit_singleline(&mut self.global_cfg.library_root);
                let lib_dir = self.global_cfg.library_root.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::LibraryRoot,
                    true,
                    "Choose Library Folder",
                    &lib_dir,
                );
                ui.add_enabled_ui(!self.library_busy, |ui| {
                    if secondary_button(ui, p, "Scan folder").clicked() {
                        self.rescan_library_async(ui.ctx());
                    }
                });
                if self.library_busy {
                    ui.spinner();
                    ui.label(RichText::new("Scanning folder...").size(12.0).color(p.ink_muted));
                }
            });
            ui.add_space(6.0);
            if !self.report.entries.is_empty() {
                notice_banner(
                    ui,
                    p,
                    Tone::Ok,
                    "Found:",
                    &format!("{} playable game(s) ready.", self.report.entries.len()),
                );
            } else if !self.global_cfg.library_root.is_empty() && !self.library_busy {
                notice_banner(
                    ui,
                    p,
                    Tone::Warn,
                    "No games found yet:",
                    "Make sure each game subfolder contains MicrosoftGame.config.",
                );
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if secondary_button(ui, p, "Back").clicked() {
                    self.view = View::SetupGraphics;
                }
                if primary_button(ui, p, "Continue").clicked() {
                    let _ = self.save_global();
                    self.refresh_hardware_async(ui.ctx());
                    self.view = View::SetupReady;
                }
            });
        });
    }

    fn show_setup_ready(&mut self, ui: &mut egui::Ui, p: &Palette) {
        self.show_stepper(ui, p, 2);
        ui.heading(RichText::new("READY TO RUN").size(24.0).strong());
        ui.add_space(8.0);
        panel_frame(p).show(ui, |ui| {
            for chk in &self.hardware.checks {
                ui.horizontal(|ui| {
                    status_pill(
                        ui,
                        p,
                        if chk.ok { Tone::Ok } else { Tone::Fault },
                        if chk.ok { "OK" } else { "ISSUE" },
                    );
                    ui.label(RichText::new(&chk.label).strong());
                    ui.label(RichText::new(&chk.why).color(p.ink_muted));
                });
            }
            ui.add_space(12.0);
            if primary_button(ui, p, "Open Library").clicked() {
                self.global_cfg.setup_completed = true;
                let _ = self.save_global();
                self.view = View::Library;
            }
        });
    }

    fn show_library(&mut self, ui: &mut egui::Ui, p: &Palette, launch_snapshot: &LaunchStatus) {
        ui.horizontal(|ui| {
            ui.heading(RichText::new("LIBRARY").size(24.0).strong());
            info_tip(
                ui,
                p,
                "Press PLAY on any discovered game. Boxon automatically prepares graphics shaders before launch.",
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.library_busy {
                    ui.spinner();
                }
                ui.add_enabled_ui(!self.library_busy, |ui| {
                    if secondary_button(ui, p, "Scan").clicked() {
                        let _ = self.save_global();
                        self.rescan_library_async(ui.ctx());
                    }
                });
                let lib_dir = PathBuf::from(&self.global_cfg.library_root);
                self.open_folder_button(ui, p, "Open folder", &lib_dir);
                let lib_dir_str = self.global_cfg.library_root.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::LibraryRoot,
                    true,
                    "Choose Library Folder",
                    &lib_dir_str,
                );
                ui.text_edit_singleline(&mut self.global_cfg.library_root);
                ui.label(RichText::new("Folder:").color(p.ink_muted));
            });
        });

        ui.add_space(4.0);

        if self.report.entries.is_empty() {
            Frame::new()
                .fill(p.well)
                .stroke(Stroke::new(1.0, p.line_control))
                .inner_margin(Margin::same(32))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new("NO GAMES YET").size(20.0).strong());
                        ui.label(
                            RichText::new("Choose the folder where your game folders are stored.")
                                .color(p.ink_muted),
                        );
                        ui.add_space(8.0);
                        if primary_button(ui, p, "Choose library folder").clicked() {
                            self.view = View::SetupFolder;
                        }
                    });
                });
            return;
        }

        let entries_len = self.report.entries.len();
        for idx in 0..entries_len {
            let selected = self.selected_idx == Some(idx);
            let e = self.report.entries[idx].clone();
            let resp = Frame::new()
                .fill(p.panel)
                .stroke(Stroke::new(
                    if selected { 2.0 } else { 1.0 },
                    if selected { p.ink } else { p.line },
                ))
                .inner_margin(Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&e.display_name).size(15.0).strong());
                            ui.label(
                                RichText::new(format!("Title ID {}  |  {}", e.title_id, e.root_dir.display()))
                                    .monospace()
                                    .size(12.0)
                                    .color(p.ink_muted),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            status_pill(
                                ui,
                                p,
                                if e.executable.is_some() { Tone::Ok } else { Tone::Warn },
                                if e.executable.is_some() { "Ready" } else { "Missing executable" },
                            );
                        });
                    });
                })
                .response
                .interact(egui::Sense::click());
            if resp.clicked() {
                self.select_title(idx);
            }
        }

        if let Some(entry) = self.selected_entry().cloned() {
            ui.add_space(6.0);
            let is_active = launch_snapshot.is_active();
            panel_frame(p).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!is_active, |ui| {
                        if primary_button(ui, p, "PLAY").clicked() {
                            self.launch_selected(ui.ctx(), true);
                        }
                        if secondary_button(ui, p, "Launch direct").clicked() {
                            self.launch_selected(ui.ctx(), false);
                        }
                    });
                    if is_active && stop_button(ui, p, "Stop").clicked() {
                        self.stop_active_launch();
                    }
                    self.open_folder_button(ui, p, "Open game folder", &entry.root_dir);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(launch_snapshot.display_label())
                                .size(12.0)
                                .strong()
                                .color(if is_active { p.signal_text } else { p.ink_muted }),
                        );
                        if is_active {
                            ui.spinner();
                        }
                    });
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("In-runtime keys:").size(12.0).color(p.ink_muted));
                    keycap(ui, p, "F10");
                    ui.label(RichText::new("Live overlay").size(12.0).color(p.ink_muted));
                    keycap(ui, p, "F9");
                    ui.label(RichText::new("Mark diagnostic frame").size(12.0).color(p.ink_muted));
                    if let Some(ref exe) = entry.executable {
                        ui.label(RichText::new(format!("|  {}", exe.display())).monospace().size(11.0).color(p.ink_muted));
                    }
                });
            });
        }
    }

    fn show_preparation(&mut self, ui: &mut egui::Ui, p: &Palette, launch_snapshot: &LaunchStatus) {
        ui.heading(RichText::new("GAME PREPARATION").size(24.0).strong());
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Pre-build graphics shaders once so games start faster and run smoothly.")
                    .color(p.ink_muted),
            );
            info_tip(
                ui,
                p,
                "Runs offline shader pre-translation into your shader cache folder without starting the game.",
            );
        });
        ui.add_space(8.0);
        panel_frame(p).show(ui, |ui| {
            let eff = EffectiveConfig::resolve(&self.global_cfg, Some(&self.title_override));
            let resolved_cache = resolve_cache_dir(&eff.cache_dir);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!(
                        "Shader cache folder: {}",
                        resolved_cache.display()
                    ))
                    .monospace()
                    .size(12.0),
                );
                self.open_folder_button(ui, p, "Open folder", &resolved_cache);
            });
            ui.add_space(8.0);
            let is_active = launch_snapshot.is_active();
            if let Some(entry) = self.selected_entry().cloned() {
                let scan_dir = resolve_shader_scan_dir(&entry.root_dir);
                ui.label(format!("Selected game: {} ({})", entry.display_name, entry.title_id));
                ui.label(
                    RichText::new(format!("Scan target: {}", scan_dir.display()))
                        .monospace()
                        .size(12.0)
                        .color(p.ink_muted),
                );
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!is_active, |ui| {
                        if primary_button(ui, p, "Prepare shaders now").clicked() {
                            self.warm_selected(ui.ctx());
                        }
                    });
                    if matches!(launch_snapshot, LaunchStatus::Warming) {
                        ui.spinner();
                        if stop_button(ui, p, "Stop").clicked() {
                            self.stop_active_launch();
                        }
                    }
                });
            } else {
                ui.label(RichText::new("Select a game in Library first.").color(p.ink_muted));
            }
            ui.separator();
            if !self.confirm_clear_cache {
                if secondary_button(ui, p, "Clear cached shaders").clicked() {
                    self.confirm_clear_cache = true;
                }
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Remove cached shader files inside {}?",
                            resolved_cache.display()
                        ))
                        .strong(),
                    );
                    if secondary_button(ui, p, "Confirm").clicked() {
                        match clear_shader_cache_dir(&resolved_cache) {
                            Ok((0, _)) => self.set_notice(
                                Tone::Info,
                                "Already clear:",
                                format!("No cached shader files found in {}.", resolved_cache.display()),
                            ),
                            Ok((count, bytes)) => {
                                let mb = bytes as f64 / (1024.0 * 1024.0);
                                self.set_notice(
                                    Tone::Ok,
                                    "Cache cleared:",
                                    format!(
                                        "Removed {count} file(s) ({mb:.2} MB) from {}.",
                                        resolved_cache.display()
                                    ),
                                );
                            }
                            Err(e) => self.set_notice(Tone::Fault, "Clear failed:", e),
                        }
                        self.confirm_clear_cache = false;
                    }
                    if secondary_button(ui, p, "Cancel").clicked() {
                        self.confirm_clear_cache = false;
                    }
                });
            }
        });
    }

    fn show_overlay_profiles(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.heading(RichText::new("OVERLAY & PROFILES").size(24.0).strong());
        ui.label(
            RichText::new("Fine-tune per-game settings and save them to a profile file.")
                .color(p.ink_muted),
        );
        ui.add_space(6.0);
        panel_frame(p).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Game profile file:");
                ui.text_edit_singleline(&mut self.profile_path_buf);
                let prof = self.profile_path_buf.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::ProfileToml,
                    false,
                    "Choose Profile File",
                    &prof,
                );
                if secondary_button(ui, p, "Load").clicked() {
                    match load_profile_doc(Path::new(&self.profile_path_buf)) {
                        Ok(doc) => {
                            self.profile_doc = Some(doc);
                            self.schema_feedback = "Loaded profile file.".to_owned();
                        }
                        Err(e) => self.schema_feedback = format!("Load error: {e}"),
                    }
                }
                if primary_button(ui, p, "Save").clicked()
                    && let Some(ref doc) = self.profile_doc
                {
                    match save_profile_doc(Path::new(&self.profile_path_buf), doc) {
                        Ok(()) => self.schema_feedback = "Saved profile file.".to_owned(),
                        Err(e) => self.schema_feedback = format!("Save error: {e}"),
                    }
                }
            });
            if !self.schema_feedback.is_empty() {
                ui.label(RichText::new(&self.schema_feedback).size(12.0).color(p.signal_text));
            }
            ui.separator();
            if let Some(ref mut doc) = self.profile_doc {
                ui.label(format!("Title ID: {}  |  Label: {}", doc.title_id, doc.label));
                ui.horizontal(|ui| {
                    ui.label("Default FPS target:");
                    ui.add(egui::DragValue::new(&mut doc.default_fps).range(0..=240));
                });
                for field in &mut doc.fields {
                    ui.horizontal(|ui| {
                        ui.label(&field.label);
                        ui.text_edit_singleline(&mut field.value);
                    });
                }
            }
        });
    }

    fn show_saves(&mut self, ui: &mut egui::Ui, p: &Palette) {
        ui.heading(RichText::new("SAVES & BACKUPS").size(24.0).strong());
        ui.label(
            RichText::new("Back up, inspect, or import save slots stored by Boxon.")
                .color(p.ink_muted),
        );
        ui.add_space(6.0);
        panel_frame(p).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Saves folder:");
                ui.text_edit_singleline(&mut self.save_root_buf);
                let save_root = self.save_root_buf.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::SaveRoot,
                    true,
                    "Choose Saves Folder",
                    &save_root,
                );
                let save_path = PathBuf::from(&self.save_root_buf);
                self.open_folder_button(ui, p, "Open folder", &save_path);
                if secondary_button(ui, p, "Refresh").clicked() {
                    match list_containers(Path::new(&self.save_root_buf)) {
                        Ok(list) => {
                            self.containers = list;
                            self.set_notice(Tone::Ok, "Saves:", format!("Found {} save slot(s).", self.containers.len()));
                        }
                        Err(e) => self.set_notice(Tone::Fault, "Save scan error:", e.to_string()),
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Backup / Export folder:");
                ui.text_edit_singleline(&mut self.backup_dir_buf);
                let backup_dir = self.backup_dir_buf.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::BackupDir,
                    true,
                    "Choose Backup / Export Folder",
                    &backup_dir,
                );
                let backup_path = PathBuf::from(&self.backup_dir_buf);
                self.open_folder_button(ui, p, "Open folder", &backup_path);
                if secondary_button(ui, p, "Backup All").clicked() {
                    match backup_save_root(Path::new(&self.save_root_buf), Path::new(&self.backup_dir_buf)) {
                        Ok(n) => self.set_notice(Tone::Ok, "Backup:", format!("Backed up {n} file(s).")),
                        Err(e) => self.set_notice(Tone::Fault, "Backup failed:", e.to_string()),
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Import file:");
                ui.text_edit_singleline(&mut self.import_src_buf);
                let import_src = self.import_src_buf.clone();
                self.browse_button(
                    ui,
                    p,
                    PickerTarget::ImportFile,
                    false,
                    "Choose Save File to Import",
                    &import_src,
                );
                ui.label("Slot name:");
                ui.text_edit_singleline(&mut self.import_container_buf);
                if primary_button(ui, p, "Import").clicked() {
                    match import_container(
                        Path::new(&self.save_root_buf),
                        &self.import_container_buf,
                        "save.dat",
                        Path::new(&self.import_src_buf),
                        None,
                    ) {
                        Ok(v) => {
                            if let Ok(bytes) = std::fs::read(&self.import_src_buf)
                                && let Ok(meta) = inspect_blob_metadata(None, &bytes)
                            {
                                self.set_notice(Tone::Ok, "Imported:", format!("v{v} (format {}, {} bytes).", meta.format, meta.payload_len));
                            } else {
                                self.set_notice(Tone::Ok, "Imported:", format!("Saved slot updated to v{v}."));
                            }
                        }
                        Err(e) => self.set_notice(Tone::Fault, "Import failed:", e.to_string()),
                    }
                }
            });
            ui.separator();
            for c in self.containers.clone() {
                ui.horizontal(|ui| {
                    ui.label(format!("{} (v{}, {} file(s))", c.name, c.version, c.blobs.len()));
                    if secondary_button(ui, p, "Export").clicked() {
                        if self.backup_dir_buf.trim().is_empty() {
                            self.set_notice(
                                Tone::Warn,
                                "Export folder needed:",
                                "Choose a Backup / Export folder above before exporting a save slot.",
                            );
                        } else {
                            let dest = PathBuf::from(self.backup_dir_buf.trim()).join(&c.name);
                            match export_container(Path::new(&self.save_root_buf), &c.name, &dest) {
                                Ok(files) => self.set_notice(
                                    Tone::Ok,
                                    "Exported:",
                                    format!(
                                        "Exported {} ({} file(s)) to {}.",
                                        c.name,
                                        files.len(),
                                        dest.display()
                                    ),
                                ),
                                Err(e) => self.set_notice(Tone::Fault, "Export failed:", e.to_string()),
                            }
                        }
                    }
                });
            }
        });
    }

    fn show_settings(&mut self, ui: &mut egui::Ui, p: &Palette, launch_snapshot: &LaunchStatus) {
        ui.heading(RichText::new("SETTINGS").size(24.0).strong());
        ui.add_space(6.0);
        panel_frame(p).show(ui, |ui| {
            let prev_dark = self.global_cfg.dark_theme;
            ui.horizontal(|ui| {
                ui.label(RichText::new("Appearance:").strong());
                ui.selectable_value(&mut self.global_cfg.dark_theme, true, "Pit wall (dark)");
                ui.selectable_value(&mut self.global_cfg.dark_theme, false, "Daylight (light)");
            });
            if self.global_cfg.dark_theme != prev_dark {
                let _ = self.save_global();
            }
            ui.separator();

            egui::Grid::new("rev3_settings_grid").num_columns(2).show(ui, |ui| {
                ui.label("Graphics mode:");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.global_cfg.backend, "vulkan".to_owned(), "Boxon (Vulkan)");
                    ui.selectable_value(&mut self.global_cfg.backend, "d3d12".to_owned(), "Compatibility (D3D12)");
                });
                ui.end_row();
                ui.label("Resolution scale:");
                ui.add(egui::Slider::new(&mut self.global_cfg.render_scale, 0.5..=1.0));
                ui.end_row();
                ui.label("FPS limit (0 = unlimited):");
                ui.add(egui::DragValue::new(&mut self.global_cfg.fps_limit).range(0..=240));
                ui.end_row();
                if self.hardware.gpus.len() > 1 || !self.global_cfg.gpu_selector.is_empty() {
                    ui.label("Graphics card:");
                    let selected_gpu_label = if self.global_cfg.gpu_selector.is_empty() {
                        "Automatic (Recommended)".to_owned()
                    } else {
                        self.hardware
                            .gpus
                            .iter()
                            .find(|g| g.selector == self.global_cfg.gpu_selector)
                            .map(|g| format!("{} ({})", g.name, g.kind))
                            .unwrap_or_else(|| self.global_cfg.gpu_selector.clone())
                    };
                    egui::ComboBox::from_id_salt("settings_gpu_combo")
                        .selected_text(selected_gpu_label)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut self.global_cfg.gpu_selector,
                                String::new(),
                                "Automatic (Recommended)",
                            );
                            for g in &self.hardware.gpus {
                                ui.selectable_value(
                                    &mut self.global_cfg.gpu_selector,
                                    g.selector.clone(),
                                    format!("{} ({})", g.name, g.kind),
                                );
                            }
                        });
                    ui.end_row();
                }
                ui.label("Saves folder:");
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.global_cfg.data_dir);
                    let dd = self.global_cfg.data_dir.clone();
                    self.browse_button(
                        ui,
                        p,
                        PickerTarget::SaveRoot,
                        true,
                        "Choose Saves Folder",
                        &dd,
                    );
                    self.open_folder_button(ui, p, "Open folder", Path::new(&dd));
                });
                ui.end_row();
                ui.label("Shader cache folder:");
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.global_cfg.cache_dir);
                    let cd = self.global_cfg.cache_dir.clone();
                    self.browse_button(
                        ui,
                        p,
                        PickerTarget::CacheDir,
                        true,
                        "Choose Shader Cache Folder",
                        &cd,
                    );
                    let resolved_cd = resolve_cache_dir(&cd);
                    self.open_folder_button(ui, p, "Open folder", &resolved_cd);
                });
                ui.end_row();
            });

            ui.checkbox(&mut self.global_cfg.developer_mode, "Developer options");
            if self.global_cfg.developer_mode {
                ui.horizontal(|ui| {
                    ui.label("Raw GPU Selector (`BOXON_GPU`):");
                    ui.text_edit_singleline(&mut self.global_cfg.gpu_selector);
                });
                ui.horizontal(|ui| {
                    ui.label("Boxon Executable:");
                    ui.text_edit_singleline(&mut self.global_cfg.runtime_path);
                    let rp = self.global_cfg.runtime_path.clone();
                    self.browse_button(
                        ui,
                        p,
                        PickerTarget::RuntimeBin,
                        false,
                        "Choose Boxon Executable",
                        &rp,
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Wine / Proton Runner:");
                    ui.text_edit_singleline(&mut self.global_cfg.wine_path);
                    let wp = self.global_cfg.wine_path.clone();
                    self.browse_button(
                        ui,
                        p,
                        PickerTarget::WineBin,
                        false,
                        "Choose Wine or Proton Runner",
                        &wp,
                    );
                });
            }

            ui.horizontal(|ui| {
                if primary_button(ui, p, "Save Settings").clicked()
                    && self.save_global()
                {
                    self.refresh_hardware_async(ui.ctx());
                    self.set_notice(Tone::Ok, "Saved:", "Global settings updated.");
                }
                self.copy_diagnostics_button(ui, p, launch_snapshot);
            });
        });

        ui.add_space(8.0);
        panel_frame(p).show(ui, |ui| {
            ui.label(RichText::new("PER-GAME OVERRIDES").strong());
            if let Some(entry) = self.selected_entry().cloned() {
                ui.label(format!("Selected game: {} ({})", entry.display_name, entry.title_id));
                ui.horizontal(|ui| {
                    ui.label("FPS limit override (blank = use default):");
                    ui.text_edit_singleline(&mut self.override_fps_buf);
                });
                ui.horizontal(|ui| {
                    ui.label("Resolution scale override (blank = use default):");
                    ui.text_edit_singleline(&mut self.override_scale_buf);
                });
                ui.horizontal(|ui| {
                    if primary_button(ui, p, "Save Override").clicked() {
                        match (
                            parse_optional_u32_range(&self.override_fps_buf, 0, 240, "FPS limit"),
                            parse_optional_f32_range(
                                &self.override_scale_buf,
                                0.5,
                                1.0,
                                "Resolution scale",
                            ),
                        ) {
                            (Ok(fps), Ok(scale)) => {
                                self.title_override.fps_limit = fps;
                                self.title_override.render_scale = scale;
                                match save_title_override(
                                    &self.config_dir.join("titles"),
                                    &entry.title_id,
                                    &self.title_override,
                                ) {
                                    Ok(()) => self.set_notice(
                                        Tone::Ok,
                                        "Saved:",
                                        format!("Updated overrides for {}.", entry.display_name),
                                    ),
                                    Err(e) => self.set_notice(Tone::Fault, "Could not save override:", e.to_string()),
                                }
                            }
                            (Err(e), _) | (_, Err(e)) => {
                                self.set_notice(Tone::Fault, "Invalid override:", e);
                            }
                        }
                    }
                    if secondary_button(ui, p, "Reset to Default").clicked() {
                        self.title_override = TitleOverrideConfig::default();
                        self.override_fps_buf.clear();
                        self.override_scale_buf.clear();
                        if let Err(e) = reset_title_override(&self.config_dir.join("titles"), &entry.title_id) {
                            self.set_notice(Tone::Fault, "Reset failed:", e.to_string());
                        } else {
                            self.set_notice(Tone::Info, "Reset:", format!("{} now uses default settings.", entry.display_name));
                        }
                    }
                });
            } else {
                ui.label(RichText::new("Select a game in Library to edit per-game overrides.").color(p.ink_muted));
            }
        });
    }

    fn show_problems(&mut self, ui: &mut egui::Ui, p: &Palette, launch_snapshot: &LaunchStatus) {
        ui.heading(RichText::new("PROBLEMS").size(24.0).strong());
        ui.add_space(6.0);
        let failing: Vec<_> = self.hardware.checks.iter().filter(|c| !c.ok).cloned().collect();
        if failing.is_empty() {
            notice_banner(ui, p, Tone::Ok, "All clear:", "No hardware or setup issues remain.");
        } else {
            for chk in failing {
                Frame::new()
                    .fill(p.panel)
                    .stroke(Stroke::new(1.0, p.line))
                    .inner_margin(Margin::same(16))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(chk.label.to_uppercase()).size(18.0).strong().color(p.status_fault));
                        ui.label(RichText::new(&chk.why).color(p.ink_muted));
                        for (i, step) in chk.steps.iter().enumerate() {
                            ui.label(format!("{}. {step}", i + 1));
                        }
                    });
                ui.add_space(6.0);
            }
        }
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!self.hardware_busy, |ui| {
                if primary_button(ui, p, "Check again").clicked() {
                    self.refresh_hardware_async(ui.ctx());
                }
            });
            if self.hardware_busy {
                ui.spinner();
                ui.label(RichText::new("Checking hardware...").size(12.0).color(p.ink_muted));
            }
            if secondary_button(ui, p, "Open Settings").clicked() {
                self.view = View::Settings;
            }
            self.copy_diagnostics_button(ui, p, launch_snapshot);
        });
    }
}

impl eframe::App for BoxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_background_tasks(ui.ctx());
        let p = Palette::from_dark(self.global_cfg.dark_theme);
        if self.theme_applied_dark != Some(p.dark) {
            apply_theme(ui.ctx(), &p);
            self.theme_applied_dark = Some(p.dark);
        }
        let launch_snapshot = self
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if launch_snapshot.is_active() || self.hardware_busy || self.library_busy {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

        let in_setup = matches!(
            self.view,
            View::SetupGraphics | View::SetupFolder | View::SetupReady
        );
        if !in_setup {
            self.show_sidebar(ui, &p, &launch_snapshot);
        }

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(p.ground)
                    .inner_margin(Margin::symmetric(24, 20)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if !in_setup {
                        notice_banner(ui, &p, self.status_tone, &self.status_prefix, &self.status_line);
                        ui.add_space(8.0);
                    }
                    match self.view {
                        View::SetupGraphics => self.show_setup_graphics(ui, &p),
                        View::SetupFolder => self.show_setup_folder(ui, &p),
                        View::SetupReady => self.show_setup_ready(ui, &p),
                        View::Library => self.show_library(ui, &p, &launch_snapshot),
                        View::Preparation => self.show_preparation(ui, &p, &launch_snapshot),
                        View::OverlayProfiles => self.show_overlay_profiles(ui, &p),
                        View::Saves => self.show_saves(ui, &p),
                        View::Settings => self.show_settings(ui, &p, &launch_snapshot),
                        View::Problems => self.show_problems(ui, &p, &launch_snapshot),
                    }
                });
            });
    }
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
}

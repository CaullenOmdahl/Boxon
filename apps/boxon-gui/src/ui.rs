//! Desktop launcher GUI views built on `eframe` / `egui`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use eframe::egui;

use crate::config::{
    EffectiveConfig, GlobalConfig, TitleOverrideConfig, load_global_config, load_title_override,
    reset_title_override, save_global_config, save_title_override,
};
use crate::library::{DiscoveryReport, TitleEntry, discover_library};
use crate::runner::{LaunchPlan, LaunchStatus, RuntimeProbe, run_isolated_child};
use crate::saves::{backup_save_root, export_container, import_container, list_containers};
use crate::schema::{TitleProfileDocument, load_profile_doc, save_profile_doc};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Library,
    Settings,
    Schema,
    Saves,
}

/// Top-level launcher application state.
pub struct BoxonApp {
    tab: Tab,
    config_dir: PathBuf,
    global_cfg: GlobalConfig,
    report: DiscoveryReport,
    selected_idx: Option<usize>,
    title_override: TitleOverrideConfig,
    override_fps_buf: String,
    override_scale_buf: String,
    profile_path_buf: String,
    profile_doc: Option<TitleProfileDocument>,
    save_root_buf: String,
    backup_dir_buf: String,
    import_src_buf: String,
    import_container_buf: String,
    containers: Vec<boxon_hle::modules::xgamesave::SaveContainerSummary>,
    status_line: String,
    launch_state: Arc<Mutex<LaunchStatus>>,
}

impl Default for BoxonApp {
    fn default() -> Self {
        let config_dir = default_config_dir();
        let global_cfg =
            load_global_config(&config_dir.join("boxon-gui.toml")).unwrap_or_default();
        let report = if global_cfg.library_root.is_empty() {
            DiscoveryReport::default()
        } else {
            discover_library(Path::new(&global_cfg.library_root))
        };
        Self {
            tab: Tab::Library,
            config_dir,
            global_cfg,
            report,
            selected_idx: None,
            title_override: TitleOverrideConfig::default(),
            override_fps_buf: String::new(),
            override_scale_buf: String::new(),
            profile_path_buf: String::new(),
            profile_doc: None,
            save_root_buf: String::new(),
            backup_dir_buf: String::new(),
            import_src_buf: String::new(),
            import_container_buf: "slot_01".to_owned(),
            containers: Vec::new(),
            status_line: "Ready — Boxon Custom Software Runtime Launcher".to_owned(),
            launch_state: Arc::new(Mutex::new(LaunchStatus::Idle)),
        }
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

impl BoxonApp {
    /// Creates a new launcher window state backed by default configuration directories.
    pub fn new() -> Self {
        Self::default()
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
        }
    }

    fn rescan_library(&mut self) {
        let root = PathBuf::from(&self.global_cfg.library_root);
        self.report = discover_library(&root);
        self.selected_idx = (!self.report.entries.is_empty()).then_some(0);
        if let Some(idx) = self.selected_idx {
            self.select_title(idx);
        }
        self.status_line = format!(
            "Scanned {}: {} title(s), {} skipped",
            root.display(),
            self.report.entries.len(),
            self.report.skipped.len()
        );
    }

    fn launch_selected(&mut self, warm_first: bool) {
        let Some(entry) = self.selected_entry().cloned() else {
            self.status_line = "Select a discovered title before launching.".to_owned();
            return;
        };
        let Some(exe) = entry.executable.clone() else {
            self.status_line = format!("No executable found for {}.", entry.display_name);
            return;
        };

        let rt_override = (!self.global_cfg.runtime_path.is_empty())
            .then(|| Path::new(self.global_cfg.runtime_path.as_str()));
        let wine_override = (!self.global_cfg.wine_path.is_empty())
            .then(|| Path::new(self.global_cfg.wine_path.as_str()));

        let runtime = match RuntimeProbe::find_runtime(rt_override, wine_override) {
            Ok(r) => r,
            Err(e) => {
                self.status_line = e.to_string();
                return;
            }
        };

        let eff = EffectiveConfig::resolve(&self.global_cfg, Some(&self.title_override));
        let shaders_dir = entry.root_dir.join("shaders");
        let shaders_opt = (warm_first && shaders_dir.is_dir()).then_some(shaders_dir.as_path());
        let plan = LaunchPlan::build_warm_and_run_commands(&runtime, &exe, shaders_opt, &eff);

        let state = Arc::clone(&self.launch_state);
        *state.lock().unwrap_or_else(|e| e.into_inner()) = if plan.warm_cmd.is_some() {
            LaunchStatus::Warming
        } else {
            LaunchStatus::Running
        };

        std::thread::spawn(move || {
            if let Some(ref warm) = plan.warm_cmd
                && let Some((prog, args)) = warm.split_first()
            {
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let warm_res = run_isolated_child(Path::new(prog), &arg_refs, &plan.env, None);
                if let LaunchStatus::Failed(msg) = warm_res {
                    *state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Failed(msg);
                    return;
                }
            }
            *state.lock().unwrap_or_else(|e| e.into_inner()) = LaunchStatus::Running;
            if let Some((prog, args)) = plan.run_cmd.split_first() {
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let res = run_isolated_child(Path::new(prog), &arg_refs, &plan.env, None);
                *state.lock().unwrap_or_else(|e| e.into_inner()) = res;
            }
        });

        self.status_line = format!("Launching {} ({})...", entry.display_name, entry.title_id);
    }

    fn show_library_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Library Root:");
            ui.text_edit_singleline(&mut self.global_cfg.library_root);
            if ui.button("Scan").clicked() {
                let _ = save_global_config(
                    &self.config_dir.join("boxon-gui.toml"),
                    &self.global_cfg,
                );
                self.rescan_library();
            }
        });
        ui.separator();

        let entries_len = self.report.entries.len();
        egui::ScrollArea::vertical()
            .max_height(220.0)
            .show(ui, |ui| {
                for idx in 0..entries_len {
                    let selected = self.selected_idx == Some(idx);
                    let label = {
                        let e = &self.report.entries[idx];
                        format!("{}  [{}]", e.display_name, e.title_id)
                    };
                    if ui.selectable_label(selected, label).clicked() {
                        self.select_title(idx);
                    }
                }
            });

        if !self.report.skipped.is_empty() {
            ui.label(format!(
                "Skipped {} malformed/invalid manifest(s).",
                self.report.skipped.len()
            ));
        }

        ui.separator();
        if let Some(entry) = self.selected_entry().cloned() {
            ui.label(format!("Title ID: {}", entry.title_id));
            ui.label(format!("Root: {}", entry.root_dir.display()));
            if let Some(ref exe) = entry.executable {
                ui.label(format!("Executable: {}", exe.display()));
            }
            ui.horizontal(|ui| {
                if ui.button("Warm Cache & Launch").clicked() {
                    self.launch_selected(true);
                }
                if ui.button("Launch Direct").clicked() {
                    self.launch_selected(false);
                }
            });
        } else {
            ui.label("No titles discovered yet. Enter a library folder and click Scan.");
        }
    }

    fn show_settings_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Global Defaults");
        egui::Grid::new("global_grid").num_columns(2).show(ui, |ui| {
            ui.label("Boxon Binary Path:");
            ui.text_edit_singleline(&mut self.global_cfg.runtime_path);
            ui.end_row();
            ui.label("Wine/Proton Runner:");
            ui.text_edit_singleline(&mut self.global_cfg.wine_path);
            ui.end_row();
            ui.label("Backend:");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.global_cfg.backend, "vulkan".to_owned(), "Vulkan");
                ui.selectable_value(&mut self.global_cfg.backend, "d3d12".to_owned(), "D3D12");
            });
            ui.end_row();
            ui.label("Render Scale:");
            ui.add(egui::Slider::new(&mut self.global_cfg.render_scale, 0.5..=1.0));
            ui.end_row();
            ui.label("FPS Limit (0 = uncapped):");
            ui.add(egui::DragValue::new(&mut self.global_cfg.fps_limit).range(0..=240));
            ui.end_row();
            ui.label("Cache Dir:");
            ui.text_edit_singleline(&mut self.global_cfg.cache_dir);
            ui.end_row();
        });
        if ui.button("Save Global Config").clicked() {
            match save_global_config(&self.config_dir.join("boxon-gui.toml"), &self.global_cfg) {
                Ok(()) => self.status_line = "Saved global configuration.".to_owned(),
                Err(e) => self.status_line = format!("Save error: {e}"),
            }
        }

        ui.separator();
        ui.heading("Per-Title Override");
        if let Some(entry) = self.selected_entry().cloned() {
            ui.label(format!("Active Title: {} ({})", entry.display_name, entry.title_id));
            ui.horizontal(|ui| {
                ui.label("FPS Override (blank=inherit):");
                ui.text_edit_singleline(&mut self.override_fps_buf);
            });
            ui.horizontal(|ui| {
                ui.label("Scale Override (blank=inherit):");
                ui.text_edit_singleline(&mut self.override_scale_buf);
            });
            ui.horizontal(|ui| {
                if ui.button("Save Override").clicked() {
                    self.title_override.fps_limit = self.override_fps_buf.trim().parse().ok();
                    self.title_override.render_scale = self.override_scale_buf.trim().parse().ok();
                    match save_title_override(
                        &self.config_dir.join("titles"),
                        &entry.title_id,
                        &self.title_override,
                    ) {
                        Ok(()) => self.status_line = format!("Saved override for {}.", entry.title_id),
                        Err(e) => self.status_line = format!("Error: {e}"),
                    }
                }
                if ui.button("Reset to Global").clicked() {
                    self.title_override = TitleOverrideConfig::default();
                    self.override_fps_buf.clear();
                    self.override_scale_buf.clear();
                    let _ = reset_title_override(&self.config_dir.join("titles"), &entry.title_id);
                    self.status_line = format!("Reset {} to global defaults.", entry.title_id);
                }
            });
        } else {
            ui.label("Select a title in Library to edit per-title overrides.");
        }
    }

    fn show_schema_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Profile TOML:");
            ui.text_edit_singleline(&mut self.profile_path_buf);
            if ui.button("Load").clicked() {
                match load_profile_doc(Path::new(&self.profile_path_buf)) {
                    Ok(doc) => {
                        self.profile_doc = Some(doc);
                        self.status_line = "Loaded declarative title profile.".to_owned();
                    }
                    Err(e) => self.status_line = format!("Load profile error: {e}"),
                }
            }
            if ui.button("Save").clicked()
                && let Some(ref doc) = self.profile_doc
            {
                match save_profile_doc(Path::new(&self.profile_path_buf), doc) {
                    Ok(()) => self.status_line = "Saved declarative title profile.".to_owned(),
                    Err(e) => self.status_line = format!("Save profile error: {e}"),
                }
            }
        });
        ui.separator();
        if let Some(ref mut doc) = self.profile_doc {
            ui.label(format!("Title ID: {}  |  Label: {}", doc.title_id, doc.label));
            ui.horizontal(|ui| {
                ui.label("Default FPS:");
                ui.add(egui::DragValue::new(&mut doc.default_fps).range(0..=240));
            });
            for field in &mut doc.fields {
                ui.horizontal(|ui| {
                    ui.label(&field.label);
                    ui.text_edit_singleline(&mut field.value);
                });
            }
        } else {
            ui.label("Load a profile TOML or select a discovered title.");
        }
    }

    fn show_saves_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("XGameSave Root:");
            ui.text_edit_singleline(&mut self.save_root_buf);
            if ui.button("Refresh").clicked() {
                match list_containers(Path::new(&self.save_root_buf)) {
                    Ok(list) => {
                        self.containers = list;
                        self.status_line =
                            format!("Found {} save container(s).", self.containers.len());
                    }
                    Err(e) => self.status_line = format!("Save scan error: {e}"),
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Backup / Export Dir:");
            ui.text_edit_singleline(&mut self.backup_dir_buf);
            if ui.button("Backup All").clicked() {
                match backup_save_root(
                    Path::new(&self.save_root_buf),
                    Path::new(&self.backup_dir_buf),
                ) {
                    Ok(n) => self.status_line = format!("Backed up {n} blob(s)."),
                    Err(e) => self.status_line = format!("Backup failed: {e}"),
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label("Import File:");
            ui.text_edit_singleline(&mut self.import_src_buf);
            ui.label("Container:");
            ui.text_edit_singleline(&mut self.import_container_buf);
            if ui.button("Import").clicked() {
                match import_container(
                    Path::new(&self.save_root_buf),
                    &self.import_container_buf,
                    "save.dat",
                    Path::new(&self.import_src_buf),
                    None,
                ) {
                    Ok(v) => self.status_line = format!("Imported container v{v}."),
                    Err(e) => self.status_line = format!("Import failed: {e}"),
                }
            }
        });
        ui.separator();
        for c in &self.containers {
            ui.horizontal(|ui| {
                ui.label(format!("{} (v{}, {} blob(s))", c.name, c.version, c.blobs.len()));
                if ui.button("Export").clicked() && !self.backup_dir_buf.is_empty() {
                    let _ = export_container(
                        Path::new(&self.save_root_buf),
                        &c.name,
                        &PathBuf::from(&self.backup_dir_buf).join(&c.name),
                    );
                }
            });
        }
    }
}

impl eframe::App for BoxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let launch_snapshot = self.launch_state.lock().unwrap_or_else(|e| e.into_inner()).clone();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Boxon Custom Software Runtime");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Library, "Library");
                ui.selectable_value(&mut self.tab, Tab::Settings, "Settings");
                ui.selectable_value(&mut self.tab, Tab::Schema, "Profile / Schema");
                ui.selectable_value(&mut self.tab, Tab::Saves, "Saves");
            });
            ui.separator();

            match self.tab {
                Tab::Library => self.show_library_tab(ui),
                Tab::Settings => self.show_settings_tab(ui),
                Tab::Schema => self.show_schema_tab(ui),
                Tab::Saves => self.show_saves_tab(ui),
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(format!("Status: {}", self.status_line));
                ui.separator();
                ui.label(format!("Child: {launch_snapshot:?}"));
            });
        });
    }
}

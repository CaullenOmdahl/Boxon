//! Offscreen in-game overlay compositor worker (`OverlayRenderer` <-> `OverlayShm`) (#339).
//!
//! # Ownership and data flow
//!
//! * Spawned once per active game session on a dedicated background thread inside `boxon-gui`.
//! * Owns a headless Slint [`OverlayRenderer`] bound to [`NavBinding`] via
//!   [`boxon_ui::overlay_host::install_headless_platform`] on that thread (isolated from the
//!   main winit window's thread-local Slint platform).
//! * Reads [`OverlayShm`] host swapchain dimensions, HDR state, open flag, and navigation ring
//!   pushed by `vkback` and `boxon-hle::modules::gameinput`, drives UI callbacks and live config
//!   synchronization, and writes premultiplied RGBA8 frames back through the SHM seqlock only
//!   when Slint actually redraws (`render_if_dirty`).
//!
//! # Threading
//!
//! * Never locks [`AppCore`] mutexes across network calls or heavy disk I/O.
//! * `vkback` toggles `OverlayShm::set_open` inside `config_overlay::toggle` before pushing
//!   [`nav::TOGGLE`]; this worker treats `nav::TOGGLE` strictly as a state-refresh / sub-sheet
//!   reset trigger and never flips `OverlayShm::set_open` on toggle receipt.

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use boxon_formats::overlay_shm::{MAX_OVERLAY_PIXELS, OverlayShm, nav as shm_nav};
use boxon_ui::model::{selector, toggle};
use boxon_ui::nav::NavInput;
use boxon_ui::overlay_host::{OverlayRenderer, install_headless_platform};
use boxon_ui::{OverlayState, OverlayWindow, SaveItem, SettingItem, StatusTone, Surface};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};

use crate::backend::{AppCore, EventSink, SessionEvent, block_on_http};
use crate::config::GlobalConfig;
use crate::presets::{self, PortablePreset};
use crate::runner::live_log_dir;
use crate::{desktop, saves, telemetry};

/// Shared FPS cap options matching `crates/boxon-ui/src/model.rs` 1:1.
pub(crate) const FPS_LIMIT_LABELS: [&str; 9] = [
    "Game default",
    "30",
    "40",
    "45",
    "48",
    "60",
    "90",
    "120",
    "Unlimited",
];

const FPS_LIMIT_VALUES: [(bool, u32); 9] = [
    (true, 0),
    (false, 30),
    (false, 40),
    (false, 45),
    (false, 48),
    (false, 60),
    (false, 90),
    (false, 120),
    (false, 0),
];

/// Shared UI brightness (HDR SDR-white level in nits) matching `crates/boxon-ui/src/model.rs` 1:1.
pub(crate) const UI_NITS_LABELS: [&str; 6] = ["80", "120", "160", "203", "300", "400"];
pub(crate) const UI_NITS_VALUES: [u32; 6] = [80, 120, 160, 203, 300, 400];

/// Wraps a selector step index cleanly modulo `count`.
pub(crate) fn wrap_step(cur: usize, count: usize, delta: i32) -> usize {
    if count == 0 {
        return 0;
    }
    (cur as isize + delta as isize).rem_euclid(count as isize) as usize
}

/// Maps `(fps_title_native, fps_limit)` to the selector index in [`FPS_LIMIT_LABELS`].
pub(crate) fn fps_index_from_cfg(fps_title_native: bool, fps_limit: u32) -> usize {
    if fps_title_native {
        return 0;
    }
    if fps_limit == 0 {
        return 8;
    }
    FPS_LIMIT_VALUES
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, (native, val))| !native && *val > 0)
        .min_by_key(|(_, (_, val))| val.abs_diff(fps_limit))
        .map(|(i, _)| i)
        .unwrap_or(5)
}

/// Applies a [`FPS_LIMIT_LABELS`] index onto `cfg`.
pub(crate) fn apply_fps_index(cfg: &mut GlobalConfig, idx: usize) {
    let (native, limit) = FPS_LIMIT_VALUES[idx.min(FPS_LIMIT_VALUES.len() - 1)];
    cfg.fps_title_native = native;
    cfg.fps_limit = limit;
}

/// Maps `ui_nits` to the selector index in [`UI_NITS_LABELS`].
pub(crate) fn ui_nits_index(ui_nits: u32) -> usize {
    UI_NITS_VALUES
        .iter()
        .enumerate()
        .min_by_key(|(_, v)| v.abs_diff(ui_nits))
        .map(|(i, _)| i)
        .unwrap_or(3)
}

/// Applies a [`UI_NITS_LABELS`] index onto `cfg`.
pub(crate) fn apply_ui_nits_index(cfg: &mut GlobalConfig, idx: usize) {
    cfg.ui_nits = UI_NITS_VALUES[idx.min(UI_NITS_VALUES.len() - 1)];
}

pub(crate) const DYNAMIC_GOVERNOR_LABELS: [&str; 4] =
    ["Off", "Target 30 FPS", "Target 45 FPS", "Target 60 FPS"];
pub(crate) const DYNAMIC_GOVERNOR_VALUES: [&str; 4] = ["off", "30", "45", "60"];

/// Maps a stored `dynamic_profile` setting onto its [`DYNAMIC_GOVERNOR_LABELS`] index.
pub(crate) fn dynamic_governor_index(raw: &str) -> usize {
    let norm = crate::config::normalize_dynamic_profile(raw);
    DYNAMIC_GOVERNOR_VALUES
        .iter()
        .position(|v| *v == norm)
        .unwrap_or(0)
}

/// Prepends a quick-symptom tag prefix (`crash`, `visual`, `perf`, `input`, `hardware`) to report text.
pub(crate) fn apply_report_tag(existing: &str, tag: &str) -> String {
    let prefix = match tag {
        "crash" => "[Crash]",
        "visual" => "[Visual]",
        "perf" => "[Performance]",
        "input" => "[Input]",
        "hardware" => "[Hardware Verification]",
        _ => return existing.to_owned(),
    };
    let trimmed = existing.trim();
    if trimmed.contains(prefix) {
        return trimmed.to_owned();
    }
    if trimmed.is_empty() {
        format!("{prefix} ")
    } else {
        format!("{prefix} {trimmed}")
    }
}

/// Infers telemetry report kind from symptom prefix tags in report text.
///
/// `[Hardware Verification]` maps to `"compat"` so reports are accepted by both local
/// `normalize_kind` and the deployed `telemetry-worker` (`crash|bug|perf|compat|session`) (#369).
pub(crate) fn infer_report_kind(notes: &str) -> &'static str {
    if notes.contains("[Hardware Verification]") {
        "compat"
    } else if notes.contains("[Crash]") || notes.contains("[CRASH]") {
        "crash"
    } else if notes.contains("[Visual]") {
        "visual"
    } else if notes.contains("[Performance]") {
        "perf"
    } else if notes.contains("[Input]") {
        "input"
    } else {
        "manual"
    }
}

/// Derives a concise summary line for a launcher/overlay report draft (#369, #528).
pub(crate) fn default_report_summary(kind: &str, notes: &str) -> String {
    let clean = crate::telemetry::strip_ansi_escapes(notes);
    let trimmed = clean.trim();
    if trimmed.is_empty() || (kind == "compat" && trimmed == "[Hardware Verification]") {
        return if kind == "compat" {
            "Hardware & Performance Verification report".to_owned()
        } else {
            "Launcher problem report".to_owned()
        };
    }
    trimmed
        .lines()
        .next()
        .unwrap_or("Launcher problem report")
        .chars()
        .take(80)
        .collect()
}

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNG_IEND_TRAILER: &[u8; 12] = b"\x00\x00\x00\x00IEND\xae\x42\x60\x82";
/// Maximum time `Send` waits for `vkback` to flush a freshly armed screenshot PNG.
pub(crate) const SCREENSHOT_WAIT_TIMEOUT: Duration = Duration::from_millis(1500);
const SCREENSHOT_POLL_INTERVAL: Duration = Duration::from_millis(50);

fn is_complete_png(bytes: &[u8]) -> bool {
    bytes.len() >= PNG_MAGIC.len() + PNG_IEND_TRAILER.len()
        && bytes.starts_with(PNG_MAGIC)
        && bytes.ends_with(PNG_IEND_TRAILER)
}

/// Returns raw bytes of the newest complete `.png` inside `dir` whose modification time is at or
/// after `armed_at` and within the private screenshot size cap.
///
/// Never returns PNGs predating `armed_at` so stale frames from earlier sessions cannot be leaked.
pub(crate) fn newest_screenshot_in_dir_since(dir: &Path, armed_at: SystemTime) -> Option<Vec<u8>> {
    // INVARIANT (#379): only accept PNGs written at or after the report attach arm timestamp.
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(SystemTime, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("png") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let len = meta.len() as usize;
        if len == 0 || len > telemetry::MAX_SCREENSHOT_RAW_BYTES {
            continue;
        }
        let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
        if mtime < armed_at {
            continue;
        }
        candidates.push((mtime, path));
    }
    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, path) in candidates {
        if let Ok(bytes) = std::fs::read(&path)
            && is_complete_png(&bytes)
        {
            return Some(bytes);
        }
    }
    None
}

/// Polls `dir` until a complete `.png` newer than `armed_at` appears or `timeout` elapses.
pub(crate) fn wait_for_screenshot_in_dir(
    dir: &Path,
    armed_at: SystemTime,
    timeout: Duration,
    poll_interval: Duration,
) -> Option<Vec<u8>> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(bytes) = newest_screenshot_in_dir_since(dir, armed_at) {
            return Some(bytes);
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        let step = poll_interval.min(deadline.saturating_duration_since(now));
        if step.is_zero() {
            return None;
        }
        std::thread::sleep(step);
    }
}

/// Waits up to `timeout` for a freshly captured PNG in [`live_log_dir`] written at or after
/// `armed_at`.
pub(crate) fn capture_live_screenshot_since(
    armed_at: SystemTime,
    timeout: Duration,
) -> Option<Vec<u8>> {
    wait_for_screenshot_in_dir(&live_log_dir(), armed_at, timeout, SCREENSHOT_POLL_INTERVAL)
}

/// Builds the honest screenshot preview header matching what `Send` will actually upload.
pub(crate) fn report_screenshot_preview_banner(
    attach: bool,
    armed_at: Option<SystemTime>,
    dir: &Path,
) -> &'static str {
    if !attach {
        return "No screenshot attached.\n\n";
    }
    match armed_at {
        Some(ts) if newest_screenshot_in_dir_since(dir, ts).is_some() => {
            "Private screenshot attached (sent ONLY on encrypted Send; stripped from local files and GitHub).\n\n"
        }
        Some(_) => {
            "Private screenshot armed (waiting for next captured frame; if unavailable on Send, report sends without a screenshot; always excluded from local files and GitHub).\n\n"
        }
        None => "No screenshot attached.\n\n",
    }
}

/// Clamps host dimensions so `panel_w * h <= MAX_OVERLAY_PIXELS` without clipping panel layout.
fn clamp_host_dimensions(w: u32, h: u32) -> (u32, u32) {
    let w = w.max(640);
    let h = h.max(360);
    let panel_w = (w * 40).div_ceil(100).max(1);
    let need = panel_w as usize * h as usize;
    if need <= MAX_OVERLAY_PIXELS {
        return (w, h);
    }
    let factor = (MAX_OVERLAY_PIXELS as f64 / need as f64).sqrt() * 0.99;
    let scaled_w = ((w as f64 * factor).floor() as u32).max(640);
    let scaled_h = ((h as f64 * factor).floor() as u32).max(360);
    (scaled_w, scaled_h)
}

fn load_presets_for_overlay(core: &AppCore) -> Vec<PortablePreset> {
    let mut list = presets::list_presets(&core.config_dir).unwrap_or_default();
    if list.is_empty() {
        list = presets::built_in_presets();
    }
    list
}

/// Returns `true` when `launch_mode` is one of the locked PortWatch benchmark modes.
pub(crate) fn is_portwatch_launch_mode(launch_mode: &str) -> bool {
    matches!(
        crate::config::normalize_launch_mode(launch_mode),
        "portwatch_rt_on" | "portwatch_rt_off"
    )
}

/// Returns `true` when the active effective config locks the Dynamic Profile governor off (`#211`,
/// `#433`, `#443`, Rule 8).
///
/// INVARIANT (#433, #443): locked vs Custom profile state is evaluated on `EffectiveConfig` (so
/// per-title overrides and PortWatch launch modes are honored), never by raw `console_profile`.
fn governor_locked_by_profile(eff: &crate::config::EffectiveConfig) -> bool {
    is_portwatch_launch_mode(&eff.launch_mode) || eff.locked_profile().is_some()
}

const MOUSE_SENS_VALUES: [f32; 9] = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00];
const MOUSE_SENS_LABELS: [&str; 9] = [
    "0.25x", "0.50x", "0.75x", "1.00x", "1.25x", "1.50x", "2.00x", "2.50x", "3.00x",
];
const MOUSE_ADS_VALUES: [f32; 7] = [0.25, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25];
const MOUSE_ADS_LABELS: [&str; 7] = ["0.25x", "0.40x", "0.50x", "0.65x", "0.80x", "1.00x", "1.25x"];
const SPRINT_MODE_VALUES: [&str; 2] = ["hold", "toggle"];
const SPRINT_MODE_LABELS: [&str; 2] = ["Hold", "Toggle"];

fn nearest_f32_index(values: &[f32], cur: f32) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a - cur)
                .abs()
                .partial_cmp(&(*b - cur).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(0, |(i, _)| i)
}

fn title_fps_overridden(core: &AppCore) -> bool {
    let Some(title) = core.selected_title() else {
        return false;
    };
    crate::config::load_title_override(&core.config_dir.join("titles"), &title.title_id)
        .ok()
        .is_some_and(|ov| ov.fps_limit.is_some() || ov.fps_title_native.is_some())
}

fn build_overlay_items(
    core: &AppCore,
    hdr_active: bool,
) -> (Vec<SettingItem>, Vec<PortablePreset>, u32) {
    let cfg = core.config();
    let eff = core.effective_config_for_selected(&cfg);
    let is_pw = is_portwatch_launch_mode(&eff.launch_mode);
    let fps_overridden = title_fps_overridden(core);
    let preset_list = load_presets_for_overlay(core);
    let matched = presets::find_matching_preset_id(&preset_list, &cfg);
    // INVARIANT (#538): When current settings do not match any built-in/saved preset (Custom),
    // display `"Custom"` at index 0 rather than mislabeling Custom tuning as `"Series S"`.
    let (preset_names, preset_idx): (Vec<&str>, usize) = match matched
        .as_deref()
        .and_then(|id| preset_list.iter().position(|p| p.id == id))
    {
        Some(idx) => (
            preset_list.iter().map(|p| p.name.as_str()).collect(),
            idx,
        ),
        None => {
            let mut names = Vec::with_capacity(preset_list.len() + 1);
            names.push("Custom");
            names.extend(preset_list.iter().map(|p| p.name.as_str()));
            (names, 0)
        }
    };
    let vib_on = cfg.ui_haptics && cfg.rumble_gain_db > -29.0;

    let mut preset_item = selector(
        "overlay.preset",
        "Preset",
        "Applies live graphics settings now; console profile and RT apply on next launch.",
        &preset_names,
        preset_idx,
    );
    if is_pw {
        preset_item.disabled = true;
        preset_item.disabled_reason = SharedString::from("Locked in PortWatch");
    }

    let mut fps_item = selector(
        "overlay.fps-limit",
        "Frame rate limit",
        "Applies immediately; lower limits keep frame times steadier.",
        &FPS_LIMIT_LABELS,
        fps_index_from_cfg(eff.fps_title_native, eff.fps_limit),
    );
    if is_pw {
        fps_item.disabled = true;
        fps_item.disabled_reason = SharedString::from("Locked uncapped in PortWatch");
    } else if fps_overridden {
        fps_item.disabled = true;
        fps_item.disabled_reason = SharedString::from("Overridden per-title");
    }

    let gov_locked = governor_locked_by_profile(&eff);
    let mut governor_item = selector(
        "overlay.dynamic-governor",
        "Dynamic governor",
        "Auto-adjusts render scale, RCAS sharpening, and detile budget to hold target FPS.",
        &DYNAMIC_GOVERNOR_LABELS,
        dynamic_governor_index(if gov_locked {
            "off"
        } else {
            &cfg.dynamic_profile
        }),
    );
    if gov_locked {
        // INVARIANT (#211, Rule 8 & Rule 10): Dynamic governor is locked off in Series S/X and
        // PortWatch profiles so console/benchmark sessions stay deterministic.
        governor_item.disabled = true;
        governor_item.disabled_reason = SharedString::from(
            if is_portwatch_launch_mode(&eff.launch_mode) {
                "Locked off in PortWatch"
            } else {
                "Custom profile only"
            },
        );
    }

    let mut brightness_item = selector(
        "overlay.menu-brightness",
        "Menu brightness",
        "How bright this menu is, in nits (HDR10 swapchain).",
        &UI_NITS_LABELS,
        ui_nits_index(cfg.ui_nits),
    );
    if !hdr_active {
        // INVARIANT (#398, Rule 15): `ui_nits` only scales the PQ composite on HDR10 swapchains.
        brightness_item.disabled = true;
        brightness_item.disabled_reason = SharedString::from("HDR only");
    }

    let items = vec![
        preset_item,
        fps_item,
        governor_item,
        brightness_item,
        toggle(
            "overlay.vibration",
            "Controller vibration",
            "Rumble in game (applies on next launch).",
            vib_on,
        ),
        toggle(
            "overlay.mouse-camera",
            "Mouse camera look",
            "Applies immediately; capture mouse to steer the camera.",
            cfg.mouse_camera,
        ),
        selector(
            "overlay.mouse-sens",
            "Mouse sensitivity",
            "Applies immediately without restarting.",
            &MOUSE_SENS_LABELS,
            nearest_f32_index(&MOUSE_SENS_VALUES, cfg.mouse_sensitivity),
        ),
        selector(
            "overlay.mouse-ads-scale",
            "Mouse ADS scale",
            "Applies immediately; aim-down-sights sensitivity multiplier.",
            &MOUSE_ADS_LABELS,
            nearest_f32_index(&MOUSE_ADS_VALUES, cfg.mouse_ads_scale),
        ),
        toggle(
            "overlay.mouse-invert-y",
            "Invert mouse Y",
            "Applies immediately; flips vertical mouse look.",
            cfg.mouse_invert_y,
        ),
        selector(
            "overlay.sprint-mode",
            "Sprint mode",
            "Applies immediately; Hold or Toggle Left Stick Click (Shift).",
            &SPRINT_MODE_LABELS,
            usize::from(crate::config::normalize_sprint_mode(&cfg.sprint_mode) == "toggle"),
        ),
        toggle(
            "overlay.control-legend",
            "Control legend (F8)",
            "Applies immediately; compact bottom-left KB+M binding reference.",
            cfg.control_legend,
        ),
    ];
    (items, preset_list, cfg.ui_nits)
}

fn build_overlay_saves(core: &AppCore, title_name: &str) -> Vec<SaveItem> {
    let data_dir = core.data_dir();
    let other_titles: Vec<String> = core
        .report
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .iter()
        .map(|e| e.display_name.clone())
        .filter(|n| !n.eq_ignore_ascii_case(title_name))
        .collect();
    let containers = saves::filter_containers_for_title(
        saves::list_containers_enriched(&data_dir, None).unwrap_or_default(),
        title_name,
        &other_titles,
    );
    let mut out = Vec::new();
    for c in containers.into_iter().take(6) {
        let kb = c.total_bytes.div_ceil(1024);
        out.push(SaveItem {
            id: SharedString::from(format!("slot:{}", c.container_name)),
            title: SharedString::from(c.display_name),
            when: SharedString::from(c.age_label),
            meta: SharedString::from(format!("{} files · {} KB", c.file_count, kb)),
            primary_label: SharedString::from("Back up"),
            secondary_label: SharedString::from("Export"),
            can_delete: false,
        });
    }
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let pending_restore = core.pending_overlay_restore();
    let backups: Vec<_> = saves::list_backups(&data_dir.join("backups"))
        .unwrap_or_default()
        .into_iter()
        .filter(|b| saves::backup_matches_title(&b.path, title_name, &other_titles))
        .collect();
    for b in backups.into_iter().take(3) {
        if let Some(dir_name) = b.path.file_name().and_then(|n| n.to_str()) {
            let queued = pending_restore.as_deref() == Some(dir_name);
            out.push(SaveItem {
                id: SharedString::from(format!("bak:{dir_name}")),
                title: SharedString::from(format!("Backup ({})", b.label)),
                when: SharedString::from(saves::age_label(Some(b.created_unix_secs), now_secs)),
                meta: SharedString::from(if queued {
                    format!("{} slots · queued for exit", b.slot_count)
                } else {
                    format!("{} slots · {} files", b.slot_count, b.file_count)
                }),
                primary_label: SharedString::from(if queued {
                    "Cancel restore"
                } else {
                    "Restore on exit"
                }),
                secondary_label: SharedString::default(),
                can_delete: false,
            });
        }
    }
    out
}

fn refresh_overlay_models(ui: &OverlayWindow, core: &AppCore, title_name: &str) {
    let cfg = core.config();
    let status = crate::controllers::controllers_prompt_status(&core.config_dir);
    let slot0 = status
        .published
        .then(|| boxon_core::controller::Family::from_id(&status.slot0))
        .flatten()
        .or_else(|| {
            crate::controllers::controllers_detect(
                cfg.controller.mapping_db.clone(),
                Some(cfg.controller.input_backend.as_str().to_owned()),
            )
            .devices
            .into_iter()
            .find_map(|d| boxon_core::controller::Family::from_id(d.family.id))
        });
    let (_, ui_style, swap_nintendo) = crate::ui_controller::resolve_ui_prompt_style(
        cfg.controller.prompt_style,
        cfg.controller.nintendo_labels,
        slot0,
    );
    let mode = ui.global::<boxon_ui::Mode>();
    mode.set_prompt_style(ui_style);
    mode.set_nintendo_labels(swap_nintendo);
    let hdr_active = mode.get_hdr();

    let (items, _, ui_nits) = build_overlay_items(core, hdr_active);
    let saves = build_overlay_saves(core, title_name);
    ui.global::<Surface>()
        .set_ui_nits((ui_nits as f32).clamp(80.0, 400.0));
    let state = ui.global::<OverlayState>();
    state.set_items(ModelRc::new(VecModel::from(items)));
    state.set_saves(ModelRc::new(VecModel::from(saves)));
}

fn refresh_overlay_report_preview(
    ui: &OverlayWindow,
    core: &AppCore,
    title_name: &str,
    armed_at: Option<SystemTime>,
) {
    let state = ui.global::<OverlayState>();
    let notes = state.get_report_text().to_string();
    let kind = infer_report_kind(&notes);
    let summary = if notes.trim().is_empty() {
        format!("In-game report ({title_name})")
    } else {
        notes
            .lines()
            .next()
            .unwrap_or("In-game report")
            .chars()
            .take(80)
            .collect()
    };
    let snap = core.snapshot_for_telemetry();
    let data_dir = core.data_dir();
    let channel = snap.cfg.update_channel.clone();
    let attach = state.get_report_attach();
    match telemetry::build_report_draft(
        &snap,
        &data_dir,
        &channel,
        Some(kind),
        Some(&summary),
        Some(&notes),
        true,
        true,
        None,
    ) {
        Ok(draft) => {
            let privacy = report_screenshot_preview_banner(attach, armed_at, &live_log_dir());
            state.set_report_preview(SharedString::from(format!("{privacy}{}", draft.pretty_json)));
        }
        Err(e) => {
            state.set_report_preview(SharedString::from(format!("Could not prepare draft: {e}")));
        }
    }
}

struct OverlayReportOutcome {
    attach_requested: bool,
    screenshot_attached: bool,
    result: Result<String, String>,
}

fn set_overlay_status(
    ui: &OverlayWindow,
    status_until: &Cell<Option<Instant>>,
    tone: StatusTone,
    message: &str,
) {
    let os = ui.global::<OverlayState>();
    os.set_status(SharedString::from(message));
    os.set_status_tone(tone);
    let ttl = if tone == StatusTone::Fault {
        Duration::from_secs(12)
    } else {
        Duration::from_secs(7)
    };
    status_until.set(Some(Instant::now() + ttl));
}

#[allow(clippy::too_many_arguments)]
fn step_overlay_setting(
    ui: &OverlayWindow,
    core: &AppCore,
    title_name: &str,
    shm: &OverlayShm,
    on_event: &EventSink,
    status_until: &Cell<Option<Instant>>,
    id: &str,
    delta: i32,
) {
    let mut cfg = core.config();
    match id {
        "overlay.preset" => {
            let eff = core.effective_config_for_selected(&cfg);
            if is_portwatch_launch_mode(&eff.launch_mode) {
                return;
            }
            let presets_list = load_presets_for_overlay(core);
            if presets_list.is_empty() {
                return;
            }
            let cur_id = presets::find_matching_preset_id(&presets_list, &cfg);
            let next = match cur_id
                .as_deref()
                .and_then(|pid| presets_list.iter().position(|p| p.id == pid))
            {
                Some(cur) => wrap_step(cur, presets_list.len(), delta),
                None if delta >= 0 => 0,
                None => presets_list.len() - 1,
            };
            presets::apply_preset(&mut cfg, &presets_list[next]);
        }
        "overlay.fps-limit" => {
            let eff = core.effective_config_for_selected(&cfg);
            if is_portwatch_launch_mode(&eff.launch_mode) || title_fps_overridden(core) {
                return;
            }
            let cur = fps_index_from_cfg(cfg.fps_title_native, cfg.fps_limit);
            let next = wrap_step(cur, FPS_LIMIT_LABELS.len(), delta);
            apply_fps_index(&mut cfg, next);
        }
        "overlay.dynamic-governor" => {
            // INVARIANT (#211, #443, Rule 8 & Rule 10): Reject live steps on locked Series S/X and
            // PortWatch effective profiles; Custom mode writes `overlay.conf` and bumps `config_epoch`.
            let eff = core.effective_config_for_selected(&cfg);
            if governor_locked_by_profile(&eff) {
                return;
            }
            let cur = dynamic_governor_index(&cfg.dynamic_profile);
            let next = wrap_step(cur, DYNAMIC_GOVERNOR_VALUES.len(), delta);
            cfg.dynamic_profile = DYNAMIC_GOVERNOR_VALUES[next].to_owned();
        }
        "overlay.menu-brightness" => {
            if !ui.global::<boxon_ui::Mode>().get_hdr() {
                return;
            }
            let cur = ui_nits_index(cfg.ui_nits);
            let next = wrap_step(cur, UI_NITS_LABELS.len(), delta);
            apply_ui_nits_index(&mut cfg, next);
        }
        "overlay.vibration" => {
            let next = !(cfg.ui_haptics && cfg.rumble_gain_db > -29.0);
            cfg.ui_haptics = next;
            cfg.rumble_gain_db = if next { 0.0 } else { -30.0 };
        }
        "overlay.mouse-camera" => {
            cfg.mouse_camera = !cfg.mouse_camera;
        }
        "overlay.mouse-sens" => {
            let cur = nearest_f32_index(&MOUSE_SENS_VALUES, cfg.mouse_sensitivity);
            let next = wrap_step(cur, MOUSE_SENS_VALUES.len(), delta);
            cfg.mouse_sensitivity = MOUSE_SENS_VALUES[next];
        }
        "overlay.mouse-ads-scale" => {
            let cur = nearest_f32_index(&MOUSE_ADS_VALUES, cfg.mouse_ads_scale);
            let next = wrap_step(cur, MOUSE_ADS_VALUES.len(), delta);
            cfg.mouse_ads_scale = MOUSE_ADS_VALUES[next];
        }
        "overlay.mouse-invert-y" => {
            cfg.mouse_invert_y = !cfg.mouse_invert_y;
        }
        "overlay.sprint-mode" => {
            let cur = usize::from(crate::config::normalize_sprint_mode(&cfg.sprint_mode) == "toggle");
            let next = wrap_step(cur, SPRINT_MODE_VALUES.len(), delta);
            cfg.sprint_mode = SPRINT_MODE_VALUES[next].to_owned();
        }
        "overlay.control-legend" => {
            cfg.control_legend = !cfg.control_legend;
        }
        _ => return,
    }
    if let Err(e) = core.save_and_sync_overlay_for_active_session(cfg) {
        let msg = format!("Could not save setting: {e}");
        set_overlay_status(ui, status_until, StatusTone::Fault, &msg);
        on_event(SessionEvent::Notice {
            tone: StatusTone::Fault,
            message: msg,
        });
        return;
    }
    // INVARIANT (#393): Bump `config_epoch` only after `save_and_sync_overlay` succeeds so
    // `vkback` reloads the newly written `overlay.conf` atomically on the next present.
    shm.bump_config_epoch();
    on_event(SessionEvent::OverlayConfigChanged);
    refresh_overlay_models(ui, core, title_name);
}

fn handle_overlay_save_action(
    ui: &OverlayWindow,
    core: &AppCore,
    title_name: &str,
    on_event: &EventSink,
    status_until: &Cell<Option<Instant>>,
    id: &str,
) -> bool {
    let Some(rest) = id.strip_prefix("overlay.save.") else {
        return false;
    };
    let data_dir = core.data_dir();
    let backups_root = data_dir.join("backups");
    if let Some((slot_key, action)) = rest.rsplit_once('.') {
        if let Some(container) = slot_key.strip_prefix("slot:") {
            match action {
                // INVARIANT (#401): Per-card "Back up" backs up only the selected container,
                // never unrelated save slots.
                "primary" => match saves::backup_container_dated(
                    &data_dir,
                    container,
                    &backups_root,
                    &format!("overlay-{container}"),
                ) {
                    Ok(snap) => {
                        let msg = format!(
                            "Backed up save slot {container} ({} files).",
                            snap.file_count
                        );
                        set_overlay_status(ui, status_until, StatusTone::Ok, &msg);
                        on_event(SessionEvent::Notice {
                            tone: StatusTone::Ok,
                            message: msg,
                        });
                    }
                    Err(e) => {
                        let msg = format!("Save backup failed: {e}");
                        set_overlay_status(ui, status_until, StatusTone::Fault, &msg);
                        on_event(SessionEvent::Notice {
                            tone: StatusTone::Fault,
                            message: msg,
                        });
                    }
                },
                "secondary" => {
                    let dest = data_dir.join("exports").join(container);
                    match saves::export_container(&data_dir, container, &dest) {
                        Ok(files) => {
                            let msg =
                                format!("Exported {} files to {}.", files.len(), dest.display());
                            set_overlay_status(ui, status_until, StatusTone::Ok, &msg);
                            on_event(SessionEvent::Notice {
                                tone: StatusTone::Ok,
                                message: msg,
                            });
                        }
                        Err(e) => {
                            let msg = format!("Save export failed: {e}");
                            set_overlay_status(ui, status_until, StatusTone::Fault, &msg);
                            on_event(SessionEvent::Notice {
                                tone: StatusTone::Fault,
                                message: msg,
                            });
                        }
                    }
                }
                _ => return false,
            }
            refresh_overlay_models(ui, core, title_name);
            return true;
        }
        if let Some(bak_dir) = slot_key.strip_prefix("bak:")
            && action == "primary"
        {
            // INVARIANT (#381): never overwrite live save files while the title is running; queue
            // the backup restore so `run_launch_session` applies it cleanly after the title exits.
            let queued = core.toggle_pending_overlay_restore(bak_dir);
            let msg = if queued {
                "Restore queued: will apply safely when the game exits.".to_owned()
            } else {
                "Cancelled queued backup restore.".to_owned()
            };
            set_overlay_status(ui, status_until, StatusTone::Ok, &msg);
            on_event(SessionEvent::Notice {
                tone: StatusTone::Ok,
                message: msg,
            });
            refresh_overlay_models(ui, core, title_name);
            return true;
        }
    }
    false
}

/// Grace period after Quick Menu `Quit to Boxon` before the launcher's `ProcessSupervisor`
/// escalates to `launch_ctrl.request_stop()` if the title's present/suspend loop is stalled (#397).
const OVERLAY_QUIT_FALLBACK_TIMEOUT: Duration = Duration::from_secs(4);

fn check_stalled_quit_fallback(
    quit_requested_at: &Cell<Option<Instant>>,
    now: Instant,
    timeout: Duration,
    launch_ctrl: &crate::runner::LaunchController,
) -> bool {
    if let Some(requested_at) = quit_requested_at.get()
        && now.saturating_duration_since(requested_at) >= timeout
    {
        quit_requested_at.set(None);
        // INVARIANT (#397): If the title's present/suspend path did not exit within the grace
        // window (e.g., stalled presents or deadlocked title), terminate the session cleanly via
        // the launcher's ProcessSupervisor.
        launch_ctrl.request_stop();
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn wire_overlay_callbacks(
    ui: &OverlayWindow,
    core: Arc<AppCore>,
    title_name: String,
    shm: Arc<OverlayShm>,
    on_event: EventSink,
    nav_dirty: Rc<Cell<bool>>,
    report_attach_armed_at: Rc<Cell<Option<SystemTime>>>,
    status_until: Rc<Cell<Option<Instant>>>,
    quit_requested_at: Rc<Cell<Option<Instant>>>,
    report_sending: Rc<Cell<bool>>,
    report_tx: Sender<OverlayReportOutcome>,
) {
    let state = ui.global::<OverlayState>();
    let ui_weak = ui.as_weak();

    {
        let core = Arc::clone(&core);
        let title_name = title_name.clone();
        let shm = Arc::clone(&shm);
        let on_event = Arc::clone(&on_event);
        let status_until = Rc::clone(&status_until);
        let ui_weak = ui_weak.clone();
        state.on_step(move |id, delta| {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            step_overlay_setting(
                &ui,
                &core,
                &title_name,
                &shm,
                &on_event,
                &status_until,
                id.as_str(),
                delta,
            );
        });
    }

    {
        let core = Arc::clone(&core);
        let title_name = title_name.clone();
        let shm = Arc::clone(&shm);
        let on_event = Arc::clone(&on_event);
        let nav_dirty = Rc::clone(&nav_dirty);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let status_until = Rc::clone(&status_until);
        let ui_weak = ui_weak.clone();
        state.on_activate(move |id| {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let id_str = id.as_str();
            if matches!(
                id_str,
                "overlay.preset"
                    | "overlay.fps-limit"
                    | "overlay.dynamic-governor"
                    | "overlay.menu-brightness"
                    | "overlay.vibration"
                    | "overlay.mouse-camera"
                    | "overlay.mouse-sens"
                    | "overlay.mouse-ads-scale"
                    | "overlay.mouse-invert-y"
                    | "overlay.sprint-mode"
                    | "overlay.control-legend"
            ) {
                step_overlay_setting(
                    &ui,
                    &core,
                    &title_name,
                    &shm,
                    &on_event,
                    &status_until,
                    id_str,
                    1,
                );
                return;
            }
            if handle_overlay_save_action(
                &ui,
                &core,
                &title_name,
                &on_event,
                &status_until,
                id_str,
            ) {
                nav_dirty.set(true);
                return;
            }
            let os = ui.global::<OverlayState>();
            match id_str {
                "overlay.report" => {
                    // INVARIANT (#339, #379, Rule #1): Screenshot attach is OFF by default on every open.
                    os.set_report_attach(false);
                    armed_at.set(None);
                    AppCore::clear_diagnostic_capture();
                    refresh_overlay_report_preview(&ui, &core, &title_name, None);
                    os.set_report_open(true);
                    nav_dirty.set(true);
                }
                "overlay.report.close" => {
                    os.set_report_open(false);
                    os.set_report_attach(false);
                    armed_at.set(None);
                    AppCore::clear_diagnostic_capture();
                    nav_dirty.set(true);
                }
                "overlay.report.attach" => {
                    let next = !os.get_report_attach();
                    os.set_report_attach(next);
                    if next {
                        let now = SystemTime::now();
                        armed_at.set(Some(now));
                        shm.request_shot();
                    } else {
                        armed_at.set(None);
                        AppCore::clear_diagnostic_capture();
                    }
                    refresh_overlay_report_preview(&ui, &core, &title_name, armed_at.get());
                }
                "overlay.report.send" => os.invoke_report_send(),
                "overlay.report.save-file" => os.invoke_report_save_file(),
                "overlay.report.github" => os.invoke_report_github(),
                "overlay.resume" => os.invoke_resume(),
                _ => {
                    if let Some(tag) = id_str.strip_prefix("overlay.report.tag.") {
                        let next = apply_report_tag(os.get_report_text().as_str(), tag);
                        os.set_report_text(SharedString::from(next));
                        refresh_overlay_report_preview(&ui, &core, &title_name, armed_at.get());
                    }
                }
            }
        });
    }

    {
        let shm = Arc::clone(&shm);
        let nav_dirty = Rc::clone(&nav_dirty);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let ui_weak = ui_weak.clone();
        state.on_resume(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let os = ui.global::<OverlayState>();
                os.set_report_open(false);
                os.set_report_attach(false);
            }
            armed_at.set(None);
            AppCore::clear_diagnostic_capture();
            shm.set_open(false);
            nav_dirty.set(true);
        });
    }

    {
        let shm = Arc::clone(&shm);
        let nav_dirty = Rc::clone(&nav_dirty);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let quit_requested_at = Rc::clone(&quit_requested_at);
        let ui_weak = ui_weak.clone();
        state.on_hold_confirmed(move |id| {
            if id.as_str() == "overlay.quit" {
                if let Some(ui) = ui_weak.upgrade() {
                    let os = ui.global::<OverlayState>();
                    os.set_report_open(false);
                    os.set_report_attach(false);
                }
                armed_at.set(None);
                AppCore::clear_diagnostic_capture();
                shm.set_open(false);
                shm.request_quit();
                quit_requested_at.set(Some(Instant::now()));
                nav_dirty.set(true);
            }
        });
    }

    {
        let core = Arc::clone(&core);
        let title_name = title_name.clone();
        let on_event = Arc::clone(&on_event);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let status_until = Rc::clone(&status_until);
        let report_sending = Rc::clone(&report_sending);
        let report_tx = report_tx.clone();
        let ui_weak = ui_weak.clone();
        state.on_report_send(move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            if report_sending.replace(true) {
                return;
            }
            let os = ui.global::<OverlayState>();
            let notes = os.get_report_text().to_string();
            let kind = infer_report_kind(&notes);
            let summary = if notes.trim().is_empty() {
                format!("In-game report ({title_name})")
            } else {
                notes
                    .lines()
                    .next()
                    .unwrap_or("In-game report")
                    .chars()
                    .take(80)
                    .collect()
            };
            let attach_requested = os.get_report_attach();
            let armed = armed_at.get();
            let snap = core.snapshot_for_telemetry();
            let data_dir = core.data_dir();
            let channel = snap.cfg.update_channel.clone();
            os.set_report_preview(SharedString::from("Sending problem report..."));
            set_overlay_status(
                &ui,
                &status_until,
                StatusTone::Info,
                "Sending problem report...",
            );
            // INVARIANT (#381): never block the overlay compositor thread on screenshot waits or
            // report HTTP so Quick Menu navigation stays live and `OverlayShmCleanup::drop` never
            // delays session teardown on an unreachable endpoint.
            let report_tx = report_tx.clone();
            let on_event = Arc::clone(&on_event);
            let _ = std::thread::Builder::new()
                .name("boxon-overlay-report".to_owned())
                .spawn(move || {
                    let screenshot = if attach_requested {
                        armed.and_then(|ts| capture_live_screenshot_since(ts, SCREENSHOT_WAIT_TIMEOUT))
                    } else {
                        None
                    };
                    let result = match block_on_http(telemetry::submit_report_pure(
                        &snap,
                        &data_dir,
                        &channel,
                        kind,
                        &summary,
                        &notes,
                        true,
                        true,
                        None,
                        screenshot.as_deref(),
                    )) {
                        Ok(Ok(res)) => Ok(res.report_id),
                        Ok(Err(e)) | Err(e) => Err(e),
                    };
                    let outcome = OverlayReportOutcome {
                        attach_requested,
                        screenshot_attached: screenshot.is_some(),
                        result,
                    };
                    if let Err(err) = report_tx.send(outcome) {
                        // Overlay worker already exited; deliver result straight to the launcher.
                        let outcome = err.0;
                        match outcome.result {
                            Ok(report_id) => {
                                let suffix =
                                    if outcome.attach_requested && !outcome.screenshot_attached {
                                        " (no fresh screenshot was captured)"
                                    } else {
                                        ""
                                    };
                                on_event(SessionEvent::Notice {
                                    tone: StatusTone::Ok,
                                    message: format!("Sent problem report {report_id}{suffix}."),
                                });
                            }
                            Err(e) => on_event(SessionEvent::Notice {
                                tone: StatusTone::Fault,
                                message: format!("Report send failed: {e}"),
                            }),
                        }
                    }
                });
        });
    }

    {
        let core = Arc::clone(&core);
        let title_name = title_name.clone();
        let on_event = Arc::clone(&on_event);
        let nav_dirty = Rc::clone(&nav_dirty);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let status_until = Rc::clone(&status_until);
        let ui_weak = ui_weak.clone();
        state.on_report_save_file(move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let os = ui.global::<OverlayState>();
            let notes = os.get_report_text().to_string();
            let kind = infer_report_kind(&notes);
            let summary = if notes.trim().is_empty() {
                format!("In-game report ({title_name})")
            } else {
                notes
                    .lines()
                    .next()
                    .unwrap_or("In-game report")
                    .chars()
                    .take(80)
                    .collect()
            };
            let snap = core.snapshot_for_telemetry();
            let data_dir = core.data_dir();
            let channel = snap.cfg.update_channel.clone();
            let dest_dir = data_dir.join("reports");
            // INVARIANT (#339, Rule #1): Exported local bundles never include screenshots.
            match telemetry::export_report_bundle_pure(
                &snap, &data_dir, &channel, kind, &summary, &notes, true, true, None, &dest_dir,
            ) {
                Ok(res) => {
                    os.set_report_open(false);
                    os.set_report_attach(false);
                    armed_at.set(None);
                    AppCore::clear_diagnostic_capture();
                    nav_dirty.set(true);
                    let msg = format!("Saved bundle to {}.", res.path);
                    set_overlay_status(&ui, &status_until, StatusTone::Ok, &msg);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Ok,
                        message: msg,
                    });
                }
                Err(e) => {
                    let msg = format!("Save failed: {e}");
                    os.set_report_preview(SharedString::from(msg.as_str()));
                    set_overlay_status(&ui, &status_until, StatusTone::Fault, &msg);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Fault,
                        message: msg,
                    });
                }
            }
        });
    }

    {
        let core = Arc::clone(&core);
        let on_event = Arc::clone(&on_event);
        let nav_dirty = Rc::clone(&nav_dirty);
        let armed_at = Rc::clone(&report_attach_armed_at);
        let status_until = Rc::clone(&status_until);
        let ui_weak = ui_weak.clone();
        state.on_report_github(move || {
            let Some(ui) = ui_weak.upgrade() else {
                return;
            };
            let os = ui.global::<OverlayState>();
            let notes = os.get_report_text().to_string();
            let kind = infer_report_kind(&notes);
            let summary = if notes.trim().is_empty() {
                format!("In-game report ({title_name})")
            } else {
                notes
                    .lines()
                    .next()
                    .unwrap_or("In-game report")
                    .chars()
                    .take(80)
                    .collect()
            };
            let snap = core.snapshot_for_telemetry();
            let data_dir = core.data_dir();
            let channel = snap.cfg.update_channel.clone();
            // INVARIANT (#339, Rule #1): Public GitHub issue drafts never include screenshots.
            match telemetry::build_report_draft(
                &snap,
                &data_dir,
                &channel,
                Some(kind),
                Some(&summary),
                Some(&notes),
                true,
                true,
                None,
            ) {
                Ok(draft) => {
                    if let Err(e) = desktop::open_external_url(&draft.github_issue_url) {
                        let msg = format!("Could not open browser: {e}");
                        os.set_report_preview(SharedString::from(format!(
                            "{msg}\n\n{}",
                            draft.github_issue_url
                        )));
                        set_overlay_status(&ui, &status_until, StatusTone::Fault, &msg);
                    } else {
                        os.set_report_open(false);
                        os.set_report_attach(false);
                        armed_at.set(None);
                        AppCore::clear_diagnostic_capture();
                        nav_dirty.set(true);
                        let msg = "Opened pre-filled GitHub issue draft.".to_owned();
                        set_overlay_status(&ui, &status_until, StatusTone::Ok, &msg);
                        on_event(SessionEvent::Notice {
                            tone: StatusTone::Ok,
                            message: msg,
                        });
                    }
                }
                Err(e) => {
                    let msg = format!("Draft failed: {e}");
                    os.set_report_preview(SharedString::from(msg.as_str()));
                    set_overlay_status(&ui, &status_until, StatusTone::Fault, &msg);
                }
            }
        });
    }
}

fn map_shm_nav(code: u32) -> Option<NavInput> {
    match code {
        shm_nav::UP => Some(NavInput::Up),
        shm_nav::DOWN => Some(NavInput::Down),
        shm_nav::LEFT => Some(NavInput::Left),
        shm_nav::RIGHT => Some(NavInput::Right),
        shm_nav::CONFIRM => Some(NavInput::Confirm),
        shm_nav::BACK => Some(NavInput::Back),
        shm_nav::PREV_TAB => Some(NavInput::PrevTab),
        shm_nav::NEXT_TAB => Some(NavInput::NextTab),
        shm_nav::CONFIRM_RELEASE => Some(NavInput::ReleaseHold),
        _ => None,
    }
}

struct SnapshotFrame {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    game_dim: f32,
    ui_nits: f32,
    pixels: Vec<u32>,
}

/// Renders one deterministic Quick Menu snapshot directly into `shm` on a worker thread.
///
/// Used by live overlay smoke tests (`VKB_OVERLAY_SHM`) to pre-populate the composited frame
/// with the menu open (#339).
#[cfg_attr(not(test), allow(dead_code))] // Consumed by live smoke-gate tooling & integration tests.
pub fn render_snapshot_to_shm(
    core: &Arc<AppCore>,
    title_name: &str,
    shm: &OverlayShm,
) -> Result<(), String> {
    let core = Arc::clone(core);
    let title_name = title_name.to_owned();
    let (host_w, host_h, hdr) = shm.host_state();
    let (w, h) = if host_w > 0 && host_h > 0 {
        clamp_host_dimensions(host_w, host_h)
    } else {
        (1920, 1080)
    };
    let handle = std::thread::Builder::new()
        .name("overlay-snapshot".to_owned())
        .spawn(move || -> Result<SnapshotFrame, String> {
            install_headless_platform();
            let mut renderer = OverlayRenderer::new(w, h).map_err(|e| e.to_string())?;
            renderer.set_hdr(hdr);
            let title_text = if title_name.trim().is_empty() {
                "Quick Menu".to_owned()
            } else {
                format!("Quick Menu · {title_name}")
            };
            renderer
                .ui()
                .global::<OverlayState>()
                .set_title(SharedString::from(title_text));
            refresh_overlay_models(renderer.ui(), &core, &title_name);
            renderer.binding().invalidate();
            let mut latest: Option<SnapshotFrame> = None;
            for _ in 0..40 {
                let _ = renderer.tick(Duration::from_millis(16));
                if let Some(f) = renderer.render_if_dirty() {
                    latest = Some(SnapshotFrame {
                        x: f.x.max(0) as u32,
                        y: f.y.max(0) as u32,
                        w: f.w,
                        h: f.h,
                        game_dim: f.game_dim,
                        ui_nits: f.ui_nits,
                        pixels: f.pixels.to_vec(),
                    });
                }
                if latest.is_some() && !renderer.has_active_animations() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(8));
            }
            latest.ok_or_else(|| "OverlayRenderer did not emit a frame".to_owned())
        })
        .map_err(|e| format!("Failed spawning snapshot thread: {e}"))?;
    let snap = handle
        .join()
        .map_err(|_| "Overlay snapshot thread panicked".to_owned())??;
    if !shm.write_frame(
        snap.x,
        snap.y,
        snap.w,
        snap.h,
        snap.game_dim,
        snap.ui_nits,
        &snap.pixels,
    ) {
        return Err("OverlayShm rejected rendered frame dimensions".to_owned());
    }
    shm.touch_heartbeat();
    shm.set_open(true);
    Ok(())
}

/// Spawns the per-session offscreen Slint Quick Menu compositor worker attached to `shm` (#339).
#[cfg_attr(not(test), allow(dead_code))]
pub fn spawn_overlay_worker(
    core: Arc<AppCore>,
    title_name: String,
    shm: OverlayShm,
    stop: Arc<AtomicBool>,
    on_event: EventSink,
) -> std::thread::JoinHandle<()> {
    let (handle, _ready) = spawn_overlay_worker_checked(core, title_name, shm, stop, on_event);
    handle
}

/// Spawns the overlay worker and returns a oneshot readiness channel that resolves to `Ok(())`
/// only after `OverlayRenderer::new` succeeds, performs its first render, and pulses the SHM
/// heartbeat, or `Err(reason)` if startup fails (#396).
pub fn spawn_overlay_worker_checked(
    core: Arc<AppCore>,
    title_name: String,
    shm: OverlayShm,
    stop: Arc<AtomicBool>,
    on_event: EventSink,
) -> (std::thread::JoinHandle<()>, mpsc::Receiver<Result<(), String>>) {
    let (ready_tx, ready_rx) = mpsc::channel();
    let handle = std::thread::Builder::new()
        .name("boxon-overlay".to_owned())
        .spawn(move || {
            run_overlay_worker(core, title_name, Arc::new(shm), stop, on_event, ready_tx)
        })
        .expect("spawn boxon-overlay thread");
    (handle, ready_rx)
}

fn run_overlay_worker(
    core: Arc<AppCore>,
    title_name: String,
    shm: Arc<OverlayShm>,
    stop: Arc<AtomicBool>,
    on_event: EventSink,
    ready_tx: mpsc::Sender<Result<(), String>>,
) {
    install_headless_platform();

    let (init_w, init_h, init_hdr) = shm.host_state();
    let (mut cur_w, mut cur_h) = if init_w > 0 && init_h > 0 {
        clamp_host_dimensions(init_w, init_h)
    } else {
        (1920, 1080)
    };
    let mut cur_hdr = init_hdr;

    let mut renderer = match OverlayRenderer::new(cur_w, cur_h) {
        Ok(r) => r,
        Err(e) => {
            let _ = ready_tx.send(Err(format!("Quick Menu renderer failed to start: {e}")));
            return;
        }
    };
    renderer.set_hdr(cur_hdr);
    let title_text = if title_name.trim().is_empty() {
        "Quick Menu".to_owned()
    } else {
        format!("Quick Menu · {title_name}")
    };
    renderer
        .ui()
        .global::<OverlayState>()
        .set_title(SharedString::from(title_text));
    refresh_overlay_models(renderer.ui(), &core, &title_name);

    let nav_dirty = Rc::new(Cell::new(true));
    let report_attach_armed_at: Rc<Cell<Option<SystemTime>>> = Rc::new(Cell::new(None));
    let status_until: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
    let quit_requested_at: Rc<Cell<Option<Instant>>> = Rc::new(Cell::new(None));
    let report_sending = Rc::new(Cell::new(false));
    let (report_tx, report_rx) = mpsc::channel::<OverlayReportOutcome>();
    wire_overlay_callbacks(
        renderer.ui(),
        Arc::clone(&core),
        title_name.clone(),
        Arc::clone(&shm),
        Arc::clone(&on_event),
        Rc::clone(&nav_dirty),
        Rc::clone(&report_attach_armed_at),
        Rc::clone(&status_until),
        Rc::clone(&quit_requested_at),
        Rc::clone(&report_sending),
        report_tx,
    );
    renderer.binding().invalidate();

    // INVARIANT (#396): Verify the renderer can produce a frame and pulse the SHM heartbeat
    // before signaling readiness so `backend.rs` never attaches `VKB_OVERLAY_SHM` to a broken
    // worker.
    let _ = renderer.tick(Duration::from_millis(16));
    let _ = renderer.render_if_dirty();
    shm.touch_heartbeat();
    let _ = ready_tx.send(Ok(()));

    let mut last_tick = Instant::now();
    let mut last_open = shm.is_open();
    let mut published_epoch: Option<u32> = None;
    let mut last_report_open = false;
    let mut last_shot_check = Instant::now();
    let mut last_shot_ready = false;

    while !stop.load(Ordering::Acquire) {
        shm.touch_heartbeat();
        check_stalled_quit_fallback(
            &quit_requested_at,
            Instant::now(),
            OVERLAY_QUIT_FALLBACK_TIMEOUT,
            &core.launch_ctrl,
        );
        let (hw, hh, hdr) = shm.host_state();
        if hw > 0 && hh > 0 {
            let (cw, ch) = clamp_host_dimensions(hw, hh);
            if cw != cur_w || ch != cur_h {
                cur_w = cw;
                cur_h = ch;
                renderer.resize(cur_w, cur_h);
                nav_dirty.set(true);
            }
        }
        if hdr != cur_hdr {
            cur_hdr = hdr;
            renderer.set_hdr(cur_hdr);
            refresh_overlay_models(renderer.ui(), &core, &title_name);
            nav_dirty.set(true);
        }

        let mut toggled = false;
        let mut toggle_origin_keyboard: Option<bool> = None;
        for code in shm.drain_nav() {
            let from_keyboard = shm_nav::is_keyboard_origin(code);
            let base = shm_nav::strip_origin(code);
            if base == shm_nav::TOGGLE {
                toggled = true;
                toggle_origin_keyboard = Some(from_keyboard);
                continue;
            }
            if let Some(input) = map_shm_nav(base) {
                // INVARIANT (#515): Route keyboard-origin SHM nav events through
                // `handle_keyboard_input` and gamepad-origin events through `handle_input` so
                // Quick Menu hints switch live between keycaps and controller glyphs.
                if from_keyboard {
                    let _ = renderer.handle_keyboard_input(input);
                } else {
                    let _ = renderer.handle_input(input);
                }
            }
        }

        let is_open = shm.is_open();
        if toggled || (is_open && !last_open) {
            // INVARIANT (#339, #379): vkback already toggled shm open state in config_overlay::toggle;
            // never flip shm.set_open here. Reset report sub-sheet & attach state on open/toggle.
            let os = renderer.ui().global::<OverlayState>();
            os.set_report_open(false);
            os.set_report_attach(false);
            report_attach_armed_at.set(None);
            last_shot_ready = false;
            AppCore::clear_diagnostic_capture();
            refresh_overlay_models(renderer.ui(), &core, &title_name);
            if let Some(kb) = toggle_origin_keyboard {
                renderer.set_input_origin_keyboard(kb);
            }
            nav_dirty.set(true);
        }
        last_open = is_open;

        if nav_dirty.replace(false) {
            // INVARIANT (#538): Invalidate `NavBinding` BEFORE `renderer.tick(dt)` so model
            // refreshes (e.g. `TOGGLE` / `resize` / `hdr`) rebuild the focus graph on the same
            // iteration before publishing a frame or accepting subsequent SHM nav inputs.
            renderer.binding().invalidate();
        }

        let now = Instant::now();
        let dt = now.saturating_duration_since(last_tick);
        last_tick = now;
        let _ = renderer.tick(dt);

        while let Ok(outcome) = report_rx.try_recv() {
            report_sending.set(false);
            let os = renderer.ui().global::<OverlayState>();
            match outcome.result {
                Ok(report_id) => {
                    os.set_report_open(false);
                    os.set_report_attach(false);
                    report_attach_armed_at.set(None);
                    AppCore::clear_diagnostic_capture();
                    nav_dirty.set(true);
                    let suffix = if outcome.attach_requested && !outcome.screenshot_attached {
                        " (no fresh screenshot was captured)"
                    } else {
                        ""
                    };
                    let msg = format!("Sent problem report {report_id}{suffix}.");
                    set_overlay_status(renderer.ui(), &status_until, StatusTone::Ok, &msg);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Ok,
                        message: msg,
                    });
                }
                Err(e) => {
                    let msg = format!("Report send failed: {e}");
                    os.set_report_preview(SharedString::from(format!("Send failed: {e}")));
                    set_overlay_status(renderer.ui(), &status_until, StatusTone::Fault, &msg);
                    on_event(SessionEvent::Notice {
                        tone: StatusTone::Fault,
                        message: msg,
                    });
                }
            }
        }
        if let Some(until) = status_until.get()
            && now >= until
        {
            status_until.set(None);
            let os = renderer.ui().global::<OverlayState>();
            os.set_status(SharedString::default());
            os.set_status_tone(StatusTone::None);
        }

        let cur_report_open = renderer.ui().global::<OverlayState>().get_report_open();
        if cur_report_open != last_report_open {
            if !cur_report_open {
                report_attach_armed_at.set(None);
                last_shot_ready = false;
                renderer.ui().global::<OverlayState>().set_report_attach(false);
                AppCore::clear_diagnostic_capture();
            }
            last_report_open = cur_report_open;
            nav_dirty.set(true);
        }
        if cur_report_open
            && let Some(ts) = report_attach_armed_at.get()
            && !last_shot_ready
            && now.saturating_duration_since(last_shot_check) >= Duration::from_millis(250)
        {
            last_shot_check = now;
            if newest_screenshot_in_dir_since(&live_log_dir(), ts).is_some() {
                last_shot_ready = true;
                refresh_overlay_report_preview(renderer.ui(), &core, &title_name, Some(ts));
            }
        } else if report_attach_armed_at.get().is_none() {
            last_shot_ready = false;
        }
        if nav_dirty.replace(false) {
            renderer.binding().invalidate();
        }

        if is_open {
            let open_epoch = shm.open_epoch();
            // INVARIANT (#514): Guarantee every open/reopen `open_epoch` publishes at least one
            // non-empty SHM frame even when host resolution/HDR match startup defaults (1920x1080
            // SDR) and Slint's software window is clean.
            let frame = if published_epoch != Some(open_epoch) {
                Some(renderer.force_redraw())
            } else {
                renderer.render_if_dirty()
            };
            if let Some(frame) = frame
                && shm.write_frame_for_epoch(
                    frame.x.max(0) as u32,
                    frame.y.max(0) as u32,
                    frame.w,
                    frame.h,
                    frame.game_dim,
                    frame.ui_nits,
                    frame.pixels,
                    open_epoch,
                )
            {
                published_epoch = Some(open_epoch);
            }
        } else {
            published_epoch = None;
        }

        std::thread::sleep(Duration::from_millis(if is_open { 8 } else { 16 }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_worker_writes_dirty_frames_and_handles_nav_and_hold_quit() {
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let shm_path = dir.path().join("test-overlay.shm");
        let shm = OverlayShm::create(&shm_path).unwrap();
        shm.publish_host_state(1280, 720, false);
        shm.set_open(true);
        shm.push_nav(shm_nav::TOGGLE);

        let worker_shm = OverlayShm::open(&shm_path).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let sink: EventSink = Arc::new(|_| {});
        let handle = spawn_overlay_worker(
            Arc::clone(&core),
            "Test Title".to_owned(),
            worker_shm,
            Arc::clone(&stop),
            sink,
        );

        let mut pixels = Vec::new();
        let mut got_frame = None;
        for _ in 0..100 {
            if let Some(meta) = shm.read_frame_into(&mut pixels) {
                got_frame = Some(meta);
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let meta = got_frame.expect("worker writes first rendered Quick Menu frame");
        assert!(meta.w > 0 && meta.h > 0);
        assert!(pixels.iter().any(|&px| px != 0), "rendered overlay pixels must be non-empty");

        // Helper: push one nav event and wait for the overlay worker to publish a new frame so
        // rapid pushes never overflow the SHM nav ring under parallel test CPU contention (#538).
        let mut push_and_wait_frame = |code: u32, last_seq: &mut u32| {
            assert!(shm.push_nav(code));
            for _ in 0..120 {
                if let Some(m) = shm.read_frame_into(&mut pixels)
                    && m.seq > *last_seq
                {
                    *last_seq = m.seq;
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            // Allow at least one extra worker loop (~8ms) so scroll resettle completes before the
            // next directional move under parallel test CPU contention (#538).
            std::thread::sleep(Duration::from_millis(25));
        };
        let mut last_seq = meta.seq;

        // Navigate down past the 11 setting rows + Report + Resume, then right to Hold-to-Quit.
        for _ in 0..13 {
            push_and_wait_frame(shm_nav::DOWN, &mut last_seq);
        }
        push_and_wait_frame(shm_nav::RIGHT, &mut last_seq);

        // Short press (< 600ms) followed by CONFIRM_RELEASE must cancel the hold without quitting.
        assert!(shm.push_nav(shm_nav::CONFIRM));
        std::thread::sleep(Duration::from_millis(160));
        assert!(shm.push_nav(shm_nav::CONFIRM_RELEASE));
        std::thread::sleep(Duration::from_millis(520));
        assert!(
            !shm.take_quit_requested(),
            "releasing Confirm before 600ms must cancel Quit to Boxon hold"
        );

        // Full hold (> 600ms) must trigger quit_requested.
        assert!(shm.push_nav(shm_nav::CONFIRM));
        let mut quit_fired = false;
        for _ in 0..100 {
            if shm.take_quit_requested() {
                quit_fired = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        assert!(quit_fired, "holding Confirm for >600ms on Quit must trigger request_quit()");

        stop.store(true, Ordering::Release);
        handle.join().unwrap();
    }

    #[test]
    fn overlay_worker_open_close_reopen_at_default_1080p_always_publishes_frame_514() {
        use boxon_formats::overlay_shm::OverlayRead;

        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let shm_path = dir.path().join("test-overlay-1080p.shm");
        let shm = OverlayShm::create(&shm_path).unwrap();
        // Match exact startup defaults (1920x1080 SDR) so no resize/HDR dirtying occurs.
        shm.publish_host_state(1920, 1080, false);

        let worker_shm = OverlayShm::open(&shm_path).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let sink: EventSink = Arc::new(|_| {});
        let handle = spawn_overlay_worker(
            Arc::clone(&core),
            "Test Title".to_owned(),
            worker_shm,
            Arc::clone(&stop),
            sink,
        );

        let wait_updated = |shm: &OverlayShm, last_seq: u32| -> (u32, Vec<u32>) {
            let mut pixels = Vec::new();
            for _ in 0..100 {
                if let OverlayRead::Updated(meta) = shm.read_frame_if_changed(last_seq, &mut pixels)
                {
                    assert!(meta.w > 0 && meta.h > 0);
                    assert!(
                        pixels.iter().any(|&px| px != 0),
                        "published overlay pixels must be non-empty"
                    );
                    return (meta.seq, pixels);
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            panic!(
                "timed out waiting for OverlayRead::Updated at open_epoch={}",
                shm.open_epoch()
            );
        };

        // Open #1 (open_epoch = 0) after worker startup discarded its readiness frame.
        shm.set_open(true);
        shm.push_nav(shm_nav::TOGGLE);
        let (seq0, _) = wait_updated(&shm, 0);
        assert_eq!(shm.open_epoch(), 0);
        assert!(seq0 > 0);

        // Close -> bumps open_epoch to 1.
        shm.set_open(false);
        shm.push_nav(shm_nav::TOGGLE);
        assert_eq!(shm.open_epoch(), 1);
        std::thread::sleep(Duration::from_millis(40));

        // Reopen (open_epoch = 1) at unchanged 1920x1080 SDR must publish a fresh frame.
        shm.set_open(true);
        shm.push_nav(shm_nav::TOGGLE);
        let (seq1, _) = wait_updated(&shm, 0);
        assert_eq!(shm.open_epoch(), 1);
        assert!(seq1 > seq0);

        stop.store(true, Ordering::Release);
        handle.join().unwrap();
    }

    #[test]
    fn stale_png_older_than_arm_time_is_never_attached_379() {
        let dir = tempfile::tempdir().unwrap();
        let make_png = |payload: &[u8]| {
            let mut buf = Vec::new();
            buf.extend_from_slice(PNG_MAGIC);
            buf.extend_from_slice(payload);
            buf.extend_from_slice(PNG_IEND_TRAILER);
            buf
        };

        // 1. Existing stale PNG written before arm_time must never be attached.
        let stale_path = dir.path().join("shot-stale.png");
        let stale_bytes = make_png(b"stale-frame");
        std::fs::write(&stale_path, &stale_bytes).unwrap();
        let stale_mtime = std::fs::metadata(&stale_path).unwrap().modified().unwrap();
        let armed_after_stale = stale_mtime + Duration::from_secs(2);
        assert_eq!(
            newest_screenshot_in_dir_since(dir.path(), armed_after_stale),
            None,
            "PNG older than arm time must never be returned"
        );
        let armed_banner =
            report_screenshot_preview_banner(true, Some(armed_after_stale), dir.path());
        assert!(
            armed_banner.contains("armed (waiting"),
            "preview must say armed/waiting when only stale PNG exists, got: {armed_banner}"
        );

        // 2. Incomplete PNG (still being written, missing IEND) is rejected even if fresh.
        let armed_now = SystemTime::now() - Duration::from_secs(2);
        let partial_path = dir.path().join("shot-partial.png");
        let mut partial_bytes = PNG_MAGIC.to_vec();
        partial_bytes.extend_from_slice(b"half-written-frame");
        std::fs::write(&partial_path, &partial_bytes).unwrap();
        // Remove stale so only partial is >= armed_now.
        std::fs::remove_file(&stale_path).unwrap();
        assert_eq!(
            newest_screenshot_in_dir_since(dir.path(), armed_now),
            None,
            "truncated PNG without IEND trailer must not be attached"
        );

        // 3. Fresh complete PNG written after arm_time is accepted and preview matches.
        let fresh_bytes = make_png(b"fresh-frame");
        let fresh_path = dir.path().join("shot-fresh.png");
        std::fs::write(&fresh_path, &fresh_bytes).unwrap();
        assert_eq!(
            newest_screenshot_in_dir_since(dir.path(), armed_now).as_deref(),
            Some(fresh_bytes.as_slice())
        );
        let ready_banner = report_screenshot_preview_banner(true, Some(armed_now), dir.path());
        assert!(
            ready_banner.starts_with("Private screenshot attached"),
            "preview must say attached once a fresh PNG is present, got: {ready_banner}"
        );
        assert_eq!(
            report_screenshot_preview_banner(false, Some(armed_now), dir.path()),
            "No screenshot attached.\n\n"
        );

        // 4. wait_for_screenshot_in_dir picks up an async capture and times out cleanly when absent.
        let async_dir = tempfile::tempdir().unwrap();
        let async_armed = SystemTime::now() - Duration::from_millis(50);
        assert_eq!(
            wait_for_screenshot_in_dir(
                async_dir.path(),
                async_armed,
                Duration::from_millis(40),
                Duration::from_millis(10),
            ),
            None,
            "wait must time out cleanly when no screenshot arrives"
        );
        let target_path = async_dir.path().join("shot-async.png");
        let expected = make_png(b"async-frame");
        let expected_clone = expected.clone();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(35));
            std::fs::write(&target_path, &expected_clone).unwrap();
        });
        let got = wait_for_screenshot_in_dir(
            async_dir.path(),
            async_armed,
            Duration::from_millis(500),
            Duration::from_millis(10),
        );
        writer.join().unwrap();
        assert_eq!(got.as_deref(), Some(expected.as_slice()));

        // 5. clear_diagnostic_capture_in_dir removes leftover shot.req and shot.trace.
        let req = dir.path().join("shot.req");
        let trace = dir.path().join("shot.trace");
        std::fs::write(&req, b"\n").unwrap();
        std::fs::write(&trace, b"\n").unwrap();
        AppCore::clear_diagnostic_capture_in_dir(dir.path());
        assert!(!req.exists(), "shot.req must be removed");
        assert!(!trace.exists(), "shot.trace must be removed");
    }

    #[test]
    fn overlay_backup_failure_shows_fault_inside_overlay_381() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        // Point data_dir at a file (not a directory) so `backup_all_dated` deterministically fails.
        let blocking_file = dir.path().join("not-a-dir");
        std::fs::write(&blocking_file, b"x").unwrap();
        let mut cfg = core.config();
        cfg.data_dir = blocking_file.display().to_string();
        core.save_and_sync_overlay(cfg).unwrap();

        let renderer = OverlayRenderer::new(1280, 720).unwrap();
        let status_until = Cell::new(None);
        let events = Arc::new(std::sync::Mutex::new(Vec::<(StatusTone, String)>::new()));
        let events_cb = Arc::clone(&events);
        let sink: EventSink = Arc::new(move |ev| {
            if let SessionEvent::Notice { tone, message } = ev {
                events_cb.lock().unwrap().push((tone, message));
            }
        });

        let handled = handle_overlay_save_action(
            renderer.ui(),
            &core,
            "Test Title",
            &sink,
            &status_until,
            "overlay.save.slot:slot0.primary",
        );
        assert!(handled);
        let os = renderer.ui().global::<OverlayState>();
        assert_eq!(os.get_status_tone(), StatusTone::Fault);
        assert!(
            os.get_status().as_str().contains("Save backup failed"),
            "overlay status must surface backup fault, got: {}",
            os.get_status()
        );
        assert!(status_until.get().is_some());
        let recorded = events.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, StatusTone::Fault);
    }

    #[test]
    fn overlay_report_send_to_unreachable_endpoint_stays_responsive_and_tears_down_fast_381() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        // Accept connections and stall without responding to simulate a hanging endpoint.
        let _blackhole = std::thread::spawn(move || {
            if let Ok((_stream, _)) = listener.accept() {
                std::thread::sleep(Duration::from_secs(5));
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.telemetry_endpoint = format!("https://127.0.0.1:{port}/report");
        core.save_and_sync_overlay(cfg).unwrap();

        let shm_path = dir.path().join("test-overlay-381.shm");
        let shm = OverlayShm::create(&shm_path).unwrap();
        shm.publish_host_state(1280, 720, false);
        shm.set_open(true);
        shm.push_nav(shm_nav::TOGGLE);

        let worker_shm = OverlayShm::open(&shm_path).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let sink: EventSink = Arc::new(|_| {});
        let handle = spawn_overlay_worker(
            Arc::clone(&core),
            "Test Title".to_owned(),
            worker_shm,
            Arc::clone(&stop),
            sink,
        );

        let mut pixels = Vec::new();
        let mut got_frame = false;
        for _ in 0..100 {
            if shm.read_frame_into(&mut pixels).is_some() {
                got_frame = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(got_frame, "overlay must render initial frame");

        // Navigate down past 5 settings to "Report a problem", open it, then trigger Send.
        for _ in 0..5 {
            assert!(shm.push_nav(shm_nav::DOWN));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(shm.push_nav(shm_nav::CONFIRM));
        std::thread::sleep(Duration::from_millis(80));
        // Move to Send button and activate it while the endpoint stalls.
        for _ in 0..6 {
            assert!(shm.push_nav(shm_nav::DOWN));
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(shm.push_nav(shm_nav::CONFIRM));
        std::thread::sleep(Duration::from_millis(50));

        // Quick Menu must remain responsive (accept Back nav) and tear down immediately on stop.
        assert!(shm.push_nav(shm_nav::BACK));
        std::thread::sleep(Duration::from_millis(30));

        let t0 = Instant::now();
        stop.store(true, Ordering::Release);
        handle.join().unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "overlay teardown must not block on in-flight report HTTP (took {:?})",
            t0.elapsed()
        );
    }

    #[test]
    fn overlay_setting_step_bumps_config_epoch_and_updates_overlay_conf_393() {
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.fps_title_native = true;
        cfg.fps_limit = 60;
        core.save_and_sync_overlay(cfg).unwrap();

        let shm_path = dir.path().join("test-overlay-393.shm");
        let shm = OverlayShm::create(&shm_path).unwrap();
        shm.publish_host_state(1280, 720, false);
        shm.set_open(true);
        shm.push_nav(shm_nav::TOGGLE);

        let worker_shm = OverlayShm::open(&shm_path).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let sink: EventSink = Arc::new(|_| {});
        let handle = spawn_overlay_worker(
            Arc::clone(&core),
            "Test Title".to_owned(),
            worker_shm,
            Arc::clone(&stop),
            sink,
        );

        let mut pixels = Vec::new();
        let mut last_seq = None;
        for _ in 0..100 {
            if let Some(meta) = shm.read_frame_into(&mut pixels) {
                last_seq = Some(meta.seq);
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let initial_seq = last_seq.expect("overlay must render initial frame");
        assert_eq!(shm.config_epoch(), 0);

        // Move down from Preset to Frame rate limit and wait for the worker to render the
        // focus move before stepping right (avoids a fixed-sleep race under parallel test load).
        assert!(shm.push_nav(shm_nav::DOWN));
        let mut focus_moved = false;
        for _ in 0..100 {
            if matches!(
                shm.read_frame_if_changed(initial_seq, &mut pixels),
                boxon_formats::overlay_shm::OverlayRead::Updated(_)
            ) {
                focus_moved = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(focus_moved, "overlay must process DOWN and publish a new frame before RIGHT");
        assert!(shm.push_nav(shm_nav::RIGHT));

        let mut bumped = false;
        for _ in 0..100 {
            if shm.config_epoch() >= 1 {
                bumped = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        stop.store(true, Ordering::Release);
        handle.join().unwrap();

        assert!(bumped, "stepping Frame rate limit must bump SHM config_epoch");
        let conf = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            conf.contains("fps_limit = 30"),
            "expected updated fps_limit = 30 in overlay.conf, got:\n{conf}"
        );
    }

    #[test]
    fn stalled_quit_fallback_triggers_launch_stop_after_grace_timeout_397() {
        let ctrl = crate::runner::LaunchController::default();
        let armed = Cell::new(None);
        let t0 = Instant::now();
        let grace = Duration::from_secs(4);

        // Not armed -> never stops.
        assert!(!check_stalled_quit_fallback(&armed, t0, grace, &ctrl));
        assert!(!ctrl.is_stop_requested());

        // Armed, before grace timeout -> waits for title's clean suspend path.
        armed.set(Some(t0));
        assert!(!check_stalled_quit_fallback(
            &armed,
            t0 + Duration::from_secs(3),
            grace,
            &ctrl
        ));
        assert!(!ctrl.is_stop_requested());

        // Past grace timeout (e.g., presents stalled) -> escalates to ProcessSupervisor stop.
        assert!(check_stalled_quit_fallback(
            &armed,
            t0 + Duration::from_secs(4),
            grace,
            &ctrl
        ));
        assert!(ctrl.is_stop_requested());
        assert!(armed.get().is_none(), "fallback fires once and disarms");
    }

    #[test]
    fn overlay_controls_gate_governor_by_profile_and_sdr_brightness_211_398() {
        let dir = tempfile::tempdir().unwrap();
        let core = AppCore::new_with_dirs(dir.path().to_path_buf(), true);

        // Locked Series X profile keeps dynamic governor disabled (#211, #433, Rule 8).
        let mut locked_cfg = core.config();
        assert!(locked_cfg.apply_locked_profile("series-x"));
        core.save_and_sync_overlay(locked_cfg).unwrap();
        let (sdr_items, _, _) = build_overlay_items(&core, false);
        let gov = sdr_items
            .iter()
            .find(|i| i.id.as_str() == "overlay.dynamic-governor")
            .expect("governor row");
        assert!(
            gov.disabled,
            "locked console profile must disable overlay dynamic governor (#211)"
        );
        assert_eq!(gov.disabled_reason.as_str(), "Custom profile only");

        let bright_sdr = sdr_items
            .iter()
            .find(|i| i.id.as_str() == "overlay.menu-brightness")
            .expect("brightness row in SDR");
        assert!(bright_sdr.disabled, "menu brightness must be disabled in SDR (#398)");
        assert_eq!(bright_sdr.disabled_reason.as_str(), "HDR only");

        // Custom profile (even with console_profile == "series-s") enables overlay dynamic
        // governor (#211, #433).
        let mut custom_cfg = core.config();
        assert!(custom_cfg.apply_locked_profile("series-s"));
        custom_cfg.render_scale = 0.75;
        custom_cfg.dynamic_profile = "45".to_owned();
        assert!(custom_cfg.locked_profile().is_none());
        core.save_and_sync_overlay(custom_cfg).unwrap();
        let (custom_items, _, _) = build_overlay_items(&core, true);
        let gov_custom = custom_items
            .iter()
            .find(|i| i.id.as_str() == "overlay.dynamic-governor")
            .expect("governor row in custom");
        assert!(!gov_custom.disabled, "custom profile must enable overlay dynamic governor (#211, #433)");
        assert_eq!(gov_custom.index, 2);

        // PortWatch locks dynamic governor off even when console_profile is custom (#211, Rule 8).
        let mut pw_cfg = core.config();
        pw_cfg.launch_mode = "portwatch_rt_on".to_owned();
        core.save_and_sync_overlay(pw_cfg).unwrap();
        let (pw_items, _, _) = build_overlay_items(&core, true);
        let gov_pw = pw_items
            .iter()
            .find(|i| i.id.as_str() == "overlay.dynamic-governor")
            .expect("governor row in PortWatch");
        assert!(gov_pw.disabled, "PortWatch must lock overlay dynamic governor off (#211)");
        assert_eq!(gov_pw.disabled_reason.as_str(), "Locked off in PortWatch");
        assert_eq!(gov_pw.index, 0);

        let bright_hdr = pw_items
            .iter()
            .find(|i| i.id.as_str() == "overlay.menu-brightness")
            .expect("brightness row in HDR");
        assert!(!bright_hdr.disabled, "menu brightness must be enabled in HDR (#398)");
    }

    #[test]
    fn overlay_saves_filter_to_running_title_and_backup_only_selected_card_401() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.data_dir = data_dir.display().to_string();
        core.save_and_sync_overlay(cfg).unwrap();

        // Populate two different titles' save containers in the shared save root.
        boxon_hle::modules::xgamesave::import_container_blob(
            &data_dir,
            "alpha_slot0",
            "Alpha Rally - Slot 1",
            "save.dat",
            b"alpha-bytes",
        )
        .unwrap();
        boxon_hle::modules::xgamesave::import_container_blob(
            &data_dir,
            "beta_slot0",
            "Beta Racer - Slot 1",
            "save.dat",
            b"beta-bytes",
        )
        .unwrap();

        let alpha_saves = build_overlay_saves(&core, "Alpha Rally");
        assert_eq!(alpha_saves.len(), 1, "only running title's saves should appear");
        assert_eq!(alpha_saves[0].id.as_str(), "slot:alpha_slot0");

        // Triggering per-card "Back up" on alpha_slot0 must back up ONLY alpha_slot0 (slot_count == 1).
        let renderer = OverlayRenderer::new(1280, 720).unwrap();
        let status_until = Cell::new(None);
        let sink: EventSink = Arc::new(|_| {});
        assert!(handle_overlay_save_action(
            renderer.ui(),
            &core,
            "Alpha Rally",
            &sink,
            &status_until,
            "overlay.save.slot:alpha_slot0.primary",
        ));

        let backups = saves::list_backups(&data_dir.join("backups")).unwrap();
        assert_eq!(backups.len(), 1);
        assert_eq!(
            backups[0].slot_count, 1,
            "per-card Back up must snapshot only the chosen container, not every save"
        );
    }

    #[test]
    fn overlay_dynamic_governor_steps_in_custom_mode_and_bumps_config_epoch_211() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let shm_path = dir.path().join("overlay.shm");
        let shm = OverlayShm::create(&shm_path).unwrap();
        let renderer = OverlayRenderer::new(1280, 720).unwrap();
        let status_until = Cell::new(None);
        let sink: EventSink = Arc::new(|_| {});

        // Locked Series X profile must reject live overlay steps (#211, #433, Rule 8).
        let mut locked_cfg = core.config();
        assert!(locked_cfg.apply_locked_profile("series-x"));
        core.save_and_sync_overlay(locked_cfg).unwrap();
        let epoch0 = shm.config_epoch();
        step_overlay_setting(
            renderer.ui(),
            &core,
            "Title",
            &shm,
            &sink,
            &status_until,
            "overlay.dynamic-governor",
            1,
        );
        assert_eq!(core.config().dynamic_profile, "off");
        assert_eq!(shm.config_epoch(), epoch0);

        // Switching to Custom (while keeping base console_profile = "series-s") enables live
        // stepping, writes overlay.conf, and bumps config_epoch (#211, #433).
        let mut cfg = core.config();
        assert!(cfg.apply_locked_profile("series-s"));
        cfg.render_scale = 0.75;
        core.save_and_sync_overlay(cfg).unwrap();

        step_overlay_setting(
            renderer.ui(),
            &core,
            "Title",
            &shm,
            &sink,
            &status_until,
            "overlay.dynamic-governor",
            1,
        );
        assert_eq!(core.config().console_profile, "series-s");
        assert_eq!(core.config().dynamic_profile, "30");
        assert_eq!(shm.config_epoch(), epoch0 + 1);
        let ov_text = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(ov_text.contains("console_profile = series-s\n"));
        assert!(ov_text.contains("profile_mode = custom\n"));
        assert!(ov_text.contains("dynamic_profile = on\n"));
        assert!(ov_text.contains("dynamic_target_fps = 30\n"));
    }

    #[test]
    fn quick_menu_step_preserves_portwatch_overlay_locks_443() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        cfg.hdr_mode = "hdr10".to_owned();
        cfg.dynamic_profile = "60".to_owned();
        cfg.fps_limit = 60;
        cfg.fps_title_native = false;
        core.save_and_sync_overlay_for_active_session(cfg).unwrap();

        let ui = OverlayWindow::new().expect("OverlayWindow");
        let shm_path = dir.path().join("overlay_pw.shm");
        let shm = OverlayShm::create(&shm_path).expect("create shm");
        let status_until = Cell::new(None);
        let sink: Arc<dyn Fn(SessionEvent) + Send + Sync> = Arc::new(|_| {});

        // Dynamic governor must be locked in PortWatch.
        let (items, _, _) = build_overlay_items(&core, false);
        let gov = items
            .iter()
            .find(|i| i.id.as_str() == "overlay.dynamic-governor")
            .unwrap();
        assert!(gov.disabled, "PortWatch must disable Quick Menu governor (#443)");

        // Stepping another setting (e.g. vibration) must not clobber PortWatch's overlay.conf
        // locks (hdr_mode = sdr, dynamic_profile = off, fps_limit = 0).
        step_overlay_setting(
            &ui,
            &core,
            "Title",
            &shm,
            &sink,
            &status_until,
            "overlay.vibration",
            1,
        );
        let ov_text = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            ov_text.contains("hdr_mode = sdr\n"),
            "PortWatch overlay.conf must keep hdr_mode = sdr after Quick Menu step (#443):\n{ov_text}"
        );
        assert!(
            ov_text.contains("dynamic_profile = off\n"),
            "PortWatch overlay.conf must keep dynamic_profile = off after Quick Menu step (#443):\n{ov_text}"
        );
        assert!(
            ov_text.contains("fps_limit = uncapped\n"),
            "PortWatch overlay.conf must keep fps_limit = uncapped after Quick Menu step (#443):\n{ov_text}"
        );
    }

    #[test]
    #[ignore = "requires live Vulkan ICD and /tmp/boxon-smoke-gate.lock"]
    fn live_gpu_probe_and_overlay_shm_snapshot() {
        let mut stages = Vec::new();
        let probe = crate::gpu::probe_gpu_throughput_with_progress(None, |msg| {
            stages.push(msg.to_owned());
        });
        eprintln!("LIVE BENCHMARK BREAKDOWN: {}", crate::gpu::format_probe_breakdown(&probe));
        eprintln!("STAGES: {stages:?}");
        assert!(probe.measured, "live Vulkan GPU probe must measure real device throughput");
        assert!(probe.used_gpu_timestamps, "live Vulkan GPU probe must use GPU timestamps (#483)");
        assert!(probe.compute_gflops > 0.0, "expected positive compute GFLOP/s");
        assert!(probe.bandwidth_gbps > 0.0, "expected positive true VRAM bandwidth GB/s");
        assert!(probe.vram_bench_mb >= 128, "expected LLC-exceeding VRAM working set (#483)");
        assert!(probe.raster_gpix_s > 0.0, "expected positive raster/texture fillrate GPix/s (#483)");
        assert!(probe.upload_gbps > 0.0, "expected positive host->GPU upload GB/s (#483)");
        if probe.rt_supported {
            assert!(probe.rt_grays_s > 0.0, "expected positive RT BVH traversal GRays/s when RT supported (#483)");
        }
        assert!(stages.len() >= 4, "expected per-stage progress updates (#483)");

        if let Ok(out_path) = std::env::var("BOXON_LIVE_SHM_OUT")
            && !out_path.trim().is_empty()
        {
            let dir = tempfile::tempdir().unwrap();
            let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
            let shm = OverlayShm::create(Path::new(out_path.trim())).unwrap();
            shm.publish_host_state(1920, 1080, false);
            render_snapshot_to_shm(&core, "Quick Menu", &shm).unwrap();
            assert!(shm.is_open());
            if std::env::var_os("BOXON_LIVE_SHM_CLOSED").is_some() {
                shm.set_open(false);
            }
        }
    }

    #[test]
    fn overlay_preset_displays_custom_and_locks_under_portwatch_or_title_override_538() {
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));

        // 1. Default config is Custom (not locked Series S/X), so overlay.preset must display "Custom".
        let (items, _, _) = build_overlay_items(&core, false);
        let preset_item = items.iter().find(|i| i.id.as_str() == "overlay.preset").unwrap();
        assert_eq!(
            preset_item.value_label.as_str(),
            "Custom",
            "Custom tuning must display 'Custom' instead of 'Series S' (#538)"
        );
        assert!(!preset_item.disabled);

        // 2. PortWatch disables both overlay.preset and overlay.fps-limit with clear reasons.
        let mut cfg = core.config();
        cfg.launch_mode = "portwatch_rt_on".to_owned();
        core.save_and_sync_overlay(cfg).unwrap();
        let (pw_items, _, _) = build_overlay_items(&core, false);
        let pw_preset = pw_items.iter().find(|i| i.id.as_str() == "overlay.preset").unwrap();
        let pw_fps = pw_items.iter().find(|i| i.id.as_str() == "overlay.fps-limit").unwrap();
        assert!(pw_preset.disabled);
        assert!(pw_preset.disabled_reason.as_str().contains("PortWatch"));
        assert!(pw_fps.disabled);
        assert!(pw_fps.disabled_reason.as_str().contains("PortWatch"));

        // 3. Per-title fps_limit override disables overlay.fps-limit with "Overridden per-title".
        let mut cfg = core.config();
        cfg.launch_mode = "normal".to_owned();
        core.save_and_sync_overlay(cfg).unwrap();
        {
            let mut rep = core.report.lock().unwrap();
            rep.entries.push(crate::library::TitleEntry {
                title_id: "53800002".to_owned(),
                display_name: "Override Title".to_owned(),
                version: String::new(),
                root_dir: dir.path().to_path_buf(),
                executable: None,
                manifest_path: dir.path().join("MicrosoftGame.config"),
                splash_image: None,
                cover_image: None,
                warnings: Vec::new(),
            });
        }
        *core.selected_title_id.lock().unwrap() = Some("53800002".to_owned());
        let ov = crate::config::TitleOverrideConfig {
            fps_limit: Some(45),
            ..Default::default()
        };
        crate::config::save_title_override(&dir.path().join("titles"), "53800002", &ov).unwrap();
        let (ov_items, _, _) = build_overlay_items(&core, false);
        let ov_fps = ov_items.iter().find(|i| i.id.as_str() == "overlay.fps-limit").unwrap();
        assert!(ov_fps.disabled);
        assert_eq!(ov_fps.disabled_reason.as_str(), "Overridden per-title");
        assert_eq!(ov_fps.value_label.as_str(), "45");
    }
}

//! Native Slint launcher controller (`BoxonApp` <-> `AppCore` <-> `HostGamepad`) (#339).
//!
//! # Ownership and data flow
//!
//! * [`GuiController`] lives exclusively on the Slint UI thread (`Rc<RefCell<...>>`).
//! * Binds [`boxon_ui::binding::NavBinding`] to share a single activation/step/hold contract across
//!   pointer, keyboard, and [`HostGamepad`] inputs.
//! * Offloads blocking work (measured Vulkan GPU throughput benchmark, HTTP update checks and
//!   installs, offline shader warming, and supervised game launches with `OverlayShm`) onto
//!   background threads that send [`UiMsg`] updates back via an `mpsc` channel drained on the
//!   16 ms UI timer.
//!
//! # Threading
//!
//! * Slint component handles and [`HostGamepad`] are never sent across threads.
//! * `HostGamepad::set_suspended(true)` runs before a game starts so the running title has exclusive
//!   ownership of host controllers, and resumes on `SessionEvent::GameFinished`.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use boxon_core::controller::remap::{PlayerLeds, UNBOUND};
use boxon_core::controller::{BackendRequest, FaceLayout, Family, PromptStyle};
use boxon_ui::binding::NavBinding;
use boxon_ui::model::{
    SystemOptions, TuneOptions, button, hold, readout, section, selector, system_sections,
    toggle, tune_sections,
};
use boxon_ui::nav::{NavEngine, NavInput, NavOutcome};
use boxon_ui::{
    AppState, BoxonApp, Focus, LibraryTitle, Mode, PresetItem, PresetOrigin as UiPresetOrigin,
    SaveItem, SettingItem, SettingSection, ShaderState, SheetKind, Shell, StatusTone, Surface,
    UiPromptStyle, UiRoute,
};
use slint::{ComponentHandle, Model, ModelRc, SharedString, Timer, TimerMode, VecModel};

use crate::backend::{AppCore, EventSink, SessionEvent, block_on_http};
use crate::config::{
    self, GlobalConfig, canonical_profile_summary, load_title_override, reset_title_override,
    save_title_override,
};
use crate::controllers::{self, EditOp as CtrlEditOp};
use crate::gamepad::{ConnectedPad, HostGamepad, PadButton};
use crate::gpu::{self, AutoTuneReport, MeasuredGpuProbe, TuneGoal};
use crate::keys::{self, EditOp as KeyEditOp};
use crate::overlay_worker::{
    DYNAMIC_GOVERNOR_LABELS, DYNAMIC_GOVERNOR_VALUES, FPS_LIMIT_LABELS, UI_NITS_LABELS,
    apply_fps_index, apply_report_tag, apply_ui_nits_index, default_report_summary,
    dynamic_governor_index, fps_index_from_cfg, infer_report_kind, is_portwatch_launch_mode,
    ui_nits_index, wrap_step,
};
use crate::presets::{self, PortablePreset, PresetImportPreview, PresetOrigin};
use crate::runner::{LaunchStatus, ensure_live_log_dir, live_log_dir};
use crate::runtime_installer::{
    ManagedRuntimeStatus, RuntimeInstallPhase, RuntimeInstallProgress,
};
use crate::saves::{self, IncomingSavePlan};
use crate::telemetry;
use crate::updater::{
    CURRENT_VERSION, InstallUpdateResult, UpdateChannel, UpdateCheckDto, UpdateProgressEvent,
    available_rollback, detect_install_kind, relaunch_launcher_pure,
};
use crate::desktop;

const WINDOW_RESOLUTIONS: [&str; 5] = [
    "1280 x 720",
    "1664 x 936",
    "1920 x 1080",
    "2560 x 1440",
    "3840 x 2160",
];
const WINDOW_RESOLUTION_VALUES: [&str; 5] = [
    "1280x720",
    "1664x936",
    "1920x1080",
    "2560x1440",
    "3840x2160",
];
const PEAK_NITS_VALUES: [u32; 7] = [400, 600, 800, 1000, 1200, 1500, 2000];
const RENDER_SCALE_VALUES: [f32; 6] = [0.50, 0.67, 0.75, 0.85, 0.90, 1.00];
const SCALING_FILTER_VALUES: [&str; 3] = ["scale", "spatial", "blit"];
const VSYNC_VALUES: [&str; 3] = ["fifo", "mailbox", "immediate"];
const ANISO_VALUES: [&str; 4] = ["off", "4x", "8x", "16x"];
const SHARPEN_VALUES: [f32; 4] = [0.0, 0.25, 0.50, 0.75];
const SHADOW_VALUES: [&str; 3] = ["quarter", "half", "native"];
const MAX_TEX_DIM_VALUES: [u32; 5] = [0, 2048, 1024, 512, 256];
const TRIGGER_VALUES: [&str; 4] = ["off", "weak", "medium", "strong"];
const LIGHTBAR_VALUES: [&str; 7] = ["dynamic", "off", "blue", "red", "green", "white", "purple"];
const RUMBLE_GAIN_VALUES: [f32; 5] = [-12.0, -6.0, -3.0, 0.0, 3.0];
// INVARIANT (#433, Rule 10 & Rule 15): canonical launch_mode tokens must match
// `config::normalize_launch_mode`, `effective_overlay_config`, and `LaunchPlan`.
const LAUNCH_MODES: [&str; 4] = ["normal", "diagnostic", "portwatch_rt_on", "portwatch_rt_off"];
const MINI_HUD_VALUES: [&str; 3] = ["off", "compact", "detailed"];
const STREAMING_POOL_VALUES: [u32; 5] = [0, 512, 1024, 2048, 4096];
const DETILE_BUDGET_VALUES: [u32; 4] = [32, 64, 128, 256];
const KEY_LAYOUT_VALUES: [&str; 4] = ["auto", "qwerty", "azerty", "qwertz"];

/// Maps Boxon's core [`PromptStyle`] preference + live primary controller [`Family`] into
/// the Slint [`UiPromptStyle`] and whether Nintendo A/B & X/Y glyphs/buttons should swap.
pub(crate) fn resolve_ui_prompt_style(
    preference: PromptStyle,
    nintendo_labels: bool,
    slot0: Option<Family>,
) -> (PromptStyle, UiPromptStyle, bool) {
    let resolved = preference.resolve(slot0);
    let ui_style = match resolved {
        PromptStyle::PlayStation => UiPromptStyle::Playstation,
        PromptStyle::Nintendo => UiPromptStyle::Nintendo,
        PromptStyle::Xbox | PromptStyle::Auto => UiPromptStyle::Xbox,
    };
    let swap_nintendo = nintendo_labels && resolved == PromptStyle::Nintendo;
    (resolved, ui_style, swap_nintendo)
}

fn prompt_style_label(style: PromptStyle) -> &'static str {
    match style {
        PromptStyle::Auto => "Auto",
        PromptStyle::Xbox => "Xbox",
        PromptStyle::PlayStation => "PlayStation",
        PromptStyle::Nintendo => "Nintendo",
    }
}

fn device_display_label(d: &controllers::DeviceView) -> &str {
    if d.family.id == "generic" && !d.name.is_empty() {
        &d.name
    } else {
        d.family.label
    }
}

fn device_bus_label(bus: &str) -> &'static str {
    match bus {
        "usb" => "USB",
        "bluetooth" => "Bluetooth",
        "wireless" => "Wireless",
        _ => "Connected",
    }
}

#[derive(Clone, Copy)]
enum PathPickKind {
    Saves,
    Cache,
    Runtime,
    Wine,
}

enum UiMsg {
    Session(SessionEvent),
    AutoTuneProgress(String),
    AutoTuneDone(Box<Result<(AutoTuneReport, MeasuredGpuProbe, PortablePreset), String>>),
    UpdateChecked {
        result: Result<UpdateCheckDto, String>,
        user_initiated: bool,
    },
    UpdateProgress(UpdateProgressEvent),
    UpdateInstalled(Result<InstallUpdateResult, String>),
    /// Streaming download/extraction progress for the managed Linux runtime installer (#373).
    RuntimeInstallProgress(RuntimeInstallProgress),
    /// Completion result for the managed Linux runtime installer (#373).
    RuntimeInstalled(Result<(String, PathBuf), String>),
    /// Background hardware probe completed (#376).
    HardwareRefreshed {
        generation: u64,
    },
    /// Background library folder scan completed (#376).
    LibraryRescanned {
        result: Result<crate::library::DiscoveryReport, String>,
        silent: bool,
    },
    /// Background problem-report HTTP submission completed (#376).
    ReportSent {
        attach_requested: bool,
        screenshot_attached: bool,
        result: Result<String, String>,
    },
    /// Background report bundle export completed (#376).
    ReportBundleExported(Result<String, String>),
    /// Native file picker for preset/save import returned (#376).
    ImportFilePicked(Option<PathBuf>),
    /// Native folder/file picker for a storage/runtime path returned (#376).
    PathPicked {
        kind: PathPickKind,
        path: Option<PathBuf>,
    },
    /// Background save backup/restore/import/delete completed (#376).
    SaveOpDone {
        sync_saves: bool,
        open_saves_sheet: bool,
        toast: String,
    },
    /// Generic background action (preset/save export) completed (#376).
    ActionDone {
        clear_picker: bool,
        toast: Option<String>,
    },
    /// Background shader cache wipe completed (#376).
    ShaderCacheCleared(Result<(usize, u64), String>),
    /// Background update rollback completed (#376).
    UpdateRolledBack(Result<String, String>),
}

#[derive(Clone)]
enum UndoAction {
    RestorePreset(Box<PortablePreset>),
    RestoreConfig {
        previous: Box<GlobalConfig>,
        label: String,
    },
}

/// UI controller handle owning the Slint navigation binding, timers, and background channel.
pub struct GuiController {
    /// Retains the controller state backing weak Slint callbacks for the controller's lifetime.
    #[cfg_attr(not(test), allow(dead_code))]
    inner: Rc<RefCell<ControllerState>>,
    _timer: Timer,
}

#[derive(Default)]
struct PendingSync {
    all: bool,
    library: bool,
    warm_progress: bool,
    tune: bool,
    system: bool,
    updates_banner: bool,
    preflight_banner: bool,
    runtime_banner: bool,
}

#[derive(Debug, Clone, PartialEq)]
struct PreflightBannerData {
    id: String,
    tone: StatusTone,
    tag: &'static str,
    title: &'static str,
    detail: String,
    copy_label: Option<&'static str>,
    copy_cmd: Option<&'static str>,
}

/// Picks the highest-priority host preflight warning or fault to surface on the Library view (#372).
///
/// Priority order:
/// 1. Unsupported GPU / missing Vulkan 1.3 driver (`id == "graphics"` and `!ok`).
/// 2. Missing Windows VC++ 2015–2022 Redistributable (`id == "vc_redist"` and `!ok`, `#527`, `#538`)
///    with a one-click copyable `winget` fix command.
/// 3. Missing Linux X11/XWayland display (`id == "x11_display"` and `!ok`, skipped only when
///    Gamescope is enabled AND `gamescope` is available on `PATH`, since `runner::plan_needs_host_x11`
///    still requires `DISPLAY` without `gamescope`).
/// 4. Low Linux `vm.max_map_count` (`id == "vm_max_map_count"` and `!ok`) with a one-click
///    copyable `sysctl` fix command.
///
/// INVARIANT (#443): Dismissed warning IDs are tracked in a set so dismissing a higher-priority
/// banner still surfaces remaining lower-priority warnings instead of hiding them silently.
fn select_preflight_banner(
    hw: &gpu::HardwareReport,
    use_gamescope: bool,
    dismissed_ids: &std::collections::HashSet<String>,
) -> Option<PreflightBannerData> {
    if !dismissed_ids.contains("graphics")
        && let Some(c) = hw.checks.iter().find(|c| c.id == "graphics" && !c.ok)
    {
        return Some(PreflightBannerData {
            id: c.id.clone(),
            tone: StatusTone::Fault,
            tag: "GPU / DRIVER",
            title: "Graphics adapter not ready",
            detail: c.why.clone(),
            copy_label: None,
            copy_cmd: None,
        });
    }
    if !dismissed_ids.contains("vc_redist")
        && let Some(c) = hw.checks.iter().find(|c| c.id == "vc_redist" && !c.ok)
    {
        return Some(PreflightBannerData {
            id: c.id.clone(),
            tone: StatusTone::Fault,
            tag: "VC++ RUNTIME",
            title: "Visual C++ Redistributable missing",
            detail: c.why.clone(),
            copy_label: Some("Copy winget command"),
            copy_cmd: Some(gpu::VC_REDIST_FIX_CMD),
        });
    }
    if !use_gamescope
        && !dismissed_ids.contains("x11_display")
        && let Some(c) = hw.checks.iter().find(|c| c.id == "x11_display" && !c.ok)
    {
        return Some(PreflightBannerData {
            id: c.id.clone(),
            tone: StatusTone::Fault,
            tag: "XWAYLAND",
            title: "X11 / XWayland display required",
            detail: c.why.clone(),
            copy_label: None,
            copy_cmd: None,
        });
    }
    if !dismissed_ids.contains("vm_max_map_count")
        && let Some(c) = hw.checks.iter().find(|c| c.id == "vm_max_map_count" && !c.ok)
    {
        return Some(PreflightBannerData {
            id: c.id.clone(),
            tone: StatusTone::Info,
            tag: "MEMORY MAP",
            title: "Low Linux vm.max_map_count",
            detail: c.why.clone(),
            copy_label: Some("Copy fix command"),
            copy_cmd: Some(gpu::VM_MAX_MAP_COUNT_FIX_CMD),
        });
    }
    None
}

type CoverCache = std::collections::HashMap<PathBuf, (Option<SystemTime>, Option<slint::Image>)>;

struct ControllerState {
    core: Arc<AppCore>,
    app_weak: slint::Weak<BoxonApp>,
    binding: Rc<NavBinding>,
    gamepad: HostGamepad,
    was_a_held: bool,
    last_tick: Instant,
    advanced_open: bool,
    toast_hide_at: Option<Instant>,
    undo_action: Option<UndoAction>,
    pending_import_preset: Option<(String, PresetImportPreview)>,
    pending_import_save: Option<(String, IncomingSavePlan)>,
    active_controller_profile: String,
    user_picked_controller_profile: bool,
    sysfs_devices: Vec<controllers::DeviceView>,
    headless_test_mode: bool,
    session_hidden: bool,
    pending_session_faults: Vec<String>,
    last_check_user_initiated: bool,
    report_attach_armed_at: Option<SystemTime>,
    /// Salvaged local report ID (from a previous launcher crash or auto-prompted session crash)
    /// currently loaded in `SheetKind::ReportProblem` (#474).
    pending_local_report_id: Option<String>,
    /// Action id currently awaiting interactive key or mouse-button capture (`#515 Phase 4`).
    capturing_bind_action: Option<String>,
    hw_refresh_gen: u64,
    report_sending: bool,
    picker_busy: bool,
    preflight_dismissed_ids: std::collections::HashSet<String>,
    runtime_progress: Option<RuntimeInstallProgress>,
    // INVARIANT (#384): Keep a single `arboard::Clipboard` alive for the controller's lifetime so
    // X11/Wayland clipboard selection ownership persists after copying without a clipboard manager.
    clipboard: Option<arboard::Clipboard>,
    // INVARIANT (#358): mtime-keyed cover artwork cache ensures `sync_library` never performs
    // repeat disk image decoding when `(PathBuf, mtime)` is unchanged, and corrupt/oversized
    // artwork files degrade cleanly to `has_cover = false`.
    cover_cache: RefCell<CoverCache>,
    #[cfg(test)]
    cover_decode_count: std::cell::Cell<usize>,
    #[cfg(test)]
    library_sync_count: std::cell::Cell<usize>,
    tx: Sender<UiMsg>,
    rx: Receiver<UiMsg>,
}

impl GuiController {
    /// Attaches [`GuiController`] to `app`, populates initial state, and kicks off the 16 ms UI
    /// navigation/event loop.
    pub fn attach(app: &BoxonApp, core: Arc<AppCore>, initial_shell: Option<Shell>) -> Self {
        Self::attach_with_mode(app, core, initial_shell, false)
    }

    #[cfg(test)]
    pub(crate) fn attach_headless_for_test(
        app: &BoxonApp,
        core: Arc<AppCore>,
        initial_shell: Option<Shell>,
    ) -> Self {
        Self::attach_with_mode(app, core, initial_shell, true)
    }

    fn attach_with_mode(
        app: &BoxonApp,
        core: Arc<AppCore>,
        initial_shell: Option<Shell>,
        headless_test_mode: bool,
    ) -> Self {
        let cfg = core.config();
        let shell = initial_shell.unwrap_or_else(|| {
            if cfg.shell_mode.eq_ignore_ascii_case("leanback") {
                Shell::Leanback
            } else {
                Shell::Desktop
            }
        });
        app.global::<Mode>().set_shell(shell);

        let mut gamepad = HostGamepad::new();
        let mut sysfs_devices = Vec::new();
        let mut active_controller_profile = "all".to_owned();
        if !headless_test_mode {
            let _ = gamepad.poll_events();
            sysfs_devices = controllers::detect_with_live_pads(
                cfg.controller.mapping_db.clone(),
                Some(cfg.controller.input_backend.as_str().to_owned()),
                gamepad.connected_pads(),
            );
            if let Some(fam) = gamepad
                .primary_family()
                .filter(|f| *f != Family::Generic)
                .or_else(|| {
                    sysfs_devices
                        .iter()
                        .find_map(|d| Family::from_id(d.family.id))
                        .filter(|f| *f != Family::Generic)
                })
            {
                active_controller_profile = fam.id().to_owned();
            }
        }
        if shell == Shell::Leanback || (!headless_test_mode && !gamepad.connected_pads().is_empty()) {
            let mode = app.global::<Mode>();
            mode.set_gamepad_nav(true);
            mode.set_keyboard_nav(true);
        }

        let binding = Rc::new(NavBinding::wire(
            app,
            Rc::new(RefCell::new(NavEngine::new())),
        ));
        binding.engine().borrow_mut().request_focus("library.primary");
        let (tx, rx) = mpsc::channel();
        let state = Rc::new(RefCell::new(ControllerState {
            core: Arc::clone(&core),
            app_weak: app.as_weak(),
            binding,
            gamepad,
            was_a_held: false,
            last_tick: Instant::now(),
            advanced_open: false,
            toast_hide_at: None,
            undo_action: None,
            pending_import_preset: None,
            pending_import_save: None,
            active_controller_profile,
            user_picked_controller_profile: false,
            sysfs_devices,
            headless_test_mode,
            session_hidden: false,
            pending_session_faults: Vec::new(),
            last_check_user_initiated: false,
            report_attach_armed_at: None,
            pending_local_report_id: None,
            capturing_bind_action: None,
            hw_refresh_gen: 0,
            report_sending: false,
            picker_busy: false,
            preflight_dismissed_ids: std::collections::HashSet::new(),
            runtime_progress: None,
            clipboard: None,
            cover_cache: RefCell::new(std::collections::HashMap::new()),
            #[cfg(test)]
            cover_decode_count: std::cell::Cell::new(0),
            #[cfg(test)]
            library_sync_count: std::cell::Cell::new(0),
            tx,
            rx,
        }));

        {
            let st = state.borrow();
            st.sync_all(app);
            st.binding.invalidate();
        }

        install_callbacks(app, Rc::clone(&state));

        // INVARIANT (#474): on the first open after a launcher crash or stale unclean-exit
        // sentinel, immediately prompt the user with the salvaged crash report so they can
        // review and Send or Dismiss right away without blocking the UI thread (O83 / #376).
        if let Some(salvaged) = core.take_salvaged_crash() {
            let mut st = state.borrow_mut();
            st.pending_local_report_id = Some(salvaged.report_id);
            let s = app.global::<AppState>();
            // INVARIANT (#478, #500): Keep `[CRASH] ` + `salvaged.reason` on line 1 (matching
            // `GameFinished` auto-prompt) so both `infer_report_kind` (`"crash"`) and
            // `default_report_summary` preserve the real crash kind and panic/sentinel reason.
            s.set_report_text(SharedString::from(format!(
                "[CRASH] {}\n\nBoxon closed unexpectedly during the previous session. \
                 Would you like to send the salvaged crash log to help fix this? \
                 Click Send report below, or close this panel to dismiss.\n\n\
                 Optional notes about what happened:",
                salvaged.reason
            )));
            st.open_sheet(app, SheetKind::ReportProblem);
        }

        if !headless_test_mode {
            let mut st = state.borrow_mut();
            // INVARIANT (#376): run the initial Wine GPU probe and library discovery on worker
            // threads after the window is created so startup never stalls the event loop.
            st.spawn_hardware_refresh();
            if !cfg.library_root.trim().is_empty() {
                st.spawn_library_rescan(cfg.library_root.clone(), true);
            }
            if cfg.auto_check_updates {
                st.spawn_update_check(false, false);
            }
        }

        let timer = Timer::default();
        let timer_state = Rc::clone(&state);
        timer.start(
            TimerMode::Repeated,
            Duration::from_millis(16),
            move || {
                tick_frame(&timer_state);
            },
        );

        Self {
            inner: state,
            _timer: timer,
        }
    }

    #[cfg(test)]
    pub(crate) fn drive_pending(&self) {
        if let Ok(mut st) = self.inner.try_borrow_mut() {
            st.drain_messages();
        }
    }

    #[cfg(test)]
    pub(crate) fn simulate_pad_inputs(&self, inputs: &[NavInput], dt: Duration) {
        let step = {
            let mut st = self.inner.borrow_mut();
            st.drain_messages();
            st.app_weak
                .upgrade()
                .map(|app| (app, Rc::clone(&st.binding)))
        };
        if let Some((app, binding)) = step {
            for &nav_in in inputs {
                let _ = binding.input(&app, nav_in);
            }
            let _ = binding.pump(&app, dt);
        }
    }
}

fn tick_frame(state: &Rc<RefCell<ControllerState>>) {
    let step = {
        let Ok(mut st) = state.try_borrow_mut() else {
            return;
        };
        st.poll_step()
    };
    // INVARIANT (#339): Drop RefMut<ControllerState> before driving NavBinding::input/pump so
    // synchronous Slint callbacks (on_activate, on_step, on_hold_confirmed, on_route_changed,
    // on_sheet_changed, on_outcome) never hit BorrowMutError.
    if let Some((app, binding, inputs, dt)) = step {
        for nav_in in inputs {
            let _ = binding.input(&app, nav_in);
        }
        let _ = binding.pump(&app, dt);
    }
}

fn install_callbacks(app: &BoxonApp, state: Rc<RefCell<ControllerState>>) {
    // NavEngine haptics, secondary X/Y shortcuts, and Guide toggle.
    {
        let state_cb = Rc::downgrade(&state);
        state.borrow().binding.on_outcome(move |outcome| {
            let Some(rc) = state_cb.upgrade() else {
                return;
            };
            let Ok(mut st) = rc.try_borrow_mut() else {
                return;
            };
            let cfg = st.core.config();
            if cfg.ui_haptics
                && !st.headless_test_mode
                && matches!(outcome, NavOutcome::HoldConfirmed(_))
            {
                st.gamepad.rumble(0.35, 0.20, 55);
            }
            match outcome {
                NavOutcome::SecondaryX(node_id) => st.handle_secondary_x(node_id),
                NavOutcome::SecondaryY(node_id) => st.handle_secondary_y(node_id),
                NavOutcome::Guide => {
                    if let Some(app) = st.app_weak.upgrade() {
                        if app.global::<AppState>().get_sheet() != SheetKind::None {
                            st.close_sheet(&app);
                        } else {
                            st.open_sheet(&app, SheetKind::Controllers);
                        }
                    }
                }
                _ => {}
            }
        });
    }

    let app_state = app.global::<AppState>();

    {
        let state = Rc::clone(&state);
        app_state.on_activate(move |id| {
            if let Ok(mut st) = state.try_borrow_mut() {
                st.handle_activate(id.as_str());
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_step(move |id, delta| {
            if let Ok(mut st) = state.try_borrow_mut() {
                st.handle_step(id.as_str(), delta);
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_hold_confirmed(move |id| {
            if let Ok(mut st) = state.try_borrow_mut() {
                st.handle_hold_confirmed(id.as_str());
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_toggle_section(move |id| {
            if let Ok(mut st) = state.try_borrow_mut()
                && let Some(app) = st.app_weak.upgrade()
            {
                st.toggle_section(&app, id.as_str());
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_route_changed(move |route| {
            if let Ok(st) = state.try_borrow()
                && let Some(app) = st.app_weak.upgrade()
            {
                match route {
                    UiRoute::Library => st.sync_library(&app),
                    UiRoute::Tune => st.sync_tune(&app),
                    UiRoute::System => st.sync_system(&app),
                }
                st.binding.invalidate();
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_sheet_changed(move |kind| {
            if let Ok(mut st) = state.try_borrow_mut()
                && let Some(app) = st.app_weak.upgrade()
            {
                st.populate_sheet(&app, kind);
                st.binding.invalidate();
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_toast_undo(move || {
            if let Ok(mut st) = state.try_borrow_mut() {
                st.handle_toast_undo();
            }
        });
    }

    {
        let state = Rc::clone(&state);
        app_state.on_bind_captured(move |token| {
            if let Ok(mut st) = state.try_borrow_mut() {
                st.handle_bind_captured(token.as_str());
            }
        });
    }
}

const KEY_PRESET_VALUES: [&str; 2] = ["universal", "legacy"];
const KEY_PRESET_LABELS: [&str; 2] = ["Universal KB+M", "Legacy"];
const GUI_MOUSE_SENS_VALUES: [f32; 9] = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00];
const GUI_MOUSE_SENS_LABELS: [&str; 9] = [
    "0.25x", "0.50x", "0.75x", "1.00x", "1.25x", "1.50x", "2.00x", "2.50x", "3.00x",
];
const GUI_MOUSE_ADS_VALUES: [f32; 7] = [0.25, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25];
const GUI_MOUSE_ADS_LABELS: [&str; 7] = [
    "0.25x", "0.40x", "0.50x", "0.65x", "0.80x", "1.00x", "1.25x",
];
const GUI_MOUSE_DEADZONE_VALUES: [f32; 7] = [0.00, 0.08, 0.12, 0.18, 0.25, 0.32, 0.40];
const GUI_MOUSE_DEADZONE_LABELS: [&str; 7] = ["0%", "8%", "12%", "18%", "25%", "32%", "40%"];
const GUI_MOUSE_CURVE_VALUES: [f32; 6] = [0.50, 0.70, 0.85, 1.00, 1.25, 1.50];
const GUI_MOUSE_CURVE_LABELS: [&str; 6] = ["0.50", "0.70", "0.85", "1.00", "1.25", "1.50"];
const GUI_SPRINT_MODE_VALUES: [&str; 2] = ["hold", "toggle"];
const GUI_SPRINT_MODE_LABELS: [&str; 2] = ["Hold", "Toggle"];

fn nearest_step_f32(values: &[f32], cur: f32) -> usize {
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

/// Maps a Slint captured key/mouse token to a DOM code accepted by `key_bindings::from_dom_code`
/// (`#515 Phase 4`). Returns `None` for unrecognized keys; `"Escape"` is handled by the caller.
pub(crate) fn slint_token_to_dom_code(token: &str) -> Option<String> {
    if matches!(
        token,
        "Mouse1"
            | "Mouse2"
            | "Mouse3"
            | "Mouse4"
            | "Mouse5"
            | "WheelUp"
            | "WheelDown"
            | "ShiftLeft"
            | "ControlLeft"
            | "AltLeft"
            | "ArrowUp"
            | "ArrowDown"
            | "ArrowLeft"
            | "ArrowRight"
            | "Tab"
            | "Enter"
            | "Backspace"
    ) {
        return Some(token.to_owned());
    }
    if token == " " {
        return Some("Space".to_owned());
    }
    let mut chars = token.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    match ch {
        'a'..='z' | 'A'..='Z' => Some(format!("Key{}", ch.to_ascii_uppercase())),
        '0'..='9' => Some(format!("Digit{ch}")),
        '-' | '_' => Some("Minus".to_owned()),
        '=' | '+' => Some("Equal".to_owned()),
        '[' | '{' => Some("BracketLeft".to_owned()),
        ']' | '}' => Some("BracketRight".to_owned()),
        ';' | ':' => Some("Semicolon".to_owned()),
        '\'' | '"' => Some("Quote".to_owned()),
        ',' | '<' => Some("Comma".to_owned()),
        '.' | '>' => Some("Period".to_owned()),
        '/' | '?' => Some("Slash".to_owned()),
        '`' | '~' => Some("Backquote".to_owned()),
        '\\' | '|' => Some("Backslash".to_owned()),
        _ => None,
    }
}

fn map_pad_button(btn: PadButton, nintendo_swap: bool) -> Option<NavInput> {
    match btn {
        PadButton::Up => Some(NavInput::Up),
        PadButton::Down => Some(NavInput::Down),
        PadButton::Left => Some(NavInput::Left),
        PadButton::Right => Some(NavInput::Right),
        PadButton::A => Some(if nintendo_swap {
            NavInput::Back
        } else {
            NavInput::Confirm
        }),
        PadButton::B => Some(if nintendo_swap {
            NavInput::Confirm
        } else {
            NavInput::Back
        }),
        PadButton::X => Some(if nintendo_swap {
            NavInput::SecondaryY
        } else {
            NavInput::SecondaryX
        }),
        PadButton::Y => Some(if nintendo_swap {
            NavInput::SecondaryX
        } else {
            NavInput::SecondaryY
        }),
        PadButton::Lb => Some(NavInput::PrevTab),
        PadButton::Rb => Some(NavInput::NextTab),
        PadButton::Menu | PadButton::Guide => Some(NavInput::Guide),
        PadButton::View => None,
    }
}

impl ControllerState {
    fn effective_slot0_family(&self) -> Option<Family> {
        self.gamepad.primary_family().or_else(|| {
            self.sysfs_devices
                .iter()
                .find_map(|d| Family::from_id(d.family.id))
        })
    }

    fn nintendo_confirm_swap(&self) -> bool {
        let cfg = self.core.config();
        cfg.controller.nintendo_labels
            && self
                .effective_slot0_family()
                .is_some_and(|f| f.face_layout() == FaceLayout::Nintendo)
    }

    fn refresh_detected_devices(&mut self) {
        if self.headless_test_mode {
            return;
        }
        let cfg = self.core.config();
        self.sysfs_devices = controllers::detect_with_live_pads(
            cfg.controller.mapping_db,
            Some(cfg.controller.input_backend.as_str().to_owned()),
            self.gamepad.connected_pads(),
        );
    }

    fn controllers_button_summary(&self) -> String {
        let primary = self
            .gamepad
            .connected_pads()
            .first()
            .map(ConnectedPad::display_label)
            .or_else(|| {
                self.sysfs_devices
                    .first()
                    .map(|d| device_display_label(d).to_owned())
            });
        match primary {
            Some(name) => {
                let total = self
                    .gamepad
                    .connected_pads()
                    .len()
                    .max(self.sysfs_devices.len());
                if total > 1 {
                    format!("{name} (+{})", total - 1)
                } else {
                    name
                }
            }
            None => "None".to_owned(),
        }
    }

    fn navigate_to(&self, app: &BoxonApp, route: UiRoute) {
        app.global::<AppState>().set_route(route);
        match route {
            UiRoute::Library => self.sync_library(app),
            UiRoute::Tune => self.sync_tune(app),
            UiRoute::System => self.sync_system(app),
        }
        self.binding.invalidate();
    }

    fn open_sheet(&mut self, app: &BoxonApp, kind: SheetKind) {
        app.global::<AppState>().set_sheet(kind);
        self.populate_sheet(app, kind);
        self.binding.invalidate();
    }

    fn close_sheet(&mut self, app: &BoxonApp) {
        self.open_sheet(app, SheetKind::None);
    }

    fn toggle_section(&mut self, app: &BoxonApp, id: &str) {
        if id == "advanced" {
            self.advanced_open = !self.advanced_open;
            self.sync_tune(app);
            self.binding.invalidate();
        }
    }

    fn poll_step(&mut self) -> Option<(BoxonApp, Rc<NavBinding>, Vec<NavInput>, Duration)> {
        let now = Instant::now();
        let dt = now
            .saturating_duration_since(self.last_tick)
            .min(Duration::from_millis(100));
        self.last_tick = now;

        self.drain_messages();
        self.expire_toast_at(now);

        let app = self.app_weak.upgrade()?;

        let prev_pads = self.gamepad.connected_pads().to_vec();
        let events = self.gamepad.poll_events();
        if !self.headless_test_mode && self.gamepad.connected_pads() != prev_pads.as_slice() {
            self.refresh_detected_devices();
            if let Some(first) = self.gamepad.connected_pads().first() {
                if !self.user_picked_controller_profile && first.family != Family::Generic {
                    self.active_controller_profile = first.family.id().to_owned();
                }
                let mode = app.global::<Mode>();
                mode.set_gamepad_nav(true);
                mode.set_keyboard_nav(true);
                self.show_toast(
                    &app,
                    &format!("Controller connected: {}", first.display_label()),
                    None,
                );
            } else {
                if !self.user_picked_controller_profile {
                    self.active_controller_profile = self
                        .sysfs_devices
                        .iter()
                        .find_map(|d| Family::from_id(d.family.id))
                        .filter(|f| *f != Family::Generic)
                        .map_or_else(|| "all".to_owned(), |f| f.id().to_owned());
                }
                self.show_toast(&app, "Controller disconnected.", None);
            }
            self.sync_mode(&app);
            self.sync_system(&app);
            if app.global::<AppState>().get_sheet() == SheetKind::Controllers {
                self.sync_controllers_sheet(&app);
            }
            self.binding.invalidate();
        }

        // INVARIANT (#538): Gate gamepad navigation while interactive key/mouse rebind capture
        // is active so controller buttons never move focus or close sheets behind the capture scrim.
        let capturing_bind = app.global::<AppState>().get_capture_bind_active();
        let nintendo_swap = self.nintendo_confirm_swap();
        let confirm_btn = if nintendo_swap {
            PadButton::B
        } else {
            PadButton::A
        };
        let a_held_now = self.gamepad.is_button_held(confirm_btn);
        let mut inputs = Vec::with_capacity(events.len() + 1);
        if !capturing_bind {
            for btn in events {
                if let Some(nav_in) = map_pad_button(btn, nintendo_swap) {
                    inputs.push(nav_in);
                }
            }
            if self.was_a_held && !a_held_now {
                inputs.push(NavInput::ReleaseHold);
            }
        }
        self.was_a_held = a_held_now;

        Some((app, Rc::clone(&self.binding), inputs, dt))
    }

    fn drain_messages(&mut self) {
        let msgs: Vec<UiMsg> = self.rx.try_iter().collect();
        if msgs.is_empty() {
            return;
        }
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };
        // INVARIANT (#377): Collapse all queued background messages into dirty flags so each
        // `sync_*` runs at most once per UI tick, and `WarmProgressChanged` updates only
        // `hero-progress` instead of re-walking all library folders.
        let mut sync = PendingSync::default();
        for msg in msgs {
            self.handle_ui_msg(msg, &app, &mut sync);
        }
        if sync.all {
            self.sync_all(&app);
        } else {
            if sync.library {
                self.sync_library(&app);
            } else if sync.warm_progress {
                self.sync_warm_progress(&app);
            }
            if sync.tune {
                self.sync_tune(&app);
            }
            if sync.system {
                self.sync_system(&app);
            }
            if sync.updates_banner {
                self.sync_updates_banner(&app);
            }
            if sync.preflight_banner {
                self.sync_preflight_banner(&app);
                self.binding.invalidate();
            }
            if sync.runtime_banner {
                self.sync_runtime_banner(&app);
                self.binding.invalidate();
            }
        }
    }

    fn handle_ui_msg(&mut self, msg: UiMsg, app: &BoxonApp, sync: &mut PendingSync) {
        match msg {
            UiMsg::Session(SessionEvent::LaunchStatusChanged) => {
                let status = self
                    .core
                    .launch_state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if matches!(status, LaunchStatus::Running) {
                    self.gamepad.set_suspended(true);
                } else if !status.is_active() {
                    self.gamepad.set_suspended(false);
                }
                if !matches!(status, LaunchStatus::Warming) {
                    self.core.invalidate_shader_ready_cache();
                }
                if app.global::<AppState>().get_sheet() == SheetKind::ReportProblem {
                    self.sync_report_attach_availability(app);
                    self.refresh_report_preview(app);
                }
                sync.library = true;
                sync.tune = true;
            }
            UiMsg::Session(SessionEvent::WarmProgressChanged) => {
                sync.warm_progress = true;
            }
            UiMsg::Session(SessionEvent::GameStarted) => {
                self.session_hidden = true;
                self.pending_session_faults.clear();
                self.gamepad.set_suspended(true);
                if !self.headless_test_mode {
                    // INVARIANT (#339): `main` runs `slint::run_event_loop_until_quit()` so hiding
                    // the window keeps `boxon-gui`, `ProcessSupervisor`, and `overlay_worker`
                    // alive until `SessionEvent::GameFinished` calls `app.show()`.
                    let _ = app.hide();
                }
            }
            UiMsg::Session(SessionEvent::GameFinished { report }) => {
                self.session_hidden = false;
                self.gamepad.set_suspended(false);
                if !self.headless_test_mode {
                    let _ = self.gamepad.poll_events();
                    self.refresh_detected_devices();
                    let _ = app.show();
                }
                self.core.invalidate_shader_ready_cache();
                sync.all = true;
                let auto_opened = report.as_ref().is_some_and(|r| r.auto_prompt);
                if let Some(rep) = report
                    && rep.auto_prompt
                {
                    self.pending_local_report_id = Some(rep.report_id);
                    let s = app.global::<AppState>();
                    s.set_report_text(SharedString::from(format!(
                        "[{}] {}\n\nDescribe what happened right before this occurred:",
                        rep.kind.to_uppercase(),
                        rep.reason
                    )));
                    self.open_sheet(app, SheetKind::ReportProblem);
                }
                let failed_err = if !auto_opened {
                    match *self
                        .core
                        .launch_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                    {
                        LaunchStatus::Failed(ref err) => Some(err.clone()),
                        _ => None,
                    }
                } else {
                    None
                };
                let queued_faults = std::mem::take(&mut self.pending_session_faults);
                if let Some(err) = failed_err {
                    self.show_toast(app, &format!("Launch failed: {err}"), None);
                } else if !queued_faults.is_empty() {
                    // INVARIANT (#381): surface faults emitted while the launcher was hidden so
                    // in-game Quick Menu errors are never lost in an expired 7-second toast.
                    self.show_toast(app, &queued_faults.join(" · "), None);
                }
            }
            UiMsg::Session(SessionEvent::Notice { tone, message }) => {
                if self.session_hidden && tone == StatusTone::Fault {
                    self.pending_session_faults.push(message);
                } else {
                    self.show_toast(app, &message, None);
                }
            }
            UiMsg::Session(SessionEvent::OverlayConfigChanged) => {
                self.core.invalidate_shader_ready_cache();
                sync.all = true;
            }
            UiMsg::AutoTuneProgress(msg) => {
                app.global::<AppState>()
                    .set_autotune_progress(SharedString::from(msg));
            }
            UiMsg::AutoTuneDone(res) => {
                let s = app.global::<AppState>();
                s.set_autotune_running(false);
                s.set_autotune_progress(SharedString::default());
                match *res {
                    Ok((report, probe, preset)) => {
                        let fps_note = if report.config.fps_title_native {
                            "Title pacing".to_owned()
                        } else if report.config.fps_limit == 0 {
                            "Uncapped".to_owned()
                        } else {
                            format!("{} FPS", report.config.fps_limit)
                        };
                        let breakdown = gpu::format_probe_breakdown(&probe);
                        s.set_autotune_summary(SharedString::from(breakdown));
                        let summary_tag = if probe.measured {
                            format!(
                                "{:.1} TFLOP/s · {:.0} GB/s VRAM measured",
                                probe.compute_gflops / 1000.0,
                                probe.bandwidth_gbps
                            )
                        } else {
                            "hardware quick-check heuristic".to_owned()
                        };
                        sync.all = true;
                        self.show_toast(
                            app,
                            &format!(
                                "Auto-Tune ({summary_tag}) saved {}: {:.0}% · {fps_note}.",
                                preset.name,
                                report.config.render_scale * 100.0
                            ),
                            None,
                        );
                    }
                    Err(e) => {
                        self.show_toast(app, &format!("Auto-Tune failed: {e}"), None);
                    }
                }
            }
            UiMsg::UpdateChecked {
                result,
                user_initiated,
            } => {
                match result {
                    Ok(dto) => {
                        sync.updates_banner = true;
                        sync.system = true;
                        if user_initiated {
                            if dto.update_available && !dto.skipped {
                                if dto.can_self_update {
                                    self.show_toast(
                                        app,
                                        &format!(
                                            "Boxon {} is available — click Check now again or download in background.",
                                            dto.latest_version
                                        ),
                                        None,
                                    );
                                } else {
                                    self.show_toast(
                                        app,
                                        dto.disabled_reason.as_deref().unwrap_or(
                                            "Update available; use your package manager.",
                                        ),
                                        None,
                                    );
                                }
                            } else {
                                self.show_toast(
                                    app,
                                    &format!("Boxon v{CURRENT_VERSION} is up to date."),
                                    None,
                                );
                            }
                        }
                    }
                    Err(e) => {
                        sync.system = true;
                        if user_initiated || self.last_check_user_initiated {
                            self.show_toast(app, &format!("Update check failed: {e}"), None);
                        }
                    }
                }
            }
            UiMsg::UpdateProgress(ev) => {
                *self
                    .core
                    .update_status
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = (ev.message, StatusTone::Info);
                sync.system = true;
            }
            UiMsg::UpdateInstalled(res) => {
                match res {
                    Ok(info) => {
                        sync.updates_banner = true;
                        sync.system = true;
                        self.show_toast(app, &info.message, None);
                    }
                    Err(e) => {
                        *self
                            .core
                            .update_status
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) =
                            (format!("Update failed: {e}"), StatusTone::Fault);
                        sync.system = true;
                        self.show_toast(app, &format!("Update install failed: {e}"), None);
                    }
                }
            }
            UiMsg::RuntimeInstallProgress(ev) => {
                self.runtime_progress = Some(ev);
                sync.runtime_banner = true;
                sync.system = true;
            }
            UiMsg::RuntimeInstalled(res) => {
                self.runtime_progress = None;
                sync.runtime_banner = true;
                sync.preflight_banner = true;
                sync.system = true;
                sync.tune = true;
                match res {
                    Ok((tag, _proton)) => {
                        self.show_toast(
                            app,
                            &format!("Boxon runtime {tag} installed and ready."),
                            None,
                        );
                    }
                    Err(e) => {
                        self.show_toast(app, &format!("Runtime install: {e}"), None);
                    }
                }
            }
            UiMsg::HardwareRefreshed { generation } => {
                if generation == self.hw_refresh_gen {
                    sync.system = true;
                    sync.tune = true;
                    sync.preflight_banner = true;
                    sync.runtime_banner = true;
                }
            }
            UiMsg::LibraryRescanned { result, silent } => {
                self.picker_busy = false;
                match result {
                    Ok(rep) => {
                        sync.all = true;
                        if !silent {
                            self.show_toast(
                                app,
                                &format!("Library updated — {} games found.", rep.entries.len()),
                                None,
                            );
                        }
                    }
                    Err(e) => {
                        if !silent {
                            self.show_toast(app, &format!("Rescan failed: {e}"), None);
                        }
                    }
                }
            }
            UiMsg::ReportSent {
                attach_requested,
                screenshot_attached,
                result,
            } => {
                self.report_sending = false;
                match result {
                    Ok(report_id) => {
                        self.pending_local_report_id = None;
                        app.global::<AppState>()
                            .set_report_text(SharedString::default());
                        self.clear_report_attach_state(app);
                        self.close_sheet(app);
                        let suffix = if attach_requested && !screenshot_attached {
                            " (no fresh screenshot was captured)"
                        } else {
                            ""
                        };
                        self.show_toast(
                            app,
                            &format!("Report {report_id} sent to intake{suffix}."),
                            None,
                        );
                    }
                    Err(e) => {
                        app.global::<AppState>()
                            .set_report_preview(SharedString::from(format!("Send failed: {e}")));
                        self.show_toast(app, &format!("Send failed: {e}"), None);
                    }
                }
            }
            UiMsg::ReportBundleExported(res) => {
                self.picker_busy = false;
                match res {
                    Ok(path) => {
                        self.clear_report_attach_state(app);
                        self.close_sheet(app);
                        self.show_toast(app, &format!("Saved report bundle {path}."), None);
                    }
                    Err(e) => self.show_toast(app, &format!("Bundle export failed: {e}"), None),
                }
            }
            UiMsg::ImportFilePicked(picked) => {
                self.picker_busy = false;
                if let Some(path) = picked {
                    app.global::<AppState>()
                        .set_input_text(SharedString::from(path.display().to_string()));
                    self.preview_import(app);
                }
            }
            UiMsg::PathPicked { kind, path } => {
                self.picker_busy = false;
                let Some(chosen) = path else {
                    return;
                };
                let mut cfg = self.core.config();
                let toast = match kind {
                    PathPickKind::Saves => {
                        cfg.data_dir = chosen.display().to_string();
                        format!("Saves folder set to {}.", chosen.display())
                    }
                    PathPickKind::Cache => {
                        cfg.cache_dir = chosen.display().to_string();
                        format!("Cache folder set to {}.", chosen.display())
                    }
                    PathPickKind::Runtime => {
                        cfg.runtime_path = chosen.display().to_string();
                        "Updated custom runtime path.".to_owned()
                    }
                    PathPickKind::Wine => {
                        cfg.wine_path = chosen.display().to_string();
                        "Updated custom Wine binary.".to_owned()
                    }
                };
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(app, &format!("Could not save config: {e}"), None);
                    return;
                }
                if matches!(kind, PathPickKind::Cache) {
                    sync.all = true;
                } else {
                    sync.system = true;
                }
                // INVARIANT (#466): Changing custom Wine/Runtime paths must immediately
                // recompute `runtime_status` and refresh `RuntimeBanner` / preflight state.
                if matches!(kind, PathPickKind::Wine | PathPickKind::Runtime) {
                    self.core.refresh_runtime_status();
                    sync.runtime_banner = true;
                    sync.preflight_banner = true;
                }
                if app.global::<AppState>().get_sheet() == SheetKind::StoragePaths {
                    self.sync_storage_paths_sheet(app);
                }
                self.show_toast(app, &toast, None);
            }
            UiMsg::SaveOpDone {
                sync_saves,
                open_saves_sheet,
                toast,
            } => {
                if open_saves_sheet {
                    self.open_sheet(app, SheetKind::Saves);
                }
                if sync_saves {
                    self.sync_saves(app);
                }
                self.show_toast(app, &toast, None);
            }
            UiMsg::ActionDone {
                clear_picker,
                toast,
            } => {
                if clear_picker {
                    self.picker_busy = false;
                }
                if let Some(msg) = toast {
                    self.show_toast(app, &msg, None);
                }
            }
            UiMsg::ShaderCacheCleared(res) => match res {
                Ok((files, bytes)) => {
                    sync.all = true;
                    self.show_toast(
                        app,
                        &format!(
                            "Cleared {files} shader cache files ({:.1} MB).",
                            bytes as f64 / (1024.0 * 1024.0)
                        ),
                        None,
                    );
                }
                Err(e) => self.show_toast(app, &format!("Clear cache failed: {e}"), None),
            },
            UiMsg::UpdateRolledBack(res) => match res {
                Ok(ver) => {
                    sync.system = true;
                    self.show_toast(app, &format!("Rolled back update {ver}."), None);
                }
                Err(e) => self.show_toast(app, &e, None),
            },
        }
    }

    fn spawn_hardware_refresh(&mut self) {
        self.hw_refresh_gen = self.hw_refresh_gen.wrapping_add(1);
        let generation = self.hw_refresh_gen;
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        let _ = std::thread::Builder::new()
            .name("boxon-hw-probe".to_owned())
            .spawn(move || {
                let _ = core.refresh_hardware();
                let _ = tx.send(UiMsg::HardwareRefreshed { generation });
            });
    }

    fn spawn_library_rescan(&mut self, root: String, silent: bool) {
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        let _ = std::thread::Builder::new()
            .name("boxon-lib-scan".to_owned())
            .spawn(move || {
                let result = core.rescan_library(root);
                let _ = tx.send(UiMsg::LibraryRescanned { result, silent });
            });
    }

    fn event_sink(&self) -> EventSink {
        let tx = self.tx.clone();
        Arc::new(move |ev| {
            let _ = tx.send(UiMsg::Session(ev));
        })
    }

    /// Duration a toast notification (and its optional Undo action) remains visible (#383).
    const TOAST_LIFETIME: Duration = Duration::from_secs(7);

    fn show_toast(&mut self, app: &BoxonApp, msg: &str, undo: Option<UndoAction>) {
        self.show_toast_at(app, msg, undo, Instant::now());
    }

    // INVARIANT (#383): Rust `toast_hide_at` is the sole toast timeout owner; showing a new
    // toast always resets the full `TOAST_LIFETIME` window from `now` so back-to-back toasts
    // never dismiss early.
    fn show_toast_at(&mut self, app: &BoxonApp, msg: &str, undo: Option<UndoAction>, now: Instant) {
        let s = app.global::<AppState>();
        s.set_toast_message(SharedString::from(msg));
        s.set_toast_undoable(undo.is_some());
        s.set_toast_shown(true);
        self.undo_action = undo;
        self.toast_hide_at = Some(now + Self::TOAST_LIFETIME);
        self.binding.invalidate();
    }

    fn expire_toast_at(&mut self, now: Instant) {
        if let Some(deadline) = self.toast_hide_at
            && now >= deadline
        {
            self.toast_hide_at = None;
            self.undo_action = None;
            if let Some(app) = self.app_weak.upgrade() {
                let s = app.global::<AppState>();
                s.set_toast_shown(false);
                s.set_toast_undoable(false);
            }
        }
    }

    fn handle_toast_undo(&mut self) {
        let Some(action) = self.undo_action.take() else {
            return;
        };
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };
        self.toast_hide_at = None;
        let s = app.global::<AppState>();
        s.set_toast_shown(false);
        s.set_toast_undoable(false);
        match action {
            UndoAction::RestorePreset(preset) => {
                if let Err(e) = presets::write_user_preset(&self.core.config_dir, &preset) {
                    self.show_toast(&app, &format!("Undo failed: {e}"), None);
                    return;
                }
                self.sync_all(&app);
                self.show_toast(&app, &format!("Restored preset {}.", preset.name), None);
            }
            UndoAction::RestoreConfig { previous, label } => {
                if let Err(e) = self.core.save_and_sync_overlay(*previous) {
                    self.show_toast(&app, &format!("Undo failed: {e}"), None);
                    return;
                }
                self.sync_all(&app);
                self.show_toast(&app, &format!("Restored {label}."), None);
            }
        }
    }

    fn sync_all(&self, app: &BoxonApp) {
        self.sync_mode(app);
        self.sync_library(app);
        self.sync_preflight_banner(app);
        self.sync_runtime_banner(app);
        self.sync_updates_banner(app);
        self.sync_tune(app);
        self.sync_system(app);
        // INVARIANT (#538): Keep any open modal sheet synchronized with Quick Menu edits or
        // post-session changes instead of leaving stale sheet rows on screen.
        match app.global::<AppState>().get_sheet() {
            SheetKind::Keyboard => self.sync_keyboard_sheet(app),
            SheetKind::Saves => self.sync_saves(app),
            SheetKind::Controllers => self.sync_controllers_sheet(app),
            SheetKind::TitleOverrides => self.sync_title_overrides_sheet(app),
            _ => {}
        }
    }

    fn sync_mode(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let (_, ui_style, swap_nintendo) = resolve_ui_prompt_style(
            cfg.controller.prompt_style,
            cfg.controller.nintendo_labels,
            self.effective_slot0_family(),
        );
        let mode = app.global::<Mode>();
        mode.set_light(!cfg.dark_theme);
        mode.set_reduced_motion(cfg.reduced_motion);
        mode.set_prompt_style(ui_style);
        mode.set_nintendo_labels(swap_nintendo);
        app.global::<Surface>()
            .set_ui_nits((cfg.ui_nits as f32).clamp(80.0, 400.0));
    }

    fn sync_warm_progress(&self, app: &BoxonApp) {
        let launch = self
            .core
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if !matches!(launch, LaunchStatus::Warming) {
            return;
        }
        let warm = self
            .core
            .warm_progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot();
        let frac = if warm.files_total == 1 && warm.shaders_total > 0 {
            (warm.shaders_done as f32 / warm.shaders_total as f32).clamp(0.0, 1.0)
        } else if warm.files_total > 0 {
            (warm.files_done as f32 / warm.files_total as f32).clamp(0.0, 1.0)
        } else {
            0.05
        };
        let s = app.global::<AppState>();
        s.set_hero_progress(frac);
        s.set_hero_shader(ShaderState::Preparing);
    }

    /// Loads a package cover image through an mtime-keyed cache with file-size (`8 MiB`) and
    /// dimension (`2048px`) caps (#358). Returns `None` cleanly on missing, oversized, or corrupt files.
    fn load_cover_image_cached(&self, path: &std::path::Path) -> Option<slint::Image> {
        const MAX_ARTWORK_FILE_BYTES: u64 = 8 * 1024 * 1024;
        const MAX_ARTWORK_DIM: u32 = 2048;

        let meta = std::fs::metadata(path).ok();
        let mtime = meta.as_ref().and_then(|m| m.modified().ok());
        if let Some((cached_mtime, cached_img)) = self.cover_cache.borrow().get(path)
            && *cached_mtime == mtime
        {
            return cached_img.clone();
        }

        #[cfg(test)]
        self.cover_decode_count
            .set(self.cover_decode_count.get() + 1);

        let decoded = meta
            .filter(|m| m.is_file() && m.len() > 0 && m.len() <= MAX_ARTWORK_FILE_BYTES)
            .and_then(|_| slint::Image::load_from_path(path).ok())
            .filter(|img| {
                let sz = img.size();
                sz.width > 0
                    && sz.height > 0
                    && sz.width <= MAX_ARTWORK_DIM
                    && sz.height <= MAX_ARTWORK_DIM
            });
        self.cover_cache
            .borrow_mut()
            .insert(path.to_path_buf(), (mtime, decoded.clone()));
        decoded
    }

    /// Loads artwork for `title`, trying `cover_image` first and falling back to `splash_image`
    /// if `cover_image` is missing, corrupt, or exceeds size/dimension caps (`#443`).
    fn load_title_artwork_cached(&self, title: &crate::library::TitleEntry) -> Option<slint::Image> {
        title
            .cover_image
            .as_deref()
            .and_then(|p| self.load_cover_image_cached(p))
            .or_else(|| {
                title
                    .splash_image
                    .as_deref()
                    .and_then(|p| self.load_cover_image_cached(p))
            })
    }

    /// Retains only artwork paths still referenced by `entries` so rescans never leak decoded
    /// images from removed titles or previous library folders (`#443`).
    fn prune_cover_cache(&self, entries: &[crate::library::TitleEntry]) {
        let mut live = std::collections::HashSet::<&std::path::Path>::new();
        for e in entries {
            if let Some(ref p) = e.cover_image {
                live.insert(p.as_path());
            }
            if let Some(ref p) = e.splash_image {
                live.insert(p.as_path());
            }
        }
        self.cover_cache
            .borrow_mut()
            .retain(|path, _| live.contains(path.as_path()));
    }

    fn sync_library(&self, app: &BoxonApp) {
        #[cfg(test)]
        self.library_sync_count
            .set(self.library_sync_count.get() + 1);
        let cfg = self.core.config();
        let report = self
            .core
            .report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let selected = self.core.selected_title();
        let launch = self
            .core
            .launch_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let warm = self
            .core
            .warm_progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot();

        let s = app.global::<AppState>();
        s.set_library_folder(SharedString::from(if cfg.library_root.is_empty() {
            "Not chosen"
        } else {
            cfg.library_root.as_str()
        }));

        let presets_list = load_presets_or_builtin(&self.core);
        let matched = presets::find_matching_preset_id(&presets_list, &cfg)
            .and_then(|id| presets_list.into_iter().find(|p| p.id == id))
            .map(|p| p.name)
            .unwrap_or_else(|| "Custom".to_owned());
        s.set_hero_preset(SharedString::from(matched));

        if let Some(ref title) = selected {
            s.set_hero_title(SharedString::from(title.display_name.as_str()));
            let shader = if matches!(launch, LaunchStatus::Warming) {
                let frac = if warm.files_total == 1 && warm.shaders_total > 0 {
                    (warm.shaders_done as f32 / warm.shaders_total as f32).clamp(0.0, 1.0)
                } else if warm.files_total > 0 {
                    (warm.files_done as f32 / warm.files_total as f32).clamp(0.0, 1.0)
                } else {
                    0.05
                };
                s.set_hero_progress(frac);
                ShaderState::Preparing
            } else if self.core.is_title_shader_ready(title) {
                s.set_hero_progress(1.0);
                ShaderState::Ready
            } else {
                s.set_hero_progress(0.0);
                ShaderState::Needed
            };
            s.set_hero_shader(shader);
        } else {
            s.set_hero_title(SharedString::from(if cfg.library_root.is_empty() {
                "Pick a Library folder to start"
            } else {
                "No games found yet"
            }));
            s.set_hero_shader(ShaderState::Needed);
            s.set_hero_progress(0.0);
        }

        let fps_band = self
            .core
            .last_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| {
                let avg_fps = m.fps_p50.or(m.fps_mean)?;
                if avg_fps <= 0.0 {
                    return None;
                }
                let low_fps = m.fps_1pct_low.unwrap_or(avg_fps);
                let p99 = m.fps_p99.unwrap_or(avg_fps);
                Some(format!(
                    "{avg_fps:.0} FPS · 1% low {low_fps:.0} · p99 {p99:.0}"
                ))
            })
            .unwrap_or_default();
        s.set_hero_fps_band(SharedString::from(fps_band));

        self.prune_cover_cache(&report.entries);

        let hero_art = selected
            .as_ref()
            .and_then(|t| self.load_title_artwork_cached(t));
        if let Some(img) = hero_art {
            s.set_hero_cover(img);
            s.set_hero_has_cover(true);
        } else {
            s.set_hero_cover(slint::Image::default());
            s.set_hero_has_cover(false);
        }

        let sel_id = selected.as_ref().map(|t| t.title_id.as_str());
        let titles: Vec<LibraryTitle> = report
            .entries
            .iter()
            .map(|e| {
                let ready = self.core.is_title_shader_ready(e);
                let status = if e.executable.is_none() {
                    "Missing executable"
                } else if ready {
                    "Shaders ready"
                } else {
                    "Shaders not prepared"
                };
                let cover_opt = self.load_title_artwork_cached(e);
                let has_cover = cover_opt.is_some();
                LibraryTitle {
                    id: SharedString::from(e.title_id.as_str()),
                    title: SharedString::from(e.display_name.as_str()),
                    status: SharedString::from(status),
                    selected: Some(e.title_id.as_str()) == sel_id,
                    cover: cover_opt.unwrap_or_default(),
                    has_cover,
                }
            })
            .collect();
        s.set_library_titles(ModelRc::new(VecModel::from(titles)));
    }

    fn sync_preflight_banner(&self, app: &BoxonApp) {
        let hw = self
            .core
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // INVARIANT (#538): Only suppress the X11/XWayland preflight fault when `use_gamescope`
        // is enabled AND `gamescope` is actually installed (`runner::plan_needs_host_x11` still
        // blocks launch when `gamescope` is missing from `PATH`).
        let use_gamescope = self.core.config().use_gamescope && crate::runner::gamescope_available();
        let s = app.global::<AppState>();
        if let Some(banner) =
            select_preflight_banner(&hw, use_gamescope, &self.preflight_dismissed_ids)
        {
            s.set_preflight_visible(true);
            s.set_preflight_tone(banner.tone);
            s.set_preflight_tag(SharedString::from(banner.tag));
            s.set_preflight_title(SharedString::from(banner.title));
            s.set_preflight_detail(SharedString::from(banner.detail.as_str()));
            s.set_preflight_copy_label(SharedString::from(banner.copy_label.unwrap_or("")));
        } else {
            s.set_preflight_visible(false);
            s.set_preflight_copy_label(SharedString::default());
        }
    }

    fn sync_runtime_banner(&self, app: &BoxonApp) {
        let status = self
            .core
            .runtime_status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let installing = self.core.runtime_installing.load(Ordering::Acquire)
            || self
                .runtime_progress
                .as_ref()
                .is_some_and(|p| p.phase != RuntimeInstallPhase::Complete);
        let s = app.global::<AppState>();
        let missing = matches!(status, ManagedRuntimeStatus::Missing);
        s.set_runtime_missing(missing);
        s.set_runtime_installing(installing);

        if installing {
            let (frac, detail) = match self.runtime_progress.as_ref() {
                Some(p) => (p.fraction.clamp(0.0, 1.0), p.message.as_str()),
                None => (0.02, "Preparing Boxon runtime download..."),
            };
            s.set_runtime_visible(true);
            s.set_runtime_tag(SharedString::from("RUNTIME"));
            s.set_runtime_title(SharedString::from("Installing recommended Boxon runtime"));
            s.set_runtime_detail(SharedString::from(detail));
            s.set_runtime_progress(frac);
            s.set_runtime_action_label(SharedString::from("Install Recommended Runtime"));
        } else if missing {
            s.set_runtime_visible(true);
            s.set_runtime_tag(SharedString::from("RUNTIME REQUIRED"));
            s.set_runtime_title(SharedString::from(
                "No Wine or Proton runtime found on this Linux system",
            ));
            s.set_runtime_detail(SharedString::from(
                "Install the recommended Boxon Proton runtime in one click to launch titles.",
            ));
            s.set_runtime_progress(0.0);
            s.set_runtime_action_label(SharedString::from("Install Recommended Runtime"));
        } else {
            s.set_runtime_visible(false);
            s.set_runtime_progress(0.0);
        }
    }

    fn sync_updates_banner(&self, app: &BoxonApp) {
        let dto_opt = self
            .core
            .update_check
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let installed = self
            .core
            .update_installed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let s = app.global::<AppState>();
        if let Some(dto) = dto_opt
            && dto.update_available
            && !dto.skipped
        {
            s.set_update_visible(true);
            s.set_update_channel(SharedString::from(match dto.channel {
                UpdateChannel::Beta => "Beta",
                UpdateChannel::Stable => "Stable",
            }));
            s.set_update_version(SharedString::from(dto.latest_version.as_str()));
            s.set_update_reprep(dto.shader_reprep_required);
            let installed_restart = installed.is_some_and(|(_, r)| r);
            let can_restart = installed_restart || dto.can_self_update;
            s.set_update_can_restart(can_restart);
            // INVARIANT (#540): Match `System -> Updates` button wording: show "Install now" until
            // the update is downloaded & staged, and "Restart now" once ready to relaunch.
            s.set_update_action_label(SharedString::from(if installed_restart {
                "Restart now"
            } else {
                "Install now"
            }));
        } else {
            s.set_update_visible(false);
        }
    }

    fn sync_tune(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let presets_list = load_presets_or_builtin(&self.core);
        let matched = presets::find_matching_preset_id(&presets_list, &cfg);

        let s = app.global::<AppState>();
        let ui_presets: Vec<PresetItem> = presets_list
            .iter()
            .map(|p| PresetItem {
                id: SharedString::from(p.id.as_str()),
                name: SharedString::from(p.name.as_str()),
                subtitle: SharedString::from(p.summary.as_str()),
                origin: match p.origin {
                    PresetOrigin::BuiltIn => UiPresetOrigin::BuiltIn,
                    PresetOrigin::Yours => UiPresetOrigin::Yours,
                    PresetOrigin::Measured => UiPresetOrigin::Measured,
                },
                selected: Some(p.id.as_str()) == matched.as_deref(),
            })
            .collect();
        s.set_presets(ModelRc::new(VecModel::from(ui_presets)));
        s.set_preset_modified(matched.is_none());

        let suggestion_txt = self
            .core
            .session_suggestion
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|sug| format!("{} — {}", sug.title, sug.detail))
            .unwrap_or_default();
        s.set_autotune_suggestion(SharedString::from(suggestion_txt));

        let summary_txt = self
            .core
            .measured_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(gpu::format_probe_breakdown)
            .unwrap_or_default();
        s.set_autotune_summary(SharedString::from(summary_txt));

        let sections = self.build_live_tune_sections(&cfg);
        s.set_tune_sections(ModelRc::new(VecModel::from(sections)));
    }

    fn build_live_tune_sections(&self, cfg: &GlobalConfig) -> Vec<SettingSection> {
        let hw = self
            .core
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let probe_opt = self
            .core
            .measured_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let last_metrics = self
            .core
            .last_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let selected = self.core.selected_title();
        let hdr_supported = hw.hdr10 != Some(false);
        let consequences = probe_opt.as_ref().map(|probe| {
            let prof = gpu::probe_system_profile(&hw, None);
            gpu::consequence_estimates(&prof, probe, cfg)
        });
        let find_consequence = |key: &str| -> Option<String> {
            consequences
                .as_ref()?
                .iter()
                .find(|c| c.key == key)
                .map(|c| c.text.clone())
        };

        let mut base = tune_sections(TuneOptions {
            windowed: cfg.window_mode.eq_ignore_ascii_case("windowed"),
            hdr: !cfg.hdr_mode.eq_ignore_ascii_case("sdr"),
        });

        for sec in &mut base {
            if sec.id.as_str() == "advanced" {
                sec.open = self.advanced_open;
            }
            let mut updated: Vec<SettingItem> = sec.items.iter().collect();
            for item in &mut updated {
                match item.id.as_str() {
                    "tune.window-resolution" => {
                        let idx = WINDOW_RESOLUTION_VALUES
                            .iter()
                            .position(|v| *v == cfg.output_resolution)
                            .unwrap_or(2);
                        set_sel(item, &WINDOW_RESOLUTIONS, idx);
                    }
                    "tune.display-mode" => {
                        let idx = match cfg.window_mode.as_str() {
                            "windowed" => 0,
                            "fullscreen" => 2,
                            _ => 1,
                        };
                        item.index = idx as i32;
                        item.value_label =
                            SharedString::from(["Windowed", "Borderless", "Fullscreen"][idx]);
                    }
                    "tune.fps-limit" => {
                        let idx = fps_index_from_cfg(cfg.fps_title_native, cfg.fps_limit);
                        set_sel(item, &FPS_LIMIT_LABELS, idx);
                    }
                    "tune.hdr" => {
                        item.checked = !cfg.hdr_mode.eq_ignore_ascii_case("sdr");
                        if !hdr_supported {
                            item.disabled = true;
                            item.disabled_reason = SharedString::from(
                                "Connected display did not advertise HDR10.",
                            );
                        }
                    }
                    "tune.peak-brightness" => {
                        let idx = nearest_u32_idx(&PEAK_NITS_VALUES, cfg.hdr_peak_nits);
                        item.index = idx as i32;
                        item.value_label = SharedString::from(PEAK_NITS_VALUES[idx].to_string());
                    }
                    "tune.performance" => {
                        if let Some(ref m) = last_metrics
                            && let Some(fps) = m.fps_p50.or(m.fps_mean)
                            && fps > 0.0
                        {
                            let low = m.fps_1pct_low.unwrap_or(fps);
                            let issues = m.faults.unwrap_or(0) + m.dropped_lists.unwrap_or(0);
                            item.value_label = SharedString::from(format!(
                                "{fps:.0} FPS · 1% low {low:.0} · {issues} issues"
                            ));
                            item.tone = if issues > 0 {
                                StatusTone::Info
                            } else {
                                StatusTone::Ok
                            };
                        }
                    }
                    "tune.shaders" => {
                        let ready = selected
                            .as_ref()
                            .is_some_and(|t| self.core.is_title_shader_ready(t));
                        item.value_label =
                            SharedString::from(if ready { "Prepared" } else { "Not prepared" });
                        item.tone = if ready {
                            StatusTone::Ok
                        } else {
                            StatusTone::Info
                        };
                    }
                    "tune.console-profile" => {
                        let locked = cfg.locked_profile();
                        let idx = if locked == Some("whiskey") {
                            2usize
                        } else if config::normalize_console_profile(&cfg.console_profile)
                            == "series-x"
                        {
                            1usize
                        } else {
                            0usize
                        };
                        item.index = idx as i32;
                        item.value_label = SharedString::from(match idx {
                            2 => "Whiskey — Max FPS (non-1:1)",
                            1 => "Series X",
                            _ => "Series S",
                        });
                        if let Some(locked) = locked {
                            if let Some(summary) = canonical_profile_summary(locked) {
                                item.consequence = SharedString::from(summary);
                            }
                        } else {
                            item.consequence = SharedString::from(
                                "Custom tuning active — step to snap to Series S, Series X, or Whiskey (Max FPS, non-1:1).",
                            );
                        }
                    }
                    "tune.render-scale" => {
                        let idx = nearest_f32_idx(&RENDER_SCALE_VALUES, cfg.render_scale);
                        item.index = idx as i32;
                        let labels = ["50%", "67%", "75%", "85%", "90%", "100%"];
                        item.value_label = SharedString::from(labels[idx]);
                        let key = match idx {
                            1 => "render_scale_067",
                            2 => "render_scale_075",
                            4 => "render_scale_090",
                            5 => "render_scale_100",
                            _ => "render_scale_067",
                        };
                        if let Some(text) = find_consequence(key) {
                            item.consequence = SharedString::from(text);
                        }
                    }
                    "tune.scaling-filter" => {
                        let norm = config::normalize_scaling_filter(&cfg.scaling_filter);
                        let idx = SCALING_FILTER_VALUES
                            .iter()
                            .position(|v| *v == norm)
                            .unwrap_or(0);
                        set_sel(
                            item,
                            &["Console default", "Sharp spatial (RCAS)", "Bilinear"],
                            idx,
                        );
                    }
                    "tune.dynamic-governor" => {
                        // INVARIANT (#211, #433, Rule 8 & Rule 10): Dynamic governor is opt-in
                        // ("off" by default), locked off in PortWatch, and locked status is
                        // determined strictly by `cfg.locked_profile().is_some()` (never
                        // `console_profile == "series-s" | "series-x"`).
                        if is_portwatch_launch_mode(&cfg.launch_mode) {
                            set_sel(item, &DYNAMIC_GOVERNOR_LABELS, 0);
                            item.disabled = true;
                            item.disabled_reason =
                                SharedString::from("Locked off in PortWatch mode.");
                            item.consequence = SharedString::default();
                        } else {
                            let is_locked = cfg.locked_profile().is_some();
                            let eff_raw = if is_locked {
                                "off"
                            } else {
                                cfg.dynamic_profile.as_str()
                            };
                            set_sel(
                                item,
                                &DYNAMIC_GOVERNOR_LABELS,
                                dynamic_governor_index(eff_raw),
                            );
                            item.disabled = false;
                            item.disabled_reason = SharedString::default();
                            item.consequence = if is_locked {
                                SharedString::from(
                                    "Locked off on console profiles — stepping switches to Custom mode.",
                                )
                            } else if eff_raw != "off" {
                                SharedString::from(
                                    "Adapts render scale (0.67x-1.00x), RCAS sharpening, and detile budget to hold target FPS.",
                                )
                            } else {
                                SharedString::default()
                            };
                        }
                    }
                    "tune.ray-tracing" => {
                        item.checked = cfg.rt_enabled;
                        if let Some(text) = find_consequence("rt_enabled") {
                            item.consequence = SharedString::from(text);
                        }
                    }
                    "tune.vsync" => {
                        let idx = VSYNC_VALUES
                            .iter()
                            .position(|v| *v == cfg.present_mode)
                            .unwrap_or(2);
                        set_sel(
                            item,
                            &[
                                "Sync (VSync)",
                                "Low-latency (Mailbox)",
                                "Off (Immediate)",
                            ],
                            idx,
                        );
                    }
                    "tune.anisotropic" => {
                        let idx = ANISO_VALUES
                            .iter()
                            .position(|v| *v == cfg.aniso)
                            .unwrap_or(0);
                        set_sel(item, &["Off", "4x", "8x", "16x"], idx);
                    }
                    "tune.sharpening" => {
                        let idx = nearest_f32_idx(&SHARPEN_VALUES, cfg.sharpen);
                        set_sel(item, &["Off", "Low", "Medium", "High"], idx);
                    }
                    "tune.shadow-quality" => {
                        let norm = crate::config::normalize_shadow_scale(&cfg.shadow_scale);
                        let idx = SHADOW_VALUES.iter().position(|v| *v == norm).unwrap_or(2);
                        set_sel(
                            item,
                            &["Quarter (fastest)", "Half (faster)", "Native (100%)"],
                            idx,
                        );
                    }
                    "tune.vrs" => {
                        item.checked = !cfg.vrs_mode.eq_ignore_ascii_case("off");
                    }
                    _ => {}
                }
            }
            sec.items = ModelRc::new(VecModel::from(updated));
        }
        base
    }

    fn sync_system(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let leanback = app.global::<Mode>().get_shell() == Shell::Leanback;
        let kind = detect_install_kind();
        let hw = self
            .core
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let update_status = self
            .core
            .update_status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let rollback_opt = available_rollback(&self.core.data_dir());

        let mut sections = system_sections(SystemOptions {
            leanback,
            system_package: !kind.can_self_update(),
            developer: cfg.developer_mode,
        });

        let mut gpu_labels = vec!["Automatic".to_owned()];
        for g in &hw.gpus {
            gpu_labels.push(crate::gpu::gpu_choice_label(g));
        }
        let gpu_idx = gpu_selector_choice_index(&hw.gpus, &cfg.gpu_selector);

        for sec in &mut sections {
            let mut updated: Vec<SettingItem> = sec.items.iter().collect();
            for item in &mut updated {
                match item.id.as_str() {
                    "system.layout" => {
                        let idx = usize::from(leanback);
                        set_sel(item, &["Desktop", "Leanback"], idx);
                    }
                    "system.appearance" => {
                        let idx = usize::from(!cfg.dark_theme);
                        if !leanback {
                            set_sel(item, &["Dark", "Light"], idx);
                        }
                    }
                    "system.graphics-card" => {
                        item.count = gpu_labels.len() as i32;
                        item.index = gpu_idx as i32;
                        item.value_label = SharedString::from(
                            gpu_labels.get(gpu_idx).map(String::as_str).unwrap_or("Automatic"),
                        );
                    }
                    "system.vibration" => {
                        item.checked = cfg.ui_haptics && cfg.rumble_gain_db > -29.0;
                    }
                    "system.reduced-motion" => item.checked = cfg.reduced_motion,
                    "system.menu-brightness" => {
                        let idx = ui_nits_index(cfg.ui_nits);
                        set_sel(item, &UI_NITS_LABELS, idx);
                    }
                    "system.gamescope" => {
                        let available = crate::runner::gamescope_available();
                        item.checked = cfg.use_gamescope && available;
                        if !available {
                            item.disabled = true;
                            item.disabled_reason = SharedString::from(if cfg!(target_os = "linux") {
                                "Install Gamescope to enable stream capture."
                            } else {
                                "Gamescope stream capture is available on Linux only."
                            });
                        }
                    }
                    "system.controllers" => {
                        item.value_label = SharedString::from(self.controllers_button_summary());
                    }
                    "system.trigger-resistance" => {
                        let norm = config::normalize_trigger_haptics(&cfg.trigger_haptics);
                        let idx = TRIGGER_VALUES.iter().position(|v| *v == norm).unwrap_or(2);
                        set_sel(item, &["Off", "Light", "Medium", "Strong"], idx);
                    }
                    "system.lightbar" => {
                        let norm = config::normalize_controller_lightbar(&cfg.controller_lightbar);
                        let idx = LIGHTBAR_VALUES.iter().position(|v| *v == norm).unwrap_or(0);
                        set_sel(
                            item,
                            &["Dynamic", "Off", "Blue", "Red", "Green", "White", "Purple"],
                            idx,
                        );
                    }
                    "system.rumble-gain" => {
                        let idx = nearest_f32_idx(&RUMBLE_GAIN_VALUES, cfg.rumble_gain_db);
                        set_sel(
                            item,
                            &[
                                "25% (-12 dB)",
                                "50% (-6 dB)",
                                "75% (-3 dB)",
                                "100% (0 dB)",
                                "Boost (+3 dB)",
                            ],
                            idx,
                        );
                    }
                    "system.audio-reverb" => item.checked = cfg.xdsp_reverb,
                    "system.library-folder" => {
                        item.consequence = SharedString::from(if cfg.library_root.is_empty() {
                            "Not chosen".to_owned()
                        } else {
                            cfg.library_root.clone()
                        });
                    }
                    "system.saves-folder" => {
                        item.consequence = SharedString::from(self.core.data_dir().display().to_string());
                    }
                    "system.cache-folder" => {
                        item.consequence = SharedString::from(self.core.cache_dir().display().to_string());
                    }
                    "updates.installed" => {
                        item.value_label =
                            SharedString::from(format!("v{CURRENT_VERSION} ({})", kind.label()));
                    }
                    "updates.status" => {
                        item.value_label = SharedString::from(update_status.0.as_str());
                        item.tone = update_status.1;
                    }
                    "updates.channel" => {
                        let idx = usize::from(
                            UpdateChannel::parse(&cfg.update_channel) == UpdateChannel::Beta,
                        );
                        set_sel(item, &["Stable", "Beta"], idx);
                    }
                    "updates.auto-check" => item.checked = cfg.auto_check_updates,
                    "updates.check-now" => {
                        let installed_restart = self
                            .core
                            .update_installed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .as_ref()
                            .is_some_and(|(_, r)| *r);
                        let has_update = self
                            .core
                            .update_check
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .as_ref()
                            .is_some_and(|d| d.update_available && !d.skipped && d.can_self_update);
                        item.action_label = SharedString::from(if installed_restart {
                            "Restart now"
                        } else if has_update {
                            "Install now"
                        } else {
                            "Check"
                        });
                    }
                    "updates.rollback" => {
                        if kind.can_self_update() && rollback_opt.is_none() {
                            item.disabled = true;
                            item.disabled_reason = SharedString::from(
                                "No previous version snapshot saved yet.",
                            );
                        } else if let Some(ref rb) = rollback_opt {
                            item.consequence = SharedString::from(format!(
                                "Restore previous version {}.",
                                rb.version
                            ));
                        }
                    }
                    "support.vulkan" => apply_hw_check(item, &hw.checks, "graphics"),
                    "support.wine" => {
                        apply_hw_check(item, &hw.checks, "runtime");
                        let rt_status = self
                            .core
                            .runtime_status
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        if let ManagedRuntimeStatus::ManagedBoxon { version, .. } = rt_status {
                            item.value_label = SharedString::from(match version {
                                Some(v) => format!("Boxon Runtime ({v})"),
                                None => "Boxon Runtime".to_owned(),
                            });
                            item.tone = StatusTone::Ok;
                        }
                    }
                    "support.runtime-install" => {
                        let rt_status = self
                            .core
                            .runtime_status
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        let installing = self.core.runtime_installing.load(Ordering::Acquire)
                            || self.runtime_progress.is_some();
                        if installing {
                            item.action_label = SharedString::from("Cancel");
                            if let Some(ref p) = self.runtime_progress {
                                item.consequence = SharedString::from(p.message.as_str());
                            }
                        } else {
                            match rt_status {
                                ManagedRuntimeStatus::NotApplicable => {
                                    item.disabled = true;
                                    item.disabled_reason = SharedString::from(
                                        "Native Windows runs titles directly without Wine or Proton.",
                                    );
                                    item.action_label = SharedString::from("Not needed");
                                }
                                ManagedRuntimeStatus::Missing => {
                                    item.action_label =
                                        SharedString::from("Install Recommended Runtime");
                                    item.consequence = SharedString::from(
                                        "No Wine or Proton runner found. Downloads and installs ~/.local/share/boxon-proton/proton-custom/.",
                                    );
                                }
                                ManagedRuntimeStatus::StockOrUnpatched { runner_path } => {
                                    item.action_label = SharedString::from(
                                        "Upgrade to Recommended Boxon Runtime",
                                    );
                                    item.consequence = SharedString::from(format!(
                                        "Currently using {}. Upgrade to Boxon's patched Proton runtime without blocking Play.",
                                        runner_path
                                            .file_name()
                                            .and_then(|n| n.to_str())
                                            .unwrap_or("stock runner")
                                    ));
                                }
                                ManagedRuntimeStatus::ManagedBoxon { version, .. } => {
                                    item.action_label = SharedString::from("Reinstall");
                                    item.consequence = SharedString::from(match version {
                                        Some(v) => {
                                            format!("Managed Boxon Proton runtime ({v}) is active.")
                                        }
                                        None => {
                                            "Managed Boxon Proton runtime is active.".to_owned()
                                        }
                                    });
                                }
                            }
                        }
                    }
                    "support.gamepad" => {
                        if let Some(p) = self.gamepad.connected_pads().first() {
                            let bus_tag = match p.wireless {
                                Some(true) => "Bluetooth",
                                Some(false) => "USB",
                                None => self
                                    .sysfs_devices
                                    .first()
                                    .map_or("Connected", |d| device_bus_label(d.bus)),
                            };
                            let raw_name = self
                                .sysfs_devices
                                .first()
                                .filter(|d| !d.name.is_empty())
                                .map(|d| d.name.as_str())
                                .unwrap_or(p.raw_name.as_str());
                            item.value_label = SharedString::from(p.display_label());
                            item.consequence = SharedString::from(format!(
                                "{raw_name} ({:04x}:{:04x} · {bus_tag} · SDL3 active)",
                                p.vendor, p.product
                            ));
                            item.tone = StatusTone::Ok;
                        } else if let Some(d) = self.sysfs_devices.first() {
                            item.value_label = SharedString::from(device_display_label(d));
                            item.consequence = SharedString::from(format!(
                                "{} ({}:{} · {})",
                                d.name,
                                d.vendor,
                                d.product,
                                device_bus_label(d.bus)
                            ));
                            item.tone = StatusTone::Ok;
                        } else {
                            item.value_label = SharedString::from("None connected");
                            item.consequence = SharedString::from(
                                "Connect a controller over USB or Bluetooth, or use Keyboard bindings.",
                            );
                            item.tone = StatusTone::Info;
                        }
                    }
                    "dev.enabled" => item.checked = cfg.developer_mode,
                    "dev.launch-mode" => {
                        let norm = config::normalize_launch_mode(&cfg.launch_mode);
                        let idx = LAUNCH_MODES.iter().position(|m| *m == norm).unwrap_or(0);
                        set_sel(
                            item,
                            &[
                                "Normal",
                                "Diagnostic",
                                "PortWatch (RT On)",
                                "PortWatch (RT Off)",
                            ],
                            idx,
                        );
                    }
                    "dev.mini-hud" => {
                        let idx = MINI_HUD_VALUES
                            .iter()
                            .position(|v| *v == cfg.mini_hud)
                            .unwrap_or(0);
                        set_sel(item, &["Off", "Compact", "Detailed"], idx);
                    }
                    "dev.live-log" => item.checked = cfg.diagnostic_log,
                    "dev.streaming-pool" => {
                        let idx = nearest_u32_idx(&STREAMING_POOL_VALUES, cfg.streaming_budget_mb);
                        set_sel(
                            item,
                            &["Auto", "512 MB", "1024 MB", "2048 MB", "4096 MB"],
                            idx,
                        );
                    }
                    "dev.detile-budget" => {
                        let idx = nearest_u32_idx(&DETILE_BUDGET_VALUES, cfg.refresh_mb);
                        set_sel(item, &["32 MB", "64 MB", "128 MB", "256 MB"], idx);
                    }
                    "dev.mip-drop" => {
                        let idx = usize::from(cfg.mip_drop.min(3));
                        set_sel(item, &["0 (Native)", "1", "2", "3 (Lowest)"], idx);
                    }
                    "dev.max-tex-dim" => {
                        let norm = crate::config::normalize_max_tex_dim(cfg.max_tex_dim);
                        let idx = MAX_TEX_DIM_VALUES
                            .iter()
                            .position(|v| *v == norm)
                            .unwrap_or(0);
                        set_sel(
                            item,
                            &["Off (Native)", "2048 px", "1024 px", "512 px", "256 px"],
                            idx,
                        );
                    }
                    "dev.lod-dither" => item.checked = cfg.quad_sample_fades,
                    "dev.binary-path" => {
                        item.consequence = SharedString::from(if cfg.runtime_path.is_empty() {
                            "Using installed Boxon runtime".to_owned()
                        } else {
                            cfg.runtime_path.clone()
                        });
                    }
                    "dev.wine-path" => {
                        item.consequence = SharedString::from(if cfg.wine_path.is_empty() {
                            "Using automatic Wine/Proton lookup".to_owned()
                        } else {
                            cfg.wine_path.clone()
                        });
                    }
                    "dev.extra-args" => {
                        item.consequence = SharedString::from(if cfg.extra_args.is_empty() {
                            "None".to_owned()
                        } else {
                            cfg.extra_args.join(" ")
                        });
                    }
                    _ => {}
                }
            }
            sec.items = ModelRc::new(VecModel::from(updated));
        }

        app.global::<AppState>()
            .set_system_sections(ModelRc::new(VecModel::from(sections)));
    }

    fn sync_saves(&self, app: &BoxonApp) {
        let data_dir = self.core.data_dir();
        let containers = saves::list_containers_enriched(&data_dir, None).unwrap_or_default();
        let mut items = Vec::new();
        for c in containers {
            let kb = c.total_bytes.div_ceil(1024);
            items.push(SaveItem {
                id: SharedString::from(format!("slot:{}", c.container_name)),
                title: SharedString::from(c.display_name),
                when: SharedString::from(c.age_label),
                meta: SharedString::from(format!(
                    "{} · {} files · {} KB",
                    c.format_tag, c.file_count, kb
                )),
                primary_label: SharedString::from("Back up"),
                secondary_label: SharedString::from("Export"),
                can_delete: false,
            });
        }
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let backups = saves::list_backups(&data_dir.join("backups")).unwrap_or_default();
        for b in backups {
            if let Some(name) = b.path.file_name().and_then(|n| n.to_str()) {
                items.push(SaveItem {
                    id: SharedString::from(format!("bak:{name}")),
                    title: SharedString::from(format!("Backup ({})", b.label)),
                    when: SharedString::from(saves::age_label(
                        Some(b.created_unix_secs),
                        now_secs,
                    )),
                    meta: SharedString::from(format!(
                        "{} slots · {} files",
                        b.slot_count, b.file_count
                    )),
                    primary_label: SharedString::from("Restore"),
                    secondary_label: SharedString::default(),
                    can_delete: true,
                });
            }
        }
        let s = app.global::<AppState>();
        if items.is_empty() {
            s.set_sheet_body(SharedString::from(
                "No save slots or backups found yet. Saves appear here once a game creates them.",
            ));
        } else {
            s.set_sheet_body(SharedString::default());
        }
        s.set_saves(ModelRc::new(VecModel::from(items)));
    }

    fn is_game_running(&self) -> bool {
        matches!(
            *self
                .core
                .launch_state
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
            LaunchStatus::Running
        )
    }

    fn clear_report_attach_state(&mut self, app: &BoxonApp) {
        let s = app.global::<AppState>();
        let had_armed = self.report_attach_armed_at.take().is_some() || s.get_report_attach();
        s.set_report_attach(false);
        if had_armed && !self.headless_test_mode {
            AppCore::clear_diagnostic_capture();
        }
    }

    fn sync_report_attach_availability(&mut self, app: &BoxonApp) {
        let running = self.is_game_running();
        let s = app.global::<AppState>();
        s.set_report_attach_disabled(!running);
        s.set_report_attach_disabled_reason(SharedString::from(if running {
            ""
        } else {
            "Available while a game is running (or from the in-game Quick Menu)."
        }));
        if !running {
            self.clear_report_attach_state(app);
        }
    }

    fn populate_sheet(&mut self, app: &BoxonApp, kind: SheetKind) {
        let s = app.global::<AppState>();
        if kind != SheetKind::ReportProblem {
            // INVARIANT (#379): leaving the report sheet disarms any pending shot.req / shot.trace.
            self.clear_report_attach_state(app);
            if self.pending_local_report_id.take().is_some() {
                s.set_report_text(SharedString::default());
            }
        }
        if kind != SheetKind::Keyboard {
            // INVARIANT (#538): Leaving the Keyboard sheet always cancels any pending capture.
            self.capturing_bind_action = None;
            s.set_capture_bind_active(false);
        }
        if kind != SheetKind::PresetImport && kind != SheetKind::SaveImport {
            self.pending_import_preset = None;
            self.pending_import_save = None;
        }
        // INVARIANT (#538): Clear shared `AppState.input-text` on every sheet transition so a
        // preset name ("My preset") never leaks into PresetImport/SaveImport path fields (and vice versa).
        s.set_input_text(SharedString::default());
        match kind {
            SheetKind::None => {
                s.set_sheet_title(SharedString::default());
                s.set_sheet_body(SharedString::default());
                s.set_sheet_sections(ModelRc::default());
            }
            SheetKind::Saves => {
                s.set_sheet_title(SharedString::from("Saves & backups"));
                self.sync_saves(app);
            }
            SheetKind::PresetImport => {
                s.set_sheet_title(SharedString::from("Import preset"));
                if s.get_input_text().is_empty() {
                    s.set_sheet_body(SharedString::from(
                        "Choose or paste a .boxon-preset.toml path, then click Preview to inspect changes before saving.",
                    ));
                }
            }
            SheetKind::PresetSave => {
                s.set_sheet_title(SharedString::from("Save as preset"));
                if s.get_input_text().trim().is_empty() {
                    s.set_input_text(SharedString::from("My preset"));
                }
            }
            SheetKind::SaveImport => {
                s.set_sheet_title(SharedString::from("Import save"));
                if s.get_input_text().is_empty() {
                    s.set_sheet_body(SharedString::from(
                        "Choose or paste a save file (.asav2 or blob), then click Preview to check where it goes.",
                    ));
                }
            }
            SheetKind::WhatsNew => {
                s.set_sheet_title(SharedString::from("What's new"));
                let notes = self
                    .core
                    .update_check
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .filter(|d| !d.release_notes.trim().is_empty())
                    .map(|d| format!("Boxon {} ({})\n\n{}", d.latest_version, d.channel.as_str(), d.release_notes))
                    .unwrap_or_else(|| {
                        format!(
                            "Boxon v{CURRENT_VERSION}\n\nNative Slint shell in the Pit wall design, measured Vulkan auto-tune, portable .boxon-preset.toml presets, dated save backups, and HDR-aware in-game Quick Menu."
                        )
                    });
                s.set_sheet_body(SharedString::from(notes));
            }
            SheetKind::ReportProblem => {
                let title = if self.pending_local_report_id.is_some() {
                    "Crash recovered — send crash log?"
                } else if infer_report_kind(s.get_report_text().as_str()) == "compat" {
                    "Help development"
                } else {
                    "Report a problem"
                };
                s.set_sheet_title(SharedString::from(title));
                // INVARIANT (#339, #379, Rule #1): Screenshot attach starts OFF on every sheet open
                // and is disabled in the launcher unless a game is actively running.
                self.clear_report_attach_state(app);
                self.sync_report_attach_availability(app);
                self.refresh_report_preview(app);
            }
            SheetKind::TitleOverrides => {
                let title_name = self
                    .core
                    .selected_title()
                    .map(|t| t.display_name)
                    .unwrap_or_else(|| "Title overrides".to_owned());
                s.set_sheet_title(SharedString::from(format!("Overrides · {title_name}")));
                self.sync_title_overrides_sheet(app);
            }
            SheetKind::Controllers => {
                s.set_sheet_title(SharedString::from("Controllers"));
                self.refresh_detected_devices();
                self.sync_controllers_sheet(app);
            }
            SheetKind::Keyboard => {
                s.set_sheet_title(SharedString::from("Keyboard bindings"));
                self.sync_keyboard_sheet(app);
            }
            SheetKind::StoragePaths => {
                s.set_sheet_title(SharedString::from("Folders & launch paths"));
                self.sync_storage_paths_sheet(app);
            }
            SheetKind::ExtraArgs => {
                s.set_sheet_title(SharedString::from("Extra launch arguments"));
                let cfg = self.core.config();
                s.set_input_text(SharedString::from(format_extra_args(&cfg.extra_args)));
            }
            SheetKind::Diagnostics => {
                s.set_sheet_title(SharedString::from("Diagnostics"));
                s.set_sheet_body(SharedString::from(self.core.build_diagnostics()));
            }
        }
    }

    fn sync_title_overrides_sheet(&self, app: &BoxonApp) {
        let Some(title) = self.core.selected_title() else {
            app.global::<AppState>().set_sheet_sections(ModelRc::new(VecModel::from(vec![section(
                "overrides",
                "PER-TITLE OVERRIDES",
                false,
                true,
                vec![readout(
                    "ov.none",
                    "No game selected",
                    "Select a title in Library first.",
                    "—",
                    StatusTone::None,
                )],
            )])));
            return;
        };
        let ov = load_title_override(&self.core.config_dir.join("titles"), &title.title_id)
            .unwrap_or_default();
        let prof_idx = match ov.console_profile.as_deref() {
            Some("series-s") => 1,
            Some("series-x") => 2,
            _ => 0,
        };
        let scale_idx = match ov.render_scale {
            None => 0,
            Some(s) => nearest_f32_idx(&RENDER_SCALE_VALUES, s) + 1,
        };
        let fps_idx = if ov.fps_title_native == Some(true) {
            1
        } else if ov.fps_limit == Some(0) && ov.fps_title_native == Some(false) {
            5
        } else {
            match ov.fps_limit {
                None => 0,
                Some(30) => 2,
                Some(60) => 3,
                Some(120) => 4,
                Some(_) => 3,
            }
        };
        let rows = vec![
            selector(
                "ov.profile",
                "Console profile override",
                "Overrides global profile only for this title.",
                &["Inherit", "Series S", "Series X"],
                prof_idx,
            ),
            selector(
                "ov.scale",
                "Render scale override",
                "Resolution multiplier override for this title.",
                &["Inherit", "50%", "67%", "75%", "85%", "90%", "100%"],
                scale_idx,
            ),
            selector(
                "ov.fps",
                "FPS limit override",
                "Frame pacing cap override for this title.",
                &["Inherit", "Game default", "30", "60", "120", "Unlimited"],
                fps_idx,
            ),
            hold(
                "ov.reset",
                "Reset title overrides",
                "Restores all settings for this title back to global defaults.",
                "Reset",
            ),
        ];
        app.global::<AppState>()
            .set_sheet_sections(ModelRc::new(VecModel::from(vec![section(
                "overrides",
                "PER-TITLE OVERRIDES",
                false,
                true,
                rows,
            )])));
    }

    fn sync_controllers_sheet(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let view = controllers::controllers_view(
            cfg.controller.clone(),
            self.active_controller_profile.clone(),
        );
        let prof_labels: Vec<&str> = view.profiles.iter().map(|p| p.label).collect();
        let prof_idx = view
            .profiles
            .iter()
            .position(|p| p.key == view.profile)
            .unwrap_or(0);
        let prompt_idx = match cfg.controller.prompt_style {
            PromptStyle::Auto => 0,
            PromptStyle::Xbox => 1,
            PromptStyle::PlayStation => 2,
            PromptStyle::Nintendo => 3,
        };
        let leds_idx = usize::from(cfg.controller.player_leds == PlayerLeds::Off);
        let backend_idx = match cfg.controller.input_backend {
            BackendRequest::Auto => 0,
            BackendRequest::Unixlib => 1,
            BackendRequest::Hid => 2,
            BackendRequest::Native => 3,
        };

        // 1. Live connected hardware section
        let mut connected_rows = Vec::new();
        for (idx, d) in self.sysfs_devices.iter().enumerate() {
            let driven: Vec<&str> = d
                .family
                .features
                .iter()
                .filter(|f| f.state == "driven")
                .map(|f| f.label)
                .collect();
            let driven_str = if driven.is_empty() {
                "None".to_owned()
            } else {
                driven.join(", ")
            };
            let ids = if !d.vendor.is_empty() && !d.product.is_empty() {
                format!("{}:{}", d.vendor, d.product)
            } else {
                "unknown ID".to_owned()
            };
            let mut detail = format!("{} ({}) · Driven: {}", d.name, ids, driven_str);
            if !d.note.is_empty() {
                detail.push_str(&format!(" · {}", d.note));
            }
            let tone = if d.mapping == "missing" {
                StatusTone::Info
            } else {
                StatusTone::Ok
            };
            connected_rows.push(readout(
                &format!("ctrl.dev.{idx}"),
                device_display_label(d),
                &detail,
                &format!("{} · {}", d.family.group, device_bus_label(d.bus)),
                tone,
            ));
        }
        if connected_rows.is_empty() {
            connected_rows.push(readout(
                "ctrl.dev.none",
                "No controller connected",
                "Plug in a controller via USB or Bluetooth, then select Refresh.",
                "None",
                StatusTone::Info,
            ));
        }
        connected_rows.push(button(
            "ctrl.detect",
            "Refresh controllers",
            "Re-scans connected USB and Bluetooth controllers.",
            "Refresh",
            "",
        ));

        // 2. Controller settings section
        let slot0_fam = self.effective_slot0_family();
        let (resolved_style, _, _) = resolve_ui_prompt_style(
            cfg.controller.prompt_style,
            cfg.controller.nintendo_labels,
            slot0_fam,
        );
        let style_label = prompt_style_label(resolved_style);
        let primary_label = self
            .gamepad
            .connected_pads()
            .first()
            .map(ConnectedPad::display_label)
            .or_else(|| {
                self.sysfs_devices
                    .first()
                    .map(|d| device_display_label(d).to_owned())
            });
        let prompt_consequence = match cfg.controller.prompt_style {
            PromptStyle::Auto => match primary_label {
                Some(ref pad) => {
                    format!("Active: {style_label} prompts (auto-detected from {pad}).")
                }
                None => format!(
                    "Active: {style_label} prompts (default when no pad is connected)."
                ),
            },
            manual => {
                let auto_resolved = PromptStyle::Auto.resolve(slot0_fam);
                if let Some(ref pad) = primary_label
                    && auto_resolved != manual
                {
                    format!(
                        "Active: {style_label} prompts (manual override — connected controller is {pad}; choose Auto to match it)."
                    )
                } else {
                    format!("Active: {style_label} prompts.")
                }
            }
        };

        let profile_label = prof_labels
            .get(prof_idx)
            .copied()
            .unwrap_or("All controllers");
        let profile_consequence = if view
            .profiles
            .get(prof_idx)
            .is_some_and(|p| p.customized)
        {
            format!("Editing {profile_label} (custom bindings saved).")
        } else {
            "Choose All controllers or a specific model to customize button bindings.".to_owned()
        };

        let settings_rows = vec![
            selector(
                "ctrl.prompt-style",
                "Button prompt labels",
                &prompt_consequence,
                &["Auto", "Xbox", "PlayStation", "Nintendo"],
                prompt_idx,
            ),
            selector(
                "ctrl.profile",
                "Controller profile",
                &profile_consequence,
                &prof_labels,
                prof_idx,
            ),
            toggle(
                "ctrl.nintendo-labels",
                "Match Nintendo A/B & X/Y labels",
                "Reads Switch-style pads by printed face label rather than physical position.",
                cfg.controller.nintendo_labels,
            ),
            selector(
                "ctrl.player-leds",
                "Player indicator LEDs",
                "Slot LEDs on supported controllers.",
                &["Slot (1-4)", "Off"],
                leds_idx,
            ),
            selector(
                "ctrl.input-backend",
                "Input backend",
                "Which host driver reads physical controllers.",
                &["Auto", "Unixlib (SDL3)", "HID", "Native"],
                backend_idx,
            ),
            hold(
                "ctrl.reset-profile",
                "Reset profile bindings",
                "Restores the active controller profile to inherited defaults.",
                "Reset",
            ),
        ];

        // 3. Button bindings section for the active profile
        let mut target_labels = Vec::with_capacity(view.targets.len() + 1);
        target_labels.push("Unbound");
        target_labels.extend(view.targets.iter().map(|t| t.label));
        let mut target_ids = Vec::with_capacity(view.targets.len() + 1);
        target_ids.push(UNBOUND);
        target_ids.extend(view.targets.iter().map(|t| t.id));

        let label_for_target = |tid: &str| -> &str {
            target_ids
                .iter()
                .position(|id| *id == tid)
                .and_then(|idx| target_labels.get(idx).copied())
                .unwrap_or("Unbound")
        };

        let mut binding_rows = Vec::with_capacity(view.controls.len());
        for c in &view.controls {
            let cur_idx = target_ids
                .iter()
                .position(|id| *id == c.target)
                .unwrap_or(0);
            let inherited_label = label_for_target(c.inherited);
            let consequence = if view.profile == "all" {
                if c.target == c.inherited {
                    format!("Default for all controllers ({inherited_label}).")
                } else {
                    format!("Applies to all controllers (default: {inherited_label}).")
                }
            } else if c.target == c.inherited {
                format!("Inherits All controllers ({inherited_label}).")
            } else {
                format!("Overrides All controllers for {profile_label} (inherited: {inherited_label}).")
            };
            binding_rows.push(selector(
                &format!("ctrl.bind.{}", c.id),
                c.label,
                &consequence,
                &target_labels,
                cur_idx,
            ));
        }

        app.global::<AppState>().set_sheet_sections(ModelRc::new(VecModel::from(vec![
            section("connected-controllers", "CONNECTED CONTROLLERS", false, true, connected_rows),
            section("controllers", "CONTROLLER SETTINGS", false, true, settings_rows),
            section("controller-bindings", "BUTTON BINDINGS", false, true, binding_rows),
        ])));
    }

    fn sync_keyboard_sheet(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let preset = boxon_core::key_bindings::BindingPreset::parse(&cfg.key_preset);
        let view = keys::view_with_preset(&cfg.key_bindings, &cfg.key_layout, preset, &Default::default());
        let preset_idx = usize::from(crate::config::normalize_key_preset(&cfg.key_preset) == "legacy");
        let layout_idx = KEY_LAYOUT_VALUES
            .iter()
            .position(|l| *l == cfg.key_layout)
            .unwrap_or(0);
        let kbm_rows = vec![
            selector(
                "keys.preset",
                "Binding preset",
                "Universal PC KB+M (WASD + Mouse look + Space/Shift/R/F) or Legacy stand-in.",
                &KEY_PRESET_LABELS,
                preset_idx,
            ),
            selector(
                "keys.layout",
                "Keyboard layout",
                &format!(
                    "Effective layout: {}{}",
                    view.effective_layout.to_uppercase(),
                    view.detected
                        .map(|d| format!(" (detected {d})"))
                        .unwrap_or_default()
                ),
                &["Auto", "QWERTY", "AZERTY", "QWERTZ"],
                layout_idx,
            ),
            toggle(
                "keys.mouse-camera",
                "Mouse camera look",
                "Capture raw mouse movement to steer the camera (F6 toggles cursor unlock).",
                cfg.mouse_camera,
            ),
            selector(
                "keys.mouse-sens",
                "Mouse sensitivity",
                "Camera look speed multiplier (also adjustable live via [ / ] or Quick Menu).",
                &GUI_MOUSE_SENS_LABELS,
                nearest_step_f32(&GUI_MOUSE_SENS_VALUES, cfg.mouse_sensitivity),
            ),
            selector(
                "keys.mouse-ads-scale",
                "Mouse ADS scale",
                "Sensitivity multiplier while holding Left Trigger / RMB.",
                &GUI_MOUSE_ADS_LABELS,
                nearest_step_f32(&GUI_MOUSE_ADS_VALUES, cfg.mouse_ads_scale),
            ),
            selector(
                "keys.mouse-deadzone",
                "Deadzone compensation",
                "Minimum virtual right-stick deflection to overcome console inner deadzones.",
                &GUI_MOUSE_DEADZONE_LABELS,
                nearest_step_f32(&GUI_MOUSE_DEADZONE_VALUES, cfg.mouse_deadzone),
            ),
            selector(
                "keys.mouse-curve",
                "Response curve",
                "Exponent shaping fine aim vs fast flick response (< 1.0 favors fine aim).",
                &GUI_MOUSE_CURVE_LABELS,
                nearest_step_f32(&GUI_MOUSE_CURVE_VALUES, cfg.mouse_curve),
            ),
            toggle(
                "keys.mouse-invert-y",
                "Invert mouse Y",
                "Flips vertical mouse camera movement.",
                cfg.mouse_invert_y,
            ),
            selector(
                "keys.sprint-mode",
                "Sprint mode",
                "Hold or toggle Left Stick Click (Shift) for sprint.",
                &GUI_SPRINT_MODE_LABELS,
                usize::from(crate::config::normalize_sprint_mode(&cfg.sprint_mode) == "toggle"),
            ),
            toggle(
                "keys.control-legend",
                "On-screen control legend (F8)",
                "Shows a compact bottom-left KB+M binding reference in-game.",
                cfg.control_legend,
            ),
            hold(
                "keys.reset-all",
                "Reset all key bindings",
                "Restores every stand-in action key to preset defaults.",
                "Reset all",
            ),
        ];
        let mut binding_rows = Vec::with_capacity(view.actions.len());
        for act in view.actions {
            let bound = act
                .keys
                .iter()
                .map(|k| k.label.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            binding_rows.push(button(
                &format!("keys.action.{}", act.id),
                act.label,
                &format!("Group: {} ({}) · Activate to rebind key or mouse button", act.group, act.kind),
                "Rebind",
                if bound.is_empty() { "Unbound" } else { &bound },
            ));
        }
        app.global::<AppState>()
            .set_sheet_sections(ModelRc::new(VecModel::from(vec![
                section(
                    "keyboard-mouse",
                    "KEYBOARD & MOUSE",
                    false,
                    true,
                    kbm_rows,
                ),
                section(
                    "keyboard-bindings",
                    "ACTION BINDINGS",
                    false,
                    true,
                    binding_rows,
                ),
            ])));
    }

    fn handle_bind_captured(&mut self, token: &str) {
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };
        app.global::<AppState>().set_capture_bind_active(false);
        let Some(action_id) = self.capturing_bind_action.take() else {
            return;
        };
        if token == "Escape" || token == "\u{001b}" {
            self.show_toast(&app, "Rebinding cancelled.", None);
            return;
        }
        let Some(dom_code) = slint_token_to_dom_code(token) else {
            self.show_toast(&app, "Unsupported key for rebinding.", None);
            return;
        };
        let mut cfg = self.core.config();
        let preset = boxon_core::key_bindings::BindingPreset::parse(&cfg.key_preset);
        let res = keys::edit_with_preset(
            &cfg.key_bindings,
            &cfg.key_layout,
            preset,
            &Default::default(),
            &KeyEditOp::Bind {
                action: action_id.clone(),
                slot: 0,
                dom_code: dom_code.clone(),
                replace: true,
            },
        );
        if res.status != keys::Status::Ok {
            let reason = match res.status {
                keys::Status::Reserved => "That key is reserved for Boxon hotkeys (F1-F12).",
                keys::Status::UnknownKey => "Key is not supported for stand-in bindings.",
                _ => "Could not update binding.",
            };
            self.show_toast(&app, reason, None);
            return;
        }
        cfg.key_bindings = res.overrides;
        if let Err(e) = self.core.save_and_sync_overlay(cfg) {
            self.show_toast(&app, &format!("Could not save key binding: {e}"), None);
            return;
        }
        self.sync_keyboard_sheet(&app);
        let label: &str = boxon_core::key_bindings::Action::from_id(&action_id)
            .map(|a| a.label())
            .unwrap_or(&action_id);
        self.show_toast(&app, &format!("Bound {label} to {dom_code}."), None);
    }

    fn sync_storage_paths_sheet(&self, app: &BoxonApp) {
        let cfg = self.core.config();
        let wine_desc = if cfg.wine_path.is_empty() {
            "Automatic".to_owned()
        } else {
            cfg.wine_path.clone()
        };
        let lib_desc = if cfg.library_root.is_empty() {
            "Not set".to_owned()
        } else {
            cfg.library_root.clone()
        };
        let rt_desc = if cfg.runtime_path.is_empty() {
            "Automatic".to_owned()
        } else {
            cfg.runtime_path.clone()
        };
        let rows = vec![
            button("paths.library", "Library folder", &lib_desc, "Choose", ""),
            button(
                "paths.saves",
                "Saves & data folder",
                &self.core.data_dir().display().to_string(),
                "Choose",
                "",
            ),
            button(
                "paths.cache",
                "Shader cache folder",
                &self.core.cache_dir().display().to_string(),
                "Choose",
                "",
            ),
            button("paths.runtime", "Custom translation layer", &rt_desc, "Choose", ""),
            button("paths.wine", "Custom Wine path", &wine_desc, "Choose", ""),
            button(
                "paths.open-data",
                "Open data folder",
                "Opens your Boxon saves & reports directory.",
                "Open",
                "",
            ),
            hold(
                "paths.clear-custom",
                "Reset custom paths & args",
                "Restores automatic runtime, Wine, and extra args.",
                "Reset",
            ),
        ];
        app.global::<AppState>()
            .set_sheet_sections(ModelRc::new(VecModel::from(vec![section(
                "storage-paths",
                "PATHS",
                false,
                true,
                rows,
            )])));
    }

    fn snapshot_for_telemetry(&self) -> telemetry::CaptureSnapshot {
        let mut snap = self.core.snapshot_for_telemetry();
        let live_pads: Vec<String> = self
            .gamepad
            .connected_pads()
            .iter()
            .map(ConnectedPad::display_label)
            .collect();
        if !live_pads.is_empty() {
            snap.connected_controllers = live_pads;
        } else if !self.sysfs_devices.is_empty() {
            snap.connected_controllers = self
                .sysfs_devices
                .iter()
                .map(|d| d.name.clone())
                .filter(|n| !n.trim().is_empty())
                .collect();
        }
        snap
    }

    fn refresh_report_preview(&self, app: &BoxonApp) {
        let s = app.global::<AppState>();
        let notes = s.get_report_text().to_string();
        let kind = infer_report_kind(&notes);
        let summary = default_report_summary(kind, &notes);
        let snap = self.snapshot_for_telemetry();
        let data_dir = self.core.data_dir();
        let channel = snap.cfg.update_channel.clone();
        match telemetry::build_report_draft(
            &snap,
            &data_dir,
            &channel,
            Some(kind),
            Some(&summary),
            Some(&notes),
            true,
            true,
            self.pending_local_report_id.as_deref(),
        ) {
            Ok(draft) => {
                let privacy = if self.headless_test_mode {
                    crate::overlay_worker::report_screenshot_preview_banner(
                        s.get_report_attach(),
                        self.report_attach_armed_at,
                        &data_dir.join("live-shot-isolated"),
                    )
                } else {
                    crate::overlay_worker::report_screenshot_preview_banner(
                        s.get_report_attach(),
                        self.report_attach_armed_at,
                        &crate::runner::live_log_dir(),
                    )
                };
                s.set_report_preview(SharedString::from(format!("{privacy}{}", draft.pretty_json)));
            }
            Err(e) => {
                s.set_report_preview(SharedString::from(format!("Could not prepare draft: {e}")));
            }
        }
    }

    // INVARIANT (#385): Use `rsplit_once('.')` when stripping the trailing action segment so
    // save IDs and preset IDs containing dots (e.g. `slot.1.bak`) are never truncated.
    fn handle_secondary_x(&mut self, node_id: &str) {
        if let Some(rest) = node_id.strip_prefix("preset.")
            && let Some((pid, _)) = rest.rsplit_once('.')
        {
            self.handle_activate(&format!("preset.{pid}.export"));
            return;
        }
        if let Some(rest) = node_id.strip_prefix("saves.save.")
            && let Some((sid, _)) = rest.rsplit_once('.')
        {
            self.handle_activate(&format!("saves.save.{sid}.secondary"));
        }
    }

    fn handle_secondary_y(&mut self, node_id: &str) {
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };
        if let Some(rest) = node_id.strip_prefix("preset.")
            && let Some((pid, _)) = rest.rsplit_once('.')
            && pid != "modified"
        {
            // INVARIANT (#445): Built-in presets have no delete HoldButton in `PresetTile`;
            // never move focus to a nonexistent `preset.<id>.delete` node.
            if presets::is_built_in_id(pid) {
                self.show_toast(&app, "Built-in presets cannot be deleted.", None);
                return;
            }
            let target = format!("preset.{pid}.delete");
            app.global::<Focus>().set_current(SharedString::from(target.as_str()));
            self.binding.engine().borrow_mut().request_focus(&target);
            self.binding.invalidate();
            self.show_toast(&app, "Hold Confirm on Delete to remove this preset.", None);
        }
    }

    fn handle_step(&mut self, id: &str, delta: i32) -> bool {
        let Some(app) = self.app_weak.upgrade() else {
            return false;
        };
        if id == "autotune.mode" {
            let s = app.global::<AppState>();
            let next = wrap_step(s.get_autotune_index().max(0) as usize, 2, delta);
            s.set_autotune_index(next as i32);
            return true;
        }
        if id.starts_with("tune.") && self.step_tune(&app, id, delta) {
            return true;
        }
        if (id.starts_with("system.") || id.starts_with("updates.") || id.starts_with("dev."))
            && self.step_system_or_dev(&app, id, delta)
        {
            return true;
        }
        if id.starts_with("ov.") || id.starts_with("ctrl.") || id.starts_with("keys.") {
            return self.step_sheet(&app, id, delta);
        }
        false
    }

    fn step_tune(&mut self, app: &BoxonApp, id: &str, delta: i32) -> bool {
        let mut cfg = self.core.config();
        // INVARIANT (#433): never overwrite `cfg.console_profile` with `"custom"` when a locked
        // console setting changes — `console_profile` stays `"series-s"` or `"series-x"` while
        // `cfg.locked_profile()` automatically returns `None` (Custom mode).
        match id {
            "tune.window-resolution" => {
                let cur = WINDOW_RESOLUTION_VALUES
                    .iter()
                    .position(|v| *v == cfg.output_resolution)
                    .unwrap_or(2);
                let next = wrap_step(cur, WINDOW_RESOLUTION_VALUES.len(), delta);
                cfg.output_resolution = WINDOW_RESOLUTION_VALUES[next].to_owned();
            }
            "tune.display-mode" => {
                let cur = match cfg.window_mode.as_str() {
                    "windowed" => 0,
                    "fullscreen" => 2,
                    _ => 1,
                };
                let next = wrap_step(cur, 3, delta);
                cfg.window_mode = ["windowed", "borderless", "fullscreen"][next].to_owned();
            }
            "tune.fps-limit" => {
                let cur = fps_index_from_cfg(cfg.fps_title_native, cfg.fps_limit);
                let next = wrap_step(cur, FPS_LIMIT_LABELS.len(), delta);
                apply_fps_index(&mut cfg, next);
            }
            "tune.hdr" => {
                cfg.hdr_mode = if cfg.hdr_mode.eq_ignore_ascii_case("sdr") {
                    "auto".to_owned()
                } else {
                    "sdr".to_owned()
                };
            }
            "tune.peak-brightness" => {
                let cur = nearest_u32_idx(&PEAK_NITS_VALUES, cfg.hdr_peak_nits);
                let next = wrap_step(cur, PEAK_NITS_VALUES.len(), delta);
                cfg.hdr_peak_nits = PEAK_NITS_VALUES[next];
            }
            "tune.console-profile" => {
                const PROFILES: [&str; 3] = ["series-s", "series-x", "whiskey"];
                let cur = match cfg.locked_profile() {
                    Some("whiskey") => 2,
                    Some("series-x") => 1,
                    Some("series-s") => 0,
                    _ => usize::from(
                        config::normalize_console_profile(&cfg.console_profile) == "series-x",
                    ),
                };
                let next = wrap_step(cur, PROFILES.len(), delta);
                let target = PROFILES[next];
                cfg.apply_locked_profile(target);
                cfg.active_preset_id = target.to_owned();
            }
            "tune.render-scale" => {
                let cur = nearest_f32_idx(&RENDER_SCALE_VALUES, cfg.render_scale);
                let next = wrap_step(cur, RENDER_SCALE_VALUES.len(), delta);
                cfg.render_scale = RENDER_SCALE_VALUES[next];
            }
            "tune.scaling-filter" => {
                let norm = config::normalize_scaling_filter(&cfg.scaling_filter);
                let cur = SCALING_FILTER_VALUES
                    .iter()
                    .position(|v| *v == norm)
                    .unwrap_or(0);
                let next = wrap_step(cur, SCALING_FILTER_VALUES.len(), delta);
                cfg.scaling_filter = SCALING_FILTER_VALUES[next].to_owned();
            }
            "tune.dynamic-governor" => {
                // INVARIANT (#211, #433, Rule 8 & Rule 10): Never enable in PortWatch; setting
                // `dynamic_profile != "off"` transitions `cfg.locked_profile()` to `None` (Custom)
                // while preserving the base `console_profile` (`series-s` | `series-x`).
                if is_portwatch_launch_mode(&cfg.launch_mode) {
                    return false;
                }
                let cur = dynamic_governor_index(&cfg.dynamic_profile);
                let next = wrap_step(cur, DYNAMIC_GOVERNOR_VALUES.len(), delta);
                cfg.dynamic_profile = DYNAMIC_GOVERNOR_VALUES[next].to_owned();
            }
            "tune.ray-tracing" => {
                cfg.rt_enabled = !cfg.rt_enabled;
            }
            "tune.vsync" => {
                let cur = VSYNC_VALUES
                    .iter()
                    .position(|v| *v == cfg.present_mode)
                    .unwrap_or(2);
                let next = wrap_step(cur, VSYNC_VALUES.len(), delta);
                cfg.present_mode = VSYNC_VALUES[next].to_owned();
            }
            "tune.anisotropic" => {
                let cur = ANISO_VALUES
                    .iter()
                    .position(|v| *v == cfg.aniso)
                    .unwrap_or(0);
                let next = wrap_step(cur, ANISO_VALUES.len(), delta);
                cfg.aniso = ANISO_VALUES[next].to_owned();
            }
            "tune.sharpening" => {
                let cur = nearest_f32_idx(&SHARPEN_VALUES, cfg.sharpen);
                let next = wrap_step(cur, SHARPEN_VALUES.len(), delta);
                cfg.sharpen = SHARPEN_VALUES[next];
            }
            "tune.shadow-quality" => {
                let norm = crate::config::normalize_shadow_scale(&cfg.shadow_scale);
                let cur = SHADOW_VALUES.iter().position(|v| *v == norm).unwrap_or(2);
                let next = wrap_step(cur, SHADOW_VALUES.len(), delta);
                cfg.shadow_scale = SHADOW_VALUES[next].to_owned();
            }
            "tune.vrs" => {
                cfg.vrs_mode = if cfg.vrs_mode.eq_ignore_ascii_case("off") {
                    "native".to_owned()
                } else {
                    "off".to_owned()
                };
            }
            _ => return false,
        }
        if let Err(e) = self.core.save_and_sync_overlay(cfg) {
            self.show_toast(app, &format!("Could not save configuration: {e}"), None);
            return true;
        }
        self.sync_tune(app);
        self.sync_library(app);
        true
    }

    fn step_system_or_dev(&mut self, app: &BoxonApp, id: &str, delta: i32) -> bool {
        let mut cfg = self.core.config();
        let mut refresh_hw = false;
        let mut invalidate_nav = false;

        match id {
            "system.layout" => {
                let cur = usize::from(app.global::<Mode>().get_shell() == Shell::Leanback);
                let next = wrap_step(cur, 2, delta);
                let target = if next == 1 {
                    Shell::Leanback
                } else {
                    Shell::Desktop
                };
                app.global::<Mode>().set_shell(target);
                cfg.shell_mode = if target == Shell::Leanback {
                    "leanback".to_owned()
                } else {
                    "desktop".to_owned()
                };
                invalidate_nav = true;
            }
            "system.appearance" => {
                cfg.dark_theme = !cfg.dark_theme;
            }
            "system.graphics-card" => {
                let hw = self
                    .core
                    .hardware
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let mut choices = vec![String::new()];
                choices.extend(hw.gpus.iter().map(|g| g.selector.clone()));
                let cur = gpu_selector_choice_index(&hw.gpus, &cfg.gpu_selector);
                let next = wrap_step(cur, choices.len(), delta);
                cfg.gpu_selector = choices[next].clone();
                refresh_hw = true;
            }
            "system.vibration" => {
                let next = !(cfg.ui_haptics && cfg.rumble_gain_db > -29.0);
                cfg.ui_haptics = next;
                cfg.rumble_gain_db = if next { 0.0 } else { -30.0 };
            }
            "system.reduced-motion" => cfg.reduced_motion = !cfg.reduced_motion,
            "system.menu-brightness" => {
                let cur = ui_nits_index(cfg.ui_nits);
                let next = wrap_step(cur, UI_NITS_LABELS.len(), delta);
                apply_ui_nits_index(&mut cfg, next);
            }
            "system.gamescope" => {
                if !crate::runner::gamescope_available() {
                    return true;
                }
                cfg.use_gamescope = !cfg.use_gamescope;
            }
            "system.trigger-resistance" => {
                let norm = config::normalize_trigger_haptics(&cfg.trigger_haptics);
                let cur = TRIGGER_VALUES.iter().position(|v| *v == norm).unwrap_or(2);
                let next = wrap_step(cur, TRIGGER_VALUES.len(), delta);
                cfg.trigger_haptics = TRIGGER_VALUES[next].to_owned();
            }
            "system.lightbar" => {
                let norm = config::normalize_controller_lightbar(&cfg.controller_lightbar);
                let cur = LIGHTBAR_VALUES.iter().position(|v| *v == norm).unwrap_or(0);
                let next = wrap_step(cur, LIGHTBAR_VALUES.len(), delta);
                cfg.controller_lightbar = LIGHTBAR_VALUES[next].to_owned();
            }
            "system.rumble-gain" => {
                let cur = nearest_f32_idx(&RUMBLE_GAIN_VALUES, cfg.rumble_gain_db);
                let next = wrap_step(cur, RUMBLE_GAIN_VALUES.len(), delta);
                cfg.rumble_gain_db = RUMBLE_GAIN_VALUES[next];
                // INVARIANT (#538): Stepping rumble strength back into the active range re-enables
                // `ui_haptics` so `system.vibration` / `overlay.vibration` never desync from gain.
                if cfg.rumble_gain_db > -29.0 {
                    cfg.ui_haptics = true;
                }
            }
            "system.audio-reverb" => {
                cfg.xdsp_reverb = !cfg.xdsp_reverb;
            }
            "updates.channel" => {
                cfg.update_channel =
                    if UpdateChannel::parse(&cfg.update_channel) == UpdateChannel::Beta {
                        "stable".to_owned()
                    } else {
                        "beta".to_owned()
                    };
            }
            "updates.auto-check" => cfg.auto_check_updates = !cfg.auto_check_updates,
            "dev.enabled" => {
                cfg.developer_mode = !cfg.developer_mode;
                invalidate_nav = true;
            }
            "dev.launch-mode" => {
                let norm = config::normalize_launch_mode(&cfg.launch_mode);
                let cur = LAUNCH_MODES.iter().position(|m| *m == norm).unwrap_or(0);
                let next = wrap_step(cur, LAUNCH_MODES.len(), delta);
                cfg.launch_mode = LAUNCH_MODES[next].to_owned();
            }
            "dev.mini-hud" => {
                let cur = MINI_HUD_VALUES
                    .iter()
                    .position(|v| *v == cfg.mini_hud)
                    .unwrap_or(0);
                let next = wrap_step(cur, MINI_HUD_VALUES.len(), delta);
                cfg.mini_hud = MINI_HUD_VALUES[next].to_owned();
            }
            "dev.live-log" => cfg.diagnostic_log = !cfg.diagnostic_log,
            "dev.streaming-pool" => {
                let cur = nearest_u32_idx(&STREAMING_POOL_VALUES, cfg.streaming_budget_mb);
                let next = wrap_step(cur, STREAMING_POOL_VALUES.len(), delta);
                cfg.streaming_budget_mb = STREAMING_POOL_VALUES[next];
            }
            "dev.detile-budget" => {
                let cur = nearest_u32_idx(&DETILE_BUDGET_VALUES, cfg.refresh_mb);
                let next = wrap_step(cur, DETILE_BUDGET_VALUES.len(), delta);
                cfg.refresh_mb = DETILE_BUDGET_VALUES[next];
            }
            "dev.mip-drop" => {
                let next = wrap_step(usize::from(cfg.mip_drop.min(3)), 4, delta);
                cfg.mip_drop = next as u8;
            }
            "dev.max-tex-dim" => {
                let norm = crate::config::normalize_max_tex_dim(cfg.max_tex_dim);
                let cur = MAX_TEX_DIM_VALUES
                    .iter()
                    .position(|v| *v == norm)
                    .unwrap_or(0);
                let next = wrap_step(cur, MAX_TEX_DIM_VALUES.len(), delta);
                cfg.max_tex_dim = MAX_TEX_DIM_VALUES[next];
            }
            "dev.lod-dither" => {
                cfg.quad_sample_fades = !cfg.quad_sample_fades;
            }
            _ => return false,
        }

        if let Err(e) = self.core.save_and_sync_overlay(cfg) {
            self.show_toast(app, &format!("Could not save settings: {e}"), None);
            return true;
        }
        if refresh_hw && !self.headless_test_mode {
            // INVARIANT (#376): never run Wine/Vulkan hardware probes on the Slint UI thread.
            self.spawn_hardware_refresh();
        }
        self.sync_mode(app);
        self.sync_preflight_banner(app);
        self.sync_system(app);
        self.sync_tune(app);
        if invalidate_nav {
            self.binding.invalidate();
        }
        true
    }

    fn step_sheet(&mut self, app: &BoxonApp, id: &str, delta: i32) -> bool {
        if let Some(rest) = id.strip_prefix("ov.") {
            let Some(title) = self.core.selected_title() else {
                return false;
            };
            let dir = self.core.config_dir.join("titles");
            let mut ov = load_title_override(&dir, &title.title_id).unwrap_or_default();
            match rest {
                "profile" => {
                    let cur = match ov.console_profile.as_deref() {
                        Some("series-s") => 1,
                        Some("series-x") => 2,
                        _ => 0,
                    };
                    let next = wrap_step(cur, 3, delta);
                    ov.console_profile = match next {
                        1 => Some("series-s".to_owned()),
                        2 => Some("series-x".to_owned()),
                        _ => None,
                    };
                }
                "scale" => {
                    let cur = ov
                        .render_scale
                        .map(|s| nearest_f32_idx(&RENDER_SCALE_VALUES, s) + 1)
                        .unwrap_or(0);
                    let next = wrap_step(cur, RENDER_SCALE_VALUES.len() + 1, delta);
                    ov.render_scale = (next > 0).then(|| RENDER_SCALE_VALUES[next - 1]);
                }
                "fps" => {
                    let cur = if ov.fps_title_native == Some(true) {
                        1
                    } else if ov.fps_limit == Some(0) && ov.fps_title_native == Some(false) {
                        5
                    } else {
                        match ov.fps_limit {
                            None => 0,
                            Some(30) => 2,
                            Some(60) => 3,
                            Some(120) => 4,
                            _ => 3,
                        }
                    };
                    let next = wrap_step(cur, 6, delta);
                    match next {
                        0 => {
                            ov.fps_title_native = None;
                            ov.fps_limit = None;
                        }
                        1 => {
                            ov.fps_title_native = Some(true);
                            ov.fps_limit = Some(0);
                        }
                        2 => {
                            ov.fps_title_native = Some(false);
                            ov.fps_limit = Some(30);
                        }
                        3 => {
                            ov.fps_title_native = Some(false);
                            ov.fps_limit = Some(60);
                        }
                        4 => {
                            ov.fps_title_native = Some(false);
                            ov.fps_limit = Some(120);
                        }
                        _ => {
                            ov.fps_title_native = Some(false);
                            ov.fps_limit = Some(0);
                        }
                    }
                }
                _ => return false,
            }
            if let Err(e) = save_title_override(&dir, &title.title_id, &ov) {
                self.show_toast(app, &format!("Could not save title override: {e}"), None);
                return true;
            }
            self.sync_title_overrides_sheet(app);
            return true;
        }

        if let Some(rest) = id.strip_prefix("ctrl.") {
            let mut cfg = self.core.config();
            let view = controllers::controllers_view(
                cfg.controller.clone(),
                self.active_controller_profile.clone(),
            );
            match rest {
                "profile" => {
                    let cur = view
                        .profiles
                        .iter()
                        .position(|p| p.key == view.profile)
                        .unwrap_or(0);
                    let next = wrap_step(cur, view.profiles.len(), delta);
                    if let Some(p) = view.profiles.get(next) {
                        self.active_controller_profile = p.key.to_owned();
                        self.user_picked_controller_profile = true;
                    }
                }
                "prompt-style" => {
                    let styles = [
                        PromptStyle::Auto,
                        PromptStyle::Xbox,
                        PromptStyle::PlayStation,
                        PromptStyle::Nintendo,
                    ];
                    let cur = styles
                        .iter()
                        .position(|s| *s == cfg.controller.prompt_style)
                        .unwrap_or(0);
                    cfg.controller.prompt_style = styles[wrap_step(cur, styles.len(), delta)];
                }
                "nintendo-labels" => {
                    cfg.controller.nintendo_labels = !cfg.controller.nintendo_labels;
                }
                "player-leds" => {
                    cfg.controller.player_leds = match cfg.controller.player_leds {
                        PlayerLeds::Slot => PlayerLeds::Off,
                        PlayerLeds::Off => PlayerLeds::Slot,
                    };
                }
                "input-backend" => {
                    let backends = [
                        BackendRequest::Auto,
                        BackendRequest::Unixlib,
                        BackendRequest::Hid,
                        BackendRequest::Native,
                    ];
                    let cur = backends
                        .iter()
                        .position(|b| *b == cfg.controller.input_backend)
                        .unwrap_or(0);
                    cfg.controller.input_backend =
                        backends[wrap_step(cur, backends.len(), delta)];
                }
                _ if rest.starts_with("bind.") => {
                    let control = &rest["bind.".len()..];
                    let mut target_ids = Vec::with_capacity(view.targets.len() + 1);
                    target_ids.push(UNBOUND);
                    target_ids.extend(view.targets.iter().map(|t| t.id));
                    let current_target = view
                        .controls
                        .iter()
                        .find(|c| c.id == control)
                        .map(|c| c.target)
                        .unwrap_or(UNBOUND);
                    let cur = target_ids
                        .iter()
                        .position(|t| *t == current_target)
                        .unwrap_or(0);
                    let next = wrap_step(cur, target_ids.len(), delta);
                    let res = controllers::controllers_edit(
                        cfg.controller.clone(),
                        self.active_controller_profile.clone(),
                        CtrlEditOp::Bind {
                            control: control.to_owned(),
                            target: target_ids[next].to_owned(),
                        },
                    );
                    cfg.controller = res.settings;
                }
                _ => return false,
            }
            if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                self.show_toast(app, &format!("Could not save controller settings: {e}"), None);
                return true;
            }
            self.sync_mode(app);
            self.sync_system(app);
            self.sync_controllers_sheet(app);
            return true;
        }

        if matches!(
            id,
            "keys.preset"
                | "keys.layout"
                | "keys.mouse-camera"
                | "keys.mouse-sens"
                | "keys.mouse-ads-scale"
                | "keys.mouse-deadzone"
                | "keys.mouse-curve"
                | "keys.mouse-invert-y"
                | "keys.sprint-mode"
                | "keys.control-legend"
        ) {
            let mut cfg = self.core.config();
            match id {
                "keys.preset" => {
                    let cur = usize::from(crate::config::normalize_key_preset(&cfg.key_preset) == "legacy");
                    let next = wrap_step(cur, KEY_PRESET_VALUES.len(), delta);
                    cfg.key_preset = KEY_PRESET_VALUES[next].to_owned();
                }
                "keys.layout" => {
                    let cur = KEY_LAYOUT_VALUES
                        .iter()
                        .position(|l| *l == cfg.key_layout)
                        .unwrap_or(0);
                    let next = wrap_step(cur, KEY_LAYOUT_VALUES.len(), delta);
                    cfg.key_layout = KEY_LAYOUT_VALUES[next].to_owned();
                }
                "keys.mouse-camera" => {
                    cfg.mouse_camera = !cfg.mouse_camera;
                }
                "keys.mouse-sens" => {
                    let cur = nearest_step_f32(&GUI_MOUSE_SENS_VALUES, cfg.mouse_sensitivity);
                    let next = wrap_step(cur, GUI_MOUSE_SENS_VALUES.len(), delta);
                    cfg.mouse_sensitivity = GUI_MOUSE_SENS_VALUES[next];
                }
                "keys.mouse-ads-scale" => {
                    let cur = nearest_step_f32(&GUI_MOUSE_ADS_VALUES, cfg.mouse_ads_scale);
                    let next = wrap_step(cur, GUI_MOUSE_ADS_VALUES.len(), delta);
                    cfg.mouse_ads_scale = GUI_MOUSE_ADS_VALUES[next];
                }
                "keys.mouse-deadzone" => {
                    let cur = nearest_step_f32(&GUI_MOUSE_DEADZONE_VALUES, cfg.mouse_deadzone);
                    let next = wrap_step(cur, GUI_MOUSE_DEADZONE_VALUES.len(), delta);
                    cfg.mouse_deadzone = GUI_MOUSE_DEADZONE_VALUES[next];
                }
                "keys.mouse-curve" => {
                    let cur = nearest_step_f32(&GUI_MOUSE_CURVE_VALUES, cfg.mouse_curve);
                    let next = wrap_step(cur, GUI_MOUSE_CURVE_VALUES.len(), delta);
                    cfg.mouse_curve = GUI_MOUSE_CURVE_VALUES[next];
                }
                "keys.mouse-invert-y" => {
                    cfg.mouse_invert_y = !cfg.mouse_invert_y;
                }
                "keys.sprint-mode" => {
                    let cur = usize::from(crate::config::normalize_sprint_mode(&cfg.sprint_mode) == "toggle");
                    let next = wrap_step(cur, GUI_SPRINT_MODE_VALUES.len(), delta);
                    cfg.sprint_mode = GUI_SPRINT_MODE_VALUES[next].to_owned();
                }
                "keys.control-legend" => {
                    cfg.control_legend = !cfg.control_legend;
                }
                _ => unreachable!(),
            }
            if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                self.show_toast(app, &format!("Could not save keyboard/mouse setting: {e}"), None);
                return true;
            }
            self.sync_keyboard_sheet(app);
            return true;
        }
        false
    }

    fn handle_activate(&mut self, id: &str) {
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };

        // Forward any toggle or selector activation to `handle_step(..., 1)`.
        if self.handle_step(id, 1) {
            return;
        }

        if let Some(action_id) = id.strip_prefix("keys.action.") {
            if let Some(act) = boxon_core::key_bindings::Action::from_id(action_id) {
                self.capturing_bind_action = Some(action_id.to_owned());
                let s = app.global::<AppState>();
                s.set_capture_bind_label(SharedString::from(act.label()));
                s.set_capture_bind_active(true);
            }
            return;
        }

        match id {
            "tab.library" => {
                self.navigate_to(&app, UiRoute::Library);
                return;
            }
            "tab.tune" => {
                self.navigate_to(&app, UiRoute::Tune);
                return;
            }
            "tab.system" => {
                self.navigate_to(&app, UiRoute::System);
                return;
            }
            "sheet.close" => {
                self.close_sheet(&app);
                return;
            }
            "toast.undo" => {
                self.handle_toast_undo();
                return;
            }
            _ => {}
        }
        if let Some(sec_id) = id.strip_prefix("section.") {
            self.toggle_section(&app, sec_id);
            return;
        }

        if let Some(title_id) = id.strip_prefix("title.") {
            *self
                .core
                .selected_title_id
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(title_id.to_owned());
            self.sync_library(&app);
            self.sync_tune(&app);
            return;
        }

        if let Some(rest) = id.strip_prefix("library.") {
            self.handle_library_activate(&app, rest);
            return;
        }

        if id.starts_with("preset.") {
            self.handle_preset_activate(&app, id);
            return;
        }

        if let Some(rest) = id.strip_prefix("autotune.") {
            self.handle_autotune_activate(&app, rest);
            return;
        }

        if let Some(rest) = id.strip_prefix("update.") {
            self.handle_update_banner_activate(&app, rest);
            return;
        }

        if let Some(rest) = id.strip_prefix("preflight.") {
            self.handle_preflight_banner_activate(&app, rest);
            return;
        }

        if let Some(rest) = id.strip_prefix("runtime.") {
            self.handle_runtime_banner_activate(&app, rest);
            return;
        }

        if id.starts_with("saves.") || id.starts_with("import.") {
            self.handle_saves_or_import_activate(&app, id);
            return;
        }

        if id.starts_with("report.") {
            self.handle_report_activate(&app, id);
            return;
        }

        if id == "diagnostics.copy" {
            self.copy_text_to_clipboard(&app, &self.core.build_diagnostics(), "diagnostics");
            return;
        }

        self.handle_system_dev_or_sheet_button(&app, id);
    }

    fn handle_library_activate(&mut self, app: &BoxonApp, action: &str) {
        if action == "primary" && app.global::<AppState>().get_runtime_missing() {
            // INVARIANT (#466): Keyboard/gamepad activation of `library.primary` must
            // route to `runtime.install` when `runtime-missing` is true, matching the
            // pointer `clicked` handler in `library_view.slint`.
            self.spawn_runtime_install(app);
            return;
        }
        let action = if action == "primary" {
            match app.global::<AppState>().get_hero_shader() {
                ShaderState::Needed => "prepare",
                ShaderState::Preparing => "skip",
                ShaderState::Ready => "continue",
            }
        } else {
            action
        };
        match action {
            "presets" => {
                self.navigate_to(app, UiRoute::Tune);
                return;
            }
            "saves" => {
                self.open_sheet(app, SheetKind::Saves);
                return;
            }
            "overrides" => {
                self.open_sheet(app, SheetKind::TitleOverrides);
                return;
            }
            _ => {}
        }

        let Some(selected) = self.core.selected_title() else {
            if matches!(action, "prepare" | "continue") {
                self.show_toast(app, "Pick a Library folder with games first.", None);
                return;
            }
            match action {
                "stop" => self.core.stop_active(),
                "change-folder" => self.pick_and_set_library_folder(app),
                "rescan" => self.rescan_library_ui(app),
                _ => {}
            }
            return;
        };

        match action {
            "prepare" => {
                if let Err(e) = self
                    .core
                    .warm_title_async(selected.title_id, self.event_sink())
                {
                    self.show_toast(app, &e, None);
                }
            }
            "skip" => {
                self.core.skip_warm_to_launch();
            }
            "stop" => {
                self.core.stop_active();
            }
            "continue" => {
                let warm_first = !self.core.is_title_shader_ready(&selected);
                if let Err(e) = self.core.launch_title_async(
                    selected.title_id,
                    warm_first,
                    None,
                    self.event_sink(),
                ) {
                    self.show_toast(app, &e, None);
                }
            }
            "change-folder" => self.pick_and_set_library_folder(app),
            "rescan" => self.rescan_library_ui(app),
            _ => {}
        }
    }

    fn pick_and_set_library_folder(&mut self, app: &BoxonApp) {
        if self.headless_test_mode {
            let root = self.core.config_dir.join("library");
            let _ = std::fs::create_dir_all(&root);
            self.spawn_library_rescan(root.display().to_string(), false);
            return;
        }
        if app.global::<Mode>().get_shell() == Shell::Leanback {
            // INVARIANT (#376): never spawn a desktop folder dialog in Leanback / gamescope mode.
            self.show_toast(
                app,
                "Folder picker is unavailable in Leanback mode — switch to Desktop shell to change paths.",
                None,
            );
            return;
        }
        if self.picker_busy {
            return;
        }
        self.picker_busy = true;
        let cfg = self.core.config();
        let start = (!cfg.library_root.is_empty()).then(|| PathBuf::from(&cfg.library_root));
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        let _ = std::thread::Builder::new()
            .name("boxon-picker".to_owned())
            .spawn(move || {
                if let Some(chosen) =
                    desktop::pick_folder("Choose games Library folder", start.as_deref())
                {
                    let result = core.rescan_library(chosen.display().to_string());
                    let _ = tx.send(UiMsg::LibraryRescanned {
                        result,
                        silent: false,
                    });
                } else {
                    let _ = tx.send(UiMsg::ActionDone {
                        clear_picker: true,
                        toast: None,
                    });
                }
            });
    }

    fn rescan_library_ui(&mut self, app: &BoxonApp) {
        let root = self.core.config().library_root;
        if root.trim().is_empty() {
            self.pick_and_set_library_folder(app);
            return;
        }
        self.spawn_library_rescan(root, false);
    }

    fn handle_preset_activate(&mut self, app: &BoxonApp, id: &str) {
        match id {
            "preset.import" => {
                self.open_sheet(app, SheetKind::PresetImport);
                return;
            }
            "preset.save-as" => {
                self.open_sheet(app, SheetKind::PresetSave);
                return;
            }
            "preset.save.submit" => {
                let s = app.global::<AppState>();
                let raw_name = s.get_input_text().to_string();
                let name = if raw_name.trim().is_empty() {
                    "My preset".to_owned()
                } else {
                    raw_name.trim().to_owned()
                };
                let mut cfg = self.core.config();
                match presets::save_user_preset(
                    &self.core.config_dir,
                    &name,
                    &cfg,
                    PresetOrigin::Yours,
                ) {
                    Ok(saved) => {
                        cfg.active_preset_id = saved.id.clone();
                        if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                            self.show_toast(app, &format!("Could not save config: {e}"), None);
                            return;
                        }
                        self.close_sheet(app);
                        self.sync_all(app);
                        self.show_toast(app, &format!("Saved preset {}.", saved.name), None);
                    }
                    Err(e) => self.show_toast(app, &format!("Could not save preset: {e}"), None),
                }
                return;
            }
            "preset.modified.export" => {
                let cfg = self.core.config();
                let temp_preset =
                    PortablePreset::from_config("modified-custom", "Modified Preset", PresetOrigin::Yours, &cfg);
                self.export_preset_to_user_dest(app, &temp_preset);
                return;
            }
            _ => {}
        }

        if let Some(rest) = id.strip_prefix("preset.")
            && let Some((pid, action)) = rest.rsplit_once('.')
        {
            let presets_list = load_presets_or_builtin(&self.core);
            let Some(preset) = presets_list.into_iter().find(|p| p.id == pid) else {
                return;
            };
            match action {
                "apply" => {
                    let prev = self.core.config();
                    let mut cfg = prev.clone();
                    presets::apply_preset(&mut cfg, &preset);
                    if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                        self.show_toast(app, &format!("Could not apply preset: {e}"), None);
                        return;
                    }
                    self.sync_all(app);
                    self.show_toast(
                        app,
                        &format!("Applied preset {}.", preset.name),
                        Some(UndoAction::RestoreConfig {
                            previous: Box::new(prev),
                            label: "previous tuning".to_owned(),
                        }),
                    );
                }
                "export" => self.export_preset_to_user_dest(app, &preset),
                _ => {}
            }
        }
    }

    fn export_preset_to_user_dest(&mut self, app: &BoxonApp, preset: &PortablePreset) {
        let filename = format!("{}.boxon-preset.toml", preset.id);
        let preset_owned = preset.clone();
        let data_dir = self.core.data_dir();
        if self.headless_test_mode {
            let dest_path = data_dir.join("presets").join(filename);
            let tx = self.tx.clone();
            let _ = std::thread::Builder::new()
                .name("boxon-preset-export".to_owned())
                .spawn(move || {
                    let toast = match presets::export_preset(&preset_owned, &dest_path) {
                        Ok(()) => format!("Exported {} to {}.", preset_owned.name, dest_path.display()),
                        Err(e) => format!("Export failed: {e}"),
                    };
                    let _ = tx.send(UiMsg::ActionDone {
                        clear_picker: false,
                        toast: Some(toast),
                    });
                });
            return;
        }
        if app.global::<Mode>().get_shell() == Shell::Leanback {
            self.show_toast(
                app,
                "Folder picker is unavailable in Leanback mode — switch to Desktop shell to export.",
                None,
            );
            return;
        }
        if self.picker_busy {
            return;
        }
        self.picker_busy = true;
        let tx = self.tx.clone();
        let _ = std::thread::Builder::new()
            .name("boxon-picker".to_owned())
            .spawn(move || {
                let toast = desktop::pick_folder("Export preset into folder", Some(&data_dir))
                    .map(|dir| dir.join(filename))
                    .map(|dest_path| match presets::export_preset(&preset_owned, &dest_path) {
                        Ok(()) => {
                            format!("Exported {} to {}.", preset_owned.name, dest_path.display())
                        }
                        Err(e) => format!("Export failed: {e}"),
                    });
                let _ = tx.send(UiMsg::ActionDone {
                    clear_picker: true,
                    toast,
                });
            });
    }

    fn handle_autotune_activate(&mut self, app: &BoxonApp, action: &str) {
        match action {
            "run" => {
                let s = app.global::<AppState>();
                if s.get_autotune_running() {
                    return;
                }
                let goal = if s.get_autotune_index() == 1 {
                    TuneGoal::Visuals30
                } else {
                    TuneGoal::Smoothness60
                };
                s.set_autotune_running(true);
                s.set_autotune_progress(SharedString::from("Starting multi-stage GPU benchmark…"));
                if self.headless_test_mode {
                    let prof = gpu::probe_system_profile(
                        &self
                            .core
                            .hardware
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()),
                        None,
                    );
                    let probe = MeasuredGpuProbe::default();
                    let res = self.core.finalize_measured_auto_tune(&prof, probe, goal);
                    let _ = self.tx.send(UiMsg::AutoTuneDone(Box::new(res)));
                    return;
                }
                let core = Arc::clone(&self.core);
                let tx = self.tx.clone();
                let spawn_res = std::thread::Builder::new()
                    .name("boxon-autotune".to_owned())
                    .spawn(move || {
                        let tx_prog = tx.clone();
                        let res = core.run_measured_auto_tune_with_progress(goal, None, move |msg| {
                            let _ = tx_prog.send(UiMsg::AutoTuneProgress(msg.to_owned()));
                        });
                        let _ = tx.send(UiMsg::AutoTuneDone(Box::new(res)));
                    });
                self.finish_autotune_spawn(app, spawn_res);
            }
            "quick" => {
                let s = app.global::<AppState>();
                if s.get_autotune_running() {
                    return;
                }
                let goal = if s.get_autotune_index() == 1 {
                    TuneGoal::Visuals30
                } else {
                    TuneGoal::Smoothness60
                };
                let res = self.core.run_hardware_quick_check(goal, None);
                let _ = self.tx.send(UiMsg::AutoTuneDone(Box::new(res)));
            }
            "apply" => {
                let sug = self
                    .core
                    .session_suggestion
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(sug) = sug {
                    let prev = self.core.config();
                    let mut cfg = prev.clone();
                    cfg.render_scale = sug.recommended_scale;
                    if let Some(rt) = sug.recommended_rt {
                        cfg.rt_enabled = rt;
                    }
                    if let Some(fps) = sug.recommended_fps_limit {
                        cfg.fps_title_native = fps == 0;
                        cfg.fps_limit = fps;
                    }
                    if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                        self.show_toast(app, &format!("Could not save config: {e}"), None);
                        return;
                    }
                    self.sync_all(app);
                    self.show_toast(
                        app,
                        "Applied session tuning suggestion.",
                        Some(UndoAction::RestoreConfig {
                            previous: Box::new(prev),
                            label: "pre-suggestion tuning".to_owned(),
                        }),
                    );
                }
            }
            "dismiss" => {
                *self
                    .core
                    .session_suggestion
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = None;
                app.global::<AppState>()
                    .set_autotune_suggestion(SharedString::default());
                self.binding.invalidate();
            }
            _ => {}
        }
    }

    fn handle_preflight_banner_activate(&mut self, app: &BoxonApp, action: &str) {
        let hw = self
            .core
            .hardware
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let use_gamescope = self.core.config().use_gamescope;
        let active = select_preflight_banner(&hw, use_gamescope, &self.preflight_dismissed_ids);
        match action {
            "copy-fix" => {
                if let Some(cmd) = active.and_then(|b| b.copy_cmd) {
                    if self.headless_test_mode {
                        self.show_toast(app, &format!("Copied fix command: {cmd}"), None);
                    } else {
                        self.copy_text_to_clipboard(app, cmd, "sysctl fix command");
                    }
                }
            }
            "dismiss" => {
                if let Some(banner) = active {
                    self.preflight_dismissed_ids.insert(banner.id);
                }
                self.sync_preflight_banner(app);
                self.binding.invalidate();
            }
            _ => {}
        }
    }

    fn handle_update_banner_activate(&mut self, app: &BoxonApp, action: &str) {
        match action {
            "restart" => {
                let installed_restart = self
                    .core
                    .update_installed
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|(_, r)| *r);
                if installed_restart {
                    if self.headless_test_mode {
                        self.show_toast(app, "Restart queued (headless).", None);
                        return;
                    }
                    crate::crash::remove_active_session_sentinel(&self.core.data_dir());
                    match relaunch_launcher_pure() {
                        Ok(()) => {
                            self.core.stop_active();
                            let _ = slint::quit_event_loop();
                        }
                        Err(e) => {
                            // INVARIANT (#478): Restore the active-session sentinel if relaunch
                            // fails so the still-running launcher remains protected by crash salvage.
                            crate::crash::write_active_session_sentinel(&self.core.data_dir(), "launcher");
                            self.show_toast(app, &format!("Could not relaunch: {e}"), None);
                        }
                    }
                } else {
                    self.spawn_update_install(app);
                }
            }
            "later" => {
                if let Some(dto) = self
                    .core
                    .update_check
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    dto.skipped = true;
                }
                self.sync_updates_banner(app);
                self.binding.invalidate();
            }
            "whats-new" => self.open_sheet(app, SheetKind::WhatsNew),
            _ => {}
        }
    }

    fn handle_saves_or_import_activate(&mut self, app: &BoxonApp, id: &str) {
        let data_dir = self.core.data_dir();
        let backups_root = data_dir.join("backups");

        if id == "saves.import" {
            self.open_sheet(app, SheetKind::SaveImport);
            return;
        }

        if id == "saves.backup-now" {
            let tx = self.tx.clone();
            let _ = std::thread::Builder::new()
                .name("boxon-save-io".to_owned())
                .spawn(move || {
                    let toast = match saves::backup_all_dated(&data_dir, &backups_root, "manual") {
                        Ok(snap) => format!("Backed up {} save slots.", snap.slot_count),
                        Err(e) => format!("Backup failed: {e}"),
                    };
                    let _ = tx.send(UiMsg::SaveOpDone {
                        sync_saves: true,
                        open_saves_sheet: false,
                        toast,
                    });
                });
            return;
        }

        if let Some(rest) = id.strip_prefix("saves.save.")
            && let Some((key, action)) = rest.rsplit_once('.')
        {
            if let Some(container) = key.strip_prefix("slot:") {
                let container_owned = container.to_owned();
                match action {
                    "primary" => {
                        let tx = self.tx.clone();
                        let _ = std::thread::Builder::new()
                            .name("boxon-save-io".to_owned())
                            .spawn(move || {
                                let label = format!("slot-{container_owned}");
                                let toast = match saves::backup_container_dated(
                                    &data_dir,
                                    &container_owned,
                                    &backups_root,
                                    &label,
                                ) {
                                    Ok(snap) => format!("Backed up {} slot.", snap.slot_count),
                                    Err(e) => format!("Backup failed: {e}"),
                                };
                                let _ = tx.send(UiMsg::SaveOpDone {
                                    sync_saves: true,
                                    open_saves_sheet: false,
                                    toast,
                                });
                            });
                    }
                    "secondary" => {
                        if !self.headless_test_mode
                            && app.global::<Mode>().get_shell() == Shell::Leanback
                        {
                            self.show_toast(
                                app,
                                "Folder picker is unavailable in Leanback mode — switch to Desktop shell to export.",
                                None,
                            );
                            return;
                        }
                        if !self.headless_test_mode {
                            if self.picker_busy {
                                return;
                            }
                            self.picker_busy = true;
                        }
                        let headless = self.headless_test_mode;
                        let tx = self.tx.clone();
                        let _ = std::thread::Builder::new()
                            .name("boxon-picker".to_owned())
                            .spawn(move || {
                                let out_dir = if headless {
                                    Some(data_dir.join("exports").join(&container_owned))
                                } else {
                                    desktop::pick_folder("Export save into folder", Some(&data_dir))
                                        .map(|d| d.join(&container_owned))
                                };
                                let toast = out_dir.map(|dest| {
                                    match saves::export_container(
                                        &data_dir,
                                        &container_owned,
                                        &dest,
                                    ) {
                                        Ok(files) => format!(
                                            "Exported {} files to {}.",
                                            files.len(),
                                            dest.display()
                                        ),
                                        Err(e) => format!("Export failed: {e}"),
                                    }
                                });
                                let _ = tx.send(UiMsg::ActionDone {
                                    clear_picker: !headless,
                                    toast,
                                });
                            });
                    }
                    _ => {}
                }
            } else if let Some(dir_name) = key.strip_prefix("bak:")
                && action == "primary"
            {
                let bak_path = backups_root.join(dir_name);
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-save-io".to_owned())
                    .spawn(move || {
                        let toast =
                            match saves::restore_backup_safe(&data_dir, &bak_path, &backups_root) {
                                Ok((n, _)) => format!("Restored {n} save slots."),
                                Err(e) => format!("Restore failed: {e}"),
                            };
                        let _ = tx.send(UiMsg::SaveOpDone {
                            sync_saves: true,
                            open_saves_sheet: false,
                            toast,
                        });
                    });
            }
            return;
        }

        match id {
            "import.browse" => {
                if self.headless_test_mode {
                    return;
                }
                if app.global::<Mode>().get_shell() == Shell::Leanback {
                    self.show_toast(
                        app,
                        "File picker is unavailable in Leanback mode — enter the path directly.",
                        None,
                    );
                    return;
                }
                if self.picker_busy {
                    return;
                }
                self.picker_busy = true;
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        let picked =
                            desktop::pick_file("Choose file to import", Some(&data_dir));
                        let _ = tx.send(UiMsg::ImportFilePicked(picked));
                    });
            }
            "import.preview" => self.preview_import(app),
            "import.submit" => self.commit_import(app),
            _ => {}
        }
    }

    fn preview_import(&mut self, app: &BoxonApp) {
        let s = app.global::<AppState>();
        let path_str = s.get_input_text().to_string();
        let src = PathBuf::from(path_str.trim());
        match s.get_sheet() {
            SheetKind::PresetImport => {
                let cfg = self.core.config();
                let hw = self
                    .core
                    .hardware
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let prof = gpu::probe_system_profile(&hw, None);
                let rt_ok = self
                    .core
                    .measured_probe
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_none_or(|p| p.rt_supported);
                match presets::import_preset_preview(
                    &src,
                    &cfg,
                    prof.vram_mb,
                    hw.hdr10 != Some(false),
                    rt_ok,
                ) {
                    Ok(prev) => {
                        let mut lines = vec![format!(
                            "Preset: {} ({})",
                            prev.preset.name, prev.preset.summary
                        )];
                        for w in &prev.warnings {
                            lines.push(format!("Warning: {w}"));
                        }
                        if prev.changes.is_empty() {
                            lines.push("No differences from your current tuning.".to_owned());
                        } else {
                            lines.push("Changes against current tuning:".to_owned());
                            for c in &prev.changes {
                                lines.push(format!("- {}: {} -> {}", c.label, c.from, c.to));
                            }
                        }
                        s.set_sheet_body(SharedString::from(lines.join("\n")));
                        self.pending_import_preset = Some((path_str.trim().to_owned(), prev));
                    }
                    Err(e) => {
                        self.pending_import_preset = None;
                        s.set_sheet_body(SharedString::from(format!("Invalid preset: {e}")));
                    }
                }
            }
            SheetKind::SaveImport => {
                let data_dir = self.core.data_dir();
                match saves::inspect_incoming_save(&data_dir, &src) {
                    Ok(plan) => {
                        let warn = if plan.will_overwrite {
                            "Existing slot will be backed up automatically before overwriting."
                        } else {
                            "Creates a new save slot cleanly."
                        };
                        s.set_sheet_body(SharedString::from(format!(
                            "Slot: {} ({})\nTarget: {}/{}\nFormat: {} ({} bytes)\n{}",
                            plan.display_name,
                            plan.source_path.display(),
                            plan.target_container,
                            plan.target_blob,
                            plan.format,
                            plan.payload_len,
                            warn
                        )));
                        self.pending_import_save = Some((path_str.trim().to_owned(), plan));
                    }
                    Err(e) => {
                        self.pending_import_save = None;
                        s.set_sheet_body(SharedString::from(format!("Cannot inspect save: {e}")));
                    }
                }
            }
            _ => {}
        }
    }

    fn commit_import(&mut self, app: &BoxonApp) {
        let s = app.global::<AppState>();
        let current_input = s.get_input_text().trim().to_owned();
        if s.get_sheet() == SheetKind::PresetImport {
            if self
                .pending_import_preset
                .as_ref()
                .is_none_or(|(src, _)| *src != current_input)
            {
                self.pending_import_preset = None;
                self.preview_import(app);
            }
            let Some((_, prev)) = self.pending_import_preset.take() else {
                return;
            };
            match presets::commit_imported_preset(&self.core.config_dir, &prev) {
                Ok(saved) => {
                    let mut cfg = self.core.config();
                    presets::apply_preset(&mut cfg, &saved);
                    if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                        self.show_toast(app, &format!("Could not save config: {e}"), None);
                        return;
                    }
                    self.close_sheet(app);
                    self.sync_all(app);
                    self.show_toast(app, &format!("Imported & applied preset {}.", saved.name), None);
                }
                Err(e) => self.show_toast(app, &format!("Import failed: {e}"), None),
            }
        } else if s.get_sheet() == SheetKind::SaveImport {
            if self
                .pending_import_save
                .as_ref()
                .is_none_or(|(src, _)| *src != current_input)
            {
                self.pending_import_save = None;
                self.preview_import(app);
            }
            let Some((_, plan)) = self.pending_import_save.take() else {
                return;
            };
            let data_dir = self.core.data_dir();
            let backups_root = data_dir.join("backups");
            let tx = self.tx.clone();
            let _ = std::thread::Builder::new()
                .name("boxon-save-io".to_owned())
                .spawn(move || {
                    let (open_saves_sheet, sync_saves, toast) =
                        match saves::import_save_safe(&data_dir, &plan, &backups_root, None) {
                            Ok((ver, _)) => (true, true, format!("Imported save (version {ver}).")),
                            Err(e) => (false, false, format!("Save import failed: {e}")),
                        };
                    let _ = tx.send(UiMsg::SaveOpDone {
                        sync_saves,
                        open_saves_sheet,
                        toast,
                    });
                });
        }
    }

    fn handle_report_activate(&mut self, app: &BoxonApp, id: &str) {
        let s = app.global::<AppState>();
        match id {
            "report.text-edited" => {
                // INVARIANT (#540): Refresh "EXACTLY WHAT WILL BE SENT" live as the user types.
                self.refresh_report_preview(app);
            }
            "report.attach" => {
                if !self.is_game_running() {
                    self.sync_report_attach_availability(app);
                    self.refresh_report_preview(app);
                    return;
                }
                let next = !s.get_report_attach();
                if next {
                    self.report_attach_armed_at = Some(SystemTime::now());
                    if !self.headless_test_mode {
                        let _ = AppCore::trigger_diagnostic_capture();
                    }
                    s.set_report_attach(true);
                } else {
                    self.clear_report_attach_state(app);
                }
                self.refresh_report_preview(app);
            }
            "report.send" => {
                if self.report_sending {
                    return;
                }
                self.report_sending = true;
                let notes = s.get_report_text().to_string();
                let kind = infer_report_kind(&notes);
                let summary = default_report_summary(kind, &notes);
                let attach_requested = s.get_report_attach() && self.is_game_running();
                let armed_at = self.report_attach_armed_at;
                let headless = self.headless_test_mode;
                let snap = self.snapshot_for_telemetry();
                let data_dir = self.core.data_dir();
                let channel = snap.cfg.update_channel.clone();
                let local_report_id = self.pending_local_report_id.clone();
                s.set_report_preview(SharedString::from("Sending problem report..."));
                self.show_toast(app, "Sending problem report...", None);
                // INVARIANT (#376): never run `block_on_http` or screenshot waits on the UI thread.
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-report-send".to_owned())
                    .spawn(move || {
                        let screenshot = if attach_requested && !headless {
                            armed_at.and_then(|ts| {
                                crate::overlay_worker::capture_live_screenshot_since(
                                    ts,
                                    crate::overlay_worker::SCREENSHOT_WAIT_TIMEOUT,
                                )
                            })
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
                            local_report_id.as_deref(),
                            screenshot.as_deref(),
                        )) {
                            Ok(Ok(res)) => Ok(res.report_id),
                            Ok(Err(e)) | Err(e) => Err(e),
                        };
                        let _ = tx.send(UiMsg::ReportSent {
                            attach_requested,
                            screenshot_attached: screenshot.is_some(),
                            result,
                        });
                    });
            }
            "report.save-file" => {
                if !self.headless_test_mode
                    && app.global::<Mode>().get_shell() == Shell::Leanback
                {
                    self.show_toast(
                        app,
                        "Folder picker is unavailable in Leanback mode — switch to Desktop shell to export.",
                        None,
                    );
                    return;
                }
                if !self.headless_test_mode {
                    if self.picker_busy {
                        return;
                    }
                    self.picker_busy = true;
                }
                let notes = s.get_report_text().to_string();
                let kind = infer_report_kind(&notes);
                let summary = default_report_summary(kind, &notes);
                let snap = self.snapshot_for_telemetry();
                let data_dir = self.core.data_dir();
                let channel = snap.cfg.update_channel.clone();
                let local_report_id = self.pending_local_report_id.clone();
                let headless = self.headless_test_mode;
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        let dest_dir = if headless {
                            Some(data_dir.join("reports"))
                        } else {
                            desktop::pick_folder("Save report bundle into folder", Some(&data_dir))
                        };
                        let Some(dir) = dest_dir else {
                            let _ = tx.send(UiMsg::ActionDone {
                                clear_picker: !headless,
                                toast: None,
                            });
                            return;
                        };
                        // INVARIANT (#339, Rule #1): Local export bundles NEVER include screenshots.
                        let res = telemetry::export_report_bundle_pure(
                            &snap,
                            &data_dir,
                            &channel,
                            kind,
                            &summary,
                            &notes,
                            true,
                            true,
                            local_report_id.as_deref(),
                            &dir,
                        )
                        .map(|r| r.path);
                        let _ = tx.send(UiMsg::ReportBundleExported(res));
                    });
            }
            "report.github" => {
                let notes = s.get_report_text().to_string();
                let kind = infer_report_kind(&notes);
                let summary = default_report_summary(kind, &notes);
                let snap = self.snapshot_for_telemetry();
                let data_dir = self.core.data_dir();
                let channel = snap.cfg.update_channel.clone();
                // INVARIANT (#339, Rule #1): Public GitHub issues NEVER include screenshots.
                match telemetry::build_report_draft(
                    &snap,
                    &data_dir,
                    &channel,
                    Some(kind),
                    Some(&summary),
                    Some(&notes),
                    true,
                    true,
                    self.pending_local_report_id.as_deref(),
                ) {
                    Ok(draft) => {
                        if self.headless_test_mode {
                            s.set_report_preview(SharedString::from(draft.github_issue_url));
                            return;
                        }
                        match desktop::open_external_url(&draft.github_issue_url) {
                            Ok(()) => {
                                s.set_report_attach(false);
                                self.close_sheet(app);
                                self.show_toast(app, "Opened pre-filled GitHub issue draft.", None);
                            }
                            Err(e) => self.show_toast(app, &format!("Could not open URL: {e}"), None),
                        }
                    }
                    Err(e) => self.show_toast(app, &format!("Could not build GitHub draft: {e}"), None),
                }
            }
            _ => {
                if let Some(tag) = id.strip_prefix("report.tag.") {
                    let next = apply_report_tag(s.get_report_text().as_str(), tag);
                    s.set_report_text(SharedString::from(next));
                    self.refresh_report_preview(app);
                }
            }
        }
    }

    fn handle_system_dev_or_sheet_button(&mut self, app: &BoxonApp, id: &str) {
        let leanback = app.global::<Mode>().get_shell() == Shell::Leanback;
        match id {
            "system.controllers" => self.open_sheet(app, SheetKind::Controllers),
            "system.keyboard" => self.open_sheet(app, SheetKind::Keyboard),
            "support.report" => {
                self.pending_local_report_id = None;
                let s = app.global::<AppState>();
                if s.get_report_text().trim() == "[Hardware Verification]" {
                    s.set_report_text(SharedString::from(""));
                }
                self.open_sheet(app, SheetKind::ReportProblem);
            }
            "support.help-development" => {
                self.pending_local_report_id = None;
                // INVARIANT (#369, O80): Opens the explicit-consent sanitized report sheet
                // pre-tagged for hardware & performance verification; never uploads silently.
                let s = app.global::<AppState>();
                let next = apply_report_tag(s.get_report_text().as_str(), "hardware");
                s.set_report_text(SharedString::from(next));
                self.open_sheet(app, SheetKind::ReportProblem);
            }
            "support.runtime-install" => {
                if self.core.runtime_installing.load(Ordering::Acquire)
                    || self.runtime_progress.is_some()
                {
                    self.core.cancel_runtime_install();
                    self.show_toast(app, "Cancelling runtime installation...", None);
                } else {
                    self.spawn_runtime_install(app);
                }
            }
            "updates.whats-new" => self.open_sheet(app, SheetKind::WhatsNew),
            "updates.check-now" => {
                let installed_restart = self
                    .core
                    .update_installed
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|(_, r)| *r);
                let can_install = self
                    .core
                    .update_check
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|d| d.update_available && !d.skipped && d.can_self_update);
                if installed_restart {
                    self.handle_update_banner_activate(app, "restart");
                } else if can_install {
                    self.spawn_update_install(app);
                } else if !self.headless_test_mode {
                    self.spawn_update_check(true, true);
                } else {
                    self.show_toast(app, "Update check requested.", None);
                }
            }
            "system.library-folder" | "paths.library" => {
                if self.headless_test_mode || leanback {
                    if id == "system.library-folder" {
                        self.open_sheet(app, SheetKind::StoragePaths);
                    } else {
                        self.pick_and_set_library_folder(app);
                    }
                } else {
                    self.pick_and_set_library_folder(app);
                }
            }
            "system.saves-folder" | "paths.saves" => {
                if id == "system.saves-folder" && (self.headless_test_mode || leanback) {
                    self.open_sheet(app, SheetKind::StoragePaths);
                    return;
                }
                if !self.headless_test_mode && leanback {
                    self.show_toast(
                        app,
                        "Folder picker is unavailable in Leanback mode — switch to Desktop shell to change paths.",
                        None,
                    );
                    return;
                }
                if self.headless_test_mode {
                    let dir = self.core.config_dir.join("data");
                    let _ = self.tx.send(UiMsg::PathPicked {
                        kind: PathPickKind::Saves,
                        path: Some(dir),
                    });
                    return;
                }
                if self.picker_busy {
                    return;
                }
                self.picker_busy = true;
                let start = self.core.data_dir();
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        let picked =
                            desktop::pick_folder("Choose saves & data folder", Some(&start));
                        let _ = tx.send(UiMsg::PathPicked {
                            kind: PathPickKind::Saves,
                            path: picked,
                        });
                    });
            }
            "system.cache-folder" | "paths.cache" => {
                if id == "system.cache-folder" && (self.headless_test_mode || leanback) {
                    self.open_sheet(app, SheetKind::StoragePaths);
                    return;
                }
                if !self.headless_test_mode && leanback {
                    self.show_toast(
                        app,
                        "Folder picker is unavailable in Leanback mode — switch to Desktop shell to change paths.",
                        None,
                    );
                    return;
                }
                if self.headless_test_mode {
                    let dir = self.core.config_dir.join("cache");
                    let _ = self.tx.send(UiMsg::PathPicked {
                        kind: PathPickKind::Cache,
                        path: Some(dir),
                    });
                    return;
                }
                if self.picker_busy {
                    return;
                }
                self.picker_busy = true;
                let start = self.core.cache_dir();
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        let picked =
                            desktop::pick_folder("Choose shader cache folder", Some(&start));
                        let _ = tx.send(UiMsg::PathPicked {
                            kind: PathPickKind::Cache,
                            path: picked,
                        });
                    });
            }
            "paths.open-data" => {
                if !self.headless_test_mode
                    && let Err(e) = desktop::open_in_file_manager(&self.core.data_dir())
                {
                    self.show_toast(app, &format!("Could not open data folder: {e}"), None);
                }
            }
            "dev.session-log" => {
                let dir = ensure_live_log_dir().unwrap_or_else(|_| live_log_dir());
                if !self.headless_test_mode {
                    if let Err(e) = desktop::open_in_file_manager(&dir) {
                        self.show_toast(app, &format!("Could not open log folder: {e}"), None);
                    }
                } else {
                    self.show_toast(app, &format!("Session logs in {}.", dir.display()), None);
                }
            }
            "dev.frame-trace" => match AppCore::trigger_diagnostic_capture() {
                Ok(msg) => self.show_toast(app, &msg, None),
                Err(e) => self.show_toast(app, &e, None),
            },
            "dev.copy-diagnostics" => {
                let diag = self.core.build_diagnostics();
                self.open_sheet(app, SheetKind::Diagnostics);
                self.copy_text_to_clipboard(app, &diag, "diagnostics");
            }
            "dev.binary-path" | "paths.runtime" => {
                if id == "dev.binary-path" && (self.headless_test_mode || leanback) {
                    self.open_sheet(app, SheetKind::StoragePaths);
                    return;
                }
                if !self.headless_test_mode && leanback {
                    self.show_toast(
                        app,
                        "File picker is unavailable in Leanback mode — switch to Desktop shell to change paths.",
                        None,
                    );
                    return;
                }
                if self.headless_test_mode {
                    let dir = self.core.config_dir.join("runtime");
                    let _ = self.tx.send(UiMsg::PathPicked {
                        kind: PathPickKind::Runtime,
                        path: Some(dir),
                    });
                    return;
                }
                if self.picker_busy {
                    return;
                }
                self.picker_busy = true;
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        // INVARIANT (#538): Pick the runtime executable file (`boxon-release.exe`)
                        // rather than a folder so `RuntimeProbe::find_runtime_for_mode` succeeds.
                        let picked = desktop::pick_file(
                            "Choose custom Boxon runtime (boxon-release.exe)",
                            None,
                        );
                        let _ = tx.send(UiMsg::PathPicked {
                            kind: PathPickKind::Runtime,
                            path: picked,
                        });
                    });
            }
            "dev.wine-path" | "paths.wine" => {
                if id == "dev.wine-path" && (self.headless_test_mode || leanback) {
                    self.open_sheet(app, SheetKind::StoragePaths);
                    return;
                }
                if !self.headless_test_mode && leanback {
                    self.show_toast(
                        app,
                        "File picker is unavailable in Leanback mode — switch to Desktop shell to change paths.",
                        None,
                    );
                    return;
                }
                if self.headless_test_mode {
                    let bin = self.core.config_dir.join("wine");
                    let _ = self.tx.send(UiMsg::PathPicked {
                        kind: PathPickKind::Wine,
                        path: Some(bin),
                    });
                    return;
                }
                if self.picker_busy {
                    return;
                }
                self.picker_busy = true;
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-picker".to_owned())
                    .spawn(move || {
                        let picked =
                            desktop::pick_file("Choose custom wine / proton binary", None);
                        let _ = tx.send(UiMsg::PathPicked {
                            kind: PathPickKind::Wine,
                            path: picked,
                        });
                    });
            }
            "dev.extra-args" => {
                // INVARIANT (#540): Open a real text-input sheet pre-populated with formatted
                // `cfg.extra_args` instead of a destructive `--verbose` toggle.
                self.open_sheet(app, SheetKind::ExtraArgs);
            }
            "dev.extra-args.save" => {
                let raw = app.global::<AppState>().get_input_text().to_string();
                let parsed = match parse_extra_args(&raw) {
                    Ok(v) => v,
                    Err(e) => {
                        self.show_toast(app, &e, None);
                        return;
                    }
                };
                let mut cfg = self.core.config();
                cfg.extra_args = parsed;
                let msg = if cfg.extra_args.is_empty() {
                    "Cleared extra launch arguments.".to_owned()
                } else {
                    format!("Saved {} extra launch argument(s).", cfg.extra_args.len())
                };
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(app, &format!("Could not save config: {e}"), None);
                    return;
                }
                self.sync_system(app);
                self.open_sheet(app, SheetKind::None);
                self.show_toast(app, &msg, None);
            }
            "dev.extra-args.clear" => {
                let mut cfg = self.core.config();
                cfg.extra_args.clear();
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(app, &format!("Could not save config: {e}"), None);
                    return;
                }
                app.global::<AppState>()
                    .set_input_text(SharedString::default());
                self.sync_system(app);
                self.open_sheet(app, SheetKind::None);
                self.show_toast(app, "Cleared extra launch arguments.", None);
            }
            "ctrl.detect" => {
                if !self.headless_test_mode {
                    let _ = self.gamepad.poll_events();
                    self.refresh_detected_devices();
                    if !self.user_picked_controller_profile
                        && let Some(fam) =
                            self.effective_slot0_family().filter(|f| *f != Family::Generic)
                    {
                        self.active_controller_profile = fam.id().to_owned();
                    }
                    self.sync_mode(app);
                    self.sync_system(app);
                    self.sync_controllers_sheet(app);
                    self.binding.invalidate();
                }
                let msg = if self.sysfs_devices.is_empty() {
                    "No controller connected.".to_owned()
                } else {
                    let summary: Vec<String> = self
                        .sysfs_devices
                        .iter()
                        .map(|d| {
                            let name = device_display_label(d);
                            let bus = device_bus_label(d.bus);
                            if !d.vendor.is_empty() && !d.product.is_empty() {
                                format!("{name} ({}:{} · {bus})", d.vendor, d.product)
                            } else {
                                format!("{name} ({bus})")
                            }
                        })
                        .collect();
                    format!("Detected: {}", summary.join(", "))
                };
                self.show_toast(app, &msg, None);
            }
            _ => {}
        }
    }

    fn handle_hold_confirmed(&mut self, id: &str) {
        let Some(app) = self.app_weak.upgrade() else {
            return;
        };
        if id == "preset.modified.delete" {
            let prev = self.core.config();
            let presets_list = load_presets_or_builtin(&self.core);
            let target = presets_list
                .iter()
                .find(|p| p.id == prev.active_preset_id)
                .or_else(|| presets_list.first())
                .cloned();
            if let Some(preset) = target {
                let mut cfg = prev.clone();
                presets::apply_preset(&mut cfg, &preset);
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(&app, &format!("Revert failed: {e}"), None);
                    return;
                }
                self.sync_all(&app);
                self.show_toast(
                    &app,
                    &format!("Reverted modifications back to {}.", preset.name),
                    Some(UndoAction::RestoreConfig {
                        previous: Box::new(prev),
                        label: "custom changes".to_owned(),
                    }),
                );
            }
            return;
        }
        if let Some(rest) = id.strip_prefix("preset.")
            && let Some(pid) = rest.strip_suffix(".delete")
        {
            match presets::delete_user_preset(&self.core.config_dir, pid) {
                Ok(removed) => {
                    let name = removed.name.clone();
                    self.sync_all(&app);
                    self.show_toast(
                        &app,
                        &format!("Deleted preset {name}."),
                        Some(UndoAction::RestorePreset(Box::new(removed))),
                    );
                }
                Err(e) => self.show_toast(&app, &format!("Could not delete preset: {e}"), None),
            }
            return;
        }
        if let Some(rest) = id.strip_prefix("saves.save.bak:")
            && let Some(dir_name) = rest.strip_suffix(".delete")
        {
            let target = self.core.data_dir().join("backups").join(dir_name);
            let tx = self.tx.clone();
            let _ = std::thread::Builder::new()
                .name("boxon-save-io".to_owned())
                .spawn(move || {
                    let toast = match std::fs::remove_dir_all(&target) {
                        Ok(()) => "Deleted backup snapshot.".to_owned(),
                        Err(e) => format!("Could not delete backup: {e}"),
                    };
                    let _ = tx.send(UiMsg::SaveOpDone {
                        sync_saves: true,
                        open_saves_sheet: false,
                        toast,
                    });
                });
            return;
        }
        match id {
            "system.clear-shader-cache" => {
                let core = Arc::clone(&self.core);
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-cache-clear".to_owned())
                    .spawn(move || {
                        let res = core.clear_shader_cache().map(|(f, b, _)| (f, b));
                        let _ = tx.send(UiMsg::ShaderCacheCleared(res));
                    });
            }
            "updates.rollback" => {
                let core = Arc::clone(&self.core);
                let tx = self.tx.clone();
                let _ = std::thread::Builder::new()
                    .name("boxon-update-rollback".to_owned())
                    .spawn(move || {
                        let res = core.rollback_update_sync();
                        let _ = tx.send(UiMsg::UpdateRolledBack(res));
                    });
            }
            "ov.reset" => {
                if let Some(title) = self.core.selected_title() {
                    if let Err(e) =
                        reset_title_override(&self.core.config_dir.join("titles"), &title.title_id)
                    {
                        self.show_toast(&app, &format!("Could not reset title overrides: {e}"), None);
                        return;
                    }
                    self.sync_title_overrides_sheet(&app);
                    self.show_toast(&app, "Reset title overrides.", None);
                }
            }
            "ctrl.reset-profile" => {
                let mut cfg = self.core.config();
                let res = controllers::controllers_edit(
                    cfg.controller.clone(),
                    self.active_controller_profile.clone(),
                    CtrlEditOp::ResetProfile,
                );
                cfg.controller = res.settings;
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(&app, &format!("Could not save config: {e}"), None);
                    return;
                }
                self.sync_controllers_sheet(&app);
                self.show_toast(&app, "Reset controller profile.", None);
            }
            "keys.reset-all" => {
                let mut cfg = self.core.config();
                let preset = boxon_core::key_bindings::BindingPreset::parse(&cfg.key_preset);
                let res = keys::edit_with_preset(
                    &cfg.key_bindings,
                    &cfg.key_layout,
                    preset,
                    &Default::default(),
                    &KeyEditOp::ResetAll,
                );
                cfg.key_bindings = res.overrides;
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(&app, &format!("Could not save config: {e}"), None);
                    return;
                }
                self.sync_keyboard_sheet(&app);
                self.show_toast(&app, "Reset all key bindings.", None);
            }
            "paths.clear-custom" => {
                let mut cfg = self.core.config();
                cfg.runtime_path.clear();
                cfg.wine_path.clear();
                cfg.extra_args.clear();
                if let Err(e) = self.core.save_and_sync_overlay(cfg) {
                    self.show_toast(&app, &format!("Could not save config: {e}"), None);
                    return;
                }
                self.core.refresh_runtime_status();
                self.sync_runtime_banner(&app);
                self.sync_preflight_banner(&app);
                self.sync_system(&app);
                self.sync_storage_paths_sheet(&app);
                self.show_toast(&app, "Cleared custom tool paths and extra args.", None);
            }
            _ => {}
        }
    }

    fn copy_text_to_clipboard(&mut self, app: &BoxonApp, text: &str, label: &str) {
        if self.headless_test_mode {
            self.show_toast(app, &format!("Copied {label} to clipboard."), None);
            return;
        }
        match copy_with_persistent_clipboard(
            &mut self.clipboard,
            arboard::Clipboard::new,
            |cb, value| cb.set_text(value.to_owned()),
            text,
        ) {
            Ok(()) => self.show_toast(app, &format!("Copied {label} to clipboard."), None),
            Err(e) => self.show_toast(app, &format!("Clipboard unavailable: {e}"), None),
        }
    }

    // INVARIANT (#385): Never drop thread-spawn errors with `.ok()`; reset running flags and
    // surface a toast so Auto-Tune and update actions cannot get stuck in an in-progress state.
    fn finish_autotune_spawn<T>(&mut self, app: &BoxonApp, res: std::io::Result<T>) {
        if let Err(e) = res {
            let s = app.global::<AppState>();
            s.set_autotune_running(false);
            s.set_autotune_progress(SharedString::default());
            self.show_toast(app, &format!("Could not start Auto-Tune: {e}"), None);
        }
    }

    fn finish_update_check_spawn<T>(
        &mut self,
        user_initiated: bool,
        res: std::io::Result<T>,
    ) {
        if let Err(e) = res
            && user_initiated
            && let Some(app) = self.app_weak.upgrade()
        {
            self.show_toast(&app, &format!("Could not start update check: {e}"), None);
        }
    }

    fn finish_update_install_spawn<T>(&mut self, app: &BoxonApp, res: std::io::Result<T>) {
        match res {
            Ok(_) => self.show_toast(app, "Downloading verified release…", None),
            Err(e) => self.show_toast(app, &format!("Could not start update download: {e}"), None),
        }
    }

    fn spawn_update_check(&mut self, force: bool, user_initiated: bool) {
        self.last_check_user_initiated = user_initiated;
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        let spawn_res = std::thread::Builder::new()
            .name("boxon-update-check".to_owned())
            .spawn(move || {
                let result = core.check_updates_sync(force);
                let _ = tx.send(UiMsg::UpdateChecked {
                    result,
                    user_initiated,
                });
            });
        self.finish_update_check_spawn(user_initiated, spawn_res);
    }

    fn spawn_update_install(&mut self, app: &BoxonApp) {
        if self.headless_test_mode {
            self.show_toast(app, "Update install skipped in headless test mode.", None);
            return;
        }
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        let spawn_res = std::thread::Builder::new()
            .name("boxon-update-install".to_owned())
            .spawn(move || {
                let progress_tx = tx.clone();
                let result = core.install_update_sync(move |ev| {
                    let _ = progress_tx.send(UiMsg::UpdateProgress(ev));
                });
                let _ = tx.send(UiMsg::UpdateInstalled(result));
            });
        self.finish_update_install_spawn(app, spawn_res);
    }

    fn handle_runtime_banner_activate(&mut self, app: &BoxonApp, action: &str) {
        match action {
            "install" => self.spawn_runtime_install(app),
            "cancel" => {
                self.core.cancel_runtime_install();
                self.show_toast(app, "Cancelling runtime installation...", None);
            }
            _ => {}
        }
    }

    fn spawn_runtime_install(&mut self, app: &BoxonApp) {
        // INVARIANT (#466): Reject duplicate concurrent `runtime.install` activations
        // before overwriting `runtime_progress` or spawning a worker thread, so a
        // racing activation cannot wipe the active progress bar via `UiMsg::RuntimeInstalled`.
        if self.runtime_progress.is_some()
            || self.core.runtime_installing.load(Ordering::Acquire)
        {
            self.show_toast(app, "Runtime installation is already in progress.", None);
            return;
        }
        if self.headless_test_mode {
            self.show_toast(app, "Runtime install skipped in headless test mode.", None);
            return;
        }
        let core = Arc::clone(&self.core);
        let tx = self.tx.clone();
        self.runtime_progress = Some(RuntimeInstallProgress {
            phase: RuntimeInstallPhase::Checking,
            fraction: 0.02,
            message: "Checking latest Boxon runtime release...".to_owned(),
        });
        self.sync_runtime_banner(app);
        self.sync_system(app);
        let spawn_res = std::thread::Builder::new()
            .name("boxon-runtime-install".to_owned())
            .spawn(move || {
                let progress_tx = tx.clone();
                let result = core.install_managed_runtime_sync(move |ev| {
                    let _ = progress_tx.send(UiMsg::RuntimeInstallProgress(ev));
                });
                let _ = tx.send(UiMsg::RuntimeInstalled(result));
            });
        match spawn_res {
            Ok(_) => self.show_toast(app, "Downloading verified Boxon runtime...", None),
            Err(e) => {
                self.runtime_progress = None;
                self.sync_runtime_banner(app);
                self.sync_system(app);
                self.show_toast(app, &format!("Could not start runtime install: {e}"), None);
            }
        }
    }
}

fn load_presets_or_builtin(core: &AppCore) -> Vec<PortablePreset> {
    let mut list = presets::list_presets(&core.config_dir).unwrap_or_default();
    if list.is_empty() {
        list = presets::built_in_presets();
    }
    list
}

fn set_sel(item: &mut SettingItem, labels: &[&str], idx: usize) {
    let clamped = idx.min(labels.len().saturating_sub(1));
    item.index = clamped as i32;
    item.count = labels.len() as i32;
    item.value_label = SharedString::from(labels.get(clamped).copied().unwrap_or_default());
}

fn nearest_u32_idx(values: &[u32], cur: u32) -> usize {
    values
        .iter()
        .enumerate()
        .min_by_key(|(_, v)| v.abs_diff(cur))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn nearest_f32_idx(values: &[f32], cur: f32) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - cur).abs().total_cmp(&(*b - cur).abs()))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn apply_hw_check(item: &mut SettingItem, checks: &[gpu::SetupHealthCheck], needle: &str) {
    if let Some(c) = checks.iter().find(|c| c.id.contains(needle)) {
        item.value_label = SharedString::from(if c.ok { "Ready" } else { "Needs attention" });
        item.consequence = SharedString::from(c.why.as_str());
        item.tone = if c.ok {
            StatusTone::Ok
        } else {
            StatusTone::Info
        };
    }
}

/// Writes `text` using a lazily created, long-lived clipboard handle stored in `slot`.
///
/// Keeping the handle alive in `slot` preserves X11/Wayland selection ownership after copy
/// completes (#384). If a cached handle fails (for example after a display reconnect), it is
/// dropped and recreated once.
fn copy_with_persistent_clipboard<C, E>(
    slot: &mut Option<C>,
    mut create: impl FnMut() -> Result<C, E>,
    mut set_text: impl FnMut(&mut C, &str) -> Result<(), E>,
    text: &str,
) -> Result<(), E> {
    if let Some(cb) = slot.as_mut() {
        if set_text(cb, text).is_ok() {
            return Ok(());
        }
        *slot = None;
    }
    let mut cb = create()?;
    set_text(&mut cb, text)?;
    *slot = Some(cb);
    Ok(())
}

/// Maps `cfg.gpu_selector` to the 0-based choice index for `system.graphics-card`
/// (`0` = Automatic, `1..=gpus.len()` = detected adapter), accepting adapter selector,
/// adapter name, or a legacy numeric index (`"0"`, `"1"`, ...) from the removed `dev.raw-gpu`
/// control (#385).
fn gpu_selector_choice_index(gpus: &[crate::gpu::DetectedGpu], selector: &str) -> usize {
    let trimmed = selector.trim();
    if trimmed.is_empty() {
        return 0;
    }
    if let Some(pos) = gpus
        .iter()
        .position(|g| g.selector.eq_ignore_ascii_case(trimmed) || g.name.eq_ignore_ascii_case(trimmed))
    {
        return pos + 1;
    }
    if let Ok(idx) = trimmed.parse::<usize>()
        && idx < gpus.len()
    {
        return idx + 1;
    }
    0
}

/// Parses shell-like launch arguments (`dev.extra-args` editor, `#540`).
///
/// Supports whitespace-delimited tokens, single-quoted literal segments (`'...'`), double-quoted
/// segments (`"..."` with `\"` and `\\` escapes), and rejects unclosed quotes with an error so
/// malformed edits never silently corrupt `cfg.extra_args`.
pub(crate) fn parse_extra_args(raw: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                } else {
                    cur.push(c);
                }
            }
            Some('"') => {
                if c == '"' {
                    quote = None;
                } else if c == '\\' {
                    if let Some(&next) = chars.peek()
                        && (next == '"' || next == '\\')
                    {
                        cur.push(chars.next().unwrap());
                    } else {
                        cur.push(c);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                _ => {
                    cur.push(c);
                    in_token = true;
                }
            },
            Some(_) => unreachable!(),
        }
    }
    if quote.is_some() {
        return Err("Unclosed quote in extra launch arguments.".to_owned());
    }
    if in_token {
        out.push(cur);
    }
    Ok(out)
}

/// Formats `cfg.extra_args` into a round-trippable shell-like string for [`SheetKind::ExtraArgs`].
pub(crate) fn format_extra_args(args: &[String]) -> String {
    args.iter()
        .map(|arg| {
            let needs_quotes = arg.is_empty()
                || arg
                    .chars()
                    .any(|c| c.is_whitespace() || c == '\'' || c == '"' || c == '\\');
            if !needs_quotes {
                arg.clone()
            } else {
                let mut quoted = String::with_capacity(arg.len() + 2);
                quoted.push('"');
                for c in arg.chars() {
                    if c == '"' || c == '\\' {
                        quoted.push('\\');
                    }
                    quoted.push(c);
                }
                quoted.push('"');
                quoted
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use boxon_ui::SettingKind;
    use boxon_ui::model::overlay_items;
    use boxon_ui::overlay_host::install_headless_platform;
    use std::collections::BTreeSet;

    #[test]
    fn every_tune_system_and_overlay_row_id_is_wired_end_to_end() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));

        let app_state = app.global::<AppState>();
        app_state.invoke_toggle_section(SharedString::from("advanced"));

        let mut tested = BTreeSet::new();
        let all_sections = tune_sections(TuneOptions {
            windowed: true,
            hdr: true,
        })
        .into_iter()
        .chain(system_sections(SystemOptions {
            leanback: false,
            system_package: false,
            developer: true,
        }));

        for sec in all_sections {
            for item in sec.items.iter() {
                let id = item.id.as_str();
                match item.kind {
                    SettingKind::Readout => {
                        assert!(
                            matches!(
                                id,
                                "tune.performance"
                                    | "tune.shaders"
                                    | "updates.installed"
                                    | "updates.status"
                                    | "support.vulkan"
                                    | "support.wine"
                                    | "support.gamepad"
                            ),
                            "unexpected unhandled readout id {id}"
                        );
                    }
                    SettingKind::Selector | SettingKind::Toggle => {
                        let before = core.config();
                        app_state.invoke_step(SharedString::from(id), 1);
                        let after = core.config();
                        // graphics-card with empty detected GPU list is legitimately a no-op;
                        // system.gamescope is disabled when gamescope is not installed (#538).
                        let expect_noop = id == "system.graphics-card"
                            || (id == "system.gamescope" && !crate::runner::gamescope_available());
                        if !expect_noop {
                            assert_ne!(
                                before, after,
                                "interactive selector/toggle {id} did not persist any GlobalConfig change"
                            );
                        }
                        if id == "system.layout" {
                            // Revert back to Desktop so system.appearance stays enabled.
                            app_state.invoke_step(SharedString::from(id), -1);
                        }
                    }
                    SettingKind::Button => {
                        app_state.invoke_activate(SharedString::from(id));
                        if app_state.get_sheet() != SheetKind::None {
                            app_state.invoke_close_sheet();
                        }
                    }
                    SettingKind::Hold => {
                        app_state.invoke_hold_confirmed(SharedString::from(id));
                    }
                }
                tested.insert(id.to_owned());
            }
        }

        // Verify all overlay row IDs match the documented Quick Menu contract handled by overlay_worker.
        let expected_overlay: BTreeSet<&str> = [
            "overlay.preset",
            "overlay.fps-limit",
            "overlay.dynamic-governor",
            "overlay.menu-brightness",
            "overlay.vibration",
            "overlay.mouse-camera",
            "overlay.mouse-sens",
            "overlay.mouse-ads-scale",
            "overlay.mouse-invert-y",
            "overlay.sprint-mode",
            "overlay.control-legend",
        ]
        .into_iter()
        .collect();
        let actual_overlay: BTreeSet<String> = overlay_items()
            .into_iter()
            .map(|item| item.id.to_string())
            .collect();
        for id in &actual_overlay {
            assert!(
                expected_overlay.contains(id.as_str()),
                "overlay row {id} missing from overlay_worker dispatch"
            );
        }
        ctrl.drive_pending();
        assert!(tested.contains("tune.console-profile"));
        assert!(tested.contains("dev.mip-drop"));
    }

    #[test]
    fn canonical_locked_profile_labels_match_locked_profile_invariant() {
        let builtins = presets::built_in_presets();
        for id in ["series-s", "series-x", "whiskey"] {
            let preset = builtins
                .iter()
                .find(|p| p.id == id)
                .unwrap_or_else(|| panic!("missing built-in {id}"));
            let mut cfg = GlobalConfig::default();
            presets::apply_preset(&mut cfg, preset);
            assert_eq!(cfg.locked_profile(), Some(id));
            let summary = canonical_profile_summary(id).expect("canonical summary present");
            assert!(!summary.is_empty());
        }
    }

    #[test]
    fn prompt_style_nintendo_swap_and_controller_bindings_wire_end_to_end() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let _ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(boxon_ui::Shell::Leanback));

        // DualShock 4 on Auto resolves PlayStation glyphs without Nintendo swap.
        assert_eq!(
            resolve_ui_prompt_style(PromptStyle::Auto, true, Some(Family::DualShock4)),
            (PromptStyle::PlayStation, UiPromptStyle::Playstation, false)
        );
        // Switch Pro with nintendo_labels=true resolves Nintendo glyphs + A/B confirm swap.
        assert_eq!(
            resolve_ui_prompt_style(PromptStyle::Auto, true, Some(Family::SwitchPro)),
            (PromptStyle::Nintendo, UiPromptStyle::Nintendo, true)
        );
        // Manual override to PlayStation overrides Switch Pro and clears Nintendo swap.
        assert_eq!(
            resolve_ui_prompt_style(PromptStyle::PlayStation, true, Some(Family::SwitchPro)),
            (PromptStyle::PlayStation, UiPromptStyle::Playstation, false)
        );
        assert_eq!(map_pad_button(PadButton::B, true), Some(NavInput::Confirm));
        assert_eq!(map_pad_button(PadButton::A, true), Some(NavInput::Back));
        assert_eq!(map_pad_button(PadButton::Guide, false), Some(NavInput::Guide));

        // Opening Controllers sheet renders all three sections + button binding rows and persists rebinds.
        let s = app.global::<AppState>();
        s.invoke_open_sheet(SheetKind::Controllers);
        let section_ids: Vec<String> = s
            .get_sheet_sections()
            .iter()
            .map(|sec| sec.id.to_string())
            .collect();
        assert_eq!(
            section_ids,
            ["connected-controllers", "controllers", "controller-bindings"]
        );

        let before = core.config();
        s.invoke_step(SharedString::from("ctrl.bind.touchpad"), 1);
        let after = core.config();
        assert_ne!(before, after, "stepping ctrl.bind.touchpad must persist binding");
    }

    #[test]
    fn every_focus_anchor_activate_and_pad_tick_runs_without_reentrant_borrow_drop() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Leanback));

        let mode = app.global::<Mode>();
        assert!(mode.get_gamepad_nav(), "Leanback starts with gamepad_nav on");
        assert!(
            mode.get_keyboard_nav(),
            "Leanback starts with the focus ring visible"
        );

        let s = app.global::<AppState>();
        // Mark runtime installed so step 2 exercises the empty-library CTA rather than
        // the missing-runtime install CTA (covered by `runtime_primary_activate_duplicate_guard_and_path_refresh_466`).
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::ManagedBoxon {
            runner_path: PathBuf::from("/home/u/.local/share/boxon-proton/proton-custom/proton"),
            version: Some("v0.1.0-r24".to_owned()),
        };
        ctrl.inner.borrow().sync_runtime_banner(&app);

        // Running tick_frame directly proves poll_step drops RefMut before NavBinding dispatches.
        tick_frame(&ctrl.inner);

        // 1. Guide via simulate_pad_inputs opens AND populates Controllers sheet without BorrowMutError.
        ctrl.simulate_pad_inputs(&[NavInput::Guide], Duration::from_millis(16));
        assert_eq!(s.get_sheet(), SheetKind::Controllers);
        assert_eq!(s.get_sheet_title().as_str(), "Controllers");
        assert_eq!(s.get_sheet_sections().row_count(), 3);

        // NavInput::Back closes and clears sheet; pump once to finish the phase-2 rebuild resettle.
        ctrl.simulate_pad_inputs(&[NavInput::Back], Duration::from_millis(16));
        assert_eq!(s.get_sheet(), SheetKind::None);
        assert_eq!(s.get_sheet_sections().row_count(), 0);
        ctrl.simulate_pad_inputs(&[], Duration::from_millis(16));

        // 2. Confirm on focused "library.primary" fires handle_activate end-to-end inside dispatch.
        app.global::<Focus>().invoke_report(
            SharedString::from("library.primary"),
            40.0,
            200.0,
            160.0,
            40.0,
            boxon_ui::NodeKind::Button,
            true,
        );
        {
            let st = ctrl.inner.borrow();
            st.binding.engine().borrow_mut().request_focus("library.primary");
        }
        ctrl.simulate_pad_inputs(&[NavInput::Confirm], Duration::from_millis(16));
        assert!(s.get_toast_shown());
        assert_eq!(
            s.get_toast_message().as_str(),
            "Pick a Library folder with games first."
        );

        // 3. Every FocusAnchor activate node reaches its route, populated sheet, section, or config.
        s.invoke_activate(SharedString::from("tab.tune"));
        assert_eq!(s.get_route(), UiRoute::Tune);

        s.invoke_activate(SharedString::from("section.advanced"));
        assert!(
            s.get_tune_sections()
                .iter()
                .find(|sec| sec.id == "advanced")
                .expect("advanced section")
                .open
        );

        s.invoke_activate(SharedString::from("preset.import"));
        assert_eq!(s.get_sheet(), SheetKind::PresetImport);
        assert_eq!(s.get_sheet_title().as_str(), "Import preset");
        s.invoke_activate(SharedString::from("sheet.close"));
        assert_eq!(s.get_sheet(), SheetKind::None);

        s.invoke_activate(SharedString::from("tab.library"));
        assert_eq!(s.get_route(), UiRoute::Library);

        s.invoke_activate(SharedString::from("library.saves"));
        assert_eq!(s.get_sheet(), SheetKind::Saves);
        assert_eq!(s.get_sheet_title().as_str(), "Saves & backups");

        s.invoke_activate(SharedString::from("saves.import"));
        assert_eq!(s.get_sheet(), SheetKind::SaveImport);
        assert_eq!(s.get_sheet_title().as_str(), "Import save");

        s.invoke_activate(SharedString::from("library.overrides"));
        assert_eq!(s.get_sheet(), SheetKind::TitleOverrides);
        assert!(s.get_sheet_sections().row_count() > 0);
        s.invoke_activate(SharedString::from("sheet.close"));

        s.invoke_activate(SharedString::from("update.whats-new"));
        assert_eq!(s.get_sheet(), SheetKind::WhatsNew);
        assert_eq!(s.get_sheet_title().as_str(), "What's new");
        s.invoke_activate(SharedString::from("sheet.close"));

        s.invoke_activate(SharedString::from("library.presets"));
        assert_eq!(s.get_route(), UiRoute::Tune);

        s.invoke_activate(SharedString::from("tab.system"));
        assert_eq!(s.get_route(), UiRoute::System);

        s.invoke_activate(SharedString::from("system.controllers"));
        assert_eq!(s.get_sheet(), SheetKind::Controllers);
        assert_eq!(s.get_sheet_sections().row_count(), 3);

        // Selector activation steps +1 without needing Left/Right.
        let before_prompt = core.config().controller.prompt_style;
        s.invoke_activate(SharedString::from("ctrl.prompt-style"));
        assert_ne!(core.config().controller.prompt_style, before_prompt);

        let before_fps = (core.config().fps_title_native, core.config().fps_limit);
        s.invoke_activate(SharedString::from("tune.fps-limit"));
        assert_ne!(
            (core.config().fps_title_native, core.config().fps_limit),
            before_fps
        );
    }

    #[test]
    fn warm_progress_burst_coalesces_and_stays_under_16ms_377() {
        let _ = install_headless_platform();
        let tmp = tempfile::tempdir().unwrap();
        let cfg_dir = tmp.path().join("cfg");
        let lib_dir = tmp.path().join("library");
        std::fs::create_dir_all(&lib_dir).unwrap();

        let mut entries = Vec::new();
        for idx in 0..25 {
            let root = lib_dir.join(format!("title-{idx:02}"));
            std::fs::create_dir_all(&root).unwrap();
            for f in 0..8 {
                std::fs::write(root.join(format!("asset-{f}.bin")), b"x").unwrap();
            }
            entries.push(crate::library::TitleEntry {
                title_id: format!("title-{idx:02}"),
                display_name: format!("Sample Title {idx:02}"),
                root_dir: root,
                executable: None,
                version: String::new(),
                manifest_path: PathBuf::new(),
                splash_image: None,
                cover_image: None,
                warnings: Vec::new(),
            });
        }

        let core = Arc::new(AppCore::new_with_dirs(cfg_dir, true));
        *core.report.lock().unwrap() = crate::library::DiscoveryReport {
            entries,
            skipped: Vec::new(),
        };
        *core.selected_title_id.lock().unwrap() = Some("title-00".to_owned());
        *core.launch_state.lock().unwrap() = LaunchStatus::Warming;
        {
            let mut wp = core.warm_progress.lock().unwrap();
            wp.files_total = 1;
            wp.shaders_total = 1000;
            wp.shaders_done = 625;
        }

        let (app, _window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);

        // Reset counter after initial attach sync, then burst 1,000 WarmProgressChanged events.
        ctrl.inner.borrow().library_sync_count.set(0);
        {
            let tx = ctrl.inner.borrow().tx.clone();
            for _ in 0..1000 {
                tx.send(UiMsg::Session(SessionEvent::WarmProgressChanged))
                    .unwrap();
            }
        }
        let t0 = Instant::now();
        ctrl.inner.borrow_mut().drain_messages();
        let elapsed = t0.elapsed();

        assert_eq!(
            ctrl.inner.borrow().library_sync_count.get(),
            0,
            "WarmProgressChanged burst must update only hero-progress without calling sync_library"
        );
        let s = app.global::<AppState>();
        assert_eq!(s.get_hero_shader(), ShaderState::Preparing);
        assert!((s.get_hero_progress() - 0.625).abs() < 1e-4);
        assert!(
            elapsed < Duration::from_millis(16),
            "draining 1,000 WarmProgressChanged messages took {elapsed:?}, expected < 16 ms"
        );

        // Mixed burst of 1,000 WarmProgressChanged + 10 LaunchStatusChanged causes at most 1 sync_library.
        ctrl.inner.borrow().library_sync_count.set(0);
        {
            let tx = ctrl.inner.borrow().tx.clone();
            for _ in 0..10 {
                tx.send(UiMsg::Session(SessionEvent::LaunchStatusChanged))
                    .unwrap();
            }
            for _ in 0..1000 {
                tx.send(UiMsg::Session(SessionEvent::WarmProgressChanged))
                    .unwrap();
            }
        }
        ctrl.inner.borrow_mut().drain_messages();
        assert_eq!(
            ctrl.inner.borrow().library_sync_count.get(),
            1,
            "coalesced drain must run sync_library at most once per tick"
        );
    }

    #[test]
    fn report_attach_disabled_when_idle_and_preview_matches_state_379() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let (app, _window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);

        // 1. With no game running, ReportProblem disables Attach screenshot and refuses toggle.
        ctrl.inner
            .borrow_mut()
            .open_sheet(&app, SheetKind::ReportProblem);
        let s = app.global::<AppState>();
        assert!(
            s.get_report_attach_disabled(),
            "Attach screenshot must be disabled in launcher when no game is running"
        );
        assert!(
            !s.get_report_attach_disabled_reason().is_empty(),
            "disabled Attach screenshot row must explain why it is disabled"
        );
        assert!(!s.get_report_attach());
        assert!(
            s.get_report_preview().starts_with("No screenshot attached."),
            "preview must match no-screenshot state: {}",
            s.get_report_preview()
        );

        ctrl.inner
            .borrow_mut()
            .handle_report_activate(&app, "report.attach");
        assert!(
            !s.get_report_attach(),
            "toggling report.attach while idle must remain off"
        );
        assert!(ctrl.inner.borrow().report_attach_armed_at.is_none());

        // 2. While a game is running, Attach screenshot becomes enabled and records an arm timestamp.
        *core.launch_state.lock().unwrap() = LaunchStatus::Running;
        ctrl.inner
            .borrow()
            .tx
            .send(UiMsg::Session(SessionEvent::LaunchStatusChanged))
            .unwrap();
        ctrl.inner.borrow_mut().drain_messages();
        assert!(!s.get_report_attach_disabled());

        ctrl.inner
            .borrow_mut()
            .handle_report_activate(&app, "report.attach");
        assert!(s.get_report_attach());
        assert!(ctrl.inner.borrow().report_attach_armed_at.is_some());
        assert!(
            s.get_report_preview().contains("armed (waiting"),
            "preview must report armed/waiting rather than falsely claiming attached: {}",
            s.get_report_preview()
        );

        // 3. Closing the report sheet clears attach state and arm timestamp.
        ctrl.inner.borrow_mut().close_sheet(&app);
        assert!(!s.get_report_attach());
        assert!(ctrl.inner.borrow().report_attach_armed_at.is_none());
    }

    #[test]
    fn readonly_config_dir_shows_error_toast_and_no_success_toast_380() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let (app, _window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);

        // Force overlay.conf write failure cross-platform by creating a directory at its path.
        let overlay_path = dir.path().join("overlay.conf");
        let _ = std::fs::remove_file(&overlay_path);
        std::fs::create_dir(&overlay_path).unwrap();

        let s = app.global::<AppState>();
        ctrl.inner.borrow_mut().handle_activate("dev.extra-args");
        s.set_input_text(SharedString::from("--verbose"));
        ctrl.inner.borrow_mut().handle_activate("dev.extra-args.save");
        let toast = s.get_toast_message().to_string();
        assert!(
            toast.contains("Could not save config"),
            "overlay.conf write failure must show an error toast, got: {toast}"
        );
        assert!(
            !toast.contains("Saved ") && !toast.contains("Cleared extra"),
            "must not show a success toast when config save fails: {toast}"
        );

        std::fs::remove_dir(&overlay_path).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let orig = std::fs::metadata(dir.path()).unwrap().permissions();
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();
            ctrl.inner.borrow_mut().handle_activate("dev.extra-args.save");
            let ro_toast = s.get_toast_message().to_string();
            std::fs::set_permissions(dir.path(), orig).unwrap();
            assert!(
                ro_toast.contains("Could not save config"),
                "read-only config dir must show an error toast, got: {ro_toast}"
            );
            assert!(
                !ro_toast.contains("Saved ") && !ro_toast.contains("Cleared extra"),
                "must not show a success toast on read-only config dir: {ro_toast}"
            );
        }
    }

    #[test]
    fn concurrent_config_edit_survives_measured_auto_tune_380() {
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));

        // Simulate a user editing System / Paths / Audio settings while Auto-Tune is probing.
        let mut concurrent = core.config();
        concurrent.auto_check_updates = false;
        concurrent.shell_mode = "leanback".to_owned();
        concurrent.library_root = "/tmp/concurrent-library".to_owned();
        concurrent.extra_args = vec!["--verbose".to_owned()];
        core.save_and_sync_overlay(concurrent).unwrap();

        let prof = gpu::probe_system_profile(&core.hardware.lock().unwrap(), None);
        let probe = MeasuredGpuProbe {
            measured: true,
            compute_gflops: 12_000.0,
            bandwidth_gbps: 420.0,
            ..MeasuredGpuProbe::default()
        };
        let (report, _, preset) = core
            .finalize_measured_auto_tune(&prof, probe, TuneGoal::Smoothness60)
            .expect("finalize_measured_auto_tune succeeds");

        let after = core.config();
        assert_eq!(after.active_preset_id, preset.id);
        assert_eq!(after.render_scale, report.config.render_scale);
        assert!(
            !after.auto_check_updates,
            "concurrent auto_check_updates edit must survive Auto-Tune"
        );
        assert_eq!(
            after.shell_mode, "leanback",
            "concurrent shell_mode edit must survive Auto-Tune"
        );
        assert_eq!(
            after.library_root, "/tmp/concurrent-library",
            "concurrent library_root edit must survive Auto-Tune"
        );
        assert_eq!(
            after.extra_args,
            vec!["--verbose".to_owned()],
            "concurrent extra_args edit must survive Auto-Tune"
        );
    }

    #[test]
    fn session_fault_notice_queues_while_hidden_and_shows_on_game_finished_381() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);

        {
            let st = ctrl.inner.borrow();
            st.tx.send(UiMsg::Session(SessionEvent::GameStarted)).unwrap();
            st.tx
                .send(UiMsg::Session(SessionEvent::Notice {
                    tone: StatusTone::Fault,
                    message: "Save backup failed: disk full".to_owned(),
                }))
                .unwrap();
        }
        ctrl.inner.borrow_mut().drain_messages();
        assert!(
            !app.global::<AppState>().get_toast_shown(),
            "fault notices during hidden gameplay must queue rather than expire unseen"
        );

        ctrl.inner
            .borrow()
            .tx
            .send(UiMsg::Session(SessionEvent::GameFinished { report: None }))
            .unwrap();
        ctrl.inner.borrow_mut().drain_messages();
        let toast = app.global::<AppState>().get_toast_message();
        assert!(
            toast.as_str().contains("Save backup failed: disk full"),
            "queued session fault must surface on GameFinished, got: {toast}"
        );
    }

    #[test]
    fn ui_callbacks_never_block_on_report_http_cache_clear_or_gpu_probe_376() {
        boxon_ui::overlay_host::install_headless_platform();

        // 1. `AppCore::new_with_dirs_deferred` initializes immediately without running probes.
        let dir = tempfile::tempdir().unwrap();
        let t_init = Instant::now();
        let core = Arc::new(AppCore::new_with_dirs_deferred(dir.path().to_path_buf()));
        assert!(
            t_init.elapsed() < Duration::from_millis(250),
            "deferred AppCore init must not block startup"
        );

        // 2. Point telemetry endpoint at a stalling local TCP blackhole and verify `report.send`
        // returns immediately instead of blocking the UI callback on `block_on_http`.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let _blackhole = std::thread::spawn(move || {
            if let Ok((_stream, _)) = listener.accept() {
                std::thread::sleep(Duration::from_secs(5));
            }
        });
        let mut cfg = core.config();
        cfg.telemetry_endpoint = format!("https://127.0.0.1:{port}/report");
        cfg.cache_dir = dir.path().join("shader-cache").display().to_string();
        std::fs::create_dir_all(&cfg.cache_dir).unwrap();
        std::fs::write(std::path::Path::new(&cfg.cache_dir).join("dummy.bin"), b"cached").unwrap();
        core.save_and_sync_overlay(cfg).unwrap();

        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);

        let t_send = Instant::now();
        ctrl.inner.borrow_mut().handle_report_activate(&app, "report.send");
        assert!(
            t_send.elapsed() < Duration::from_millis(200),
            "report.send must return immediately on the UI thread (took {:?})",
            t_send.elapsed()
        );
        assert!(ctrl.inner.borrow().report_sending);

        // 3. `system.clear-shader-cache` runs on a worker thread and reports completion via UiMsg.
        ctrl.inner.borrow_mut().handle_hold_confirmed("system.clear-shader-cache");
        let mut cleared = false;
        for _ in 0..100 {
            ctrl.inner.borrow_mut().drain_messages();
            if app
                .global::<AppState>()
                .get_toast_message()
                .as_str()
                .contains("Cleared 1 shader cache files")
            {
                cleared = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(cleared, "async shader cache clear must deliver completion toast via UiMsg");

        // 4. `step_system_or_dev` never calls `refresh_hardware` synchronously on the UI thread.
        let prev_gen = ctrl.inner.borrow().hw_refresh_gen;
        ctrl.inner
            .borrow_mut()
            .step_system_or_dev(&app, "system.graphics-card", 1);
        assert_eq!(ctrl.inner.borrow().hw_refresh_gen, prev_gen);
    }

    #[test]
    fn leanback_never_opens_desktop_picker_for_library_or_paths_376() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(
            &app,
            Arc::clone(&core),
            Some(Shell::Leanback),
        );
        // Temporarily flip `headless_test_mode` off to exercise the real Leanback guard without
        // spawning zenity/kdialog.
        ctrl.inner.borrow_mut().headless_test_mode = false;
        ctrl.inner.borrow_mut().pick_and_set_library_folder(&app);
        let toast = app.global::<AppState>().get_toast_message();
        assert!(
            toast.as_str().contains("unavailable in Leanback"),
            "Leanback library picker must show toast instead of opening desktop dialog, got: {toast}"
        );
        assert!(
            !ctrl.inner.borrow().picker_busy,
            "Leanback guard must not mark picker_busy"
        );
    }

    #[test]
    fn back_to_back_toasts_stay_visible_for_full_second_timeout_383() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(
            &app,
            Arc::clone(&core),
            Some(Shell::Desktop),
        );

        let t0 = Instant::now();
        ctrl.inner
            .borrow_mut()
            .show_toast_at(&app, "First toast", None, t0);
        // Second toast arrives 1s later: its deadline must be t0 + 1s + 7s = t0 + 8s.
        let t1 = t0 + Duration::from_secs(1);
        ctrl.inner
            .borrow_mut()
            .show_toast_at(&app, "Second toast", None, t1);

        // At t0 + 6s (past the old 5s Slint timer) and t0 + 7s (first toast's deadline),
        // the second toast must still be shown.
        ctrl.inner
            .borrow_mut()
            .expire_toast_at(t0 + Duration::from_secs(6));
        assert!(app.global::<AppState>().get_toast_shown());
        assert_eq!(app.global::<AppState>().get_toast_message(), "Second toast");

        ctrl.inner
            .borrow_mut()
            .expire_toast_at(t0 + Duration::from_secs(7));
        assert!(app.global::<AppState>().get_toast_shown());

        // At t1 + 7s (full timeout of the second toast), it dismisses cleanly.
        ctrl.inner
            .borrow_mut()
            .expire_toast_at(t1 + ControllerState::TOAST_LIFETIME);
        assert!(!app.global::<AppState>().get_toast_shown());
        assert!(!app.global::<AppState>().get_toast_undoable());
    }

    #[test]
    fn persistent_clipboard_retains_handle_and_recovers_on_stale_error_384() {
        #[derive(Debug)]
        struct FakeClipboard {
            id: usize,
            last_text: String,
            fail_next: bool,
        }

        let mut slot: Option<FakeClipboard> = None;
        let mut created = 0usize;

        copy_with_persistent_clipboard(
            &mut slot,
            || -> Result<FakeClipboard, &'static str> {
                created += 1;
                Ok(FakeClipboard {
                    id: created,
                    last_text: String::new(),
                    fail_next: false,
                })
            },
            |cb, value| {
                if cb.fail_next {
                    return Err("stale display connection");
                }
                cb.last_text = value.to_owned();
                Ok(())
            },
            "diag-1",
        )
        .unwrap();
        assert_eq!(created, 1);
        assert_eq!(slot.as_ref().map(|c| (c.id, c.last_text.as_str())), Some((1, "diag-1")));

        // Second copy reuses the live clipboard handle without dropping/recreating it.
        copy_with_persistent_clipboard(
            &mut slot,
            || -> Result<FakeClipboard, &'static str> {
                created += 1;
                Ok(FakeClipboard {
                    id: created,
                    last_text: String::new(),
                    fail_next: false,
                })
            },
            |cb, value| {
                cb.last_text = value.to_owned();
                Ok(())
            },
            "diag-2",
        )
        .unwrap();
        assert_eq!(created, 1, "must reuse retained clipboard handle");
        assert_eq!(slot.as_ref().map(|c| (c.id, c.last_text.as_str())), Some((1, "diag-2")));

        // Stale handle error recreates once and retains the new handle.
        slot.as_mut().unwrap().fail_next = true;
        copy_with_persistent_clipboard(
            &mut slot,
            || -> Result<FakeClipboard, &'static str> {
                created += 1;
                Ok(FakeClipboard {
                    id: created,
                    last_text: String::new(),
                    fail_next: false,
                })
            },
            |cb, value| {
                if cb.fail_next {
                    return Err("stale display connection");
                }
                cb.last_text = value.to_owned();
                Ok(())
            },
            "diag-3",
        )
        .unwrap();
        assert_eq!(created, 2);
        assert_eq!(slot.as_ref().map(|c| (c.id, c.last_text.as_str())), Some((2, "diag-3")));
    }

    #[test]
    fn secondary_x_exports_save_id_containing_dots_385() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        boxon_hle::modules::xgamesave::import_container_blob(
            &data_dir,
            "title.v1.slot",
            "Slot 1",
            "data",
            b"save-payload",
        )
        .unwrap();

        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.data_dir = data_dir.display().to_string();
        core.save_and_sync_overlay(cfg).unwrap();

        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(
            &app,
            Arc::clone(&core),
            Some(Shell::Desktop),
        );

        // X shortcut on a save card whose ID contains dots must not truncate at the first dot.
        ctrl.inner
            .borrow_mut()
            .handle_secondary_x("saves.save.slot:title.v1.slot.primary");
        // Wait briefly for the async export worker to deliver its completion toast.
        let mut exported = false;
        for _ in 0..200 {
            ctrl.inner.borrow_mut().drain_messages();
            let msg = app.global::<AppState>().get_toast_message().to_string();
            if msg.contains("Exported") {
                exported = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            exported,
            "X shortcut on dotted save id must export the full save id, got toast: {}",
            app.global::<AppState>().get_toast_message()
        );
    }

    #[test]
    fn gpu_selector_single_control_resolves_legacy_numeric_index_385() {
        let gpus = vec![
            crate::gpu::DetectedGpu {
                selector: "0000:01:00.0".to_owned(),
                name: "Integrated GPU".to_owned(),
                kind: "Integrated".to_owned(),
                usable: true,
                detail: String::new(),
                vrs: None,
                vram_mb: Some(2048),
                local_heap_bytes: Some(2048 << 20),
                effective_budget_bytes: None,
            },
            crate::gpu::DetectedGpu {
                selector: "0000:0c:00.0".to_owned(),
                name: "Discrete GPU".to_owned(),
                kind: "Discrete".to_owned(),
                usable: true,
                detail: String::new(),
                vrs: None,
                vram_mb: Some(16384),
                local_heap_bytes: Some(16384 << 20),
                effective_budget_bytes: None,
            },
        ];
        assert_eq!(gpu_selector_choice_index(&gpus, ""), 0);
        assert_eq!(gpu_selector_choice_index(&gpus, "0000:0c:00.0"), 2);
        assert_eq!(gpu_selector_choice_index(&gpus, "1"), 2);
        assert_eq!(
            crate::gpu::resolve_selected_gpu(&gpus, Some("1")).as_deref(),
            Some("0000:0c:00.0")
        );
    }

    #[test]
    fn failed_background_spawns_reset_running_flag_and_show_toast_385() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(
            &app,
            Arc::clone(&core),
            Some(Shell::Desktop),
        );

        let s = app.global::<AppState>();
        s.set_autotune_running(true);
        let err = std::io::Error::new(std::io::ErrorKind::WouldBlock, "thread limit reached");
        ctrl.inner
            .borrow_mut()
            .finish_autotune_spawn::<()>(&app, Err(err));
        assert!(
            !s.get_autotune_running(),
            "failed Auto-Tune thread spawn must reset autotune_running"
        );
        assert!(
            s.get_toast_message()
                .as_str()
                .contains("Could not start Auto-Tune"),
            "failed Auto-Tune spawn must show an error toast, got: {}",
            s.get_toast_message()
        );

        let err2 = std::io::Error::new(std::io::ErrorKind::WouldBlock, "thread limit reached");
        ctrl.inner
            .borrow_mut()
            .finish_update_check_spawn::<()>(true, Err(err2));
        assert!(
            s.get_toast_message()
                .as_str()
                .contains("Could not start update check"),
            "failed update-check spawn must show an error toast, got: {}",
            s.get_toast_message()
        );

        let err3 = std::io::Error::new(std::io::ErrorKind::WouldBlock, "thread limit reached");
        ctrl.inner
            .borrow_mut()
            .finish_update_install_spawn::<()>(&app, Err(err3));
        assert!(
            s.get_toast_message()
                .as_str()
                .contains("Could not start update download"),
            "failed update-install spawn must show an error toast, got: {}",
            s.get_toast_message()
        );
    }

    #[test]
    fn preflight_banner_surfaces_gpu_xwayland_and_vm_max_map_count_with_copy_and_dismiss_372() {
        boxon_ui::overlay_host::install_headless_platform();
        let tmp = tempfile::tempdir().expect("tempdir");
        let core = Arc::new(AppCore::new_with_dirs(tmp.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        // 1. Low vm.max_map_count warning shows copyable sysctl fix command and can be dismissed.
        *core.hardware.lock().unwrap() = gpu::HardwareReport {
            gpus: Vec::new(),
            selected_gpu: None,
            checks: vec![
                gpu::vm_max_map_count_check_from_value(Some(65_530)).expect("vm check"),
            ],
            hdr10: None,
        };
        ctrl.inner.borrow().sync_preflight_banner(&app);
        assert!(s.get_preflight_visible());
        assert_eq!(s.get_preflight_tag().as_str(), "MEMORY MAP");
        assert_eq!(s.get_preflight_copy_label().as_str(), "Copy fix command");
        assert!(s.get_preflight_detail().as_str().contains("65530"));

        ctrl.inner
            .borrow_mut()
            .handle_preflight_banner_activate(&app, "copy-fix");
        assert!(
            s.get_toast_message()
                .as_str()
                .contains(gpu::VM_MAX_MAP_COUNT_FIX_CMD),
            "copy-fix must surface the sysctl command, got: {}",
            s.get_toast_message()
        );

        ctrl.inner
            .borrow_mut()
            .handle_preflight_banner_activate(&app, "dismiss");
        assert!(!s.get_preflight_visible());

        // 2. Missing XWayland DISPLAY overrides dismissed vm_max_map_count as a fault.
        *core.hardware.lock().unwrap() = gpu::HardwareReport {
            gpus: Vec::new(),
            selected_gpu: None,
            checks: vec![
                gpu::x11_display_check_from_env(None, true).expect("x11 check"),
                gpu::vm_max_map_count_check_from_value(Some(65_530)).expect("vm check"),
            ],
            hdr10: None,
        };
        ctrl.inner.borrow().sync_preflight_banner(&app);
        assert!(s.get_preflight_visible());
        assert_eq!(s.get_preflight_tone(), StatusTone::Fault);
        assert_eq!(s.get_preflight_tag().as_str(), "XWAYLAND");
        assert!(s.get_preflight_detail().as_str().contains("XWayland"));

        // 3. Unsupported GPU / driver fault takes top priority over XWayland and vm.max_map_count.
        *core.hardware.lock().unwrap() = gpu::HardwareReport {
            gpus: Vec::new(),
            selected_gpu: None,
            checks: vec![
                gpu::SetupHealthCheck {
                    id: "graphics".to_owned(),
                    label: "Graphics adapter".to_owned(),
                    ok: false,
                    why: "No graphics card can run Boxon: Demo GPU lacks 64-lane subgroups".to_owned(),
                    steps: Vec::new(),
                },
                gpu::x11_display_check_from_env(None, true).expect("x11 check"),
            ],
            hdr10: None,
        };
        ctrl.inner.borrow().sync_preflight_banner(&app);
        assert!(s.get_preflight_visible());
        assert_eq!(s.get_preflight_tone(), StatusTone::Fault);
        assert_eq!(s.get_preflight_tag().as_str(), "GPU / DRIVER");
        assert!(s.get_preflight_detail().as_str().contains("64-lane subgroups"));
    }

    #[test]
    fn help_development_button_opens_sanitized_hardware_verification_report_369() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        *core.hardware.lock().unwrap() = gpu::HardwareReport {
            gpus: vec![gpu::DetectedGpu {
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
            checks: Vec::new(),
            hdr10: Some(true),
        };
        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        ctrl.inner
            .borrow_mut()
            .handle_system_dev_or_sheet_button(&app, "support.help-development");

        assert_eq!(s.get_sheet(), SheetKind::ReportProblem);
        assert_eq!(s.get_sheet_title().as_str(), "Help development");
        assert!(
            s.get_report_text()
                .as_str()
                .contains("[Hardware Verification]")
        );
        assert!(!s.get_report_attach());
        assert!(!ctrl.inner.borrow().report_sending);
        let preview = s.get_report_preview().to_string();
        assert!(preview.contains("\"kind\": \"compat\""), "{preview}");
        assert!(preview.contains("\"is_uma\": true"), "{preview}");
        assert!(preview.contains("\"local_heap_bytes\": 536870912"), "{preview}");
        assert!(preview.contains("\"effective_budget_bytes\": 51539607552"), "{preview}");
        assert!(preview.contains("\"keyboard_layout\""), "{preview}");

        // Switching back to "Report a problem" clears the bare verification tag.
        ctrl.inner
            .borrow_mut()
            .handle_system_dev_or_sheet_button(&app, "support.report");
        assert_eq!(s.get_sheet_title().as_str(), "Report a problem");
        assert!(s.get_report_text().is_empty());
    }

    #[test]
    fn sync_library_caches_cover_images_by_mtime_and_degrades_on_corrupt_png_358() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let lib_dir = dir.path().join("lib");
        let good_dir = lib_dir.join("CAFE1111");
        let bad_dir = lib_dir.join("BAD22222");
        std::fs::create_dir_all(&good_dir).unwrap();
        std::fs::create_dir_all(&bad_dir).unwrap();

        // Valid minimal 1x1 RGBA PNG synthesized in memory (zero committed fixtures).
        const MINIMAL_1X1_PNG: &[u8] = &[
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // signature
            0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, // IHDR len + type
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1x1
            0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, // RGBA8 + CRC
            0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, // IDAT len + type
            0x78, 0x9c, 0x63, 0x10, 0xba, 0xf2, 0xee, 0x3f, 0x00, 0x05, 0xa4, 0x02, 0xd4, // zlib
            0xb9, 0xdd, 0x1f, 0x98, // CRC
            0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82, // IEND
        ];
        std::fs::write(good_dir.join("cover.png"), MINIMAL_1X1_PNG).unwrap();
        std::fs::write(
            good_dir.join("MicrosoftGame.config"),
            "<Game configVersion=\"0\"><Identity Name=\"Good\" Version=\"1.0\"/><TitleId>CAFE1111</TitleId><ShellVisuals DefaultDisplayName=\"Alpha Good\" Square480x480Logo=\"cover.png\"/><ExecutableList><Executable Name=\"g.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
        std::fs::write(good_dir.join("g.exe"), b"MZ").unwrap();

        std::fs::write(bad_dir.join("corrupt.png"), b"not-a-valid-png").unwrap();
        std::fs::write(
            bad_dir.join("MicrosoftGame.config"),
            "<Game configVersion=\"0\"><Identity Name=\"Bad\" Version=\"1.0\"/><TitleId>BAD22222</TitleId><ShellVisuals DefaultDisplayName=\"Beta Corrupt\" Square480x480Logo=\"corrupt.png\"/><ExecutableList><Executable Name=\"b.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
        std::fs::write(bad_dir.join("b.exe"), b"MZ").unwrap();

        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        {
            let mut cfg = core.config();
            cfg.library_root = lib_dir.display().to_string();
            core.save_and_sync_overlay(cfg).unwrap();
        }
        core.rescan_library(lib_dir.display().to_string()).unwrap();

        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        assert!(s.get_hero_has_cover(), "valid selected cover must populate hero");
        let tiles: Vec<LibraryTitle> = s.get_library_titles().iter().collect();
        assert_eq!(tiles.len(), 2);
        assert!(tiles[0].has_cover, "valid PNG title must have cover");
        assert!(!tiles[1].has_cover, "corrupt PNG must degrade cleanly to has_cover = false");

        let initial_decodes = ctrl.inner.borrow().cover_decode_count.get();
        assert_eq!(initial_decodes, 2, "expected exactly 1 decode attempt per unique cover path");

        // Warm-cache sync_library must perform zero repeat disk decodes.
        ctrl.inner.borrow().sync_library(&app);
        ctrl.inner.borrow().sync_library(&app);
        assert_eq!(
            ctrl.inner.borrow().cover_decode_count.get(),
            initial_decodes,
            "warm-cache sync_library must not re-decode unchanged artwork files"
        );
    }

    #[test]
    fn tune_dynamic_governor_steps_to_custom_and_locks_off_in_portwatch_211() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let _ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        let find_gov = || {
            let mut found = None;
            for sec in s.get_tune_sections().iter() {
                for item in sec.items.iter() {
                    if item.id.as_str() == "tune.dynamic-governor" {
                        found = Some(item);
                    }
                }
            }
            found.expect("tune.dynamic-governor row")
        };

        // Start from a truly locked Series S profile (#211, #433).
        let mut locked_s = core.config();
        assert!(locked_s.apply_locked_profile("series-s"));
        core.save_and_sync_overlay(locked_s).unwrap();
        _ctrl.inner.borrow().sync_tune(&app);

        let row0 = find_gov();
        assert!(!row0.disabled);
        assert_eq!(row0.index, 0);
        assert_eq!(core.config().console_profile, "series-s");
        assert_eq!(core.config().locked_profile(), Some("series-s"));
        assert_eq!(core.config().dynamic_profile, "off");

        // Stepping enables 30 FPS target, transitions locked_profile() to None (Custom) while
        // preserving base console_profile == "series-s", and syncs overlay.conf (#211, #433).
        s.invoke_step(SharedString::from("tune.dynamic-governor"), 1);
        assert_eq!(core.config().console_profile, "series-s");
        assert_eq!(core.config().locked_profile(), None);
        assert_eq!(core.config().dynamic_profile, "30");
        assert_eq!(find_gov().index, 1);
        let ov_text = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(ov_text.contains("console_profile = series-s\n"));
        assert!(ov_text.contains("profile_mode = custom\n"));
        assert!(ov_text.contains("dynamic_profile = on\n"));
        assert!(ov_text.contains("dynamic_target_fps = 30\n"));

        // Stepping cycles 30 -> 45 -> 60 -> off.
        s.invoke_step(SharedString::from("tune.dynamic-governor"), 1);
        assert_eq!(core.config().dynamic_profile, "45");
        s.invoke_step(SharedString::from("tune.dynamic-governor"), 1);
        assert_eq!(core.config().dynamic_profile, "60");
        s.invoke_step(SharedString::from("tune.dynamic-governor"), 1);
        assert_eq!(core.config().dynamic_profile, "off");

        // PortWatch locks dynamic governor off and rejects steps (#211, Rule 8).
        let mut pw_cfg = core.config();
        pw_cfg.launch_mode = "portwatch_rt_on".to_owned();
        pw_cfg.dynamic_profile = "60".to_owned();
        core.save_and_sync_overlay(pw_cfg).unwrap();
        s.invoke_step(SharedString::from("tune.dynamic-governor"), 1);
        assert_eq!(
            core.config().dynamic_profile,
            "60",
            "PortWatch must reject tune.dynamic-governor step"
        );
        // Re-syncing UI must display Off + disabled in PortWatch.
        _ctrl.inner.borrow().sync_tune(&app);
        let row_pw = find_gov();
        assert!(row_pw.disabled);
        assert_eq!(row_pw.index, 0);
        assert!(!row_pw.disabled_reason.is_empty());
    }

    #[test]
    fn dev_launch_mode_portwatch_wires_end_to_end_and_locks_governor_433() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let _ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        // Step dev.launch-mode twice: normal (0) -> diagnostic (1) -> portwatch_rt_on (2).
        s.invoke_step(SharedString::from("dev.launch-mode"), 1);
        assert_eq!(core.config().launch_mode, "diagnostic");
        s.invoke_step(SharedString::from("dev.launch-mode"), 1);
        assert_eq!(core.config().launch_mode, "portwatch_rt_on");
        assert!(is_portwatch_launch_mode(&core.config().launch_mode));

        // Verify tune.dynamic-governor is locked off when dev.launch-mode selects PortWatch.
        let mut gov_disabled = false;
        for sec in s.get_tune_sections().iter() {
            for item in sec.items.iter() {
                if item.id.as_str() == "tune.dynamic-governor" {
                    gov_disabled = item.disabled;
                }
            }
        }
        assert!(
            gov_disabled,
            "selecting PortWatch via dev.launch-mode must lock tune.dynamic-governor off (#433)"
        );

        // Verify LaunchPlan emits VKB_PORTWATCH_CSV for the GUI-selected PortWatch mode.
        let rt = crate::runner::RuntimePaths {
            boxon_bin: PathBuf::from("/tmp/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            umem_so: None,
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            compat_data_path: None,
            compat_client_path: None,
        };
        let eff = crate::config::EffectiveConfig::resolve(&core.config(), None);
        let plan = crate::runner::LaunchPlan::build_warm_and_run_commands(
            &rt,
            std::path::Path::new("/tmp/game.exe"),
            None,
            &eff,
        );
        assert!(
            plan.env.iter().any(|(k, _)| k == "VKB_PORTWATCH_CSV"),
            "GUI-selected PortWatch launch mode must emit VKB_PORTWATCH_CSV (#433)"
        );

        // Next step selects portwatch_rt_off (3).
        s.invoke_step(SharedString::from("dev.launch-mode"), 1);
        assert_eq!(core.config().launch_mode, "portwatch_rt_off");
        assert!(is_portwatch_launch_mode(&core.config().launch_mode));
    }

    #[test]
    fn launcher_per_card_backup_snapshots_only_selected_slot_433() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let mut cfg = core.config();
        cfg.data_dir = data_dir.display().to_string();
        core.save_and_sync_overlay(cfg).unwrap();

        boxon_hle::modules::xgamesave::import_container_blob(
            &data_dir,
            "slot_a",
            "Slot A",
            "save.dat",
            b"alpha",
        )
        .unwrap();
        boxon_hle::modules::xgamesave::import_container_blob(
            &data_dir,
            "slot_b",
            "Slot B",
            "save.dat",
            b"beta",
        )
        .unwrap();

        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();
        s.invoke_activate(SharedString::from("saves.save.slot:slot_a.primary"));

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            ctrl.inner.borrow_mut().drain_messages();
            let baks = saves::list_backups(&data_dir.join("backups")).unwrap_or_default();
            if !baks.is_empty() {
                assert_eq!(
                    baks[0].slot_count, 1,
                    "per-card Back up in launcher must snapshot only the chosen slot (#433)"
                );
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("timed out waiting for per-card backup to complete");
    }

    #[test]
    fn commit_import_repreviews_when_input_text_changes_after_preview_433() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let _ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        let mut p_a = presets::built_in_presets()[0].clone();
        p_a.id = "preset-a".to_owned();
        p_a.name = "Preset A".to_owned();
        p_a.render_scale = 0.75;
        let path_a = dir.path().join("preset-a.boxon-preset.toml");
        std::fs::write(&path_a, toml::to_string_pretty(&p_a).unwrap()).unwrap();

        let mut p_b = p_a.clone();
        p_b.id = "preset-b".to_owned();
        p_b.name = "Preset B".to_owned();
        p_b.render_scale = 0.90;
        let path_b = dir.path().join("preset-b.boxon-preset.toml");
        std::fs::write(&path_b, toml::to_string_pretty(&p_b).unwrap()).unwrap();

        s.invoke_activate(SharedString::from("preset.import"));
        s.set_input_text(SharedString::from(path_a.display().to_string()));
        s.invoke_activate(SharedString::from("import.preview"));
        assert!(s.get_sheet_body().as_str().contains("Preset A"));

        // Edit input_text to path_b without re-clicking Preview, then click Import.
        s.set_input_text(SharedString::from(path_b.display().to_string()));
        s.invoke_activate(SharedString::from("import.submit"));
        assert!(
            (core.config().render_scale - 0.90).abs() < 0.001,
            "commit_import must re-preview when input_text changed after Preview (#433)"
        );
    }

    #[test]
    fn updates_check_now_shows_restart_now_when_update_staged_433() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        *core
            .update_installed
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(("v9.9.9".to_owned(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let _ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        let mut action_label = String::new();
        for sec in s.get_system_sections().iter() {
            for item in sec.items.iter() {
                if item.id.as_str() == "updates.check-now" {
                    action_label = item.action_label.to_string();
                }
            }
        }
        assert_eq!(action_label, "Restart now");
        s.invoke_activate(SharedString::from("updates.check-now"));
        assert!(
            s.get_toast_message().as_str().contains("Restart queued"),
            "activating updates.check-now with staged update must invoke restart (#433)"
        );
    }

    #[test]
    fn preflight_banner_surfaces_secondary_warning_and_respects_gamescope_443() {
        let hw = gpu::HardwareReport {
            gpus: Vec::new(),
            selected_gpu: None,
            checks: vec![
                gpu::SetupHealthCheck {
                    id: "x11_display".to_owned(),
                    label: "X11 display".to_owned(),
                    ok: false,
                    why: "DISPLAY unset".to_owned(),
                    steps: Vec::new(),
                },
                gpu::SetupHealthCheck {
                    id: "vm_max_map_count".to_owned(),
                    label: "vm.max_map_count".to_owned(),
                    ok: false,
                    why: "Too low".to_owned(),
                    steps: Vec::new(),
                },
            ],
            hdr10: None,
        };
        let mut dismissed = std::collections::HashSet::new();
        let first = select_preflight_banner(&hw, false, &dismissed).expect("x11 first");
        assert_eq!(first.id, "x11_display");
        dismissed.insert(first.id);
        let second = select_preflight_banner(&hw, false, &dismissed)
            .expect("dismissing x11 must surface vm_max_map_count (#443)");
        assert_eq!(second.id, "vm_max_map_count");

        // With Gamescope enabled, x11_display is skipped so vm_max_map_count surfaces directly.
        let empty = std::collections::HashSet::new();
        let gs = select_preflight_banner(&hw, true, &empty).expect("gamescope skips x11");
        assert_eq!(gs.id, "vm_max_map_count");
    }

    #[test]
    fn corrupt_cover_falls_back_to_splash_and_prunes_stale_cache_443() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let corrupt = dir.path().join("corrupt.png");
        let splash = dir.path().join("splash.png");
        std::fs::write(&corrupt, b"not a valid png").unwrap();
        // Minimal valid 1x1 RGBA PNG.
        let png_1x1: &[u8] = &[
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x00, 0x05, 0x00, 0x01, 0xff, 0x89, 0x99,
            0x3d, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        std::fs::write(&splash, png_1x1).unwrap();

        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        *core.report.lock().unwrap_or_else(|e| e.into_inner()) = crate::library::DiscoveryReport {
            entries: vec![crate::library::TitleEntry {
                title_id: "00000001".to_owned(),
                display_name: "Test".to_owned(),
                version: "1.0".to_owned(),
                root_dir: dir.path().to_path_buf(),
                manifest_path: dir.path().join("MicrosoftGame.config"),
                executable: None,
                splash_image: Some(splash.clone()),
                cover_image: Some(corrupt.clone()),
                warnings: Vec::new(),
            }],
            skipped: Vec::new(),
        };
        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();
        assert!(
            s.get_hero_has_cover(),
            "corrupt cover_image must fall back to valid splash_image (#443)"
        );

        // Clearing library entries and re-syncing must prune stale cover_cache entries.
        *core.report.lock().unwrap_or_else(|e| e.into_inner()) = crate::library::DiscoveryReport {
            entries: Vec::new(),
            skipped: Vec::new(),
        };
        ctrl.inner.borrow().sync_library(&app);
        assert!(
            ctrl.inner.borrow().cover_cache.borrow().is_empty(),
            "cover_cache must prune stale entries after library rescan (#443)"
        );
    }

    #[test]
    fn secondary_y_rejects_builtin_preset_and_focuses_measured_delete_445() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));

        // Built-in preset must not focus a nonexistent delete node.
        app.global::<Focus>()
            .set_current(SharedString::from("preset.series-x.apply"));
        ctrl.inner
            .borrow_mut()
            .handle_secondary_y("preset.series-x.apply");
        assert_eq!(
            app.global::<Focus>().get_current().as_str(),
            "preset.series-x.apply",
            "built-in preset Y-action must not focus nonexistent delete node (#445)"
        );
        assert!(
            app.global::<AppState>()
                .get_toast_message()
                .as_str()
                .contains("Built-in presets cannot be deleted"),
            "expected built-in protection toast (#445)"
        );

        // Measured (non-built-in) preset must focus its delete HoldButton.
        ctrl.inner
            .borrow_mut()
            .handle_secondary_y("preset.measured-auto.apply");
        assert_eq!(
            app.global::<Focus>().get_current().as_str(),
            "preset.measured-auto.delete",
            "measured preset Y-action must focus its delete HoldButton (#445)"
        );
    }

    #[test]
    fn runtime_banner_and_system_upgrade_action_reflect_runtime_status_373() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        // 1. Missing Linux runtime -> prominent blocking banner + Install Recommended Runtime CTA.
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::Missing;
        ctrl.inner.borrow().sync_runtime_banner(&app);
        ctrl.inner.borrow().sync_system(&app);
        assert!(s.get_runtime_visible());
        assert!(s.get_runtime_missing());
        assert!(!s.get_runtime_installing());
        assert_eq!(
            s.get_runtime_action_label().as_str(),
            "Install Recommended Runtime"
        );

        // 2. Stock Wine / unpatched Proton -> non-blocking (banner hidden), Settings offers upgrade.
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::StockOrUnpatched {
            runner_path: PathBuf::from("/usr/bin/wine64"),
        };
        ctrl.inner.borrow().sync_runtime_banner(&app);
        ctrl.inner.borrow().sync_system(&app);
        assert!(!s.get_runtime_visible());
        assert!(!s.get_runtime_missing());
        let sys_secs = s.get_system_sections();
        let install_btn = (0..sys_secs.row_count())
            .filter_map(|i| sys_secs.row_data(i))
            .flat_map(|sec| {
                (0..sec.items.row_count())
                    .filter_map(move |j| sec.items.row_data(j))
            })
            .find(|item| item.id.as_str() == "support.runtime-install")
            .expect("support.runtime-install button must exist");
        assert_eq!(
            install_btn.action_label.as_str(),
            "Upgrade to Recommended Boxon Runtime"
        );

        // 3. Streaming install progress shows banner + progress bar even when upgrading from stock.
        ctrl.inner.borrow_mut().runtime_progress = Some(RuntimeInstallProgress {
            phase: RuntimeInstallPhase::Downloading,
            fraction: 0.42,
            message: "Downloading Boxon runtime v0.1.0-r24 (240 / 561 MB)...".to_owned(),
        });
        ctrl.inner.borrow().sync_runtime_banner(&app);
        assert!(s.get_runtime_visible());
        assert!(s.get_runtime_installing());
        assert!((s.get_runtime_progress() - 0.42).abs() < 0.01);

        // 4. Managed Boxon runtime active -> banner hidden, Settings displays active version.
        ctrl.inner.borrow_mut().runtime_progress = None;
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::ManagedBoxon {
            runner_path: PathBuf::from("/home/u/.local/share/boxon-proton/proton-custom/proton"),
            version: Some("v0.1.0-r24".to_owned()),
        };
        ctrl.inner.borrow().sync_runtime_banner(&app);
        ctrl.inner.borrow().sync_system(&app);
        assert!(!s.get_runtime_visible());
        assert!(!s.get_runtime_missing());
    }

    #[test]
    fn runtime_primary_activate_duplicate_guard_and_path_refresh_466() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().expect("BoxonApp::new");
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        // 1. Keyboard/gamepad `library.primary` activation when `runtime-missing == true`
        // must route to `spawn_runtime_install` (never launch/prepare).
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::Missing;
        ctrl.inner.borrow().sync_runtime_banner(&app);
        assert!(s.get_runtime_missing());
        ctrl.inner.borrow_mut().handle_library_activate(&app, "primary");
        assert!(
            s.get_toast_message()
                .as_str()
                .contains("Runtime install skipped in headless test mode"),
            "expected library.primary to invoke runtime install, got toast: {:?}",
            s.get_toast_message()
        );

        // 2. Duplicate `spawn_runtime_install` while progress is active must be rejected
        // without clearing or overwriting `runtime_progress`.
        ctrl.inner.borrow_mut().runtime_progress = Some(RuntimeInstallProgress {
            phase: RuntimeInstallPhase::Downloading,
            fraction: 0.55,
            message: "Downloading Boxon runtime...".to_owned(),
        });
        ctrl.inner.borrow_mut().spawn_runtime_install(&app);
        assert!(
            s.get_toast_message()
                .as_str()
                .contains("already in progress"),
            "expected duplicate install guard toast, got: {:?}",
            s.get_toast_message()
        );
        let prog = ctrl
            .inner
            .borrow()
            .runtime_progress
            .as_ref()
            .expect("active runtime_progress must stay intact")
            .fraction;
        assert!((prog - 0.55).abs() < 1e-4);

        // 3. Clearing custom paths refreshes `runtime_status` and syncs `RuntimeBanner`.
        ctrl.inner.borrow_mut().runtime_progress = None;
        *core.runtime_status.lock().unwrap() = ManagedRuntimeStatus::Missing;
        ctrl.inner.borrow().sync_runtime_banner(&app);
        assert!(s.get_runtime_missing());
        ctrl.inner
            .borrow_mut()
            .handle_system_dev_or_sheet_button(&app, "paths.clear-custom");
        let refreshed_status = core.runtime_status.lock().unwrap().clone();
        assert_eq!(
            s.get_runtime_missing(),
            matches!(refreshed_status, ManagedRuntimeStatus::Missing),
            "RuntimeBanner must reflect refreshed runtime_status after paths.clear-custom"
        );
    }

    #[test]
    fn startup_salvaged_crash_opens_report_prompt_immediately_on_first_open_474() {
        boxon_ui::overlay_host::install_headless_platform();
        let (app, _window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let temp = tempfile::tempdir().expect("tempdir");
        let data_dir = temp.path().join("data");
        let live_dir = temp.path().join("live");
        std::fs::create_dir_all(crate::crash::logs_dir(&data_dir)).unwrap();
        std::fs::create_dir_all(&live_dir).unwrap();

        let core = Arc::new(AppCore::new_with_dirs(temp.path().to_path_buf(), true));
        {
            let mut cfg = core.global_cfg.lock().unwrap();
            cfg.data_dir = data_dir.display().to_string();
        }

        // Seed pre-crash vk.log, launcher.log, last-session.log, and panic breadcrumb.
        std::fs::write(live_dir.join("vk.log"), "vkback: pre-crash gpu marker\n").unwrap();
        std::fs::write(
            crate::crash::launcher_log_path(&data_dir),
            "[2026-12-15T12:00:00Z] launcher startup ok\n",
        )
        .unwrap();
        {
            let mut sw =
                crate::crash::SessionLogWriter::create(&data_dir).expect("session log writer");
            sw.write_line("[boxon] child stdout line before panic");
        }
        let crumb = crate::crash::build_panic_breadcrumb(
            "main",
            Some("apps/boxon-gui/src/main.rs:99:1"),
            "simulated launcher panic",
            "0: boxon_gui::main",
            None,
            None,
            &[],
        );
        crate::crash::write_pending_crash(&data_dir, &crumb).unwrap();

        // Salvage before attaching GuiController (matching main.rs startup order).
        core.salvage_pending_crash_in(&live_dir, |_| false);
        // Even if a subsequent launch overwrites live vk.log, the salvaged report keeps the old one.
        std::fs::write(live_dir.join("vk.log"), "vkback: overwritten after salvage\n").unwrap();

        let start = Instant::now();
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "startup crash prompt must not block the UI thread"
        );

        let s = app.global::<AppState>();
        assert_eq!(
            s.get_sheet(),
            SheetKind::ReportProblem,
            "first open after launcher crash must immediately open the crash report prompt"
        );
        assert!(
            s.get_sheet_title().as_str().contains("Crash recovered"),
            "unexpected sheet title: {:?}",
            s.get_sheet_title()
        );
        let line1 = s.get_report_text().as_str().lines().next().unwrap_or("").to_owned();
        assert!(
            line1.starts_with("[CRASH] ") && line1.contains("simulated launcher panic"),
            "line 1 of report_text must carry [CRASH] + salvaged.reason (#478, #500): {:?}",
            s.get_report_text()
        );
        assert!(
            s.get_report_text().as_str().contains("send the salvaged crash log"),
            "unexpected report prompt text: {:?}",
            s.get_report_text()
        );
        let preview = s.get_report_preview().to_string();
        assert!(
            preview.contains("\"kind\": \"crash\""),
            "startup salvaged crash preview must preserve kind=crash (#500): {preview}"
        );
        assert!(preview.contains("simulated launcher panic"), "preview: {preview}");
        assert!(preview.contains("boxon_gui::main"), "preview: {preview}");
        assert!(preview.contains("pre-crash gpu marker"), "preview: {preview}");
        assert!(preview.contains("launcher startup ok"), "preview: {preview}");
        assert!(
            preview.contains("child stdout line before panic"),
            "preview: {preview}"
        );
        assert!(
            ctrl.inner.borrow().pending_local_report_id.is_some(),
            "salvaged local_report_id must be bound for Send / Save / GitHub"
        );

        // Dismissing the sheet clears the pending local report binding and auto-filled text.
        ctrl.inner.borrow_mut().close_sheet(&app);
        assert_eq!(s.get_sheet(), SheetKind::None);
        assert!(ctrl.inner.borrow().pending_local_report_id.is_none());
        assert!(s.get_report_text().is_empty());
    }

    #[test]
    fn low_vram_controls_step_end_to_end_into_overlay_conf_503() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        // Step shadow quality from native (idx 2) -> quarter (idx 0) via +1 wrap.
        s.invoke_step(SharedString::from("tune.shadow-quality"), 1);
        // Step mip drop from 0 -> 3 via -1 wrap.
        s.invoke_step(SharedString::from("dev.mip-drop"), -1);
        // Step max_tex_dim from 0 (idx 0) -> 512 (idx 3) via +3 steps.
        for _ in 0..3 {
            s.invoke_step(SharedString::from("dev.max-tex-dim"), 1);
        }
        ctrl.drive_pending();

        let cfg = core.config();
        assert_eq!(cfg.shadow_scale, "quarter");
        assert_eq!(cfg.mip_drop, 3);
        assert_eq!(cfg.max_tex_dim, 512);

        let body = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(body.contains("shadow_scale = quarter\n"), "overlay.conf:\n{body}");
        assert!(body.contains("mip_drop = 3\n"), "overlay.conf:\n{body}");
        assert!(body.contains("max_tex_dim = 512\n"), "overlay.conf:\n{body}");
    }

    #[test]
    fn kbm_phase4_settings_capture_and_mouse_token_binding_515() {
        assert_eq!(slint_token_to_dom_code("Mouse1").as_deref(), Some("Mouse1"));
        assert_eq!(slint_token_to_dom_code("Mouse2").as_deref(), Some("Mouse2"));
        assert_eq!(slint_token_to_dom_code("WheelUp").as_deref(), Some("WheelUp"));
        assert_eq!(slint_token_to_dom_code(" ").as_deref(), Some("Space"));
        assert_eq!(slint_token_to_dom_code("f").as_deref(), Some("KeyF"));
        assert_eq!(slint_token_to_dom_code("5").as_deref(), Some("Digit5"));
        assert_eq!(slint_token_to_dom_code("ShiftLeft").as_deref(), Some("ShiftLeft"));

        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl =
            GuiController::attach_headless_for_test(&app, Arc::clone(&core), Some(Shell::Desktop));
        let s = app.global::<AppState>();

        s.invoke_activate(SharedString::from("system.keyboard"));
        assert_eq!(s.get_sheet(), SheetKind::Keyboard);

        s.invoke_step(SharedString::from("keys.preset"), 1);
        s.invoke_step(SharedString::from("keys.mouse-sens"), 1);
        s.invoke_step(SharedString::from("keys.mouse-invert-y"), 1);
        s.invoke_step(SharedString::from("keys.sprint-mode"), 1);
        s.invoke_step(SharedString::from("keys.control-legend"), 1);
        ctrl.drive_pending();

        let cfg = core.config();
        assert_eq!(cfg.key_preset, "legacy");
        assert!((cfg.mouse_sensitivity - 1.25).abs() < 1e-4);
        assert!(cfg.mouse_invert_y);
        assert_eq!(cfg.sprint_mode, "toggle");
        assert!(cfg.control_legend);

        // Activate an action row -> capture modal opens -> capture Mouse3 -> binding persists.
        s.invoke_activate(SharedString::from("keys.action.a"));
        assert!(s.get_capture_bind_active());
        s.invoke_bind_captured(SharedString::from("Mouse3"));
        assert!(!s.get_capture_bind_active());
        let cfg = core.config();
        let view = keys::view_with_preset(
            &cfg.key_bindings,
            &cfg.key_layout,
            boxon_core::key_bindings::BindingPreset::parse(&cfg.key_preset),
            &Default::default(),
        );
        let a_row = view.actions.iter().find(|a| a.id == "a").unwrap();
        assert_eq!(a_row.keys.first().map(|k| k.label.as_str()), Some("MMB"));
    }

    #[test]
    fn preflight_vc_redist_input_isolation_capture_clear_and_rumble_sync_538() {
        boxon_ui::overlay_host::install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let app = BoxonApp::new().unwrap();
        let ctrl = GuiController::attach_headless_for_test(
            &app,
            Arc::clone(&core),
            Some(Shell::Desktop),
        );
        let s = app.global::<AppState>();

        // 1. select_preflight_banner surfaces missing vc_redist with copyable winget command.
        let hw = crate::gpu::HardwareReport {
            gpus: Vec::new(),
            selected_gpu: None,
            checks: vec![crate::gpu::vc_redist_check_from_missing(&["vcruntime140.dll"])],
            hdr10: None,
        };
        let banner = select_preflight_banner(&hw, false, &std::collections::HashSet::new())
            .expect("vc_redist fault must surface in preflight banner (#538)");
        assert_eq!(banner.id, "vc_redist");
        assert_eq!(banner.copy_cmd, Some(crate::gpu::VC_REDIST_FIX_CMD));

        // 2. Shared AppState.input-text clears on sheet transitions (PresetSave -> PresetImport).
        s.invoke_open_sheet(SheetKind::PresetSave);
        assert_eq!(s.get_input_text().as_str(), "My preset");
        s.invoke_open_sheet(SheetKind::PresetImport);
        assert_eq!(
            s.get_input_text().as_str(),
            "",
            "PresetSave default name must never leak into PresetImport (#538)"
        );

        // 3. Closing Keyboard sheet clears capture-bind-active.
        s.invoke_open_sheet(SheetKind::Keyboard);
        s.invoke_activate(SharedString::from("keys.action.a"));
        assert!(s.get_capture_bind_active());
        s.invoke_close_sheet();
        assert!(
            !s.get_capture_bind_active(),
            "closing Keyboard sheet must cancel active key capture (#538)"
        );

        // 4. Stepping system.rumble-gain re-enables ui_haptics after system.vibration turned off.
        s.invoke_step(SharedString::from("system.vibration"), 1);
        assert!(!core.config().ui_haptics);
        s.invoke_step(SharedString::from("system.rumble-gain"), 1);
        let cfg = core.config();
        assert!(
            cfg.ui_haptics && cfg.rumble_gain_db > -29.0,
            "stepping rumble-gain must resync ui_haptics (#538): {cfg:?}"
        );

        // 5. sync_all refreshes an open Keyboard sheet after external Quick Menu config edits.
        s.invoke_open_sheet(SheetKind::Keyboard);
        let mut cfg = core.config();
        cfg.mouse_invert_y = true;
        core.save_and_sync_overlay(cfg).unwrap();
        ctrl.inner.borrow().sync_all(&app);
        let kb_secs: Vec<_> = s.get_sheet_sections().iter().collect();
        let inv = kb_secs
            .iter()
            .flat_map(|sec| sec.items.iter().collect::<Vec<_>>())
            .find(|item| item.id.as_str() == "keys.mouse-invert-y")
            .expect("keys.mouse-invert-y row");
        assert!(
            inv.checked,
            "sync_all must refresh open Keyboard sheet after Quick Menu edits (#538)"
        );
    }

    #[test]
    fn extra_args_editor_report_live_preview_and_update_banner_label_540() {
        install_headless_platform();
        let dir = tempfile::tempdir().unwrap();
        let core = Arc::new(AppCore::new_with_dirs(dir.path().to_path_buf(), true));
        let (app, _window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let ctrl = GuiController::attach_headless_for_test(&app, Arc::clone(&core), None);
        let s = app.global::<AppState>();

        // 1. Custom dev.extra-args editing preserves custom arguments with shell-like quoting.
        let mut cfg = core.config();
        cfg.extra_args = vec![
            "--custom-flag".to_owned(),
            "--path=two words".to_owned(),
            "literal\"quote".to_owned(),
        ];
        core.save_and_sync_overlay(cfg).unwrap();

        s.invoke_activate(SharedString::from("dev.extra-args"));
        assert_eq!(s.get_sheet(), SheetKind::ExtraArgs);
        let prefilled = s.get_input_text().to_string();
        assert_eq!(
            parse_extra_args(&prefilled).unwrap(),
            vec![
                "--custom-flag".to_owned(),
                "--path=two words".to_owned(),
                "literal\"quote".to_owned(),
            ],
            "reopening dev.extra-args must preserve existing arguments losslessly (#540)"
        );

        // Unclosed quote rejects cleanly without clobbering saved arguments.
        s.set_input_text(SharedString::from("--flag \"unterminated"));
        s.invoke_activate(SharedString::from("dev.extra-args.save"));
        assert!(s.get_toast_message().as_str().contains("Unclosed quote"));
        assert_eq!(core.config().extra_args.len(), 3);

        // Saving edited quoted args persists them and closes the sheet.
        s.set_input_text(SharedString::from("--trace 'my value' --threads 4"));
        s.invoke_activate(SharedString::from("dev.extra-args.save"));
        assert_eq!(s.get_sheet(), SheetKind::None);
        assert_eq!(
            core.config().extra_args,
            vec![
                "--trace".to_owned(),
                "my value".to_owned(),
                "--threads".to_owned(),
                "4".to_owned(),
            ]
        );

        // Clear button clears extra_args cleanly.
        s.invoke_activate(SharedString::from("dev.extra-args"));
        s.invoke_activate(SharedString::from("dev.extra-args.clear"));
        assert!(core.config().extra_args.is_empty());

        // 2. ReportForm live preview updates immediately on report.text-edited.
        s.invoke_open_sheet(SheetKind::ReportProblem);
        let before_preview = s.get_report_preview().to_string();
        s.set_report_text(SharedString::from("Unique #540 live preview note"));
        s.invoke_activate(SharedString::from("report.text-edited"));
        let after_preview = s.get_report_preview().to_string();
        assert_ne!(before_preview, after_preview);
        assert!(
            after_preview.contains("Unique #540 live preview note"),
            "report preview must refresh live when text is edited (#540): {after_preview}"
        );
        s.invoke_close_sheet();

        // 3. UpdateBanner shows "Install now" before download and "Restart now" once installed.
        *core.update_check.lock().unwrap() = Some(crate::updater::UpdateCheckDto {
            current_version: "0.17.1".to_owned(),
            latest_version: "0.17.2".to_owned(),
            tag_name: "v0.17.2".to_owned(),
            channel: crate::updater::UpdateChannel::Stable,
            update_available: true,
            skipped: false,
            shader_reprep_required: false,
            release_url: String::new(),
            release_notes: String::new(),
            install_kind: crate::updater::InstallKind::PortableLinux {
                root: dir.path().to_path_buf(),
                exe: dir.path().join("boxon-gui"),
            },
            install_label: "Portable".to_owned(),
            can_self_update: true,
            disabled_reason: None,
            target_asset_name: None,
        });
        *core.update_installed.lock().unwrap() = None;
        ctrl.inner.borrow().sync_all(&app);
        assert!(s.get_update_visible());
        assert!(s.get_update_can_restart());
        assert_eq!(s.get_update_action_label().as_str(), "Install now");

        *core.update_installed.lock().unwrap() = Some(("0.17.2".to_owned(), true));
        ctrl.inner.borrow().sync_all(&app);
        assert_eq!(s.get_update_action_label().as_str(), "Restart now");

        // 4. overlay.conf writes rumble_gain_db for live HLE reload + true mute.
        let mut cfg = core.config();
        cfg.rumble_gain_db = -30.0;
        core.save_and_sync_overlay(cfg).unwrap();
        let conf_text = std::fs::read_to_string(dir.path().join("overlay.conf")).unwrap();
        assert!(
            conf_text.contains("rumble_gain_db = -30.0\n"),
            "overlay.conf must persist rumble_gain_db for live HLE reload (#540):\n{conf_text}"
        );
        assert_eq!(
            boxon_core::live_config::parse_haptics_overlay_conf(&conf_text, 0.0),
            -30.0
        );
    }
}

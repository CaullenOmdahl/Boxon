//! Boxon native Slint launcher entry point (#339).
//!
//! # Ownership and data flow
//!
//! * Parses CLI shell selection (`--leanback`, `--bigscreen`, `--desktop`), `--version`, and
//!   `--help`, with automatic Leanback detection under Gamescope / Steam Gamepad UI sessions.
//! * Cleans up any leftover self-update `.old` executable via [`updater::cleanup_stale_old_exe`].
//! * Owns the shared [`backend::AppCore`], constructs the native [`boxon_ui::BoxonApp`] window,
//!   attaches [`ui_controller::GuiController`], installs an explicit close-request handler, and
//!   drives [`slint::run_event_loop_until_quit`] so hiding the launcher window on
//!   [`backend::SessionEvent::GameStarted`] keeps the supervisor and Quick Menu alive while playing.
//!
//! # Threading
//!
//! * Runs the Slint event loop and [`GuiController`] strictly on the main UI thread.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod config;
mod controllers;
mod crash;
mod desktop;
mod gamepad;
mod gpu;
mod gpu_bench;
mod gpu_bench_spv;
mod keys;
mod library;
mod overlay_worker;
mod presets;
mod runner;
mod runtime_installer;
mod saves;
mod telemetry;
mod ui_controller;
mod updater;

use std::sync::Arc;

use boxon_ui::{BoxonApp, Shell};
use slint::ComponentHandle;

enum CliAction {
    Run(Option<Shell>),
    Help,
    Version,
}

fn parse_cli_action<I, S>(args: I, env_lookup: impl Fn(&str) -> Option<String>) -> Result<CliAction, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut shell: Option<Shell> = None;
    for arg in args {
        match arg.as_ref() {
            "--leanback" | "--bigscreen" => shell = Some(Shell::Leanback),
            "--desktop" => shell = Some(Shell::Desktop),
            "-V" | "--version" => return Ok(CliAction::Version),
            "-h" | "--help" => return Ok(CliAction::Help),
            other => {
                return Err(format!("Unknown argument: {other}\nTry `--help` for usage."));
            }
        }
    }
    if shell.is_none() && env_requests_leanback(env_lookup) {
        shell = Some(Shell::Leanback);
    }
    Ok(CliAction::Run(shell))
}

fn env_requests_leanback(env_lookup: impl Fn(&str) -> Option<String>) -> bool {
    let gamescope = env_lookup("GAMESCOPE_WAYLAND_DISPLAY")
        .is_some_and(|v| !v.trim().is_empty());
    let gamepad_ui = env_lookup("STEAM_GAMEPADUI").as_deref() == Some("1");
    let tenfoot = env_lookup("SteamTenfoot").as_deref() == Some("1");
    gamescope || gamepad_ui || tenfoot
}

fn print_help() {
    println!(
        "boxon-gui {}\nNative Boxon launcher (Desktop & 10-foot Leanback shell)\n\n\
         USAGE:\n  boxon-gui [OPTIONS]\n\n\
         OPTIONS:\n  --desktop              Force Desktop shell\n  \
         --leanback, --bigscreen  Force 10-foot TV / controller Leanback shell\n  \
         -V, --version          Print version and exit\n  \
         -h, --help             Print this help message",
        env!("CARGO_PKG_VERSION")
    );
}

/// Wires OS window-close requests (`X`, `Alt+F4`, compositor close) to stop any active
/// warm/game session and quit the event loop.
///
/// INVARIANT (#339): `main` runs [`slint::run_event_loop_until_quit`] so programmatic
/// `app.hide()` on `SessionEvent::GameStarted` keeps `boxon-gui` (and `ProcessSupervisor` +
/// `overlay_worker`) alive while the game runs. Only explicit window-close requests or
/// self-update restarts may terminate the event loop.
fn install_window_close_handler(
    app: &BoxonApp,
    core: Arc<backend::AppCore>,
    mut on_quit: impl FnMut() + 'static,
) {
    app.window().on_close_requested(move || {
        core.stop_active();
        on_quit();
        slint::CloseRequestResponse::HideWindow
    });
}

fn main() {
    // INVARIANT (#508): Disable broken Windows OEM `VK_LAYER_AMD_switchable_graphics` before
    // spawning background threads or loading `vulkan-1.dll` (preserves explicit user overrides).
    gpu_bench::disable_broken_windows_vk_layers();

    let action = match parse_cli_action(std::env::args().skip(1), |k| std::env::var(k).ok()) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };

    let initial_shell = match action {
        CliAction::Help => {
            print_help();
            return;
        }
        CliAction::Version => {
            println!("boxon-gui {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        CliAction::Run(shell) => shell,
    };

    updater::cleanup_stale_old_exe();

    // INVARIANT (#376): register the UI event-loop thread and construct `AppCore` without
    // blocking on Wine GPU probes or recursive library scans so the window shows immediately.
    backend::register_ui_event_loop_thread();
    let core = Arc::new(backend::AppCore::new_deferred());
    let data_dir = core.data_dir();
    // INVARIANT (#474): salvage any pending panic breadcrumb or stale active-session sentinel
    // BEFORE rotating `launcher.log`, writing the new `active-session.json`, or starting any
    // warm/game launch that could overwrite `vk.log` or `last-session.log`.
    core.salvage_pending_crash_on_startup();
    crash::init_launcher_log(&data_dir);
    crash::install_panic_hook(data_dir.clone());
    let _session_guard = crash::ActiveSessionGuard::enter(data_dir.clone());

    let app = match BoxonApp::new() {
        Ok(a) => a,
        Err(err) => {
            let msg = format!("Failed to initialize Boxon UI window: {err}");
            eprintln!("{msg}");
            crash::record_fatal_error(&data_dir, "slint-init", &msg);
            std::process::exit(1);
        }
    };
    let _controller = ui_controller::GuiController::attach(&app, Arc::clone(&core), initial_shell);
    install_window_close_handler(&app, Arc::clone(&core), || {
        let _ = slint::quit_event_loop();
    });

    if let Err(err) = app.show().and_then(|()| slint::run_event_loop_until_quit()) {
        let msg = format!("Boxon UI exited with error: {err}");
        eprintln!("{msg}");
        crash::record_fatal_error(&data_dir, "slint-event-loop", &msg);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_flags_and_env_auto_detect_shell_mode() {
        let empty_env = |_: &str| None;
        assert!(matches!(
            parse_cli_action(["--leanback"], empty_env).unwrap(),
            CliAction::Run(Some(Shell::Leanback))
        ));
        assert!(matches!(
            parse_cli_action(["--bigscreen"], empty_env).unwrap(),
            CliAction::Run(Some(Shell::Leanback))
        ));
        assert!(matches!(
            parse_cli_action(["--desktop"], empty_env).unwrap(),
            CliAction::Run(Some(Shell::Desktop))
        ));
        assert!(matches!(
            parse_cli_action(["--version"], empty_env).unwrap(),
            CliAction::Version
        ));
        assert!(matches!(
            parse_cli_action(["-h"], empty_env).unwrap(),
            CliAction::Help
        ));
        assert!(matches!(
            parse_cli_action(Vec::<&str>::new(), empty_env).unwrap(),
            CliAction::Run(None)
        ));

        // Gamescope / Steam Gamepad UI triggers automatic Leanback when no CLI override is given.
        assert!(matches!(
            parse_cli_action(Vec::<&str>::new(), |k| {
                (k == "GAMESCOPE_WAYLAND_DISPLAY").then(|| "gamescope-0".to_owned())
            })
            .unwrap(),
            CliAction::Run(Some(Shell::Leanback))
        ));
        assert!(matches!(
            parse_cli_action(["--desktop"], |k| {
                (k == "STEAM_GAMEPADUI").then(|| "1".to_owned())
            })
            .unwrap(),
            CliAction::Run(Some(Shell::Desktop))
        ));
        assert!(parse_cli_action(["--bogus-flag"], empty_env).is_err());
    }

    #[test]
    fn window_close_handler_stops_active_session_and_quits_only_on_os_close() {
        use std::cell::Cell;
        use std::rc::Rc;

        boxon_ui::overlay_host::install_headless_platform();
        let (app, window) =
            boxon_ui::overlay_host::headless_window(BoxonApp::new).expect("headless BoxonApp");
        let temp = tempfile::tempdir().expect("tempdir");
        let core = Arc::new(backend::AppCore::new_with_dirs(
            temp.path().to_path_buf(),
            true,
        ));
        core.launch_ctrl.reset();

        let quits = Rc::new(Cell::new(0usize));
        let quits_cb = Rc::clone(&quits);
        install_window_close_handler(&app, Arc::clone(&core), move || {
            quits_cb.set(quits_cb.get() + 1);
        });

        app.show().expect("show window");
        app.hide().expect("hide window during active session");
        app.show().expect("restore window after session");
        assert_eq!(
            quits.get(),
            0,
            "programmatic hide()/show() must never invoke the quit handler"
        );
        assert!(
            !core.launch_ctrl.is_stop_requested(),
            "programmatic hide()/show() must not stop the active session"
        );

        window.dispatch_event(slint::platform::WindowEvent::CloseRequested);
        assert_eq!(
            quits.get(),
            1,
            "OS CloseRequested must invoke the quit handler"
        );
        assert!(
            core.launch_ctrl.is_stop_requested(),
            "OS CloseRequested must request stop on the active session"
        );
    }
}

//! Boxon native Slint launcher entry point (#339).
//!
//! # Ownership and data flow
//!
//! * Parses CLI shell selection (`--leanback`, `--bigscreen`, `--desktop`), `--version`, and
//!   `--help`, with automatic Leanback detection under Gamescope / Steam Gamepad UI sessions.
//! * Cleans up any leftover self-update `.old` executable via [`updater::cleanup_stale_old_exe`].
//! * Owns the shared [`backend::AppCore`], constructs the native [`boxon_ui::BoxonApp`] window,
//!   attaches [`ui_controller::GuiController`], and enters Slint's main event loop.
//!
//! # Threading
//!
//! * Runs the Slint event loop and [`GuiController`] strictly on the main UI thread.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod config;
mod controllers;
mod desktop;
mod gamepad;
mod gpu;
mod keys;
mod library;
mod overlay_worker;
mod presets;
mod runner;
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

fn main() {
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

    let core = Arc::new(backend::AppCore::new());
    let app = match BoxonApp::new() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Failed to initialize Boxon UI window: {err}");
            std::process::exit(1);
        }
    };
    let _controller = ui_controller::GuiController::attach(&app, Arc::clone(&core), initial_shell);

    if let Err(err) = app.run() {
        eprintln!("Boxon UI exited with error: {err}");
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
}

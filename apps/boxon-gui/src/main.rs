//! Multi-title desktop launcher GUI for the Boxon Custom Software Runtime.
//!
//! # Ownership & Threading
//! [`backend::AppState`] owns all persistent configuration, discovered library state, hardware
//! probe reports, and active child-process controllers behind `Mutex` / `Arc` guards managed by
//! Tauri's runtime across UI invoke worker threads and detached warm/launch background threads.
//!
//! # Dataflow
//! Tauri webview IPC invocations dispatch through `tauri::generate_handler!` into [`backend`] and
//! [`plugins`], which validate user inputs, mutate configuration/save/plugin stores atomically, and
//! stream asynchronous warm/launch progress and session logs back to the frontend via Tauri events.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod config;
mod desktop;
mod gpu;
mod library;
mod plugins;
mod runner;
mod saves;
mod schema;

use backend::AppState;

fn main() {
    tauri::Builder::default()
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            backend::get_bootstrap,
            backend::save_config,
            backend::auto_tune_system,
            backend::rescan_library,
            backend::refresh_hardware,
            backend::get_title_art,
            backend::get_title_override,
            backend::save_title_override_cmd,
            backend::reset_title_override_cmd,
            backend::launch_title,
            backend::warm_title,
            backend::stop_active,
            backend::skip_warm_to_launch,
            backend::get_session_logs,
            backend::clear_session_logs,
            backend::open_diagnostic_log,
            backend::trigger_diagnostic_capture,
            backend::clear_shader_cache,
            backend::pick_directory,
            backend::pick_file_dialog,
            backend::open_folder,
            backend::build_diagnostics,
            backend::list_saves,
            backend::backup_saves,
            backend::export_save,
            backend::import_save,
            backend::load_profile,
            backend::save_profile,
            plugins::list_plugins,
            plugins::install_plugin_package,
            plugins::uninstall_plugin_package,
            plugins::set_plugin_enabled,
            plugins::save_plugin_settings,
            plugins::save_plugin_keybind,
            plugins::get_plugins_dir,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Boxon Launcher");
}

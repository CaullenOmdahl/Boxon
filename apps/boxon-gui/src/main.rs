//! Multi-title desktop launcher GUI for the Boxon Custom Software Runtime.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod config;
mod controllers;
mod desktop;
mod gpu;
mod keys;
mod library;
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
            keys::key_bindings_view,
            keys::key_bindings_edit,
            controllers::controllers_view,
            controllers::controllers_edit,
            controllers::controllers_detect,
            controllers::controllers_db_check,
            controllers::controllers_prompt_status,
            controllers::controllers_cal_preview,
            controllers::controllers_cal_get,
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
        ])
        .run(tauri::generate_context!())
        .expect("error while running Boxon Launcher");
}

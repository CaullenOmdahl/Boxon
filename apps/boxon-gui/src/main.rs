//! Multi-title desktop launcher GUI for the Boxon Custom Software Runtime.

mod config;
mod library;
mod runner;
mod saves;
mod schema;
mod ui;

use ui::BoxonApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "Boxon — Custom Software Runtime Launcher",
        options,
        Box::new(|_cc| Ok(Box::new(BoxonApp::new()))),
    )
}

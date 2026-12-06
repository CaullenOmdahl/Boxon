//! Multi-title desktop launcher GUI for the Boxon Custom Software Runtime.

mod config;
mod desktop;
mod gpu;
mod library;
mod runner;
mod saves;
mod schema;
mod theme;
mod ui;

use eframe::egui;
use ui::BoxonApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1120.0, 760.0])
            .with_min_inner_size([860.0, 580.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Boxon — Custom Software Runtime",
        options,
        Box::new(|_cc| Ok(Box::new(BoxonApp::new()))),
    )
}

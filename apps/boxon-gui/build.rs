//! Build script for `boxon-gui`: ensures `icons/icon.ico` exists from `icons/icon.png` for
//! Windows resource compilation before invoking `tauri_build::build()`.

use std::path::Path;

fn ensure_windows_ico() {
    let ico_path = Path::new("icons/icon.ico");
    let png_path = Path::new("icons/icon.png");
    println!("cargo:rerun-if-changed=icons/icon.png");
    if ico_path.is_file() {
        return;
    }
    let Ok(png) = std::fs::read(png_path) else {
        return;
    };
    let mut ico = Vec::with_capacity(22 + png.len());
    // ICONDIR: reserved=0, type=1 (ICO), count=1
    ico.extend_from_slice(&[0, 0, 1, 0, 1, 0]);
    // ICONDIRENTRY: 256x256 (0, 0), 0 palette, 0 reserved, 1 plane, 32 bpp, size, offset=22
    ico.extend_from_slice(&[0, 0, 0, 0, 1, 0, 32, 0]);
    ico.extend_from_slice(&(png.len() as u32).to_le_bytes());
    ico.extend_from_slice(&22u32.to_le_bytes());
    ico.extend_from_slice(&png);
    let _ = std::fs::write(ico_path, ico);
}

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        ensure_windows_ico();
    }
    tauri_build::build();
}

//! External Slint overlay shared-memory bridge for `vkback` (#339).
//!
//! Ownership & threading: lazily opens the shared-memory backing file named by `VKB_OVERLAY_SHM`
//! once (`OnceLock<Option<OverlayShm>>`). When unset or unreadable, every query is a zero-cost
//! no-op and `vkback` falls back to its built-in `F10` bitmap menu (`present/menu.rs`) so
//! standalone CLI / smoke-gate runs remain 100% untouched.
//!
//! All reads and writes go through lock-free atomics and the seqlock in
//! `boxon_formats::overlay_shm::OverlayShm`, so the renderer thread never blocks on the launcher.
//!
//! INVARIANT (#339): `vkback` never links `slint` or any GUI crate; it consumes premultiplied
//! RGBA8 pixels and `(game_dim, ui_nits)` metadata exclusively through `boxon_formats::overlay_shm`.

use std::path::Path;
use std::sync::OnceLock;

use boxon_formats::overlay_shm::{DEFAULT_UI_NITS, OverlayShm, nav as shm_nav};

/// Premultiplied RGBA8 external overlay panel geometry and HDR/dimming metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayPanel {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub game_dim: f32,
    pub ui_nits: f32,
}

fn shm() -> Option<&'static OverlayShm> {
    static SHM: OnceLock<Option<OverlayShm>> = OnceLock::new();
    SHM.get_or_init(|| {
        let raw = crate::envc!("VKB_OVERLAY_SHM").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match OverlayShm::open(Path::new(trimmed)) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("vkback ext_overlay: failed to open VKB_OVERLAY_SHM={trimmed:?}: {e}");
                None
            }
        }
    })
    .as_ref()
}

/// Maps `config_overlay::NAV_*` (`1..=9`) to `overlay_shm::nav::*`.
fn map_nav_code(act: u64) -> Option<u32> {
    use crate::config_overlay::{
        NAV_BACK, NAV_CONFIRM, NAV_CONFIRM_RELEASE, NAV_DOWN, NAV_LEFT, NAV_NEXT_TAB, NAV_PREV_TAB,
        NAV_RIGHT, NAV_TOGGLE, NAV_UP,
    };
    match act {
        NAV_TOGGLE => Some(shm_nav::TOGGLE),
        NAV_UP => Some(shm_nav::UP),
        NAV_DOWN => Some(shm_nav::DOWN),
        NAV_LEFT => Some(shm_nav::LEFT),
        NAV_RIGHT => Some(shm_nav::RIGHT),
        NAV_CONFIRM => Some(shm_nav::CONFIRM),
        NAV_BACK => Some(shm_nav::BACK),
        NAV_PREV_TAB => Some(shm_nav::PREV_TAB),
        NAV_NEXT_TAB => Some(shm_nav::NEXT_TAB),
        NAV_CONFIRM_RELEASE => Some(shm_nav::CONFIRM_RELEASE),
        _ => None,
    }
}

/// Returns `true` when an external Slint overlay SHM mapping is active for this session.
#[inline]
pub fn is_active() -> bool {
    shm().is_some()
}

/// Reads whether the external overlay sheet is currently open in shared memory.
#[inline]
pub fn is_open() -> bool {
    shm().is_some_and(OverlayShm::is_open)
}

/// Synchronizes `config_overlay` open state into the external overlay shared memory.
pub fn sync_open(open: bool) {
    if let Some(s) = shm() {
        s.set_open(open);
    }
}

/// Forwards a `config_overlay::NAV_*` (`1..=9`) action into the shared-memory SPSC nav ring.
pub fn push_nav(act: u64) {
    if let Some(s) = shm()
        && let Some(code) = map_nav_code(act)
    {
        let _ = s.push_nav(code);
    }
}

/// Publishes the presenter's current swapchain dimensions and HDR10 status to the launcher overlay.
pub fn publish_host_state(ew: u32, eh: u32, hdr_active: bool) {
    if let Some(s) = shm() {
        s.publish_host_state(ew, eh, hdr_active);
    }
}

/// Drains one-shot `(quit_requested, shot_requested)` flags from the external overlay.
pub fn take_quit_and_shot() -> (bool, bool) {
    shm().map_or((false, false), |s| {
        (s.take_quit_requested(), s.take_shot_requested())
    })
}

fn read_panel_from(s: &OverlayShm, dst: &mut Vec<u32>) -> Option<OverlayPanel> {
    let meta = s.read_frame_into(dst)?;
    if meta.w == 0 || meta.h == 0 {
        return None;
    }
    let game_dim = if meta.game_dim.is_finite() {
        meta.game_dim.clamp(0.0, 1.0)
    } else {
        0.40
    };
    let ui_nits = if meta.ui_nits.is_finite() {
        meta.ui_nits.clamp(40.0, 1000.0)
    } else {
        DEFAULT_UI_NITS
    };
    Some(OverlayPanel {
        x: meta.x,
        y: meta.y,
        w: meta.w,
        h: meta.h,
        game_dim,
        ui_nits,
    })
}

/// Reads the latest consistent premultiplied RGBA8 overlay panel into `dst` without blocking.
pub fn read_panel(dst: &mut Vec<u32>) -> Option<OverlayPanel> {
    read_panel_from(shm()?, dst)
}

fn compositor_params_from(s: &OverlayShm, menu_open: bool) -> (f32, f32) {
    if !menu_open {
        return (0.0, 0.0);
    }
    let (game_dim, ui_nits) = s.read_compositor_params();
    let overlay_dim = (1.0 - game_dim).clamp(0.0, 1.0);
    let overlay_max_y = if overlay_dim > 0.0 {
        (ui_nits / crate::hdr::PQ_MAX_NITS).max(0.0)
    } else {
        0.0
    };
    (overlay_dim, overlay_max_y)
}

/// Returns `(overlay_dim, overlay_max_y)` for [`super::compose::Frame::push_with_overlay`].
///
/// Returns `(0.0, 0.0)` whenever the overlay is closed or external SHM is inactive, keeping
/// INVARIANT (#217) push constants bit-identical on normal frames.
pub fn compositor_params(menu_open: bool) -> (f32, f32) {
    if !menu_open {
        return (0.0, 0.0);
    }
    shm().map_or((0.0, 0.0), |s| compositor_params_from(s, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn nav_codes_map_one_to_one_with_overlay_shm() {
        use crate::config_overlay::*;
        assert_eq!(map_nav_code(NAV_TOGGLE), Some(shm_nav::TOGGLE));
        assert_eq!(map_nav_code(NAV_UP), Some(shm_nav::UP));
        assert_eq!(map_nav_code(NAV_DOWN), Some(shm_nav::DOWN));
        assert_eq!(map_nav_code(NAV_LEFT), Some(shm_nav::LEFT));
        assert_eq!(map_nav_code(NAV_RIGHT), Some(shm_nav::RIGHT));
        assert_eq!(map_nav_code(NAV_CONFIRM), Some(shm_nav::CONFIRM));
        assert_eq!(map_nav_code(NAV_BACK), Some(shm_nav::BACK));
        assert_eq!(map_nav_code(NAV_PREV_TAB), Some(shm_nav::PREV_TAB));
        assert_eq!(map_nav_code(NAV_NEXT_TAB), Some(shm_nav::NEXT_TAB));
        assert_eq!(map_nav_code(NAV_CONFIRM_RELEASE), Some(shm_nav::CONFIRM_RELEASE));
        assert_eq!(map_nav_code(0), None);
        assert_eq!(map_nav_code(99), None);
    }

    #[test]
    fn compositor_params_and_panel_read_roundtrip() {
        static SEQ: AtomicU32 = AtomicU32::new(1);
        let dir = std::env::temp_dir().join(format!(
            "vkback-ext-overlay-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        // Closed menu yields (0.0, 0.0) regardless of SHM params (INVARIANT #217).
        assert_eq!(compositor_params_from(&guest, false), (0.0, 0.0));

        let px = vec![0xFFAA_BBCCu32; 16 * 8];
        assert!(host.write_frame(20, 10, 16, 8, 0.25, 250.0, &px));

        let (dim, max_y) = compositor_params_from(&guest, true);
        assert!((dim - 0.75).abs() < 1e-6);
        assert!((max_y - 250.0 / crate::hdr::PQ_MAX_NITS).abs() < 1e-6);

        let mut dst = Vec::new();
        let panel = read_panel_from(&guest, &mut dst).expect("panel read");
        assert_eq!(panel.x, 20);
        assert_eq!(panel.y, 10);
        assert_eq!(panel.w, 16);
        assert_eq!(panel.h, 8);
        assert!((panel.game_dim - 0.25).abs() < 1e-6);
        assert!((panel.ui_nits - 250.0).abs() < 1e-6);
        assert_eq!(dst, px);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

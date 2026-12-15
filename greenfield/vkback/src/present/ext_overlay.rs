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
use std::sync::{Mutex, OnceLock};

use boxon_formats::overlay_shm::{
    DEFAULT_UI_NITS, OVERLAY_HEARTBEAT_STALE_MS, OverlayFrameMeta, OverlayRead, OverlayShm,
    nav as shm_nav,
};

/// Premultiplied RGBA8 external overlay panel geometry and HDR/dimming metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayPanel {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Pixel buffer width in the staging/GPU buffer (equals `w` on 1:1 screens, differs when scaled #400).
    pub src_w: u32,
    /// Pixel buffer height in the staging/GPU buffer (equals `h` on 1:1 screens, differs when scaled #400).
    pub src_h: u32,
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

/// Maps `config_overlay::NAV_*` (`1..=10`, preserving `NAV_ORIGIN_KEYBOARD`) to `overlay_shm::nav::*`.
fn map_nav_code(act: u64) -> Option<u32> {
    use crate::config_overlay::{
        NAV_BACK, NAV_CODE_MASK, NAV_CONFIRM, NAV_CONFIRM_RELEASE, NAV_DOWN, NAV_LEFT,
        NAV_NEXT_TAB, NAV_ORIGIN_KEYBOARD, NAV_PREV_TAB, NAV_RIGHT, NAV_TOGGLE, NAV_UP,
    };
    let from_keyboard = (act & NAV_ORIGIN_KEYBOARD) != 0;
    let base = match act & NAV_CODE_MASK {
        NAV_TOGGLE => shm_nav::TOGGLE,
        NAV_UP => shm_nav::UP,
        NAV_DOWN => shm_nav::DOWN,
        NAV_LEFT => shm_nav::LEFT,
        NAV_RIGHT => shm_nav::RIGHT,
        NAV_CONFIRM => shm_nav::CONFIRM,
        NAV_BACK => shm_nav::BACK,
        NAV_PREV_TAB => shm_nav::PREV_TAB,
        NAV_NEXT_TAB => shm_nav::NEXT_TAB,
        NAV_CONFIRM_RELEASE => shm_nav::CONFIRM_RELEASE,
        _ => return None,
    };
    Some(if from_keyboard {
        shm_nav::tag_keyboard(base)
    } else {
        base
    })
}

/// Returns `true` when an external Slint overlay SHM mapping is attached **and** its worker
/// heartbeat is live (not missing, stale, or stuck mid-write at an odd `frame_seq`) (#396).
#[inline]
pub fn is_active() -> bool {
    shm().is_some_and(is_shm_active)
}

#[inline]
fn is_shm_active(s: &OverlayShm) -> bool {
    // INVARIANT (#396): Require a live worker heartbeat before treating the external overlay as
    // active so a dead or unstarted worker never masks inputs into an invisible panel; vkback
    // falls back to its built-in F10 menu automatically.
    s.is_worker_alive(OVERLAY_HEARTBEAT_STALE_MS)
}

/// Reads whether the external overlay sheet is currently open in shared memory.
#[inline]
pub fn is_open() -> bool {
    shm().is_some_and(|s| is_shm_active(s) && s.is_open())
}

/// Synchronizes `config_overlay` open state into the external overlay shared memory.
pub fn sync_open(open: bool) {
    if let Some(s) = shm() {
        s.set_open(open);
    }
}

/// Forwards a `config_overlay::NAV_*` (`1..=10`) action into the shared-memory nav ring.
///
/// Serialized with a process-local mutex so concurrent callers (`gameinput` and `vklive::hotkey`)
/// uphold the SPSC ring invariant (#396).
pub fn push_nav(act: u64) {
    static NAV_PUSH_LOCK: Mutex<()> = Mutex::new(());
    if let Some(s) = shm()
        && let Some(code) = map_nav_code(act)
    {
        let _guard = NAV_PUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

/// Non-destructively peeks whether the external overlay has requested a clean quit (#397).
#[inline]
pub fn peek_quit_requested() -> bool {
    shm().is_some_and(|s| s.is_quit_requested())
}

/// Checks whether the overlay worker bumped `config_epoch` since `last_seen` (#393).
///
/// Updates `*last_seen` and returns `true` once per epoch change so the presenter can reload
/// `overlay.conf` without polling the filesystem on steady frames.
pub fn poll_config_epoch(last_seen: &mut u32) -> bool {
    shm().is_some_and(|s| poll_config_epoch_from(s, last_seen))
}

fn poll_config_epoch_from(s: &OverlayShm, last_seen: &mut u32) -> bool {
    let cur = s.config_epoch();
    if cur != *last_seen {
        *last_seen = cur;
        true
    } else {
        false
    }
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
        src_w: meta.w,
        src_h: meta.h,
        game_dim,
        ui_nits,
    })
}

/// Reads the latest consistent premultiplied RGBA8 overlay panel into `dst` without blocking.
#[cfg_attr(not(test), allow(dead_code))]
pub fn read_panel(dst: &mut Vec<u32>) -> Option<OverlayPanel> {
    read_panel_from(shm()?, dst)
}

/// Grace window before `present.rs` falls back to the built-in F10 menu when the external
/// Slint overlay worker is alive yet SHM remains `OverlayRead::Empty` after open (#514).
pub const EMPTY_FALLBACK_GRACE: std::time::Duration = std::time::Duration::from_millis(250);

/// Tracks how long an active external overlay has stayed `Empty` so `present.rs` can fall back
/// to the built-in menu without flickering during the normal ~8 ms first-frame render (#514).
#[derive(Debug, Default)]
pub struct EmptyFallbackGrace {
    empty_since: Option<std::time::Instant>,
    warned: bool,
}

impl EmptyFallbackGrace {
    pub const fn new() -> Self {
        Self { empty_since: None, warned: false }
    }

    /// Resets the grace timer when the overlay closes or external SHM becomes inactive.
    pub fn reset(&mut self) {
        self.empty_since = None;
        self.warned = false;
    }

    /// Updates the grace tracker for one present frame.
    ///
    /// Returns `(use_builtin_fallback, emit_warning_once)`.
    pub fn update(
        &mut self,
        ext_active: bool,
        has_frame: bool,
        now: std::time::Instant,
    ) -> (bool, bool) {
        if !ext_active || has_frame {
            self.reset();
            return (false, false);
        }
        let since = *self.empty_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= EMPTY_FALLBACK_GRACE {
            let emit_warning = !self.warned;
            self.warned = true;
            (true, emit_warning)
        } else {
            (false, false)
        }
    }
}

/// Presenter-owned cache of the last consistent external overlay panel (#395).
///
/// Retains the last consistent frame across `OverlayRead::Busy` (in-progress SHM writes during
/// animations), avoids SHM pixel copies on `OverlayRead::Unchanged`, and invalidates stale frames
/// across `open_epoch` transitions on reopen.
pub struct PanelCache {
    cached: Option<OverlayPanel>,
    cached_seq: u32,
    cached_epoch: u32,
    cached_extent: (u32, u32),
    pixels: Vec<u32>,
    staging: Vec<u32>,
}

impl Default for PanelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl PanelCache {
    pub const fn new() -> Self {
        Self {
            cached: None,
            cached_seq: 0,
            cached_epoch: 0,
            cached_extent: (0, 0),
            pixels: Vec::new(),
            staging: Vec::new(),
        }
    }

    /// Clears the cached panel when the overlay closes, retaining backing `Vec` allocations.
    pub fn reset(&mut self) {
        self.cached = None;
        self.cached_seq = 0;
        self.pixels.clear();
    }

    /// Returns the cropped pixel slice corresponding to the last `Some` returned by [`Self::poll`].
    pub fn cached_pixels(&self) -> &[u32] {
        &self.pixels
    }

    /// Polls the active SHM for the current swapchain extent `(ew, eh)`.
    ///
    /// Returns `(panel, cropped_pixels, seq)` where `seq` uniquely identifies the pixel contents
    /// for `(ew, eh)` so the presenter can also skip redundant GPU buffer uploads.
    pub fn poll(&mut self, ew: u32, eh: u32) -> Option<(OverlayPanel, &[u32], u32)> {
        self.poll_from(shm()?, ew, eh)
    }

    fn poll_from(
        &mut self,
        s: &OverlayShm,
        ew: u32,
        eh: u32,
    ) -> Option<(OverlayPanel, &[u32], u32)> {
        let cur_epoch = s.open_epoch();
        if self.cached_epoch != cur_epoch {
            self.reset();
            self.cached_epoch = cur_epoch;
        }
        let query_seq = if self.cached.is_some() && self.cached_extent == (ew, eh) {
            self.cached_seq
        } else {
            0
        };
        let read = s.read_frame_if_changed(query_seq, &mut self.staging);
        self.apply_read(read, ew, eh)
    }

    fn apply_read(
        &mut self,
        read: OverlayRead,
        ew: u32,
        eh: u32,
    ) -> Option<(OverlayPanel, &[u32], u32)> {
        match read {
            OverlayRead::Updated(meta) => {
                if let Some(panel) = crop_meta_into(meta, ew, eh, &self.staging, &mut self.pixels) {
                    self.cached = Some(panel);
                    self.cached_seq = meta.seq;
                    self.cached_extent = (ew, eh);
                    Some((panel, &self.pixels, self.cached_seq))
                } else {
                    self.reset();
                    None
                }
            }
            // INVARIANT (#395): Retain the last consistent frame on `Busy` (concurrent SHM write)
            // and `Unchanged` (identical `frame_seq`) so animations never blink off and steady
            // frames incur zero SHM pixel copies.
            OverlayRead::Unchanged | OverlayRead::Busy => {
                self.cached
                    .map(|p| (p, self.pixels.as_slice(), self.cached_seq))
            }
            OverlayRead::Empty => {
                self.reset();
                None
            }
        }
    }
}

/// Computes the swapchain destination rectangle `(dst_x, dst_y, dst_w, dst_h)` for an external
/// overlay frame on a `(ew, eh)` swapchain (#400).
///
/// Full-height right-edge Quick Menu sheets (`meta.y == 0`) that were clamped by `MAX_OVERLAY_PIXELS`
/// (e.g. 5120x2160, 7680x4320) or minimum layout size (< 640x360) are anchored flush to the
/// swapchain's right and bottom edges (`dst_x + dst_w == ew`, `dst_y + dst_h == eh`) so `blend.frag`
/// scales them cleanly instead of misplacing or cropping the panel.
pub fn destination_rect(
    meta_x: u32,
    meta_y: u32,
    meta_w: u32,
    meta_h: u32,
    ew: u32,
    eh: u32,
) -> (u32, u32, u32, u32) {
    if meta_w == 0 || meta_h == 0 || ew == 0 || eh == 0 {
        return (0, 0, 0, 0);
    }
    if meta_y == 0 && (meta_x.saturating_add(meta_w) != ew || meta_h != eh) {
        let dst_w = ew.saturating_mul(40).div_ceil(100).clamp(1, ew);
        let dst_h = eh;
        let dst_x = ew - dst_w;
        return (dst_x, 0, dst_w, dst_h);
    }
    let x = meta_x.min(ew - 1);
    let y = meta_y.min(eh - 1);
    let pw = meta_w.min(ew - x);
    let ph = meta_h.min(eh - y);
    (x, y, pw, ph)
}

fn crop_meta_into(
    meta: OverlayFrameMeta,
    ew: u32,
    eh: u32,
    src: &[u32],
    dst: &mut Vec<u32>,
) -> Option<OverlayPanel> {
    if meta.w == 0 || meta.h == 0 || ew == 0 || eh == 0 {
        return None;
    }
    let need_src = (meta.w as usize).checked_mul(meta.h as usize)?;
    if src.len() < need_src {
        return None;
    }
    // INVARIANT (#400): Anchor Quick Menu sheets flush to the right/bottom swapchain edges and
    // retain full uncropped source pixels whenever the worker clamped above MAX_OVERLAY_PIXELS
    // or below 640x360; `blend.frag` scales `(src_w, src_h)` into `(x, y, w, h)`.
    let (x, y, pw, ph) = destination_rect(meta.x, meta.y, meta.w, meta.h, ew, eh);
    if pw == 0 || ph == 0 {
        return None;
    }
    dst.clear();
    dst.reserve(need_src);
    dst.extend_from_slice(&src[..need_src]);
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
        x,
        y,
        w: pw,
        h: ph,
        src_w: meta.w,
        src_h: meta.h,
        game_dim,
        ui_nits,
    })
}

fn compositor_params_from(s: &OverlayShm, menu_open: bool) -> (f32, f32) {
    if !menu_open || !is_shm_active(s) {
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
        assert_eq!(
            map_nav_code(NAV_TOGGLE | crate::config_overlay::NAV_ORIGIN_KEYBOARD),
            Some(shm_nav::tag_keyboard(shm_nav::TOGGLE))
        );
        assert_eq!(
            map_nav_code(NAV_DOWN | crate::config_overlay::NAV_ORIGIN_KEYBOARD),
            Some(shm_nav::tag_keyboard(shm_nav::DOWN))
        );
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
        // Without a worker heartbeat, external overlay is inactive and does not dim the game (#396).
        assert!(!is_shm_active(&guest));
        assert_eq!(compositor_params_from(&guest, true), (0.0, 0.0));

        host.touch_heartbeat();
        assert!(is_shm_active(&guest));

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

    #[test]
    fn panel_cache_retains_last_frame_on_busy_and_skips_copy_on_unchanged_395() {
        static SEQ: AtomicU32 = AtomicU32::new(100);
        let dir = std::env::temp_dir().join(format!(
            "vkback-ext-overlay-cache-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();
        let mut cache = PanelCache::new();

        // First open: frame 1 is read and cached.
        guest.set_open(true);
        let px1 = vec![0xFF11_2233u32; 16 * 8];
        assert!(host.write_frame(20, 10, 16, 8, 0.25, 250.0, &px1));
        let (p1, out1, seq1) = cache.poll_from(&guest, 1280, 720).expect("initial frame");
        assert_eq!((p1.x, p1.y, p1.w, p1.h), (20, 10, 16, 8));
        assert_eq!(out1, px1.as_slice());

        // Unchanged seq must not touch staging buffer (zero copy).
        cache.staging.fill(0xCAFE_BABE);
        let (p_same, out_same, seq_same) =
            cache.poll_from(&guest, 1280, 720).expect("cached unchanged frame");
        assert_eq!(seq_same, seq1);
        assert_eq!(p_same, p1);
        assert_eq!(out_same, px1.as_slice());
        assert!(cache.staging.iter().all(|&w| w == 0xCAFE_BABE));

        // Concurrent write (OverlayRead::Busy) retains the previous frame instead of returning None.
        let (p_busy, out_busy, seq_busy) = cache
            .apply_read(OverlayRead::Busy, 1280, 720)
            .expect("busy must retain previous frame");
        assert_eq!(seq_busy, seq1);
        assert_eq!(p_busy, p1);
        assert_eq!(out_busy, px1.as_slice());

        // Close + reopen bumps open_epoch: stale frame from prior open must NOT be returned.
        guest.set_open(false);
        guest.set_open(true);
        assert!(cache.poll_from(&guest, 1280, 720).is_none());

        // Fresh frame rendered for the new open epoch is returned.
        let px2 = vec![0xFF44_5566u32; 8 * 4];
        assert!(host.write_frame(30, 15, 8, 4, 0.4, 203.0, &px2));
        let (p2, out2, seq2) = cache.poll_from(&guest, 1280, 720).expect("fresh reopen frame");
        assert!(seq2 > seq1);
        assert_eq!((p2.x, p2.y, p2.w, p2.h), (30, 15, 8, 4));
        assert_eq!(out2, px2.as_slice());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inactive_without_heartbeat_and_falls_back_on_stale_or_stuck_writer_396() {
        static SEQ: AtomicU32 = AtomicU32::new(200);
        let dir = std::env::temp_dir().join(format!(
            "vkback-ext-overlay-hb-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        // No heartbeat -> inactive; compositor params return (0.0, 0.0).
        assert!(!is_shm_active(&guest));
        assert_eq!(compositor_params_from(&guest, true), (0.0, 0.0));

        // Fresh heartbeat -> active.
        host.touch_heartbeat();
        assert!(is_shm_active(&guest));

        // Expired heartbeat -> falls back to inactive.
        let expired = OverlayShm::now_unix_ms().saturating_sub(OVERLAY_HEARTBEAT_STALE_MS + 500);
        host.touch_heartbeat_at(expired.max(1));
        assert!(!is_shm_active(&guest));
        assert_eq!(compositor_params_from(&guest, true), (0.0, 0.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn poll_config_epoch_fires_once_per_bump_393() {
        static SEQ: AtomicU32 = AtomicU32::new(300);
        let dir = std::env::temp_dir().join(format!(
            "vkback-ext-overlay-cfg-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();
        let mut last_seen = 0u32;

        assert!(!poll_config_epoch_from(&guest, &mut last_seen));
        host.bump_config_epoch();
        assert!(poll_config_epoch_from(&guest, &mut last_seen));
        assert_eq!(last_seen, 1);
        assert!(!poll_config_epoch_from(&guest, &mut last_seen));

        host.bump_config_epoch();
        assert!(poll_config_epoch_from(&guest, &mut last_seen));
        assert_eq!(last_seen, 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn destination_rect_anchors_5k_8k_and_small_windows_to_screen_edges_400() {
        // 5120x2160 clamped by worker to (2944, 0, 1963, 2070) must land flush to right & bottom.
        let (x5, y5, w5, h5) = destination_rect(2944, 0, 1963, 2070, 5120, 2160);
        assert_eq!(x5 + w5, 5120);
        assert_eq!(y5 + h5, 2160);
        assert_eq!((x5, y5, w5, h5), (3072, 0, 2048, 2160));

        // 7680x4320 (8K) clamped by worker must land flush to right & bottom.
        let (x8, y8, w8, h8) = destination_rect(2937, 0, 1958, 2065, 7680, 4320);
        assert_eq!(x8 + w8, 7680);
        assert_eq!(y8 + h8, 4320);
        assert_eq!((x8, y8, w8, h8), (4608, 0, 3072, 4320));

        // Small window (< 640x360) where worker rendered 640x360 logical -> (384, 0, 256, 360).
        let (xs, ys, ws, hs) = destination_rect(384, 0, 256, 360, 480, 270);
        assert_eq!(xs + ws, 480);
        assert_eq!(ys + hs, 270);
        assert_eq!((xs, ys, ws, hs), (288, 0, 192, 270));

        // Normal 1:1 screens remain exact.
        assert_eq!(destination_rect(768, 0, 512, 800, 1280, 800), (768, 0, 512, 800));
        assert_eq!(destination_rect(2304, 0, 1536, 2160, 3840, 2160), (2304, 0, 1536, 2160));
    }

    #[test]
    fn empty_fallback_grace_triggers_builtin_menu_after_250ms_and_resets_514() {
        let mut grace = EmptyFallbackGrace::new();
        let t0 = std::time::Instant::now();

        // While within the 250 ms grace window, stay silent and do not flicker to built-in.
        assert_eq!(grace.update(true, false, t0), (false, false));
        assert_eq!(
            grace.update(true, false, t0 + std::time::Duration::from_millis(249)),
            (false, false)
        );
        // Once >= 250 ms elapses with SHM still Empty, fall back and warn exactly once.
        assert_eq!(grace.update(true, false, t0 + EMPTY_FALLBACK_GRACE), (true, true));
        assert_eq!(
            grace.update(true, false, t0 + EMPTY_FALLBACK_GRACE + std::time::Duration::from_millis(50)),
            (true, false)
        );
        // Receiving a valid SHM frame clears fallback and resets the grace timer.
        assert_eq!(
            grace.update(true, true, t0 + EMPTY_FALLBACK_GRACE + std::time::Duration::from_millis(60)),
            (false, false)
        );
        // Subsequent Empty starts a fresh 250 ms window.
        let t1 = t0 + std::time::Duration::from_secs(1);
        assert_eq!(grace.update(true, false, t1), (false, false));
        assert_eq!(grace.update(true, false, t1 + EMPTY_FALLBACK_GRACE), (true, true));
        // Closing the overlay resets cleanly.
        assert_eq!(grace.update(false, false, t1 + std::time::Duration::from_secs(1)), (false, false));
    }
}

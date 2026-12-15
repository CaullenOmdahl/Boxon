//! Lock-free shared-memory transport between the launcher overlay host (`boxon-gui` / `boxon-ui`)
//! and the Vulkan present compositor (`vkback`) (#339).
//!
//! Layout (`#[repr(C, align(128))]` header followed immediately by premultiplied RGBA8 pixels):
//! - Header atomics coordinate `open` state, swapchain `(host_width, host_height, hdr_active)`,
//!   an SPSC 32-entry `nav_ring` (title/controller -> launcher overlay), `quit_requested` and
//!   `shot_requested` flags, and a seqlock (`frame_seq`) protecting pixel dimensions and bytes.
//! - Pixel buffer reserves virtual space for up to `1920 * 2160` `u32` words (`r | g<<8 | b<<16 | a<<24`),
//!   allowing a 40%-width Quick Menu panel even at 4K (`1536 * 2160`), with OS pages
//!   only faulted in up to the active rectangle size.
//!
//! INVARIANT (#339): This module lives in `boxon-formats` (std-only) so `vkback` and `boxon-gui`
//! share one wire layout without pulling `slint` into `vkback`.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::time::{SystemTime, UNIX_EPOCH};

/// Shared-memory header magic (`BXOVSHM1`).
pub const OVERLAY_SHM_MAGIC: [u8; 8] = *b"BXOVSHM1";
/// Wire contract version.
pub const OVERLAY_SHM_VERSION: u32 = 4;
/// Maximum age (in milliseconds) of the overlay worker heartbeat before `vkback` treats the
/// external overlay as dead and falls back to its built-in F10 menu (#396).
pub const OVERLAY_HEARTBEAT_STALE_MS: u64 = 2_000;
/// Navigation ring capacity (must remain a power of two).
pub const NAV_RING_CAP: usize = 32;
/// Maximum pixel count held in the overlay buffer (fits a 40%-width sheet at 4K: 1536x2160, up to 1920x2160).
pub const MAX_OVERLAY_PIXELS: usize = 1920 * 2160;
/// Default UI reference white in nits (ITU-R BT.2408).
pub const DEFAULT_UI_NITS: f32 = 203.0;

/// Navigation action codes forwarded from `gameinput` / `vkback` to the overlay host.
///
/// Bit 16 ([`nav::ORIGIN_KEYBOARD`]) tags actions originated from keyboard/mouse rather than a
/// gamepad so the Slint Quick Menu flips between keycaps and controller glyphs live (#515).
pub mod nav {
    pub const TOGGLE: u32 = 1;
    pub const UP: u32 = 2;
    pub const DOWN: u32 = 3;
    pub const LEFT: u32 = 4;
    pub const RIGHT: u32 = 5;
    pub const CONFIRM: u32 = 6;
    pub const BACK: u32 = 7;
    pub const PREV_TAB: u32 = 8;
    pub const NEXT_TAB: u32 = 9;
    pub const CONFIRM_RELEASE: u32 = 10;

    /// Flag bit indicating the nav action (including [`TOGGLE`]) came from keyboard/mouse (#515).
    pub const ORIGIN_KEYBOARD: u32 = 1 << 16;
    /// Bitmask for the base nav code (`1..=10`), stripping any origin flag.
    pub const CODE_MASK: u32 = 0xFFFF;

    /// Tags a base nav code with [`ORIGIN_KEYBOARD`].
    #[inline]
    pub const fn tag_keyboard(code: u32) -> u32 {
        (code & CODE_MASK) | ORIGIN_KEYBOARD
    }

    /// Strips origin flag bits, returning the base nav code (`1..=10`).
    #[inline]
    pub const fn strip_origin(raw: u32) -> u32 {
        raw & CODE_MASK
    }

    /// Returns `true` when `raw` carries [`ORIGIN_KEYBOARD`].
    #[inline]
    pub const fn is_keyboard_origin(raw: u32) -> bool {
        (raw & ORIGIN_KEYBOARD) != 0
    }
}

/// Shared-memory header mapped at offset 0.
#[repr(C, align(128))]
pub struct OverlayShmHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub open: AtomicU32,
    /// Monotonic epoch incremented whenever `open` transitions `true -> false` (#395), so a
    /// reopened Quick Menu ignores frames left over from the previous open session.
    pub open_epoch: AtomicU32,
    pub host_width: AtomicU32,
    pub host_height: AtomicU32,
    pub hdr_active: AtomicU32,
    pub frame_seq: AtomicU32,
    /// `open_epoch` value for which the current pixel buffer was rendered (#395).
    pub frame_epoch: AtomicU32,
    pub rect_x: AtomicU32,
    pub rect_y: AtomicU32,
    pub rect_w: AtomicU32,
    pub rect_h: AtomicU32,
    pub game_dim_bits: AtomicU32,
    pub ui_nits_bits: AtomicU32,
    pub quit_requested: AtomicU32,
    pub shot_requested: AtomicU32,
    pub nav_write_idx: AtomicU32,
    pub nav_read_idx: AtomicU32,
    pub nav_ring: [AtomicU32; NAV_RING_CAP],
    /// Unix-epoch timestamp (ms, `>= 1`) pulsed by the overlay worker on each loop tick (#396).
    /// `0` means no worker has initialized yet.
    pub worker_heartbeat_ms: AtomicU64,
    /// Unix-epoch timestamp (ms) recorded when `write_frame_for_epoch` sets `frame_seq` odd,
    /// cleared back to `0` once `frame_seq` becomes even (#396).
    pub write_started_ms: AtomicU64,
    /// Monotonic counter bumped by the overlay worker after saving `overlay.conf` so `vkback`
    /// reloads live settings without waiting for a relaunch (#393).
    pub config_epoch: AtomicU32,
}

/// Byte offset of the pixel region from the start of the mapping (128-byte aligned).
pub const OVERLAY_PIXEL_OFFSET: usize = std::mem::size_of::<OverlayShmHeader>();
/// Total mapped file size in bytes.
pub const OVERLAY_SHM_BYTES: usize = OVERLAY_PIXEL_OFFSET + MAX_OVERLAY_PIXELS * 4;

/// Metadata returned when reading a consistent overlay frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayFrameMeta {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub game_dim: f32,
    pub ui_nits: f32,
    pub seq: u32,
}

/// Outcome of a non-blocking seqlock read via [`OverlayShm::read_frame_if_changed`] (#395).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OverlayRead {
    /// A newer consistent frame for the current `open_epoch` was copied into `dst`.
    Updated(OverlayFrameMeta),
    /// The SHM frame matches `last_seq` and `open_epoch`; no pixels were copied.
    Unchanged,
    /// A concurrent write is in progress (`frame_seq` is odd or changed mid-read);
    /// callers should retain their previously cached frame instead of clearing the panel.
    Busy,
    /// No frame has been published yet for the current `open_epoch`.
    Empty,
}

/// Read-write shared-memory mapping of the overlay header and pixel buffer.
pub struct OverlayShm {
    path: PathBuf,
    ptr: NonNull<u8>,
    len: usize,
    _file: File,
    #[cfg(windows)]
    section: windows_sys::Win32::Foundation::HANDLE,
}

// SAFETY: Every shared field inside the mapping is read/written either via immutably initialized
// header fields (`magic`/`version`) or `AtomicU32` operations guarded by seqlock/SPSC invariants.
unsafe impl Send for OverlayShm {}
// SAFETY: Concurrent access is synchronized through `AtomicU32` and memory fences.
unsafe impl Sync for OverlayShm {}

impl OverlayShm {
    /// Creates (or truncates and initializes) the shared-memory backing file at `path`.
    pub fn create(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(OVERLAY_SHM_BYTES as u64)?;
        let shm = Self::map_file(path.to_path_buf(), file)?;
        // SAFETY: `shm.ptr` is uniquely held during initialization before sharing `path` with child.
        unsafe {
            let hdr = &mut *shm.ptr.as_ptr().cast::<OverlayShmHeader>();
            hdr.magic = OVERLAY_SHM_MAGIC;
            hdr.version = OVERLAY_SHM_VERSION;
            hdr.open = AtomicU32::new(0);
            hdr.open_epoch = AtomicU32::new(0);
            hdr.host_width = AtomicU32::new(1920);
            hdr.host_height = AtomicU32::new(1080);
            hdr.hdr_active = AtomicU32::new(0);
            hdr.frame_seq = AtomicU32::new(0);
            hdr.frame_epoch = AtomicU32::new(0);
            hdr.rect_x = AtomicU32::new(0);
            hdr.rect_y = AtomicU32::new(0);
            hdr.rect_w = AtomicU32::new(0);
            hdr.rect_h = AtomicU32::new(0);
            hdr.game_dim_bits = AtomicU32::new(1.0f32.to_bits());
            hdr.ui_nits_bits = AtomicU32::new(DEFAULT_UI_NITS.to_bits());
            hdr.quit_requested = AtomicU32::new(0);
            hdr.shot_requested = AtomicU32::new(0);
            hdr.nav_write_idx = AtomicU32::new(0);
            hdr.nav_read_idx = AtomicU32::new(0);
            for slot in &mut hdr.nav_ring {
                *slot = AtomicU32::new(0);
            }
            hdr.worker_heartbeat_ms = AtomicU64::new(0);
            hdr.write_started_ms = AtomicU64::new(0);
            hdr.config_epoch = AtomicU32::new(0);
        }
        fence(Ordering::Release);
        Ok(shm)
    }

    /// Opens an existing shared-memory mapping at `path` and verifies magic + version.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let meta = file.metadata()?;
        if meta.len() < OVERLAY_SHM_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "overlay SHM too small ({} < {OVERLAY_SHM_BYTES})",
                    meta.len()
                ),
            ));
        }
        let shm = Self::map_file(path.to_path_buf(), file)?;
        fence(Ordering::Acquire);
        let hdr = shm.header();
        if hdr.magic != OVERLAY_SHM_MAGIC || hdr.version != OVERLAY_SHM_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid overlay SHM magic or version",
            ));
        }
        Ok(shm)
    }

    fn map_file(path: PathBuf, file: File) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: `file` is an open rw descriptor sized to at least `OVERLAY_SHM_BYTES`.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    OVERLAY_SHM_BYTES,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            let ptr = NonNull::new(raw.cast::<u8>())
                .ok_or_else(|| io::Error::other("mmap returned null"))?;
            Ok(Self {
                path,
                ptr,
                len: OVERLAY_SHM_BYTES,
                _file: file,
            })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE,
            };
            let hi = (OVERLAY_SHM_BYTES >> 32) as u32;
            let lo = (OVERLAY_SHM_BYTES & 0xFFFF_FFFF) as u32;
            // SAFETY: `file` is valid rw and at least `OVERLAY_SHM_BYTES` bytes long.
            let section = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle() as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    hi,
                    lo,
                    std::ptr::null(),
                )
            };
            if section.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `section` is valid with read-write access.
            let view = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, OVERLAY_SHM_BYTES) };
            let Some(ptr) = NonNull::new(view.Value.cast::<u8>()) else {
                let err = io::Error::last_os_error();
                // SAFETY: `section` was just created above.
                unsafe { CloseHandle(section) };
                return Err(err);
            };
            Ok(Self {
                path,
                ptr,
                len: OVERLAY_SHM_BYTES,
                _file: file,
                section,
            })
        }
    }

    /// Backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    fn header(&self) -> &OverlayShmHeader {
        // SAFETY: Mapping covers `OVERLAY_SHM_BYTES >= size_of::<OverlayShmHeader>()` and
        // `mmap`/`MapViewOfFile` base addresses are page-aligned (>= 128 bytes).
        unsafe { &*self.ptr.as_ptr().cast::<OverlayShmHeader>() }
    }

    #[inline]
    fn pixel_atoms(&self) -> &[AtomicU32] {
        // SAFETY: Pixel slice starts at `OVERLAY_PIXEL_OFFSET` (multiple of 128 bytes, aligned for
        // `AtomicU32`) and spans `MAX_OVERLAY_PIXELS` `u32` elements within `self.len`.
        unsafe {
            let p = self.ptr.as_ptr().add(OVERLAY_PIXEL_OFFSET).cast::<AtomicU32>();
            std::slice::from_raw_parts(p, MAX_OVERLAY_PIXELS)
        }
    }

    /// Returns whether the overlay sheet is currently open.
    pub fn is_open(&self) -> bool {
        self.header().open.load(Ordering::Acquire) != 0
    }

    /// Sets the overlay open state (`vkback` <-> launcher synchronization).
    ///
    /// Transitions from `open = true` to `open = false` advance [`Self::open_epoch`] so a
    /// subsequent reopen ignores any frame rendered during the previous open session (#395).
    pub fn set_open(&self, open: bool) {
        let next = u32::from(open);
        let prev = self.header().open.swap(next, Ordering::AcqRel);
        // INVARIANT (#395): Bump `open_epoch` on close (true -> false) rather than open so
        // pre-populated snapshots written before `set_open(true)` remain valid while stale
        // frames from a prior open session are always rejected on reopen.
        if prev != 0 && next == 0 {
            self.header().open_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Returns the current open-session epoch (incremented on each `true -> false` close).
    pub fn open_epoch(&self) -> u32 {
        self.header().open_epoch.load(Ordering::Acquire)
    }

    /// Advances the config-reload epoch after saving `overlay.conf`, returning the new epoch (#393).
    pub fn bump_config_epoch(&self) -> u32 {
        self.header()
            .config_epoch
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1)
    }

    /// Returns the current config-reload epoch published by the overlay worker (#393).
    pub fn config_epoch(&self) -> u32 {
        self.header().config_epoch.load(Ordering::Acquire)
    }

    /// Publishes current host swapchain dimensions and HDR10 status from `vkback`.
    pub fn publish_host_state(&self, width: u32, height: u32, hdr_active: bool) {
        let h = self.header();
        h.host_width.store(width, Ordering::Relaxed);
        h.host_height.store(height, Ordering::Relaxed);
        h.hdr_active.store(u32::from(hdr_active), Ordering::Release);
    }

    /// Reads the latest host swapchain dimensions and HDR10 status.
    pub fn host_state(&self) -> (u32, u32, bool) {
        let h = self.header();
        let hdr = h.hdr_active.load(Ordering::Acquire) != 0;
        let w = h.host_width.load(Ordering::Relaxed);
        let h_px = h.host_height.load(Ordering::Relaxed);
        (w, h_px, hdr)
    }

    /// Requests the running title to quit gracefully (`Quit to Boxon` action).
    ///
    /// Handled by `vkback` -> `boxon_hle::modules::lifecycle::end_title` so the title's suspend
    /// routines flush saves cleanly, with a launcher `ProcessSupervisor` fallback if presents are
    /// stalled (#397).
    pub fn request_quit(&self) {
        self.header().quit_requested.store(1, Ordering::Release);
    }

    /// Non-destructively checks whether a quit request is pending (#397).
    pub fn is_quit_requested(&self) -> bool {
        self.header().quit_requested.load(Ordering::Acquire) != 0
    }

    /// Consumes a pending quit request if set.
    pub fn take_quit_requested(&self) -> bool {
        self.header().quit_requested.swap(0, Ordering::AcqRel) != 0
    }

    /// Requests `vkback` to capture a frame screenshot on the next present.
    pub fn request_shot(&self) {
        self.header().shot_requested.store(1, Ordering::Release);
    }

    /// Consumes a pending screenshot capture request if set.
    pub fn take_shot_requested(&self) -> bool {
        self.header().shot_requested.swap(0, Ordering::AcqRel) != 0
    }

    /// Returns current Unix epoch time in milliseconds (clamped to `>= 1` so `0` is reserved for
    /// "never pulsed").
    pub fn now_unix_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |d| (d.as_millis() as u64).max(1))
    }

    /// Pulses the worker liveness heartbeat with the current wall-clock time (#396).
    pub fn touch_heartbeat(&self) {
        self.touch_heartbeat_at(Self::now_unix_ms());
    }

    /// Pulses the worker liveness heartbeat with an explicit millisecond timestamp (#396).
    pub fn touch_heartbeat_at(&self, now_ms: u64) {
        self.header()
            .worker_heartbeat_ms
            .store(now_ms.max(1), Ordering::Release);
    }

    /// Returns `true` when the overlay worker has pulsed its heartbeat within `max_stale_ms` and
    /// is not stuck mid-write with an odd `frame_seq` (#396).
    pub fn is_worker_alive(&self, max_stale_ms: u64) -> bool {
        self.is_worker_alive_at(Self::now_unix_ms(), max_stale_ms)
    }

    /// Deterministic version of [`Self::is_worker_alive`] taking an explicit `now_ms` clock (#396).
    pub fn is_worker_alive_at(&self, now_ms: u64, max_stale_ms: u64) -> bool {
        let hdr = self.header();
        let hb = hdr.worker_heartbeat_ms.load(Ordering::Acquire);
        if hb == 0 || now_ms.saturating_sub(hb) > max_stale_ms {
            return false;
        }
        let seq = hdr.frame_seq.load(Ordering::Acquire);
        if (seq & 1) != 0 {
            let ws = hdr.write_started_ms.load(Ordering::Acquire);
            if ws == 0 || now_ms.saturating_sub(ws) > max_stale_ms {
                return false;
            }
        }
        true
    }

    /// Pushes one navigation code into the SPSC ring buffer (`false` if ring is full).
    ///
    /// # Concurrency
    /// Single-producer only: callers that may push from multiple threads (e.g. `gameinput` and
    /// `vklive::hotkey`) must serialize calls externally (#396).
    pub fn push_nav(&self, code: u32) -> bool {
        let h = self.header();
        let w = h.nav_write_idx.load(Ordering::Relaxed);
        let r = h.nav_read_idx.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= NAV_RING_CAP as u32 {
            return false;
        }
        h.nav_ring[(w as usize) & (NAV_RING_CAP - 1)].store(code, Ordering::Relaxed);
        h.nav_write_idx.store(w.wrapping_add(1), Ordering::Release);
        true
    }

    /// Drains all pending navigation codes from the SPSC ring buffer.
    pub fn drain_nav(&self) -> Vec<u32> {
        let h = self.header();
        let w = h.nav_write_idx.load(Ordering::Acquire);
        let mut r = h.nav_read_idx.load(Ordering::Relaxed);
        let mut out = Vec::new();
        let mut count = 0usize;
        while r != w && count < NAV_RING_CAP {
            out.push(h.nav_ring[(r as usize) & (NAV_RING_CAP - 1)].load(Ordering::Relaxed));
            r = r.wrapping_add(1);
            count += 1;
        }
        if count > 0 {
            h.nav_read_idx.store(r, Ordering::Release);
        }
        out
    }

    /// Writes a new overlay panel bitmap + compositing metadata guarded by `frame_seq` for the
    /// current [`Self::open_epoch`].
    ///
    /// Returns `false` if `(w * h)` exceeds [`MAX_OVERLAY_PIXELS`] or `pixels.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn write_frame(
        &self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        game_dim: f32,
        ui_nits: f32,
        pixels: &[u32],
    ) -> bool {
        let epoch = self.open_epoch();
        self.write_frame_for_epoch(x, y, w, h, game_dim, ui_nits, pixels, epoch)
    }

    /// Writes a new overlay panel bitmap tagged with `epoch` (captured before rendering so a
    /// frame finished after a close cannot leak into the next open session) (#395).
    #[allow(clippy::too_many_arguments)]
    pub fn write_frame_for_epoch(
        &self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        game_dim: f32,
        ui_nits: f32,
        pixels: &[u32],
        epoch: u32,
    ) -> bool {
        let Some(need) = (w as usize).checked_mul(h as usize) else {
            return false;
        };
        if need > MAX_OVERLAY_PIXELS || pixels.len() < need {
            return false;
        }
        let hdr = self.header();
        let prev = hdr.frame_seq.load(Ordering::Relaxed);
        let odd = (prev.wrapping_add(1)) | 1;
        hdr.write_started_ms
            .store(Self::now_unix_ms(), Ordering::Release);
        hdr.frame_seq.store(odd, Ordering::Release);
        fence(Ordering::Release);

        hdr.frame_epoch.store(epoch, Ordering::Relaxed);
        hdr.rect_x.store(x, Ordering::Relaxed);
        hdr.rect_y.store(y, Ordering::Relaxed);
        hdr.rect_w.store(w, Ordering::Relaxed);
        hdr.rect_h.store(h, Ordering::Relaxed);
        hdr.game_dim_bits.store(game_dim.to_bits(), Ordering::Relaxed);
        hdr.ui_nits_bits.store(ui_nits.to_bits(), Ordering::Relaxed);

        let dst = self.pixel_atoms();
        for (slot, &px) in dst[..need].iter().zip(&pixels[..need]) {
            slot.store(px, Ordering::Relaxed);
        }

        fence(Ordering::Release);
        hdr.frame_seq.store(odd.wrapping_add(1), Ordering::Release);
        hdr.write_started_ms.store(0, Ordering::Release);
        true
    }

    /// Non-blocking seqlock read that distinguishes unchanged, in-progress, and stale-epoch
    /// frames (#395).
    ///
    /// - Returns [`OverlayRead::Unchanged`] without touching `dst` when `last_seq != 0` matches
    ///   the current consistent `frame_seq` for the active `open_epoch`.
    /// - Returns [`OverlayRead::Busy`] when a concurrent write is in progress; `dst` may contain
    ///   partial scratch bytes on `Busy`, so callers retaining a previous frame should pass a
    ///   staging buffer and swap only on [`OverlayRead::Updated`].
    /// - Returns [`OverlayRead::Empty`] when no frame exists for the current `open_epoch`.
    pub fn read_frame_if_changed(&self, last_seq: u32, dst: &mut Vec<u32>) -> OverlayRead {
        let hdr = self.header();
        let cur_epoch = hdr.open_epoch.load(Ordering::Acquire);
        for _ in 0..4 {
            let seq1 = hdr.frame_seq.load(Ordering::Acquire);
            if seq1 == 0 {
                return OverlayRead::Empty;
            }
            if (seq1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let frame_epoch = hdr.frame_epoch.load(Ordering::Relaxed);
            if frame_epoch != cur_epoch {
                fence(Ordering::Acquire);
                if hdr.frame_seq.load(Ordering::Acquire) == seq1 {
                    return OverlayRead::Empty;
                }
                continue;
            }
            if last_seq != 0 && seq1 == last_seq {
                fence(Ordering::Acquire);
                if hdr.frame_seq.load(Ordering::Acquire) == seq1 {
                    return OverlayRead::Unchanged;
                }
                continue;
            }
            let x = hdr.rect_x.load(Ordering::Relaxed);
            let y = hdr.rect_y.load(Ordering::Relaxed);
            let w = hdr.rect_w.load(Ordering::Relaxed);
            let h = hdr.rect_h.load(Ordering::Relaxed);
            let game_dim = f32::from_bits(hdr.game_dim_bits.load(Ordering::Relaxed));
            let ui_nits = f32::from_bits(hdr.ui_nits_bits.load(Ordering::Relaxed));
            let Some(need) = (w as usize).checked_mul(h as usize) else {
                return OverlayRead::Empty;
            };
            if need > MAX_OVERLAY_PIXELS {
                return OverlayRead::Empty;
            }
            dst.resize(need, 0);
            let src = self.pixel_atoms();
            for (out, atom) in dst.iter_mut().zip(&src[..need]) {
                *out = atom.load(Ordering::Relaxed);
            }
            fence(Ordering::Acquire);
            let seq2 = hdr.frame_seq.load(Ordering::Acquire);
            if seq1 == seq2 {
                return OverlayRead::Updated(OverlayFrameMeta {
                    x,
                    y,
                    w,
                    h,
                    game_dim,
                    ui_nits,
                    seq: seq1,
                });
            }
        }
        OverlayRead::Busy
    }

    /// Reads the current overlay panel into `dst` without blocking.
    ///
    /// Returns `None` if no frame has been written yet for the active open epoch or a concurrent
    /// write is mid-copy.
    pub fn read_frame_into(&self, dst: &mut Vec<u32>) -> Option<OverlayFrameMeta> {
        match self.read_frame_if_changed(0, dst) {
            OverlayRead::Updated(meta) => Some(meta),
            OverlayRead::Unchanged | OverlayRead::Busy | OverlayRead::Empty => None,
        }
    }

    /// Returns the latest `(game_dim, ui_nits)` metadata without copying pixel data.
    pub fn read_compositor_params(&self) -> (f32, f32) {
        let hdr = self.header();
        let dim = f32::from_bits(hdr.game_dim_bits.load(Ordering::Relaxed));
        let nits = f32::from_bits(hdr.ui_nits_bits.load(Ordering::Relaxed));
        (
            if dim.is_finite() { dim.clamp(0.0, 1.0) } else { 0.40 },
            if nits.is_finite() { nits.clamp(40.0, 1000.0) } else { DEFAULT_UI_NITS },
        )
    }
}

impl Drop for OverlayShm {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // SAFETY: `self.ptr` and `self.len` come directly from `libc::mmap` in `map_file`.
            unsafe {
                libc::munmap(self.ptr.as_ptr().cast(), self.len);
            }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile,
            };
            let _ = self.len;
            // SAFETY: `self.ptr` and `self.section` were created together in `map_file`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.ptr.as_ptr().cast(),
                });
                CloseHandle(self.section);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU32 = AtomicU32::new(1);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "boxon-shm-test-{}-{}-{n}",
                tag,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn overlay_shm_seqlock_frame_and_nav_ring_roundtrip() {
        let dir = TempDir::new("roundtrip");
        let path = dir.path().join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        assert!(!guest.is_open());
        guest.set_open(true);
        assert!(host.is_open());

        guest.publish_host_state(2560, 1440, true);
        assert_eq!(host.host_state(), (2560, 1440, true));

        // Nav ring wrap-around past NAV_RING_CAP
        for i in 0..(NAV_RING_CAP as u32) {
            assert!(guest.push_nav(i + 10));
        }
        assert!(!guest.push_nav(999), "full SPSC ring must refuse overflow cleanly");
        let drained = host.drain_nav();
        assert_eq!(drained.len(), NAV_RING_CAP);
        assert_eq!(drained[0], 10);
        assert_eq!(drained[NAV_RING_CAP - 1], 10 + NAV_RING_CAP as u32 - 1);
        assert!(guest.push_nav(nav::CONFIRM));
        assert_eq!(host.drain_nav(), vec![nav::CONFIRM]);

        // Frame write + seqlock read
        let pixels = vec![0xFF11_2233u32; 8 * 4];
        assert!(host.write_frame(120, 40, 8, 4, 0.25, 250.0, &pixels));
        let mut out = Vec::new();
        let meta = guest.read_frame_into(&mut out).expect("read consistent frame");
        assert_eq!(meta.x, 120);
        assert_eq!(meta.y, 40);
        assert_eq!(meta.w, 8);
        assert_eq!(meta.h, 4);
        assert!((meta.game_dim - 0.25).abs() < 1e-6);
        assert!((meta.ui_nits - 250.0).abs() < 1e-6);
        assert_eq!(out, pixels);
    }

    #[test]
    fn overlay_shm_rejects_oversized_or_corrupt_mapping() {
        let dir = TempDir::new("reject");
        let path = dir.path().join("bad.shm");
        std::fs::write(&path, b"short").unwrap();
        assert!(OverlayShm::open(&path).is_err());

        let ok_path = dir.path().join("good.shm");
        let host = OverlayShm::create(&ok_path).unwrap();
        assert!(!host.write_frame(0, 0, 4000, 3000, 0.4, 203.0, &[]));
    }

    #[test]
    fn read_frame_if_changed_reports_unchanged_busy_and_stale_epoch_395() {
        let dir = TempDir::new("epoch-busy");
        let path = dir.path().join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();
        let mut scratch = Vec::new();

        // Empty before any frame is written.
        assert_eq!(guest.read_frame_if_changed(0, &mut scratch), OverlayRead::Empty);

        // First open: frame written and read.
        guest.set_open(true);
        let px1 = vec![0xFF01_0203u32; 4 * 4];
        assert!(host.write_frame(10, 20, 4, 4, 0.4, 203.0, &px1));
        let meta1 = match guest.read_frame_if_changed(0, &mut scratch) {
            OverlayRead::Updated(m) => m,
            other => panic!("expected Updated, got {other:?}"),
        };
        assert_eq!(scratch, px1);

        // Unchanged seq must not touch dst (zero copy).
        scratch.fill(0xDEAD_BEEF);
        assert_eq!(
            guest.read_frame_if_changed(meta1.seq, &mut scratch),
            OverlayRead::Unchanged
        );
        assert!(scratch.iter().all(|&w| w == 0xDEAD_BEEF));

        // Simulate a concurrent write in progress (odd frame_seq) -> Busy, not Empty.
        let prev_seq = host.header().frame_seq.load(Ordering::Acquire);
        host.header()
            .frame_seq
            .store(prev_seq.wrapping_add(1) | 1, Ordering::Release);
        assert_eq!(
            guest.read_frame_if_changed(meta1.seq, &mut scratch),
            OverlayRead::Busy
        );
        // Restore even seq.
        host.header().frame_seq.store(prev_seq, Ordering::Release);

        // Closing advances open_epoch; reopening must ignore the previous open's frame.
        guest.set_open(false);
        guest.set_open(true);
        assert_eq!(guest.open_epoch(), 1);
        assert_eq!(guest.read_frame_if_changed(0, &mut scratch), OverlayRead::Empty);
        assert_eq!(
            guest.read_frame_if_changed(meta1.seq, &mut scratch),
            OverlayRead::Empty
        );

        // A frame rendered for the new epoch is accepted.
        let px2 = vec![0xFFAA_BBCCu32; 4 * 4];
        assert!(host.write_frame(12, 24, 4, 4, 0.4, 203.0, &px2));
        let meta2 = match guest.read_frame_if_changed(0, &mut scratch) {
            OverlayRead::Updated(m) => m,
            other => panic!("expected Updated for new epoch, got {other:?}"),
        };
        assert!(meta2.seq > meta1.seq);
        assert_eq!(scratch, px2);
    }

    #[test]
    fn worker_heartbeat_and_stuck_odd_seq_timeout_396() {
        let dir = TempDir::new("heartbeat");
        let path = dir.path().join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        // No heartbeat yet -> inactive.
        assert!(!guest.is_worker_alive_at(10_000, OVERLAY_HEARTBEAT_STALE_MS));

        // Fresh heartbeat -> active within stale window, inactive once expired.
        host.touch_heartbeat_at(10_000);
        assert!(guest.is_worker_alive_at(10_500, OVERLAY_HEARTBEAT_STALE_MS));
        assert!(guest.is_worker_alive_at(12_000, OVERLAY_HEARTBEAT_STALE_MS));
        assert!(!guest.is_worker_alive_at(12_001, OVERLAY_HEARTBEAT_STALE_MS));

        // Writer stuck at odd frame_seq past stale window times out even if heartbeat was recent.
        host.touch_heartbeat_at(20_000);
        host.header().write_started_ms.store(17_000, Ordering::Release);
        host.header().frame_seq.store(3, Ordering::Release);
        assert!(!guest.is_worker_alive_at(20_000, OVERLAY_HEARTBEAT_STALE_MS));

        // In-flight write within stale window stays alive.
        host.header().write_started_ms.store(19_500, Ordering::Release);
        assert!(guest.is_worker_alive_at(20_000, OVERLAY_HEARTBEAT_STALE_MS));
    }

    #[test]
    fn config_epoch_bumps_monotonically_across_host_and_guest_393() {
        let dir = TempDir::new("cfg-epoch");
        let path = dir.path().join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        assert_eq!(guest.config_epoch(), 0);
        assert_eq!(host.bump_config_epoch(), 1);
        assert_eq!(guest.config_epoch(), 1);
        assert_eq!(host.bump_config_epoch(), 2);
        assert_eq!(guest.config_epoch(), 2);
    }

    #[test]
    fn nav_ring_preserves_keyboard_vs_gamepad_origin_tag_515() {
        let dir = TempDir::new("nav-origin");
        let path = dir.path().join("overlay.shm");

        let host = OverlayShm::create(&path).unwrap();
        let guest = OverlayShm::open(&path).unwrap();

        assert!(guest.push_nav(nav::tag_keyboard(nav::TOGGLE)));
        assert!(guest.push_nav(nav::tag_keyboard(nav::DOWN)));
        assert!(guest.push_nav(nav::CONFIRM));

        let drained = host.drain_nav();
        assert_eq!(drained.len(), 3);
        assert_eq!(nav::strip_origin(drained[0]), nav::TOGGLE);
        assert!(nav::is_keyboard_origin(drained[0]));
        assert_eq!(nav::strip_origin(drained[1]), nav::DOWN);
        assert!(nav::is_keyboard_origin(drained[1]));
        assert_eq!(nav::strip_origin(drained[2]), nav::CONFIRM);
        assert!(!nav::is_keyboard_origin(drained[2]));
    }
}

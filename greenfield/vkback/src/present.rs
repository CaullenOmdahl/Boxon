//! Live present into the title's own window. winex11 keeps each HWND's X window in the window
//! property `__wine_x11_whole_window` (winex11 window.c `whole_window_prop`); the PE side reads it
//! (boxon-gpu-vk vklive) and hands it over (`OP_LIVE_WINDOW`, [`set_game_window`]). Here, as winex11
//! does for a Vulkan surface (window.c `create_client_window`), a child X window is made inside it,
//! on a connection of our own, and a swapchain on the shared device shows the title's present
//! source in it. Input stays Wine's: the child selects no input, so the X server delivers keys and
//! the mouse to the whole window, as for winex11's own client window.
//!
//! Only winex11: with winewayland the property is not set and nothing is shown (the PE side logs
//! it). See docs/learnings/present.md.
use crate::dev::Dev;
use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

mod blend;
pub mod compose;
pub mod ext_overlay;
mod fsr;
mod line;
mod menu;
mod overlay;
mod pacer;
mod scale;
mod shot;
mod swapchain;
use pacer::{present_rect, ultrawide_on, FramePacer};
use swapchain::{color_range, lock_out, Out, PresentCall, PresentGuard, Queued};
#[cfg(test)]
use swapchain::pick_present_mode;
#[cfg(unix)]
mod hdrprobe;
#[cfg(unix)]
mod xcb;
#[cfg(windows)]
mod win32;
#[cfg(unix)]
use xcb as platform;
#[cfg(windows)]
use win32 as platform;

/// What a present shows: the title's frame (with the compile line over it for a moment after a
/// wait, `line`), or the last one shown with the compile line over it (`pipewait`). `over` is the
/// `PresentX` UI plane, if any, and `planes` the two planes' validated parameters (#216,
/// `compose::PlaneDesc`; defaults without them).
pub enum Source<'a> {
    Title {
        src: vk::Image,
        src_opt: bool,
        w: u32,
        h: u32,
        fmt: vk::Format,
        over: Option<(vk::Image, u32, u32, vk::Format)>,
        over_opt: bool,
        planes: compose::Planes,
        line: Option<(&'a str, usize, usize)>,
    },
    Overlay { text: &'a str, done: usize, total: usize },
}

/// Whether the display offers an HDR10 surface format on the presenter's WSI path (#217,
/// `hdr::display_probe` caches it). The Win32 presenter has no probe: HDR10 stays off there.
pub(crate) fn hdr10_display_probe() -> Result<bool, String> {
    #[cfg(unix)]
    return hdrprobe::probe();
    #[cfg(not(unix))]
    Err("no HDR10 probe for the Win32 presenter".into())
}

/// The X window of the title's HWND (0: none known yet), from the PE side.
static GAME_WINDOW: AtomicU64 = AtomicU64::new(0);

/// The PE side's `OP_LIVE_WINDOW`: the title's window is now X window `window`.
pub fn set_game_window(window: u64) {
    GAME_WINDOW.store(window, Relaxed);
}

/// The presenter for the game window of the moment, made at the first present that has one.
#[derive(Default)]
pub struct Window {
    presenter: Option<Presenter>,
    /// The X window a presenter could not be made for (tried again once the PE side names another).
    failed_for: u64,
    /// Presents with no game window known (logged once).
    no_window: u64,
    errors: u64,
    last_error: Option<std::time::Instant>,
    /// A mark (hotkey.rs) whose screenshot the presenter has not taken yet: (mark number, title present).
    mark: Option<(u32, u64)>,
}

impl Window {
    /// Mark `n` (hotkey.rs) at title present `present`: the next title frame shown is copied out in its
    /// own submission and written by the `vkback-mark` thread (never waited for here).
    pub fn mark_next(&mut self, n: u32, present: u64) {
        self.mark = Some((n, present));
    }

    /// Shows `what` (a title frame in GENERAL layout) in the game window: whether it was shown. Never waits for
    /// the window: a frame that finds no free swapchain image, or a minimised window, is skipped.
    /// The blit's submission and vkQueuePresent go to `run` (the backend's `queue_call`: the
    /// submission thread, behind the frame's work).
    pub fn show(&mut self, d: &Dev, run: &dyn Fn(Box<dyn FnOnce() + Send>), what: Source, log: &mut dyn FnMut(&str)) -> bool {
        let want = GAME_WINDOW.load(Relaxed);
        if self.presenter.as_ref().is_some_and(|p| p.parent != want) {
            log(&format!("vkback live: the title's window is now {want:#x}; the presenter moves there"));
            self.presenter = None;
        }
        if want == 0 {
            self.no_window += 1;
            if self.no_window == 1 {
                log("vkback live: no game window known yet; frames are not shown until it comes");
            }
            return false;
        }
        if self.presenter.is_none() {
            if !platform::is_ready(want) {
                return false;
            }
            if self.failed_for == want {
                return false;
            }
            match Presenter::new(d, want, log) {
                Ok(p) => self.presenter = Some(p),
                Err(e) => {
                    self.failed_for = want;
                    log(&format!("vkback live: no presenter for the game window {want:#x}: {e}; frames are not shown until the PE side names another window"));
                    return false;
                }
            }
        }
        let p = self.presenter.as_mut().unwrap();
        if let Some(m) = self.mark.take() {
            p.mark_req = Some(m);
        }
        let skipped = p.skipped;
        match p.show(d, run, what, log) {
            Ok(()) => p.skipped == skipped,
            Err(Gone) => {
                log(&format!("vkback live: the game window {want:#x} is gone; frames are not shown until the PE side names another"));
                self.failed_for = want;
                self.presenter = None;
                false
            }
            Err(Failed(e)) => {
                // Every failure, at most one line a second.
                self.errors += 1;
                if self.last_error.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                    self.last_error = Some(std::time::Instant::now());
                    log(&format!("vkback live: present failed ({} so far): {e}", self.errors));
                }
                false
            }
        }
    }
}

enum ShowError {
    /// The game window was destroyed.
    Gone,
    Failed(String),
}
use ShowError::{Failed, Gone};

impl From<String> for ShowError {
    fn from(e: String) -> Self {
        Failed(e)
    }
}

/// Number of pipelined blit/present slots in [`Presenter`]'s frame ring.
const PRESENT_SLOTS: usize = 3;

trait RingSlot {
    fn in_flight(&self) -> bool;
    fn set_in_flight(&mut self, v: bool);
}

struct PresentSlot {
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    acquire: vk::Semaphore,
    in_flight: bool,
    pending: Option<shot::Taken>,
    panel: Option<crate::dev::Buf>,
    ext_menu_panel: Option<crate::dev::Buf>,
    ext_menu_uploaded_seq: u32,
    ext_menu_uploaded_extent: (u32, u32),
    scale: Option<scale::Scale>,
    scale_used: bool,
}

impl RingSlot for PresentSlot {
    fn in_flight(&self) -> bool {
        self.in_flight
    }

    fn set_in_flight(&mut self, v: bool) {
        self.in_flight = v;
    }
}

/// FIFO submission and retirement coordinator for a multi-slot frame ring.
struct FrameRing<S> {
    slots: Vec<S>,
    order: VecDeque<usize>,
    next_slot: usize,
}

impl<S: RingSlot> FrameRing<S> {
    fn new() -> Self {
        Self { slots: Vec::new(), order: VecDeque::new(), next_slot: 0 }
    }

    #[cfg(test)]
    fn with_slots(slots: Vec<S>) -> Self {
        Self { slots, order: VecDeque::new(), next_slot: 0 }
    }

    fn push(&mut self, slot: S) {
        self.slots.push(slot);
    }

    /// Retires completed slots strictly in FIFO submission order, stopping at the first unsignaled front slot.
    fn retire_ready<E>(&mut self, mut try_retire: impl FnMut(&mut S) -> Result<bool, E>) -> Result<usize, E> {
        let mut retired = 0;
        while let Some(&front) = self.order.front() {
            if !try_retire(&mut self.slots[front])? {
                break;
            }
            self.order.pop_front();
            self.slots[front].set_in_flight(false);
            retired += 1;
        }
        Ok(retired)
    }

    /// Returns the next free slot index without marking it `in_flight` yet.
    fn acquire_slot(&self) -> Option<usize> {
        let n = self.slots.len();
        (0..n).map(|k| (self.next_slot + k) % n).find(|&i| !self.slots[i].in_flight())
    }

    /// Marks `slot` as `in_flight`, appends it to the FIFO queue, and advances `next_slot`.
    fn mark_submitted(&mut self, slot: usize) {
        debug_assert!(!self.slots[slot].in_flight());
        self.slots[slot].set_in_flight(true);
        self.order.push_back(slot);
        self.next_slot = (slot + 1) % self.slots.len();
    }

    /// Retires all `in_flight` slots in FIFO submission order (after waiting on their fences).
    fn drain_fifo(&mut self, mut on_retire: impl FnMut(&mut S)) {
        while let Some(idx) = self.order.pop_front() {
            if self.slots[idx].in_flight() {
                self.slots[idx].set_in_flight(false);
                on_retire(&mut self.slots[idx]);
            }
        }
        for slot in &mut self.slots {
            if slot.in_flight() {
                slot.set_in_flight(false);
                on_retire(slot);
            }
        }
        self.next_slot = 0;
    }

    fn iter_in_flight(&self) -> impl Iterator<Item = &S> {
        self.slots.iter().filter(|s| s.in_flight())
    }

    fn drain_slots(&mut self) -> std::vec::Drain<'_, S> {
        self.order.clear();
        self.slots.drain(..)
    }
}

struct Presenter {
    host: platform::Host,
    /// The game window handle (`XID` on Unix, `HWND` on Windows).
    parent: u64,
    /// False while the game window is unmapped (minimised): frames are not shown then.
    mapped: bool,
    surface_fn: ash::khr::surface::Instance,
    swap_fn: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    /// Per swapchain image: signalled by its blit, waited for by its present (vkd3d-proton swapchain.c
    /// `vk_release_semaphores[swapchain_index]`, :2635/:3028). One semaphore for all images was signalled
    /// again by the next blit while the present engine could still be waiting on it; an image's own one
    /// is free again once that image is acquired again (its present is done then).
    done: Vec<vk::Semaphore>,
    /// 3-slot pipelined frame ring: each slot owns its command buffer, fence, acquire semaphore,
    /// overlay panel buffer, scale state, and pending screenshot readback.
    slots: FrameRing<PresentSlot>,
    /// The presents handed to the submission thread and their results (`Queued`).
    out: Arc<(Mutex<Out>, Condvar)>,
    /// Presents skipped: no swapchain image free right away, all frame slots in flight, or the
    /// window minimised.
    skipped: u64,
    presented: u64,
    /// The swapchain's device: freed with the presenter.
    dev: ash::Device,
    /// The presenter's own command pool, for the ring slots' command buffers alone. Made, used (reset,
    /// record) and destroyed on the thread that calls `Window::show` (the renderer); the submission
    /// thread only submits `cb` (vkQueueSubmit needs no pool synchronisation).
    pool: vk::CommandPool,
    /// The swapchain's format.
    format: vk::Format,
    /// With the compile hold on (`keep`): a copy of the last title frame shown, as composed into
    /// the swapchain image (GENERAL layout; made at the first frame, again after a resize), and
    /// whether it holds one yet. The overlay shows it under the line.
    keep: bool,
    held: Option<(vk::Image, vk::DeviceMemory)>,
    held_full: bool,
    /// Scratch slot holding the active `PresentSlot`'s panel buffer while `compose` / `draw_line` runs.
    panel: Option<crate::dev::Buf>,
    /// Scratch slot holding the active `PresentSlot`'s dedicated external Quick Menu GPU buffer
    /// so unchanged `frame_seq` frames skip both SHM copies and GPU uploads (#395).
    ext_menu_panel: Option<crate::dev::Buf>,
    ext_menu_uploaded_seq: u32,
    ext_menu_uploaded_extent: (u32, u32),
    /// The overlay's blend draw for the swapchain of the moment (none: it could not be made; the
    /// held frame is shown without the line, said once on stderr).
    blend: Option<blend::Blend>,
    /// Scratch slot holding the active `PresentSlot`'s area-filter downscale while `compose` runs.
    scale: Option<scale::Scale>,
    /// The swapchain's colour space (logged with the title frame's format).
    color_space: vk::ColorSpaceKHR,
    /// The compute compositor was made (#217: an HDR10 swapchain needs it to encode PQ).
    hdr_capable: bool,
    /// Whether the current swapchain was made asking for HDR10 (#217): when what the title was told
    /// changes that, the swapchain is made again (`show`).
    want_hdr10: bool,
    /// The title frame's (size, format) last logged.
    src_seen: Option<(u32, u32, vk::Format)>,
    /// The "HDR frame not composited, shown black" line was logged (#217).
    hdr_blit_refused: bool,
    /// Screenshots (shot.rs): the mark not taken yet (hotkey.rs; taken at the next title frame), and the
    /// readback buffers (made with the swapchain while `VKB_LIVE_SHOT` is set, host-cached).
    mark_req: Option<(u32, u64)>,
    ring: Vec<Arc<shot::ReadBuf>>,
    /// Dedicated non-graphics present queue (`family 1, queue 1`) and worker thread so
    /// `vkQueuePresentKHR` stalls never hold `queue_lock()` or block `vkback-submit`.
    present_family: Option<u32>,
    present_tx: Option<(std::sync::mpsc::Sender<PresentCall>, vk::Queue)>,
    /// Active swapchain present mode (overridable via `VKB_PRESENT_MODE` or overlay).
    present_mode: vk::PresentModeKHR,
    /// Frame timing & cached VRAM stats for the Mini-HUD.
    last_frame: Option<std::time::Instant>,
    ema_ms: f32,
    frame_hist: [f32; 120],
    frame_hist_pos: usize,
    frame_hist_len: usize,
    vram_cached: (Option<std::time::Instant>, u64, u64),
    vram_peak_mb: u64,
    frame_csv: Option<(std::io::BufWriter<std::fs::File>, std::time::Instant)>,
    /// Reusable pixel scratch buffers for Mini-HUD and config overlay (0 allocations when closed).
    hud_scratch: Vec<u32>,
    hud_last_draw: Option<std::time::Instant>,
    hud_last_mode: crate::config_overlay::MiniHudMode,
    hud_last_extent: (u32, u32),
    hud_cached_rect: Option<(u32, u32, u32, u32)>,
    legend_scratch: Vec<u32>,
    legend_last_draw: Option<std::time::Instant>,
    legend_last_extent: (u32, u32),
    legend_cached_rect: Option<(u32, u32, u32, u32)>,
    menu_scratch: Vec<u32>,
    ext_panel_cache: ext_overlay::PanelCache,
    ext_fallback: ext_overlay::EmptyFallbackGrace,
    ext_config_epoch: u32,
    pacer: FramePacer,
    present_wait_fn: Option<ash::khr::present_wait::Device>,
    next_present_id: u64,
}

/// A request file (`<shot>.rdc`) asks for N frames in a row when it holds the number
/// N (empty: one). After one is done: how many are left, if any. (`<shot>.req` is read by shot.rs.)
pub fn count_left(req: &std::path::Path) -> Option<u32> {
    let n: u32 = std::fs::read_to_string(req).ok()?.trim().parse().unwrap_or(1);
    (n > 1).then(|| n - 1)
}

impl Presenter {
    /// Records the picture into swapchain image `dst` (left in TRANSFER_DST_OPTIMAL): the title's
    /// frame letterboxed (and into the held copy), or the held copy before `draw_overlays`.
    unsafe fn compose(&mut self, d: &Dev, cb: vk::CommandBuffer, dst: vk::Image, what: &Source) -> Result<(), String> {
        let range = color_range();
        let to_dst = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst)
            .subresource_range(range);
        // The held copy was read or written by earlier presents' transfers on this queue.
        let held_b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let tt = |cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        };
        let black = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
        let (ew, eh) = (self.extent.width, self.extent.height);
        unsafe {
            match *what {
                Source::Title { src, src_opt, w, h, fmt, over, over_opt, planes, line: _ } => {
                    let (ox, oy, bw, bh) = present_rect(ew, eh, w, h, ultrawide_on());
                    // The compositor model (compose.rs, #216): a shrink (with the `scale` filter),
                    // an upscaler enlargement, a UI plane, plane rectangles, or RCAS goes through the
                    // compute shader (scale.rs); an uncomposited 1:1 copy, a plain enlargement, or
                    // the `blit` filter alone goes through the blit.
                    let sharpen = crate::config_overlay::sharpen();
                    let filter_mode = crate::config_overlay::present_filter();
                    let shrink = (bw as u32) < w || (bh as u32) < h;
                    let enlarge = (bw as u32) > w || (bh as u32) > h;
                    let fsr_hook = fsr::FsrHook::cached();
                    let fsr_on = fsr_hook.allow_compute_upscale();
                    // INVARIANT (#246, #539): Console default (`Auto`/`Builtin`) never adds implicit
                    // RCAS sharpening when `sharpen == 0.0`, while explicit `VKB_UPSCALER=spatial`
                    // enables default RCAS (`SPATIAL_DEFAULT_RCAS`) on unlocked `Scale` frames.
                    let eff_sharpen = fsr_hook.effective_rcas_sharpness(
                        enlarge,
                        sharpen,
                        filter_mode,
                        crate::config_overlay::is_profile_locked(),
                    );
                    let over = over.filter(|&(_, _, _, ofmt)| {
                        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        let ok = scale::sampleable(d, ofmt);
                        if !ok && !SAID.swap(true, Relaxed) {
                            eprintln!("vkback live: the UI plane's format {ofmt:?} cannot be sampled; it is not composited");
                        }
                        ok
                    });
                    // INVARIANT (#216): a UI plane, plane rectangles or RCAS always go through the
                    // compute compositor (scene filtered and sharpened in linear light, then the UI
                    // composited, then one encode); `Frame::needs_compute` never lets the blit take
                    // such a frame (`compose::tests::the_compositor_is_used_whenever_the_blit_cannot_do_the_frame`).
                    // #217: the scene's encoding follows what the title was told (PQ / scRGB for an HDR10
                    // title), the output is PQ on an HDR10 swapchain.
                    let frame = compose::Frame {
                        scene: compose::PlaneIn {
                            w,
                            h,
                            enc: compose::scene_encoding(fmt, crate::hdr::title_state()),
                            desc: planes.scene,
                        },
                        ui: over.map(|(_, ow, oh, ofmt)| compose::PlaneIn {
                            w: ow,
                            h: oh,
                            enc: compose::encoding(ofmt),
                            desc: planes.ui,
                        }),
                        out: (bw as u32, bh as u32),
                        filter: filter_mode,
                        sharpen: eff_sharpen,
                        pq_out: self.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT,
                    };
                    let menu_open = crate::config_overlay::is_open();
                    let (overlay_dim, overlay_max_y) = ext_overlay::compositor_params(menu_open);
                    let use_scale = frame.needs_compute_with_overlay(fsr_on, overlay_dim) && scale::sampleable(d, fmt);
                    let src_rest = crate::optlayout::resting_layout(src_opt);
                    let over_rest = crate::optlayout::resting_layout(over_opt);
                    let filter = match (self.scale.as_mut(), use_scale) {
                        (Some(sc), true) => match sc.prepare(
                            d,
                            cb,
                            src,
                            fmt,
                            src_rest,
                            bw as u32,
                            bh as u32,
                            over.map(|(img, _, _, fmt)| (img, fmt, over_rest)),
                            frame.pq_out,
                        ) {
                            Ok(()) => true,
                            Err(e) => {
                                eprintln!("vkback live: {e}; this frame is shrunk with the bilinear blit");
                                false
                            }
                        },
                        _ => false,
                    };
                    // INVARIANT (#313): Under VKB_OPT_LAYOUT=1|2|3, opt_layout scene/overlay images
                    // rest in SHADER_READ_ONLY_OPTIMAL: compute compositor samples them directly
                    // in SHADER_READ_ONLY_OPTIMAL, while the blit path transitions src
                    // SHADER_READ_ONLY_OPTIMAL -> TRANSFER_SRC_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
                    let src_use_layout = if filter { src_rest } else { crate::optlayout::transfer_src_layout(src_opt) };
                    let src_b = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(if filter { vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ } else { vk::AccessFlags::TRANSFER_READ })
                        .old_layout(src_rest)
                        .new_layout(src_use_layout)
                        .image(src)
                        .subresource_range(range);
                    let mut img_barriers = [to_dst, src_b, vk::ImageMemoryBarrier::default()];
                    let mut n_barriers = 2;
                    if filter && let Some((oimg, _, _, _)) = over {
                        img_barriers[2] = vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .old_layout(over_rest)
                            .new_layout(over_rest)
                            .image(oimg)
                            .subresource_range(range);
                        n_barriers = 3;
                    }
                    // The title's last write to the frame -> the filter's read (or the blit's); the
                    // intermediate's earlier reads (the previous present's copy) are ordered by the
                    // same all-commands source stage.
                    let to = if filter { vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER } else { vk::PipelineStageFlags::TRANSFER };
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, to, vk::DependencyFlags::empty(), &[held_b], &[], &img_barriers[..n_barriers]);
                    if let Some(sc) = self.scale.as_mut() {
                        sc.stamp_begin(cb);
                    }
                    let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
                    let (from, from_layout, from_size, filter_kind) = if filter {
                        (self.scale.as_ref().unwrap().image(), vk::ImageLayout::GENERAL, (bw, bh), vk::Filter::NEAREST)
                    } else {
                        (src, src_use_layout, (w as i32, h as i32), if shrink || (bw as u32, bh as u32) != (w, h) { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
                    };
                    let blit = vk::ImageBlit::default()
                        .src_subresource(layers)
                        .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: from_size.0, y: from_size.1, z: 1 }])
                        .dst_subresource(layers)
                        .dst_offsets([vk::Offset3D { x: ox, y: oy, z: 0 }, vk::Offset3D { x: ox + bw, y: oy + bh, z: 1 }]);
                    d.dev.cmd_clear_color_image(cb, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]);
                    let mut held = None;
                    if self.keep {
                        // The same picture into the held copy: one more clear and copy a frame
                        // (window-sized, a fraction of a millisecond of GPU time).
                        match self.held_image(d, cb) {
                            Ok(h) => {
                                d.dev.cmd_clear_color_image(cb, h, vk::ImageLayout::GENERAL, &black, &[range]);
                                held = Some(h);
                            }
                            // Deliberate: the overlay then shows a dark screen under the line.
                            Err(e) => {
                                self.keep = false;
                                eprintln!("vkback live: {e}; the compile line is shown over a dark screen");
                            }
                        }
                    }
                    if filter {
                        self.scale.as_ref().unwrap().record(cb, &frame.push_with_overlay(overlay_dim, overlay_max_y));
                        // The filter's write -> the copies' read, and the clears -> the copies.
                        let b = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                        d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                    } else {
                        tt(cb);
                    }
                    // INVARIANT (#217): `compose::Frame::blit_may_copy_source`: an HDR frame the
                    // compositor could not take is left black rather than copied raw.
                    let copy = filter || frame.blit_may_copy_source();
                    if !copy && !self.hdr_blit_refused {
                        self.hdr_blit_refused = true;
                        eprintln!("vkback live: an HDR10 frame could not go through the compositor (not sampleable or prepare failed): it is shown black, never copied raw into the swapchain (#217)");
                    }
                    if copy {
                        d.dev.cmd_blit_image(cb, from, from_layout, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], filter_kind);
                    }
                    if let Some(h) = held.filter(|_| copy) {
                        d.dev.cmd_blit_image(cb, from, from_layout, h, vk::ImageLayout::GENERAL, &[blit], filter_kind);
                        self.held_full = true;
                    }
                    if !filter && src_opt {
                        let back = crate::optlayout::from_transfer_src(src);
                        d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&back)));
                    }
                    if let Some(sc) = self.scale.as_mut() {
                        sc.stamp_end(cb);
                    }
                }
                Source::Overlay { .. } => {
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[held_b], &[], &[to_dst]);
                    match self.held.filter(|_| self.held_full) {
                        Some((held, _)) => {
                            let region = vk::ImageCopy::default()
                                .src_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                                .dst_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                                .extent(vk::Extent3D { width: ew, height: eh, depth: 1 });
                            d.dev.cmd_copy_image(cb, held, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                        }
                        None => d.dev.cmd_clear_color_image(cb, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &black, &[range]),
                    }
                }
            }
        }
        Ok(())
    }

    /// Composes `pipewait` line, corner Mini-HUD, and F10 configuration overlay in a single
    /// staging upload when any is active; zero allocations on hot frames when all are closed.
    unsafe fn draw_overlays(&mut self, d: &Dev, cb: vk::CommandBuffer, idx: usize, dst: vk::Image, line: Option<(&str, usize, usize)>) -> Result<(), String> {
        let menu_open = crate::config_overlay::is_open();
        let hud_mode = crate::config_overlay::mini_hud_mode();
        if line.is_none() && !menu_open && hud_mode == crate::config_overlay::MiniHudMode::Off {
            return Ok(());
        }
        if !menu_open && hud_mode == crate::config_overlay::MiniHudMode::Off {
            if let Some((text, done, total)) = line {
                return unsafe { self.draw_line(d, cb, idx, dst, text, done, total) };
            }
            return Ok(());
        }
        if self.blend.is_none() {
            return Ok(());
        }
        let (ew, eh) = (self.extent.width, self.extent.height);
        let mut line_px: Option<(u32, u32, u32, u32, Vec<u32>)> = None;
        if let Some((text, done, total)) = line {
            let (pw, ph, px) = overlay::panel(text, done, total, eh);
            if let Some((x, y)) = overlay::place(pw, ph, ew, eh) {
                line_px = Some((x, y, pw, ph, px));
            }
        }
        let hud_rect = if hud_mode != crate::config_overlay::MiniHudMode::Off {
            let need_redraw = self.hud_cached_rect.is_none()
                || self.hud_last_mode != hud_mode
                || self.hud_last_extent != (ew, eh)
                || self.hud_last_draw.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(100));
            if need_redraw {
                if self.vram_cached.0.is_none_or(|t| t.elapsed().as_millis() >= 250) {
                    let (used, budget) = d.keep.as_ref().map_or((0, 0), |m| {
                        let b = m.budget(umem::Kind::Vram);
                        (b.heap_usage >> 20, b.heap_budget >> 20)
                    });
                    self.vram_peak_mb = self.vram_peak_mb.max(used);
                    self.vram_cached = (Some(std::time::Instant::now()), used, budget);
                }
                let len = self.frame_hist_len.min(self.frame_hist.len());
                let mut ordered_hist = [0.0f32; 120];
                if len > 0 {
                    let start = if len < self.frame_hist.len() { 0 } else { self.frame_hist_pos };
                    for (i, slot) in ordered_hist[..len].iter_mut().enumerate() {
                        *slot = self.frame_hist[(start + i) % self.frame_hist.len()];
                    }
                }
                let mut sorted = ordered_hist;
                sorted[..len].sort_by(|a, b| a.total_cmp(b));
                let frame_ms = self.ema_ms.max(0.01);
                let fps = if self.ema_ms > 0.0 { 1000.0 / frame_ms } else { 0.0 };
                let avg_ms = if len > 0 {
                    ordered_hist[..len].iter().sum::<f32>() / len as f32
                } else {
                    self.ema_ms
                };
                let p99_ms = if len > 0 { sorted[((len - 1) * 99) / 100] } else { self.ema_ms };
                let max_ms = if len > 0 { sorted[len - 1] } else { self.ema_ms };
                let avg_fps = if avg_ms > 0.01 { 1000.0 / avg_ms } else { fps };
                let p99_fps = if p99_ms > 0.01 { 1000.0 / p99_ms } else { fps };
                let stats = menu::HudStats {
                    fps,
                    avg_fps,
                    p99_fps,
                    frame_ms: self.ema_ms,
                    p99_ms,
                    max_ms,
                    vram_used_mb: self.vram_cached.1,
                    vram_budget_mb: self.vram_cached.2,
                    vram_peak_mb: self.vram_peak_mb,
                };
                self.hud_cached_rect = menu::render_mini_hud(hud_mode, stats, &ordered_hist[..len], ew, eh, &mut self.hud_scratch);
                self.hud_last_draw = Some(std::time::Instant::now());
                self.hud_last_mode = hud_mode;
                self.hud_last_extent = (ew, eh);
            }
            self.hud_cached_rect
        } else {
            self.hud_cached_rect = None;
            None
        };
        let ext_active = menu_open && ext_overlay::is_active();
        let (ext_menu, menu_rect) = if ext_active {
            // INVARIANT (#395): Retain last good frame across Busy writes and skip SHM+GPU
            // copies when frame_seq is unchanged; ignore stale frames after reopen via open_epoch.
            let ext = self.ext_panel_cache.poll(ew, eh).map(|(panel, _, seq)| {
                let pq = (self.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT)
                    .then_some(panel.ui_nits / crate::hdr::PQ_MAX_NITS);
                (panel, seq, pq)
            });
            // INVARIANT (#514): If external Slint SHM stays Empty past the grace window after
            // open, fall back to the built-in menu and warn once so inputs are never masked by an
            // invisible overlay.
            let (use_builtin, warn_once) =
                self.ext_fallback.update(true, ext.is_some(), std::time::Instant::now());
            if warn_once {
                eprintln!(
                    "vkback present: external overlay SHM stayed empty for >={}ms after open; falling back to built-in menu",
                    ext_overlay::EMPTY_FALLBACK_GRACE.as_millis()
                );
            }
            let builtin = if use_builtin {
                let snap = crate::config_overlay::snapshot();
                menu::render_menu(&snap, ew, eh, &mut self.menu_scratch)
            } else {
                None
            };
            (ext, builtin)
        } else {
            self.ext_panel_cache.reset();
            self.ext_fallback.reset();
            let builtin = if menu_open {
                let snap = crate::config_overlay::snapshot();
                menu::render_menu(&snap, ew, eh, &mut self.menu_scratch)
            } else {
                None
            };
            (None, builtin)
        };

        let legend_rect = if !menu_open && crate::config_overlay::control_legend() {
            let need_redraw = self.legend_cached_rect.is_none()
                || self.legend_last_extent != (ew, eh)
                || self.legend_last_draw.is_none_or(|t| t.elapsed() >= std::time::Duration::from_millis(500));
            if need_redraw {
                self.legend_cached_rect = menu::render_control_legend(ew, eh, &mut self.legend_scratch);
                self.legend_last_draw = Some(std::time::Instant::now());
                self.legend_last_extent = (ew, eh);
            }
            self.legend_cached_rect
        } else {
            self.legend_cached_rect = None;
            None
        };

        let mut total_words = 0usize;
        if let Some((_, _, _, _, ref px)) = line_px {
            total_words += px.len();
        }
        if hud_rect.is_some() {
            total_words += self.hud_scratch.len();
        }
        if legend_rect.is_some() {
            total_words += self.legend_scratch.len();
        }
        if menu_rect.is_some() {
            total_words += self.menu_scratch.len();
        }
        if total_words == 0 && ext_menu.is_none() {
            return Ok(());
        }
        let bl = self.blend.as_ref().unwrap();
        if total_words > 0 {
            let total_bytes = (total_words as u64) * 4;
            if self.panel.as_ref().is_none_or(|b| b.size < total_bytes) {
                if let Some(b) = self.panel.take() {
                    d.free_buf(b);
                }
                self.panel = Some(d.buffer(total_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?);
            }
            let b = self.panel.as_ref().unwrap();
            let mut byte_off = 0usize;
            unsafe {
                if let Some((x, y, pw, ph, ref px)) = line_px {
                    let bytes = px.len() * 4;
                    std::ptr::copy_nonoverlapping(px.as_ptr().cast::<u8>(), b.ptr.add(byte_off), bytes);
                    bl.record(cb, idx, dst, (ew, eh), b.addr + byte_off as u64, (x, y, pw, ph));
                    byte_off += bytes;
                }
                if let Some((x, y, pw, ph)) = hud_rect {
                    let bytes = self.hud_scratch.len() * 4;
                    std::ptr::copy_nonoverlapping(self.hud_scratch.as_ptr().cast::<u8>(), b.ptr.add(byte_off), bytes);
                    bl.record(cb, idx, dst, (ew, eh), b.addr + byte_off as u64, (x, y, pw, ph));
                    byte_off += bytes;
                }
                if let Some((x, y, pw, ph)) = legend_rect {
                    let bytes = self.legend_scratch.len() * 4;
                    std::ptr::copy_nonoverlapping(self.legend_scratch.as_ptr().cast::<u8>(), b.ptr.add(byte_off), bytes);
                    bl.record(cb, idx, dst, (ew, eh), b.addr + byte_off as u64, (x, y, pw, ph));
                    byte_off += bytes;
                }
                if let Some((x, y, pw, ph)) = menu_rect {
                    let bytes = self.menu_scratch.len() * 4;
                    std::ptr::copy_nonoverlapping(self.menu_scratch.as_ptr().cast::<u8>(), b.ptr.add(byte_off), bytes);
                    bl.record_with_pq_white(cb, idx, dst, (ew, eh), b.addr + byte_off as u64, (x, y, pw, ph), None);
                }
            }
        }
        if let Some((panel, seq, menu_pq_override)) = ext_menu {
            let px = self.ext_panel_cache.cached_pixels();
            let bytes = (px.len() as u64) * 4;
            if bytes > 0 {
                let need_upload = self.ext_menu_panel.as_ref().is_none_or(|b| b.size < bytes)
                    || self.ext_menu_uploaded_seq != seq
                    || self.ext_menu_uploaded_extent != (ew, eh);
                if self.ext_menu_panel.as_ref().is_none_or(|b| b.size < bytes) {
                    if let Some(b) = self.ext_menu_panel.take() {
                        d.free_buf(b);
                    }
                    self.ext_menu_panel = Some(d.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?);
                }
                let ext_b = self.ext_menu_panel.as_ref().unwrap();
                unsafe {
                    if need_upload {
                        std::ptr::copy_nonoverlapping(px.as_ptr().cast::<u8>(), ext_b.ptr, bytes as usize);
                        self.ext_menu_uploaded_seq = seq;
                        self.ext_menu_uploaded_extent = (ew, eh);
                    }
                    bl.record_scaled_with_pq_white(
                        cb,
                        idx,
                        dst,
                        (ew, eh),
                        ext_b.addr,
                        (panel.x, panel.y, panel.w, panel.h),
                        (panel.src_w, panel.src_h),
                        menu_pq_override,
                    );
                }
            }
        }
        Ok(())
    }

    /// What this frame is shot for (shot.rs): an open `.req`, a mark, a `.src` dump; the buffers lent.
    /// Atomics and a ring lookup; only a `.src` dump allocates (its buffer, timed in its line).
    fn take_shot(&mut self, d: &Dev, (src, w, h, fmt): (vk::Image, u32, u32, vk::Format), log: &mut dyn FnMut(&str)) -> Option<shot::Taken> {
        let base = shot::base()?;
        let title = src != vk::Image::null();
        let mark = if title { self.mark_req.take() } else { None };
        let req = shot::want_req();
        let src_dump = title && shot::take_src();
        if mark.is_none() && !req && !src_dump {
            return None;
        }
        let (ew, eh) = (self.extent.width, self.extent.height);
        let need = u64::from(ew) * u64::from(eh) * 4;
        let buf = (mark.is_some() || req).then(|| self.ring.iter().find(|b| b.free_for(need)).cloned()).flatten();
        if let Some(b) = &buf {
            b.lend();
        }
        let mut outs = vec![];
        let mut k = None;
        if req {
            if buf.is_some() {
                let (n, last) = shot::take_req();
                k = Some(n);
                outs.push(shot::Out::Ppm { k: n, path: format!("{}-{n}.ppm", base.display()).into(), last });
            } else {
                shot::late(log);
            }
        }
        if let Some((n, present)) = mark {
            let path: std::path::PathBuf = format!("{}-mark{n}.png", base.display()).into();
            if buf.is_some() {
                log(&format!("vkback mark {n}: screenshot of shown frame {} (title present {present}) {ew}x{eh} copied in its present submission -> {}", self.presented + 1, path.display()));
                outs.push(shot::Out::Png { n, path });
            } else {
                log(&format!("vkback mark {n}: no screenshot (no free readback buffer of {ew}x{eh}: {} in the ring)", self.ring.len()));
            }
        }
        let src = if src_dump {
            let texel = shot::texel(fmt);
            let t0 = std::time::Instant::now();
            match shot::ReadBuf::new(d, u64::from(w) * u64::from(h) * texel) {
                Ok(b) => {
                    b.lend();
                    let k = k.unwrap_or_else(shot::next_number);
                    log(&format!("vkback shot: source dump of shown frame {} ({w}x{h} {fmt:?}) recorded; its buffer took {:.1} ms to make", self.presented + 1, t0.elapsed().as_secs_f64() * 1e3));
                    Some(shot::Src { buf: b, w, h, texel, fmt, path: format!("{}-{k}.src.bin", base.display()).into(), req: base.with_extension("src") })
                }
                Err(e) => {
                    log(&format!("vkback shot: ERROR no buffer for the source dump ({e}); the .src request is dropped"));
                    shot::src_failed();
                    None
                }
            }
        } else {
            None
        };
        let buf = if outs.is_empty() {
            if let Some(b) = buf {
                b.unlend();
            }
            None
        } else {
            buf
        };
        if buf.is_none() && src.is_none() {
            return None;
        }
        let bgra = matches!(self.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
        // #217: an HDR10 swapchain's PQ texels are decoded to sRGB by the shot thread.
        let pq = (self.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT)
            .then_some(self.format == vk::Format::A2R10G10B10_UNORM_PACK32);
        Some(shot::Taken {
            buf,
            w: ew,
            h: eh,
            bgra,
            pq,
            outs,
            src,
            req: req.then(|| base.with_extension("req")),
            shown: self.presented + 1,
            cost_us: 0.0,
        })
    }

    fn show(&mut self, d: &Dev, run: &dyn Fn(Box<dyn FnOnce() + Send>), what: Source, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        // The title frame's source (for a source dump); none for the overlay.
        let (src, src_opt, w, h, fmt) = match what {
            Source::Title { src, src_opt, w, h, fmt, .. } => (src, src_opt, w, h, fmt),
            Source::Overlay { .. } => (vk::Image::null(), false, 0, 0, vk::Format::UNDEFINED),
        };
        // The last present's outcome (it ran on the submission thread since).
        let (submitted, presented) = {
            let mut g = lock_out(&self.out.0);
            (g.submitted.take(), g.presented.take())
        };
        if let Some(e) = submitted {
            return Err(Failed(format!("present submit: {e}")));
        }
        match presented {
            Some(vk::Result::ERROR_OUT_OF_DATE_KHR) | Some(vk::Result::SUBOPTIMAL_KHR) => self.recreate(d, log)?,
            Some(e) => return Err(Failed(format!("present: {e}"))),
            None => {}
        }
        self.follow(d, log)?;
        if ext_overlay::is_active()
            && ext_overlay::poll_config_epoch(&mut self.ext_config_epoch)
        {
            // INVARIANT (#393, #539): Reload `overlay.conf` before checking `take_swapchain_dirty()`
            // and `fps_limit()` below so mid-session Quick Menu preset/display changes recreate the
            // swapchain and apply pacing on the very next frame.
            crate::config_overlay::reload_from_disk();
        }
        if crate::config_overlay::take_swapchain_dirty() {
            self.recreate(d, log)?;
            log(&format!("vkback live: swapchain recreated for present mode {:?}", self.present_mode));
        }
        // #217: the title was told HDR10 after this swapchain was made (`auto`): make it again so the
        // colour space follows.
        if self.hdr_capable
            && crate::hdr::want_hdr10_swapchain(
                crate::hdr::Settings::get().mode,
                crate::hdr::title_state(),
                d.swapchain_colorspace,
            ) != self.want_hdr10
        {
            self.recreate(d, log)?;
        }
        if ext_overlay::is_active() {
            ext_overlay::publish_host_state(
                self.extent.width,
                self.extent.height,
                self.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            );
            let (quit_req, shot_req) = ext_overlay::take_quit_and_shot();
            if shot_req {
                crate::hotkey::key(0x78);
            }
            if quit_req {
                // INVARIANT (#397): Never call `std::process::exit(0)` from the present thread;
                // signal the PE side via `config_overlay::set_quit_requested()` so
                // `lifecycle::end_title()` runs title suspend/save-flush routines cleanly.
                log("vkback live: quit requested by external overlay; requesting clean title shutdown");
                crate::config_overlay::set_quit_requested();
            }
        }
        let fps_cap = crate::config_overlay::fps_limit();
        if fps_cap > 0 && fps_cap < u32::MAX {
            self.pacer.pace(fps_cap);
        }
        let now = std::time::Instant::now();
        if let Some(prev) = self.last_frame.replace(now) {
            let dt = now.duration_since(prev).as_secs_f32() * 1000.0;
            self.ema_ms = if self.ema_ms == 0.0 { dt } else { self.ema_ms * 0.9 + dt * 0.1 };
            self.frame_hist[self.frame_hist_pos] = dt;
            self.frame_hist_pos = (self.frame_hist_pos + 1) % self.frame_hist.len();
            self.frame_hist_len = (self.frame_hist_len + 1).min(self.frame_hist.len());
            if let Some((ref mut writer, start)) = self.frame_csv {
                use std::io::Write as _;
                let _ = writeln!(writer, "{:.6},{:.3}", now.duration_since(start).as_secs_f64(), dt);
                if self.frame_hist_pos == 0 {
                    let _ = writer.flush();
                }
            }
        }
        unsafe {
            // Poll completed front slots in FIFO submission order without blocking.
            self.slots.retire_ready::<ShowError>(|slot| {
                if !d.dev.get_fence_status(slot.fence).unwrap_or(true) {
                    return Ok(false);
                }
                d.dev.reset_fences(&[slot.fence]).map_err(|e| Failed(e.to_string()))?;
                if let Some(t) = slot.pending.take() {
                    shot::done(t);
                }
                if std::mem::take(&mut slot.scale_used)
                    && let Some(sc) = slot.scale.as_mut()
                {
                    sc.collect(log, "filter");
                }
                Ok(true)
            })?;
            if !self.mapped {
                self.skipped += 1;
                return Ok(());
            }
            let props = d.instance.get_physical_device_format_properties(d.phys, fmt);
            if src != vk::Image::null() && !props.optimal_tiling_features.contains(vk::FormatFeatureFlags::BLIT_SRC) {
                return Err(Failed(format!("present source format {fmt:?} cannot be blitted")));
            }
            let Some(slot_idx) = self.slots.acquire_slot() else {
                // All PRESENT_SLOTS blits are simultaneously in flight: skip without blocking the renderer.
                self.skipped += 1;
                return Ok(());
            };
            if src != vk::Image::null() && self.src_seen != Some((w, h, fmt)) {
                self.src_seen = Some((w, h, fmt));
                log(&format!(
                    "vkback live: presented title frame {w}x{h} {fmt:?} (display-encoded values, averaged in linear light: {}), window {}x{} {:?} {:?} present {:?}; shrink: {}",
                    match (scale::sampleable(d, fmt), compose::scene_encoding(fmt, crate::hdr::title_state())) {
                        (false, _) => "not sampleable",
                        (true, compose::Encoding::Linear) => "float taken as linear",
                        (true, compose::Encoding::SrgbView) => "sRGB format, decoded by the sampler",
                        (true, compose::Encoding::SrgbValues) => "UNORM decoded with the sRGB curve",
                        (true, compose::Encoding::Pq) => "HDR10 title: ST.2084 PQ BT.2020 decoded to absolute linear (#217)",
                        (true, compose::Encoding::ScRgb) => "HDR10 title: float taken as scRGB (80 nits = 1.0, #217)",
                    },
                    self.extent.width,
                    self.extent.height,
                    self.format,
                    self.color_space,
                    self.present_mode,
                    if self.slots.slots[slot_idx].scale.is_none() { "bilinear blit (no area filter)" } else { "area filter" },
                ));
            }
            if let Some(ref pw) = self.present_wait_fn
                && self.next_present_id > 2
            {
                let target = self.next_present_id - 2;
                if let Err(vk::Result::ERROR_OUT_OF_DATE_KHR) = pw.wait_for_present(self.swapchain, target, 16_000_000) {
                    self.skipped += 1;
                    self.recreate(d, log)?;
                    return Ok(());
                }
            }
            let acquire_sem = self.slots.slots[slot_idx].acquire;
            // Never wait for the window: the title's fences are answered on this thread. No free
            // image now means this frame is not shown (live4-w2: up to 0.5 s per present waiting).
            let idx = match self.swap_fn.acquire_next_image(self.swapchain, 0, acquire_sem, vk::Fence::null()) {
                Ok((i, _)) => i,
                Err(vk::Result::TIMEOUT) | Err(vk::Result::NOT_READY) => {
                    self.skipped += 1;
                    return Ok(());
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                    self.skipped += 1;
                    self.recreate(d, log)?;
                    return Ok(());
                }
                Err(e) => return Err(Failed(format!("acquire: {e}"))),
            };
            let dst = self.images[idx as usize];
            let cb = self.slots.slots[slot_idx].cb;
            let fence = self.slots.slots[slot_idx].fence;
            let range = color_range();
            let record_res: Result<(Option<shot::Taken>, std::time::Instant, bool), ShowError> = (|| {
                d.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).map_err(|e| Failed(e.to_string()))?;
                d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| Failed(e.to_string()))?;
                self.scale = self.slots.slots[slot_idx].scale.take();
                let compose_res = self.compose(d, cb, dst, &what);
                self.slots.slots[slot_idx].scale = self.scale.take();
                compose_res?;
                let scale_used = matches!(what, Source::Title { .. }) && self.slots.slots[slot_idx].scale.is_some();
                // Screenshots (shot.rs): this frame's copies ride in its own submission; timed for the shot's line.
                let t_shot = std::time::Instant::now();
                let taken = self.take_shot(d, (src, w, h, fmt), log);
                let unlend_taken = |t: Option<shot::Taken>| {
                    if let Some(t) = t {
                        if let Some(b) = &t.buf {
                            b.unlend();
                        }
                        if let Some(s) = &t.src {
                            s.buf.unlend();
                        }
                    }
                };
                if let Some(sd) = taken.as_ref().and_then(|t| t.src.as_ref()) {
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                    if src_opt {
                        let to_src = crate::optlayout::to_transfer_src(src);
                        d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
                    }
                    d.dev.cmd_copy_image_to_buffer(cb, src, crate::optlayout::transfer_src_layout(src_opt), sd.buf.buf.buf, &[region]);
                    if src_opt {
                        let to_rest = crate::optlayout::from_transfer_src(src);
                        d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                    }
                }
                // INVARIANT (#399): Mark / Quick Menu report screenshots (`Out::Png` without `Out::Ppm`)
                // copy the composed game frame before `draw_overlays` blends the Quick Menu panel so
                // diagnostic screenshots contain no menu pixels, while `VKB_LIVE_SHOT` (`Out::Ppm`)
                // still captures the final presented image including overlays.
                let pre_overlay_shot = taken.as_ref().is_some_and(|t| should_capture_before_overlays(&t.outs));
                if pre_overlay_shot && let Some(b) = taken.as_ref().and_then(|t| t.buf.as_ref()) {
                    let to_src = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .image(dst)
                        .subresource_range(range);
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
                    d.dev.cmd_copy_image_to_buffer(cb, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, b.buf.buf, &[region]);
                    let to_dst = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .image(dst)
                        .subresource_range(range);
                    d.dev.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[to_dst],
                    );
                }
                let overlay_line = match what {
                    Source::Title { line, .. } => line,
                    Source::Overlay { text, done, total } => Some((text, done, total)),
                };
                self.panel = self.slots.slots[slot_idx].panel.take();
                self.ext_menu_panel = self.slots.slots[slot_idx].ext_menu_panel.take();
                self.ext_menu_uploaded_seq = self.slots.slots[slot_idx].ext_menu_uploaded_seq;
                self.ext_menu_uploaded_extent = self.slots.slots[slot_idx].ext_menu_uploaded_extent;
                let overlay_res = self.draw_overlays(d, cb, idx as usize, dst, overlay_line);
                self.slots.slots[slot_idx].panel = self.panel.take();
                self.slots.slots[slot_idx].ext_menu_panel = self.ext_menu_panel.take();
                self.slots.slots[slot_idx].ext_menu_uploaded_seq = self.ext_menu_uploaded_seq;
                self.slots.slots[slot_idx].ext_menu_uploaded_extent = self.ext_menu_uploaded_extent;
                if let Err(e) = overlay_res {
                    unlend_taken(taken);
                    return Err(Failed(e));
                }
                let mut last = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                if !pre_overlay_shot && let Some(b) = taken.as_ref().and_then(|t| t.buf.as_ref()) {
                    let to_src = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .image(dst)
                        .subresource_range(range);
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_src]);
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 });
                    d.dev.cmd_copy_image_to_buffer(cb, dst, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, b.buf.buf, &[region]);
                    last = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                }
                if taken.is_some() {
                    // The fence alone does not make the copies visible to the host (spec, "Host Access to Device
                    // Memory Objects" / the fence note: its access scope holds device accesses only).
                    let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                    d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
                }
                let to_present = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::empty())
                    .old_layout(last)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .image(dst)
                    .subresource_range(range);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), &[], &[], &[to_present]);
                if let Err(e) = d.dev.end_command_buffer(cb) {
                    unlend_taken(taken);
                    return Err(Failed(e.to_string()));
                }
                Ok((taken, t_shot, scale_used))
            })();
            let (mut taken, t_shot, scale_used) = match record_res {
                Ok(v) => v,
                Err(e) => {
                    let _ = d.dev.device_wait_idle();
                    if let Ok(fresh) = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
                        d.dev.destroy_semaphore(self.slots.slots[slot_idx].acquire, None);
                        self.slots.slots[slot_idx].acquire = fresh;
                    }
                    return Err(e);
                }
            };
            // On the submission thread, after the frame's work (`Queued::run`).
            lock_out(&self.out.0).queued += 1;
            let present_id = if self.present_wait_fn.is_some() {
                let id = self.next_present_id;
                self.next_present_id += 1;
                id
            } else {
                0
            };
            let job = Queued {
                dev: d.dev.clone(),
                swap_fn: self.swap_fn.clone(),
                queue: d.queue,
                cb,
                acquire: acquire_sem,
                done: self.done[idx as usize],
                fence,
                swapchain: self.swapchain,
                idx,
                present_id,
                guard: PresentGuard(self.out.clone()),
                present_tx: self.present_tx.clone(),
            };
            run(Box::new(move || job.run()));
            if let Some(t) = taken.as_mut() {
                t.cost_us = t_shot.elapsed().as_secs_f64() * 1e6;
            }
            self.slots.slots[slot_idx].pending = taken;
            self.slots.slots[slot_idx].scale_used = scale_used;
            self.slots.mark_submitted(slot_idx);
            self.presented += 1;
        }
        Ok(())
    }
}

/// Returns `true` when this frame's screenshot readback is exclusively a mark / Quick Menu report
/// capture (`Out::Png`) and must be copied from `dst` before `draw_overlays` blends the menu (#399).
fn should_capture_before_overlays(outs: &[shot::Out]) -> bool {
    outs.iter().any(|o| matches!(o, shot::Out::Png { .. }))
        && !outs.iter().any(|o| matches!(o, shot::Out::Ppm { .. }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct TestSlot {
        in_flight: bool,
        signaled: bool,
        frame_id: Option<u64>,
    }

    impl RingSlot for TestSlot {
        fn in_flight(&self) -> bool {
            self.in_flight
        }

        fn set_in_flight(&mut self, v: bool) {
            self.in_flight = v;
        }
    }

    fn test_ring() -> FrameRing<TestSlot> {
        FrameRing::with_slots((0..PRESENT_SLOTS).map(|_| TestSlot::default()).collect())
    }

    #[test]
    fn pick_present_mode_honors_override_and_fallbacks() {
        let all = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE];
        assert_eq!(pick_present_mode(&all, None), vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(pick_present_mode(&all, Some("fifo")), vk::PresentModeKHR::FIFO);
        assert_eq!(pick_present_mode(&all, Some(" FIFO ")), vk::PresentModeKHR::FIFO);
        assert_eq!(pick_present_mode(&all, Some("mailbox")), vk::PresentModeKHR::MAILBOX);
        assert_eq!(pick_present_mode(&all, Some("immediate")), vk::PresentModeKHR::IMMEDIATE);
        assert_eq!(pick_present_mode(&all, Some("unknown")), vk::PresentModeKHR::IMMEDIATE);

        let fifo_only = [vk::PresentModeKHR::FIFO];
        assert_eq!(pick_present_mode(&fifo_only, None), vk::PresentModeKHR::FIFO);
        assert_eq!(pick_present_mode(&fifo_only, Some("mailbox")), vk::PresentModeKHR::FIFO);
        assert_eq!(pick_present_mode(&fifo_only, Some("immediate")), vk::PresentModeKHR::FIFO);

        let fifo_mailbox = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(pick_present_mode(&fifo_mailbox, Some("immediate")), vk::PresentModeKHR::MAILBOX);
    }

    #[test]
    fn frame_ring_pipelines_3_slots_and_skips_only_when_full() {
        let mut ring = test_ring();
        let mut retired = Vec::new();
        let mut skipped = 0u64;

        // Frames 1..=3 fill slots 0, 1, 2 without skipping even while none are signaled yet.
        for frame in 1..=3 {
            ring.retire_ready(|s| -> Result<bool, ()> { Ok(s.signaled) }).unwrap();
            let idx = ring.acquire_slot().expect("free slot while < 3 in flight");
            assert_eq!(idx, (frame - 1) as usize);
            ring.slots[idx].signaled = false;
            ring.slots[idx].frame_id = Some(frame);
            ring.mark_submitted(idx);
        }
        assert_eq!(skipped, 0);
        assert!(ring.slots.iter().all(|s| s.in_flight));

        // Frame 4: all 3 slots are simultaneously in flight and unsignaled -> skip.
        ring.retire_ready(|s| -> Result<bool, ()> { Ok(s.signaled) }).unwrap();
        if ring.acquire_slot().is_none() {
            skipped += 1;
        }
        assert_eq!(skipped, 1);

        // Front slot (0) finishes while slots 1 and 2 are still busy -> slot 0 is reused immediately.
        ring.slots[0].signaled = true;
        let n = ring
            .retire_ready(|s| -> Result<bool, ()> {
                if !s.signaled {
                    return Ok(false);
                }
                s.signaled = false;
                retired.push(s.frame_id.take().unwrap());
                Ok(true)
            })
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(retired, vec![1]);
        assert!(!ring.slots[0].in_flight);
        assert!(ring.slots[1].in_flight);
        assert!(ring.slots[2].in_flight);

        let reuse = ring.acquire_slot().expect("slot 0 should be reusable immediately");
        assert_eq!(reuse, 0);
        ring.slots[reuse].frame_id = Some(4);
        ring.mark_submitted(reuse);
        assert!(ring.slots.iter().all(|s| s.in_flight));
    }

    #[test]
    fn frame_ring_retires_strictly_in_fifo_order() {
        let mut ring = test_ring();
        let mut retired = Vec::new();

        for (slot, frame) in [(0, 10), (1, 11), (2, 12)] {
            assert_eq!(ring.acquire_slot(), Some(slot));
            ring.slots[slot].frame_id = Some(frame);
            ring.mark_submitted(slot);
        }

        // Even if newer slots (1, 2) report signaled before front slot (0), FIFO retirement stops at 0.
        ring.slots[1].signaled = true;
        ring.slots[2].signaled = true;
        let n = ring
            .retire_ready(|s| -> Result<bool, ()> {
                if !s.signaled {
                    return Ok(false);
                }
                s.signaled = false;
                retired.push(s.frame_id.take().unwrap());
                Ok(true)
            })
            .unwrap();
        assert_eq!(n, 0);
        assert!(retired.is_empty());
        assert!(ring.acquire_slot().is_none());

        // Once front slot (0) signals, 0 and 1 retire in FIFO order; keep 2 unsignaled to test wraparound.
        ring.slots[2].signaled = false;
        ring.slots[0].signaled = true;
        let n = ring
            .retire_ready(|s| -> Result<bool, ()> {
                if !s.signaled {
                    return Ok(false);
                }
                s.signaled = false;
                retired.push(s.frame_id.take().unwrap());
                Ok(true)
            })
            .unwrap();
        assert_eq!(n, 2);
        assert_eq!(retired, vec![10, 11]);

        // Submit frames 13 and 14 into freed slots 0 and 1 while frame 12 (slot 2) is still in flight.
        for frame in [13, 14] {
            let idx = ring.acquire_slot().unwrap();
            ring.slots[idx].frame_id = Some(frame);
            ring.mark_submitted(idx);
        }

        // Signal all remaining slots: must retire strictly [12, 13, 14].
        for s in &mut ring.slots {
            s.signaled = true;
        }
        ring.retire_ready(|s| -> Result<bool, ()> {
            if !s.signaled {
                return Ok(false);
            }
            s.signaled = false;
            retired.push(s.frame_id.take().unwrap());
            Ok(true)
        })
        .unwrap();
        assert_eq!(retired, vec![10, 11, 12, 13, 14]);
    }

    #[test]
    fn frame_ring_not_ready_acquire_leaves_slot_free() {
        let mut ring = test_ring();
        let idx0 = ring.acquire_slot().unwrap();
        ring.slots[idx0].frame_id = Some(1);
        ring.mark_submitted(idx0);

        // Next acquire_slot proposes slot 1, but acquire_next_image returns NOT_READY (no mark_submitted).
        let idx1 = ring.acquire_slot().unwrap();
        assert_eq!(idx1, 1);
        assert!(!ring.slots[idx1].in_flight);

        // On the following show, slot 1 is still free and selected again.
        assert_eq!(ring.acquire_slot(), Some(1));
    }

    #[test]
    fn frame_ring_drain_fifo_retires_wrapped_slots_in_order() {
        let mut ring = test_ring();
        // Fill 0, 1, 2; retire 0 and 1; submit 0 and 1 again so FIFO order is [2, 0, 1].
        for frame in 1..=3 {
            let idx = ring.acquire_slot().unwrap();
            ring.slots[idx].frame_id = Some(frame);
            ring.mark_submitted(idx);
        }
        ring.slots[0].signaled = true;
        ring.slots[1].signaled = true;
        ring.retire_ready(|s| -> Result<bool, ()> { Ok(std::mem::take(&mut s.signaled)) }).unwrap();
        for frame in 4..=5 {
            let idx = ring.acquire_slot().unwrap();
            ring.slots[idx].frame_id = Some(frame);
            ring.mark_submitted(idx);
        }

        let mut drained = Vec::new();
        ring.drain_fifo(|s| drained.push(s.frame_id.take().unwrap()));
        assert_eq!(drained, vec![3, 4, 5]);
        assert!(ring.slots.iter().all(|s| !s.in_flight));
        assert_eq!(ring.acquire_slot(), Some(0));
    }

    #[test]
    fn report_mark_captures_before_overlays_while_live_shot_captures_after_399() {
        let mk_png = || shot::Out::Png { n: 1, path: std::path::PathBuf::from("shot-mark1.png") };
        let mk_ppm = || shot::Out::Ppm { k: 1, path: std::path::PathBuf::from("shot-1.ppm"), last: true };
        assert!(should_capture_before_overlays(&[mk_png()]));
        assert!(!should_capture_before_overlays(&[mk_ppm()]));
        assert!(!should_capture_before_overlays(&[mk_png(), mk_ppm()]));
        assert!(!should_capture_before_overlays(&[]));
    }
}

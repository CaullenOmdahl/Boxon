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
mod line;
mod menu;
mod overlay;
mod scale;
mod shot;
#[cfg(unix)]
mod xcb;
#[cfg(windows)]
mod win32;
#[cfg(unix)]
use xcb as platform;
#[cfg(windows)]
use win32 as platform;

/// What a present shows: the title's frame (with the compile line over it for a moment after a
/// wait, `line`), or the last one shown with the compile line over it (`pipewait`).
pub enum Source<'a> {
    Title { src: vk::Image, w: u32, h: u32, fmt: vk::Format, over: Option<(vk::Image, u32, u32, vk::Format)>, line: Option<(&'a str, usize, usize)> },
    Overlay { text: &'a str, done: usize, total: usize },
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
    /// The overlay's blend draw for the swapchain of the moment (none: it could not be made; the
    /// held frame is shown without the line, said once on stderr).
    blend: Option<blend::Blend>,
    /// Scratch slot holding the active `PresentSlot`'s area-filter downscale while `compose` runs.
    scale: Option<scale::Scale>,
    /// The swapchain's colour space (logged with the title frame's format).
    color_space: vk::ColorSpaceKHR,
    /// The title frame's (size, format) last logged.
    src_seen: Option<(u32, u32, vk::Format)>,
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
    menu_scratch: Vec<u32>,
}

/// A request file (`<shot>.rdc`) asks for N frames in a row when it holds the number
/// N (empty: one). After one is done: how many are left, if any. (`<shot>.req` is read by shot.rs.)
pub fn count_left(req: &std::path::Path) -> Option<u32> {
    let n: u32 = std::fs::read_to_string(req).ok()?.trim().parse().unwrap_or(1);
    (n > 1).then(|| n - 1)
}

impl Presenter {
    fn new(d: &Dev, parent: u64, log: &mut dyn FnMut(&str)) -> Result<Presenter, String> {
        let (host, w, h) = platform::Host::open(parent, log)?;
        unsafe {
            let mut scales: [Option<scale::Scale>; PRESENT_SLOTS] = Default::default();
            let mut scale_ok = true;
            for slot_scale in &mut scales {
                match scale::Scale::new(d) {
                    Ok(s) => *slot_scale = Some(s),
                    Err(e) => {
                        log(&format!("vkback live: {e}; the title frame is shrunk with the bilinear blit"));
                        scale_ok = false;
                        break;
                    }
                }
            }
            if !scale_ok {
                scales = Default::default();
            }
            let mut p = Presenter {
                host,
                parent,
                mapped: true,
                surface_fn: ash::khr::surface::Instance::new(&d.entry, &d.instance),
                swap_fn: ash::khr::swapchain::Device::new(&d.instance, &d.dev),
                surface: vk::SurfaceKHR::null(),
                swapchain: vk::SwapchainKHR::null(),
                images: vec![],
                extent: vk::Extent2D { width: w, height: h },
                done: vec![],
                slots: FrameRing::new(),
                out: Default::default(),
                skipped: 0,
                presented: 0,
                dev: d.dev.clone(),
                pool: vk::CommandPool::null(),
                format: vk::Format::UNDEFINED,
                keep: crate::pipewait::hold_on(),
                held: None,
                held_full: false,
                panel: None,
                blend: None,
                scale: None,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                src_seen: None,
                mark_req: None,
                ring: vec![],
                present_family: None,
                present_tx: None,
                present_mode: vk::PresentModeKHR::FIFO,
                last_frame: None,
                ema_ms: 0.0,
                frame_hist: [0.0; 120],
                frame_hist_pos: 0,
                frame_hist_len: 0,
                vram_cached: (None, 0, 0),
                vram_peak_mb: 0,
                frame_csv: crate::envc!("VKB_PORTWATCH_CSV").ok().and_then(|raw| {
                    let path = std::path::PathBuf::from(raw);
                    if path.as_os_str().is_empty() {
                        return None;
                    }
                    if let Some(parent) = path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let file = std::fs::File::create(&path).ok()?;
                    let mut writer = std::io::BufWriter::new(file);
                    use std::io::Write as _;
                    let _ = writeln!(writer, "TimeInSeconds,MsBetweenPresents");
                    Some((writer, std::time::Instant::now()))
                }),
                hud_scratch: Vec::new(),
                hud_last_draw: None,
                hud_last_mode: crate::config_overlay::MiniHudMode::Off,
                hud_last_extent: (0, 0),
                hud_cached_rect: None,
                menu_scratch: Vec::new(),
            };
            // From here on Drop frees what was made.
            p.surface = p.host.create_surface(&d.entry, &d.instance)?;
            if !p.surface_fn.get_physical_device_surface_support(d.phys, d.family, p.surface).unwrap_or(false) {
                return Err("queue family cannot present to the surface".into());
            }
            if let Some((pq, pf)) = d.present_queue {
                if pf != d.family && p.surface_fn.get_physical_device_surface_support(d.phys, pf, p.surface).unwrap_or(false) {
                    let (tx, rx) = std::sync::mpsc::channel::<PresentCall>();
                    if std::thread::Builder::new()
                        .name("vkback-present".into())
                        .spawn(move || {
                            while let Ok(call) = rx.recv() {
                                call.run();
                            }
                        })
                        .is_ok()
                    {
                        p.present_family = Some(pf);
                        p.present_tx = Some((tx, pq));
                    }
                }
            }
            p.pool = d
                .dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(d.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| e.to_string())?;
            let cbs = d
                .dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p.pool).command_buffer_count(PRESENT_SLOTS as u32))
                .map_err(|e| e.to_string())?;
            for (cb, sc) in cbs.into_iter().zip(scales.into_iter()) {
                let acquire = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?;
                let fence = match d.dev.create_fence(&vk::FenceCreateInfo::default(), None) {
                    Ok(f) => f,
                    Err(e) => {
                        d.dev.destroy_semaphore(acquire, None);
                        return Err(e.to_string());
                    }
                };
                p.slots.push(PresentSlot {
                    cb,
                    fence,
                    acquire,
                    in_flight: false,
                    pending: None,
                    panel: None,
                    scale: sc,
                    scale_used: false,
                });
            }
            p.recreate(d, log)?;
            Ok(p)
        }
    }

    fn recreate(&mut self, d: &Dev, log: &mut dyn FnMut(&str)) -> Result<(), String> {
        // No present of the old swapchain may still be on its way to the queue.
        self.settle();
        let submit_failed = {
            let mut g = lock_out(&self.out.0);
            std::mem::take(&mut g.submit_failed)
        };
        unsafe {
            let fences: Vec<vk::Fence> = self.slots.iter_in_flight().map(|s| s.fence).collect();
            if !fences.is_empty() && !submit_failed {
                let _ = d.dev.wait_for_fences(&fences, true, u64::MAX);
            }
            // Only at a size change (or a stale swapchain): the old swapchain's images may still be
            // presented, and without VK_EXT_swapchain_maintenance1 only an idle device says they
            // are done.
            let _ = d.dev.device_wait_idle();
            self.slots.drain_fifo(|slot| {
                let _ = d.dev.reset_fences(&[slot.fence]);
                if submit_failed
                    && let Ok(fresh) = d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                {
                    d.dev.destroy_semaphore(slot.acquire, None);
                    slot.acquire = fresh;
                }
                if let Some(t) = slot.pending.take() {
                    shot::done(t);
                }
                if std::mem::take(&mut slot.scale_used)
                    && let Some(sc) = slot.scale.as_mut()
                {
                    sc.collect(log, "filter");
                }
            });
            self.free_held();
            let caps = self.surface_fn.get_physical_device_surface_capabilities(d.phys, self.surface).map_err(|e| e.to_string())?;
            let extent = if caps.current_extent.width != u32::MAX { caps.current_extent } else { self.extent };
            if extent.width == 0 || extent.height == 0 {
                return Err("window has no size".into());
            }
            let formats = self.surface_fn.get_physical_device_surface_formats(d.phys, self.surface).map_err(|e| e.to_string())?;
            let want_hdr10 = hdr10_on();
            let f = pick_surface_format(&formats, want_hdr10).ok_or("no surface format")?;
            if want_hdr10 && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT {
                log(&format!("vkback present: selected HDR10 ST2084 format {:?}", f.format));
            }
            let modes = self.surface_fn.get_physical_device_surface_present_modes(d.phys, self.surface).unwrap_or_default();
            crate::config_overlay::init_once();
            // Default avoids letting the window pace the title's work; `VKB_PRESENT_MODE=fifo|mailbox`
            // or the live overlay lets remote-play / vsync sessions pace cleanly with triple buffering.
            let mode = pick_present_mode(&modes, Some(crate::config_overlay::present_mode().as_str()));
            let want_imgs = if mode == vk::PresentModeKHR::IMMEDIATE { 2 } else { 3 };
            let old = self.swapchain;
            let families = self.present_family.map(|pf| [d.family, pf]);
            let mut ci = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(caps.min_image_count.max(want_imgs).min(if caps.max_image_count == 0 { 8 } else { caps.max_image_count }))
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(mode)
                .clipped(true)
                .old_swapchain(old);
            if let Some(ref fams) = families {
                ci = ci.image_sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(fams);
            }
            self.swapchain = self.swap_fn.create_swapchain(&ci, None).map_err(|e| format!("swapchain: {e}"))?;
            if old != vk::SwapchainKHR::null() {
                self.swap_fn.destroy_swapchain(old, None);
            }
            self.images = self.swap_fn.get_swapchain_images(self.swapchain).map_err(|e| e.to_string())?;
            self.present_mode = mode;
            // The device is idle (above): no present waits on the old ones.
            for s in self.done.drain(..) {
                d.dev.destroy_semaphore(s, None);
            }
            for _ in 0..self.images.len() {
                self.done.push(d.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| e.to_string())?);
            }
            self.extent = extent;
            self.format = f.format;
            self.color_space = f.color_space;
            self.size_ring(d);
            // The device is idle (above): no present uses the old draw's views.
            self.blend = None;
            match blend::Blend::new(&d.dev, &self.images, f.format) {
                Ok(b) => self.blend = Some(b),
                Err(e) => eprintln!("vkback live: overlay blend draw not made ({e}); overlays disabled"),
            }
        }
        Ok(())
    }

    /// With `VKB_LIVE_SHOT`: readback buffers that hold the swapchain image (made here, on a swapchain
    /// change, so a shot costs no allocation; one 2560x1440 frame is 14.7 MB). One the writer threads still
    /// read is replaced in the ring and freed when they let go (`shot::ReadBuf` drop).
    fn size_ring(&mut self, d: &Dev) {
        if shot::base().is_none() {
            return;
        }
        let need = u64::from(self.extent.width) * u64::from(self.extent.height) * 4;
        self.ring.retain(|b| b.buf.size >= need);
        while self.ring.len() < shot::RING {
            match shot::ReadBuf::new(d, need) {
                Ok(b) => self.ring.push(b),
                Err(e) => {
                    eprintln!("vkback live: screenshot buffer not made ({e}); {} of {} in the ring", self.ring.len(), shot::RING);
                    break;
                }
            }
        }
    }

    /// The held copy goes (the device is idle: no present reads it).
    fn free_held(&mut self) {
        if let Some((img, mem)) = self.held.take() {
            unsafe {
                self.dev.destroy_image(img, None);
                self.dev.free_memory(mem, None);
            }
        }
        self.held_full = false;
    }

    /// The held copy, made at its first use (moved to GENERAL in `cb`).
    unsafe fn held_image(&mut self, d: &Dev, cb: vk::CommandBuffer) -> Result<vk::Image, String> {
        if let Some((img, _)) = self.held {
            return Ok(img);
        }
        unsafe {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(self.format)
                .extent(vk::Extent3D { width: self.extent.width, height: self.extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
            let img = d.dev.create_image(&ci, None).map_err(|e| format!("held frame image: {e}"))?;
            let mem = match d.alloc(d.dev.get_image_memory_requirements(img), vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
                Ok(m) => m,
                Err(e) => {
                    d.dev.destroy_image(img, None);
                    return Err(format!("held frame memory: {e}"));
                }
            };
            if let Err(e) = d.dev.bind_image_memory(img, mem, 0) {
                d.dev.destroy_image(img, None);
                d.dev.free_memory(mem, None);
                return Err(format!("held frame bind: {e}"));
            }
            self.held = Some((img, mem));
            let b = vk::ImageMemoryBarrier::default()
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img)
                .subresource_range(color_range());
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[b]);
            Ok(img)
        }
    }

    /// Records the picture into swapchain image `dst` (left in TRANSFER_DST_OPTIMAL): the title's
    /// frame letterboxed (and into the held copy), or the held copy with the compile line over it.
    unsafe fn compose(&mut self, d: &Dev, cb: vk::CommandBuffer, idx: usize, dst: vk::Image, what: &Source) -> Result<(), String> {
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
                Source::Title { src, w, h, fmt, over, line } => {
                    let (ox, oy, bw, bh) = present_rect(ew, eh, w, h, ultrawide_on());
                    // A shrink, 2-plane composite, or present sharpening goes through the compute shader (scale.rs);
                    // an uncomposited 1:1 copy or enlargement goes through the blit.
                    let sharpen = crate::config_overlay::sharpen();
                    let shrink = (bw as u32) < w || (bh as u32) < h;
                    let use_scale = shrink || over.is_some() || sharpen > 0.0;
                    let flags = if use_scale { scale::flags_for(d, fmt) } else { None };
                    let filter = match (self.scale.as_mut(), flags) {
                        (Some(sc), Some(_)) => match sc.prepare(d, cb, src, fmt, bw as u32, bh as u32, over.map(|(img, _, _, fmt)| (img, fmt))) {
                            Ok(()) => true,
                            Err(e) => {
                                eprintln!("vkback live: {e}; this frame is shrunk with the bilinear blit");
                                false
                            }
                        },
                        _ => false,
                    };
                    let src_b = vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                        .dst_access_mask(if filter { vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ } else { vk::AccessFlags::TRANSFER_READ })
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(src)
                        .subresource_range(range);
                    let mut img_barriers = [to_dst, src_b, vk::ImageMemoryBarrier::default()];
                    let mut n_barriers = 2;
                    if filter && let Some((oimg, _, _, _)) = over {
                        img_barriers[2] = vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::GENERAL)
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
                        (src, vk::ImageLayout::GENERAL, (w as i32, h as i32), if shrink || (bw as u32, bh as u32) != (w, h) { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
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
                        self.scale.as_ref().unwrap().record(cb, (w, h), (bw as u32, bh as u32), over.map(|(_, ow, oh, _)| (ow, oh)), flags.unwrap(), sharpen);
                        // The filter's write -> the copies' read, and the clears -> the copies.
                        let b = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
                        d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                    } else {
                        tt(cb);
                    }
                    d.dev.cmd_blit_image(cb, from, from_layout, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], filter_kind);
                    if let Some(h) = held {
                        d.dev.cmd_blit_image(cb, from, from_layout, h, vk::ImageLayout::GENERAL, &[blit], filter_kind);
                        self.held_full = true;
                    }
                    if let Some(sc) = self.scale.as_mut() {
                        sc.stamp_end(cb);
                    }
                    // The compile line (pipewait `LINGER`), corner Mini-HUD, and F10 config overlay;
                    // the held copy above stays clean.
                    self.draw_overlays(d, cb, idx, dst, line)?;
                }
                Source::Overlay { text, done, total } => {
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
                    self.draw_overlays(d, cb, idx, dst, Some((text, done, total)))?;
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
        let menu_rect = if menu_open {
            let snap = crate::config_overlay::snapshot();
            menu::render_menu(&snap, ew, eh, &mut self.menu_scratch)
        } else {
            None
        };

        let mut total_words = 0usize;
        if let Some((_, _, _, _, ref px)) = line_px {
            total_words += px.len();
        }
        if hud_rect.is_some() {
            total_words += self.hud_scratch.len();
        }
        if menu_rect.is_some() {
            total_words += self.menu_scratch.len();
        }
        if total_words == 0 {
            return Ok(());
        }
        let total_bytes = (total_words as u64) * 4;
        if self.panel.as_ref().is_none_or(|b| b.size < total_bytes) {
            if let Some(b) = self.panel.take() {
                d.free_buf(b);
            }
            self.panel = Some(d.buffer(total_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?);
        }
        let b = self.panel.as_ref().unwrap();
        let bl = self.blend.as_ref().unwrap();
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
            if let Some((x, y, pw, ph)) = menu_rect {
                let bytes = self.menu_scratch.len() * 4;
                std::ptr::copy_nonoverlapping(self.menu_scratch.as_ptr().cast::<u8>(), b.ptr.add(byte_off), bytes);
                bl.record(cb, idx, dst, (ew, eh), b.addr + byte_off as u64, (x, y, pw, ph));
            }
        }
        Ok(())
    }

    /// The game window's events since the last frame: our child follows its size, a minimise
    /// stops showing, a destroy ends the presenter.
    fn follow(&mut self, d: &Dev, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        let seen = self.host.poll(log);
        if seen.destroyed {
            return Err(Gone);
        }
        if let Some(m) = seen.mapped {
            self.mapped = m;
        }
        if let Some((w, h)) = seen.size
            && (w, h) != (self.extent.width, self.extent.height)
        {
            self.host.resize(w, h);
            self.recreate(d, log)?;
            log(&format!("vkback live: the game window is now {w}x{h}; swapchain made again"));
        }
        Ok(())
    }

    /// Waits until the presents handed over have run (or were dropped with the thread).
    fn settle(&self) {
        let mut g = lock_out(&self.out.0);
        while g.queued > 0 {
            g = self.out.1.wait(g).unwrap_or_else(|p| p.into_inner());
        }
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
        Some(shot::Taken { buf, w: ew, h: eh, bgra, outs, src, req: req.then(|| base.with_extension("req")), shown: self.presented + 1, cost_us: 0.0 })
    }

    fn show(&mut self, d: &Dev, run: &dyn Fn(Box<dyn FnOnce() + Send>), what: Source, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        // The title frame's source (for a source dump); none for the overlay.
        let (src, w, h, fmt) = match what {
            Source::Title { src, w, h, fmt, .. } => (src, w, h, fmt),
            Source::Overlay { .. } => (vk::Image::null(), 0, 0, vk::Format::UNDEFINED),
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
        if crate::config_overlay::take_swapchain_dirty() {
            self.recreate(d, log)?;
            log(&format!("vkback live: swapchain recreated for present mode {:?}", self.present_mode));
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
                    match scale::flags_for(d, fmt) {
                        Some(0) => "float taken as linear",
                        Some(2) => "sRGB format, decoded by the sampler",
                        Some(_) => "UNORM decoded with the sRGB curve",
                        None => "not sampleable",
                    },
                    self.extent.width,
                    self.extent.height,
                    self.format,
                    self.color_space,
                    self.present_mode,
                    if self.slots.slots[slot_idx].scale.is_none() { "bilinear blit (no area filter)" } else { "area filter" },
                ));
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
                self.panel = self.slots.slots[slot_idx].panel.take();
                self.scale = self.slots.slots[slot_idx].scale.take();
                let compose_res = self.compose(d, cb, idx as usize, dst, &what);
                self.slots.slots[slot_idx].panel = self.panel.take();
                self.slots.slots[slot_idx].scale = self.scale.take();
                compose_res?;
                let scale_used = matches!(what, Source::Title { .. }) && self.slots.slots[slot_idx].scale.is_some();
                // Screenshots (shot.rs): this frame's copies ride in its own submission; timed for the shot's line.
                let t_shot = std::time::Instant::now();
                let taken = self.take_shot(d, (src, w, h, fmt), log);
                if let Some(sd) = taken.as_ref().and_then(|t| t.src.as_ref()) {
                    let region = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                        .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                    d.dev.cmd_copy_image_to_buffer(cb, src, vk::ImageLayout::GENERAL, sd.buf.buf.buf, &[region]);
                }
                let mut last = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                if let Some(b) = taken.as_ref().and_then(|t| t.buf.as_ref()) {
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
                    if let Some(t) = taken {
                        if let Some(b) = &t.buf {
                            b.unlend();
                        }
                        if let Some(s) = &t.src {
                            s.buf.unlend();
                        }
                    }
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

impl Drop for Presenter {
    fn drop(&mut self) {
        self.settle();
        let submit_failed = lock_out(&self.out.0).submit_failed;
        unsafe {
            let fences: Vec<vk::Fence> = self.slots.iter_in_flight().map(|s| s.fence).collect();
            if !fences.is_empty() && !submit_failed {
                let _ = self.dev.wait_for_fences(&fences, true, u64::MAX);
            }
            // The swapchain's images may still be presented (see `recreate`).
            let _ = self.dev.device_wait_idle();
            self.slots.drain_fifo(|slot| {
                let _ = self.dev.reset_fences(&[slot.fence]);
                if let Some(t) = slot.pending.take() {
                    shot::done(t);
                }
                if std::mem::take(&mut slot.scale_used)
                    && let Some(sc) = slot.scale.as_mut()
                {
                    sc.collect(&mut |s| eprintln!("{s}"), "filter");
                }
            });
            self.free_held();
            self.ring.clear();
            self.blend = None;
            self.scale = None;
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swap_fn.destroy_swapchain(self.swapchain, None);
            }
            if self.surface != vk::SurfaceKHR::null() {
                self.surface_fn.destroy_surface(self.surface, None);
            }
            for s in self.done.drain(..) {
                if s != vk::Semaphore::null() {
                    self.dev.destroy_semaphore(s, None);
                }
            }
            for slot in self.slots.drain_slots() {
                if slot.acquire != vk::Semaphore::null() {
                    self.dev.destroy_semaphore(slot.acquire, None);
                }
                if slot.fence != vk::Fence::null() {
                    self.dev.destroy_fence(slot.fence, None);
                }
                if let Some(b) = slot.panel {
                    self.dev.destroy_buffer(b.buf, None);
                    self.dev.free_memory(b.mem, None);
                }
            }
            if self.pool != vk::CommandPool::null() {
                // Its command buffers with it.
                self.dev.destroy_command_pool(self.pool, None);
            }
            if let Some(b) = self.panel.take() {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
        }
    }
}

/// The presents handed to the submission thread: how many have not run yet, and the outcome of
/// the last one (taken at the next show).
#[derive(Default)]
struct Out {
    queued: u32,
    submitted: Option<vk::Result>,
    submit_failed: bool,
    presented: Option<vk::Result>,
}

struct PresentGuard(Arc<(Mutex<Out>, Condvar)>);

impl Drop for PresentGuard {
    /// Decrements `queued` once both blit submit and `vkQueuePresentKHR` finish (or drop).
    fn drop(&mut self) {
        let mut g = lock_out(&self.0 .0);
        g.queued -= 1;
        self.0 .1.notify_all();
    }
}

struct PresentCall {
    swap_fn: ash::khr::swapchain::Device,
    queue: vk::Queue,
    swapchain: vk::SwapchainKHR,
    idx: u32,
    done: vk::Semaphore,
    guard: PresentGuard,
}

impl PresentCall {
    fn run(self) {
        let signals = [self.done];
        let sc = [self.swapchain];
        let ix = [self.idx];
        let p = unsafe { self.swap_fn.queue_present(self.queue, &vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&sc).image_indices(&ix)) };
        crate::lat::ev("qpresent", self.idx as u64, 0);
        let mut g = lock_out(&self.guard.0 .0);
        if let Err(e) = p {
            g.presented.get_or_insert(e);
        }
    }
}

/// One present for the submission thread: the blit's submission, then vkQueuePresent on the
/// semaphore it signals (offloaded to `vkback-present` when a dedicated queue is available so
/// `vkback-submit` never blocks on `vkQueuePresentKHR`).
struct Queued {
    dev: ash::Device,
    swap_fn: ash::khr::swapchain::Device,
    queue: vk::Queue,
    cb: vk::CommandBuffer,
    acquire: vk::Semaphore,
    done: vk::Semaphore,
    fence: vk::Fence,
    swapchain: vk::SwapchainKHR,
    idx: u32,
    guard: PresentGuard,
    present_tx: Option<(std::sync::mpsc::Sender<PresentCall>, vk::Queue)>,
}

fn lock_out(m: &Mutex<Out>) -> std::sync::MutexGuard<'_, Out> {
    umem::lockwait::lock(m).unwrap_or_else(|p| p.into_inner())
}

impl Queued {
    fn run(self) {
        let waits = [self.acquire];
        let stages = [vk::PipelineStageFlags::TRANSFER];
        let cbs = [self.cb];
        let signals = [self.done];
        let si = vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cbs).signal_semaphores(&signals);
        // Not `dev::submit_on`: the blit reads vkback's own image, no title memory, so it
        // needs no sparse-bind wait (and umem's unbinds need not wait for it).
        let q = crate::dev::queue_lock();
        let r = unsafe { self.dev.queue_submit(self.queue, &[si], self.fence) };
        if let Some((tx, pq)) = self.present_tx {
            drop(q);
            {
                let mut g = lock_out(&self.guard.0 .0);
                if let Err(e) = r {
                    g.submitted.get_or_insert(e);
                    g.submit_failed = true;
                }
            }
            if r.is_ok() {
                let _ = tx.send(PresentCall {
                    swap_fn: self.swap_fn,
                    queue: pq,
                    swapchain: self.swapchain,
                    idx: self.idx,
                    done: self.done,
                    guard: self.guard,
                });
            }
            return;
        }
        let p = r.is_ok().then(|| {
            let sc = [self.swapchain];
            let ix = [self.idx];
            unsafe { self.swap_fn.queue_present(self.queue, &vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&sc).image_indices(&ix)) }
        });
        drop(q);
        // Latency trace: when the frame really went to the display (the renderer's "present" is when it
        // handled the title's Present; this one follows the frame's submissions on the submission thread,
        // so a stall there, e.g. a long sparse bind flush, shows as a display gap). In-memory buffer, the
        // trace's writer thread writes it (rule 31); the submission thread only appends a line.
        crate::lat::ev("qpresent", self.idx as u64, 0);
        let mut g = lock_out(&self.guard.0 .0);
        if let Err(e) = r {
            g.submitted.get_or_insert(e);
            g.submit_failed = true;
        }
        // Suboptimal (Ok(true)) is shown on as before; out of date makes the swapchain again at the next show.
        if let Some(Err(e)) = p {
            g.presented.get_or_insert(e);
        }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// Picks a swapchain present mode from the surface's supported list, honouring
/// `VKB_PRESENT_MODE` (`fifo`, `mailbox`, `immediate`) when set.
fn pick_present_mode(modes: &[vk::PresentModeKHR], asked: Option<&str>) -> vk::PresentModeKHR {
    if let Some(spec) = asked {
        match spec.trim().to_ascii_lowercase().as_str() {
            "fifo" => return vk::PresentModeKHR::FIFO,
            "mailbox" => {
                return if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                    vk::PresentModeKHR::MAILBOX
                } else {
                    vk::PresentModeKHR::FIFO
                };
            }
            "immediate" => {
                return [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                    .into_iter()
                    .find(|m| modes.contains(m))
                    .unwrap_or(vk::PresentModeKHR::FIFO);
            }
            _ => {}
        }
    }
    [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
        .into_iter()
        .find(|m| modes.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO)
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
    fn ultrawide_and_hdr10_helpers_match_expected_modes() {
        // 16:9 content inside 3440x1440 (21:9): letterboxed unless ultrawide passthrough is on.
        let lb = super::present_rect(3440, 1440, 2560, 1440, false);
        assert_eq!(lb, (440, 0, 2560, 1440));
        let uw = super::present_rect(3440, 1440, 2560, 1440, true);
        assert_eq!(uw, (0, 0, 3440, 1440));
        // Standard 16:9 output stays 1:1 even when ultrawide flag is set.
        assert_eq!(super::present_rect(2560, 1440, 2560, 1440, true), (0, 0, 2560, 1440));

        let sdr = vk::SurfaceFormatKHR {
            format: vk::Format::B8G8R8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let hdr = vk::SurfaceFormatKHR {
            format: vk::Format::A2B10G10R10_UNORM_PACK32,
            color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
        };
        assert_eq!(super::pick_surface_format(&[sdr, hdr], false), Some(sdr));
        assert_eq!(super::pick_surface_format(&[sdr, hdr], true), Some(hdr));
        assert_eq!(super::pick_surface_format(&[sdr], true), Some(sdr));
    }
}

fn ultrawide_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envc!("VKB_ULTRAWIDE").is_ok_and(|v| v == "1"))
}

fn hdr10_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envc!("VKB_HDR10").is_ok_and(|v| v == "1"))
}

/// Computes `(ox, oy, bw, bh)` destination rectangle in window pixels (`ew` x `eh`),
/// filling native ultrawide (>16:9) viewports when `ultrawide` is enabled or letterboxing 16:9.
pub(crate) fn present_rect(ew: u32, eh: u32, src_w: u32, src_h: u32, ultrawide: bool) -> (i32, i32, i32, i32) {
    if ultrawide && (ew as f32 / eh.max(1) as f32) > (16.0 / 9.0 + 0.05) {
        return (0, 0, ew as i32, eh as i32);
    }
    let (ww, wh) = (ew as f32, eh as f32);
    let s = (ww / src_w.max(1) as f32).min(wh / src_h.max(1) as f32);
    let (bw, bh) = (((src_w as f32 * s) as i32).max(1), ((src_h as f32 * s) as i32).max(1));
    let (ox, oy) = ((ww as i32 - bw) / 2, (wh as i32 - bh) / 2);
    (ox, oy, bw, bh)
}

/// Selects an HDR10 ST2084 10-bit surface format when `want_hdr10` is enabled and supported,
/// otherwise preferring `B8G8R8A8_UNORM` SDR.
pub(crate) fn pick_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    want_hdr10: bool,
) -> Option<vk::SurfaceFormatKHR> {
    if want_hdr10 {
        if let Some(hdr) = formats.iter().copied().find(|f| {
            f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    f.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        }) {
            return Some(hdr);
        }
    }
    formats
        .iter()
        .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
        .or(formats.first())
        .copied()
}

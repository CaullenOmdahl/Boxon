//! Swapchain lifecycle, surface/present-mode selection, held-frame copy management,
//! window resize/visibility tracking, and async `vkQueuePresentKHR` dispatch for [`Presenter`].

use super::{blend, fsr, platform, scale, shot, FrameRing, PresentSlot, Presenter, ShowError, PRESENT_SLOTS};
use crate::dev::Dev;
use ash::vk;
use std::sync::{Arc, Condvar, Mutex};

impl Presenter {
    /// Creates a [`Presenter`] for game window `parent`, opening the host child window,
    /// surface, optional dedicated present queue worker, command pool, frame ring slots, and
    /// initial swapchain.
    pub(super) fn new(d: &Dev, parent: u64, log: &mut dyn FnMut(&str)) -> Result<Presenter, String> {
        let (host, w, h) = platform::Host::open(parent, log)?;
        unsafe {
            let fsr_hook = fsr::FsrHook::cached();
            log(&format!("vkback live: upscaler: {}", fsr_hook.summary()));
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
            // #217: told to `hdr::title_query` (a title not asked yet is told SDR without it).
            crate::hdr::set_compositor(scale_ok);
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
                ext_menu_panel: None,
                ext_menu_uploaded_seq: 0,
                ext_menu_uploaded_extent: (0, 0),
                blend: None,
                scale: None,
                hdr_capable: scale_ok,
                want_hdr10: false,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                src_seen: None,
                hdr_blit_refused: false,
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
                legend_scratch: Vec::new(),
                legend_last_draw: None,
                legend_last_extent: (0, 0),
                legend_cached_rect: None,
                menu_scratch: Vec::new(),
                ext_panel_cache: super::ext_overlay::PanelCache::new(),
                ext_fallback: super::ext_overlay::EmptyFallbackGrace::new(),
                ext_config_epoch: 0,
                pacer: super::pacer::FramePacer::default(),
                present_wait_fn: (d.present_wait && crate::envc!("VKB_PRESENT_WAIT").map_or(true, |v| v != "0"))
                    .then(|| ash::khr::present_wait::Device::new(&d.instance, &d.dev)),
                next_present_id: 1,
            };
            // From here on Drop frees what was made.
            p.surface = p.host.create_surface(&d.entry, &d.instance)?;
            if !p.surface_fn.get_physical_device_surface_support(d.phys, d.family, p.surface).unwrap_or(false) {
                return Err("queue family cannot present to the surface".into());
            }
            if let Some((pq, pf)) = d.present_queue
                && pf != d.family && p.surface_fn.get_physical_device_surface_support(d.phys, pf, p.surface).unwrap_or(false) {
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
            p.pool = d
                .dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(d.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(|e| e.to_string())?;
            let cbs = d
                .dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(p.pool).command_buffer_count(PRESENT_SLOTS as u32))
                .map_err(|e| e.to_string())?;
            for (cb, sc) in cbs.into_iter().zip(scales) {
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
                    ext_menu_panel: None,
                    ext_menu_uploaded_seq: 0,
                    ext_menu_uploaded_extent: (0, 0),
                    scale: sc,
                    scale_used: false,
                });
            }
            p.recreate(d, log)?;
            Ok(p)
        }
    }

    /// Drains in-flight presents, idles the device, and (re)creates the swapchain, per-image
    /// release semaphores, screenshot readback ring, and overlay blend pipeline.
    pub(super) fn recreate(&mut self, d: &Dev, log: &mut dyn FnMut(&str)) -> Result<(), String> {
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
            // HDR10 (#217, hdr.rs): an HDR10 swapchain only with the compositor (the blit cannot
            // encode PQ), the colour-space extension, and the mode / what the title was told.
            let hdr = crate::hdr::Settings::get();
            let title = crate::hdr::title_state();
            let mut want_hdr10 = self.hdr_capable
                && crate::hdr::want_hdr10_swapchain(hdr.mode, title, d.swapchain_colorspace);
            // INVARIANT (#217): the HDR pipeline is made here, only for an HDR10 swapchain; if it
            // cannot be, the presenter is SDR-only from now on (`hdr_capable`, which also stops
            // `show` from asking for HDR10 again) and the SDR compositor is untouched.
            if want_hdr10
                && let Err(e) = self.ensure_hdr_pipelines()
            {
                log(&format!("vkback present: {e}; HDR10 is not used, frames stay on the SDR compositor"));
                self.hdr_capable = false;
                crate::hdr::set_compositor(false);
                want_hdr10 = false;
            }
            self.want_hdr10 = want_hdr10;
            // HDR10 only in a format the device can blit into (and with an intermediate it can write),
            // from its format properties (INVARIANT (#217), `hdr::hdr10_path_format`).
            let f = crate::hdr::pick_surface_format(&formats, want_hdr10, &|fmt| {
                d.instance.get_physical_device_format_properties(d.phys, fmt)
            })
            .ok_or("no surface format")?;
            let hdr10 = f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
            if want_hdr10 || title == crate::hdr::TitleHdr::Hdr10 {
                log(&format!(
                    "vkback present: dynamic range {}: swapchain {:?} {:?} (mode {}, title {:?}, peak {} nits, SDR white {} nits){}",
                    if hdr10 { "HDR10" } else { "SDR" },
                    f.format,
                    f.color_space,
                    hdr.mode.as_str(),
                    title,
                    hdr.peak_nits,
                    crate::hdr::SDR_REFERENCE_WHITE_NITS,
                    if !hdr10 && title == crate::hdr::TitleHdr::Hdr10 {
                        "; the title renders HDR10 but no HDR10 swapchain was made: its frames are converted to SDR"
                    } else {
                        ""
                    }
                ));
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
            self.next_present_id = 1;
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
            // INVARIANT (#217): an HDR10 swapchain carries the mastering metadata the title was told.
            if hdr10 {
                match &d.hdr_metadata {
                    Some(m) => m.set_hdr_metadata(&[self.swapchain], &[crate::hdr::metadata(hdr)]),
                    None => log(
                        "vkback present: no VK_EXT_hdr_metadata: the HDR10 swapchain has no mastering metadata (the display assumes its own)",
                    ),
                }
            }
            self.size_ring(d);
            // The device is idle (above): no present uses the old draw's views.
            self.blend = None;
            let pq_white = if hdr10 {
                crate::hdr::SDR_REFERENCE_WHITE_NITS / crate::hdr::PQ_MAX_NITS
            } else {
                0.0
            };
            match blend::Blend::new(&d.dev, &self.images, f.format, pq_white) {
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

    /// Makes the HDR (PQ) compositor pipeline of every present slot (#217; `scale::Scale::ensure_hdr`),
    /// only when an HDR10 swapchain is about to be made. The first failure is returned.
    fn ensure_hdr_pipelines(&mut self) -> Result<(), String> {
        for slot in &mut self.slots.slots {
            match slot.scale.as_mut() {
                Some(sc) => sc.ensure_hdr()?,
                None => return Err("present scale: no compositor".to_owned()),
            }
        }
        Ok(())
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
    pub(super) unsafe fn held_image(&mut self, d: &Dev, cb: vk::CommandBuffer) -> Result<vk::Image, String> {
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

    /// The game window's events since the last frame: our child follows its size, a minimise
    /// stops showing, a destroy ends the presenter.
    pub(super) fn follow(&mut self, d: &Dev, log: &mut dyn FnMut(&str)) -> Result<(), ShowError> {
        let seen = self.host.poll(log);
        if seen.destroyed {
            return Err(ShowError::Gone);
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
                if let Some(b) = slot.ext_menu_panel {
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
            if let Some(b) = self.ext_menu_panel.take() {
                self.dev.destroy_buffer(b.buf, None);
                self.dev.free_memory(b.mem, None);
            }
        }
    }
}

/// The presents handed to the submission thread: how many have not run yet, and the outcome of
/// the last one (taken at the next show).
#[derive(Default)]
pub(super) struct Out {
    pub(super) queued: u32,
    pub(super) submitted: Option<vk::Result>,
    pub(super) submit_failed: bool,
    pub(super) presented: Option<vk::Result>,
}

/// RAII guard that decrements [`Out::queued`] and wakes [`Presenter::settle`] when a queued
/// present finishes or is dropped.
pub(super) struct PresentGuard(pub(super) Arc<(Mutex<Out>, Condvar)>);

impl Drop for PresentGuard {
    /// Decrements `queued` once both blit submit and `vkQueuePresentKHR` finish (or drop).
    fn drop(&mut self) {
        let mut g = lock_out(&self.0 .0);
        g.queued -= 1;
        self.0 .1.notify_all();
    }
}

/// Dedicated `vkback-present` worker payload for executing `vkQueuePresentKHR` off the
/// submission thread.
pub(super) struct PresentCall {
    swap_fn: ash::khr::swapchain::Device,
    queue: vk::Queue,
    swapchain: vk::SwapchainKHR,
    idx: u32,
    present_id: u64,
    done: vk::Semaphore,
    guard: PresentGuard,
}

impl PresentCall {
    fn run(self) {
        let signals = [self.done];
        let sc = [self.swapchain];
        let ix = [self.idx];
        let pids = [self.present_id];
        let mut pid = vk::PresentIdKHR::default().present_ids(&pids);
        let mut pi = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&sc).image_indices(&ix);
        if self.present_id > 0 {
            pi = pi.push_next(&mut pid);
        }
        let p = unsafe { self.swap_fn.queue_present(self.queue, &pi) };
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
pub(super) struct Queued {
    pub(super) dev: ash::Device,
    pub(super) swap_fn: ash::khr::swapchain::Device,
    pub(super) queue: vk::Queue,
    pub(super) cb: vk::CommandBuffer,
    pub(super) acquire: vk::Semaphore,
    pub(super) done: vk::Semaphore,
    pub(super) fence: vk::Fence,
    pub(super) swapchain: vk::SwapchainKHR,
    pub(super) idx: u32,
    pub(super) present_id: u64,
    pub(super) guard: PresentGuard,
    pub(super) present_tx: Option<(std::sync::mpsc::Sender<PresentCall>, vk::Queue)>,
}

/// Acquires [`Out`] under lockwait instrumentation, recovering from poison.
pub(super) fn lock_out(m: &Mutex<Out>) -> std::sync::MutexGuard<'_, Out> {
    umem::lockwait::lock(m).unwrap_or_else(|p| p.into_inner())
}

impl Queued {
    /// Submits the recorded present blit command buffer and dispatches `vkQueuePresentKHR`
    /// either to the dedicated present worker or inline on `self.queue`.
    pub(super) fn run(self) {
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
                    present_id: self.present_id,
                    done: self.done,
                    guard: self.guard,
                });
            }
            return;
        }
        let p = r.is_ok().then(|| {
            let sc = [self.swapchain];
            let ix = [self.idx];
            let pids = [self.present_id];
            let mut pid = vk::PresentIdKHR::default().present_ids(&pids);
            let mut pi = vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&sc).image_indices(&ix);
            if self.present_id > 0 {
                pi = pi.push_next(&mut pid);
            }
            unsafe { self.swap_fn.queue_present(self.queue, &pi) }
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

/// Full-mip, single-layer `COLOR` subresource range used for swapchain and held-image barriers.
pub(super) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)
}

/// Picks a swapchain present mode from the surface's supported list, honouring
/// `VKB_PRESENT_MODE` (`fifo`, `mailbox`, `immediate`) when set.
pub(super) fn pick_present_mode(modes: &[vk::PresentModeKHR], asked: Option<&str>) -> vk::PresentModeKHR {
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

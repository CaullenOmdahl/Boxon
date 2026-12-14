//! Colour twins of depth textures written through unordered access, one per plane (moved out of
//! lib.rs with the stencil-plane twin, 2026-11-27, to keep lib.rs under its allowlisted size).

use crate::*;

/// The planes of a depth texture that get a colour twin (`depth_twin`).
pub(crate) const PLANE_DEPTH: u8 = 0;
pub(crate) const PLANE_STENCIL: u8 = 1;
pub(crate) const PLANES: [u8; 2] = [PLANE_DEPTH, PLANE_STENCIL];

/// The colour twin of one plane of a depth texture shaders write through unordered access
/// (boxon-gpu-vk resource.rs `twin_texture`): Vulkan offers no storage depth images, so the title's
/// unordered views show a colour image of the plane's bits (R32_SFLOAT for 32-bit depth, R16_UNORM
/// for 16-bit, R8_UINT for a stencil plane), copied from and back to that plane through a buffer.
/// The stencil plane has a twin of its own, as on the D3D12 path: the title's tiled lighting writes
/// each pixel's class into the depth plane and masks into the stencil plane in one compute pass
/// (textures t13: R16_UNORM and R8_UINT plane-1 UAVs of its 2560x1440 D16S8 texture).
pub(crate) struct DepthTwin {
    pub(crate) image: vk::Image,
    /// The depth texture's description (for the retired list).
    pub(crate) desc: ResourceDesc,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) fmt: vk::Format,
    /// Required staging capacity in `VulkanBackend::twin_buf` for copying this twin (#194).
    pub(crate) byte_len: u64,
    /// Per subresource: depth plane -> buffer and buffer -> twin (the same offsets).
    pub(crate) regions: Vec<(vk::BufferImageCopy, vk::BufferImageCopy)>,
    /// The depth texture was written (target, clear) since the twin was given it.
    pub(crate) depth_newer: bool,
    /// The list being recorded used the twin, and the op count at its last use and at the last
    /// write of the depth texture.
    pub(crate) used: Option<u64>,
    pub(crate) depth_at: u64,
    /// Ever used (only such twins are given the depth texture at list starts).
    pub(crate) ever: bool,
    /// Shaders wrote the twin since the depth texture was last given it (`twin_bring_depth`).
    pub(crate) twin_newer: bool,
}

impl VulkanBackend {
    /// Whether a read of the slot at `addr` acts on a depth twin (`twin_read`): a twin slot, or a
    /// view of a depth texture that has a twin.
    pub fn twin_relevant(&self, addr: u64) -> bool {
        if self.desc.twins.is_empty() {
            return false;
        }
        let Some(index) = self.slot_index(addr) else { return false };
        self.desc.twin_slots.contains_key(&index) || self.res.slot_img.get(index as usize).is_some_and(|id| *id != 0 && self.has_twin(*id))
    }

    /// Whether depth texture `id` has a twin of either plane.
    pub(crate) fn has_twin(&self, id: u64) -> bool {
        PLANES.iter().any(|&p| self.desc.twins.contains_key(&(id, p)))
    }

    /// True if any plane twin of `id` holds newer contents than the depth texture or is active in
    /// the current open list (`twin_bring(false)` would emit copy commands).
    #[inline]
    pub(crate) fn twin_newer_any(&self, id: u64) -> bool {
        !self.desc.twins.is_empty()
            && PLANES.iter().any(|&p| self.desc.twins.get(&(id, p)).is_some_and(|t| t.twin_newer || t.used.is_some()))
    }

    /// True when `read_hooks` on `index` is exclusively a read-only SRV of a depth texture whose
    /// twin is NOT newer (`twin_read` / `exact.read` / `texback_read` are guaranteed no-ops).
    #[inline]
    pub(crate) fn slot_hook_is_clean_depth_srv(&self, index: u32) -> bool {
        if self.desc.twin_slots.contains_key(&index) || self.texback.has_slot(index) || self.desc.exact.home_of(index).is_some() {
            return false;
        }
        match self.res.slot_img.get(index as usize).copied().filter(|&id| id != 0) {
            Some(id) => !self.twin_newer_any(id),
            None => true,
        }
    }

    /// The twin of plane `plane` of depth texture `id`, made on first use: an image of the plane's
    /// bits as colour, and a device-local buffer the copies go through. `None` for formats without
    /// one. As boxon-gpu-vk `twin_texture` (resource.rs:442-475): R32 for a 32-bit depth plane, R16
    /// for a 16-bit one, R8_UINT (its R8 typeless twin viewed as 62, `twin_uav`) for a stencil plane.
    /// Unlike the D3D12 path, the stencil plane is copied to and from the buffer by aspect, and the
    /// depth plane of D24S8 (D32_SFLOAT_S8_UINT here) is copied as well, not drawn by a pass: no
    /// Vulkan copy needs a common format family.
    pub(crate) fn depth_twin(&mut self, id: u64, plane: u8) -> Option<&DepthTwin> {
        if !self.desc.twins.contains_key(&(id, plane)) {
            let img = *self.res.images.get(&id)?;
            let (fmt, bpp, aspect) = match img.fmt {
                f if plane == PLANE_STENCIL && fmt::has_stencil(f) => (vk::Format::R8_UINT, 1u64, vk::ImageAspectFlags::STENCIL),
                _ if plane == PLANE_STENCIL => return None,
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => (vk::Format::R32_SFLOAT, 4u64, vk::ImageAspectFlags::DEPTH),
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (vk::Format::R16_UNORM, 2, vk::ImageAspectFlags::DEPTH),
                _ => return None,
            };
            let d = img.desc;
            let (w, h) = (d.width as u32, d.height.max(1));
            let depth3 = if d.dimension == 4 { u32::from(d.depth_or_array) } else { 1 };
            // INVARIANT (#264): DepthTwin images are non-target storage/sampled copies (no DCC)
            // and are shared `CONCURRENT` across graphics + compute families so async compute
            // lists can sample/UAV-write depth/stencil twins without QFOT.
            let (async_fams, async_len) = self.d.async_families_buf();
            let mut ci = vk::ImageCreateInfo::default()
                .image_type(if d.dimension == 4 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
                .format(fmt)
                .extent(vk::Extent3D { width: w, height: h, depth: depth3 })
                .mip_levels(img.mips)
                .array_layers(img.layers)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if async_len > 1 {
                ci = ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&async_fams[..async_len]);
            }
            let mut regions = vec![];
            let mut off = 0u64;
            for layer in 0..img.layers {
                for mip in 0..img.mips {
                    let e = vk::Extent3D { width: (w >> mip).max(1), height: (h >> mip).max(1), depth: (depth3 >> mip).max(1) };
                    let sub = |aspect| vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(mip).base_array_layer(layer).layer_count(1);
                    let a = vk::BufferImageCopy::default().buffer_offset(off).image_subresource(sub(aspect)).image_extent(e);
                    let b = vk::BufferImageCopy::default().buffer_offset(off).image_subresource(sub(vk::ImageAspectFlags::COLOR)).image_extent(e);
                    regions.push((a, b));
                    off = (off + u64::from(e.width) * u64::from(e.height) * u64::from(e.depth) * bpp).next_multiple_of(16);
                }
            }
            unsafe {
                let image = self.d.dev.create_image(&ci, None).ok()?;
                let req = self.d.dev.get_image_memory_requirements(image);
                let _tag = umem::memreport::tag("vkback twin");
                let sub = if self.live {
                    self.d
                        .find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                        .and_then(|ty| self.arena_memory(image, ty, req, true))
                } else {
                    None
                };
                let mem = match sub {
                    Some((amem, off, piece)) => {
                        if self.d.dev.bind_image_memory(image, amem, off).is_err() {
                            self.res.arena.free(piece);
                            self.d.dev.destroy_image(image, None);
                            return None;
                        }
                        self.res.arena_of.insert(image, piece);
                        vk::DeviceMemory::null()
                    }
                    None => {
                        let Ok(mem) = self.own_memory(req, image) else {
                            self.d.dev.destroy_image(image, None);
                            return None;
                        };
                        if self.d.dev.bind_image_memory(image, mem, 0).is_err() {
                            self.d.dev.destroy_image(image, None);
                            self.d.dev.free_memory(mem, None);
                            return None;
                        }
                        mem
                    }
                };
                // Returns the shared growable twin scratch buffer (`twin_buf`), retiring any smaller prior buffer
                // onto `inflight_temps` at `self.serial + 1` (#194).
                if self.ensure_twin_buf(off.max(16)).is_none() {
                    self.d.dev.destroy_image(image, None);
                    if mem != vk::DeviceMemory::null() {
                        self.d.dev.free_memory(mem, None);
                    } else if let Some(piece) = self.res.arena_of.remove(&image) {
                        self.res.arena.free(piece);
                    }
                    return None;
                }
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
                // To GENERAL; given the depth texture at the next list start.
                let _ = self.record_setup(crate::gpuprof::SETUP_OTHER, |dv, cb| {
                    let b = vk::ImageMemoryBarrier::default().image(image).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).dst_access_mask(vk::AccessFlags::MEMORY_WRITE).subresource_range(range);
                    dv.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
                });
                // Counted per plane (boxon-gpu-vk's `TWINS`), so a run shows which planes got one.
                self.note(if plane == PLANE_STENCIL { "colour twin made: stencil plane" } else { "colour twin made: depth plane" }, || format!("{id:#x} {w}x{h} {:?} as {fmt:?}", img.fmt));
                self.desc.twins.insert((id, plane), DepthTwin { image, desc: d, mem, fmt, byte_len: off.max(16), regions, depth_newer: true, used: None, depth_at: 0, ever: false, twin_newer: false });
                // Reads of the slots that show the texture act on its twin now (`slot_read_at`).
                for &s in self.res.img_slots.get(&id).map_or(&[][..], |v| v.as_slice()) {
                    if self.res.slot_img.get(s as usize) == Some(&id) {
                        self.desc.read_hooks.insert(s);
                    }
                }
            }
        }
        self.desc.twins.get(&(id, plane))
    }

    /// An unordered view of plane `plane` of depth texture `id` as described by `key`: the same
    /// view of that plane's twin.
    pub(crate) fn twin_view(&mut self, id: u64, plane: u8, key: ViewKey) -> Option<Result<vk::ImageView, String>> {
        let (image, fmt) = self.depth_twin(id, plane).map(|t| (t.image, t.fmt))?;
        Some(self.view_for(ViewKey { image, fmt, ..key }, false, false))
    }

    /// An op reads slot `addr`: if it shows a twin, the list uses the twin (shortcut, as the D3D12
    /// path's: every unordered view a shader names counts as written).
    /// The D3D12 path's `twin_use`, for slot reads: the side an op is about to use is brought up
    /// to date first, by a copy recorded here, if the list wrote the other side since. A twin slot
    /// (unordered view of a depth texture) uses the twin, and counts as written; a shader view of a
    /// depth texture that has a twin reads the depth texture.
    pub(crate) fn twin_read(&mut self, index: u32) {
        if let Some(&key) = self.desc.twin_slots.get(&index) {
            self.twin_bring(key, true);
            let op = self.sync.sync_stats.ops + self.draws + self.dispatches;
            if let Some(t) = self.desc.twins.get_mut(&key) {
                t.used = Some(op);
                t.ever = true;
                t.twin_newer = true;
            }
        } else if let Some(id) = self.res.slot_img.get(index as usize).copied().filter(|&id| id != 0) {
            // A shader view may read either plane (stencil SRVs view the stencil aspect).
            for p in PLANES {
                self.twin_bring((id, p), false);
            }
        }
    }

    /// Ensures `self.twin_buf` exists with at least `need` bytes, retiring any undersized prior buffer (#194).
    pub(crate) fn ensure_twin_buf(&mut self, need: u64) -> Option<vk::Buffer> {
        if let Some(b) = self.desc.twin_buf.as_ref().filter(|b| b.size >= need) {
            return Some(b.buf);
        }
        let cap = need.max(16 << 20).next_power_of_two();
        let buf = self
            .d
            .buffer(cap, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false)
            .ok()?;
        let handle = buf.buf;
        if let Some(old) = self.desc.twin_buf.replace(buf) {
            let ep = self.retire_epoch(); self.sync.inflight_temps.push((ep, vec![old]));
        }
        Some(handle)
    }

    /// Brings one side of depth texture `id` and its twin up to date (`twin`: the twin, from the
    /// depth texture; else the depth texture, from the twin) if the other side is newer, with a copy
    /// recorded now, before the op that uses it (boxon-gpu-vk `twin_copy` at `twin_use`).
    pub(crate) fn twin_bring(&mut self, key: (u64, u8), twin: bool) {
        let id = key.0;
        let Some(t) = self.desc.twins.get(&key) else { return };
        let behind = if twin { t.depth_newer } else { t.twin_newer };
        if !behind {
            return;
        }
        let byte_len = t.byte_len;
        let Some(cb) = self.sync.cb else { return };
        let Some(depth) = self.res.images.get(&id).map(|i| i.image) else { return };
        self.end_pass(cb);
        self.barrier_all(cb);
        let Some(buf) = self.ensure_twin_buf(byte_len) else { return };
        let t = self.desc.twins.get_mut(&key).unwrap();
        let (a, b): (Vec<_>, Vec<_>) = t.regions.iter().copied().unzip();
        unsafe {
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            if twin {
                self.vk.cmd_copy_image_to_buffer(cb, depth, vk::ImageLayout::GENERAL, buf, &a);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[m], &[], &[]);
                self.vk.cmd_copy_buffer_to_image(cb, buf, t.image, vk::ImageLayout::GENERAL, &b);
                t.depth_newer = false;
            } else {
                self.vk.cmd_copy_image_to_buffer(cb, t.image, vk::ImageLayout::GENERAL, buf, &b);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[m], &[], &[]);
                self.vk.cmd_copy_buffer_to_image(cb, buf, depth, vk::ImageLayout::GENERAL, &a);
                t.twin_newer = false;
            }
        }
        self.desc.twin_copies += 1;
        self.barrier_all(cb);
        self.sync.need_barrier = true;
    }

    /// Depth texture `id` is written (bound as the depth target, cleared): first given what shaders
    /// wrote into its twin (the D3D12 path's `twin_use` for the depth side), then the twin is behind.
    /// `written`: per plane (depth, stencil), whether the use writes it: a clear by its flags, a
    /// depth target unless the DSV makes the plane read-only (boxon-gpu-vk draw.rs:4322 `depth_state`:
    /// such a view's texture is only read). Both planes are brought back first either way.
    pub(crate) fn depth_written(&mut self, id: u64, written: [bool; 2]) {
        for p in PLANES {
            self.twin_bring((id, p), false);
            if !written[p as usize] {
                continue;
            }
            let op = self.sync.sync_stats.ops + self.draws + self.dispatches;
            if let Some(t) = self.desc.twins.get_mut(&(id, p)) {
                t.depth_newer = true;
                t.depth_at = op;
            }
        }
    }

    /// A copy or resolve between `dst` and `src` is about to be recorded: both are brought up to
    /// date from their twins first, and the destination's twins are behind afterwards, as the D3D12
    /// path's copies and resolves (boxon-gpu-vk list.rs:948-949 and 1318-1319, `twin_use(dst, false,
    /// true)` then `twin_use(src, false, false)`): a copy read a depth texture's stale contents when
    /// shaders had written its twin, and a copy into one left the twin showing the old contents.
    /// As the D3D12 path, the whole destination counts as written (both planes).
    pub(crate) fn twin_copy_use(&mut self, dst: u64, src: u64) {
        if self.desc.twins.is_empty() {
            return;
        }
        if self.has_twin(dst) {
            self.depth_written(dst, [true, true]);
        }
        if self.has_twin(src) {
            for p in PLANES {
                self.twin_bring((src, p), false);
            }
        }
    }

    /// Before a list closes (the D3D12 path's `twins_to_depth`): the depth textures whose twins the
    /// list used are given what shaders wrote, unless the list wrote the depth texture after its
    /// last use of the twin (then the depth texture is newer and the twin is behind).
    pub(crate) fn twins_to_depth(&mut self) {
        let Some(cb) = self.sync.cb else { return };
        let todo: Vec<((u64, u8), bool)> = self.desc.twins.iter().filter_map(|(&key, t)| t.used.map(|u| (key, t.depth_at > u))).collect();
        if todo.is_empty() {
            return;
        }
        let max_bytes = todo
            .iter()
            .filter_map(|(key, depth_after)| {
                let t = self.desc.twins.get(key)?;
                (!depth_after && t.twin_newer).then_some(t.byte_len)
            })
            .max()
            .unwrap_or(0);
        let shared_buf = if max_bytes > 0 { self.ensure_twin_buf(max_bytes) } else { None };
        self.end_pass(cb);
        self.barrier_all(cb);
        let mut emitted_copy = false;
        for (key, depth_after) in todo {
            let Some(depth) = self.res.images.get(&key.0).map(|i| i.image) else { continue };
            let t = self.desc.twins.get_mut(&key).unwrap();
            t.used = None;
            if depth_after || !t.twin_newer {
                t.depth_newer |= depth_after;
                continue;
            }
            let Some(buf) = shared_buf else { continue };
            t.twin_newer = false;
            let (a, b): (Vec<_>, Vec<_>) = t.regions.iter().copied().unzip();
            unsafe {
                if emitted_copy {
                    // Sequential transfers share `twin_buf`: wait for prior buffer-to-image read before overwriting.
                    let reuse = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                    self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[reuse], &[], &[]);
                }
                self.vk.cmd_copy_image_to_buffer(cb, t.image, vk::ImageLayout::GENERAL, buf, &b);
                let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[m], &[], &[]);
                self.vk.cmd_copy_buffer_to_image(cb, buf, depth, vk::ImageLayout::GENERAL, &a);
                emitted_copy = true;
            }
        }
        self.barrier_all(cb);
        self.sync.need_barrier = true;
    }
}

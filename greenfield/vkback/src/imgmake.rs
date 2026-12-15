//! Making an image for a texture (`make_image`: a placed or object texture, its memory, its first
//! fill, and [`ImgPool`] pre-bound reuse) and the indexes `destroy_object` uses to let one go.
//! Moved out of `lib.rs` unchanged (AGENTS.md rule 4, image-create).

use crate::*;

/// Whether a linear title texture may bind in place over its `umem` chunk (`make_linear_in_place`).
///
/// INVARIANT (#312): Read-only (`!uav`) linear textures only bind in place when backed by
/// `DEVICE_LOCAL` VRAM; non-`DEVICE_LOCAL` (`GttCached`) read-only linear textures return `false`
/// so they take the `DEVICE_LOCAL` `OPTIMAL` arena copy + `TexWatch` dirty-refill path instead of
/// forcing shader texel fetches over PCIe and hard-pinning `GttCached` chunks. `uav == true`
/// stays in-place regardless of memory type (required by `texback.rs` so compute shaders write
/// directly into title memory for linear simulation maps).
#[inline]
pub(crate) fn linear_in_place_allowed(uav: bool, is_device_local: bool) -> bool {
    uav || is_device_local
}

impl VulkanBackend {
    pub(crate) fn make_image(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        self.make_image_with_init(desc, id, key, false)
    }

    /// Creates a `VkImage` and queues its setup transition and initial clear, keeping resources
    /// created in `UNORDERED_ACCESS` (`initial_uav == true` under `VKB_OPT_LAYOUT=3`) in
    /// `VK_IMAGE_LAYOUT_GENERAL` on setup ahead of their first UAV write/exit barrier (`#313`).
    pub(crate) fn make_image_with_init(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>, initial_uav: bool) -> Result<Img, String> {
        let img = self.make_image_with_init_inner(desc, id, key, initial_uav)?;
        if self.d.has_debug_labels()
            && let Some(name) = self.object_names.get(&id)
        {
            self.d.set_object_name(vk::Handle::as_raw(img.image), vk::ObjectType::IMAGE, name);
        }
        Ok(img)
    }

    fn make_image_with_init_inner(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>, initial_uav: bool) -> Result<Img, String> {
        // Past the VRAM line, a texture filled from title memory goes to GTT (`texture_place`, srclife.rs); taken here
        // so no other image takes it.
        let gtt_wanted = std::mem::take(&mut self.res.life.next_in_gtt);
        if let Some(k) = key.filter(|_| self.live) {
            let t0 = crate::tick::Tick::now();
            let made = self.make_linear_in_place(desc, k)?;
            self.pf("img:  linear in place (try)", t0);
            if let Some(img) = made {
                self.res.tex_in_place += 1; self.res.arena.made(img.image, self.sync.last_draw_serial);
                return Ok(img);
            }
        }
        let depth_cap = desc.flags & 2 != 0;
        let (fmt, bpp) = fmt::dxgi(desc.format, depth_cap).ok_or_else(|| format!("DXGI format {} unmapped", desc.format))?;
        let is_depth = fmt::is_depth(fmt);
        let (ty, extent, layers) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: desc.width as u32, height: 1, depth: 1 }, u32::from(desc.depth_or_array)),
            3 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: 1 }, u32::from(desc.depth_or_array)),
            4 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: u32::from(desc.depth_or_array) }, 1),
            _ => return Err("not a texture".into()),
        };
        let mut mips = desc.mip_levels();
        if desc.mips == 0 {
            // Counted: MipLevels 0 used to make one level here while the fill counted the chain.
            self.note("texture with MipLevels 0 (full chain)", || format!("{}x{} fmt {} -> {mips} levels", desc.width, desc.height, desc.format));
        }
        let (mut extent, mut base) = (extent, 0);
        // A placed texture read from a level other than 0 (or opted into low-VRAM mip drop / half-res shadows): only the levels from there on.
        if self.live && desc.flags & 7 == 0 && mips > 1 {
            let is_cube_or_array = ty == vk::ImageType::TYPE_2D && layers > 1;
            let opt_drop = effective_opt_mip_drop(
                crate::config_overlay::mip_drop(),
                crate::config_overlay::max_tex_dim(),
                crate::config_overlay::shadow_scale_pct(),
                is_depth,
                is_cube_or_array,
                desc.width,
                desc.height,
            );
            let first = match (key, self.res.held_from.get(&id)) {
                (Some(frame::texture::TexKey::Placed { .. }), Some(&f)) => Some(f.max(opt_drop)),
                (Some(frame::texture::TexKey::Placed { .. }), None) if opt_drop > 0 => Some(opt_drop),
                _ => None,
            };
            if let (Some(k), Some(first)) = (key, first) {
                base = self.res.tex.as_mut().and_then(|p| p(&k)).map_or(opt_drop, |(info, _)| info.base_level(first)).min(mips - 1);
                if base > 0 {
                    extent = vk::Extent3D { width: (extent.width >> base).max(1), height: (extent.height >> base).max(1), depth: 1 };
                    mips -= base;
                    self.res.base_images += 1;
                }
            }
        }
        let tp = crate::tick::Tick::now();
        let props = self.d.format_props(fmt).optimal_tiling_features;
        self.pf("img:   of which format properties (vkGetPhysicalDeviceFormatProperties)", tp);
        let extended = self.storage_needs_extended_usage(desc, fmt, props);
        self.census_target(desc, fmt, is_depth || props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));
        let in_umem = self.live
            && match key {
                Some(frame::texture::TexKey::Placed { address, .. }) if address != 0 => {
                    self.tm.as_ref().is_some_and(|t| !t.m.kinds_in(address as usize, 1).is_empty())
                }
                _ => false,
            };
        // INVARIANT (#224): Restrict `HOST_TRANSFER_EXT` to non-target, non-depth, non-umem
        // `OPTIMAL` textures so GPU-written targets keep pure `DEVICE_LOCAL` DCC and pooled
        // `umem` placed shapes keep unfragmented `ImgPool` keys.
        let host_transfer = (desc.flags & 7) == 0
            && !is_depth
            && !in_umem
            && self.d.format_host_image_transfer(fmt);
        let is_placed_no_obj = matches!(key, Some(frame::texture::TexKey::Placed { .. }));
        let opt_mode = crate::optlayout::mode();
        // INVARIANT (#313): Placed UAV+RT textures without an `ID3D12Resource` handle cannot be
        // named by `D3D12_TEXTURE_BARRIER` / `ResBarrier::Transition`, so clamp to mode `<= 1`
        // (keeping UAV-capable placed targets in `VK_IMAGE_LAYOUT_GENERAL`).
        let eff_opt_mode = if is_placed_no_obj && (desc.flags & 4) != 0 {
            opt_mode.min(1)
        } else {
            opt_mode
        };
        // INVARIANT (#313): Under VKB_OPT_LAYOUT=1|2|3, eligible color render targets narrow
        // MUTABLE_FORMAT (including B8G8R8A8/X8_TYPELESS via a 2-format sRGB/UNORM list) and rest
        // in SHADER_READ_ONLY_OPTIMAL; modes 2 and 3 also admit ALLOW_RT|ALLOW_UAV targets (mode 2
        // demotes them one-way on the first real UAV bind/clear, mode 3 keeps them and moves them per
        // D3D12 barrier; `optdemote.rs`, `optlayout.rs`).
        // VKB_OPT_LAYOUT=0 keeps 100% GENERAL behavior.
        let opt_layout = crate::optlayout::eligible_with_mode(eff_opt_mode, desc, is_depth, props);
        let (usage, flags, fmt_pair) = image_usage_and_flags(
            desc,
            fmt,
            is_depth,
            ty,
            extent.width,
            extent.height,
            layers,
            props,
            extended,
            host_transfer,
            eff_opt_mode,
        );
        // INVARIANT (#214): the shading-rate attachment usage of an `R8_UINT` UAV texture (`dev::vrs::image_eligible`),
        // here and in the pre-creation key below, so `VulkanBackend::vrs_attachment` can always make its view.
        let usage = usage | crate::dev::vrs::usage_for(desc, fmt, &self.d.vrs);
        let (async_buf, async_len) = self.d.async_families_buf();
        let async_fams = &async_buf[..async_len];
        let is_target = (desc.flags & 7) != 0;
        // INVARIANT (#194): Keep `is_target == false` (`streamed_block`, 64 MiB) strictly for
        // transient streamed placed textures (`TexKey::Placed`); persistent `TexKey::Object` and
        // non-keyed resources share the persistent `is_target == true` pool so they never pin
        // 64 MiB streamed-texture blocks against 0% reclamation.
        let is_persistent_pool =
            is_target || !matches!(key, Some(frame::texture::TexKey::Placed { .. }));
        let poolable = self.live && !is_persistent_pool && !is_depth;
        let samples = vk::SampleCountFlags::from_raw(desc.samples.max(1));
        let sharing_concurrent =
            image_sharing_concurrent(desc.flags, self.d.title_compute_active(), async_fams.len());
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect_of(fmt, true))
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        let mb_key = imgpool::MemBitsKey {
            image_type: ty,
            format: fmt,
            usage,
            flags,
            samples,
            sharing_concurrent,
        };
        let unbound_key = imgpool::UnboundImageKey {
            image_type: ty,
            format: fmt,
            extent: [extent.width, extent.height, extent.depth],
            mip_levels: mips,
            array_layers: layers,
            samples,
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            flags,
            sharing_concurrent,
        };
        let pool_key = |mem_ty: u32| unbound_key.with_mem_ty(mem_ty);
        if poolable && let Some(bits) = self.res.img_pool.cached_mem_bits(&mb_key) {
            let vram_ty = self.d.find_mem(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let gtt_ty = self.gtt_memory_type(bits);
            let mut hit = None;
            if gtt_wanted {
                if self.vram_has_safety_floor()
                    && let Some(vty) = vram_ty
                {
                    let vk = pool_key(vty);
                    hit = self.res.img_pool.take(&vk).map(|(img, piece)| (img, piece, vk));
                }
                if hit.is_none()
                    && self.res.img_pool.total_bytes() > self.res.img_pool.vram_bytes()
                    && let Some(gty) = gtt_ty
                {
                    let gk = pool_key(gty);
                    hit = self.res.img_pool.take(&gk).map(|(img, piece)| (img, piece, gk));
                }
            } else if let Some(vty) = vram_ty {
                let vk = pool_key(vty);
                hit = self.res.img_pool.take(&vk).map(|(img, piece)| (img, piece, vk));
            }
            if let Some((image, piece, hit_key)) = hit {
                let hit_mem_ty = hit_key.mem_ty;
                self.res.arena_of.insert(image, piece);
                if !self.device_local(hit_mem_ty) {
                    self.res.life.restore_gtt(image, piece.2);
                }
                // INVARIANT (#195): preserve O5 timeline gating without vkWaitSemaphores.
                self.res.arena.made(image, self.sync.last_draw_serial);
                self.res.texw.queue_img_barrier(image, range, false);
                let img = Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers, mips, depth: false, base, host_transfer, opt_layout: false };
                let t_up = crate::tick::Tick::now();
                if let Err(e) = self.upload(id, &img, key) {
                    unsafe { self.d.dev.destroy_image(image, None); }
                    self.res.arena_of.remove(&image);
                    self.res.arena.free(piece);
                    self.res.life.image_freed(image);
                    return Err(e);
                }
                self.pf("img:  upload (provider, fill prepare, record)", t_up);
                if !self.tex_filled(id) {
                    self.res.texw.queue_img_clear(image, range, false, false);
                }
                self.res.img_pool.track_live(image, hit_key);
                return Ok(img);
            }
        }
        let mut ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(fmt)
            .extent(extent)
            .mip_levels(mips)
            .array_layers(layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if sharing_concurrent {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(async_fams);
        }
        let fmt_list_arr = fmt_pair.unwrap_or([fmt, fmt]);
        let mut fmt_list_ci = vk::ImageFormatListCreateInfo::default().view_formats(&fmt_list_arr);
        if fmt_pair.is_some() {
            ci = ci.push_next(&mut fmt_list_ci);
        }
        unsafe {
            let t0 = crate::tick::Tick::now();
            let (image, req) = if poolable && let Some(pre) = self.res.img_pool.take_precreated(&unbound_key) {
                pre
            } else {
                if poolable {
                    self.res.img_pool.request_precreate(unbound_key, 4);
                }
                let tc = crate::tick::Tick::now();
                let image = self.d.dev.create_image(&ci, None).map_err(|e| format!("create_image {desc:?}: {e}"))?;
                self.pf("img:   of which vkCreateImage", tc);
                let tq = crate::tick::Tick::now();
                let req = self.d.dev.get_image_memory_requirements(image);
                self.pf("img:   of which vkGetImageMemoryRequirements", tq);
                (image, req)
            };
            let tq = crate::tick::Tick::now();
            // Live: from a block (one allocation per 256 MiB, not per image); its memory is null in
            // the Img and goes back to the arena with the image.
            if poolable {
                self.res.img_pool.record_mem_bits(mb_key, req.memory_type_bits);
            }
            let vram_ty = self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL);
            // INVARIANT (#195): Only mass-drain all pooled VRAM images when physical VRAM drops
            // below its safety floor (`!self.vram_has_safety_floor()`, `O7`); when physical VRAM
            // still has headroom and `!has_ready_fit` merely needs a new arena block for a large
            // texture, reclaim only completely emptyable pooled blocks so active pooled shapes stay
            // warm across streaming bursts.
            if poolable
                && vram_ty.is_some_and(|vty| !self.res.arena.has_ready_fit(vty, false, req, self.sync.done_serial))
                && self.res.img_pool.vram_bytes() > 0
            {
                if !self.vram_has_safety_floor() {
                    for (p_img, p_piece) in self.res.img_pool.drain_vram() {
                        self.d.dev.destroy_image(p_img, None);
                        self.res.arena.free(p_piece);
                    }
                    self.reclaim_arena_with_pool(self.sync.done_serial, true);
                } else {
                    self.reclaim_arena_with_pool(self.sync.done_serial, false);
                }
            }
            // INVARIANT (#108, #124, #194): Before spilling a streamed texture to GTT, reuse any
            // existing ready device-local arena hole (`has_ready_fit`, 0 new physical VRAM bytes)
            // when physical VRAM stays above its 512 MiB safety floor.
            let reuse_vram_hole = gtt_wanted
                && self.live
                && !is_persistent_pool
                && self.vram_has_safety_floor()
                && vram_ty.is_some_and(|vty| self.res.arena.has_ready_fit(vty, false, req, self.sync.done_serial));
            let gtt = (!reuse_vram_hole && gtt_wanted).then(|| self.gtt_memory_type(req.memory_type_bits)).flatten();
            let mem_ty = gtt.or(vram_ty);
            let sub = if self.live {
                mem_ty.and_then(|ty| self.arena_memory(image, ty, req, is_persistent_pool))
            } else {
                None
            };
            let mem = match sub {
                Some((m, off, piece)) => {
                    let tb = crate::tick::Tick::now();
                    self.d.dev.bind_image_memory(image, m, off).map_err(|e| e.to_string())?;
                    self.pf("img:    of which vkBindImageMemory", tb);
                    self.res.arena_of.insert(image, piece);
                    if gtt.is_some() {
                        self.res.life.in_gtt(image, req.size);
                    }
                    vk::DeviceMemory::null()
                }
                None => {
                    let mem = self.own_memory(req, image)?;
                    self.d.dev.bind_image_memory(image, mem, 0).map_err(|e| e.to_string())?;
                    mem
                }
            };
            self.pf("img:   of which arena/own memory + vkBindImageMemory", tq);
            self.pf("img:  vkCreateImage + memory (arena or own)", t0);
            let aspect = aspect_of(fmt, false);
            let clear_color = vk::ClearColorValue::default();
            let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
            // Live: the clear only for images no fill covers (a filled texture is all overwritten).
            let live = self.live;
            if opt_layout {
                self.res.opt_layout_images.insert(image);
                self.res.opt_layout_eligible += 1;
                // INVARIANT (#313): Phase 3 keeps every eligible non-placed-UAV image optimal for
                // its whole life, so record its creation geometry under its D3D12 resource id for
                // the stateless serial/worker barrier transitions (`optlayout::d3d_subresource_range`).
                if !is_placed_no_obj && id != 0 && eff_opt_mode == 3 {
                    self.res.opt_images.insert(id, crate::optlayout::OptImg { image, mips, layers });
                }
            }
            // INVARIANT (#313): Resources created with `InitialLayout/State == UNORDERED_ACCESS`
            // start in `VK_IMAGE_LAYOUT_GENERAL` on the setup stream ahead of their first UAV
            // write/exit barrier, while still keeping `opt_layout = true` and `res.opt_images`.
            let init_opt = opt_layout && !(initial_uav && eff_opt_mode == 3);
            if live || host_transfer {
                self.res.texw.queue_img_barrier(image, range, init_opt);
            } else {
                self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| {
                    if init_opt {
                        let to_dst = crate::optlayout::to_transfer_dst(image, true);
                        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst));
                        d.dev.cmd_pipeline_barrier2(cb, &dep);
                        d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear_color, &[range]);
                        let to_rest = crate::optlayout::from_transfer_dst(image);
                        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest));
                        d.dev.cmd_pipeline_barrier2(cb, &dep);
                    } else {
                        let b = img_init_barrier(image, range, false);
                        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
                        d.dev.cmd_pipeline_barrier2(cb, &dep);
                        if is_depth {
                            d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                        } else {
                            d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                        }
                    }
                })?;
            }
            let _ = aspect;
            let img = Img { image, mem, desc: *desc, fmt, bpp, layers, mips, depth: is_depth, base, host_transfer, opt_layout };
            let t0 = crate::tick::Tick::now();
            self.upload(id, &img, key)?;
            self.pf("img:  upload (provider, fill prepare, record)", t0);
            if live && !self.tex_filled(id) {
                self.res.texw.queue_img_clear(image, range, is_depth, init_opt);
            } else if !live && host_transfer && self.res.texw.cancel_img_barrier(image) {
                self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| {
                    let b = img_init_barrier(image, range, false);
                    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
                    d.dev.cmd_pipeline_barrier2(cb, &dep);
                    if is_depth {
                        d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                    } else {
                        d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                    }
                })?;
            }
            if poolable && let Some(chosen_ty) = mem_ty && sub.is_some() {
                self.res.img_pool.track_live(image, pool_key(chosen_ty));
            }
            Ok(img)
        }
    }

    /// Starts the background `"vkback-imgmake"` worker so demand-driven `ViewShape`, `ViewEntry`,
    /// and `make_image` requests pre-create unbound `VkImage` handles off `vkback-live` (#195).
    pub(crate) fn start_img_precreator(&mut self) {
        let (async_fams, async_len) = self.d.async_families_buf();
        self.res.img_pool
            .start_precreator(self.d.dev.clone(), async_fams, async_len);
    }

    /// Pre-queues unbound `VkImage` creation on `"vkback-imgmake"` whenever `ViewShape` or
    /// `ViewEntry` registers a new placed non-target texture shape ahead of `ExecuteCommandLists`
    /// (#195, #210).
    pub(crate) fn prewarm_placed_resource_words(&mut self, unordered: bool, r: &[u32; 14]) {
        if unordered || !self.live || (r[12] & 7) != 0 {
            return;
        }
        let mut b = [0u8; 56];
        for (i, w) in r.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let Some(desc) = ResourceDesc::parse(&b) else { return };
        if desc.is_buffer() || (desc.flags & 7) != 0 {
            return;
        }
        let Some((fmt, _)) = fmt::dxgi(desc.format, false) else { return };
        if fmt::is_depth(fmt) {
            return;
        }
        let (ty, extent, layers) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, [desc.width as u32, 1, 1], u32::from(desc.depth_or_array)),
            3 => (vk::ImageType::TYPE_2D, [desc.width as u32, desc.height, 1], u32::from(desc.depth_or_array)),
            4 => (vk::ImageType::TYPE_3D, [desc.width as u32, desc.height, u32::from(desc.depth_or_array)], 1),
            _ => return,
        };
        let mips = desc.mip_levels();
        let props = self.d.format_props(fmt).optimal_tiling_features;
        let extended = self.storage_needs_extended_usage(&desc, fmt, props);
        let (usage, flags, _) = image_usage_and_flags(
            &desc,
            fmt,
            false,
            ty,
            extent[0],
            extent[1],
            layers,
            props,
            extended,
            false,
            0,
        );
        let usage = usage | crate::dev::vrs::usage_for(&desc, fmt, &self.d.vrs);
        let (_, async_len) = self.d.async_families_buf();
        let key = imgpool::UnboundImageKey {
            image_type: ty,
            format: fmt,
            extent,
            mip_levels: mips,
            array_layers: layers,
            samples: vk::SampleCountFlags::from_raw(desc.samples.max(1)),
            tiling: vk::ImageTiling::OPTIMAL,
            usage,
            flags,
            sharing_concurrent: async_len > 1,
        };
        self.res.img_pool.request_precreate(key, 4);
        // Also pre-warm the <=128x128 packed tail-mip shape for fast camera-cut fallback (#210).
        if ty == vk::ImageType::TYPE_2D && layers == 1 && mips > 1 && (extent[0] > 128 || extent[1] > 128) {
            let mut base = 0u32;
            while base + 1 < mips && ((extent[0] >> base) > 128 || (extent[1] >> base) > 128) {
                base += 1;
            }
            if base > 0 {
                let mut tail_flags = flags;
                if (extent[0] >> base).max(1) != (extent[1] >> base).max(1) {
                    tail_flags &= !vk::ImageCreateFlags::CUBE_COMPATIBLE;
                }
                self.res.img_pool.request_precreate(
                    imgpool::UnboundImageKey {
                        extent: [(extent[0] >> base).max(1), (extent[1] >> base).max(1), 1],
                        mip_levels: mips - base,
                        flags: tail_flags,
                        ..key
                    },
                    4,
                );
            }
        }
    }

    /// Emits one batched `UNDEFINED -> resting_layout` `cmd_pipeline_barrier2` for all pending
    /// setup images, followed by any pending whole-image zero clears (transitioning `opt_layout`
    /// images through `TRANSFER_DST_OPTIMAL` and back to `SHADER_READ_ONLY_OPTIMAL`, `#313`).
    pub(crate) fn flush_pending_img_barriers(&mut self) -> Result<(), String> {
        let (pending, clears) = self.res.texw.take_pending_img_setup();
        if pending.is_empty() && clears.is_empty() {
            return Ok(());
        }
        let mut opt_clear_imgs: HashSet<vk::Image> = HashSet::new();
        for &(image, _, _, opt_layout) in &clears {
            if opt_layout {
                opt_clear_imgs.insert(image);
            }
        }
        let mut opt_in_pending: HashSet<vk::Image> = HashSet::new();
        let mut barriers: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::with_capacity(pending.len() + opt_clear_imgs.len());
        for (image, range, opt_layout) in pending {
            if opt_layout && opt_clear_imgs.contains(&image) {
                opt_in_pending.insert(image);
                barriers.push(crate::optlayout::to_transfer_dst(image, true));
            } else {
                barriers.push(img_init_barrier(image, range, opt_layout));
            }
        }
        for &(image, _, _, opt_layout) in &clears {
            if opt_layout && !opt_in_pending.contains(&image) {
                barriers.push(crate::optlayout::to_transfer_dst(image, false));
            }
        }
        let post_clears: Vec<vk::ImageMemoryBarrier2<'_>> = clears
            .iter()
            .filter(|&&(_, _, _, opt_layout)| opt_layout)
            .map(|&(image, _, _, _)| crate::optlayout::from_transfer_dst(image))
            .collect();
        let clear_color = vk::ClearColorValue::default();
        let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
        self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
            if !barriers.is_empty() {
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                d.dev.cmd_pipeline_barrier2(cb, &dep);
            }
            for (image, range, is_depth, opt_layout) in clears {
                if is_depth {
                    d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                } else {
                    d.dev.cmd_clear_color_image(
                        cb,
                        image,
                        crate::optlayout::transfer_dst_layout(opt_layout),
                        &clear_color,
                        &[range],
                    );
                }
            }
            if !post_clears.is_empty() {
                let dep = vk::DependencyInfo::default().image_memory_barriers(&post_clears);
                d.dev.cmd_pipeline_barrier2(cb, &dep);
            }
        })
    }

    /// Live: a linear console texture as a linear-tiling image bound over its own title memory
    /// (umem): no fill, no refresh, the title's writes are the image's, and shaders' writes through
    /// unordered views are the title's (one memory, as on the console: the ocean's linear maps the
    /// CPU reads for simulation, texback.rs). Only where the layouts agree: 2D, one mip and layer, not
    /// block compressed, not a render target or depth, the driver's row pitch equal to the console's
    /// (256-byte rows), the memory type and alignment fitting. `None`: made the usual way (filled).
    pub(crate) fn make_linear_in_place(&mut self, desc: &ResourceDesc, k: frame::texture::TexKey) -> Result<Option<Img>, String> {
        const TARGET: u32 = 1 | 2;
        const UNORDERED: u32 = 4;
        if desc.dimension != 3 || desc.flags & TARGET != 0 || desc.samples > 1 || desc.depth_or_array > 1 || desc.mip_levels() > 1 {
            return Ok(None);
        }
        let uav = desc.flags & UNORDERED != 0;
        let Some((fmt, bpp)) = fmt::dxgi(desc.format, false) else { return Ok(None) };
        if fmt::is_depth(fmt) || fmt::is_bc(fmt) {
            return Ok(None);
        }
        let Some(info) = self.res.tex.as_mut().and_then(|p| p(&k)).map(|(i, _)| i) else { return Ok(None) };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return Ok(None) };
        if info.tiling != frame::texture::Tiling::Linear || info.mips != 1 || info.layers != 1 {
            return Ok(None);
        }
        let (w, h) = (desc.width as u32, desc.height.max(1));
        let pitch = (u64::from(w) * u64::from(bpp)).next_multiple_of(256);
        if tiled_bytes < pitch * u64::from(h) {
            return Ok(None);
        }
        let Some((mem, off, remaining, ty)) = self.tm.as_ref().and_then(|t| t.m.memory_of(address as usize)) else { return Ok(None) };
        // INVARIANT (#312): Do not bind read-only (`!uav`) linear textures in place over host
        // `GttCached` chunks (avoids PCIe texel fetches and hard `DirectBufferPins`); let them
        // take the `DEVICE_LOCAL` `OPTIMAL` arena copy + `TexWatch` path. Keep `uav == true`
        // in-place so linear simulation UAVs write directly into title memory (`texback.rs`).
        if !linear_in_place_allowed(uav, self.device_local(ty)) {
            return Ok(None);
        }
        let feats = self.d.format_props(fmt).linear_tiling_features;
        if !feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) || (uav && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            return Ok(None);
        }
        // Unordered views store to it; ClearUnorderedAccessView clears it as a transfer.
        let usage = if uav { vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST } else { vk::ImageUsageFlags::empty() };
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | usage)
            .initial_layout(vk::ImageLayout::PREINITIALIZED);
        unsafe {
            let Ok(image) = self.d.dev.create_image(&ci, None) else { return Ok(None) };
            let layout = self.d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 });
            let req = self.d.dev.get_image_memory_requirements(image);
            let fits = layout.offset == 0 && layout.row_pitch == pitch && req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= remaining;
            if !fits {
                self.note("linear texture not in place (layout or memory does not fit)", || format!("{w}x{h} fmt {} pitch {pitch} driver {} off {off:#x} align {:#x} size {}/{remaining}", desc.format, layout.row_pitch, req.alignment, req.size));
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            if self.d.dev.bind_image_memory(image, mem, off).is_err() {
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            // PREINITIALIZED -> GENERAL keeps the contents (the title's).
            self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::PREINITIALIZED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            })?;
            self.count_tiling(&info);
            // INVARIANT (#194): Linear-in-place textures bind raw `umem` `VkDeviceMemory` directly
            // without sparse `Window` indirection; keep hard-pinned until `retire()`/`Drop` destroys `image`.
            self.res.pins.pin_linear_image(image, address, req.size);
            // The memory is umem's: never freed with the image (a null memory frees nothing).
            Ok(Some(Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers: 1, mips: 1, depth: false, base: 0, host_transfer: false, opt_layout: false }))
        }
    }

    /// `targets_at[address] = id`, with the ids' counts (`target_ids`) kept.
    pub(crate) fn target_at(&mut self, address: u64, id: u64) {
        // INVARIANT (#312): a page a render/UAV target sits on is GPU-written; evict any mirror
        // bound over it and never mirror it again.
        if address != 0 {
            let page = address & !(crate::texwatch::PAGE - 1);
            self.shadow_gpu_written(page, crate::texwatch::PAGE);
        }
        *self.res.target_ids.entry(id).or_insert(0) += 1;
        if let Some(old) = self.res.targets_at.insert(address, id)
            && let Some(n) = self.res.target_ids.get_mut(&old) {
                *n -= 1;
                if *n == 0 {
                    self.res.target_ids.remove(&old);
                }
            }
        self.bump_tex_epoch();
    }

    /// Relocates up to 64 surviving streamed placed textures (<= 24 MiB per pass) out of the
    /// sparsest `<50%`-occupied VRAM streamed-texture arena block into denser ready VRAM blocks
    /// via GPU `vkCmdCopyImage`, timeline-gated by `arena.made` + `hold_new_keep_prev` with zero
    /// `wait_fresh` stalls (`#194`).
    pub(crate) fn compact_sparse_arena_block(&mut self, completed: u64) {
        if !self.live {
            return;
        }
        let (_, v_free) = self.res.arena.usage_where(|ty| self.device_local(ty));
        if v_free <= (300 << 20) {
            return;
        }
        let mem_types = &self.d.mem.memory_types[..self.d.mem.memory_type_count as usize];
        let is_vram = |ty: u32| {
            mem_types
                .get(ty as usize)
                .is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        };
        let Some(src_blk) = self.res.arena.sparsest_streamed_vram_block(
            completed,
            is_vram,
            |blk| self.res.img_pool.pooled_bytes_in(blk),
        ) else {
            return;
        };
        for (p_img, p_piece) in self.res.img_pool.drain_block(src_blk) {
            unsafe {
                self.d.dev.destroy_image(p_img, None);
            }
            self.res.arena.free(p_piece);
        }
        let mut victims: Vec<(u64, Img)> = Vec::with_capacity(128);
        let mut planned_bytes = 0u64;
        for (&id, &img) in &self.res.images {
            if victims.len() >= 128 || planned_bytes >= (48 << 20) {
                break;
            }
            let Some(&piece) = self.res.arena_of.get(&img.image) else {
                continue;
            };
            if piece.0 != src_blk
                || img.mem != vk::DeviceMemory::null()
                || img.depth
                || (img.desc.flags & 7) != 0
                || self.res.arena.is_fresh(img.image)
                || self.texback.has_job(id)
                || self.res.texw.dirty.contains(&id)
            {
                continue;
            }
            let slots_ok = self.res.img_slots.get(&id).is_none_or(|slots| {
                slots
                    .iter()
                    .all(|&s| self.res.slot_img.get(s as usize) != Some(&id) || self.slot_addr_of(s).is_some())
            });
            if slots_ok {
                victims.push((id, img));
                planned_bytes += piece.2;
            }
        }
        if victims.is_empty() {
            return;
        }
        let (async_buf, async_len) = self.d.async_families_buf();
        let async_fams = &async_buf[..async_len];
        let mut moved = 0usize;
        for (id, old_img) in victims {
            let Some(pool_key) = self.res.img_pool.take_live_key(old_img.image) else {
                continue;
            };
            let unbound = pool_key.unbound();
            let mut ci = vk::ImageCreateInfo::default()
                .flags(unbound.flags)
                .image_type(unbound.image_type)
                .format(unbound.format)
                .extent(vk::Extent3D {
                    width: unbound.extent[0],
                    height: unbound.extent[1],
                    depth: unbound.extent[2],
                })
                .mip_levels(unbound.mip_levels)
                .array_layers(unbound.array_layers)
                .samples(unbound.samples)
                .tiling(unbound.tiling)
                .usage(unbound.usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if unbound.sharing_concurrent && async_fams.len() > 1 {
                ci = ci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(async_fams);
            }
            let (new_image, req) = if let Some(pre) = self.res.img_pool.take_precreated(&unbound) {
                pre
            } else {
                let Ok(im) = (unsafe { self.d.dev.create_image(&ci, None) }) else {
                    self.res.img_pool.track_live(old_img.image, pool_key);
                    break;
                };
                let r = unsafe { self.d.dev.get_image_memory_requirements(im) };
                (im, r)
            };
            let Some((dst_mem, dst_off, dst_piece)) = self.res.arena.alloc_existing_excluding(
                pool_key.mem_ty,
                false,
                req,
                completed,
                src_blk,
            ) else {
                self.res.img_pool.track_live(old_img.image, pool_key);
                unsafe {
                    self.d.dev.destroy_image(new_image, None);
                }
                break;
            };
            if unsafe { self.d.dev.bind_image_memory(new_image, dst_mem, dst_off) }.is_err() {
                self.res.img_pool.track_live(old_img.image, pool_key);
                self.res.arena.free(dst_piece);
                unsafe {
                    self.d.dev.destroy_image(new_image, None);
                }
                break;
            }
            let aspect = aspect_of(old_img.fmt, false);
            let sub_range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS);
            let mut regions = Vec::with_capacity(unbound.mip_levels as usize);
            for mip in 0..unbound.mip_levels {
                let sub = vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(0)
                    .layer_count(unbound.array_layers);
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(sub)
                        .dst_subresource(sub)
                        .extent(vk::Extent3D {
                            width: (unbound.extent[0] >> mip).max(1),
                            height: (unbound.extent[1] >> mip).max(1),
                            depth: (unbound.extent[2] >> mip).max(1),
                        }),
                );
            }
            let old_handle = old_img.image;
            let copy_ok = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
                let pre = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(old_handle)
                        .subresource_range(sub_range),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(new_image)
                        .subresource_range(sub_range),
                ];
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&pre));
                d.dev.cmd_copy_image(
                    cb,
                    old_handle,
                    vk::ImageLayout::GENERAL,
                    new_image,
                    vk::ImageLayout::GENERAL,
                    &regions,
                );
                let post = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::TRANSFER_READ
                            | vk::AccessFlags2::TRANSFER_WRITE,
                    )
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(new_image)
                    .subresource_range(sub_range)];
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&post));
            });
            if copy_ok.is_err() {
                self.res.img_pool.track_live(old_img.image, pool_key);
                self.res.arena.free(dst_piece);
                unsafe {
                    self.d.dev.destroy_image(new_image, None);
                }
                break;
            }
            self.res.arena_of.insert(new_image, dst_piece);
            self.res.arena.made(new_image, self.sync.serial + 1);
            self.res.img_pool.track_live(new_image, pool_key);
            let mut new_img = old_img;
            new_img.image = new_image;
            self.res.images.insert(id, new_img);
            if let Some(slots) = self.res.img_slots.get(&id).cloned() {
                for s in slots {
                    if self.res.slot_img.get(s as usize) == Some(&id)
                        && let Some(at) = self.slot_addr_of(s)
                    {
                        self.desc.uncache.push(at);
                        self.desc.retry_slots.push(at);
                    }
                }
            }
            let old_views = self.take_views(old_img.image);
            self.retire_image(old_img, old_views, "streamed texture compacted out of sparse arena block (#194)");
            moved += 1;
        }
        if moved > 0 {
            self.bump_tex_epoch();
        }
    }
}

/// Derives D3D12-accurate `VkImageUsageFlags`, `VkImageCreateFlags`, and optional
/// `_UNORM <-> _SRGB` `VkImageFormatListCreateInfo` pair (#196, #313).
///
/// INVARIANT (#196): Gate `VK_IMAGE_USAGE_STORAGE_BIT` on `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`
/// (`desc.flags & 4 != 0`) and `VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT` on
/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET` (`desc.flags & 1 != 0`), omit `MUTABLE_FORMAT` on
/// depth targets (`is_depth`) and single-format non-typeless non-UAV color render targets, and supply
/// a 2-format `[fmt, twin]` format list on `_UNORM`/`_SRGB` non-typeless non-UAV color render targets
/// so Mesa RADV does not disable DCC (`radv_disable_dcc_stores` / unrestricted mutable format).
///
/// INVARIANT (#313): `STORAGE` stays enabled for every `ALLOW_UNORDERED_ACCESS` image whose format
/// (or `EXTENDED_USAGE` linear twin) supports it, so Phase 2's one-way demotion to
/// `VK_IMAGE_LAYOUT_GENERAL` can create the storage view without recreating the `VkImage`. Under
/// `opt_mode == 2`, `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets take the same narrowing:
/// a single-format RT (no `_UNORM`/`_SRGB` twin, e.g. `R16G16B16A16_SFLOAT`, `B10G11R11_UFLOAT`,
/// `A2B10G10R10_UNORM`, `R8G8_UNORM`, `R32_UINT`) omits `MUTABLE_FORMAT` entirely (DCC-safe even
/// with `STORAGE` usage), and a twin-bearing RT keeps the 2-format list. Other images keep
/// unrestricted `MUTABLE_FORMAT`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn image_usage_and_flags(
    desc: &ResourceDesc,
    fmt: vk::Format,
    is_depth: bool,
    ty: vk::ImageType,
    width: u32,
    height: u32,
    layers: u32,
    props: vk::FormatFeatureFlags,
    extended: bool,
    host_transfer: bool,
    opt_mode: u8,
) -> (vk::ImageUsageFlags, vk::ImageCreateFlags, Option<[vk::Format; 2]>) {
    let mut usage = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST;
    let allow_rt = (desc.flags & 1) != 0;
    let allow_uav = (desc.flags & 4) != 0;
    // INVARIANT (#224): Never set `HOST_TRANSFER_EXT` on GPU-written targets or depth images.
    if host_transfer && (desc.flags & 7) == 0 && !is_depth {
        usage |= vk::ImageUsageFlags::HOST_TRANSFER_EXT;
    }
    // INVARIANT (#313): keep STORAGE for every UAV-capable image the format can store to (directly
    // or through `EXTENDED_USAGE`), so a Phase 2 demotion never has to recreate the image.
    if allow_uav && (props.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) || extended) {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    if is_depth {
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    } else if allow_rt && props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    let mut fmt_pair = None;
    // INVARIANT (#313): Under VKB_OPT_LAYOUT=1|2|3, also narrow B8G8R8A8_TYPELESS (90) and
    // B8G8R8X8_TYPELESS (92) color render targets to their exact 2-format [UNORM, SRGB]
    // VkImageFormatListCreateInfo pair so RADV keeps DCC enabled. Modes 2 and 3 extend the same
    // narrowing to ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS targets.
    let narrow_mutable = allow_rt
        && (desc.flags & 0x20) == 0
        && !crate::texback::wanted(desc)
        && (opt_mode >= 2 || !allow_uav)
        && (!fmt::is_typeless_dxgi(desc.format)
            || (opt_mode > 0 && crate::optlayout::is_srgb_pair_typeless_dxgi(desc.format)));
    let mut flags = if is_depth {
        vk::ImageCreateFlags::empty()
    } else if narrow_mutable {
        if let Some(twin) = fmt::linear_of(fmt).or_else(|| fmt::srgb_of(fmt)) {
            fmt_pair = Some([fmt, twin]);
            vk::ImageCreateFlags::MUTABLE_FORMAT
        } else {
            vk::ImageCreateFlags::empty()
        }
    } else {
        vk::ImageCreateFlags::MUTABLE_FORMAT
    };
    if extended {
        flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if ty == vk::ImageType::TYPE_2D && layers.is_multiple_of(6) && width == height {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if ty == vk::ImageType::TYPE_3D {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    (usage, flags, fmt_pair)
}

fn img_init_barrier(image: vk::Image, range: vk::ImageSubresourceRange, opt_layout: bool) -> vk::ImageMemoryBarrier2<'static> {
    crate::optlayout::init_barrier(image, range, opt_layout)
}

#[inline]
fn effective_opt_mip_drop(
    base_drop: u32,
    max_tex_dim: u32,
    shadow_scale_pct: u8,
    is_depth: bool,
    is_cube_or_array: bool,
    width: u64,
    height: u32,
) -> u32 {
    let dim_drop = if max_tex_dim > 0 {
        let mut d = width.max(u64::from(height));
        let mut drops = 0u32;
        while d > u64::from(max_tex_dim) {
            d >>= 1;
            drops += 1;
        }
        drops
    } else {
        0
    };
    let mut drop = base_drop.max(dim_drop);
    if is_depth || (is_cube_or_array && width >= 512 && width == u64::from(height)) {
        if shadow_scale_pct <= 25 {
            drop = drop.saturating_add(2);
        } else if shadow_scale_pct < 100 {
            drop = drop.saturating_add(1);
        }
    }
    drop
}

/// Returns `true` when an image should be created `VK_SHARING_MODE_CONCURRENT` across the
/// graphics and compute queue families (`#264`, `O16`).
///
/// INVARIANT (#264, O16): Color render targets (`desc_flags & 1 != 0`) and depth-stencil targets
/// (`desc_flags & 2 != 0`) ALWAYS stay `VK_SHARING_MODE_EXCLUSIVE` to preserve Mesa RADV DCC and
/// HTILE compression. Streamed non-target textures (`desc_flags & 7 == 0`) share `CONCURRENT`
/// whenever a distinct compute family exists, and pure UAV storage images (`desc_flags & 4 != 0`
/// with `(desc_flags & 3) == 0`, which carry no DCC/HTILE) also share `CONCURRENT` when
/// `VKB_COMPUTE_QUEUE=1` (`title_compute_active == true`).
#[inline]
pub(crate) fn image_sharing_concurrent(
    desc_flags: u32,
    title_compute_active: bool,
    async_fam_count: usize,
) -> bool {
    if async_fam_count <= 1 {
        return false;
    }
    let is_target = (desc_flags & 7) != 0;
    let is_rt_or_ds = (desc_flags & 3) != 0;
    !is_target || (!is_rt_or_ds && title_compute_active)
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_and_quarter_shadow_scale_bump_depth_and_large_cube_probes() {
        assert_eq!(super::effective_opt_mip_drop(0, 0, 100, true, false, 2048, 2048), 0);
        assert_eq!(super::effective_opt_mip_drop(0, 0, 50, true, false, 2048, 2048), 1);
        assert_eq!(super::effective_opt_mip_drop(0, 0, 25, true, false, 2048, 2048), 2);
        assert_eq!(super::effective_opt_mip_drop(1, 0, 50, false, true, 1024, 1024), 2);
        assert_eq!(super::effective_opt_mip_drop(1, 0, 25, false, true, 1024, 1024), 3);
        assert_eq!(super::effective_opt_mip_drop(0, 0, 50, false, false, 2048, 2048), 0);
    }

    #[test]
    fn max_tex_dim_caps_large_textures_without_blurring_small_ui() {
        assert_eq!(super::effective_opt_mip_drop(0, 512, 100, false, false, 4096, 4096), 3);
        assert_eq!(super::effective_opt_mip_drop(0, 512, 100, false, false, 2048, 1024), 2);
        assert_eq!(super::effective_opt_mip_drop(0, 512, 100, false, false, 512, 512), 0);
        assert_eq!(super::effective_opt_mip_drop(0, 512, 100, false, false, 256, 256), 0);
        assert_eq!(super::effective_opt_mip_drop(1, 512, 100, false, false, 4096, 4096), 3);
    }

    #[test]
    fn image_usage_and_flags_gates_storage_rt_and_dcc_format_list() {
        use ash::vk;
        use frame::d3d::ResourceDesc;
        let all_feats = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let mk_desc = |format: u32, flags: u32| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        };
        let call = |desc: &ResourceDesc, fmt: vk::Format, is_depth: bool, host_transfer: bool, opt_mode: u8| {
            super::image_usage_and_flags(desc, fmt, is_depth, vk::ImageType::TYPE_2D, 1920, 1080, 1, all_feats, false, host_transfer, opt_mode)
        };

        // Streamed texture (flags == 0): neither STORAGE nor COLOR_ATTACHMENT.
        let (u_tex, f_tex, p_tex) = call(&mk_desc(28, 0), vk::Format::R8G8B8A8_UNORM, false, true, 0);
        assert!(u_tex.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT));
        assert!(!u_tex.contains(vk::ImageUsageFlags::STORAGE));
        assert!(!u_tex.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(f_tex.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(p_tex.is_none());

        // Typed HDR color RT without UAV (format 10 = R16G16B16A16_FLOAT, flags == 1): COLOR_ATTACHMENT only,
        // no MUTABLE_FORMAT (no `_UNORM`/`_SRGB` twin).
        let (u_hdr, f_hdr, p_hdr) = call(&mk_desc(10, 1), vk::Format::R16G16B16A16_SFLOAT, false, true, 0);
        assert!(!u_hdr.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT));
        assert!(u_hdr.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!u_hdr.contains(vk::ImageUsageFlags::STORAGE));
        assert!(!f_hdr.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(p_hdr.is_none());

        // Typed UNORM color RT without UAV (format 28 = R8G8B8A8_UNORM, flags == 1): 2-format DCC list.
        let (u_rt8, f_rt8, p_rt8) = call(&mk_desc(28, 1), vk::Format::R8G8B8A8_UNORM, false, false, 0);
        assert!(u_rt8.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!u_rt8.contains(vk::ImageUsageFlags::STORAGE));
        assert!(f_rt8.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert_eq!(p_rt8, Some([vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]));

        // Typeless B8G8R8A8_TYPELESS (90) non-UAV color RT: unconstrained at mode 0,
        // 2-format [B8G8R8A8_UNORM, B8G8R8A8_SRGB] format list at mode 1 (#313).
        let (_, f_bgra_off, p_bgra_off) = call(&mk_desc(90, 1), vk::Format::B8G8R8A8_UNORM, false, false, 0);
        assert!(f_bgra_off.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(p_bgra_off.is_none());
        let (_, f_bgra_on, p_bgra_on) = call(&mk_desc(90, 1), vk::Format::B8G8R8A8_UNORM, false, false, 1);
        assert!(f_bgra_on.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert_eq!(p_bgra_on, Some([vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB]));

        // Depth target (flags == 2): DEPTH_STENCIL_ATTACHMENT, no MUTABLE_FORMAT.
        let (u_ds, f_ds, p_ds) = call(&mk_desc(55, 2), vk::Format::D16_UNORM, true, true, 0);
        assert!(!u_ds.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT));
        assert!(u_ds.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert!(!f_ds.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(p_ds.is_none());
    }

    /// Phase 2 (#313): `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets still keep `STORAGE`
    /// (demotion must not need a new `VkImage`) and narrow the format list exactly like Phase 1 RTs:
    /// a single-format RT omits `MUTABLE_FORMAT`, an sRGB/UNORM pair keeps the 2-format list.
    #[test]
    fn phase2_uav_render_targets_keep_storage_and_narrow_format_list() {
        use ash::vk;
        use frame::d3d::ResourceDesc;
        let all_feats = vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let mk_desc = |format: u32, flags: u32| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        };
        let call = |desc: &ResourceDesc, fmt: vk::Format, opt_mode: u8| {
            super::image_usage_and_flags(desc, fmt, false, vk::ImageType::TYPE_2D, 1920, 1080, 1, all_feats, false, false, opt_mode)
        };
        // Single-format RT + UAV: STORAGE stays, MUTABLE_FORMAT is dropped (DCC-safe with STORAGE).
        for (fmt, f) in [
            (10u32, vk::Format::R16G16B16A16_SFLOAT),
            (26, vk::Format::B10G11R11_UFLOAT_PACK32),
            (24, vk::Format::A2B10G10R10_UNORM_PACK32),
            (49, vk::Format::R8G8_UNORM),
            (42, vk::Format::R32_UINT),
        ] {
            let (u, flags, pair) = call(&mk_desc(fmt, 1 | 4), f, 2);
            assert!(u.contains(vk::ImageUsageFlags::STORAGE), "format {fmt}: demotion keeps STORAGE");
            assert!(u.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
            assert!(!flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT), "format {fmt}: single-format RT is not mutable");
            assert!(pair.is_none(), "format {fmt}: no format list");
        }
        // sRGB/UNORM twin RT + UAV: 2-format list + MUTABLE_FORMAT at mode 2.
        let (u, flags, pair) = call(&mk_desc(28, 1 | 4), vk::Format::R8G8B8A8_UNORM, 2);
        assert!(u.contains(vk::ImageUsageFlags::STORAGE));
        assert!(flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert_eq!(pair, Some([vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB]));
        // Mode 1 keeps Phase 1 behavior for UAV targets: unrestricted MUTABLE_FORMAT, no format list.
        let (_, flags1, pair1) = call(&mk_desc(10, 1 | 4), vk::Format::R16G16B16A16_SFLOAT, 1);
        assert!(flags1.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(pair1.is_none());
        // Mode 0 is byte-identical to `main` for the same UAV target.
        let (_, flags0, pair0) = call(&mk_desc(28, 1 | 4), vk::Format::R8G8B8A8_UNORM, 0);
        assert!(flags0.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(pair0.is_none());
        // Simultaneous-access and texback simulation maps stay unrestricted MUTABLE_FORMAT even at mode 3.
        let (_, flags_sim, pair_sim) = call(&mk_desc(10, 1 | 4 | 0x20), vk::Format::R16G16B16A16_SFLOAT, 3);
        assert!(flags_sim.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(pair_sim.is_none());
        let mut texback_desc = mk_desc(10, 1 | 4);
        texback_desc.width = 256;
        texback_desc.height = 256;
        let (_, flags_tb, pair_tb) = call(&texback_desc, vk::Format::R16G16B16A16_SFLOAT, 3);
        assert!(flags_tb.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        assert!(pair_tb.is_none());
    }

    #[test]
    fn linear_in_place_gates_readonly_on_device_local_and_keeps_uav() {
        // Read-only (`!uav`) linear textures require `DEVICE_LOCAL` VRAM (#312).
        assert!(!super::linear_in_place_allowed(false, false));
        assert!(super::linear_in_place_allowed(false, true));
        // UAV (`uav == true`) linear textures stay in-place regardless of memory type (`texback.rs`).
        assert!(super::linear_in_place_allowed(true, false));
        assert!(super::linear_in_place_allowed(true, true));
    }

    #[test]
    fn image_sharing_concurrent_preserves_o16_exclusive_rt_ds_264() {
        // Single queue family: never CONCURRENT.
        assert!(!super::image_sharing_concurrent(0, true, 1));
        assert!(!super::image_sharing_concurrent(4, true, 1));
        // Streamed non-target textures: CONCURRENT whenever 2 families exist.
        assert!(super::image_sharing_concurrent(0, false, 2));
        assert!(super::image_sharing_concurrent(0, true, 2));
        // Pure UAV storage textures (flags == 4, no RT/DS): CONCURRENT only when VKB_COMPUTE_QUEUE=1.
        assert!(!super::image_sharing_concurrent(4, false, 2));
        assert!(super::image_sharing_concurrent(4, true, 2));
        // Color RT (1), Depth (2), RT+UAV (5), Depth+UAV (6): ALWAYS EXCLUSIVE (O16 DCC/HTILE).
        for flags in [1u32, 2, 3, 5, 6, 7] {
            assert!(!super::image_sharing_concurrent(flags, false, 2), "flags={flags}");
            assert!(!super::image_sharing_concurrent(flags, true, 2), "flags={flags}");
        }
    }
}

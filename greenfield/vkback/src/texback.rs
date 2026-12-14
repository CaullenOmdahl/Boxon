//! Textures shaders write that the title's own CPU code then reads (the D3D12 path's
//! `boxon-gpu-vk` texback.rs, 895c0b8f). On the console the CPU and the GPU share one
//! memory: what a compute pass stores into a texture is in title memory, in the console's tiling,
//! for the CPU to read. Here a texture is an image of ours (vkback's arena, DEVICE_LOCAL, RADV's
//! optimal tiling), so its title memory keeps what it held before. Simulation passes write
//! a 256x256 R32_FLOAT height map and an R32G32_FLOAT displacement map that CPU
//! code samples for heightfield physics (run rw1, `BOXON_READ_WATCH=1`: about 30 title code
//! addresses read those kinds). Without them the simulation reads stale zero heights.
//!
//! Mechanism: a list in which an op reads a slot holding an unordered view of a texture of the
//! kinds below (`texback_read`, from the per-op slot reads: the D3D12 path's `readable` ->
//! `texture_written`, draw.rs, for `View::Unordered`) re-tiles that texture into its title memory
//! before it closes (`textures_back`, called from `end_list` right after `twins_to_depth`, as the
//! D3D12 path's `HostList::close` calls `textures_back` after `twins_to_depth`): the image is
//! copied into a linear buffer of ours, then the detile pass runs backwards (shaders/detile.comp
//! with each run's tiled and linear offsets swapped) from that buffer into the title's umem memory.
//! The bytes are in title memory once the list has run, before the fences behind it move: no CPU
//! landing, no host copy (unlike the D3D12 path, whose title memory is ordinary memory: there the
//! texels go to a readback buffer and are tiled by `boxon_formats::Layout::tile` on the CPU).
//! Bytes of the allocation no run covers (padding) are left alone, where boxon-gpu-vk rewrites them
//! with what it read just before.
//!
//! Linear maps need no pass: the console keeps the 64x64 f16, 128x128 f36 and the 256x256
//! f41 maps linear (run b2), and a linear texture with unordered access is bound in place over its
//! title memory (`make_linear_in_place`), so shaders write the title's bytes as on the console.
//! Only textures that are copies (own or arena memory: swizzled, or linear where the layouts do
//! not fit) are re-tiled here (`texback_slot`).
//!
//! Guards carried over from boxon-gpu-vk: kinds by (width, height, DXGI format) of 2D single-sample
//! textures; one plane only (`title_texture`: depth/stencil formats have none here, those go
//! through twins); a texture whose allocation changed (released/replaced/remapped tickets) is not
//! written: here the job is rebuilt when the image or its GPU range changes and dropped with the
//! image (`texback_gone` from `destroy_object`). Left out: the read-back buffer pool and
//! `Layout::tile` (no CPU step). Different: kinds are a constant, not `BOXON_TEXTURE_BACK` (no
//! toggle: the mechanism is what the console does; rule 2).
//!
//! shortcut (as the D3D12 path's): by kind, not by texture, so textures of these kinds the title
//! never reads are written back too (~1 MB per such list), and a slot read counts as a write
//! (the twins' rule). What would prove the kinds complete: boxon-gpu-vk's `BOXON_READ_WATCH` on a
//! longer run than rw1.

use crate::*;

/// INVARIANT (#32, #201): Heightfield/simulation UAV writeback kinds (`256x256f41`, `256x256f16`,
/// `256x256f2`, `256x256f10`, `64x64f16`, `128x128f36`) remain unconditional — never gate CPU-read
/// water/physics readbacks behind opt-in toggles, and keep Series S vs Series X XOR tiling matching
/// the active console profile.
/// The kinds written back: (width, height, DXGI format). The D3D12 path's default
/// (`"256x256f41,256x256f16,64x64f16,128x128f36"`, texback.rs `kinds`) plus the 256x256
/// `R32G32B32A32_FLOAT` (`2`) and `R16G16B16A16_FLOAT` (`10`) shallow-water simulation UAVs.
const KINDS: [(u64, u32, u32); 6] = [
    (256, 256, 41),
    (256, 256, 16),
    (256, 256, 2),
    (256, 256, 10),
    (64, 64, 16),
    (128, 128, 36),
];

/// One texture's write-back, built on its first use and kept with the image.
struct Job {
    image: vk::Image,
    /// The title range's GPU address and length the job writes (rebuilt when it moves).
    dst: (u64, u64),
    /// Title virtual range `(address, tiled_bytes)` pinned in `DirectBufferPins`.
    title_range: (u64, u64),
    /// Linear copy of the image and the swapped runs (both `DEVICE_LOCAL` VRAM; `runs` is
    /// uploaded once via `record_setup` + staging buffer, #312).
    lin: Buf,
    runs: Buf,
    count: u32,
    regions: Vec<vk::BufferImageCopy>,
}

#[derive(Default)]
pub(crate) struct TexBack {
    /// Slots holding an unordered view of a texture of the kinds: slot index -> image id.
    slots: fx::FxMap<u32, u64>,
    /// Textures the list being recorded wrote (in first-use order).
    written: Vec<u64>,
    jobs: HashMap<u64, Job>,
    /// Write-backs recorded, and their texel bytes.
    pub(crate) made: (u64, u64),
}

impl TexBack {
    #[inline]
    pub(crate) fn has_job(&self, id: u64) -> bool {
        self.jobs.contains_key(&id)
    }
}

/// Title-memory destination `(address, tiled_bytes)` for a shader-written texture read back to the CPU.
///
/// `TextureInfo::build` sets `source = Source::None(...)` on GPU-written XOR textures so initial upload
/// does not stage uninitialized title bytes into host-rendered targets, while still keeping `address`
/// and `tiled_bytes`. Writeback uses that address directly so XOR-swizzled ocean maps are updated.
pub(crate) fn texback_destination(info: &frame::texture::TextureInfo) -> Option<(u64, u64)> {
    match info.source {
        frame::texture::Source::TitleMemory { address, tiled_bytes } if address != 0 => Some((address, tiled_bytes)),
        _ => info.address.filter(|&a| a != 0).zip(info.tiled_bytes),
    }
}

/// Whether `(w, h, fmt)` is a known CPU-readback heightfield, ocean map, or photo-gallery
/// texture dimension/format that must be written back to title memory after shader stores.
pub(crate) fn is_texback_kind(w: u64, h: u32, fmt: u32) -> bool {
    if KINDS.contains(&(w, h, fmt)) {
        return true;
    }
    let photo_fmt = matches!(fmt, 28 | 29 | 87 | 91);
    let photo_size = matches!(
        (w, h),
        (1920, 1080) | (1280, 720) | (960, 540) | (640, 360) | (512, 512) | (512, 288) | (384, 216) | (256, 256)
    );
    photo_fmt && photo_size
}

/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`.
const ALLOW_RENDER_TARGET: u32 = 1;

/// Whether a texture of description `d` is of a kind written back.
///
/// INVARIANT (#32, #201): `KINDS` (heightfield/simulation maps) remain unconditional even
/// when `ALLOW_RENDER_TARGET` is set.
/// INVARIANT (#312): Photo-gallery `RGBA8`/`BGRA8` sizes exclude `ALLOW_RENDER_TARGET`
/// (`d.flags & 1 != 0`) so full-screen scene/post-process/upscaler render-target UAVs do not
/// trigger spurious `vkCmdCopyImageToBuffer` + `detile.comp` PCIe writebacks every frame.
pub(crate) fn wanted(d: &ResourceDesc) -> bool {
    if d.dimension != 3 || d.samples > 1 {
        return false;
    }
    if KINDS.contains(&(d.width, d.height, d.format)) {
        return true;
    }
    d.flags & ALLOW_RENDER_TARGET == 0 && is_texback_kind(d.width, d.height, d.format)
}

impl TexBack {
    pub(crate) fn slots_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(crate) fn has_slot(&self, index: u32) -> bool {
        self.slots.contains_key(&index)
    }

    #[inline]
    pub(crate) fn slot_image(&self, index: u32) -> Option<u64> {
        self.slots.get(&index).copied()
    }

    /// The list being recorded wrote texture `id` (a UAV clear, `uavclear`): it is written back at
    /// the end of the list as for a UAV slot read.
    pub(crate) fn mark_written(&mut self, id: u64) {
        if !self.written.contains(&id) {
            self.written.push(id);
        }
    }

    #[inline]
    pub(crate) fn take_written(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.written)
    }
}

/// Generates 4-byte-aligned mip-0 scatter runs `[tiled_offset, linear_offset, len]` for
/// `SW_64KB_R_X` (`Xor(27)`) surfaces when `TextureInfo::detile_runs()` returns `Err(Unsupported)`
/// (e.g. multi-mip or multi-layer 512x512 RGBA8 targets, #167).
fn xor27_mip0_runs(
    info: &frame::texture::TextureInfo,
    bpp: u32,
    tiled_bytes: u64,
) -> Option<Vec<[u64; 3]>> {
    if info.tiling != frame::texture::Tiling::Xor(27) || bpp == 0 {
        return None;
    }
    let s0 = info.subresources.first()?;
    if s0.mip != 0 || s0.layer != 0 || s0.offset != 0 || s0.depth != 1 {
        return None;
    }
    let want_row = u32::try_from(u64::from(s0.width) * u64::from(bpp)).ok()?;
    if s0.row_bytes != want_row || info.contents_bytes < s0.size {
        return None;
    }
    let rx = boxon_formats::xor::RenderXor::new(frame::tiling::series_s_tiling(), bpp, s0.width, s0.height)?;
    let layout = frame::tiling::Layout::new(&frame::tiling::Desc {
        dimension: frame::tiling::Dimension::Tex2d,
        width: s0.width,
        height: s0.height,
        depth: 1,
        mips: info.mips.max(1),
        element_bytes: bpp,
        block: 1,
        samples: 1,
        swizzle: frame::tiling::Swizzle::SW_64KB_R_X,
    })
    .ok()?;
    let base_tiled = layout.mips.first().map(|m| m.offset).unwrap_or(0);
    if base_tiled.saturating_add(rx.size()) > tiled_bytes {
        return None;
    }
    let mut out = Vec::new();
    for y in 0..s0.height {
        rx.runs(y, s0.width, |at, x, count| {
            let tiled_off = base_tiled + at;
            let lin_off = s0.offset + u64::from(y) * u64::from(s0.row_bytes) + u64::from(x) * u64::from(bpp);
            let len = u64::from(count) * u64::from(bpp);
            if tiled_off % 4 == 0
                && lin_off % 4 == 0
                && len % 4 == 0
                && tiled_off + len <= tiled_bytes
                && lin_off < (1u64 << 32)
            {
                out.push([tiled_off, lin_off, len]);
            }
        });
    }
    (!out.is_empty()).then_some(out)
}

impl VulkanBackend {
    /// Slot `index` is written: from now on it shows image `uav` through an unordered view (`None`:
    /// anything else).
    pub(crate) fn texback_slot(&mut self, index: u32, uav: Option<u64>) {
        // A linear texture bound in place over its title memory (`make_linear_in_place`: neither
        // its own memory nor the arena's) needs no pass: shaders write the title's bytes.
        let copied = |b: &Self, i: &Img| i.mem != vk::DeviceMemory::null() || b.res.arena_of.contains_key(&i.image);
        match uav.filter(|id| self.res.images.get(id).is_some_and(|i| wanted(&i.desc) && copied(self, i))) {
            Some(id) => {
                self.texback.slots.insert(index, id);
                self.desc.read_hooks.insert(index);
            }
            None => {
                if !self.texback.slots.is_empty() {
                    self.texback.slots.remove(&index);
                }
            }
        }
    }

    /// An op reads slot `index`: if it is an unordered view of a texture of the kinds, the list
    /// writes that texture (the shortcut in the module note).
    pub(crate) fn texback_read(&mut self, index: u32) {
        if let Some(&id) = self.texback.slots.get(&index)
            && !self.texback.written.contains(&id) {
                self.texback.written.push(id);
            }
    }

    /// Texture `id` is destroyed: its job goes once the GPU is past it.
    pub(crate) fn texback_gone(&mut self, id: u64) {
        self.texback.slots.retain(|_, v| *v != id);
        self.texback.written.retain(|v| *v != id);
        if let Some(j) = self.texback.jobs.remove(&id) {
            self.res.pins.unpin_range(j.title_range.0, j.title_range.1);
            self.res.pins.pin_transient(j.title_range.0, j.title_range.1);
            let ep = self.retire_epoch(); self.sync.inflight_temps.push((ep, vec![j.lin, j.runs]));
        }
    }

    /// Before the list closes: every texture of the kinds its shaders wrote goes into its title
    /// memory, in the console's tiling, recorded at the end of the list (module note).
    pub(crate) fn textures_back(&mut self) {
        if self.texback.written.is_empty() {
            return;
        }
        let Some(cb) = self.sync.cb else { return };
        let ids = std::mem::take(&mut self.texback.written);
        let mut ready = vec![];
        for id in ids {
            if self.texback_job(id) {
                ready.push(id);
            }
        }
        if ready.is_empty() || self.pipes.detile.0 == vk::Pipeline::null() {
            return;
        }
        self.end_pass(cb);
        let (pipe, layout) = self.pipes.detile;
        unsafe {
            // The shaders' writes before the copies.
            self.barrier_all(cb);
            for id in &ready {
                let j = &self.texback.jobs[id];
                let opt_layout = self.res.opt_layout_images.contains(&j.image);
                if opt_layout {
                    let to_src = crate::optlayout::to_transfer_src(j.image);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
                }
                self.vk.cmd_copy_image_to_buffer(cb, j.image, crate::optlayout::transfer_src_layout(opt_layout), j.lin.buf, &j.regions);
                if opt_layout {
                    let to_rest = crate::optlayout::from_transfer_src(j.image);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                }
            }
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            for id in &ready {
                let j = &self.texback.jobs[id];
                // detile.comp: dst.w[l] = src.w[t] per run; with the runs' offsets swapped, src is the
                // linear copy and dst the title memory.
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&j.lin.addr.to_le_bytes());
                pc[8..16].copy_from_slice(&j.dst.0.to_le_bytes());
                pc[16..24].copy_from_slice(&j.runs.addr.to_le_bytes());
                pc[24..28].copy_from_slice(&j.count.to_le_bytes());
                self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, j.count.div_ceil(64), 1, 1);
                self.texback.made.0 += 1;
                self.texback.made.1 += j.lin.size;
            }
            // The title's CPU reads them once the list has run; later GPU work may read them too.
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]);
        }
        // The list's own state is gone (a compute pipeline of ours is bound).
        self.sync.bound.0 = vk::CommandBuffer::null();
        self.sync.need_barrier = true;
        self.pf_count("tex: shader-written textures into title memory (texback)");
    }

    /// Appends a taped `textures_back()` command buffer at a parallel command-list boundary (#170).
    pub(crate) fn flush_texback_ids(&mut self, ids: &[u64]) {
        if ids.is_empty() || self.pipes.detile.0 == vk::Pipeline::null() {
            return;
        }
        for &id in ids {
            if !self.texback.written.contains(&id) {
                self.texback.written.push(id);
            }
        }
        let prev_taping = self.vk.list_taping.get();
        self.vk.list_taping.set(self.vk.taping(self.live && self.sync.batch && !self.qstats && self.sync.submitter.is_some()));
        let cb = self.vk.new_cb();
        let prev_cb = self.sync.cb;
        self.sync.cb = Some(cb);
        self.textures_back();
        self.sync.cb = prev_cb;
        self.vk.end(cb);
        self.vk.list_taping.set(prev_taping);
        self.sync.cb_gen += 1;
        self.sync.ended.push(cb);
        self.sync.dirty = true;
    }

    /// The job of texture `id`, made or brought up to date. False, noted, when it cannot be made.
    fn texback_job(&mut self, id: u64) -> bool {
        let Some(img) = self.res.images.get(&id).copied() else { return false };
        // The texture's key: `tex_keys` forgets a texture a copy wrote (`gpu_wrote`), as the ocean's
        // height map is (b1: written every frame, no key left), so from the placed key or the object.
        let key = self.tex_key_of(id);
        let info = match self.res.fill_info.get(&id) {
            Some(i) => Some((**i).clone()),
            None => self.res.tex.as_mut().and_then(|p| p(&key)).map(|(i, _)| i),
        };
        let d = img.desc;
        let what = || format!("{id:#x} {}x{} fmt {}", d.width, d.height, d.format);
        let Some(info) = info else {
            self.note("texback: shader-written texture the provider does not know (not written back)", what);
            return false;
        };
        let Some((address, tiled_bytes)) = texback_destination(&info) else {
            let why = format!("{:?}", info.source);
            self.note("texback: shader-written texture without title memory (not written back)", || format!("{} {why}", what()));
            return false;
        };
        // One GPU range for the whole allocation (the fill path splits runs over umem pieces; these
        // textures are 16-512 KiB and one range so far: counted if not).
        let Some(loc) = self.tm.as_ref().and_then(|t| t.locate_span(address, tiled_bytes)).filter(|l| l.remaining >= tiled_bytes && l.device_address % 4 == 0) else {
            // Rule 32 (memtimeline 2026-11-29): no CPU path behind it; the title would read stale texels.
            let tl = umem::timeline::hole("texback destination not one GPU range", address);
            self.fail("texback: title memory not one GPU range (not written back)", || format!("{} at {address:#x}+{tiled_bytes:#x} {tl}", what()));
            return false;
        };
        let dst = (loc.device_address, tiled_bytes);
        if self.texback.jobs.get(&id).is_some_and(|j| j.image == img.image && j.dst == dst) {
            return true;
        }
        if let Some(old) = self.texback.jobs.remove(&id) {
            self.res.pins.unpin_range(old.title_range.0, old.title_range.1);
            self.res.pins.pin_transient(old.title_range.0, old.title_range.1);
            let ep = self.retire_epoch(); self.sync.inflight_temps.push((ep, vec![old.lin, old.runs]));
        }
        let (runs, mip0_only) = match info.detile_runs() {
            Ok(r) if !r.is_empty() && r.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < 1 << 32) => (r, false),
            r => {
                // #164 / #167: Support 4-byte-aligned linear surfaces and `Xor(27)` (`SW_64KB_R_X`)
                // mip-0 writeback when `detile_runs()` returns `Err(Unsupported)` (e.g. 512x512 fmt 28).
                if let Some(xr) = xor27_mip0_runs(&info, img.bpp, tiled_bytes) {
                    (xr, true)
                } else if info.contents_bytes > 0
                    && info.contents_bytes <= tiled_bytes
                    && info.contents_bytes % 4 == 0
                    && info.tiling == frame::texture::Tiling::Linear
                {
                    (vec![[0, 0, info.contents_bytes]], false)
                } else {
                    let e = format!("{:?} tiling={:?} swizzle={:?}", r.map(|r| r.len()), info.tiling, info.swizzle);
                    self.note("texback: no 4-byte detile runs (not written back)", || format!("{} {e}", what()));
                    return false;
                }
            }
        };
        // First use: what the console's tiling is (the question whether a linear image in place
        // would do, plan item 8).
        self.note("texback: texture written back (first use; tiling, address)", || format!("{} {:?} swizzle {:?} mips {} at {address:#x}+{tiled_bytes:#x}, {} runs", what(), info.tiling, info.swizzle, info.mips, runs.len()));
        let words: Vec<u32> = runs.iter().flat_map(|r| [r[1] as u32, r[0] as u32, r[2] as u32]).collect();
        let run_bytes = words.len() as u64 * 4;
        // INVARIANT (#312): Keep `runs` in `DEVICE_LOCAL` VRAM (uploaded once via `record_setup`
        // + staging buffer) so `detile.comp` never streams run tables from host `GttCached` over PCIe.
        let Ok(stage) = self.d.buffer(run_bytes, vk::BufferUsageFlags::TRANSFER_SRC, true) else { return false };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), stage.ptr, words.len() * 4) };
        let Ok(rb) = self.d.buffer(run_bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false) else {
            self.d.free_buf(stage);
            return false;
        };
        let lin_len = info.contents_bytes.next_multiple_of(4);
        let Ok(lin) = self.d.buffer(lin_len, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false) else {
            self.d.free_buf(rb);
            self.d.free_buf(stage);
            return false;
        };
        if self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
            d.dev.cmd_copy_buffer(cb, stage.buf, rb.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: run_bytes }]);
        }).is_err() {
            self.d.free_buf(lin);
            self.d.free_buf(rb);
            self.d.free_buf(stage);
            return false;
        }
        self.release_temp(stage);
        let aspect = aspect_of(img.fmt, false);
        let regions = info
            .subresources
            .iter()
            .filter(|s| img.level(s.mip).is_some() && s.layer < img.layers && (!mip0_only || (s.mip == 0 && s.layer == 0)))
            .map(|s| {
                vk::BufferImageCopy::default()
                    .buffer_offset(s.offset)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(s.mip - img.base).base_array_layer(s.layer).layer_count(1))
                    .image_extent(vk::Extent3D { width: s.width, height: s.height, depth: s.depth.max(1) })
            })
            .collect();
        let count = runs.len() as u32;
        self.res.pins.pin_range(address, tiled_bytes);
        self.texback.jobs.insert(id, Job { image: img.image, dst, title_range: (address, tiled_bytes), lin, runs: rb, count, regions });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::texture::{Source, TexKey, TextureInfo};

    #[test]
    fn kinds_are_the_water_maps() {
        let d = |width, height, format| ResourceDesc { dimension: 3, alignment: 0, width, height, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout: 0, flags: 4 };
        assert!(wanted(&d(256, 256, 41)));
        assert!(wanted(&d(256, 256, 16)));
        assert!(wanted(&d(256, 256, 2)));
        assert!(wanted(&d(256, 256, 10)));
        assert!(wanted(&d(1920, 1080, 87)));
        assert!(wanted(&d(512, 288, 28)));
        assert!(!wanted(&d(3840, 2160, 10)));
        assert!(!wanted(&d(1024, 1024, 2)));
        assert!(!wanted(&ResourceDesc { samples: 4, ..d(256, 256, 41) }));
    }

    #[test]
    fn wanted_excludes_render_target_fullscreen_uavs_and_keeps_kinds_and_pure_uav_photos() {
        let mk = |width, height, format, flags| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array: 1,
            mips: 1,
            format,
            samples: 1,
            quality: 0,
            layout: 0,
            flags,
        };
        // Full-screen render/post-process/upscaler UAVs (`ALLOW_RENDER_TARGET | ALLOW_UAV`) are excluded (#312).
        for (w, h) in [(960, 540), (1280, 720), (1920, 1080)] {
            for fmt in [28, 29, 87, 91] {
                assert!(!wanted(&mk(w, h, fmt, 1 | 4)), "{w}x{h} fmt {fmt} RT+UAV must be excluded");
            }
        }
        // Pure-UAV (`flags: 4`, no `ALLOW_RENDER_TARGET`) photo-gallery surfaces remain wanted (#85).
        for (w, h, fmt) in [(1920, 1080, 87), (1280, 720, 28), (960, 540, 28), (512, 288, 28), (512, 512, 28)] {
            assert!(wanted(&mk(w, h, fmt, 4)), "{w}x{h} fmt {fmt} pure UAV must stay wanted");
        }
        // `KINDS` heightfield/simulation maps remain unconditional even with `ALLOW_RENDER_TARGET` (#32, #201).
        for (w, h, fmt) in KINDS {
            assert!(wanted(&mk(w, h, fmt, 1 | 4)), "KINDS {w}x{h} fmt {fmt} RT+UAV must stay wanted");
            assert!(wanted(&mk(w, h, fmt, 4)), "KINDS {w}x{h} fmt {fmt} pure UAV must stay wanted");
        }
    }

    #[test]
    fn rgba32f_uav_and_series_s_tiling_produce_distinct_xor_runs() {
        let desc2 = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 2, samples: 1, quality: 0, layout: 0x100 | 27, flags: 4 };
        let info2 = TextureInfo::build(TexKey::Object(0x9001), desc2, Some(0x1_0000_0000), None, 1).expect("rgba32f info");
        let (_, tiled2) = texback_destination(&info2).expect("destination");
        let runs2 = info2.detile_runs().expect("256x256 fmt 2 Xor(27) detile runs");
        assert_eq!(runs2.iter().map(|r| r[2]).sum::<u64>(), 256 * 256 * 16);
        assert!(runs2.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled2));

        // INVARIANT (#201): toggling Series S vs Series X switches SW_64KB_R_X pipe/bank XOR offsets.
        let desc4 = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 41, samples: 1, quality: 0, layout: 0x100 | 27, flags: 4 };
        frame::tiling::set_series_s_tiling(false);
        let sx = TextureInfo::build(TexKey::Object(0x9002), desc4, Some(0x1_0000_0000), None, 1).unwrap().detile_runs().unwrap();
        frame::tiling::set_series_s_tiling(true);
        let ss = TextureInfo::build(TexKey::Object(0x9002), desc4, Some(0x1_0000_0000), None, 1).unwrap().detile_runs().unwrap();
        frame::tiling::set_series_s_tiling(false);
        // Element (8, 0) lands at y=0, x=8 -> offset 0x2000 (Series X) vs 0x800 (Series S).
        let x8_sx = sx.iter().find(|r| r[1] == 8 * 4).map(|r| r[0]).unwrap();
        let x8_ss = ss.iter().find(|r| r[1] == 8 * 4).map(|r| r[0]).unwrap();
        assert_eq!((x8_sx, x8_ss), (0x2000, 0x800));
    }

    #[test]
    fn texback_destination_accepts_xor_uav_and_computes_4byte_runs() {
        for (format, layout, flags) in [(41, 0x100 | 27, 4), (41, 0, 1 | 4), (16, 0x100 | 27, 4)] {
            let desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout, flags };
            let info = TextureInfo::build(TexKey::Object(0x77e5_e3e0), desc, Some(0x1_0000_0000), None, 1).expect("texture info");
            assert!(matches!(info.source, Source::None(_)), "XOR GPU-written target must not stage CPU bytes in fill.rs: {:?}", info.source);
            let (addr, tiled_bytes) = texback_destination(&info).expect("XOR UAV texture still has title memory address");
            assert_eq!(addr, 0x1_0000_0000);
            let runs = info.detile_runs().expect("SW_64KB_R_X detile runs");
            assert!(!runs.is_empty());
            assert!(runs.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < (1 << 32)));
        }

        let no_addr_desc = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 41, samples: 1, quality: 0, layout: 0x100 | 27, flags: 4 };
        let no_addr = TextureInfo::build(TexKey::Object(1), no_addr_desc, None, None, 1).unwrap();
        assert_eq!(texback_destination(&no_addr), None);
        let zero_addr = TextureInfo::build(TexKey::Object(2), no_addr_desc, Some(0), None, 1).unwrap();
        assert_eq!(texback_destination(&zero_addr), None);
    }

    #[test]
    fn slot_read_hooks_source_has_no_pre_reset_stale_reads() {
        let src = include_str!("slotwrite.rs");
        assert!(src.contains("self.slot_read_hooks(v.addr, index);"));
        assert!(src.contains("self.slot_read_hooks(addr, index);"));
        let begin_fast_from = src.find("fn begin_fast_slot(").unwrap();
        let begin_fast_to = src[begin_fast_from..].find("fn end_fast_slot(").unwrap() + begin_fast_from;
        let begin_fast = &src[begin_fast_from..begin_fast_to];
        assert!(!begin_fast.contains("texback_read("), "begin_fast_slot must not attribute an overwrite to the old slot occupant");
        assert!(!begin_fast.contains("twin_read("), "begin_fast_slot must not attribute an overwrite to the old slot occupant");
    }

    #[test]
    fn xor27_mip0_runs_covers_512x512_rgba8_even_with_mip_chains() {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 512, height: 512, depth_or_array: 1, mips: 4, format: 28, samples: 1, quality: 0, layout: 0x100 | 27, flags: 4 };
        let info = TextureInfo::build(TexKey::Object(0x75d4_f8b0), desc, Some(0x1_0000_0000), None, 1).expect("texture info");
        assert!(info.detile_runs().is_err(), "multi-mip Xor(27) triggers the texback fallback");
        let (_, tiled_bytes) = texback_destination(&info).expect("destination");
        let runs = xor27_mip0_runs(&info, 4, tiled_bytes).expect("512x512 bpp=4 xor27 mip0 runs");
        assert!(!runs.is_empty());
        let total: u64 = runs.iter().map(|r| r[2]).sum();
        assert_eq!(total, 512 * 512 * 4);
        assert!(runs.iter().all(|r| r[0] % 4 == 0 && r[1] % 4 == 0 && r[2] % 4 == 0 && r[0] + r[2] <= tiled_bytes && r[1] < (1 << 32)));
    }

    #[test]
    fn write_null_slot_disarms_texback_and_finish_arms_after_hold_new() {
        let slotwrite = include_str!("slotwrite_ext.rs");
        let null_from = slotwrite.find("pub(crate) fn write_null_slot(").unwrap();
        assert!(slotwrite[null_from..].contains("self.texback_slot(index, None);"), "write_null_slot must disarm texback_slot (#201)");

        let bufview = include_str!("bufview.rs");
        let fin_from = bufview.find("pub(crate) fn finish_resolved_tex_write(").unwrap();
        let fin_to = bufview[fin_from..].find("pub(crate) fn write_buffer_view(").unwrap() + fin_from;
        assert!(bufview[fin_from..fin_to].contains("self.texback_slot(index, (!srv).then_some(resource));"));
    }
}

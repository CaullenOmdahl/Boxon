//! Texture readbacks (CopyTextureRegion, texture to placed footprint), query results and label
//! writes into title memory: written by the GPU in place, in list order, where umem backs the
//! destination (the title reads the same pages).
//!
//! A destination umem does not back is a rule-32 error (counted, `VKB_STRICT` aborts), not landed by
//! the CPU any more. That path (a host ring, rows copied into title memory by the PE side's fence
//! thread after the list, as boxon-gpu-vk's `read_back` / `defer_read_back` / `defer_write`) served
//! the title allocator's CPU-attribute blocks; since XMemAllocDefault's GPU memory types are umem's
//! (memtimeline a38e5551b) it had no user in test runs (t4: 0 landings), and was
//! removed (memtimeline, coordinator decision 2026-11-29). If a hit comes: find which allocation the
//! title hands the GPU outside umem (boxon-hle memoutside line) and make it umem's.
//!
//! Guards carried over from boxon-gpu-vk `read_back`: a texture subresource into a placed footprint
//! only; the destination must hold every row (`footprint_span` / `locate_span`); the twin and title
//! writes of the source come first (`twin_copy_use`, `ensure_image` in the caller). Left out: the
//! refusal of destination corners other than (0, 0, 0): vkback offsets into the footprint as D3D12
//! defines DstX/Y/Z (counted, none seen).

use ash::vk;

use crate::*;

/// The footprint's rows: (row bytes copied, rows per slice copied, rows per slice in the footprint),
/// in blocks for BC formats.
fn rows_of(bc: bool, bpp: u32, copy_w: u32, copy_h: u32, foot_h: u32) -> (u64, u64, u64) {
    if bc {
        (u64::from(copy_w.div_ceil(4)) * u64::from(bpp), u64::from(copy_h.div_ceil(4)), u64::from(foot_h.div_ceil(4)))
    } else {
        (u64::from(copy_w) * u64::from(bpp), u64::from(copy_h), u64::from(foot_h))
    }
}

impl VulkanBackend {
    /// A texture-to-footprint copy of subresource `n` of `src` into the placed footprint at title
    /// address `addr` (`width` x `height` x `depth`, `row_pitch`, `format`), destination corner
    /// (`x`, `y`, `z`), source box `b`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_back(&mut self, cb: vk::CommandBuffer, src: u64, n: u32, addr: u64, (format, _width, height, _depth, row_pitch): (u32, u32, u32, u32, u32), (x, y, z): (u32, u32, u32), b: Option<frame::d3d::Box3>) {
        let img = self.res.images[&src];
        let sub = copysub::sub_layers(img.fmt, img.mips, img.layers, n);
        let bpp = copysub::plane_texel_bytes(img.fmt, sub.aspect_mask).or(fmt::dxgi(format, false).map(|f| f.1)).unwrap_or(img.bpp);
        let bc = fmt::is_bc(img.fmt);
        let e = |v: u32| (v >> (n % img.mips)).max(1);
        let (w, h, d) = match img.desc.dimension {
            4 => (e(img.desc.width as u32), e(img.desc.height), e(u32::from(img.desc.depth_or_array))),
            _ => (e(img.desc.width as u32), e(img.desc.height), 1),
        };
        let (bx, by, bz) = b.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
        let (cw, ch, cd) = b.map_or((w, h, d), |b| {
            let (bw, bh, bd) = copysub::box_extent(&b);
            (bw, bh, bd.max(1))
        });
        let (row, rows, foot_rows) = rows_of(bc, bpp, cw, ch, height);
        let slice_pitch = foot_rows * u64::from(row_pitch);
        // DstX/Y/Z: where in the footprint the box goes (D3D12 CopyTextureRegion).
        let corner = copysub::footprint_corner(bc, bpp, row_pitch, height, (x, y, z));
        if (x, y, z) != (0, 0, 0) {
            self.note("texture readback to a footprint corner other than (0, 0, 0) (offset into the footprint)", || format!("({x}, {y}, {z})"));
        }
        let len = (u64::from(cd) - 1) * slice_pitch + (rows.max(1) - 1) * u64::from(row_pitch) + row;
        let at = addr + corner;
        let list = self.status.last().map_or(0, |s| s.list);
        let what = || format!("{}x{} {:?} sub {n} box {cw}x{ch}x{cd} -> {at:#x}+{len:#x} pitch {row_pitch} (list {list:#x})", img.desc.width, img.desc.height, img.fmt);
        let region = |off: u64| {
            vk::BufferImageCopy::default()
                .buffer_offset(off)
                .buffer_row_length(if bc { row_pitch / bpp * 4 } else { row_pitch / bpp })
                .buffer_image_height(if bc { foot_rows as u32 * 4 } else { foot_rows as u32 })
                .image_subresource(sub)
                .image_offset(vk::Offset3D { x: bx as i32, y: by as i32, z: bz as i32 })
                .image_extent(vk::Extent3D { width: cw, height: ch, depth: cd })
        };
        if self.tm.is_none() {
            self.fail("texture readback without title memory", what);
            return;
        }
        // In place where umem backs the footprint. As the upload: a footprint cut by its run would be
        // written over another object's bytes (counted by `span`, not copied).
        if let Some(loc) = self.span(at, len, "texture readback footprint past its buffer object run") {
            if loc.remaining >= len {
                self.shadow_gpu_written(at, len);
                self.res.pins.pin_transient(at, len);
                let opt_layout = img.opt_layout;
                let src_image = img.image;
                unsafe {
                    if opt_layout {
                        let to_src = crate::optlayout::to_transfer_src(src_image);
                        self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
                    }
                    self.vk.cmd_copy_image_to_buffer(cb, src_image, crate::optlayout::transfer_src_layout(opt_layout), loc.buffer, &[region(loc.offset)]);
                    if opt_layout {
                        let to_rest = crate::optlayout::from_transfer_src(src_image);
                        self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                    }
                };
            }
            return;
        }
        let tl = umem::timeline::hole("texture readback into no title memory", at);
        self.fail("texture readback into memory umem does not back (dropped)", || format!("{} {tl}", what()));
    }

    /// ResolveQueryData as the D3D12 path does it (boxon-gpu-vk list.rs `resolve_queries`): plausible
    /// results, not measured ones. Occlusion counts say a million samples passed, binary occlusion says
    /// visible, timestamps are the GPU clock now (`gpu_clock`, set by the caller; the PE side writes
    /// the clock again at completion, `stamps`), pipeline statistics are zero. Written on the GPU in
    /// list order like label writes; into memory umem does not back: a rule-32 error (module doc).
    pub(crate) fn resolve_query_data(&mut self, kind: u32, count: u32, buffer: u64, offset: u64) {
        let Some(&(base, size)) = self.res.buffers.get(&buffer) else {
            self.fail("query results into an unknown buffer", || format!("{buffer:#x}"));
            return;
        };
        let (first_word, bytes) = match kind {
            0 => (1u64 << 20, 8u64),
            1 => (1, 8),
            2 => (self.gpu_clock, 8),
            3 => (0, 88),
            _ => (0, 16),
        };
        let total = u64::from(count) * bytes;
        if count == 0 || offset + total > size {
            return;
        }
        let mut data = vec![0u8; total as usize];
        for i in 0..count as usize {
            data[i * bytes as usize..i * bytes as usize + 8].copy_from_slice(&first_word.to_le_bytes());
        }
        let (address, data) = (base + offset, &data[..]);
        let Some(cb) = self.sync.cb else { return };
        if kind == 2 {
            self.stamps.push((address, 1, count, bytes));
        }
        let Some(d) = self.tm.as_ref().and_then(|t| t.locate_span(address, data.len() as u64)) else {
            if kind == 2 {
                // Every result is a stamp the PE side writes at completion (8 bytes each): nothing lost.
                self.note("query timestamps into memory umem does not back (written at completion as stamps)", || format!("{address:#x} x{count}"));
            } else {
                let tl = umem::timeline::hole("query results into no title memory", address);
                self.fail("query results into memory umem does not back (dropped)", || format!("{address:#x} kind {kind} x{count} {tl}"));
            }
            return;
        };
        if d.remaining < data.len() as u64 || d.offset % 4 != 0 || data.len() % 4 != 0 {
            self.fail("query results unaligned or past its buffer object run", || format!("{address:#x}"));
            return;
        }
        self.shadow_gpu_written(address, data.len() as u64);
        self.res.pins.pin_transient(address, data.len() as u64);
        if !self.sync.precise {
            self.barrier_all(cb);
        }
        let cb = self.pre_op(cb, "op: copy");
        for (k, chunk) in data.chunks(65536).enumerate() {
            unsafe { self.vk.cmd_update_buffer(cb, d.buffer, d.offset + k as u64 * 65536, chunk) };
        }
        self.sync.dirty = true;
        self.sync_op(|| format!("query results {address:#x} ({} bytes)", data.len()));
    }

    /// A list's bottom-of-pipe write of a label in title memory: after everything recorded before it.
    /// Into memory umem does not back: a rule-32 error (module doc). A write into a fence's value on the
    /// PE heap (fork 85c425a97, boxon-gpu-vk fence.rs `written`) would come here: none in 150 runs.
    pub(crate) fn write_label(&mut self, address: u64, value: u64, bits: u8) {
        let Some(cb) = self.sync.cb else { return };
        let n: u64 = if bits == 64 { 8 } else { 4 };
        let bytes = value.to_le_bytes();
        let Some(d) = self.tm.as_ref().and_then(|t| t.locate_span(address, n)) else {
            let tl = umem::timeline::hole("label write into no title memory", address);
            self.fail("label write into memory umem does not back (dropped)", || format!("{address:#x} = {value:#x} {tl}"));
            return;
        };
        if d.remaining < n || d.offset % 4 != 0 {
            self.fail("label write unaligned or past its buffer object run", || format!("{address:#x}"));
            return;
        }
        self.shadow_gpu_written(address, n);
        self.res.pins.pin_transient(address, n);
        // Everything before it is done (and visible) first (a copy-class op is bracketed by barriers).
        if !self.sync.precise {
            self.barrier_all(cb);
        }
        let cb = self.pre_op(cb, "op: copy");
        unsafe { self.vk.cmd_update_buffer(cb, d.buffer, d.offset, &bytes[..n as usize]) };
        self.sync.dirty = true;
        self.sync_op(|| format!("label write {address:#x} = {value:#x}"));
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_count_blocks_for_bc() {
        assert_eq!(rows_of(false, 16, 5, 1, 1), (80, 1, 1));
        assert_eq!(rows_of(true, 8, 64, 64, 128), (128, 16, 32));
    }
}

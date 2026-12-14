//! Copy subresources by plane, as vkd3d-proton: a D3D12 subresource index names a plane, a layer
//! and a mip (resource.c:2974 `vk_image_subresource_from_d3d12`: mip = n % mips, layer =
//! (n / mips) % layers, plane = n / (mips x layers) -> DEPTH or STENCIL aspect), and a buffer copy of
//! a depth-stencil plane lays its rows out in that plane's own texels (utils.c:149-152
//! `depth_stencil_copy_footprints`: 4 bytes for a 32-bit depth plane, 1 for stencil; vkback's
//! D16S8 has a 2-byte depth plane). vkback took plane 1 (stencil) as a layer past the image's last
//! and copied the depth aspect with the image's whole texel size as row unit.

use ash::vk;

use crate::fmt;
use crate::VulkanBackend;

/// The aspect, mip and layer of subresource `n` of an image of format `f` with `mips` levels and
/// `layers` layers (resource.c:2974, `all_aspects` false: one plane).
pub(crate) fn sub_layers(f: vk::Format, mips: u32, layers: u32, n: u32) -> vk::ImageSubresourceLayers {
    let (mips, layers) = (mips.max(1), layers.max(1));
    let aspect = if !fmt::is_depth(f) {
        vk::ImageAspectFlags::COLOR
    } else if n / (mips * layers) == 1 && fmt::has_stencil(f) {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    };
    vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(n % mips).base_array_layer((n / mips) % layers).layer_count(1)
}

/// The bytes per texel of a buffer copy's rows for aspect `aspect` of a depth format `f`
/// (`depth_stencil_copy_footprints`); `None` for colour formats (the footprint format decides).
pub(crate) fn plane_texel_bytes(f: vk::Format, aspect: vk::ImageAspectFlags) -> Option<u32> {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return Some(1);
    }
    match f {
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => Some(4),
        F::D16_UNORM | F::D16_UNORM_S8_UINT => Some(2),
        _ => None,
    }
}

/// The region a ResolveSubresource covers: the mip's extent of both, the smaller where they differ
/// (boxon-gpu-vk list.rs:1331-1352: "the console clips a larger source to the destination", by
/// ResolveSubresourceRegion). vkback resolved the source's whole size into any destination.
pub(crate) fn resolve_extent(src: (u32, u32), dst: (u32, u32), src_mip: u32, dst_mip: u32) -> vk::Extent3D {
    let at = |v: u32, m: u32| (v >> m).max(1);
    vk::Extent3D { width: at(src.0, src_mip).min(at(dst.0, dst_mip)), height: at(src.1, src_mip).min(at(dst.1, dst_mip)), depth: 1 }
}

/// Whether a copy between images of formats `a` and `b` (one plane each, aspects `aa` and `ab`)
/// pairs a depth or stencil plane with a colour image of the same texel size: the copies vkd3d-proton
/// makes with maintenance8 (command.c:9805-9830 lists them), which plain vkCmdCopyImage forbids.
pub(crate) fn ds_colour_pair(a: vk::Format, aa: vk::ImageAspectFlags, a_bpp: u32, b: vk::Format, ab: vk::ImageAspectFlags, b_bpp: u32) -> Result<u32, String> {
    let (ds, ds_aspect, colour_bpp) = match (fmt::is_depth(a), fmt::is_depth(b)) {
        (true, false) => (a, aa, b_bpp),
        (false, true) => (b, ab, a_bpp),
        _ => return Err("not a depth-colour pair".into()),
    };
    match plane_texel_bytes(ds, ds_aspect) {
        Some(n) if n == colour_bpp => Ok(n),
        n => Err(format!("{ds:?} {ds_aspect:?} ({n:?} bytes) with a {colour_bpp}-byte colour texel")),
    }
}

/// Bytes from a placed footprint's start to its texel (`x`, `y`, `z`): where a source box's corner
/// lies in an upload, and where the destination corner lies in a readback. `bc`: 4x4 blocks of
/// `texel_bytes` each, else texels of `texel_bytes`; `foot_height`: the footprint's height in texels.
///
/// The reference (rule 9): vkd3d-proton `vkd3d_format_get_data_offset` (vkd3d_private.h:6691-6698),
/// `z * slice_pitch + (y / block_height) * row_pitch + (x / block_width) * block_bytes`, called with
/// `slice_pitch = row_count * RowPitch` for an upload's source box (command.c:9551-9557
/// `vk_buffer_image_copy_from_d3d12`) and for a readback's destination corner (command.c:9617-9618).
/// One deviation: the rows of a slice are `foot_height` rounded up to blocks, where the reference
/// divides (`Height / block_height`); the two differ only for a block-compressed footprint whose
/// height is not a multiple of 4, where rounding up is what the same function's
/// `bufferImageHeight = align(Height, block_height)` says a slice holds.
pub(crate) fn footprint_corner(bc: bool, texel_bytes: u32, row_pitch: u32, foot_height: u32, (x, y, z): (u32, u32, u32)) -> u64 {
    let (block, rows) = if bc { (4, foot_height.div_ceil(4)) } else { (1, foot_height) };
    let slice_pitch = u64::from(rows) * u64::from(row_pitch);
    u64::from(z) * slice_pitch + u64::from(y / block) * u64::from(row_pitch) + u64::from(x / block) * u64::from(texel_bytes)
}

/// A box's extent. A box whose far side is not past its near side is empty (0), not a wrapped
/// huge one (the sides are the title's words).
pub(crate) fn box_extent(b: &frame::d3d::Box3) -> (u32, u32, u32) {
    (b.right.saturating_sub(b.left), b.bottom.saturating_sub(b.top), b.back.saturating_sub(b.front))
}

/// A placed footprint's bytes: from its first byte to the last row's last byte (the last row has no
/// padding to the pitch); BC formats count rows of blocks.
pub(crate) fn footprint_len(format: u32, width: u32, height: u32, depth: u32, row_pitch: u32) -> u64 {
    let f = fmt::dxgi(format, false);
    let bc = f.is_some_and(|f| fmt::is_bc(f.0));
    let bpp = u64::from(f.map_or(4, |f| f.1));
    let (rows, row_bytes) = if bc { (height.div_ceil(4), u64::from(width.div_ceil(4)) * bpp) } else { (height, u64::from(width) * bpp) };
    let lines = u64::from(rows) * u64::from(depth.max(1));
    lines.saturating_sub(1) * u64::from(row_pitch) + row_bytes
}

impl VulkanBackend {
    /// One image-to-image region: vkCmdCopyImage, or through a buffer when it pairs a depth or stencil
    /// plane with a colour image (`ds_colour_copy`); a pair of unequal texels is not copied (counted).
    pub(crate) fn copy_image_region(&mut self, cb: vk::CommandBuffer, s: &crate::Img, d: &crate::Img, r: vk::ImageCopy) {
        if s.depth == d.depth {
            let plan = crate::optlayout::CopyLayouts::plan(s.image, s.opt_layout, d.image, d.opt_layout);
            unsafe {
                if !plan.pre_barriers().is_empty() {
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.pre_barriers()));
                }
                self.vk.cmd_copy_image(cb, s.image, plan.src_layout, d.image, plan.dst_layout, &[r]);
                if !plan.post_barriers().is_empty() {
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.post_barriers()));
                }
            };
            return;
        }
        match ds_colour_pair(s.fmt, r.src_subresource.aspect_mask, s.bpp, d.fmt, r.dst_subresource.aspect_mask, d.bpp) {
            Ok(bytes) => self.ds_colour_copy(cb, s.image, s.opt_layout, d.image, d.opt_layout, r, bytes),
            Err(e) => self.note("depth-colour copy of unequal texels (not copied)", || e),
        }
    }

    /// A copy of one region between a depth or stencil plane and a colour image (`ds_colour_pair`):
    /// through a buffer, in each image's own texel layout (vkd3d-proton copies these with
    /// maintenance8, which ash 0.38 does not have; its meta fallback renders them). The buffer is
    /// freed once the list's batch is done (as a twin's, `inflight_temps`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ds_colour_copy(&mut self, cb: vk::CommandBuffer, src: vk::Image, src_opt: bool, dst: vk::Image, dst_opt: bool, region: vk::ImageCopy, bytes: u32) {
        let e = region.extent;
        let size = (u64::from(e.width) * u64::from(e.height) * u64::from(e.depth.max(1)) * u64::from(bytes)).max(16);
        let Ok(buf) = self.d.buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, false) else {
            self.note("depth-colour copy: no buffer (not copied)", || format!("{size} bytes"));
            return;
        };
        let to_buf = vk::BufferImageCopy::default().image_subresource(region.src_subresource).image_offset(region.src_offset).image_extent(e);
        let from_buf = vk::BufferImageCopy::default().image_subresource(region.dst_subresource).image_offset(region.dst_offset).image_extent(e);
        let plan = crate::optlayout::CopyLayouts::plan(src, src_opt, dst, dst_opt);
        unsafe {
            if !plan.pre_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.pre_barriers()));
            }
            self.vk.cmd_copy_image_to_buffer(cb, src, plan.src_layout, buf.buf, &[to_buf]);
            let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[m], &[], &[]);
            self.vk.cmd_copy_buffer_to_image(cb, buf.buf, dst, plan.dst_layout, &[from_buf]);
            if !plan.post_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.post_barriers()));
            }
        }
        self.note("depth-colour copy through a buffer", || format!("{:?} -> {:?} {}x{}x{}", region.src_subresource.aspect_mask, region.dst_subresource.aspect_mask, e.width, e.height, e.depth));
        let ep = self.retire_epoch(); self.sync.inflight_temps.push((ep, vec![buf]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Audit A27: a source box's corner is an offset into the footprint, as vkd3d-proton's
    /// `vkd3d_format_get_data_offset` counts it (z * slice + (y / block) * pitch + (x / block) * bytes).
    #[test]
    fn a_boxs_corner_is_an_offset_into_the_footprint() {
        // 4-byte texels, 64 texels a row (pitch 256), 16 rows a slice.
        assert_eq!(footprint_corner(false, 4, 256, 16, (0, 0, 0)), 0);
        assert_eq!(footprint_corner(false, 4, 256, 16, (3, 0, 0)), 12);
        assert_eq!(footprint_corner(false, 4, 256, 16, (3, 2, 0)), 2 * 256 + 12);
        assert_eq!(footprint_corner(false, 4, 256, 16, (3, 2, 1)), 16 * 256 + 2 * 256 + 12);
        // A pitch wider than the row's texels (padding) is the row step all the same.
        assert_eq!(footprint_corner(false, 2, 300, 8, (5, 3, 0)), 3 * 300 + 10);
        // BC3: 16-byte blocks of 4x4 texels, 64 bytes a row of blocks, 8 texel rows = 2 block rows.
        assert_eq!(footprint_corner(true, 16, 64, 8, (8, 4, 0)), 64 + 2 * 16);
        assert_eq!(footprint_corner(true, 16, 64, 8, (8, 4, 1)), 2 * 64 + 64 + 2 * 16);
        // A corner inside a block names the block (the reference divides the same way).
        assert_eq!(footprint_corner(true, 8, 32, 8, (5, 6, 0)), 32 + 8);
        // A slice of a height that is not whole blocks holds the rounded-up rows.
        assert_eq!(footprint_corner(true, 8, 32, 6, (0, 0, 1)), 2 * 32);
    }

    #[test]
    fn a_box_turned_inside_out_is_empty() {
        let b = frame::d3d::Box3 { left: 8, top: 4, front: 0, right: 24, bottom: 20, back: 1 };
        assert_eq!(box_extent(&b), (16, 16, 1));
        let b = frame::d3d::Box3 { left: 8, top: 4, front: 1, right: 2, bottom: 4, back: 0 };
        assert_eq!(box_extent(&b), (0, 0, 0));
    }

    #[test]
    fn the_plane_index_selects_the_stencil_aspect() {
        // 3 mips, 2 layers: subresources 0-5 are the depth plane, 6-11 the stencil plane.
        let s = sub_layers(vk::Format::D32_SFLOAT_S8_UINT, 3, 2, 7);
        assert_eq!((s.aspect_mask, s.mip_level, s.base_array_layer), (vk::ImageAspectFlags::STENCIL, 1, 0));
        let s = sub_layers(vk::Format::D32_SFLOAT_S8_UINT, 3, 2, 5);
        assert_eq!((s.aspect_mask, s.mip_level, s.base_array_layer), (vk::ImageAspectFlags::DEPTH, 2, 1));
        let s = sub_layers(vk::Format::D16_UNORM, 1, 1, 0);
        assert_eq!(s.aspect_mask, vk::ImageAspectFlags::DEPTH);
        let s = sub_layers(vk::Format::R8G8B8A8_UNORM, 4, 6, 9);
        assert_eq!((s.aspect_mask, s.mip_level, s.base_array_layer), (vk::ImageAspectFlags::COLOR, 1, 2));
    }

    #[test]
    fn depth_stencil_rows_use_the_plane_texel() {
        assert_eq!(plane_texel_bytes(vk::Format::D16_UNORM_S8_UINT, vk::ImageAspectFlags::DEPTH), Some(2));
        assert_eq!(plane_texel_bytes(vk::Format::D16_UNORM_S8_UINT, vk::ImageAspectFlags::STENCIL), Some(1));
        assert_eq!(plane_texel_bytes(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH), Some(4));
        assert_eq!(plane_texel_bytes(vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR), None);
    }

    #[test]
    fn resolves_are_clipped_to_the_smaller_image() {
        assert_eq!(resolve_extent((3840, 2160), (1920, 1080), 0, 0), vk::Extent3D { width: 1920, height: 1080, depth: 1 });
        assert_eq!(resolve_extent((1920, 1080), (3840, 2160), 0, 1), vk::Extent3D { width: 1920, height: 1080, depth: 1 });
        assert_eq!(resolve_extent((256, 256), (256, 256), 0, 0).width, 256);
    }

    #[test]
    fn depth_colour_pairs_need_equal_texels() {
        let (d, c, st) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::STENCIL);
        assert_eq!(ds_colour_pair(vk::Format::D32_SFLOAT, d, 4, vk::Format::R32_UINT, c, 4), Ok(4));
        assert_eq!(ds_colour_pair(vk::Format::R8_UINT, c, 1, vk::Format::D16_UNORM_S8_UINT, st, 3), Ok(1));
        assert_eq!(ds_colour_pair(vk::Format::R16_UNORM, c, 2, vk::Format::D16_UNORM_S8_UINT, d, 3), Ok(2));
        assert!(ds_colour_pair(vk::Format::D32_SFLOAT, d, 4, vk::Format::R16_UNORM, c, 2).is_err());
        assert!(ds_colour_pair(vk::Format::D32_SFLOAT, d, 4, vk::Format::D32_SFLOAT, d, 4).is_err());
    }
}

//! Optimal Vulkan image layouts and format-list narrowing for RADV DCC (#313, obligation O75).
//!
//! On RADV NAVI21 (which does not expose `VK_KHR_unified_image_layouts`), leaving color render
//! targets in `VK_IMAGE_LAYOUT_GENERAL` disables DCC across the entire frame. When opted in via
//! `VKB_OPT_LAYOUT=1|2` (default `0` / unset keeps `VK_IMAGE_LAYOUT_GENERAL` everywhere, 100%
//! bit-identical to `main`), eligible color render targets use a **canonical resting
//! layout** of `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`:
//!
//! - `1` (Phase 1): eligible `!ALLOW_UNORDERED_ACCESS` color render targets only.
//! - `2` (Phase 2): also `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets (optimistic); the
//!   first real image UAV bind or UAV clear demotes that image one-way to
//!   `VK_IMAGE_LAYOUT_GENERAL` (`optdemote.rs`). Images that never bind a UAV view stay optimal.
//!
//! - Every `opt_layout == true` image rests in `SHADER_READ_ONLY_OPTIMAL` between operations,
//!   across command lists, across parallel `execpar`/`execworker` tapes, and at `present`.
//! - Sampled descriptors (`imgview::img_blob`, binding 0) always bind `SHADER_READ_ONLY_OPTIMAL`.
//! - Dynamic render passes (`draw.rs`, `execworker/draw.rs`, `clear_rects`) transition bound
//!   `opt_layout` color attachments `SHADER_READ_ONLY_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL` at pass
//!   begin (deduplicated per `VkImage`) and `COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL`
//!   at `end_pass` (including non-precise `!keep` immediate-end passes).
//! - Whole clears, copies, resolves, uploads, readbacks, and `present` blits/shots transition to
//!   `TRANSFER_DST_OPTIMAL` / `TRANSFER_SRC_OPTIMAL` (or `GENERAL` for `src == dst` self-copies)
//!   and immediately back to `SHADER_READ_ONLY_OPTIMAL`.
//!
//! Ownership & Threading: Pure stateless helpers + stack-allocated barrier arrays (`PassOptImgs`,
//! `CopyLayouts`); safe to call from `vkback-live` and parallel `execworker` threads alike.

use ash::vk;
use frame::d3d::ResourceDesc;

use crate::fmt;

/// All shader/transfer/attachment stages that may read or write an `opt_layout` color render target.
const OPT_REST_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw()
        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
        | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
);

/// Visibility access mask when returning an `opt_layout` image to its canonical
/// `SHADER_READ_ONLY_OPTIMAL` resting layout.
const OPT_REST_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::SHADER_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_READ.as_raw()
        | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw(),
);

/// Returns the `VKB_OPT_LAYOUT` mode: `0` (default; `VK_IMAGE_LAYOUT_GENERAL` everywhere), `1`
/// (Phase 1: eligible non-UAV color render targets only) or `2` (Phase 2: optimistic
/// `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets with lazy one-way demotion). Parsed once;
/// any other value is `0`.
#[inline]
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match crate::envc!("VKB_OPT_LAYOUT") {
        Ok("2") => 2,
        Ok("1") => 1,
        _ => 0,
    })
}

/// Returns `true` for DXGI `_TYPELESS` formats whose entire DXGI format family contains only an
/// `_UNORM` and `_UNORM_SRGB` pair (`DXGI_FORMAT_B8G8R8A8_TYPELESS` = 90,
/// `DXGI_FORMAT_B8G8R8X8_TYPELESS` = 92), making a 2-format `VkImageFormatListCreateInfo`
/// (`[B8G8R8A8_UNORM, B8G8R8A8_SRGB]`) 100% spec-safe with zero risk of invalid view formats.
#[inline]
pub(crate) const fn is_srgb_pair_typeless_dxgi(dxgi_fmt: u32) -> bool {
    matches!(dxgi_fmt, 90 | 92)
}

/// Returns `true` when a color render target is eligible for optimal layouts under `mode`.
///
/// INVARIANT (#313): `mode == 0` is never eligible. Mode 1 keeps Phase 1's `!allow_uav` gate; mode 2
/// is optimistic and admits `desc.flags & 4 != 0` too. Both require a non-depth,
/// `ALLOW_RENDER_TARGET` (`desc.flags & 1 != 0`) color image with `COLOR_ATTACHMENT` format support
/// and either a non-typeless DXGI format or an sRGB/UNORM-only typeless format (`90 | 92`).
/// Depth, non-RT, and general typeless images must stay in `VK_IMAGE_LAYOUT_GENERAL`.
#[inline]
pub(crate) fn eligible_with_mode(
    mode: u8,
    desc: &ResourceDesc,
    is_depth: bool,
    props: vk::FormatFeatureFlags,
) -> bool {
    if mode == 0 || is_depth {
        return false;
    }
    let allow_rt = (desc.flags & 1) != 0;
    let allow_uav = (desc.flags & 4) != 0;
    allow_rt
        && (mode >= 2 || !allow_uav)
        && props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        && (!fmt::is_typeless_dxgi(desc.format) || is_srgb_pair_typeless_dxgi(desc.format))
}

/// One-way, idempotent demotion of an image's `opt_layout` flag (`true -> false`).
///
/// Returns `true` only on the call that actually flipped it, so `VulkanBackend` records the
/// `SHADER_READ_ONLY_OPTIMAL -> GENERAL` transition and rebuilds descriptors exactly once.
#[inline]
pub(crate) fn demote_once(opt_layout: &mut bool) -> bool {
    let first = *opt_layout;
    *opt_layout = false;
    first
}

/// Canonical resting layout for an image (`SHADER_READ_ONLY_OPTIMAL` if `opt_layout`, else `GENERAL`).
#[inline]
pub(crate) const fn resting_layout(opt_layout: bool) -> vk::ImageLayout {
    if opt_layout {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::GENERAL
    }
}

/// Color-attachment layout for a dynamic rendering pass (`COLOR_ATTACHMENT_OPTIMAL` if `opt_layout`, else `GENERAL`).
#[inline]
pub(crate) const fn attachment_layout(opt_layout: bool) -> vk::ImageLayout {
    if opt_layout {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::GENERAL
    }
}

/// Sampled-image descriptor layout (`SHADER_READ_ONLY_OPTIMAL` if `opt_layout`, else `GENERAL`).
#[inline]
pub(crate) const fn sampled_layout(opt_layout: bool) -> vk::ImageLayout {
    resting_layout(opt_layout)
}

/// Transfer-source layout (`TRANSFER_SRC_OPTIMAL` if `opt_layout`, else `GENERAL`).
#[inline]
pub(crate) const fn transfer_src_layout(opt_layout: bool) -> vk::ImageLayout {
    if opt_layout {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    } else {
        vk::ImageLayout::GENERAL
    }
}

/// Transfer-destination layout (`TRANSFER_DST_OPTIMAL` if `opt_layout`, else `GENERAL`).
#[inline]
pub(crate) const fn transfer_dst_layout(opt_layout: bool) -> vk::ImageLayout {
    if opt_layout {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL
    } else {
        vk::ImageLayout::GENERAL
    }
}

/// Whole-image color subresource range used for canonical layout transitions.
#[inline]
pub(crate) fn whole_color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS)
}

/// Initial `UNDEFINED -> resting_layout(opt_layout)` barrier for a newly created image.
#[inline]
pub(crate) fn init_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    opt_layout: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .dst_stage_mask(OPT_REST_STAGES)
        .dst_access_mask(if opt_layout { OPT_REST_ACCESS } else { vk::AccessFlags2::MEMORY_WRITE })
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(resting_layout(opt_layout))
        .image(image)
        .subresource_range(range)
}

/// `SHADER_READ_ONLY_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL` barrier at render-pass begin.
#[inline]
pub(crate) fn to_color_attachment(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(OPT_REST_STAGES)
        .src_access_mask(OPT_REST_ACCESS)
        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        )
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` barrier at render-pass end.
#[inline]
pub(crate) fn from_color_attachment(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(OPT_REST_STAGES)
        .dst_access_mask(OPT_REST_ACCESS)
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `(UNDEFINED | SHADER_READ_ONLY_OPTIMAL) -> TRANSFER_DST_OPTIMAL` barrier before clear/upload/copy dst.
#[inline]
pub(crate) fn to_transfer_dst(
    image: vk::Image,
    from_undefined: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(if from_undefined {
            vk::PipelineStageFlags2::TOP_OF_PIPE
        } else {
            OPT_REST_STAGES
        })
        .src_access_mask(if from_undefined {
            vk::AccessFlags2::empty()
        } else {
            OPT_REST_ACCESS
        })
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(if from_undefined {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        })
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` barrier after clear/upload/copy dst.
#[inline]
pub(crate) fn from_transfer_dst(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(OPT_REST_STAGES)
        .dst_access_mask(OPT_REST_ACCESS)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `SHADER_READ_ONLY_OPTIMAL -> TRANSFER_SRC_OPTIMAL` barrier before copy/blit/readback src.
#[inline]
pub(crate) fn to_transfer_src(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(OPT_REST_STAGES)
        .src_access_mask(OPT_REST_ACCESS)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `TRANSFER_SRC_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` barrier after copy/blit/readback src.
#[inline]
pub(crate) fn from_transfer_src(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .dst_stage_mask(OPT_REST_STAGES)
        .dst_access_mask(OPT_REST_ACCESS)
        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `SHADER_READ_ONLY_OPTIMAL -> GENERAL` barrier for the rare `src == dst` self-copy/resolve case.
#[inline]
pub(crate) fn to_general_self_copy(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(OPT_REST_STAGES)
        .src_access_mask(OPT_REST_ACCESS)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// `GENERAL -> SHADER_READ_ONLY_OPTIMAL` barrier after a `src == dst` self-copy/resolve.
#[inline]
pub(crate) fn from_general_self_copy(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(OPT_REST_STAGES)
        .dst_access_mask(OPT_REST_ACCESS)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// One-way demotion barrier `SHADER_READ_ONLY_OPTIMAL -> GENERAL` (#313 Phase 2).
///
/// INVARIANT (#313): emitted exactly once per image, only from
/// `VulkanBackend::demote_opt_layout_on_uav`. `GENERAL` is read/written by graphics, compute and
/// transfers, so the destination scope is `ALL_COMMANDS` with memory read/write visibility. The
/// caller must have ended any open dynamic render pass first (the image is then in
/// `SHADER_READ_ONLY_OPTIMAL`, never `COLOR_ATTACHMENT_OPTIMAL`).
#[inline]
pub(crate) fn to_general_demote(image: vk::Image) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(OPT_REST_STAGES)
        .src_access_mask(OPT_REST_ACCESS)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(whole_color_range())
}

/// Stack-allocated, deduplicated list of `opt_layout` color render targets active in an open pass.
///
/// INVARIANT (#313): Every `VkImage` pushed into `PassOptImgs` is transitioned
/// `SHADER_READ_ONLY_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL` once before `vkCmdBeginRendering` and
/// `COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` once immediately after
/// `vkCmdEndRendering`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct PassOptImgs {
    imgs: [vk::Image; 8],
    len: u8,
}

impl PassOptImgs {
    /// Adds `image` if not already present (deduplicating repeated MRT bindings of one image).
    #[inline]
    pub(crate) fn push(&mut self, image: vk::Image) {
        let n = self.len as usize;
        if n >= self.imgs.len() || self.imgs[..n].contains(&image) {
            return;
        }
        self.imgs[n] = image;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn as_slice(&self) -> &[vk::Image] {
        &self.imgs[..self.len as usize]
    }

    /// Builds batched `SHADER_READ_ONLY_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL` barriers for pass begin.
    #[inline]
    pub(crate) fn begin_barriers(&self) -> ([vk::ImageMemoryBarrier2<'static>; 8], usize) {
        let mut out = [vk::ImageMemoryBarrier2::default(); 8];
        let n = self.len as usize;
        for (slot, &img) in out[..n].iter_mut().zip(&self.imgs[..n]) {
            *slot = to_color_attachment(img);
        }
        (out, n)
    }

    /// Builds batched `COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL` barriers for pass end.
    #[inline]
    pub(crate) fn end_barriers(&self) -> ([vk::ImageMemoryBarrier2<'static>; 8], usize) {
        let mut out = [vk::ImageMemoryBarrier2::default(); 8];
        let n = self.len as usize;
        for (slot, &img) in out[..n].iter_mut().zip(&self.imgs[..n]) {
            *slot = from_color_attachment(img);
        }
        (out, n)
    }
}

/// Layouts and pre/post barriers for an image-to-image copy or resolve (`copy_resource`,
/// `copy_texture_region`, `resolve`).
pub(crate) struct CopyLayouts {
    pub(crate) src_layout: vk::ImageLayout,
    pub(crate) dst_layout: vk::ImageLayout,
    pre: [vk::ImageMemoryBarrier2<'static>; 2],
    pre_len: usize,
    post: [vk::ImageMemoryBarrier2<'static>; 2],
    post_len: usize,
}

impl CopyLayouts {
    /// Plans layouts and barriers for copying/resolving `src` -> `dst`.
    ///
    /// When `src == dst` and `src_opt` is true, uses `GENERAL` temporarily so Vulkan's
    /// single-image copy/resolve layout rule is satisfied without conflicting `TRANSFER_SRC`/`DST`.
    #[inline]
    pub(crate) fn plan(src: vk::Image, src_opt: bool, dst: vk::Image, dst_opt: bool) -> Self {
        let mut pre = [vk::ImageMemoryBarrier2::default(); 2];
        let mut post = [vk::ImageMemoryBarrier2::default(); 2];
        let mut pre_len = 0usize;
        let mut post_len = 0usize;
        if src == dst && (src_opt || dst_opt) {
            pre[0] = to_general_self_copy(src);
            post[0] = from_general_self_copy(src);
            return Self {
                src_layout: vk::ImageLayout::GENERAL,
                dst_layout: vk::ImageLayout::GENERAL,
                pre,
                pre_len: 1,
                post,
                post_len: 1,
            };
        }
        let src_layout = transfer_src_layout(src_opt);
        let dst_layout = transfer_dst_layout(dst_opt);
        if src_opt {
            pre[pre_len] = to_transfer_src(src);
            pre_len += 1;
            post[post_len] = from_transfer_src(src);
            post_len += 1;
        }
        if dst_opt {
            pre[pre_len] = to_transfer_dst(dst, false);
            pre_len += 1;
            post[post_len] = from_transfer_dst(dst);
            post_len += 1;
        }
        Self { src_layout, dst_layout, pre, pre_len, post, post_len }
    }

    #[inline]
    pub(crate) fn pre_barriers(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        &self.pre[..self.pre_len]
    }

    #[inline]
    pub(crate) fn post_barriers(&self) -> &[vk::ImageMemoryBarrier2<'static>] {
        &self.post[..self.post_len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn mk_desc(format: u32, flags: u32) -> ResourceDesc {
        ResourceDesc {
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
        }
    }

    #[test]
    fn eligibility_requires_opt_enabled_non_uav_color_rt_and_narrowable_format() {
        let rt_props = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
        let hdr_rt = mk_desc(10, 1); // R16G16B16A16_FLOAT, ALLOW_RENDER_TARGET
        let srgb_rt = mk_desc(29, 1); // R8G8B8A8_SRGB, ALLOW_RENDER_TARGET
        let bgra_typeless_rt = mk_desc(90, 1); // B8G8R8A8_TYPELESS, ALLOW_RENDER_TARGET
        let bgrx_typeless_rt = mk_desc(92, 1); // B8G8R8X8_TYPELESS, ALLOW_RENDER_TARGET
        let rgba_typeless_rt = mk_desc(27, 1); // R8G8B8A8_TYPELESS (has UINT/SNORM/SINT views too)
        let uav_rt = mk_desc(10, 1 | 4); // ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS
        let plain_tex = mk_desc(28, 0); // sampled-only texture
        let depth = mk_desc(40, 2); // D32_FLOAT

        // VKB_OPT_LAYOUT=0 (disabled): nothing is eligible -> 100% GENERAL.
        assert!(!eligible_with_mode(0, &hdr_rt, false, rt_props));
        assert!(!eligible_with_mode(0, &srgb_rt, false, rt_props));
        assert!(!eligible_with_mode(0, &bgra_typeless_rt, false, rt_props));

        // VKB_OPT_LAYOUT=1 (Phase 1): non-UAV non-typeless RTs and B8G8R8A8/X8_TYPELESS RTs.
        assert!(eligible_with_mode(1, &hdr_rt, false, rt_props));
        assert!(eligible_with_mode(1, &srgb_rt, false, rt_props));
        assert!(eligible_with_mode(1, &bgra_typeless_rt, false, rt_props));
        assert!(eligible_with_mode(1, &bgrx_typeless_rt, false, rt_props));

        // Phase 1 still disqualifies UAV-capable, general typeless, non-RT, depth, no COLOR_ATTACHMENT.
        assert!(!eligible_with_mode(1, &uav_rt, false, rt_props));
        assert!(!eligible_with_mode(1, &rgba_typeless_rt, false, rt_props));
        assert!(!eligible_with_mode(1, &plain_tex, false, rt_props));
        assert!(!eligible_with_mode(1, &depth, true, rt_props));
        assert!(!eligible_with_mode(1, &hdr_rt, false, vk::FormatFeatureFlags::SAMPLED_IMAGE));

        // VKB_OPT_LAYOUT=2 (Phase 2): the same set plus optimistic ALLOW_RT|ALLOW_UAV targets.
        assert!(eligible_with_mode(2, &hdr_rt, false, rt_props));
        assert!(eligible_with_mode(2, &srgb_rt, false, rt_props));
        assert!(eligible_with_mode(2, &bgra_typeless_rt, false, rt_props));
        assert!(eligible_with_mode(2, &uav_rt, false, rt_props));
        // Still disqualified: general typeless, non-RT, depth, and missing COLOR_ATTACHMENT.
        assert!(!eligible_with_mode(2, &rgba_typeless_rt, false, rt_props));
        assert!(!eligible_with_mode(2, &plain_tex, false, rt_props));
        assert!(!eligible_with_mode(2, &depth, true, rt_props));
        assert!(!eligible_with_mode(2, &hdr_rt, false, vk::FormatFeatureFlags::SAMPLED_IMAGE));
    }

    #[test]
    fn demotion_is_one_way_and_idempotent() {
        let mut opt = true;
        assert!(demote_once(&mut opt), "the first UAV use demotes");
        assert!(!opt);
        assert!(!demote_once(&mut opt), "a second UAV use is a no-op");
        assert!(!opt);
        // An image that was never optimal is never reported as freshly demoted.
        let mut general = false;
        assert!(!demote_once(&mut general));
        assert_eq!(resting_layout(false), vk::ImageLayout::GENERAL);

        // The demotion barrier moves the canonical resting layout to GENERAL exactly once.
        let img = vk::Image::from_raw(7);
        let bar = to_general_demote(img);
        assert_eq!(bar.old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(bar.new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(bar.src_stage_mask, OPT_REST_STAGES);
        assert_eq!(bar.dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
    }

    #[test]
    fn disabled_opt_layout_preserves_general_everywhere() {
        assert_eq!(resting_layout(false), vk::ImageLayout::GENERAL);
        assert_eq!(sampled_layout(false), vk::ImageLayout::GENERAL);
        assert_eq!(attachment_layout(false), vk::ImageLayout::GENERAL);
        assert_eq!(transfer_src_layout(false), vk::ImageLayout::GENERAL);
        assert_eq!(transfer_dst_layout(false), vk::ImageLayout::GENERAL);

        let img = vk::Image::from_raw(1);
        let init = init_barrier(img, whole_color_range(), false);
        assert_eq!(init.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(init.new_layout, vk::ImageLayout::GENERAL);

        let plan = CopyLayouts::plan(vk::Image::from_raw(1), false, vk::Image::from_raw(2), false);
        assert_eq!(plan.src_layout, vk::ImageLayout::GENERAL);
        assert_eq!(plan.dst_layout, vk::ImageLayout::GENERAL);
        assert!(plan.pre_barriers().is_empty());
        assert!(plan.post_barriers().is_empty());
    }

    #[test]
    fn pass_opt_imgs_deduplicates_and_emits_symmetric_color_attachment_transitions() {
        let a = vk::Image::from_raw(10);
        let b = vk::Image::from_raw(20);
        let mut pass = PassOptImgs::default();
        assert!(pass.is_empty());
        pass.push(a);
        pass.push(b);
        pass.push(a); // duplicate MRT binding
        assert_eq!(pass.as_slice(), &[a, b]);

        let (begin, bn) = pass.begin_barriers();
        assert_eq!(bn, 2);
        for (bar, expected_img) in begin[..bn].iter().zip([a, b]) {
            assert_eq!(bar.image, expected_img);
            assert_eq!(bar.old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            assert_eq!(bar.new_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            assert_eq!(bar.dst_stage_mask, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        }

        let (end, en) = pass.end_barriers();
        assert_eq!(en, 2);
        for (bar, expected_img) in end[..en].iter().zip([a, b]) {
            assert_eq!(bar.image, expected_img);
            assert_eq!(bar.old_layout, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            assert_eq!(bar.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            assert_eq!(bar.src_stage_mask, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
        }
    }

    #[test]
    fn clear_upload_and_present_transfer_barriers_preserve_canonical_resting_layout() {
        let img = vk::Image::from_raw(42);
        // Initial setup clear: UNDEFINED -> TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
        let init_dst = to_transfer_dst(img, true);
        assert_eq!(init_dst.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(init_dst.new_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let back_from_dst = from_transfer_dst(img);
        assert_eq!(back_from_dst.old_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        assert_eq!(back_from_dst.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        // Steady-frame clear_rtv / BufToImg: SHADER_READ_ONLY_OPTIMAL -> TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
        let steady_dst = to_transfer_dst(img, false);
        assert_eq!(steady_dst.old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(steady_dst.new_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);

        // Present blit / readback: SHADER_READ_ONLY_OPTIMAL -> TRANSFER_SRC_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
        let to_src = to_transfer_src(img);
        assert_eq!(to_src.old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(to_src.new_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        let from_src = from_transfer_src(img);
        assert_eq!(from_src.old_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(from_src.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }

    #[test]
    fn copy_layouts_handles_mixed_and_self_copies() {
        let a = vk::Image::from_raw(100);
        let b = vk::Image::from_raw(200);

        // Both opt_layout, distinct images: TRANSFER_SRC_OPTIMAL / TRANSFER_DST_OPTIMAL.
        let both = CopyLayouts::plan(a, true, b, true);
        assert_eq!(both.src_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(both.dst_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        assert_eq!(both.pre_barriers().len(), 2);
        assert_eq!(both.pre_barriers()[0].new_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(both.pre_barriers()[1].new_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        assert_eq!(both.post_barriers().len(), 2);
        assert_eq!(both.post_barriers()[0].new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(both.post_barriers()[1].new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

        // Mixed (opt src -> non-opt dst): only src transitions.
        let mixed = CopyLayouts::plan(a, true, b, false);
        assert_eq!(mixed.src_layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        assert_eq!(mixed.dst_layout, vk::ImageLayout::GENERAL);
        assert_eq!(mixed.pre_barriers().len(), 1);
        assert_eq!(mixed.pre_barriers()[0].image, a);
        assert_eq!(mixed.post_barriers().len(), 1);
        assert_eq!(mixed.post_barriers()[0].image, a);

        // Self-copy (src == dst, opt_layout): temporarily GENERAL, then back to SHADER_READ_ONLY_OPTIMAL.
        let self_copy = CopyLayouts::plan(a, true, a, true);
        assert_eq!(self_copy.src_layout, vk::ImageLayout::GENERAL);
        assert_eq!(self_copy.dst_layout, vk::ImageLayout::GENERAL);
        assert_eq!(self_copy.pre_barriers().len(), 1);
        assert_eq!(self_copy.pre_barriers()[0].old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(self_copy.pre_barriers()[0].new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(self_copy.post_barriers().len(), 1);
        assert_eq!(self_copy.post_barriers()[0].old_layout, vk::ImageLayout::GENERAL);
        assert_eq!(self_copy.post_barriers()[0].new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }
}

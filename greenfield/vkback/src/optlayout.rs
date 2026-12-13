//! Optimal Vulkan image layouts and format-list narrowing for RADV DCC (#313, obligation O79).
//!
//! On RADV NAVI21 (which does not expose `VK_KHR_unified_image_layouts`), leaving color render
//! targets in `VK_IMAGE_LAYOUT_GENERAL` disables DCC across the entire frame. When active
//! (`VKB_OPT_LAYOUT=3` by default when unset or empty; `0` / `false` / `off` opts out to
//! `VK_IMAGE_LAYOUT_GENERAL` everywhere, 100% bit-identical to pre-#313 `main`), eligible color
//! render targets use a **canonical resting layout** of `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`:
//!
//! - `1` (Phase 1): eligible `!ALLOW_UNORDERED_ACCESS` color render targets only.
//! - `2` (Phase 2): also `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets (optimistic); the
//!   first real image UAV bind or UAV clear demotes that image one-way to
//!   `VK_IMAGE_LAYOUT_GENERAL` (`optdemote.rs`). Images that never bind a UAV view stay optimal.
//! - `3` (Phase 3): identical eligibility to mode 2 with **no permanent demotion**. A target that
//!   both renders and carries a UAV view keeps its optimal resting layout; every D3D12 barrier whose
//!   layout pair crosses `UNORDERED_ACCESS` emits a stateless
//!   `SHADER_READ_ONLY_OPTIMAL <-> GENERAL` `VkImageMemoryBarrier2` at that point in the command
//!   stream, on the serial replay (`backend_ops.rs`) and on parallel worker tapes
//!   (`live/execworker.rs`) alike, keyed by the `res_id` map in `ResidencyState::opt_images`.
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

/// Returns the `VKB_OPT_LAYOUT` mode: `3` (default when unset or empty; Phase 3: optimistic
/// `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` eligibility and format lists with **stateless
/// D3D12 barrier transitions** instead of permanent demotion), `0` (`0`/`false`/`off` opt-out;
/// `VK_IMAGE_LAYOUT_GENERAL` everywhere), `1` (Phase 1: eligible non-UAV color render targets only),
/// or `2` (Phase 2: optimistic `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS` targets with lazy
/// one-way demotion). Parsed once; invalid non-empty values warn and keep default `3`.
#[inline]
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = crate::envc!("VKB_OPT_LAYOUT").ok();
        if let Some(v) = raw {
            let trimmed = v.trim();
            if !trimmed.is_empty()
                && !matches!(trimmed, "0" | "1" | "2" | "3")
                && !trimmed.eq_ignore_ascii_case("false")
                && !trimmed.eq_ignore_ascii_case("off")
            {
                eprintln!("vkback: VKB_OPT_LAYOUT={v:?} is not 0|1|2|3: keeping default (3)");
            }
        }
        parse_mode(raw)
    })
}

/// Pure `VKB_OPT_LAYOUT` value parser used by [`mode`] (unit tested without touching the process
/// environment): unset, empty, `"3"`, and unrecognized values select `3` (Phase 3 default); `"2"`
/// and `"1"` select their phases; `"0"`, `"false"`, and `"off"` (ASCII case-insensitive, trimmed)
/// select `0` (the bit-identical `VK_IMAGE_LAYOUT_GENERAL` opt-out path).
#[inline]
pub(crate) fn parse_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("" | "3") => 3,
        Some("2") => 2,
        Some("1") => 1,
        Some("0") => 0,
        Some(s) if s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") => 0,
        Some(_) => 3,
    }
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
/// INVARIANT (#313): `mode == 0` is never eligible. Mode 1 keeps Phase 1's `!allow_uav` gate; modes
/// 2 and 3 are optimistic and admit `desc.flags & 4 != 0` too. All require a non-depth,
/// `ALLOW_RENDER_TARGET` (`desc.flags & 1 != 0`), `!ALLOW_SIMULTANEOUS_ACCESS` (`desc.flags & 0x20 == 0`),
/// non-`texback::wanted` color image with `COLOR_ATTACHMENT` format support and either a non-typeless
/// DXGI format or an sRGB/UNORM-only typeless format (`90 | 92`).
/// Depth, non-RT, simultaneous-access, texback readback maps, and general typeless images must stay
/// in `VK_IMAGE_LAYOUT_GENERAL`.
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
    let simultaneous = (desc.flags & 0x20) != 0;
    allow_rt
        && !simultaneous
        && !crate::texback::wanted(desc)
        && (mode >= 2 || !allow_uav)
        && props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        && (!fmt::is_typeless_dxgi(desc.format) || is_srgb_pair_typeless_dxgi(desc.format))
}

/// One active `mode == 3` optimal-layout resource, keyed by its D3D12 resource id in
/// `ResidencyState::opt_images` and snapshotted into `BackendSnap::opt_images` for the parallel
/// workers (#313).
///
/// INVARIANT (#313): `image`, `mips` and `layers` are exactly the `VkImage`'s creation geometry, so
/// [`d3d_subresource_range`] can decode a legacy single-subresource index without touching the
/// backend's image map on a worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OptImg {
    pub(crate) image: vk::Image,
    pub(crate) mips: u32,
    pub(crate) layers: u32,
}

/// One-way, idempotent demotion of an image's `opt_layout` flag (`true -> false`, mode 2 only).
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

/// Returns `true` for the D3D12 barrier layouts that mean `UNORDERED_ACCESS`.
///
/// INVARIANT (#313): mode 3 maps only `D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS` and its per-queue
/// aliases to `VK_IMAGE_LAYOUT_GENERAL`; every other layout maps to the canonical
/// `SHADER_READ_ONLY_OPTIMAL`. The Windows SDK defines `3` (`UNORDERED_ACCESS`), `20` (`0x14`,
/// `DIRECT_QUEUE_UNORDERED_ACCESS`), and `26` (`0x1a`, `COMPUTE_QUEUE_UNORDERED_ACCESS`).
/// `18` (`0x12`, `DIRECT_QUEUE_COMMON`) and `12` (`0xc`, `VIDEO_DECODE_READ`) must map to
/// canonical resting layout, never UAV.
#[inline]
pub(crate) fn is_d3d_uav_layout(l: u32) -> bool {
    matches!(l, 3 | 20 | 26)
}

/// Decodes one `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (`[IndexOrFirstMipLevel, NumMipLevels, FirstArraySlice, NumArraySlices, FirstPlane, NumPlanes]`)
/// into a colour `VkImageSubresourceRange` for `opt_layout` transitions (#313).
///
/// INVARIANT (#313): `sub[1] == 0` is the legacy single-subresource form, where `sub[0]` is
/// `MipSlice + ArraySlice * MipLevels` (`u32::MAX` = all subresources). Otherwise `sub[0]`/`sub[2]`
/// are the first mip/array slice and `sub[1]`/`sub[3]` their counts (`u32::MAX` = `REMAINING_*`).
/// Depth is never `opt_layout`, so every range uses the colour aspect. The result is clamped only
/// through `mips.max(1)`/`layers.max(1)`: it is a Vulkan range, not a title-memory lookup.
#[inline]
pub(crate) fn d3d_subresource_range(
    sub: &[u32; 6],
    img_mips: u32,
    img_layers: u32,
) -> vk::ImageSubresourceRange {
    let mips = img_mips.max(1);
    let layers = img_layers.max(1);
    let (base_mip, level_count, base_layer, layer_count) = if sub[1] == 0 {
        if sub[0] == u32::MAX {
            (0, vk::REMAINING_MIP_LEVELS, 0, vk::REMAINING_ARRAY_LAYERS)
        } else {
            // Legacy `D3D12CalcSubresource`: array slice = index / mips, mip = index % mips.
            let mip = sub[0] % mips;
            let layer = (sub[0] / mips) % layers;
            (mip, 1, layer, 1)
        }
    } else {
        let level_count = if sub[1] == u32::MAX { vk::REMAINING_MIP_LEVELS } else { sub[1] };
        let layer_count = if sub[3] == u32::MAX { vk::REMAINING_ARRAY_LAYERS } else { sub[3] };
        (sub[0], level_count, sub[2], layer_count)
    };
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(base_mip)
        .level_count(level_count)
        .base_array_layer(base_layer)
        .layer_count(layer_count)
}

/// One stateless `mode == 3` UAV layout transition derived from a D3D12 barrier's layout/state pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UavTransition {
    /// `SHADER_READ_ONLY_OPTIMAL -> GENERAL` (or `UNDEFINED -> GENERAL` after a discard).
    Enter { from_undefined: bool },
    /// `GENERAL -> SHADER_READ_ONLY_OPTIMAL`.
    Exit,
    /// `UNDEFINED -> SHADER_READ_ONLY_OPTIMAL` (canonical restore after a discard).
    Discard,
}

/// Decides the stateless mode 3 transition for one D3D12 Enhanced Barrier `layout: [before, after]`.
///
/// INVARIANT (#313): mode 3 never demotes an image permanently, so its Vulkan layout is a pure
/// function of the D3D12 layout pair: `UNORDERED_ACCESS` is `GENERAL`, every other layout is the
/// canonical `SHADER_READ_ONLY_OPTIMAL`, and `UNDEFINED` discards. Pairs that stay on the same side
/// (including `UNORDERED_ACCESS -> UNORDERED_ACCESS`) need no Vulkan transition.
#[inline]
pub(crate) fn uav_transition(before: u32, after: u32) -> Option<UavTransition> {
    let was_uav = is_d3d_uav_layout(before);
    let is_uav = is_d3d_uav_layout(after);
    match (before == u32::MAX, was_uav, is_uav) {
        (true, _, true) => Some(UavTransition::Enter { from_undefined: true }),
        (true, _, false) => Some(UavTransition::Discard),
        (false, false, true) => Some(UavTransition::Enter { from_undefined: false }),
        (false, true, false) => Some(UavTransition::Exit),
        _ => None,
    }
}

/// Decides the stateless mode 3 transition for one legacy `ResBarrier` state pair
/// (`D3D12_RESOURCE_STATE_UNORDERED_ACCESS = 0x8`); all other states read the image and map to the
/// canonical `SHADER_READ_ONLY_OPTIMAL`.
#[inline]
pub(crate) fn legacy_uav_transition(before: u32, after: u32) -> Option<UavTransition> {
    match (before & 0x8 != 0, after & 0x8 != 0) {
        (false, true) => Some(UavTransition::Enter { from_undefined: false }),
        (true, false) => Some(UavTransition::Exit),
        _ => None,
    }
}

/// `SHADER_READ_ONLY_OPTIMAL -> GENERAL` (or `UNDEFINED -> GENERAL`) for a D3D12 UAV entry.
///
/// INVARIANT (#313): `ALL_COMMANDS` with `MEMORY_READ | MEMORY_WRITE` on both sides makes the
/// transition conservative and totally ordered with every earlier and later command, independent of
/// the epoch barrier that the same D3D12 barrier request already schedules.
#[inline]
pub(crate) fn uav_enter_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    from_undefined: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(if from_undefined {
            vk::PipelineStageFlags2::TOP_OF_PIPE
        } else {
            vk::PipelineStageFlags2::ALL_COMMANDS
        })
        .src_access_mask(if from_undefined {
            vk::AccessFlags2::empty()
        } else {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
        })
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(if from_undefined {
            vk::ImageLayout::UNDEFINED
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        })
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(range)
}

/// `GENERAL -> SHADER_READ_ONLY_OPTIMAL` for a D3D12 UAV exit (`#313` mode 3).
#[inline]
pub(crate) fn uav_exit_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(range)
}

/// `UNDEFINED -> SHADER_READ_ONLY_OPTIMAL` after a D3D12 discard (`layout_before == UNDEFINED`).
///
/// INVARIANT (#313): `UNDEFINED` discards the image's contents, so the source stage is
/// `TOP_OF_PIPE` with no source access (never `MEMORY_READ`, which would be a validation error);
/// the canonical resting layout still has to be restored without a validation error.
#[inline]
pub(crate) fn uav_discard_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .src_access_mask(vk::AccessFlags2::empty())
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(range)
}

/// Builds the `VkImageMemoryBarrier2` for one stateless mode 3 [`UavTransition`].
#[inline]
pub(crate) fn transition_barrier(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    transition: UavTransition,
) -> vk::ImageMemoryBarrier2<'static> {
    match transition {
        UavTransition::Enter { from_undefined } => uav_enter_barrier(image, range, from_undefined),
        UavTransition::Exit => uav_exit_barrier(image, range),
        UavTransition::Discard => uav_discard_barrier(image, range),
    }
}

/// Iterates the `D3D12_TEXTURE_BARRIER` records of a raw `BarrierGroupsFull` payload, yielding
/// `(resource, layout_before, layout_after, subresources)` for each.
///
/// INVARIANT (#313): the parallel worker parses the raw wire bytes exactly like
/// `sync::classify_ebarrier_groups_raw` (64-byte texture records: layouts at 16/20, resource at 24,
/// the six-word subresource range at 32), so a mode 3 list tape emits the same UAV transitions the
/// serial replay does without decoding into a `Vec<BarrierGroup>`.
pub(crate) fn for_each_raw_texture_barrier(
    args: &[u8],
    mut f: impl FnMut(u64, u32, u32, &[u32; 6]),
) {
    let mut a = frame::rd::Rd::new(args);
    let count = a.u32();
    let groups = a.bytes().unwrap_or(&[]);
    let n = (groups.len() / 16).min(count as usize);
    for gi in 0..n {
        let kind = frame::rd::u32_at(groups, gi * 16);
        let b = a.bytes().unwrap_or(&[]);
        if kind != 1 {
            continue;
        }
        for chunk in b.as_chunks::<64>().0 {
            let resource = frame::rd::u64_at(chunk, 24);
            let before = frame::rd::u32_at(chunk, 16);
            let after = frame::rd::u32_at(chunk, 20);
            let mut sub = [0u32; 6];
            for (i, s) in sub.iter_mut().enumerate() {
                *s = frame::rd::u32_at(chunk, 32 + i * 4);
            }
            f(resource, before, after, &sub);
        }
    }
}

/// Mode 3 D3D12 UAV entry transitions emitted since the last telemetry line (`live/present.rs`
/// reads and resets it).
pub(crate) static OPT_UAV_ENTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Mode 3 D3D12 UAV exit transitions emitted since the last telemetry line.
pub(crate) static OPT_UAV_EXIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads and resets both mode 3 transition counters (`live/present.rs`).
#[inline]
pub(crate) fn take_uav_transitions() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (OPT_UAV_ENTER.swap(0, Relaxed), OPT_UAV_EXIT.swap(0, Relaxed))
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

    #[test]
    fn mode_parses_phase_three_and_eligibility_matches_phase_two() {
        // Pure parser: unset/empty/"3"/invalid default to Phase 3; "1"/"2" pick Phases 1/2;
        // "0"/"false"/"off" (trimmed, case-insensitive) opt out to 0.
        assert_eq!(parse_mode(None), 3);
        assert_eq!(parse_mode(Some("")), 3);
        assert_eq!(parse_mode(Some("   ")), 3);
        assert_eq!(parse_mode(Some("3")), 3);
        assert_eq!(parse_mode(Some("2")), 2);
        assert_eq!(parse_mode(Some("2 ")), 2);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some(" 0 ")), 0);
        assert_eq!(parse_mode(Some("false")), 0);
        assert_eq!(parse_mode(Some("OFF")), 0);
        assert_eq!(parse_mode(Some("4")), 3);

        // Mode 3 uses Phase 2's exact eligibility set (non-depth RT, UAV admitted, sRGB-pair
        // typeless only, COLOR_ATTACHMENT feature required).
        let rt_props = vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let hdr_rt = mk_desc(10, 1);
        let uav_rt = mk_desc(10, 1 | 4);
        let rgba_typeless_rt = mk_desc(27, 1);
        let depth = mk_desc(40, 2);
        let simultaneous_rt = mk_desc(10, 1 | 4 | 0x20);
        let mut texback_rt = mk_desc(10, 1 | 4);
        texback_rt.width = 256;
        texback_rt.height = 256;
        for desc in [&hdr_rt, &uav_rt] {
            assert_eq!(
                eligible_with_mode(3, desc, false, rt_props),
                eligible_with_mode(2, desc, false, rt_props)
            );
        }
        assert!(eligible_with_mode(3, &hdr_rt, false, rt_props));
        assert!(eligible_with_mode(3, &uav_rt, false, rt_props));
        assert!(!eligible_with_mode(3, &rgba_typeless_rt, false, rt_props));
        assert!(!eligible_with_mode(3, &depth, true, rt_props));
        assert!(!eligible_with_mode(3, &hdr_rt, false, vk::FormatFeatureFlags::SAMPLED_IMAGE));
        for mode in [1, 2, 3] {
            assert!(!eligible_with_mode(mode, &simultaneous_rt, false, rt_props));
            assert!(!eligible_with_mode(mode, &texback_rt, false, rt_props));
        }
    }

    #[test]
    fn d3d_uav_layouts_are_the_unordered_access_aliases() {
        for uav in [3, 20, 26] {
            assert!(is_d3d_uav_layout(uav), "layout {uav} is UNORDERED_ACCESS");
        }
        for other in [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18, 19, 21, 24, 27, 31, u32::MAX] {
            assert!(!is_d3d_uav_layout(other), "layout {other} is not UNORDERED_ACCESS");
        }
    }

    #[test]
    fn d3d_subresource_range_decodes_legacy_and_enhanced_forms() {
        // `vk::ImageSubresourceRange` has no `PartialEq`; compare its decoded fields instead.
        let assert_range = |r: vk::ImageSubresourceRange, mip, levels, layer, layers| {
            assert_eq!(
                (
                    r.aspect_mask,
                    r.base_mip_level,
                    r.level_count,
                    r.base_array_layer,
                    r.layer_count
                ),
                (vk::ImageAspectFlags::COLOR, mip, levels, layer, layers)
            );
        };

        // Legacy single subresource: index = mip + array * mips (mips 4, layers 3).
        assert_range(d3d_subresource_range(&[0, 0, 0, 0, 0, 0], 4, 3), 0, 1, 0, 1);
        assert_range(d3d_subresource_range(&[5, 0, 0, 0, 0, 0], 4, 3), 1, 1, 1, 1);
        // Legacy ALL_SUBRESOURCES.
        assert_range(
            d3d_subresource_range(&[u32::MAX, 0, 0, 0, 0, 0], 4, 3),
            0, vk::REMAINING_MIP_LEVELS, 0, vk::REMAINING_ARRAY_LAYERS
        );
        // Degenerate creation geometry never divides by zero.
        assert_range(d3d_subresource_range(&[7, 0, 0, 0, 0, 0], 0, 0), 0, 1, 0, 1);

        // Enhanced form: first mip/level count/first layer/layer count.
        assert_range(d3d_subresource_range(&[1, 2, 0, 3, 0, 1], 4, 3), 1, 2, 0, 3);
        assert_range(
            d3d_subresource_range(&[2, u32::MAX, 1, u32::MAX, 0, 1], 4, 3),
            2, vk::REMAINING_MIP_LEVELS, 1, vk::REMAINING_ARRAY_LAYERS
        );
    }

    #[test]
    fn uav_transitions_are_stateless_and_cross_the_uav_layout_only() {
        use UavTransition::*;
        assert_eq!(uav_transition(2, 3), Some(Enter { from_undefined: false }));
        assert_eq!(uav_transition(6, 20), Some(Enter { from_undefined: false }));
        assert_eq!(uav_transition(3, 2), Some(Exit));
        assert_eq!(uav_transition(26, 6), Some(Exit));
        assert_eq!(uav_transition(u32::MAX, 2), Some(Discard));
        assert_eq!(uav_transition(u32::MAX, 3), Some(Enter { from_undefined: true }));
        assert_eq!(uav_transition(2, 6), None);
        assert_eq!(uav_transition(3, 3), None);
        assert_eq!(uav_transition(3, u32::MAX), Some(Exit));

        // Legacy ResBarrier state bits: UNORDERED_ACCESS = 0x8.
        assert_eq!(legacy_uav_transition(0x40, 0x8), Some(Enter { from_undefined: false }));
        assert_eq!(legacy_uav_transition(0, 0x8), Some(Enter { from_undefined: false }));
        assert_eq!(legacy_uav_transition(0x8, 0x40), Some(Exit));
        assert_eq!(legacy_uav_transition(0x40, 0x80), None);
        assert_eq!(legacy_uav_transition(0x8, 0x8), None);
    }

    #[test]
    fn uav_barrier_builders_enter_exit_and_discard_cleanly() {
        let img = vk::Image::from_raw(9);
        let range = d3d_subresource_range(&[1, 2, 0, 1, 0, 0], 4, 3);

        let enter = transition_barrier(img, range, UavTransition::Enter { from_undefined: false });
        assert_eq!(enter.image, img);
        assert_eq!(
            (
                enter.subresource_range.base_mip_level,
                enter.subresource_range.level_count,
                enter.subresource_range.base_array_layer,
                enter.subresource_range.layer_count,
            ),
            (1, 2, 0, 1)
        );
        assert_eq!(enter.old_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(enter.new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(enter.src_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(enter.dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(enter.src_access_mask, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(enter.dst_access_mask, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);

        let exit = transition_barrier(img, range, UavTransition::Exit);
        assert_eq!(exit.old_layout, vk::ImageLayout::GENERAL);
        assert_eq!(exit.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(exit.src_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);

        let discard = transition_barrier(img, range, UavTransition::Discard);
        assert_eq!(discard.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(discard.new_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(discard.src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
        assert!(discard.src_access_mask.is_empty());

        let fresh = transition_barrier(img, range, UavTransition::Enter { from_undefined: true });
        assert_eq!(fresh.old_layout, vk::ImageLayout::UNDEFINED);
        assert_eq!(fresh.new_layout, vk::ImageLayout::GENERAL);
        assert_eq!(fresh.src_stage_mask, vk::PipelineStageFlags2::TOP_OF_PIPE);
        assert!(fresh.src_access_mask.is_empty());
    }

    #[test]
    fn raw_texture_barrier_scan_reads_layouts_resource_and_subresources() {
        fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        let mut meta = Vec::new();
        meta.extend_from_slice(&1u32.to_le_bytes()); // kind = texture group
        meta.extend_from_slice(&1u32.to_le_bytes()); // one barrier
        meta.extend_from_slice(&0u64.to_le_bytes());
        let mut rec = [0u8; 64];
        rec[16..20].copy_from_slice(&2u32.to_le_bytes()); // RENDER_TARGET
        rec[20..24].copy_from_slice(&3u32.to_le_bytes()); // UNORDERED_ACCESS
        rec[24..32].copy_from_slice(&0xabcd_u64.to_le_bytes());
        for (i, s) in [2u32, 1, 0, 1, 0, 0].iter().enumerate() {
            rec[32 + i * 4..36 + i * 4].copy_from_slice(&s.to_le_bytes());
        }
        let mut args = Vec::new();
        args.extend_from_slice(&1u32.to_le_bytes()); // group count
        push_bytes(&mut args, &meta);
        push_bytes(&mut args, &rec);

        let mut seen = None;
        for_each_raw_texture_barrier(&args, |resource, before, after, sub| {
            seen = Some((resource, before, after, *sub));
        });
        assert_eq!(seen, Some((0xabcd, 2, 3, [2, 1, 0, 1, 0, 0])));

        // Non-texture groups are skipped.
        let mut buffer_meta = Vec::new();
        buffer_meta.extend_from_slice(&2u32.to_le_bytes());
        buffer_meta.extend_from_slice(&1u32.to_le_bytes());
        buffer_meta.extend_from_slice(&0u64.to_le_bytes());
        let mut buffer_args = Vec::new();
        buffer_args.extend_from_slice(&1u32.to_le_bytes());
        push_bytes(&mut buffer_args, &buffer_meta);
        push_bytes(&mut buffer_args, &[0u8; 40]);
        let mut any = false;
        for_each_raw_texture_barrier(&buffer_args, |_, _, _, _| any = true);
        assert!(!any);
    }
}

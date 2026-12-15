//! Pure, lock-free descriptor slot planning core (`#185`, `#197`) shared across
//! `live/slotprep.rs`, `live/slots.rs`, `slotwrite.rs`, and `live/execpar.rs`.
//!
//! # Role & Dataflow
//! `slotplan` owns no Vulkan objects, descriptor buffers, or mutable state. Every function is a
//! pure read-only classification or view-key resolution over immutable snapshots:
//! - **Stage C ([`try_cached_blob`])**: Gates [`ViewBlobCache`] ring-buffer blob hits against live
//!   slot hazards (`O5`, `O8`, `O11`, retry backoff, pacing, fresh arena blocks, and `texback`
//!   writeback UAVs).
//! - **Stage D ([`classify_view`])**: Normalizes `frame::views::ViewTable::resolve_ref` into
//!   [`ResolvedPlan`] so parallel slot prep, serial `write_slot`, and Stage 1 purity checks share
//!   one decoding of `NotAView`, `AddrZero`, `BeyondTable`, `BadShape`, `Stale`, inline/table CBVs,
//!   placed/resource buffers, structures, textures, and samplers.
//! - **Stage 1 Purity ([`classify_pure`])**: Evaluates whether a cache-miss descriptor slot can
//!   execute in `live/execpar.rs::slot_slice_pure` without serial fallback.
//! - **Shared RO Helpers**: [`slot_addr_of_heaps`], [`watch_sh_tex_off`], [`clamp_below_base`],
//!   [`view_range_or_clamped`], [`resolve_srv_key`], [`resolve_existing_srv_view`],
//!   [`resolve_existing_uav_view`], [`decode_buf_view`], and [`resolve_placed_tex_id`].
//!
//! # Preserved Obligations
//! - **O1 (`#143`, `#162`)**: 16-bit typed buffer views decode via [`decode_buf_view`] with
//!   `VIEW_RAW_TWIN` bits so immutable `R16*_UINT` companion slots at `index + RAW_TWIN` stay on
//!   the parallel fast path without serial bailouts.
//! - **O2 (`#160`, `#207`)**: `_UNORM`/`_SNORM` 16-bit formats never set `VIEW_RAW_TWIN` in
//!   `entry` (`fmt::view_kind`).
//! - **O5 (`#101`, `#192`)**: Stage C rejects images present in `fresh_images` so fresh-arena
//!   `hold_new_keep_prev` gating runs instead of bypassing `Got::Wait`.
//! - **O8 (`#197`)**: Stage C rejects `srv && uav_image_slots.contains(idx)` (SRV-over-UAV must
//!   null binding 1) and `!srv && texback::wanted` (`uav_image_slots` stays separate from
//!   `read_hooks`).
//! - **O11 (`#201`)**: Stage C rejects active `structure_views` slots and `texback::wanted` UAVs
//!   so RTAS binding 7 cleanup and UAV readback hooks stay intact.
//! - **O12 (`#202`, `#203`)**: `BeyondTable`/`BadShape`/`Stale`/`NotAView` and zero-address or
//!   zero-length views classify as pure fast-null candidates.

use crate::fx::{HashMap, HashSet};
use crate::viewcache::{CachedKind, ViewBlobCache};
use crate::{
    fmt, placed, rtas, slotcache, texback, view_range, viewdesc, Heap, Img, NoRange, ViewKey,
    VulkanBackend,
};
use ash::vk;
use frame::d3d::ResourceDesc;
use frame::views::{ResolvedRef, View, ViewTable, VIEW_TAG};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Maps a flat descriptor slot index back to its guest virtual slot address across `heaps`.
#[inline]
pub(crate) fn slot_addr_of_heaps(heaps: &[(u64, u64, u32)], index: u32) -> Option<u64> {
    heaps.iter().find_map(|&(s, e, base)| {
        (index >= base && u64::from(index - base) < ((e - s) >> 5))
            .then(|| s + u64::from(index - base) * 32)
    })
}

/// Returns `true` when texture shader-watch logging is disabled and parallel/fast texture slot
/// resolution is allowed.
#[inline]
pub(crate) fn watch_sh_tex_off(watch_active: bool) -> bool {
    static WATCH_SH_TEX: OnceLock<bool> = OnceLock::new();
    !watch_active && !*WATCH_SH_TEX.get_or_init(|| crate::envc!("VKB_WATCH_SHADER").is_ok())
}

/// Clamps a `NoRange::BelowBase` view range to `img.base` when top mip levels were dropped
/// by preset configuration (`mip_drop`/`max_tex_dim`/`shadow_scale`, i.e. `first >= held && img.base > held`).
#[inline]
pub(crate) fn clamp_below_base(
    srv: bool,
    desc: &[u32; 10],
    img: &Img,
    held: u32,
) -> Option<(vk::ImageViewType, u32, u32, u32, u32)> {
    let (vty, first, count, vlayer, vlayers) =
        viewdesc::range(srv, desc, img.mips + img.base, img.layers)?;
    if first >= held && img.base > held {
        let end = first.saturating_add(count);
        let clamped_mips = end.saturating_sub(img.base).clamp(1, img.mips);
        Some((vty, 0, clamped_mips, vlayer, vlayers))
    } else {
        None
    }
}

/// Clamps a `NoRange::BelowBase` SRV range to `img.base` even when `first < held` (`#210`), used
/// by `slotwrite` so a resident lower-mip or `64 KiB` tail-mip image stays visible on screen while
/// full-mip creation is paced or waiting for top-mip pages to map.
#[inline]
pub(crate) fn clamp_below_base_any_srv(
    srv: bool,
    desc: &[u32; 10],
    img: &Img,
) -> Option<(vk::ImageViewType, u32, u32, u32, u32)> {
    if !srv {
        return None;
    }
    let (vty, first, count, vlayer, vlayers) =
        viewdesc::range(true, desc, img.mips + img.base, img.layers)?;
    let end = first.saturating_add(count);
    let clamped_mips = end.saturating_sub(img.base).clamp(1, img.mips);
    Some((vty, 0, clamped_mips, vlayer, vlayers))
}

/// Resolves a view's mip/layer range relative to `img.base`, clamping `BelowBase` views when top
/// mips were dropped by preset settings rather than transiently held back by streaming.
#[inline]
pub(crate) fn view_range_or_clamped(
    srv: bool,
    desc: &[u32; 10],
    img: &Img,
    held: u32,
) -> Option<(vk::ImageViewType, u32, u32, u32, u32)> {
    match view_range(srv, desc, img) {
        Ok(r) => Some(r),
        Err(NoRange::BelowBase) => clamp_below_base(srv, desc, img, held),
        Err(NoRange::Dimension) => None,
    }
}

/// Normalized result of resolving a D3D12.X texture view's `ViewKey` and LOD clamp state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TexKeyPlan {
    Ready {
        image: vk::Image,
        depth: bool,
        key: ViewKey,
        clamped_lod: bool,
        transient_below_base: bool,
    },
    BadDimension,
    BelowBase { base: u32, first: u32 },
    ClampedPastLast { clamp_bits: u32, mip: u32, mips: u32, words_past: bool },
}

/// Resolves an image's `ViewKey`, optional preset/transient `BelowBase` clamp, and `min_lod`
/// clamping for both `slotwrite` (`allow_transient_below_base = true`) and parallel workers.
pub(crate) fn resolve_tex_view_key(
    img: &Img,
    srv: bool,
    desc: &[u32; 10],
    held: u32,
    partial_min_lod: &std::collections::HashMap<vk::Image, u32>,
    min_lod_supported: bool,
    allow_transient_below_base: bool,
) -> TexKeyPlan {
    let mut transient_below_base = false;
    let (ty, mut mip, mut mips, layer, layers) = match view_range(srv, desc, img) {
        Ok(r) => r,
        Err(NoRange::Dimension) => return TexKeyPlan::BadDimension,
        Err(NoRange::BelowBase) => {
            if let Some(clamped) = clamp_below_base(srv, desc, img, held) {
                clamped
            } else if allow_transient_below_base
                && let Some(clamped) = clamp_below_base_any_srv(srv, desc, img)
            {
                transient_below_base = true;
                clamped
            } else {
                let first = viewdesc::range(srv, desc, img.mips + img.base, img.layers).map_or(0, |r| r.1);
                return TexKeyPlan::BelowBase { base: img.base, first };
            }
        }
    };
    let vfmt = if desc[0] == 0 || img.depth {
        img.fmt
    } else {
        fmt::dxgi(desc[0], false).map_or(img.fmt, |f| f.0)
    };
    let mut min_lod = 0;
    let mut clamped_lod = false;
    if srv {
        let words_clamp = (viewdesc::srv_min_lod(desc) - img.base as f32).max(0.0);
        let partial_lod = partial_min_lod.get(&img.image).copied().unwrap_or(0) as f32;
        let clamp = (viewdesc::srv_min_lod(desc).max(partial_lod) - img.base as f32).max(0.0);
        if clamp > 0.0 {
            let fixed = |v: f32| (v * 256.0) as i64;
            if fixed(clamp) > fixed((mip + mips).saturating_sub(1) as f32) {
                let words_past = fixed(words_clamp) > fixed((mip + mips).saturating_sub(1) as f32);
                return TexKeyPlan::ClampedPastLast { clamp_bits: clamp.to_bits(), mip, mips, words_past };
            }
            if clamp > mip as f32 {
                clamped_lod = true;
                if min_lod_supported {
                    min_lod = (fixed(clamp) as f32 / 256.0).to_bits();
                } else {
                    let first = clamp as u32;
                    mips -= first - mip;
                    mip = first;
                }
            }
        }
    }
    let key = ViewKey {
        image: img.image,
        ty,
        fmt: vfmt,
        mip,
        mips,
        layer,
        layers,
        min_lod,
        comps: viewdesc::components(srv, desc, img.depth),
    };
    TexKeyPlan::Ready { image: img.image, depth: img.depth, key, clamped_lod, transient_below_base }
}

/// Read-only SRV view key resolution used by both `slotwrite` and parallel slot preparation.
pub(crate) fn resolve_srv_key(
    images: &HashMap<u64, Img>,
    partial_min_lod: &std::collections::HashMap<vk::Image, u32>,
    held_from: &HashMap<u64, u32>,
    min_lod_supported: bool,
    resource: u64,
    desc: &[u32; 10],
) -> Option<(vk::Image, bool, ViewKey, bool)> {
    let &img = images.get(&resource)?;
    let held = held_from.get(&resource).copied().unwrap_or(0);
    match resolve_tex_view_key(&img, true, desc, held, partial_min_lod, min_lod_supported, false) {
        TexKeyPlan::Ready { image, depth, key, clamped_lod, .. } => Some((image, depth, key, clamped_lod)),
        TexKeyPlan::BadDimension | TexKeyPlan::BelowBase { .. } | TexKeyPlan::ClampedPastLast { .. } => None,
    }
}

/// Builds the base [`ViewKey`] for a non-depth UAV image view prior to `uav_key` format promotion.
#[inline]
pub(crate) fn uav_base_key(img: &Img, desc: &[u32; 10], held: u32) -> Option<ViewKey> {
    if img.depth {
        return None;
    }
    let (ty, mip, mips, layer, layers) = view_range_or_clamped(false, desc, img, held)?;
    Some(ViewKey {
        image: img.image,
        ty,
        fmt: img.fmt,
        mip,
        mips,
        layer,
        layers,
        min_lod: 0,
        comps: viewdesc::components(false, desc, img.depth),
    })
}

/// Read-only lookup of an already-created SRV `vk::ImageView` for parallel slot preparation.
#[inline]
pub(crate) fn resolve_existing_srv_view(
    images: &HashMap<u64, Img>,
    views: &HashMap<ViewKey, vk::ImageView>,
    partial_min_lod: &std::collections::HashMap<vk::Image, u32>,
    held_from: &HashMap<u64, u32>,
    min_lod_supported: bool,
    resource: u64,
    desc: &[u32; 10],
) -> Option<(vk::Image, vk::ImageView, bool)> {
    let (image, _depth, key, clamped) = resolve_srv_key(
        images,
        partial_min_lod,
        held_from,
        min_lod_supported,
        resource,
        desc,
    )?;
    let &view = views.get(&key)?;
    Some((image, view, clamped))
}

/// Read-only lookup of an already-created UAV `vk::ImageView` for parallel slot preparation.
#[inline]
pub(crate) fn resolve_existing_uav_view(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    images: &HashMap<u64, Img>,
    views: &HashMap<ViewKey, vk::ImageView>,
    held_from: &HashMap<u64, u32>,
    resource: u64,
    desc: &[u32; 10],
) -> Option<(vk::Image, vk::ImageView)> {
    let &img = images.get(&resource)?;
    let held = held_from.get(&resource).copied().unwrap_or(0);
    let key = uav_base_key(&img, desc, held)?;
    let key = VulkanBackend::uav_key_ro(instance, phys, key, img.fmt, &img.desc)?;
    let &view = views.get(&key)?;
    Some((img.image, view))
}

/// Decoded buffer view address, clamped byte range, stride-table entry, and null/empty status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodedBufView {
    pub(crate) at: u64,
    pub(crate) off: u64,
    pub(crate) len: u64,
    pub(crate) entry: u32,
    pub(crate) texel: Option<(bool, u32)>,
    pub(crate) is_null: bool,
}

/// Decodes explicit buffer view parameters relative to `[base, base + rsize)` without alignment
/// filtering (shared by `bufview::write_buffer_view_at` and [`decode_buf_range`]).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_buf_desc(
    srv: bool,
    format: u32,
    first: u64,
    num: u64,
    stride: u32,
    raw0: bool,
    base: u64,
    rsize: u64,
) -> Option<DecodedBufView> {
    // Format 39 (`R32_TYPELESS`) always reads raw bytes even when the raw flag is clear.
    let raw = raw0 || format == 39;
    let (esize, entry, texel) = if raw {
        (4u64, 1u32, None)
    } else if stride != 0 && format == 0 {
        (u64::from(stride), stride, None)
    } else {
        let b = fmt::dxgi(format, false).map_or(4, |f| f.1);
        (u64::from(b), b | fmt::view_kind(format), Some((srv, format)))
    };
    let off = first.checked_mul(esize)?;
    let at = base.checked_add(off)?;
    let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
    let min_unit = if texel.is_some() { esize } else { 4 };
    let is_null = at == 0 || len < min_unit;
    Some(DecodedBufView { at, off, len, entry, texel, is_null })
}

/// Decodes a D3D12 buffer SRV/UAV 10-word description relative to `[base, base + rsize)`.
#[inline]
pub(crate) fn decode_buf_range(srv: bool, desc: &[u32; 10], base: u64, rsize: u64) -> Option<DecodedBufView> {
    let (first, num, stride, raw0) = viewdesc::buffer(srv, desc);
    decode_buf_desc(srv, desc[0], first, num, stride, raw0, base, rsize)
}

/// Result of [`decode_buf_view`]: `(at, len, entry, texel, is_zero_or_null)` with `texel` the optional `(typed, stride)` shape.
type BufViewPlan = (u64, u64, u32, Option<(bool, u32)>, bool);

/// Decodes a D3D12 buffer SRV/UAV description relative to `[base, base + rsize)` and checks
/// alignment against `view_align` and `texel_align`.
///
/// Returns `Some((at, len, entry, texel, is_zero_or_null))`, or `None` when offset arithmetic
/// overflows or the non-empty buffer view is unaligned (requiring `exact` / serial handling).
#[inline]
pub(crate) fn decode_buf_view(
    srv: bool,
    desc: &[u32; 10],
    base: u64,
    rsize: u64,
    view_align: u64,
    texel_align: u64,
) -> Option<BufViewPlan> {
    let d = decode_buf_range(srv, desc, base, rsize)?;
    if d.is_null {
        return Some((0, 0, 0, None, true));
    }
    // INVARIANT (#143, #162): 16-bit typed buffer views stay on the parallel fast path via
    // immutable R16*_UINT companion descriptors at index + RAW_TWIN; never re-introduce serial bailouts
    // or draw-time dbuf0 rewrites.
    if !crate::bufview::buffer_view_aligned(d.at, d.texel.is_some(), view_align, texel_align) {
        return None;
    }
    Some((d.at, d.len, d.entry, d.texel, false))
}

/// Zeroes stack filler words (`1` and `13`) in a placed-resource description so distinct views over
/// the same placed texture share one identity key (`#185`).
// INVARIANT (#233): placed identity includes both address and normalized ResourceDesc; bare
// address is never a pacing dedup key (same address, different desc is a different texture).
#[inline]
pub(crate) fn normalize_placed_key(resource: &[u32; 14]) -> [u32; 14] {
    let mut key_words = *resource;
    key_words[1] = 0;
    key_words[13] = 0;
    key_words
}

/// Parses a 14-word normalized placed-resource header into a [`ResourceDesc`].
#[inline]
pub(crate) fn parse_placed_desc(key_words: &[u32; 14]) -> Option<ResourceDesc> {
    let mut b = [0u8; 56];
    for (k, w) in key_words.iter().enumerate() {
        b[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    ResourceDesc::parse(&b)
}

/// Returns the first mip requested by a 2D placed SRV (`0` for non-2D or UAV views).
#[inline]
pub(crate) fn placed_first_mip(srv: bool, desc: &[u32; 10]) -> u32 {
    if srv && desc[1] == 4 { desc[4].min(15) } else { 0 }
}

/// Resolves a placed texture view `(address, resource)` to `(id, known_placed, is_target)`.
///
/// Checks render/depth target aliasing via [`placed::alias_at_ro`] before falling back to
/// `placed_ids` (with filler words `1` and `13` zeroed).
#[inline]
pub(crate) fn resolve_placed_tex_id(
    targets_at: &BTreeMap<u64, u64>,
    images: &HashMap<u64, Img>,
    placed_ids: &HashMap<(u64, [u32; 14]), u64>,
    address: u64,
    resource: &[u32; 14],
) -> (Option<u64>, bool, bool) {
    let key_words = normalize_placed_key(resource);
    let alias = if targets_at.contains_key(&address) {
        parse_placed_desc(&key_words).and_then(|rd| placed::alias_at_ro(targets_at, images, address, &rd))
    } else {
        None
    };
    let has_target = targets_at.contains_key(&address);
    let is_target = has_target && alias.is_none();
    let known_placed = alias.is_none();
    let id = alias.or_else(|| placed_ids.get(&(address, key_words)).copied());
    (id, known_placed, is_target)
}

/// Read-only snapshot inputs needed by Stage C ([`try_cached_blob`]) without exposing
/// `live::slotprep` internals across module boundaries.
#[derive(Clone, Copy)]
pub(crate) struct CachedPlanInput<'a> {
    pub(crate) view_cache: &'a ViewBlobCache,
    pub(crate) tex_epoch: u64,
    pub(crate) sampler_epoch: u64,
    pub(crate) gone_ids: &'a HashSet<u64>,
    pub(crate) images: &'a HashMap<u64, Img>,
    pub(crate) read_hooks: &'a slotcache::SlotBits,
    pub(crate) uav_image_slots: &'a slotcache::SlotBits,
    pub(crate) structure_views: &'a std::collections::HashMap<u32, rtas::StructureViewBinding>,
    pub(crate) fresh_images: &'a std::collections::HashMap<vk::Image, u64>,
    pub(crate) paced_set: &'a HashMap<u64, u8>,
    pub(crate) retry_bloom: Option<[u64; 16]>,
    pub(crate) heap_slots: u32,
    pub(crate) strides_cap: u64,
    pub(crate) desc_cnt: [u32; 2],
    pub(crate) fast_aside: bool,
    pub(crate) watch_sh_tex_off: bool,
    pub(crate) sampler_size: u64,
}

/// Stage C: looks up a view-identity cached descriptor blob in [`ViewBlobCache`] if every live
/// slot invariant holds (`O5`, `O8`, `O11`, retry backoff, pacing, and `texback` exclusions).
///
/// For [`CachedKind::Tex`], `idx` must be `Some(idx)` in the view heap; [`CachedKind::Sampler`]
/// only requires `fast_aside && sampler_size > 0` because sampler slots live in `sampler_heaps`.
#[inline]
pub(crate) fn try_cached_blob<'a>(
    input: &CachedPlanInput<'a>,
    addr: u64,
    idx: Option<u32>,
    words: [u32; 3],
) -> Option<&'a CachedKind> {
    if words[0] != VIEW_TAG {
        return None;
    }
    if input
        .retry_bloom
        .is_some_and(|b| crate::backoff::Backoff::bloom_may_contain(&b, addr))
    {
        return None;
    }
    let cached = input.view_cache.lookup(
        words,
        input.tex_epoch,
        input.sampler_epoch,
        input.gone_ids,
    )?;
    match cached {
        CachedKind::Tex { srv, resource, image, .. } => {
            if !input.fast_aside || !input.watch_sh_tex_off {
                return None;
            }
            let idx = idx?;
            if idx >= input.heap_slots
                || u64::from(idx) >= input.strides_cap
                || input.read_hooks.contains(idx)
            {
                return None;
            }
            // INVARIANT (O11): Active RTAS structure views must clear binding 7 via Stage D/serial.
            if !input.structure_views.is_empty() && input.structure_views.contains_key(&idx) {
                return None;
            }
            if idx >= input.desc_cnt[usize::from(!*srv)] {
                return None;
            }
            // INVARIANT (O5): Fresh arena images must go through `hold_new_keep_prev` gating.
            if input.fresh_images.contains_key(image) {
                return None;
            }
            // INVARIANT (O8): SRV-over-UAV must null binding 1 and update `uav_image_slots`.
            if *srv && input.uav_image_slots.contains(idx) {
                return None;
            }
            if !input.paced_set.is_empty() && input.paced_set.contains_key(&addr) {
                return None;
            }
            if *resource != 0 {
                let img = input.images.get(resource)?;
                if img.image != *image {
                    return None;
                }
                // INVARIANT (O8, O11): `texback` UAV slots must install `read_hooks` on the full path.
                if !*srv && texback::wanted(&img.desc) {
                    return None;
                }
            }
            Some(cached)
        }
        CachedKind::Sampler { .. } => {
            (input.fast_aside && input.sampler_size > 0).then_some(cached)
        }
    }
}

/// Unified Stage D classification of a descriptor slot's 3-word view token or owned [`View`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedPlan<'a> {
    NotAView,
    AddrZero { len: u64 },
    BeyondTable,
    BadShape,
    Stale,
    Constant { address: u64, size: u32 },
    PlacedBuf { srv: bool, base: u64, rsize: u64, desc: &'a [u32; 10] },
    PlacedStruct { srv: bool, desc: &'a [u32; 10], at: u64 },
    PlacedTex { srv: bool, address: u64, resource: &'a [u32; 14], desc: &'a [u32; 10] },
    ResourceBuf { srv: bool, resource: u64, desc: &'a [u32; 10] },
    ResourceStruct { srv: bool, desc: &'a [u32; 10], at: u64 },
    ResourceTex { srv: bool, resource: u64, desc: &'a [u32; 10] },
    Sampler { words: [u32; 13] },
    NoDesc,
}

#[inline(always)]
fn classify_placed_view<'a>(
    srv: bool,
    resource: &'a [u32; 14],
    desc: &'a [u32; 10],
    address: u64,
) -> ResolvedPlan<'a> {
    if desc[1] == viewdesc::SRV_STRUCTURE {
        ResolvedPlan::PlacedStruct { srv, desc, at: viewdesc::structure(desc) }
    } else if resource[0] == 1 {
        if address == 0 {
            ResolvedPlan::AddrZero { len: 0 }
        } else {
            let rsize = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
            ResolvedPlan::PlacedBuf { srv, base: address, rsize, desc }
        }
    } else {
        ResolvedPlan::PlacedTex { srv, address, resource, desc }
    }
}

/// INVARIANT (#185): `classify_view` and `classify_owned_view` share identical variant rules across
/// parallel `slotprep`, serial `slotwrite`, and Stage 1 `execpar` so fast/fallback classification
/// never diverges.
#[inline]
pub(crate) fn classify_owned_view<'a>(view: &'a View) -> ResolvedPlan<'a> {
    match view {
        View::Constant { address, size } => {
            if *address == 0 {
                ResolvedPlan::AddrZero { len: u64::from(*size) }
            } else {
                ResolvedPlan::Constant { address: *address, size: *size }
            }
        }
        View::Placed { unordered, resource, desc } => {
            let d10: &'a [u32; 10] = desc[..10].try_into().expect("placed desc has 16 words");
            let address = view.placed_address().unwrap_or(0);
            classify_placed_view(!*unordered, resource, d10, address)
        }
        View::Shader { resource, desc: Some(d) } => classify_resource_view(true, *resource, d),
        View::Unordered { resource, desc: Some(d), .. } => classify_resource_view(false, *resource, d),
        View::Shader { desc: None, .. } | View::Unordered { desc: None, .. } => ResolvedPlan::NoDesc,
        View::Sampler(w) => ResolvedPlan::Sampler { words: *w },
        View::ConsoleSampler(c) => ResolvedPlan::Sampler { words: viewdesc::console_sampler(c) },
    }
}

/// Stage D: resolves `words` against `table` into a canonical [`ResolvedPlan`].
#[inline]
pub(crate) fn classify_view<'a>(table: &'a ViewTable, words: [u32; 3]) -> ResolvedPlan<'a> {
    if words[0] != VIEW_TAG {
        return ResolvedPlan::NotAView;
    }
    match table.resolve_ref(words) {
        ResolvedRef::NotAView(_) => ResolvedPlan::NotAView,
        ResolvedRef::BeyondTable => ResolvedPlan::BeyondTable,
        ResolvedRef::BadShape => ResolvedPlan::BadShape,
        ResolvedRef::Stale => ResolvedPlan::Stale,
        ResolvedRef::Constant { address, size } => {
            if address == 0 {
                ResolvedPlan::AddrZero { len: u64::from(size) }
            } else {
                ResolvedPlan::Constant { address, size }
            }
        }
        ResolvedRef::Placed { unordered, resource, rest, address } => {
            let desc: &'a [u32; 10] = rest[..10].try_into().expect("placed rest has 14 words");
            classify_placed_view(!unordered, resource, desc, address)
        }
        ResolvedRef::Borrowed(view) => classify_owned_view(view),
    }
}

#[inline(always)]
fn classify_resource_view<'a>(srv: bool, resource: u64, desc: &'a [u32; 10]) -> ResolvedPlan<'a> {
    if desc[1] == viewdesc::SRV_STRUCTURE {
        ResolvedPlan::ResourceStruct { srv, desc, at: viewdesc::structure(desc) }
    } else if desc[1] == 1 {
        ResolvedPlan::ResourceBuf { srv, resource, desc }
    } else {
        ResolvedPlan::ResourceTex { srv, resource, desc }
    }
}

/// Read-only snapshot of placed-texture pacing state for parallel workers and Stage 1 purity (#233).
#[derive(Clone, Copy)]
pub(crate) struct PacingSnap<'a> {
    pub(crate) lazy: &'a HashMap<u64, (ResourceDesc, frame::texture::TexKey)>,
    pub(crate) texw: &'a crate::texwatch::TexWatch,
    pub(crate) frame_no: u64,
    pub(crate) index_slots: bool,
    pub(crate) watch_sh_tex_off: bool,
}

/// Pure read-only predicate matching `VulkanBackend::write_paced_missing_slot` (#233):
/// returns `true` when placed SRV `id` for `(address, key_words)` has no resident image,
/// has a matching `lazy` entry, is deferred by the read-only pacing budget at `addr`, and
/// does not qualify for a packed tail fallback (`tail_fallback_first`).
///
/// `lazy_source_gone` (which queries `umem` page residency) and `has_valid_prev`
/// (`pin_prev_srv` / `arena.is_fresh`) are always revalidated on the renderer thread before commit.
// INVARIANT (#233): placed identity includes both address and normalized ResourceDesc; bare
// address is never a pacing dedup key (same address, different desc is a different texture).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn placed_repeat_eligible(
    pacing: &PacingSnap<'_>,
    images: &HashMap<u64, Img>,
    id: u64,
    address: u64,
    key_words: &[u32; 14],
    addr: u64,
    first: u32,
    has_valid_prev: bool,
) -> bool {
    if !pacing.index_slots || !pacing.watch_sh_tex_off || address == 0 || images.contains_key(&id) {
        return false;
    }
    let Some((rd, key)) = pacing.lazy.get(&id) else {
        return false;
    };
    let matches_key = matches!(
        key,
        frame::texture::TexKey::Placed { address: kaddr, desc }
            if (*kaddr == address || *kaddr == 0) && desc == key_words
    );
    if !matches_key {
        return false;
    }
    if !crate::placed::index_placed_defers_ro(pacing.texw, pacing.frame_no, rd, addr) {
        return false;
    }
    let can_tail = pacing.texw.can_make_tail_fallback_ro(pacing.frame_no);
    crate::placed::tail_fallback_first(rd, first, has_valid_prev, can_tail).is_none()
}

/// Read-only snapshot inputs needed by Stage 1 purity classification ([`classify_pure`]).
#[derive(Clone, Copy)]
pub(crate) struct PurePlanInput<'a> {
    pub(crate) table: &'a ViewTable,
    pub(crate) buffers: &'a HashMap<u64, (u64, u64)>,
    pub(crate) gone_ids: &'a HashSet<u64>,
    pub(crate) known: &'a HashSet<u64>,
    pub(crate) placed_ids: &'a HashMap<(u64, [u32; 14]), u64>,
    pub(crate) targets_at: &'a BTreeMap<u64, u64>,
    pub(crate) held_from: &'a HashMap<u64, u32>,
    pub(crate) images: &'a HashMap<u64, Img>,
    pub(crate) sampler_heaps: &'a HashMap<u64, Heap>,
    pub(crate) view_align: u64,
    pub(crate) texel_align: u64,
    pub(crate) pacing: Option<PacingSnap<'a>>,
}

/// Stage 1 purity check for a single cache-miss slot (`live/execpar.rs::slot_slice_pure`).
///
/// Returns `None` if a non-sampler view lacks a valid heap slot index or fails `idx_pure`,
/// `Some(true)` if the slot resolves purely on the parallel path, and `Some(false)` if it
/// requires serial fallback.
#[inline]
pub(crate) fn classify_pure(
    input: &PurePlanInput<'_>,
    addr: u64,
    idx: Option<u32>,
    words: [u32; 3],
    idx_pure: impl FnOnce(u32) -> bool,
    image_pure: impl FnOnce(u64, bool) -> bool,
) -> Option<bool> {
    let plan = classify_view(input.table, words);
    if matches!(plan, ResolvedPlan::Sampler { .. }) {
        let ok = input.sampler_heaps.values().any(|h| {
            h.kind == 1
                && addr >= h.start
                && addr < h.start + u64::from(h.count) * 16
                && (addr - h.start) / 16 < 2048
        });
        return Some(ok);
    }
    let idx = idx?;
    if !idx_pure(idx) {
        return None;
    }
    let pure = match plan {
        ResolvedPlan::NotAView
        | ResolvedPlan::AddrZero { .. }
        | ResolvedPlan::BeyondTable
        | ResolvedPlan::BadShape
        | ResolvedPlan::Stale => true,
        ResolvedPlan::Constant { address, .. } => address % input.view_align == 0,
        ResolvedPlan::PlacedStruct { srv, .. } | ResolvedPlan::ResourceStruct { srv, .. } => srv,
        ResolvedPlan::PlacedBuf { srv, base, rsize, desc } => {
            decode_buf_view(srv, desc, base, rsize, input.view_align, input.texel_align).is_some()
        }
        ResolvedPlan::ResourceBuf { srv, resource, desc } => {
            resource == 0
                || input.gone_ids.contains(&resource)
                || (input.known.contains(&resource)
                    && input.buffers.get(&resource).is_some_and(|&(base, rsize)| {
                        decode_buf_view(srv, desc, base, rsize, input.view_align, input.texel_align)
                            .is_some()
                    }))
        }
        ResolvedPlan::PlacedTex { srv, address, resource, desc } => {
            let (id, known_placed, is_target) = resolve_placed_tex_id(
                input.targets_at,
                input.images,
                input.placed_ids,
                address,
                resource,
            );
            match id {
                Some(pid) => {
                    let first = placed_first_mip(srv, desc);
                    if (!known_placed || !input.held_from.get(&pid).is_some_and(|&h| first < h))
                        && image_pure(pid, srv)
                    {
                        true
                    } else if srv && !is_target && let Some(pacing) = input.pacing {
                        let key_words = normalize_placed_key(resource);
                        // Conservative `has_valid_prev = false`: pure only when even without a
                        // previous SRV no tail fallback would be created on the full path (#233).
                        placed_repeat_eligible(&pacing, input.images, pid, address, &key_words, addr, first, false)
                    } else {
                        false
                    }
                }
                None => false,
            }
        }
        ResolvedPlan::ResourceTex { srv, resource, .. } => {
            resource == 0
                || input.gone_ids.contains(&resource)
                || (input.known.contains(&resource) && image_pure(resource, srv))
        }
        ResolvedPlan::Sampler { .. } => unreachable!(),
        ResolvedPlan::NoDesc => false,
    };
    Some(pure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fx::FxNew;
    use crate::viewcache::Blob;
    use ash::vk::Handle;

    fn const_words(address: u64, size: u32) -> [u32; 3] {
        let code = if size >> 14 == 0 { size } else { (1 << 14) | (size >> 8) };
        let payload = (u64::from(code) << 47) | (address & ((1u64 << 47) - 1));
        let generation = (1u32 << 30) | ((payload >> 32) as u32 & ((1u32 << 30) - 1));
        [VIEW_TAG, payload as u32, generation]
    }

    fn placed_words(shape_id: u64, address: u64) -> [u32; 3] {
        let payload = (shape_id << 40) | (address & ((1u64 << 40) - 1));
        let generation = (2u32 << 30) | ((payload >> 32) as u32 & ((1u32 << 30) - 1));
        [VIEW_TAG, payload as u32, generation]
    }

    fn test_img(handle: u64, width: u64, height: u32, format: u32, flags: u32, base: u32, mips: u32) -> Img {
        Img {
            image: vk::Image::from_raw(handle),
            mem: vk::DeviceMemory::null(),
            desc: ResourceDesc {
                dimension: 3,
                alignment: 0,
                width,
                height,
                depth_or_array: 1,
                mips: (mips + base) as u16,
                format,
                samples: 1,
                quality: 0,
                layout: 0,
                flags,
            },
            fmt: fmt::dxgi(format, false).map_or(vk::Format::R8G8B8A8_UNORM, |f| f.0),
            bpp: fmt::dxgi(format, false).map_or(4, |f| f.1),
            layers: 1,
            mips,
            depth: false,
            base,
            host_transfer: false,
            opt_layout: false,
        }
    }

    fn placed_tex_resource(width: u64, height: u32, format: u32, flags: u32) -> [u32; 14] {
        let mut w = [0u32; 14];
        w[0] = 3; // Texture2D
        w[4] = width as u32;
        w[5] = (width >> 32) as u32;
        w[6] = height;
        w[7] = 1 | (1 << 16); // depth_or_array=1, mips=1
        w[8] = format;
        w[9] = 1; // samples=1
        w[12] = flags;
        w
    }

    #[test]
    fn classify_view_covers_all_descriptor_variants() {
        let mut table = ViewTable::default();
        // 0: table CBV, 1: table zero-CBV, 2: SRV buf, 3: UAV buf, 4: SRV struct,
        // 5: UAV struct, 6: SRV tex, 7: UAV tex, 8: Sampler, 9: ConsoleSampler, 10: no desc
        table.entries.push((View::Constant { address: 0x2000, size: 256 }, 1));
        table.entries.push((View::Constant { address: 0, size: 512 }, 1));
        let buf_desc = [28, 1, 0, 0, 0, 0, 16, 0, 0, 0];
        let struct_desc = [0, viewdesc::SRV_STRUCTURE, 0, 0, 0x8000, 1, 0, 0, 0, 0];
        let tex_desc = [28, 4, 5768, 0, 0, u32::MAX, 0, 0, 0, 0];
        table.entries.push((View::Shader { resource: 10, desc: Some(buf_desc) }, 2));
        table.entries.push((View::Unordered { resource: 11, counter: 0, desc: Some(buf_desc) }, 3));
        table.entries.push((View::Shader { resource: 0, desc: Some(struct_desc) }, 4));
        table.entries.push((View::Unordered { resource: 0, counter: 0, desc: Some(struct_desc) }, 5));
        table.entries.push((View::Shader { resource: 12, desc: Some(tex_desc) }, 6));
        table.entries.push((View::Unordered { resource: 13, counter: 0, desc: Some(tex_desc) }, 7));
        table.entries.push((View::Sampler([1; 13]), 8));
        table.entries.push((View::ConsoleSampler([0; 27]), 9));
        table.entries.push((View::Shader { resource: 14, desc: None }, 10));

        // Shapes: 0 = placed buf, 1 = placed tex, 2 = placed struct
        let mut p_buf_res = [0u32; 14];
        p_buf_res[0] = 1;
        p_buf_res[4] = 1024;
        let mut p_buf_rest = [0u32; 14];
        p_buf_rest[..10].copy_from_slice(&buf_desc);
        table.shapes.push((false, p_buf_res, p_buf_rest));

        let p_tex_res = placed_tex_resource(64, 64, 28, 0);
        let mut p_tex_rest = [0u32; 14];
        p_tex_rest[..10].copy_from_slice(&tex_desc);
        table.shapes.push((true, p_tex_res, p_tex_rest));

        let mut p_struct_rest = [0u32; 14];
        p_struct_rest[..10].copy_from_slice(&struct_desc);
        table.shapes.push((false, [0; 14], p_struct_rest));

        assert_eq!(classify_view(&table, [0, 0, 0]), ResolvedPlan::NotAView);
        assert_eq!(classify_view(&table, [VIEW_TAG, 99, 1]), ResolvedPlan::BeyondTable);
        assert_eq!(classify_view(&table, [VIEW_TAG, 0, 99]), ResolvedPlan::Stale);
        assert_eq!(classify_view(&table, placed_words(99, 0x1000)), ResolvedPlan::BadShape);
        assert_eq!(classify_view(&table, const_words(0, 512)), ResolvedPlan::AddrZero { len: 512 });
        assert_eq!(classify_view(&table, const_words(0x4000, 256)), ResolvedPlan::Constant { address: 0x4000, size: 256 });
        assert_eq!(classify_view(&table, [VIEW_TAG, 0, 1]), ResolvedPlan::Constant { address: 0x2000, size: 256 });
        assert_eq!(classify_view(&table, [VIEW_TAG, 1, 1]), ResolvedPlan::AddrZero { len: 512 });
        assert_eq!(classify_view(&table, placed_words(0, 0)), ResolvedPlan::AddrZero { len: 0 });
        assert!(matches!(classify_view(&table, placed_words(0, 0x8000)), ResolvedPlan::PlacedBuf { srv: true, base: 0x8000, rsize: 1024, .. }));
        assert!(matches!(classify_view(&table, placed_words(1, 0x9000)), ResolvedPlan::PlacedTex { srv: false, address: 0x9000, .. }));
        assert_eq!(classify_view(&table, placed_words(2, 0x1000)), ResolvedPlan::PlacedStruct { srv: true, desc: table.shapes[2].2[..10].try_into().unwrap(), at: 0x1_0000_8000 });
        assert!(matches!(classify_view(&table, [VIEW_TAG, 2, 2]), ResolvedPlan::ResourceBuf { srv: true, resource: 10, .. }));
        assert!(matches!(classify_view(&table, [VIEW_TAG, 3, 3]), ResolvedPlan::ResourceBuf { srv: false, resource: 11, .. }));
        assert!(matches!(classify_view(&table, [VIEW_TAG, 4, 4]), ResolvedPlan::ResourceStruct { srv: true, at: 0x1_0000_8000, .. }));
        assert!(matches!(classify_view(&table, [VIEW_TAG, 5, 5]), ResolvedPlan::ResourceStruct { srv: false, .. }));
        assert!(matches!(classify_view(&table, [VIEW_TAG, 6, 6]), ResolvedPlan::ResourceTex { srv: true, resource: 12, .. }));
        assert!(matches!(classify_view(&table, [VIEW_TAG, 7, 7]), ResolvedPlan::ResourceTex { srv: false, resource: 13, .. }));
        assert_eq!(classify_view(&table, [VIEW_TAG, 8, 8]), ResolvedPlan::Sampler { words: [1; 13] });
        assert!(matches!(classify_view(&table, [VIEW_TAG, 9, 9]), ResolvedPlan::Sampler { .. }));
        assert_eq!(classify_view(&table, [VIEW_TAG, 10, 10]), ResolvedPlan::NoDesc);
    }

    #[test]
    fn decode_buf_view_preserves_o1_o2_raw_twin_and_first_element() {
        // O1: 16-bit FLOAT/UINT/SINT buffer views stay fast with VIEW_RAW_TWIN set.
        for f in [10u32, 12, 14, 34, 36, 38, 54, 57, 59] {
            let desc = [f, 1, 0, 0, 0, 0, 16, 0, 0, 0];
            let (at, len, entry, texel, zero) = decode_buf_view(true, &desc, 0x1000, 1024, 16, 16).unwrap();
            assert!(!zero);
            assert_eq!(at, 0x1000);
            assert!(len > 0);
            assert_ne!(entry & fmt::VIEW_RAW_TWIN, 0, "format {f} must set VIEW_RAW_TWIN (O1)");
            assert_eq!(texel, Some((true, f)));
        }
        // O2: 16-bit _UNORM/_SNORM must never set VIEW_RAW_TWIN.
        for f in [11u32, 13, 35, 37, 56, 58] {
            let desc = [f, 1, 0, 0, 0, 0, 16, 0, 0, 0];
            let (_, _, entry, texel, zero) = decode_buf_view(true, &desc, 0x1000, 1024, 16, 16).unwrap();
            assert!(!zero);
            assert_eq!(entry & fmt::VIEW_RAW_TWIN, 0, "norm format {f} must not set VIEW_RAW_TWIN (O2)");
            assert_eq!(texel, Some((true, f)));
        }
        // UAV raw DXGI 39 buffer view (UAV union starts at word 2: num at word 4, flags at word 8).
        let uav_raw_desc = [39u32, 1, 0, 0, 16, 0, 0, 0, 1, 0];
        let (at, len, entry, texel, zero) = decode_buf_view(false, &uav_raw_desc, 0x2000, 1024, 16, 16).unwrap();
        assert!(!zero);
        assert_eq!((at, len, entry, texel), (0x2000, 64, 1, None));
        // FirstElement != 0 shifts byte address and checks texel alignment.
        let desc_first3 = [10u32, 1, 0, 0, 3, 0, 4, 0, 0, 0]; // FirstElement=3, Num=4, 8B/elem -> off=24
        assert_eq!(decode_buf_view(true, &desc_first3, 0x1000, 1024, 16, 16), None);
        let desc_first4 = [10u32, 1, 0, 0, 4, 0, 4, 0, 0, 0]; // FirstElement=4 -> off=32
        let (at, len, _, _, zero) = decode_buf_view(true, &desc_first4, 0x1000, 1024, 16, 16).unwrap();
        assert!(!zero);
        assert_eq!((at, len), (0x1020, 32));
        // O12: 0-length buffer view fast-nulls.
        let desc_empty = [10u32, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(decode_buf_view(true, &desc_empty, 0x1004, 1024, 16, 16), Some((0, 0, 0, None, true)));
    }

    #[test]
    fn try_cached_blob_enforces_stage_c_obligations() {
        let mut cache = ViewBlobCache::new();
        let gone = HashSet::new();
        let mut images = HashMap::new();
        let img_handle = vk::Image::from_raw(777);
        images.insert(50, test_img(777, 128, 128, 28, 0, 0, 1));
        // 256x256 DXGI 41 (R32_FLOAT) with UAV flag triggers texback::wanted().
        let tb_handle = vk::Image::from_raw(888);
        images.insert(51, test_img(888, 256, 256, 41, 4, 0, 1));
        let srv_words = [VIEW_TAG, 1, 1];
        let uav_tb_words = [VIEW_TAG, 2, 1];
        let samp_words = [VIEW_TAG, 3, 1];
        cache.insert_tex(srv_words, 1, true, 50, img_handle, Blob::new(32), false);
        cache.insert_tex(uav_tb_words, 1, false, 51, tb_handle, Blob::new(32), false);
        cache.insert_sampler(samp_words, 1, Blob::new(32));

        let read_hooks = slotcache::SlotBits::new(64);
        let mut uav_image_slots = slotcache::SlotBits::new(64);
        let mut structure_views = std::collections::HashMap::new();
        let mut fresh_images = std::collections::HashMap::new();
        let mut paced_set = HashMap::default();
        #[allow(clippy::too_many_arguments)]
        fn mk<'a>(
            cache: &'a ViewBlobCache,
            gone: &'a HashSet<u64>,
            images: &'a HashMap<u64, Img>,
            read_hooks: &'a slotcache::SlotBits,
            uav: &'a slotcache::SlotBits,
            sv: &'a std::collections::HashMap<u32, rtas::StructureViewBinding>,
            fresh: &'a std::collections::HashMap<vk::Image, u64>,
            paced: &'a HashMap<u64, u8>,
            bloom: Option<[u64; 16]>,
        ) -> CachedPlanInput<'a> {
            CachedPlanInput {
                view_cache: cache,
                tex_epoch: 1,
                sampler_epoch: 1,
                gone_ids: gone,
                images,
                read_hooks,
                uav_image_slots: uav,
                structure_views: sv,
                fresh_images: fresh,
                paced_set: paced,
                retry_bloom: bloom,
                heap_slots: 64,
                strides_cap: 64,
                desc_cnt: [64, 64],
                fast_aside: true,
                watch_sh_tex_off: true,
                sampler_size: 32,
            }
        }

        // Clean hits (Tex + Sampler even when Sampler has no view-heap idx).
        let clean = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(matches!(try_cached_blob(&clean, 0x1000, Some(5), srv_words), Some(CachedKind::Tex { resource: 50, .. })));
        assert!(matches!(try_cached_blob(&clean, 0x2000, None, samp_words), Some(CachedKind::Sampler { .. })));

        // O5: fresh_images reject.
        fresh_images.insert(img_handle, 10);
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(try_cached_blob(&input, 0x1000, Some(5), srv_words).is_none());
        fresh_images.clear();

        // O11: structure_views reject.
        structure_views.insert(5, rtas::StructureViewBinding { slot: 5, guest_va: 0x9000, last_seen_frame: 1, tlas_device_address: 1 });
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(try_cached_blob(&input, 0x1000, Some(5), srv_words).is_none());
        structure_views.clear();

        // O8: uav_image_slots SRV-over-UAV reject.
        uav_image_slots.insert(5);
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(try_cached_blob(&input, 0x1000, Some(5), srv_words).is_none());
        uav_image_slots = slotcache::SlotBits::new(64);

        // O8 / O11: texback-wanted UAV reject.
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(try_cached_blob(&input, 0x1000, Some(6), uav_tb_words).is_none());

        // paced_set reject.
        paced_set.insert(0x1000, 3);
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, None);
        assert!(try_cached_blob(&input, 0x1000, Some(5), srv_words).is_none());
        paced_set.clear();

        // retry_bloom reject.
        let mut backoff = crate::backoff::Backoff::default();
        backoff.failed(0x1000);
        let input = mk(&cache, &gone, &images, &read_hooks, &uav_image_slots, &structure_views, &fresh_images, &paced_set, backoff.bloom_snapshot());
        assert!(try_cached_blob(&input, 0x1000, Some(5), srv_words).is_none());
    }

    #[test]
    fn classify_pure_matches_stage1_rules() {
        let mut table = ViewTable::default();
        let f16_desc = [10u32, 1, 0, 0, 0, 0, 16, 0, 0, 0];
        let struct_desc = [0, viewdesc::SRV_STRUCTURE, 0, 0, 0x8000, 1, 0, 0, 0, 0];
        let tex_desc = [28, 4, 5768, 0, 0, u32::MAX, 0, 0, 0, 0];
        table.entries.push((View::Shader { resource: 1, desc: Some(f16_desc) }, 1)); // 0
        table.entries.push((View::Shader { resource: 0, desc: Some(struct_desc) }, 1)); // 1
        table.entries.push((View::Unordered { resource: 0, counter: 0, desc: Some(struct_desc) }, 1)); // 2
        table.entries.push((View::Shader { resource: 2, desc: Some(tex_desc) }, 1)); // 3
        table.entries.push((View::Sampler([0; 13]), 1)); // 4

        let mut p_buf_res = [0u32; 14];
        p_buf_res[0] = 1;
        p_buf_res[4] = 1024;
        let mut p_buf_rest = [0u32; 14];
        p_buf_rest[..10].copy_from_slice(&f16_desc);
        table.shapes.push((false, p_buf_res, p_buf_rest)); // shape 0
        let p_tex_res = placed_tex_resource(64, 64, 28, 0);
        let mut p_tex_rest = [0u32; 14];
        p_tex_rest[..10].copy_from_slice(&tex_desc);
        table.shapes.push((false, p_tex_res, p_tex_rest)); // shape 1

        let mut buffers = HashMap::new();
        buffers.insert(1, (0x4000, 1024));
        let gone_ids = HashSet::new();
        let mut known = HashSet::new();
        known.insert(1);
        known.insert(2);
        let mut placed_ids = HashMap::new();
        let mut key_words = p_tex_res;
        key_words[1] = 0;
        key_words[13] = 0;
        placed_ids.insert((0x9000, key_words), 99);
        let mut targets_at = BTreeMap::new();
        targets_at.insert(0xA000, 100);
        let mut held_from = HashMap::new();
        held_from.insert(99, 2);
        let mut images = HashMap::new();
        images.insert(2, test_img(2, 64, 64, 28, 0, 0, 1));
        images.insert(99, test_img(99, 64, 64, 28, 0, 2, 1));
        images.insert(100, test_img(100, 64, 64, 28, 1, 0, 1));
        let mut sampler_heaps = HashMap::new();
        sampler_heaps.insert(1, Heap { kind: 1, start: 0x50000, count: 64, base: 0 });

        let input = PurePlanInput {
            table: &table,
            buffers: &buffers,
            gone_ids: &gone_ids,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            sampler_heaps: &sampler_heaps,
            view_align: 16,
            texel_align: 16,
            pacing: None,
        };

        assert_eq!(classify_pure(&input, 0x1000, Some(0), [0, 0, 0], |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 99, 1], |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 0, 1], |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 1, 1], |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 2, 1], |_| true, |_, _| true), Some(false));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 3, 1], |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), [VIEW_TAG, 3, 1], |_| true, |_, _| false), Some(false));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), placed_words(0, 0x4000), |_| true, |_, _| true), Some(true));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), placed_words(0, 0x4004), |_| true, |_, _| true), Some(false));
        // PlacedTex held_from=2 with view first=0 (<2) rejects as impure; alias target at 0xA000 is pure.
        assert_eq!(classify_pure(&input, 0x1000, Some(0), placed_words(1, 0x9000), |_| true, |_, _| true), Some(false));
        assert_eq!(classify_pure(&input, 0x1000, Some(0), placed_words(1, 0xA000), |_| true, |id, _| id == 100), Some(true));
        assert_eq!(classify_pure(&input, 0x50020, None, [VIEW_TAG, 4, 1], |_| false, |_, _| false), Some(true));
        assert_eq!(classify_pure(&input, 0x60000, None, [VIEW_TAG, 4, 1], |_| false, |_, _| false), Some(false));
        assert_eq!(classify_pure(&input, 0x1000, None, [VIEW_TAG, 0, 1], |_| true, |_, _| true), None);
    }

    #[test]
    fn slot_addr_of_heaps_and_view_range_clamping_work() {
        let heaps = [(0x1000_0000, 0x1000_0800, 0), (0x7000_0000, 0x7000_0400, 1024)];
        assert_eq!(slot_addr_of_heaps(&heaps, 5), Some(0x1000_0000 + 5 * 32));
        assert_eq!(slot_addr_of_heaps(&heaps, 1029), Some(0x7000_0000 + 5 * 32));
        assert_eq!(slot_addr_of_heaps(&heaps, 64), None);

        let img = test_img(1, 256, 256, 28, 0, 2, 6);
        let desc = [28, 4, 0, 0, 0, u32::MAX, 0, 0, 0, 0];
        assert_eq!(view_range_or_clamped(true, &desc, &img, 0), Some((vk::ImageViewType::TYPE_2D, 0, 6, 0, 1)));
        assert_eq!(view_range_or_clamped(true, &desc, &img, 2), None);
    }

    #[test]
    fn classify_owned_view_matches_classify_view_across_variants() {
        let mut table = ViewTable::default();
        let mut raw_desc = [0u32; 10];
        raw_desc[1] = 1;
        raw_desc[4] = 0;
        raw_desc[5] = 8;
        let placed_res = placed_tex_resource(64, 64, 28, 0);
        let mut placed_tex_desc = [0u32; 16];
        placed_tex_desc[1] = 4;
        placed_tex_desc[10] = 0x9000;

        let owned = [
            View::Constant { address: 0, size: 64 },
            View::Constant { address: 0x3000, size: 128 },
            View::Shader { resource: 7, desc: Some(raw_desc) },
            View::Shader { resource: 7, desc: None },
            View::Unordered { resource: 9, counter: 0, desc: Some(raw_desc) },
            View::Sampler([1; 13]),
        ];
        table.entries = owned.iter().cloned().map(|v| (v, 1u32)).collect();
        for (i, v) in owned.iter().enumerate() {
            assert_eq!(
                classify_owned_view(v),
                classify_view(&table, [VIEW_TAG, i as u32, 1]),
                "variant {i} diverged between classify_owned_view and classify_view",
            );
        }

        // Placed views resolve via `table.shapes` in `classify_view` and directly in `classify_owned_view`.
        table.shapes.push((false, placed_res, placed_tex_desc[..14].try_into().unwrap()));
        let owned_placed = View::Placed { unordered: false, resource: placed_res, desc: placed_tex_desc };
        let pw = placed_words(0, 0x9000);
        assert_eq!(classify_owned_view(&owned_placed), classify_view(&table, pw));
    }

    #[test]
    fn decode_buf_desc_handles_typeless_raw_and_overflow() {
        // R32_TYPELESS (fmt 39) upgrades to raw 4-byte stride even when raw0=false.
        let typeless = decode_buf_desc(true, 39, 2, 4, 0, false, 0x2000, 64).unwrap();
        assert_eq!((typeless.at, typeless.off, typeless.len, typeless.entry, typeless.texel, typeless.is_null), (0x2008, 8, 16, 1, None, false));

        // 16-bit typed format preserves texel tuple and RAW_TWIN stride bits.
        let f16 = decode_buf_desc(true, 10, 1, 2, 0, false, 0x2000, 64).unwrap();
        assert_eq!((f16.at, f16.len, f16.texel, f16.is_null), (0x2008, 16, Some((true, 10)), false));
        assert_ne!(f16.entry & fmt::VIEW_RAW_TWIN, 0);

        // Zero address or below-min-unit range marks null; offset overflow returns None.
        assert!(decode_buf_desc(true, 39, 0, 1, 0, true, 0, 64).unwrap().is_null);
        assert!(decode_buf_desc(true, 10, 0, 0, 0, false, 0x2000, 4).unwrap().is_null);
        assert!(decode_buf_desc(true, 0, u64::MAX, 1, 8, false, 0x1000, 64).is_none());
    }

    #[test]
    fn resolve_tex_view_key_covers_preset_transient_and_lod_clamps() {
        let img = test_img(1, 256, 256, 28, 0, 2, 6);
        let desc = [28, 4, 0, 0, 0, u32::MAX, 0, 0, 0, 0];
        let mut pml = std::collections::HashMap::new();

        // Preset mip drop (`held=0, img.base=2`) resolves Ready cleanly on both paths.
        assert!(matches!(
            resolve_tex_view_key(&img, true, &desc, 0, &pml, true, false),
            TexKeyPlan::Ready { transient_below_base: false, clamped_lod: false, .. }
        ));
        // Transient `held_from=2`: rejected when !allow_transient_below_base, clamped when allowed.
        assert_eq!(
            resolve_tex_view_key(&img, true, &desc, 2, &pml, true, false),
            TexKeyPlan::BelowBase { base: 2, first: 0 },
        );
        assert!(matches!(
            resolve_tex_view_key(&img, true, &desc, 2, &pml, true, true),
            TexKeyPlan::Ready { transient_below_base: true, .. }
        ));
        // `partial_min_lod` past last mip returns ClampedPastLast with words_past=false -> Exit::Retry.
        pml.insert(img.image, 12);
        assert!(matches!(
            resolve_tex_view_key(&img, true, &desc, 0, &pml, true, false),
            TexKeyPlan::ClampedPastLast { words_past: false, .. }
        ));
    }

    #[test]
    fn paced_batch_key_is_address_plus_normalized_desc_233() {
        let mut lut = [0u32; 14];
        lut[0] = 2; // 1D
        lut[1] = 0xDEAD_BEEF; // stack filler word 1
        lut[4] = 13;
        lut[6] = 1;
        lut[13] = 0xCAFE_BABE; // stack filler word 13

        let mut lut_same = lut;
        lut_same[1] = 0x1111_2222;
        lut_same[13] = 0x3333_4444;

        let mut tex2d = [0u32; 14];
        tex2d[0] = 3; // 2D
        tex2d[4] = 256;
        tex2d[6] = 256;

        let addr = 0x4000_0000u64;
        let k1 = (addr, normalize_placed_key(&lut));
        let k2 = (addr, normalize_placed_key(&lut_same));
        let k3 = (addr, normalize_placed_key(&tex2d));
        assert_eq!(k1, k2, "filler words [1] and [13] normalize to the same key");
        assert_ne!(k1, k3, "same address with different ResourceDesc must be a distinct key");

        let mut map = HashMap::new();
        map.insert(k1, 1u32);
        assert_eq!(map.get(&k2), Some(&1));
        assert_eq!(map.get(&k3), None, "different desc at same address must not hit");
    }

    #[test]
    fn classify_pure_accepts_paced_placed_repeat_233() {
        let mut table = ViewTable::default();
        let res_256 = placed_tex_resource(256, 256, 28, 0);
        let srv_desc = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&srv_desc);
        table.shapes.push((false, res_256, rest)); // shape 0: placed SRV
        table.shapes.push((true, res_256, rest)); // shape 1: placed UAV

        let key = normalize_placed_key(&res_256);
        let rd = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 0 };
        let pid = 0x8000_0000_0000_0007u64;
        let mut placed_ids = HashMap::new();
        placed_ids.insert((0x9000, key), pid);
        let mut lazy = HashMap::new();
        lazy.insert(pid, (rd, frame::texture::TexKey::Placed { address: 0x9000, desc: key }));

        let mut texw = crate::texwatch::TexWatch::default();
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            texw.index_placed_record(5, 0);
        }

        let buffers = HashMap::new();
        let gone_ids = HashSet::new();
        let known = HashSet::new();
        let targets_at = BTreeMap::new();
        let held_from = HashMap::new();
        let images = HashMap::new();
        let sampler_heaps = HashMap::new();

        let check = |index_slots: bool, frame_no: u64, tw: &crate::texwatch::TexWatch, words: [u32; 3]| {
            let input = PurePlanInput {
                table: &table,
                buffers: &buffers,
                gone_ids: &gone_ids,
                known: &known,
                placed_ids: &placed_ids,
                targets_at: &targets_at,
                held_from: &held_from,
                images: &images,
                sampler_heaps: &sampler_heaps,
                view_align: 16,
                texel_align: 16,
                pacing: Some(PacingSnap { lazy: &lazy, texw: tw, frame_no, index_slots, watch_sh_tex_off: true }),
            };
            classify_pure(&input, 0x1000, Some(0), words, |_| true, |_, _| false)
        };

        // Paced placed SRV during index_slots over budget is pure.
        assert_eq!(check(true, 5, &texw, placed_words(0, 0x9000)), Some(true));
        // Outside index_slots, under budget (frame 6), or UAV -> impure.
        assert_eq!(check(false, 5, &texw, placed_words(0, 0x9000)), Some(false));
        assert_eq!(check(true, 6, &texw, placed_words(0, 0x9000)), Some(false));
        assert_eq!(check(true, 5, &texw, placed_words(1, 0x9000)), Some(false));

        // Active-root headroom -> impure (must run full path).
        let mut texw_active = crate::texwatch::TexWatch::default();
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            texw_active.index_placed_record(5, 0);
        }
        texw_active.active_root_ranges.push((0x1000, 0x2000));
        assert_eq!(check(true, 5, &texw_active, placed_words(0, 0x9000)), Some(false));
    }
}

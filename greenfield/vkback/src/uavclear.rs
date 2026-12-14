//! `ClearUnorderedAccessViewUint` / `ClearUnorderedAccessViewFloat` (#213).
//!
//! ## Ownership & threading
//! - [`VulkanBackend::plan_uav_clear`] resolves a clear into a [`UavPlan`] on whichever thread owns
//!   the backend: the serial replay (`Backend::clear_uav`, [`VulkanBackend::clear_unordered`]) and
//!   `live/execpar.rs` Stage 1, which stores the plan in `PreClearCall::uav` for the Stage 2 worker
//!   (`execworker/draw.rs::clear_uav`) to tape. Both emit the same two commands: `vkCmdClearColorImage`
//!   / `vkCmdClearAttachments` for images and `vkCmdFillBuffer` for buffers, after `pre_op("op: copy")`
//!   (a transfer write: a full epoch barrier before it, as for copies).
//! - `plan_uav_clear` also runs the one-way Phase 2 demotion (`optdemote.rs`) for an
//!   `UavPlan::Image` (`#313`): during Stage 1 it only flags `SyncState::opt_demote_deferred` so the
//!   list replays serially and the `SHADER_READ_ONLY_OPTIMAL -> GENERAL` barrier is recorded in
//!   Execute order; on the serial path it emits the barrier right there. Mode 3 never demotes: the
//!   preceding D3D12 `UNORDERED_ACCESS` barrier already moved the image, so the clear records in
//!   `GENERAL` and the image keeps its `opt_layout` status for the following barrier to restore.
//! - Pure value conversion ([`image_value`], [`buffer_pattern`]) has no Vulkan state and is unit tested.
//!
//! ## Dataflow
//! The PE side (`boxon-gpu-vk` `list.rs::clear_uav`) sends the descriptor slot's three words with the
//! call. vkback resolves them through the view table (`Live::uav`) and classifies the view with
//! `slotplan::classify_owned_view`, the same decoding a dispatch's slot reads use:
//! - texture view (`ResourceTex`, or `PlacedTex` through `slotplan::resolve_placed_tex_id`): the image
//!   of the view's mip and array range (`view_range`); 3D views clear the whole mip;
//! - buffer view (`ResourceBuf`, `PlacedBuf`): the view's byte range (`slotplan::decode_buf_range`).
//!
//! ## What is cleared and how
//! - Uint: the title's four words are the view format's raw channel bits (masked to the channel width);
//!   Float: converted per channel as the format stores (unorm/snorm rounded and clamped, 16-bit float
//!   narrowed). Image values are the same bits read back in the image's format ([`image_value`]).
//! - Images: whole mip/layer range with `vkCmdClearColorImage`; with rectangles, only for images that
//!   are also render targets (`ALLOW_RENDER_TARGET`), through `clear::clear_rects` as `ClearRenderTargetView`
//!   does; rectangles on other images are not cleared (noted).
//! - Buffers: `vkCmdFillBuffer` of a 4-byte pattern over the view's range (rectangles are element
//!   ranges `[left, right)`, rows ignored). Raw and structured views fill with word 0.
//!
//! Not handled (noted as `uav clear: ...`, nothing written): formats outside [`layout`] (3-channel,
//! packed, BGRA, sRGB, block compressed), depth images, typed buffer elements of 8/16 bytes whose words
//! differ, ranges not 4-byte aligned (the tail below 4 bytes of a range is left), placed texture views
//! whose image does not exist yet (it is made from title memory when first bound), and 3D views of
//! a slice range (the whole mip is cleared).

use crate::*;
use frame::backend::UavRef;
use frame::d3d::Rect;
use frame::views::Resolved;

/// How a channel's bits are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
}

/// A format of 1-4 equal-width channels in R, G, B, A order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) chans: u32,
    pub(crate) bits: u32,
    pub(crate) class: Class,
}

impl Layout {
    fn mask(self) -> u32 {
        if self.bits == 32 { u32::MAX } else { (1 << self.bits) - 1 }
    }
    /// Texel size in bits.
    fn texel_bits(self) -> u32 {
        self.chans * self.bits
    }
}

/// The channel layout of the formats a UAV clear converts (see the module note for the rest).
pub(crate) fn layout(f: vk::Format) -> Option<Layout> {
    use Class::*;
    use vk::Format as F;
    let (chans, bits, class) = match f {
        F::R8_UNORM | F::A8_UNORM_KHR => (1, 8, Unorm),
        F::R8G8_UNORM => (2, 8, Unorm),
        F::R8G8B8A8_UNORM => (4, 8, Unorm),
        F::R8_SNORM => (1, 8, Snorm),
        F::R8G8_SNORM => (2, 8, Snorm),
        F::R8G8B8A8_SNORM => (4, 8, Snorm),
        F::R8_UINT => (1, 8, Uint),
        F::R8G8_UINT => (2, 8, Uint),
        F::R8G8B8A8_UINT => (4, 8, Uint),
        F::R8_SINT => (1, 8, Sint),
        F::R8G8_SINT => (2, 8, Sint),
        F::R8G8B8A8_SINT => (4, 8, Sint),
        F::R16_UNORM => (1, 16, Unorm),
        F::R16G16_UNORM => (2, 16, Unorm),
        F::R16G16B16A16_UNORM => (4, 16, Unorm),
        F::R16_SNORM => (1, 16, Snorm),
        F::R16G16_SNORM => (2, 16, Snorm),
        F::R16G16B16A16_SNORM => (4, 16, Snorm),
        F::R16_UINT => (1, 16, Uint),
        F::R16G16_UINT => (2, 16, Uint),
        F::R16G16B16A16_UINT => (4, 16, Uint),
        F::R16_SINT => (1, 16, Sint),
        F::R16G16_SINT => (2, 16, Sint),
        F::R16G16B16A16_SINT => (4, 16, Sint),
        F::R16_SFLOAT => (1, 16, Float),
        F::R16G16_SFLOAT => (2, 16, Float),
        F::R16G16B16A16_SFLOAT => (4, 16, Float),
        F::R32_UINT => (1, 32, Uint),
        F::R32G32_UINT => (2, 32, Uint),
        F::R32G32B32A32_UINT => (4, 32, Uint),
        F::R32_SINT => (1, 32, Sint),
        F::R32G32_SINT => (2, 32, Sint),
        F::R32G32B32A32_SINT => (4, 32, Sint),
        F::R32_SFLOAT => (1, 32, Float),
        F::R32G32_SFLOAT => (2, 32, Float),
        F::R32G32B32A32_SFLOAT => (4, 32, Float),
        _ => return None,
    };
    Some(Layout { chans, bits, class })
}

/// `x` as an IEEE half (round to nearest even; overflow to infinity, NaN kept).
pub(crate) fn f32_to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let (mut h, rem, half) = if e > 0 {
        (((e as u32) << 10) | (man >> 13), man & 0x1fff, 0x1000)
    } else if e >= -10 {
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1))
    } else {
        return sign;
    };
    if rem > half || (rem == half && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// The bits a channel of layout `l` stores for the float `x`, as the format converts it.
fn encode(l: Layout, x: f32) -> u32 {
    let x = if x.is_nan() && l.class != Class::Float { 0.0 } else { x };
    let max = l.mask() as f64;
    match l.class {
        Class::Unorm => (f64::from(x).clamp(0.0, 1.0) * max + 0.5).floor() as u32,
        Class::Snorm => {
            let m = f64::from((1u32 << (l.bits - 1)) - 1);
            ((f64::from(x).clamp(-1.0, 1.0) * m).round() as i32 as u32) & l.mask()
        }
        Class::Uint => f64::from(x).clamp(0.0, max) as u32,
        Class::Sint => {
            let hi = f64::from((1u32 << (l.bits - 1)) - 1) ;
            ((f64::from(x).clamp(-hi - 1.0, hi) as i32) as u32) & l.mask()
        }
        Class::Float => {
            if l.bits == 16 { u32::from(f32_to_half(x)) } else { x.to_bits() }
        }
    }
}

/// Each channel's stored bits for the four words the title passed (`float`: their `f32`s;
/// else the raw bits, masked to the channel width). Channels past the format's are 0.
fn raw_channels(l: Layout, float: bool, v: [u32; 4]) -> [u32; 4] {
    let mut out = [0u32; 4];
    for (i, o) in out.iter_mut().enumerate().take(l.chans as usize) {
        *o = if float { encode(l, f32::from_bits(v[i])) } else { v[i] & l.mask() };
    }
    out
}

/// The channels in one texel, channel 0 in the low bits.
fn pack(l: Layout, raw: [u32; 4]) -> u128 {
    (0..l.chans as usize).fold(0u128, |t, i| t | u128::from(raw[i]) << (i as u32 * l.bits))
}

/// A texel's bits in layout `l` as the Vulkan clear value of an image of that format.
fn unpack(l: Layout, texel: u128) -> vk::ClearColorValue {
    let ch = |i: u32| (texel >> (i * l.bits)) as u32 & l.mask();
    let sext = |v: u32| ((v << (32 - l.bits)) as i32) >> (32 - l.bits);
    let mut u = [0u32; 4];
    let mut s = [0i32; 4];
    let mut f = [0f32; 4];
    for i in 0..l.chans {
        let (v, k) = (ch(i), i as usize);
        u[k] = v;
        s[k] = sext(v);
        f[k] = match l.class {
            Class::Unorm => (f64::from(v) / f64::from(l.mask())) as f32,
            Class::Snorm => (f64::from(sext(v)) / f64::from((1u32 << (l.bits - 1)) - 1)).max(-1.0) as f32,
            Class::Float if l.bits == 16 => half_to_f32(v as u16),
            Class::Float => f32::from_bits(v),
            Class::Uint | Class::Sint => 0.0,
        };
    }
    match l.class {
        Class::Uint => vk::ClearColorValue { uint32: u },
        Class::Sint => vk::ClearColorValue { int32: s },
        _ => vk::ClearColorValue { float32: f },
    }
}

/// The clear value for an image of format `img` through a view of format `view` (the same size
/// class). `float`: `v` are `f32` bits. `None` for formats outside [`layout`].
pub(crate) fn image_value(img: vk::Format, view: vk::Format, float: bool, v: [u32; 4]) -> Option<vk::ClearColorValue> {
    if float && img == view {
        // The existing conversion, as ClearRenderTargetView takes it (every format it knows).
        return Some(crate::clear::color_value(img, v.map(f32::from_bits)));
    }
    let (lv, li) = (layout(view)?, layout(img)?);
    (lv.texel_bits() == li.texel_bits()).then(|| unpack(li, pack(lv, raw_channels(lv, float, v))))
}

/// The 4-byte pattern that repeated fills a typed buffer of DXGI element format `dxgi` with the
/// clear value. `None`: the format is outside [`layout`], or its elements are 8 or 16 bytes with
/// differing words (one `vkCmdFillBuffer` cannot write them).
pub(crate) fn buffer_pattern(dxgi: u32, float: bool, v: [u32; 4]) -> Option<u32> {
    let (f, bpp) = fmt::dxgi(dxgi, false)?;
    let l = layout(f)?;
    if l.texel_bits() != bpp * 8 {
        return None;
    }
    let bytes = pack(l, raw_channels(l, float, v)).to_le_bytes();
    let word = |i: usize| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
    match bpp {
        1 => Some(u32::from(bytes[0]) * 0x0101_0101),
        2 => Some(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) * 0x0001_0001),
        4 => Some(word(0)),
        8 => (word(0) == word(1)).then(|| word(0)),
        16 => (word(0) == word(1) && word(1) == word(2) && word(2) == word(3)).then(|| word(0)),
        _ => None,
    }
}

/// A clear resolved to what the backend writes.
pub(crate) enum UavPlan {
    /// Nothing to write and nothing to report (a null view, or rectangles that cover nothing).
    Nothing,
    /// Not cleared; the reason is noted (`uav clear: ...`).
    Skip(&'static str),
    Image(ImageClear),
    Buffer(BufferClear),
}

/// An image clear: `value` over `range`, or over `part`'s rectangles.
pub(crate) struct ImageClear {
    pub(crate) id: u64,
    pub(crate) image: vk::Image,
    pub(crate) range: vk::ImageSubresourceRange,
    pub(crate) value: vk::ClearColorValue,
    pub(crate) part: Option<PartClear>,
}

/// The rectangles of a partial image clear, with the attachment view `clear_rects` draws them
/// through.
pub(crate) struct PartClear {
    pub(crate) rects: Vec<vk::Rect2D>,
    pub(crate) target: frame::backend::TargetRef,
    pub(crate) view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
    pub(crate) layers: u32,
}

/// A buffer clear: `pattern` repeated over each run of title memory `(address, bytes)`; addresses
/// and lengths are multiples of 4.
pub(crate) struct BufferClear {
    pub(crate) runs: Vec<(u64, u64)>,
    pub(crate) pattern: u32,
}

/// UAV clears planned since the last telemetry window: images, buffers, skipped (noted).
static PLANNED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `uav clears since the last line: ...` for the 60-present telemetry window; `None` when there were none.
pub(crate) fn window_summary() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let [i, b, s] = [0, 1, 2].map(|k| PLANNED[k].swap(0, Relaxed));
    (i + b + s > 0).then(|| format!("uav clears since the last line: {i} image, {b} buffer, {s} not cleared (noted)"))
}

impl VulkanBackend {
    /// Resolves a UAV clear (counted for [`window_summary`]). May make the view's image
    /// (`ensure_image`) and, for an image clear under `VKB_OPT_LAYOUT=2`, demote the target one-way
    /// to `GENERAL` (`demote_opt_layout_on_uav`: a setup-stream barrier, or one on the current
    /// command buffer after `end_pass`); it never records the clear itself. Mode 3 keeps the image
    /// `opt_layout` and relies on the title's preceding `UNORDERED_ACCESS` barrier.
    pub(crate) fn plan_uav_clear(&mut self, uav: &UavRef, values: [u32; 4], float: bool, rects: &[Rect]) -> UavPlan {
        let plan = self.plan_uav_clear_uncounted(uav, values, float, rects);
        let k = match plan {
            UavPlan::Image(_) => Some(0),
            UavPlan::Buffer(_) => Some(1),
            UavPlan::Skip(_) => Some(2),
            UavPlan::Nothing => None,
        };
        if let Some(k) = k {
            PLANNED[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        plan
    }

    fn plan_uav_clear_uncounted(&mut self, uav: &UavRef, values: [u32; 4], float: bool, rects: &[Rect]) -> UavPlan {
        let Resolved::View(view) = &uav.resolved else {
            return if uav.handle == 0 { UavPlan::Nothing } else { UavPlan::Skip("view is not a descriptor the title made") };
        };
        use crate::slotplan::ResolvedPlan as P;
        match crate::slotplan::classify_owned_view(view) {
            P::ResourceTex { srv: false, resource, desc } => {
                if resource == 0 {
                    return UavPlan::Nothing;
                }
                if !self.ensure_image(resource, true) {
                    return UavPlan::Skip("texture has no image");
                }
                self.plan_uav_image(resource, desc, values, float, rects)
            }
            P::PlacedTex { srv: false, address, resource, desc } => {
                let (id, ..) = crate::slotplan::resolve_placed_tex_id(&self.res.targets_at, &self.res.images, &self.res.placed_ids, address, resource);
                match id.filter(|id| self.res.images.contains_key(id)) {
                    Some(id) => self.plan_uav_image(id, desc, values, float, rects),
                    None => UavPlan::Skip("placed texture has no image yet"),
                }
            }
            P::ResourceBuf { srv: false, resource, desc } => match self.res.buffers.get(&resource) {
                Some(&(base, size)) => plan_uav_buffer(desc, base, size, values, float, rects),
                None => UavPlan::Skip("buffer is unknown"),
            },
            P::PlacedBuf { srv: false, base, rsize, desc } => plan_uav_buffer(desc, base, rsize, values, float, rects),
            P::AddrZero { .. } => UavPlan::Nothing,
            P::NoDesc => UavPlan::Skip("view has no description"),
            _ => UavPlan::Skip("view is not an unordered access view"),
        }
    }

    fn plan_uav_image(&mut self, id: u64, desc: &[u32; 10], values: [u32; 4], float: bool, rects: &[Rect]) -> UavPlan {
        let Some(&img) = self.res.images.get(&id) else { return UavPlan::Skip("texture has no image") };
        if img.depth {
            return UavPlan::Skip("depth texture");
        }
        let Ok((ty, mip, _, layer, layers)) = view_range(false, desc, &img) else {
            return UavPlan::Skip("view range not in the image");
        };
        let view_fmt = match desc[0] {
            0 => img.fmt,
            f => fmt::dxgi(fmt::pc_format(f), false).filter(|&(_, bpp)| bpp == img.bpp).map_or(img.fmt, |(f, _)| f),
        };
        let Some(value) = image_value(img.fmt, view_fmt, float, values) else {
            return UavPlan::Skip("format not converted (3-channel, packed, BGRA, sRGB or block compressed)");
        };
        let three_d = ty == vk::ImageViewType::TYPE_3D;
        let (base_layer, layer_count) = if three_d { (0, 1) } else { (layer, layers.max(1)) };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(base_layer)
            .layer_count(layer_count);
        let mut plan = ImageClear { id, image: img.image, range, value, part: None };
        let extent = vk::Extent2D {
            width: ((img.desc.width >> (mip + img.base)) as u32).max(1),
            height: (img.desc.height >> (mip + img.base)).max(1),
        };
        let Some(clipped) = crate::clear::clip(rects, extent) else {
            self.demote_opt_layout_on_uav(id);
            return UavPlan::Image(plan);
        };
        if clipped.is_empty() {
            return UavPlan::Nothing;
        }
        // Partial: vkCmdClearAttachments draws the rectangles, so the image must be a render target.
        if img.desc.flags & 1 == 0 {
            return UavPlan::Skip("rectangles on an image that is not a render target (not cleared)");
        }
        let dim = match ty {
            vk::ImageViewType::TYPE_1D => 2,
            vk::ImageViewType::TYPE_1D_ARRAY => 3,
            vk::ImageViewType::TYPE_2D => 4,
            vk::ImageViewType::TYPE_2D_ARRAY => 5,
            _ => 8,
        };
        let Some(d) = viewdesc::rtv_of_range(dim, mip, if three_d { 0 } else { layer }, if three_d { 0 } else { layers }) else {
            return UavPlan::Skip("rectangles on a view dimension without an attachment view");
        };
        let target = frame::backend::TargetRef { handle: 0, resource: id, desc: Some(d), depth: false };
        match self.attach_view(&target) {
            Ok((view, extent, layers)) => {
                // INVARIANT (#313): an image UAV clear is a real UAV use, so a Phase 2
                // optimal-layout target demotes one-way to GENERAL before the clear is taped.
                self.demote_opt_layout_on_uav(id);
                plan.part = Some(PartClear { rects: clipped, target, view, extent, layers });
                UavPlan::Image(plan)
            }
            Err(_) => UavPlan::Skip("no attachment view for the rectangles"),
        }
    }

    /// The bookkeeping of a planned clear that is not a command, for both the serial replay and
    /// Stage 1 (`live/execpar.rs`): an image is GPU-written (its host copy is no longer the
    /// contents) and, of the kinds the title's CPU reads back, re-tiled at the end of the list
    /// (`texback`, as a dispatch's UAV slot read does); buffer ranges are pinned and checked against
    /// pending page mappings as a copy's are.
    pub(crate) fn uav_clear_written(&mut self, plan: &UavPlan) {
        match plan {
            UavPlan::Image(c) => {
                self.gpu_wrote(c.id);
                let copied = |b: &Self, i: &Img| i.mem != vk::DeviceMemory::null() || b.res.arena_of.contains_key(&i.image);
                if self.res.images.get(&c.id).is_some_and(|i| texback::wanted(&i.desc) && copied(self, i)) {
                    self.texback.mark_written(c.id);
                }
            }
            UavPlan::Buffer(b) => {
                for &(addr, len) in &b.runs {
                    self.res.pins.pin_transient(addr, len);
                    crate::maporder::check(addr, len);
                }
            }
            UavPlan::Nothing | UavPlan::Skip(_) => {}
        }
    }

    /// `Backend::clear_uav`: serial replay.
    pub(crate) fn clear_unordered(&mut self, uav: &UavRef, values: [u32; 4], float: bool, rects: &[Rect]) {
        let Some(cb) = self.sync.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        let plan = self.plan_uav_clear(uav, values, float, rects);
        self.uav_clear_written(&plan);
        match plan {
            UavPlan::Nothing => {}
            UavPlan::Skip(why) => self.note("uav clear: not cleared", || format!("{why}: {:#x}", uav.handle)),
            UavPlan::Image(c) => {
                // INVARIANT (#213): a UAV clear is a transfer write (`vkCmdClearColorImage` in GENERAL
                // layout / `vkCmdFillBuffer`) behind a full epoch barrier: `pre_op("op: copy")` here, in
                // the worker (`execworker/draw.rs::clear_uav`) and as `SyncStep::Copy` in Stage 1's
                // simulation, all three alike. Its bookkeeping (`uav_clear_written`) is Stage 1's too.
                match &c.part {
                    None => unsafe { self.vk.cmd_clear_color_image(cb, c.image, vk::ImageLayout::GENERAL, &c.value, &[c.range]) },
                    Some(p) => {
                        // INVARIANT (#313): under mode 3 the preceding D3D12 UAV barrier already
                        // put the image in GENERAL; the rectangle pass renders there directly.
                        let in_uav_layout = crate::optlayout::mode() == 3;
                        if !self.clear_rects(cb, &p.target, vk::ImageAspectFlags::COLOR, vk::ClearValue { color: c.value }, &p.rects, false, in_uav_layout) {
                            return;
                        }
                    }
                }
                self.sync.dirty = true;
                self.sync_op(|| format!("clear uav {:#x}", c.id));
            }
            UavPlan::Buffer(b) => {
                for &(addr, len) in &b.runs {
                    self.shadow_gpu_written(addr, len);
                    let (mut at, mut left) = (addr, len);
                    while left > 0 {
                        let Some(l) = self.tm.as_ref().and_then(|t| t.locate(at)) else {
                            self.fail("UAV clear over memory that is not committed", || format!("{at:#x}"));
                            return;
                        };
                        let n = left.min(l.remaining) & !3;
                        if n == 0 || l.offset % 4 != 0 {
                            self.fail("UAV clear over a mapping piece that is not 4-byte aligned", || format!("{at:#x}"));
                            return;
                        }
                        unsafe { self.vk.cmd_fill_buffer(cb, l.buffer, l.offset, n, b.pattern) };
                        at += n;
                        left -= n;
                    }
                }
                self.sync.dirty = true;
                self.sync_op(|| format!("clear uav buffer {:#x}", uav.handle));
            }
        }
    }
}

/// Returns `true` when `plan` requires a graphics queue (`vkCmdBeginRendering` +
/// `vkCmdClearAttachments` for partial-rectangle image UAV clears, `#264`).
///
/// INVARIANT (#264): Partial-rectangle image UAV clears emit dynamic rendering commands that are
/// illegal on a `COMPUTE`-only command pool (`VUID-vkCmdBeginRendering-commandBuffer-cmdpool`).
/// Callers routing `kind == 2` lists onto the async compute queue must check this predicate and
/// fall back to the graphics queue when true.
#[allow(dead_code)] // Wired in #264 Phase 3 (title kind == 2 queue routing).
#[inline]
pub(crate) fn uav_plan_requires_graphics(plan: &UavPlan) -> bool {
    matches!(plan, UavPlan::Image(c) if c.part.is_some())
}

/// A buffer UAV's runs: its whole view, or the element ranges of `rects` (`left`..`right`).
fn plan_uav_buffer(desc: &[u32; 10], base: u64, rsize: u64, values: [u32; 4], float: bool, rects: &[Rect]) -> UavPlan {
    let Some(d) = crate::slotplan::decode_buf_range(false, desc, base, rsize) else {
        return UavPlan::Skip("buffer view range overflows");
    };
    if d.is_null {
        return UavPlan::Nothing;
    }
    let (esize, pattern) = match d.texel {
        Some((_, format)) => match (fmt::dxgi(format, false), buffer_pattern(format, float, values)) {
            (Some((_, bpp)), Some(p)) => (u64::from(bpp), p),
            _ => return UavPlan::Skip("typed buffer format not converted (packed, 3-channel, BGRA, or differing words in 8/16-byte elements)"),
        },
        // Raw (`entry == 1`: 4-byte elements) and structured (`entry` = stride) views: word 0.
        None => (if d.entry == 1 { 4 } else { u64::from(d.entry) }, values[0]),
    };
    if d.at % 4 != 0 {
        return UavPlan::Skip("buffer view not 4-byte aligned");
    }
    let whole = (d.at, d.len & !3);
    let runs: Vec<(u64, u64)> = if rects.is_empty() {
        vec![whole]
    } else {
        let elements = d.len / esize.max(1);
        rects
            .iter()
            .filter_map(|r| {
                let (l, r) = (u64::try_from(r.left.max(0)).ok()?, u64::try_from(r.right.max(0)).ok()?.min(elements));
                (l < r && (d.at + l * esize) % 4 == 0).then(|| (d.at + l * esize, ((r - l) * esize) & !3))
            })
            .collect()
    };
    let runs: Vec<_> = runs.into_iter().filter(|&(_, n)| n > 0).collect();
    if runs.is_empty() { UavPlan::Nothing } else { UavPlan::Buffer(BufferClear { runs, pattern }) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Format as F;

    fn u(v: vk::ClearColorValue) -> [u32; 4] {
        unsafe { v.uint32 }
    }
    fn f(v: vk::ClearColorValue) -> [f32; 4] {
        unsafe { v.float32 }
    }

    #[test]
    fn halves_round_like_ieee() {
        for (x, h) in [(0.0f32, 0u16), (1.0, 0x3c00), (-2.0, 0xc000), (65504.0, 0x7bff), (1e9, 0x7c00), (5.960_464_5e-8, 1), (1e-9, 0), (0.333_333_34, 0x3555)] {
            assert_eq!(f32_to_half(x), h, "{x}");
        }
        assert_eq!(f32_to_half(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_half(f32::NAN) & 0x7fff, 0x7e00);
        for h in [0u16, 1, 0x3555, 0x3c00, 0x7bff, 0x8400, 0xc000] {
            assert_eq!(f32_to_half(half_to_f32(h)), h, "{h:#x}");
        }
    }

    #[test]
    fn uint_clear_writes_raw_bits_of_the_view_format() {
        // The FidelityFX counter case: R32_UINT image, one word.
        assert_eq!(u(image_value(F::R32_UINT, F::R32_UINT, false, [0, 7, 7, 7]).unwrap()), [0, 0, 0, 0]);
        assert_eq!(u(image_value(F::R32_UINT, F::R32_UINT, false, [0xdead_beef, 1, 2, 3]).unwrap())[0], 0xdead_beef);
        // A float view over a typeless-as-uint image: the float's bits land unchanged.
        assert_eq!(u(image_value(F::R32_UINT, F::R32_SFLOAT, true, [1.5f32.to_bits(), 0, 0, 0]).unwrap())[0], 1.5f32.to_bits());
        // A uint clear of a float image writes the raw bits.
        assert_eq!(f(image_value(F::R32_SFLOAT, F::R32_SFLOAT, false, [2.5f32.to_bits(), 0, 0, 0]).unwrap())[0], 2.5);
        // Narrow integer channels are masked.
        assert_eq!(u(image_value(F::R8G8_UINT, F::R8G8_UINT, false, [0x1ff, 3, 9, 9]).unwrap()), [0xff, 3, 0, 0]);
        // UNORM8 with raw 255 is 1.0, raw 0 is 0.
        assert_eq!(f(image_value(F::R8_UNORM, F::R8_UNORM, false, [255, 0, 0, 0]).unwrap())[0], 1.0);
        assert_eq!(f(image_value(F::R8G8B8A8_UNORM, F::R8G8B8A8_UNORM, false, [0, 255, 0, 128]).unwrap()), [0.0, 1.0, 0.0, 128.0 / 255.0]);
        // R16_FLOAT raw bits 0x3c00 is 1.0.
        assert_eq!(f(image_value(F::R16_SFLOAT, F::R16_SFLOAT, false, [0x3c00, 0, 0, 0]).unwrap())[0], 1.0);
        // SNORM8 raw 0x80 is -1 (clamped), 0x7f is 1.
        assert_eq!(f(image_value(F::R8_SNORM, F::R8_SNORM, false, [0x80, 0, 0, 0]).unwrap())[0], -1.0);
        assert_eq!(f(image_value(F::R8_SNORM, F::R8_SNORM, false, [0x7f, 0, 0, 0]).unwrap())[0], 1.0);
        // SINT sign-extends.
        assert_eq!(unsafe { image_value(F::R16_SINT, F::R16_SINT, false, [0xffff, 0, 0, 0]).unwrap().int32 }[0], -1);
    }

    #[test]
    fn float_clear_converts_to_the_format() {
        // Same format: ClearRenderTargetView's conversion.
        assert_eq!(f(image_value(F::R32_SFLOAT, F::R32_SFLOAT, true, [0.25f32.to_bits(), 0, 0, 0]).unwrap())[0], 0.25);
        // A float view over a differently-typed image of the same size goes through the channel bits.
        assert_eq!(u(image_value(F::R16_UINT, F::R16_SFLOAT, true, [1.0f32.to_bits(), 0, 0, 0]).unwrap())[0], 0x3c00);
        assert_eq!(u(image_value(F::R8_UINT, F::R8_UNORM, true, [0.5f32.to_bits(), 0, 0, 0]).unwrap())[0], 128);
        // Out of range and NaN clamp.
        assert_eq!(u(image_value(F::R8_UINT, F::R8_UNORM, true, [2.0f32.to_bits(), 0, 0, 0]).unwrap())[0], 255);
        assert_eq!(u(image_value(F::R8_UINT, F::R8_UNORM, true, [f32::NAN.to_bits(), 0, 0, 0]).unwrap())[0], 0);
    }

    #[test]
    fn unknown_or_mismatched_formats_are_refused() {
        assert!(image_value(F::B10G11R11_UFLOAT_PACK32, F::B10G11R11_UFLOAT_PACK32, false, [0; 4]).is_none());
        assert!(image_value(F::R8G8B8A8_SRGB, F::R8G8B8A8_UNORM, false, [0; 4]).is_none());
        assert!(image_value(F::R8_UINT, F::R16_UINT, false, [0; 4]).is_none());
        // Same-format float clears keep every format `color_value` knows.
        assert!(image_value(F::B8G8R8A8_UNORM, F::B8G8R8A8_UNORM, true, [0; 4]).is_some());
    }

    #[test]
    fn buffer_patterns_by_element_format() {
        // R32_UINT (42), R32_FLOAT (41): the word.
        assert_eq!(buffer_pattern(42, false, [9, 1, 1, 1]), Some(9));
        assert_eq!(buffer_pattern(41, true, [1.0f32.to_bits(), 0, 0, 0]), Some(1.0f32.to_bits()));
        // R8_UINT (62) and R16_UINT (57) repeat to fill the word.
        assert_eq!(buffer_pattern(62, false, [0xab, 0, 0, 0]), Some(0xabab_abab));
        assert_eq!(buffer_pattern(57, false, [0x1234, 0, 0, 0]), Some(0x1234_1234));
        // R8G8B8A8_UINT (30) packs its four channels.
        assert_eq!(buffer_pattern(30, false, [1, 2, 3, 4]), Some(0x0403_0201));
        // R32G32_UINT (17) needs equal words; R32G32B32A32_FLOAT (2) too.
        assert_eq!(buffer_pattern(17, false, [5, 5, 0, 0]), Some(5));
        assert_eq!(buffer_pattern(17, false, [5, 6, 0, 0]), None);
        assert_eq!(buffer_pattern(2, false, [7, 7, 7, 7]), Some(7));
        assert_eq!(buffer_pattern(2, false, [7, 7, 7, 8]), None);
        // Packed and BGRA formats are not converted.
        assert_eq!(buffer_pattern(24, false, [0; 4]), None);
        assert_eq!(buffer_pattern(87, false, [0; 4]), None);
    }

    fn rects(r: &[(i32, i32)]) -> Vec<Rect> {
        r.iter().map(|&(left, right)| Rect { left, top: 0, right, bottom: 1 }).collect()
    }

    /// `D3D12_BUFFER_UAV` raw view of 16 words: format UNKNOWN, dimension 1, then (union at word 2)
    /// first element 0 (2 words), 16 elements, stride 0, counter offset (2 words), flags RAW.
    fn raw_desc() -> [u32; 10] {
        [0, 1, 0, 0, 16, 0, 0, 0, 1, 0]
    }

    #[test]
    fn raw_buffer_runs_cover_the_view_or_the_rects() {
        let d = raw_desc();
        let UavPlan::Buffer(b) = plan_uav_buffer(&d, 0x1000, 0x1000, [0, 1, 2, 3], false, &[]) else { panic!("not a buffer clear") };
        assert_eq!((b.runs.as_slice(), b.pattern), (&[(0x1000, 64)][..], 0));
        // Element ranges: [2, 4) and [10, 40) (clipped to 16 elements); a reversed one is dropped.
        let UavPlan::Buffer(b) = plan_uav_buffer(&d, 0x1000, 0x1000, [5, 0, 0, 0], false, &rects(&[(2, 4), (10, 40), (8, 8), (-3, 1)])) else { panic!("not a buffer clear") };
        assert_eq!(b.runs, vec![(0x1008, 8), (0x1028, 24), (0x1000, 4)]);
        assert_eq!(b.pattern, 5);
        assert!(matches!(plan_uav_buffer(&d, 0x1000, 0x1000, [0; 4], false, &rects(&[(20, 30)])), UavPlan::Nothing));
        // A view not on 4 bytes is refused, a null base is a no-op.
        assert!(matches!(plan_uav_buffer(&d, 0x1002, 0x1000, [0; 4], false, &[]), UavPlan::Skip(_)));
        assert!(matches!(plan_uav_buffer(&d, 0, 0x1000, [0; 4], false, &[]), UavPlan::Nothing));
    }

    #[test]
    fn uav_plan_requires_graphics_flags_partial_rect_image_clears_264() {
        let base_img = ImageClear {
            id: 1,
            image: vk::Image::null(),
            range: vk::ImageSubresourceRange::default(),
            value: vk::ClearColorValue { uint32: [0; 4] },
            part: None,
        };
        assert!(!uav_plan_requires_graphics(&UavPlan::Nothing));
        assert!(!uav_plan_requires_graphics(&UavPlan::Skip("test")));
        assert!(!uav_plan_requires_graphics(&UavPlan::Image(base_img)));

        let part_img = ImageClear {
            id: 1,
            image: vk::Image::null(),
            range: vk::ImageSubresourceRange::default(),
            value: vk::ClearColorValue { uint32: [0; 4] },
            part: Some(PartClear {
                rects: vec![],
                target: frame::backend::TargetRef { handle: 0, resource: 1, desc: None, depth: false },
                view: vk::ImageView::null(),
                extent: vk::Extent2D { width: 16, height: 16 },
                layers: 1,
            }),
        };
        assert!(uav_plan_requires_graphics(&UavPlan::Image(part_img)));
    }
}

//! Tier-1 and Tier-2 Variable Rate Shading (`D3D12_SHADING_RATE` /
//! `VK_KHR_fragment_shading_rate`): the D3D12 -> Vulkan mapping, the device capability probe, the
//! `vrs_mode` user control and the per-draw resolution (#214).
//!
//! Ownership: this module is pure data and decisions, with no recording. Threading: everything
//! here is plain `Send`/`Sync` data shared by the serial recorder (`draw.rs`) and the parallel
//! workers (`live/execworker/draw.rs`); both resolve a draw through the same
//! [`ShadingRateState::resolve`], so they cannot diverge (AGENTS.md rule 7). Dataflow:
//! `RSSetShadingRate` / `RSSetShadingRateImage` (`ListRec::shading_rate`, `ListRec::vrs_att`) ->
//! [`ShadingRateState::from_raw`] -> [`ShadingRateState::resolve`] with the device's [`VrsCaps`]
//! and the live [`VrsMode`] -> [`Resolved`] -> `pipestate::ListState::record` emits
//! `vkCmdSetFragmentShadingRateKHR`; the render pass starts with the attachment sized by
//! [`attachment_texel_size`].
//!
//! Reference (rule 9): vkd3d-proton maps the combiners one to one, `D3D12_SHADING_RATE_COMBINER_SUM`
//! to `VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR` (the D3D12 rate byte is the log2 of the size
//! per axis, so adding two bytes multiplies the sizes), and keeps the second combiner at `KEEP`
//! while no shading-rate image is bound (command.c `d3d12_command_list_set_shading_rate`).

use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};

/// Supported D3D12.X Tier-1/Tier-2 shading rates (`D3D12_SHADING_RATE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShadingRate {
    #[default]
    R1x1 = 0x0,
    R1x2 = 0x1,
    R2x1 = 0x4,
    R2x2 = 0x5,
    R2x4 = 0x6,
    R4x2 = 0x9,
    R4x4 = 0xA,
}

impl ShadingRate {
    /// Decodes a raw `D3D12_SHADING_RATE` enum value (`0x0..=0xA`).
    pub fn from_d3d12(raw: u32) -> Option<Self> {
        match raw {
            0x0 => Some(Self::R1x1),
            0x1 => Some(Self::R1x2),
            0x4 => Some(Self::R2x1),
            0x5 => Some(Self::R2x2),
            0x6 => Some(Self::R2x4),
            0x9 => Some(Self::R4x2),
            0xA => Some(Self::R4x4),
            _ => None,
        }
    }

    /// Fragment size `(width, height)` for `vkCmdSetFragmentShadingRateKHR`.
    pub fn to_vk_extent(self) -> vk::Extent2D {
        let (width, height) = match self {
            Self::R1x1 => (1, 1),
            Self::R1x2 => (1, 2),
            Self::R2x1 => (2, 1),
            Self::R2x2 => (2, 2),
            Self::R2x4 => (2, 4),
            Self::R4x2 => (4, 2),
            Self::R4x4 => (4, 4),
        };
        vk::Extent2D { width, height }
    }

    /// Tier-2 screen-space shading-rate image texel encoding per `VK_KHR_fragment_shading_rate`
    /// (`((width_log2 << 2) | height_log2)` in bits `0..=3`, identical to DXGI/D3D12 Tier-2 VRS).
    pub fn to_rate_byte(self) -> u8 {
        self as u8
    }

    /// Decodes a Tier-2 `R8_UINT` shading-rate attachment texel.
    pub fn from_rate_byte(byte: u8) -> Option<Self> {
        Self::from_d3d12(u32::from(byte & 0x0F))
    }
}

/// D3D12 shading rate combiner (`D3D12_SHADING_RATE_COMBINER`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShadingRateCombiner {
    #[default]
    Passthrough = 0,
    Override = 1,
    Min = 2,
    Max = 3,
    Sum = 4,
}

impl ShadingRateCombiner {
    pub fn from_d3d12(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Passthrough),
            1 => Some(Self::Override),
            2 => Some(Self::Min),
            3 => Some(Self::Max),
            4 => Some(Self::Sum),
            _ => None,
        }
    }

    /// Maps to `VkFragmentShadingRateCombinerOpKHR`. Returns `(op, approximated)`.
    ///
    /// `Sum` is exact as `MUL`: the D3D12 rate encoding is `(log2 width << 2) | log2 height`, so
    /// adding two rates per axis multiplies the fragment sizes (both clamp at 4). `approximated`
    /// is therefore always `false`; it stays in the signature for callers that count it.
    pub fn to_vk(self) -> (vk::FragmentShadingRateCombinerOpKHR, bool) {
        match self {
            Self::Passthrough => (vk::FragmentShadingRateCombinerOpKHR::KEEP, false),
            Self::Override => (vk::FragmentShadingRateCombinerOpKHR::REPLACE, false),
            Self::Min => (vk::FragmentShadingRateCombinerOpKHR::MIN, false),
            Self::Max => (vk::FragmentShadingRateCombinerOpKHR::MAX, false),
            Self::Sum => (vk::FragmentShadingRateCombinerOpKHR::MUL, false),
        }
    }
}

/// The `vrs_mode` user control (`overlay.conf`, `VKB_VRS_MODE`, F10 -> Renderer).
///
/// `Native` honours the title's `RSSetShadingRate` / `RSSetShadingRateImage` on a device that has
/// the extension; `Off` forces `1x1` with `[KEEP, KEEP]` and no attachment (full rate), so the
/// control is observable on every VRS-capable GPU (rule 15).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VrsMode {
    #[default]
    Native,
    Off,
}

impl VrsMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Off => "off",
        }
    }

    /// Row text of the F10 overlay and the launcher.
    pub fn label(self) -> &'static str {
        match self {
            Self::Native => "Native (Console)",
            Self::Off => "Off (Force 1x1)",
        }
    }

    pub fn from_u8(v: u8) -> Self {
        if v == 1 { Self::Off } else { Self::Native }
    }

    /// `native` / `console` / `on` / `1`, or `off` / `1x1` / `full` / `0` (case-insensitive).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "native" | "console" | "on" | "1" | "true" => Some(Self::Native),
            "off" | "1x1" | "full" | "0" | "false" => Some(Self::Off),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum VrsTier {
    #[default]
    None,
    Tier1,
    Tier2,
}

/// What `VK_KHR_fragment_shading_rate` offers on the device (all `false` when the extension is not
/// enabled: [`VrsCaps::default`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrsCaps {
    pub tier: VrsTier,
    pub pipeline_rate: bool,
    /// `attachmentFragmentShadingRate` and `R8_UINT` has the shading-rate attachment format feature.
    pub attachment_rate: bool,
    pub primitive_rate: bool,
    /// `fragmentShadingRateNonTrivialCombinerOps`: `MIN`/`MAX`/`MUL` combiners are valid.
    pub non_trivial_combiners: bool,
    /// `minFragmentShadingRateAttachmentTexelSize` and `maxFragmentShadingRateAttachmentTexelSize`.
    pub texel_min: (u32, u32),
    pub texel_max: (u32, u32),
    /// `maxFragmentShadingRateAttachmentTexelSizeAspectRatio`.
    pub texel_aspect: u32,
}

impl VrsCaps {
    /// Probes `VK_KHR_fragment_shading_rate` features and texel granularity.
    ///
    /// # Safety
    /// `instance` and `phys` must be valid Vulkan handles.
    pub unsafe fn probe(instance: &ash::Instance, phys: vk::PhysicalDevice, has_ext: impl Fn(&std::ffi::CStr) -> bool) -> Self {
        if !has_ext(ash::khr::fragment_shading_rate::NAME) {
            return Self::default();
        }
        let mut fsr_f = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fsr_f);
        // SAFETY: valid Vulkan handles and feature chain.
        unsafe { instance.get_physical_device_features2(phys, &mut f2) };

        let mut fsr_p = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fsr_p);
        // SAFETY: valid Vulkan handles and property chain.
        unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
        // SAFETY: valid Vulkan handles.
        let r8 = unsafe { instance.get_physical_device_format_properties(phys, vk::Format::R8_UINT) };
        let r8_ok = r8.optimal_tiling_features.contains(vk::FormatFeatureFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR);

        let pipeline_rate = fsr_f.pipeline_fragment_shading_rate == vk::TRUE;
        let attachment_rate = fsr_f.attachment_fragment_shading_rate == vk::TRUE && r8_ok;
        let primitive_rate = fsr_f.primitive_fragment_shading_rate == vk::TRUE;
        let tier = if attachment_rate {
            VrsTier::Tier2
        } else if pipeline_rate {
            VrsTier::Tier1
        } else {
            VrsTier::None
        };
        let (mn, mx) = (fsr_p.min_fragment_shading_rate_attachment_texel_size, fsr_p.max_fragment_shading_rate_attachment_texel_size);
        Self {
            tier,
            pipeline_rate,
            attachment_rate,
            primitive_rate,
            non_trivial_combiners: fsr_p.fragment_shading_rate_non_trivial_combiner_ops == vk::TRUE,
            texel_min: (mn.width, mn.height),
            texel_max: (mx.width, mx.height),
            texel_aspect: fsr_p.max_fragment_shading_rate_attachment_texel_size_aspect_ratio,
        }
    }

    /// Whether any VRS feature was enabled: pipelines then carry the dynamic state.
    pub fn any(&self) -> bool {
        self.tier != VrsTier::None
    }

    /// Whether the control does anything on this device: the launcher and the overlay disable it
    /// with an "Unsupported by GPU" badge otherwise (rule 15).
    pub fn supported(&self) -> bool {
        self.any()
    }
}

/// A shading-rate image bound to a list, resolved to its `R8_UINT` view (`ListRec::vrs_att`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrsAtt {
    pub view: vk::ImageView,
    /// The image's extent in texels (mip 0).
    pub ext: vk::Extent2D,
}

/// Whether a title resource is made able to serve as the Tier-2 shading-rate image: a single-mip,
/// single-slice, single-sample `R8_UINT` 2D texture with `ALLOW_UNORDERED_ACCESS` (the title's
/// compute pass writes it) and no render-target or depth flag, on a device with the attachment
/// feature. The one predicate for the image's usage at creation (`imgmake::image_usage_and_flags`) and
/// for its view when bound (`VulkanBackend::vrs_attachment`), so a bound image always has the usage.
pub fn image_eligible(desc: &frame::d3d::ResourceDesc, fmt: vk::Format, caps: &VrsCaps) -> bool {
    caps.attachment_rate
        && fmt == vk::Format::R8_UINT
        && desc.dimension == 3
        && desc.depth_or_array <= 1
        && desc.mip_levels() == 1
        && desc.samples <= 1
        && desc.flags & 4 != 0
        && desc.flags & 3 == 0
}

/// The extra image usage of a title resource: the shading-rate attachment bit for an eligible image
/// ([`image_eligible`]), else empty.
pub fn usage_for(desc: &frame::d3d::ResourceDesc, fmt: vk::Format, caps: &VrsCaps) -> vk::ImageUsageFlags {
    if image_eligible(desc, fmt, caps) { vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR } else { vk::ImageUsageFlags::empty() }
}

/// Marks a shading-rate view in the `(ViewKey, aspect)` key of `Resources::attach_cache` (the aspect
/// mask never has this bit), so it never collides with a render-target view of the same image
/// that has only the `COLOR_ATTACHMENT` usage.
pub const VIEW_KEY_BIT: u32 = 0x8000_0000;

/// The shading-rate attachment a pass is begun with: the `R8_UINT` view and its texel size
/// (`VkRenderingFragmentShadingRateAttachmentInfoKHR`; the layout is `GENERAL`, see `tape::vrs_attachment_info`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrsPass {
    pub view: vk::ImageView,
    pub texel: vk::Extent2D,
}

/// What an open render pass was begun with, for the restart decision and the draws inside it.
///
/// INVARIANT (#214): `want` is part of the pass's identity (`same_pass`): a different shading-rate
/// image (a different view, hence also a different format or mip) or the mode/caps dropping it must
/// end the pass, since the attachment can only be given at `vkCmdBeginRendering`. `bound` is whether
/// the device could use it (texel size, [`attachment_texel_size`]); the draws' second combiner
/// applies only then ([`ShadingRateState::resolve`]), and a rejected image does not restart the
/// pass at every draw because `want` is compared, not `bound`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassVrs {
    pub want: vk::ImageView,
    pub bound: bool,
}

/// The attachment a list wants for its passes: the bound shading-rate image, when the device has
/// Tier 2 and `mode` is `Native` (`Off` never attaches).
pub fn want_attachment(att: Option<VrsAtt>, caps: &VrsCaps, mode: VrsMode) -> Option<VrsAtt> {
    att.filter(|_| caps.attachment_rate && mode == VrsMode::Native)
}

/// Whether an open pass has the attachment the list wants now ([`want_attachment`]): the pass-reuse
/// test both recorders share (`same_pass`), so a changed image, format (a different view) or mode
/// restarts the pass on either path.
pub fn same_attachment(want: Option<VrsAtt>, pass: &PassVrs) -> bool {
    pass.want == want.map_or(vk::ImageView::null(), |a| a.view)
}

/// Decides a pass's attachment at its start (`render`: the pass's extent): the [`PassVrs`] to keep
/// with the open pass and the attachment to give `vkCmdBeginRendering`. Counts what it does.
pub fn begin_pass(want: Option<VrsAtt>, render: vk::Extent2D, caps: &VrsCaps) -> (PassVrs, Option<VrsPass>) {
    let Some(w) = want else { return (PassVrs::default(), None) };
    match attachment_texel_size(render, w.ext, caps) {
        Some(texel) => {
            bump(&STATS.passes_attached);
            (PassVrs { want: w.view, bound: true }, Some(VrsPass { view: w.view, texel }))
        }
        None => {
            bump(&STATS.image_rejected);
            (PassVrs { want: w.view, bound: false }, None)
        }
    }
}

/// A draw's `vkCmdSetFragmentShadingRateKHR` arguments from the list's recorded state, or `None`
/// on a device without VRS (no command, the pipelines have no such dynamic state). The one
/// decision both the serial recorder and the parallel workers make (rule 7).
pub fn draw_rate(raw: (u32, u32, u32), image: u64, caps: &VrsCaps, mode: VrsMode, pass: PassVrs) -> Option<Resolved> {
    caps.any().then(|| ShadingRateState::from_raw(raw, image).0.resolve(caps, mode, pass.bound))
}

/// The attachment's texel size for a pass of `render` extent over a shading-rate image of `image`
/// extent, or `None` when the device cannot use it.
///
/// Vulkan has the application state the texel size (`shadingRateAttachmentTexelSize`): a power of
/// two within `[min, max]` per axis (and within the aspect-ratio limit) such that
/// `image * texel >= render`. The title's image was made for the console's tile size; it is
/// recovered as `ceil(render / image)` rounded up to a power of two. A tile size the device does
/// not offer (below its minimum or over its maximum) would put the coarse rates on the wrong
/// pixels, so the attachment is not used (the draws keep the pipeline rate) instead of clamping.
pub fn attachment_texel_size(render: vk::Extent2D, image: vk::Extent2D, caps: &VrsCaps) -> Option<vk::Extent2D> {
    if image.width == 0 || image.height == 0 || render.width == 0 || render.height == 0 {
        return None;
    }
    let w = render.width.div_ceil(image.width).next_power_of_two();
    let h = render.height.div_ceil(image.height).next_power_of_two();
    if w < caps.texel_min.0 || h < caps.texel_min.1 || w > caps.texel_max.0 || h > caps.texel_max.1 {
        return None;
    }
    if caps.texel_aspect != 0 && (w.max(h) / w.min(h)) > caps.texel_aspect {
        return None;
    }
    Some(vk::Extent2D { width: w, height: h })
}

/// One draw's resolved Variable Rate Shading state: what `vkCmdSetFragmentShadingRateKHR` takes
/// and whether the pass carries the shading-rate attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub extent: vk::Extent2D,
    pub ops: [vk::FragmentShadingRateCombinerOpKHR; 2],
    /// A shading-rate attachment is bound to the pass (the second combiner then applies).
    pub attach: bool,
}

impl Resolved {
    /// Full rate: `1x1`, `[KEEP, KEEP]`, no attachment (the list's default and `vrs_mode = off`).
    pub const FULL: Resolved = Resolved {
        extent: vk::Extent2D { width: 1, height: 1 },
        ops: [vk::FragmentShadingRateCombinerOpKHR::KEEP; 2],
        attach: false,
    };
}

/// Per-command-list dynamic Variable Rate Shading state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShadingRateState {
    pub rate: ShadingRate,
    pub combiners: [ShadingRateCombiner; 2],
    pub image_handle: u64,
}

impl ShadingRateState {
    /// Updates base shading rate and combiners, returning `true` if effective state changed.
    pub fn set_rate(&mut self, rate: ShadingRate, combiners: [ShadingRateCombiner; 2]) -> bool {
        if self.rate == rate && self.combiners == combiners {
            return false;
        }
        self.rate = rate;
        self.combiners = combiners;
        true
    }

    /// Updates Tier-2 screen-space shading-rate image handle (`0` = detached).
    pub fn set_image(&mut self, handle: u64) -> bool {
        if self.image_handle == handle {
            return false;
        }
        self.image_handle = handle;
        true
    }

    /// The state of a recorded `RSSetShadingRate(rate, combiners)` plus the bound image handle, and
    /// whether any value was not a D3D12 enum (taken as `1x1` / passthrough, counted by the caller).
    /// Combiners are `u32::MAX` when the title passed a null array (D3D12: passthrough both).
    pub fn from_raw(raw: (u32, u32, u32), image: u64) -> (Self, bool) {
        let (r, c0, c1) = raw;
        let mut bad = false;
        let mut comb = |c: u32| {
            if c == u32::MAX {
                return ShadingRateCombiner::Passthrough;
            }
            ShadingRateCombiner::from_d3d12(c).unwrap_or_else(|| {
                bad = true;
                ShadingRateCombiner::Passthrough
            })
        };
        let combiners = [comb(c0), comb(c1)];
        let rate = ShadingRate::from_d3d12(r).unwrap_or_else(|| {
            bad = true;
            ShadingRate::R1x1
        });
        (Self { rate, combiners, image_handle: image }, bad)
    }

    /// Resolves the draw's state against the device and `mode`.
    ///
    /// * No VRS on the device, or `mode == Off`: [`Resolved::FULL`] (clean degradation to `1x1`).
    /// * The fragment size needs `pipelineFragmentShadingRate`; combiner 0 (primitive) needs
    ///   `primitiveFragmentShadingRate`, combiner 1 (attachment) needs `attachmentFragmentShadingRate`
    ///   and a bound attachment (`image_bound`): without them they are `KEEP`, as Vulkan requires.
    /// * `MIN`/`MAX`/`MUL` need `fragmentShadingRateNonTrivialCombinerOps`; else `KEEP`.
    pub fn resolve(&self, caps: &VrsCaps, mode: VrsMode, image_bound: bool) -> Resolved {
        if !caps.any() || mode == VrsMode::Off {
            return Resolved::FULL;
        }
        let attach = caps.attachment_rate && image_bound;
        let op = |c: ShadingRateCombiner, allowed: bool| {
            let (op, _) = c.to_vk();
            let trivial = matches!(op, vk::FragmentShadingRateCombinerOpKHR::KEEP | vk::FragmentShadingRateCombinerOpKHR::REPLACE);
            if allowed && (trivial || caps.non_trivial_combiners) { op } else { vk::FragmentShadingRateCombinerOpKHR::KEEP }
        };
        Resolved {
            extent: if caps.pipeline_rate { self.rate.to_vk_extent() } else { Resolved::FULL.extent },
            ops: [op(self.combiners[0], caps.primitive_rate), op(self.combiners[1], attach)],
            attach,
        }
    }
}

/// Counters of the VRS path since the start (the `vk.log` line, `report`), global because the
/// parallel workers and the serial recorder both add to them.
#[derive(Default)]
pub struct Stats {
    /// `RSSetShadingRate` / `RSSetShadingRateImage` calls that reached the backend.
    pub rate_calls: AtomicU64,
    pub image_calls: AtomicU64,
    /// `vkCmdSetFragmentShadingRateKHR` recorded, and those with a rate other than `1x1`.
    pub set_cmds: AtomicU64,
    pub set_coarse: AtomicU64,
    /// Passes begun with a shading-rate attachment.
    pub passes_attached: AtomicU64,
    /// Bound images the device could not use as an attachment (texel size, usage) and values that
    /// were not D3D12 enums.
    pub image_rejected: AtomicU64,
    pub bad_values: AtomicU64,
}

pub static STATS: Stats = Stats {
    rate_calls: AtomicU64::new(0),
    image_calls: AtomicU64::new(0),
    set_cmds: AtomicU64::new(0),
    set_coarse: AtomicU64::new(0),
    passes_attached: AtomicU64::new(0),
    image_rejected: AtomicU64::new(0),
    bad_values: AtomicU64::new(0),
};

/// Counts one recorded `RSSetShadingRate` (and a value that is not a D3D12 enum). The one place
/// both the serial recorder and the workers call, so the counters agree between the paths.
pub fn note_rate(raw: (u32, u32, u32)) {
    bump(&STATS.rate_calls);
    if ShadingRateState::from_raw(raw, 0).1 {
        bump(&STATS.bad_values);
    }
}

/// Adds one to a counter of [`STATS`].
#[inline]
pub fn bump(c: &AtomicU64) {
    c.fetch_add(1, Ordering::Relaxed);
}

/// The `vk.log` text of the counters (cumulative; all zero means the title never used VRS or the
/// device has none).
pub fn report(caps: &VrsCaps, mode: VrsMode) -> String {
    let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
    format!(
        "vrs: tier {:?}, mode {}; RSSetShadingRate {}, RSSetShadingRateImage {}; set_fragment_shading_rate {} (coarse {}), passes with attachment {}, images rejected {}, bad values {}",
        caps.tier,
        mode.as_str(),
        g(&STATS.rate_calls),
        g(&STATS.image_calls),
        g(&STATS.set_cmds),
        g(&STATS.set_coarse),
        g(&STATS.passes_attached),
        g(&STATS.image_rejected),
        g(&STATS.bad_values),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tier1() -> VrsCaps {
        VrsCaps { tier: VrsTier::Tier1, pipeline_rate: true, ..Default::default() }
    }

    fn tier2() -> VrsCaps {
        VrsCaps {
            tier: VrsTier::Tier2,
            pipeline_rate: true,
            attachment_rate: true,
            primitive_rate: true,
            non_trivial_combiners: true,
            texel_min: (8, 8),
            texel_max: (8, 8),
            texel_aspect: 1,
        }
    }

    #[test]
    fn shading_rate_tier1_and_tier2_mapping_and_combiners() {
        let expected = [
            (0x0, ShadingRate::R1x1, (1, 1)),
            (0x1, ShadingRate::R1x2, (1, 2)),
            (0x4, ShadingRate::R2x1, (2, 1)),
            (0x5, ShadingRate::R2x2, (2, 2)),
            (0x6, ShadingRate::R2x4, (2, 4)),
            (0x9, ShadingRate::R4x2, (4, 2)),
            (0xA, ShadingRate::R4x4, (4, 4)),
        ];
        for (raw, rate, (w, h)) in expected {
            let parsed = ShadingRate::from_d3d12(raw).unwrap();
            assert_eq!(parsed, rate);
            let ext = parsed.to_vk_extent();
            assert_eq!((ext.width, ext.height), (w, h));
            assert_eq!(ShadingRate::from_rate_byte(parsed.to_rate_byte()), Some(rate));
        }
        assert_eq!(ShadingRate::from_d3d12(0xFF), None);
        assert_eq!(ShadingRateCombiner::Override.to_vk(), (vk::FragmentShadingRateCombinerOpKHR::REPLACE, false));
        assert_eq!(ShadingRateCombiner::Passthrough.to_vk().0, vk::FragmentShadingRateCombinerOpKHR::KEEP);
        assert_eq!(ShadingRateCombiner::Min.to_vk().0, vk::FragmentShadingRateCombinerOpKHR::MIN);
        assert_eq!(ShadingRateCombiner::Max.to_vk().0, vk::FragmentShadingRateCombinerOpKHR::MAX);
        // Sum is the product of the sizes (the rate byte is a per-axis log2): exact, not approximated.
        assert_eq!(ShadingRateCombiner::Sum.to_vk(), (vk::FragmentShadingRateCombinerOpKHR::MUL, false));
        assert_eq!(ShadingRateCombiner::from_d3d12(9), None);
        let mut st = ShadingRateState::default();
        assert!(st.set_rate(ShadingRate::R2x2, [ShadingRateCombiner::Override, ShadingRateCombiner::Max]));
        assert!(!st.set_rate(ShadingRate::R2x2, [ShadingRateCombiner::Override, ShadingRateCombiner::Max]));
        assert!(st.set_image(0xDEAD_BEEF));
        assert!(!st.set_image(0xDEAD_BEEF));
    }

    #[test]
    fn recorded_values_decode_with_null_combiners_and_bad_enums() {
        let (st, bad) = ShadingRateState::from_raw((0x5, 1, 3), 7);
        assert!(!bad);
        assert_eq!((st.rate, st.combiners, st.image_handle), (ShadingRate::R2x2, [ShadingRateCombiner::Override, ShadingRateCombiner::Max], 7));
        // A null combiner array is passthrough for both (D3D12 `RSSetShadingRate`).
        let (st, bad) = ShadingRateState::from_raw((0xA, u32::MAX, u32::MAX), 0);
        assert!(!bad);
        assert_eq!(st.combiners, [ShadingRateCombiner::Passthrough; 2]);
        // Not a D3D12 enum: full rate and passthrough, flagged.
        let (st, bad) = ShadingRateState::from_raw((0x2, 9, 0), 0);
        assert!(bad);
        assert_eq!((st.rate, st.combiners[0]), (ShadingRate::R1x1, ShadingRateCombiner::Passthrough));
        // A list's default (Reset) is full rate.
        let (st, bad) = ShadingRateState::from_raw((0, 0, 0), 0);
        assert!(!bad);
        assert_eq!(st.resolve(&tier2(), VrsMode::Native, false), Resolved { extent: vk::Extent2D { width: 1, height: 1 }, ..Resolved::FULL });
    }

    #[test]
    fn resolve_degrades_per_device_capability_and_mode() {
        let mut st = ShadingRateState::default();
        st.set_rate(ShadingRate::R2x2, [ShadingRateCombiner::Override, ShadingRateCombiner::Max]);
        st.set_image(0xDEAD_BEEF);
        let keep = vk::FragmentShadingRateCombinerOpKHR::KEEP;
        // No extension: 1x1, KEEP, no attachment (a device without it still works).
        assert_eq!(st.resolve(&VrsCaps::default(), VrsMode::Native, true), Resolved::FULL);
        // Tier 1 (pipeline rate only): the rate stands, both combiners are KEEP, no attachment.
        let r = st.resolve(&tier1(), VrsMode::Native, true);
        assert_eq!((r.extent.width, r.extent.height, r.ops, r.attach), (2, 2, [keep; 2], false));
        // Tier 2: both combiners apply while an attachment is bound...
        let r = st.resolve(&tier2(), VrsMode::Native, true);
        assert_eq!(r.ops, [vk::FragmentShadingRateCombinerOpKHR::REPLACE, vk::FragmentShadingRateCombinerOpKHR::MAX]);
        assert!(r.attach);
        // ...and the second is KEEP while none is (the device would read a 1x1 image).
        let r = st.resolve(&tier2(), VrsMode::Native, false);
        assert_eq!(r.ops, [vk::FragmentShadingRateCombinerOpKHR::REPLACE, keep]);
        assert!(!r.attach);
        // Without non-trivial combiner ops MIN/MAX/MUL fall back to KEEP; REPLACE stays.
        let mut no_nt = tier2();
        no_nt.non_trivial_combiners = false;
        assert_eq!(st.resolve(&no_nt, VrsMode::Native, true).ops, [vk::FragmentShadingRateCombinerOpKHR::REPLACE, keep]);
        // No primitive rate: combiner 0 is KEEP.
        let mut no_prim = tier2();
        no_prim.primitive_rate = false;
        assert_eq!(st.resolve(&no_prim, VrsMode::Native, true).ops[0], keep);
        // `vrs_mode = off` forces 1x1 + [KEEP, KEEP] + no attachment on every device.
        for caps in [tier1(), tier2(), VrsCaps::default()] {
            assert_eq!(st.resolve(&caps, VrsMode::Off, true), Resolved::FULL);
        }
    }

    /// A pass takes its shading-rate attachment only at its start, so a changed image (a different view),
    /// a mode switch to `Off` or an attachment the device cannot use restarts or reuses the pass on both
    /// recorders the same way (`same_attachment` + `begin_pass`, #214).
    #[test]
    fn a_changed_image_or_mode_restarts_the_pass_and_a_rejected_one_does_not_every_draw() {
        use ash::vk::Handle;
        let ext = |w, h| vk::Extent2D { width: w, height: h };
        let caps = tier2();
        let a = Some(VrsAtt { view: vk::ImageView::from_raw(1), ext: ext(240, 135) });
        let b = Some(VrsAtt { view: vk::ImageView::from_raw(2), ext: ext(240, 135) });
        let (pass, att) = begin_pass(want_attachment(a, &caps, VrsMode::Native), ext(1920, 1080), &caps);
        assert!(att.is_some() && pass.bound);
        assert!(same_attachment(want_attachment(a, &caps, VrsMode::Native), &pass));
        assert!(!same_attachment(want_attachment(b, &caps, VrsMode::Native), &pass), "another image restarts");
        assert!(!same_attachment(want_attachment(a, &caps, VrsMode::Off), &pass), "Off drops the attachment");
        assert!(!same_attachment(want_attachment(None, &caps, VrsMode::Native), &pass), "no image restarts");
        // An image the device cannot use (tile 16 on 8-only) is rejected once: the pass keeps `want`, so the
        // same image does not restart it at every draw, and nothing is bound.
        let bad = Some(VrsAtt { view: vk::ImageView::from_raw(3), ext: ext(120, 68) });
        let (p2, att2) = begin_pass(want_attachment(bad, &caps, VrsMode::Native), ext(1920, 1080), &caps);
        assert!(att2.is_none() && !p2.bound);
        assert!(same_attachment(want_attachment(bad, &caps, VrsMode::Native), &p2));
        // A device without attachment rates never wants one.
        assert_eq!(want_attachment(a, &tier1(), VrsMode::Native), None);
    }

    #[test]
    fn attachment_texel_size_follows_the_title_tile_and_the_device_limits() {
        let ext = |w, h| vk::Extent2D { width: w, height: h };
        let t = |r: Option<vk::Extent2D>| r.map(|e| (e.width, e.height));
        let caps = tier2();
        // A 1080p target over a 240x135 image: 8x8 texels.
        assert_eq!(t(attachment_texel_size(ext(1920, 1080), ext(240, 135), &caps)), Some((8, 8)));
        // A tile that does not divide the target: ceil.
        assert_eq!(t(attachment_texel_size(ext(1921, 1081), ext(241, 136), &caps)), Some((8, 8)));
        // A 16x16 tile image on a device with 8x8 only: not used (not clamped onto wrong pixels).
        assert_eq!(attachment_texel_size(ext(1920, 1080), ext(120, 68), &caps), None);
        // A 4x4 tile image below the device minimum: not used.
        assert_eq!(attachment_texel_size(ext(1920, 1080), ext(480, 270), &caps), None);
        // A device range 8..16 takes either.
        let mut wide = caps;
        wide.texel_max = (16, 16);
        assert_eq!(t(attachment_texel_size(ext(1920, 1080), ext(120, 68), &wide)), Some((16, 16)));
        // Aspect-ratio limit.
        assert_eq!(attachment_texel_size(ext(1920, 1080), ext(240, 68), &wide), None);
        wide.texel_aspect = 2;
        assert_eq!(t(attachment_texel_size(ext(1920, 1080), ext(240, 68), &wide)), Some((8, 16)));
        // Empty extents.
        assert_eq!(attachment_texel_size(ext(0, 1080), ext(240, 135), &caps), None);
        assert_eq!(attachment_texel_size(ext(1920, 1080), ext(0, 0), &caps), None);
    }

    #[test]
    fn mode_parses_and_round_trips() {
        for m in [VrsMode::Native, VrsMode::Off] {
            assert_eq!(VrsMode::parse(m.as_str()), Some(m));
            assert_eq!(VrsMode::from_u8(m as u8), m);
        }
        assert_eq!(VrsMode::parse(" OFF "), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("1x1"), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("console"), Some(VrsMode::Native));
        assert_eq!(VrsMode::parse("sixteen"), None);
        assert_eq!(VrsMode::default(), VrsMode::Native);
    }
}

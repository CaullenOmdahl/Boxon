//! The title's D3D12 descriptions decoded from raw words, all from one place.
//!
//! Each description is the raw bytes of the Windows struct (`frame::views::View::Shader`/
//! `Unordered`/`Sampler`, the first ten words of a placed view, the six words of a target record).
//! Word positions are not counted by hand: they come from `#[repr(C)]` mirrors of the D3D12 structs
//! below (`offset_of!`), whose sizes are checked against the real ones at compile time. The D3D12
//! path reads the same words as the real structs (boxon-gpu-vk `descriptor/host.rs`
//! `srv_desc`/`uav_desc`, `descriptor.rs` `RtvRecord::host_desc`).
//!
//! **Correction (2026-11-26):** vkback read the SRV union from word 3. It starts at word 4: the
//! union holds a `UINT64` (`D3D12_BUFFER_SRV::FirstElement`), so it is 8-aligned and word 3 is
//! padding. Every non-placed buffer SRV then had a length of 0 and structured ones a stride equal
//! to their element count; texture SRVs of one level (the depth pyramid's `MostDetailedMip 3,
//! MipLevels 1`) viewed levels 0..3; the raw flag of buffer SRVs and UAVs came from the wrong word.

use ash::vk;
use std::mem::{offset_of, size_of};

/// `D3D12_SHADER_RESOURCE_VIEW_DESC`: the union's largest members (`D3D12_BUFFER_SRV`,
/// `D3D12_TEX2D_ARRAY_SRV`) are 24 bytes, its alignment 8 (`UINT64 FirstElement`).
#[repr(C)]
struct SrvDesc {
    format: u32,
    dimension: u32,
    mapping: u32,
    union: [u64; 3],
}
/// `D3D12_UNORDERED_ACCESS_VIEW_DESC`: the union's largest member is `D3D12_BUFFER_UAV` (32 bytes).
#[repr(C)]
struct UavDesc {
    format: u32,
    dimension: u32,
    union: [u64; 4],
}
/// `D3D12_RENDER_TARGET_VIEW_DESC`: union of 16 bytes, 8-aligned (`D3D12_BUFFER_RTV`).
#[repr(C)]
struct RtvDesc {
    format: u32,
    dimension: u32,
    union: [u64; 2],
}
/// `D3D12_DEPTH_STENCIL_VIEW_DESC`: union of 12 bytes of `UINT`s, 4-aligned.
#[repr(C)]
struct DsvDesc {
    format: u32,
    dimension: u32,
    flags: u32,
    union: [u32; 3],
}
#[repr(C)]
struct BufferSrv {
    first: u64,
    num: u32,
    stride: u32,
    flags: u32,
}
#[repr(C)]
struct BufferUav {
    first: u64,
    num: u32,
    stride: u32,
    counter_offset: u64,
    flags: u32,
}
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV`.
#[repr(C)]
struct StructureSrv {
    location: u64,
}
/// Texture SRV members, for where `ResourceMinLODClamp` sits: `D3D12_TEX1D_SRV`, `D3D12_TEX3D_SRV` and
/// `D3D12_TEXCUBE_SRV` share one layout, as do `D3D12_TEX1D_ARRAY_SRV` and `D3D12_TEXCUBE_ARRAY_SRV`.
#[repr(C)]
struct Tex1dSrv {
    most_detailed: u32,
    levels: u32,
    min_lod_clamp: f32,
}
#[repr(C)]
struct Tex1dArraySrv {
    most_detailed: u32,
    levels: u32,
    first_slice: u32,
    slices: u32,
    min_lod_clamp: f32,
}
#[repr(C)]
struct Tex2dSrv {
    most_detailed: u32,
    levels: u32,
    plane: u32,
    min_lod_clamp: f32,
}
#[repr(C)]
struct Tex2dArraySrv {
    most_detailed: u32,
    levels: u32,
    first_slice: u32,
    slices: u32,
    plane: u32,
    min_lod_clamp: f32,
}
/// `D3D12_TEX2D_UAV` and `D3D12_TEX2D_ARRAY_UAV`, for where `PlaneSlice` sits.
#[repr(C)]
struct Tex2dUav {
    mip: u32,
    plane: u32,
}
#[repr(C)]
struct Tex2dArrayUav {
    mip: u32,
    first_slice: u32,
    slices: u32,
    plane: u32,
}
/// `D3D12_SAMPLER_DESC`.
#[repr(C)]
struct SamplerDesc {
    filter: u32,
    address: [u32; 3],
    bias: f32,
    anisotropy: u32,
    compare: u32,
    border: [f32; 4],
    min_lod: f32,
    max_lod: f32,
}

// The real structs' sizes (d3d12.h): a mismatch means a mirror above is wrong.
const _: () = assert!(size_of::<SrvDesc>() == 40 && size_of::<UavDesc>() == 40);
const _: () = assert!(size_of::<RtvDesc>() == 24 && size_of::<DsvDesc>() == 24);
const _: () = assert!(size_of::<Tex1dSrv>() == 12 && size_of::<Tex1dArraySrv>() == 20 && size_of::<Tex2dSrv>() == 16 && size_of::<Tex2dArraySrv>() == 24);
const _: () = assert!(size_of::<Tex2dUav>() == 8 && size_of::<Tex2dArrayUav>() == 16);
const _: () = assert!(size_of::<BufferSrv>() == 24 && size_of::<BufferUav>() == 32 && size_of::<SamplerDesc>() == 52);

const fn word(byte: usize) -> usize {
    byte / 4
}
const SRV_UNION: usize = word(offset_of!(SrvDesc, union));
const UAV_UNION: usize = word(offset_of!(UavDesc, union));
const RTV_UNION: usize = word(offset_of!(RtvDesc, union));
const DSV_UNION: usize = word(offset_of!(DsvDesc, union));
/// `D3D12_BUFFER_SRV_FLAG_RAW` / `D3D12_BUFFER_UAV_FLAG_RAW`.
const FLAG_RAW: u32 = 1;

/// Number of description words of a sampler (`D3D12_SAMPLER_DESC`).
pub const SAMPLER_WORDS: usize = size_of::<SamplerDesc>() / 4;

/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`.
pub const SRV_STRUCTURE: u32 = 11;

/// A ray-tracing structure view's `Location`: the structure's address. Such a view has no resource
/// (D3D12: `pResource` must be null); on the console its descriptor is the address the walking
/// programs load from their table and add node offsets to.
pub fn structure(d: &[u32; 10]) -> u64 {
    let o = SRV_UNION + word(offset_of!(StructureSrv, location));
    u64::from(d[o]) | u64::from(d[o + 1]) << 32
}

/// A buffer view's `(FirstElement, NumElements, StructureByteStride, raw)`.
pub fn buffer(srv: bool, d: &[u32; 10]) -> (u64, u64, u32, bool) {
    let at = |o: usize, field: usize| d[o + word(field)];
    let (o, first, num, stride, flags) = if srv {
        (SRV_UNION, offset_of!(BufferSrv, first), offset_of!(BufferSrv, num), offset_of!(BufferSrv, stride), offset_of!(BufferSrv, flags))
    } else {
        (UAV_UNION, offset_of!(BufferUav, first), offset_of!(BufferUav, num), offset_of!(BufferUav, stride), offset_of!(BufferUav, flags))
    };
    (u64::from(at(o, first)) | u64::from(at(o, first + 4)) << 32, u64::from(at(o, num)), at(o, stride), at(o, flags) & FLAG_RAW != 0)
}

/// A texture SRV's `ResourceMinLODClamp` (absolute: a level of the resource, not of the view); 0 for
/// dimensions without one (buffers, multisampled).
pub fn srv_min_lod(d: &[u32; 10]) -> f32 {
    let at = |field: usize| f32::from_bits(d[SRV_UNION + word(field)]);
    let v = match d[1] {
        2 | 8 | 9 => at(offset_of!(Tex1dSrv, min_lod_clamp)),
        3 | 10 => at(offset_of!(Tex1dArraySrv, min_lod_clamp)),
        4 => at(offset_of!(Tex2dSrv, min_lod_clamp)),
        5 => at(offset_of!(Tex2dArraySrv, min_lod_clamp)),
        _ => 0.0,
    };
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

/// View type, first mip, mip count, first layer and layer count of a texture SRV/UAV of an image
/// with `mips` levels and `layers` layers; `None` for a dimension not handled.
pub fn range(srv: bool, d: &[u32; 10], mips: u32, layers: u32) -> Option<(vk::ImageViewType, u32, u32, u32, u32)> {
    let dim = d[1];
    // MipLevels -1 (and 0, which the console takes the same way) means "the rest".
    let rest = |m: u32, n: u32| if n == 0 || n == u32::MAX { mips.saturating_sub(m) } else { n.min(mips.saturating_sub(m)) };
    let span = |first: u32, n: u32| n.min(layers.saturating_sub(first));
    Some(if srv {
        // D3D12_TEX*_SRV: MostDetailedMip, MipLevels, then FirstArraySlice/First2DArrayFace and
        // ArraySize/NumCubes for arrays.
        let u = &d[SRV_UNION..];
        let (m, n, a, b) = (u[0], u[1], u[2], u[3]);
        match dim {
            2 => (vk::ImageViewType::TYPE_1D, m, rest(m, n), 0, 1),
            3 => (vk::ImageViewType::TYPE_1D_ARRAY, m, rest(m, n), a, span(a, b)),
            4 => (vk::ImageViewType::TYPE_2D, m, rest(m, n), 0, 1),
            5 => (vk::ImageViewType::TYPE_2D_ARRAY, m, rest(m, n), a, span(a, b)),
            // D3D12_TEX2DMS_SRV has no fields; D3D12_TEX2DMS_ARRAY_SRV: FirstArraySlice, ArraySize.
            6 => (vk::ImageViewType::TYPE_2D, 0, 1, 0, 1),
            7 => (vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, m, span(m, n)),
            8 => (vk::ImageViewType::TYPE_3D, m, rest(m, n), 0, 1),
            9 => (vk::ImageViewType::CUBE, m, rest(m, n), 0, 6),
            10 => (vk::ImageViewType::CUBE_ARRAY, m, rest(m, n), a, b.saturating_mul(6)),
            _ => return None,
        }
    } else {
        // D3D12_TEX*_UAV: MipSlice, then FirstArraySlice, ArraySize for arrays.
        let u = &d[UAV_UNION..];
        let (m, a, b) = (u[0], u[1], u[2]);
        match dim {
            2 => (vk::ImageViewType::TYPE_1D, m, 1, 0, 1),
            3 => (vk::ImageViewType::TYPE_1D_ARRAY, m, 1, a, span(a, b)),
            4 => (vk::ImageViewType::TYPE_2D, m, 1, 0, 1),
            5 => (vk::ImageViewType::TYPE_2D_ARRAY, m, 1, a, span(a, b)),
            // D3D12_UAV_DIMENSION_TEXTURE2DMS (no fields) and ..._TEXTURE2DMSARRAY (FirstArraySlice,
            // ArraySize).
            6 => (vk::ImageViewType::TYPE_2D, 0, 1, 0, 1),
            7 => (vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, m, span(m, a)),
            8 => (vk::ImageViewType::TYPE_3D, m, 1, 0, 1),
            _ => return None,
        }
    })
}

/// Whether a texture UAV of a depth-stencil texture names its stencil plane, as boxon-gpu-vk's
/// `twin_uav` (descriptor/host.rs:4123-4145) decides it: `PlaneSlice` 1 of a 2D or 2D-array view,
/// or a stencil view format (DXGI 22, 47). The console's X16_TYPELESS_G8_UINT (120) is the stencil
/// view of its 16-bit depth-stencil formats ([`components`] reads it so too); boxon-gpu-vk's list
/// leaves it out because it swaps console formats for PC ones before (`pc_format`).
pub fn uav_stencil(d: &[u32; 10]) -> bool {
    let u = UAV_UNION;
    let plane = match d[1] {
        4 => d[u + word(offset_of!(Tex2dUav, plane))],
        5 => d[u + word(offset_of!(Tex2dArrayUav, plane))],
        _ => 0,
    };
    plane == 1 || matches!(d[0], 22 | 47 | 120)
}

/// A depth view's read-only planes, `(depth, stencil)`: `D3D12_DSV_FLAG_READ_ONLY_DEPTH` (1) and
/// `D3D12_DSV_FLAG_READ_ONLY_STENCIL` (2) of its `Flags`.
pub fn dsv_read_only(d: &[u32; 6]) -> (bool, bool) {
    let f = d[word(offset_of!(DsvDesc, flags))];
    (f & 1 != 0, f & 2 != 0)
}

/// Whether a render target record without a texture still takes its attachment slot: a typed null
/// view (format and dimension given), as the D3D12 path's (boxon-gpu-vk draw.rs:1072-1085), so the
/// next live target does not move into it and the pixel shader's outputs reach the targets they name.
/// An undescribed one is left out, as there.
pub fn null_target_keeps_slot(desc: Option<[u32; 6]>) -> bool {
    desc.is_some_and(|d| d[0] != 0 && d[1] != 0)
}

/// What a render target (`depth` false) or depth view description names: (mip, first layer,
/// layer count; 0 or -1 = the rest).
pub fn target(depth: bool, d: &[u32; 6]) -> (u32, u32, u32) {
    let dim = d[1];
    let u = if depth { &d[DSV_UNION..] } else { &d[RTV_UNION..] };
    // RTV: 2 1D, 3 1D array, 4 2D, 5 2D array, 6 2DMS, 7 2DMS array, 8 3D.
    // DSV: 1 1D, 2 1D array, 3 2D, 4 2D array, 5 2DMS, 6 2DMS array.
    let (array, ms_array, ms) = if depth { (dim == 2 || dim == 4, dim == 6, dim == 5) } else { (dim == 3 || dim == 5, dim == 7, dim == 6) };
    let three_d = !depth && dim == 8;
    if ms_array {
        // FirstArraySlice, ArraySize.
        (0, u[0], u[1])
    } else if array || three_d {
        // MipSlice, FirstArraySlice/FirstWSlice, ArraySize/WSize.
        (u[0], u[1], u[2])
    } else if ms {
        (0, 0, 1)
    } else {
        (u[0], 0, 1)
    }
}

/// The render target description words that name mip `mip` and array slices (or 3D depth slices)
/// from `first`, `count` of them (0: the rest) of a texture of UAV dimension `dim` (2 1D, 3 1D
/// array, 4 2D, 5 2D array, 8 3D: the same numbers as the render target dimensions), in the image's
/// own format (`[0]` is 0). `None` for another dimension. For a partial clear of a UAV image through
/// its attachment view (`uavclear`).
pub fn rtv_of_range(dim: u32, mip: u32, first: u32, count: u32) -> Option<[u32; 6]> {
    if !matches!(dim, 2..=5 | 8) {
        return None;
    }
    let mut d = [0u32; 6];
    d[1] = dim;
    d[RTV_UNION..RTV_UNION + 3].copy_from_slice(&[mip, first, count]);
    Some(d)
}

/// A `D3D12_SAMPLER_DESC` as the shader translator's sampler description. The border colour is
/// one of Vulkan's three: transparent black, opaque black (black with alpha), else opaque white.
pub fn sampler(w: &[u32; SAMPLER_WORDS]) -> crate::shader::SamplerDesc {
    let at = |field: usize| w[word(field)];
    let f = |field: usize| f32::from_bits(at(field));
    let b = word(offset_of!(SamplerDesc, border));
    let border = if w[b..b + 4] == [0; 4] {
        0
    } else if w[b..b + 3] == [0; 3] {
        1
    } else {
        2
    };
    let a = offset_of!(SamplerDesc, address);
    crate::shader::SamplerDesc {
        filter: at(offset_of!(SamplerDesc, filter)),
        address: [at(a), at(a + 4), at(a + 8)],
        bias: f(offset_of!(SamplerDesc, bias)),
        aniso: at(offset_of!(SamplerDesc, anisotropy)),
        cmp: at(offset_of!(SamplerDesc, compare)),
        border,
        border_rgba: Some([f32::from_bits(w[b]), f32::from_bits(w[b + 1]), f32::from_bits(w[b + 2]), f32::from_bits(w[b + 3])]),
        min_lod: f(offset_of!(SamplerDesc, min_lod)),
        max_lod: f(offset_of!(SamplerDesc, max_lod)),
    }
}

/// The Vulkan border colour of a sampler, as vkd3d-proton (resource.c:8505-8540
/// `vk_border_color_from_d3d12`): a heap sampler's colour that is exactly transparent black, opaque
/// black or opaque white keeps its enum, any other is FLOAT_CUSTOM with that colour where the device
/// can (`custom`: VK_EXT_custom_border_color without format, within its sampler budget), else
/// transparent black (vkd3d's fallback). Static samplers carry the enum (D3D12_STATIC_BORDER_COLOR).
/// vkback made every non-black heap colour opaque white.
pub fn border_color(q: &crate::shader::SamplerDesc, custom: bool) -> (ash::vk::BorderColor, Option<[f32; 4]>) {
    use ash::vk::BorderColor as B;
    let Some(c) = q.border_rgba else {
        return (match q.border { 1 => B::FLOAT_OPAQUE_BLACK, 2 => B::FLOAT_OPAQUE_WHITE, _ => B::FLOAT_TRANSPARENT_BLACK }, None);
    };
    let bits = c.map(f32::to_bits);
    let one = 1.0f32.to_bits();
    match bits {
        [0, 0, 0, 0] => (B::FLOAT_TRANSPARENT_BLACK, None),
        [0, 0, 0, a] if a == one => (B::FLOAT_OPAQUE_BLACK, None),
        b if b == [one; 4] => (B::FLOAT_OPAQUE_WHITE, None),
        _ if custom => (B::FLOAT_CUSTOM_EXT, Some(c)),
        _ => (B::FLOAT_TRANSPARENT_BLACK, None),
    }
}

/// A sampler description made valid for vkCreateSampler: LOD bounds as boxon-gpu-vk's
/// `sampler::finite_lod` (NaN -> 0 for the minimum, -> the minimum for the maximum, infinities clamped,
/// the maximum at least the minimum; VUID-VkSamplerCreateInfo-maxLod-01973), the bias NaN -> 0 and
/// within the device's `max_bias` (VUID-VkSamplerCreateInfo-mipLodBias-01069; D3D12's own range is
/// -16..15.99), and anisotropy as vkd3d-proton (resource.c:8657-8661: under 1 it is off, at most 16).
/// Console samplers come through `console_sampler` sanitised already; this also covers the title's
/// D3D12-form heap samplers and the static ones.
pub fn sanitise_sampler(q: &crate::shader::SamplerDesc, max_bias: f32) -> crate::shader::SamplerDesc {
    let finite = |v: f32, fallback: f32| if v.is_nan() { fallback } else { v.clamp(-f32::MAX, f32::MAX) };
    let min_lod = finite(q.min_lod, 0.0);
    let max_lod = finite(q.max_lod, min_lod).max(min_lod);
    let bias = if q.bias.is_nan() { 0.0 } else { q.bias.clamp(-max_bias, max_bias) };
    crate::shader::SamplerDesc { min_lod, max_lod, bias, aniso: q.aniso.min(16), ..*q }
}

/// Room for one more custom border colour sampler (maxCustomBorderColorSamplers is 4096 on RADV;
/// vkd3d-proton counts them the same way, resource.c:8704-8722, and falls back past the limit).
pub fn custom_border_room() -> bool {
    static MADE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4000
}

/// `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`: each component from its own memory component.
const DEFAULT_MAPPING: u32 = 0x1688;
/// Bit of a packed component word ([`components`]) that selects the stencil aspect.
pub const STENCIL_ASPECT: u32 = 1 << 31;

/// The components of a texture view, packed one `VkComponentSwizzle` per byte (r lowest), with
/// [`STENCIL_ASPECT`] set for a view of the stencil plane; 0 = identity on the default aspect.
/// As vkd3d-proton: `vkd3d_set_view_swizzle_for_format` (resource.c:5590) for the view's DXGI format
/// `view_fmt` (stencil views (0,R,0,0), B8G8R8X8 with alpha 1; A8_UNORM uses `VK_FORMAT_A8_UNORM_KHR`
/// natively), then, for an SRV (`srv`), `vk_component_mapping_compose` with its `Shader4ComponentMapping`
/// (`vk_component_mapping_from_d3d12`, resource.c:5646-5730, applied at 5799). UAVs take no swizzle
/// (vkd3d's `allowed_swizzle` is false for them; Vulkan forbids swizzled storage views).
pub fn components(srv: bool, d: &[u32; 10], depth_image: bool) -> u32 {
    use vk::ComponentSwizzle as S;
    if !srv {
        return 0;
    }
    let view_fmt = d[0];
    // DXGI X32_TYPELESS_G8X24_UINT (22), X24_TYPELESS_G8_UINT (47) and the console's
    // X16_TYPELESS_G8_UINT (120): the stencil plane, read as the green component.
    let stencil = depth_image && matches!(view_fmt, 22 | 47 | 120);
    let mut c = [S::R, S::G, S::B, S::A];
    if stencil {
        c = [S::ZERO, S::R, S::ZERO, S::ZERO];
    } else if matches!(view_fmt, 88 | 93) {
        c[3] = S::ONE;
    }
    let mapping = d[word(offset_of!(SrvDesc, mapping))];
    if mapping != DEFAULT_MAPPING {
        let base = c;
        for (i, out) in c.iter_mut().enumerate() {
            *out = match (mapping >> (3 * i)) & 7 {
                m @ 0..=3 => base[m as usize],
                4 => S::ZERO,
                5 => S::ONE,
                _ => base[i],
            };
        }
    }
    if !stencil && c == [S::R, S::G, S::B, S::A] {
        return 0;
    }
    c.iter().enumerate().fold(if stencil { STENCIL_ASPECT } else { 0 }, |w, (i, s)| w | (s.as_raw() as u32) << (8 * i))
}

/// The `VkComponentMapping` of a packed component word ([`components`]), aspect bit left out.
pub fn mapping(w: u32) -> vk::ComponentMapping {
    let w = w & !STENCIL_ASPECT;
    let s = |i: u32| vk::ComponentSwizzle::from_raw(((w >> (8 * i)) & 0xff) as i32);
    vk::ComponentMapping { r: s(0), g: s(1), b: s(2), a: s(3) }
}

impl crate::VulkanBackend {
    /// A render target without an image at draw time: a typed null view takes its slot as a null
    /// attachment (its writes dropped, as D3D12's null RTV), an undescribed one is left out
    /// (`null_target_keeps_slot`). Whether the target was handled; vkback dropped the whole draw.
    pub(crate) fn null_target(&mut self, t: &frame::backend::TargetRef, colors: &mut Vec<ash::vk::RenderingAttachmentInfo<'static>>) -> bool {
        if null_target_keeps_slot(t.desc) {
            self.note("null render target view keeps its slot (null attachment)", || format!("handle {:#x} resource {:#x}", t.handle, t.resource));
            colors.push(ash::vk::RenderingAttachmentInfo::default());
        } else {
            self.fail("render target without image or description left out", || format!("handle {:#x} resource {:#x}", t.handle, t.resource));
        }
        true
    }
}

/// boxon-gpu-vk `sampler::console`: the console's 27-word sampler description as the D3D12 13-word one.
pub(crate) fn console_sampler(words: &[u32; 27]) -> [u32; 13] {
    let (mag, min, mip, mode) = (words[1], words[2], words[3], words[5]);
    let linear = |f: u32| u32::from(f == 1 || f == 3);
    let aniso = mag >= 2 || min >= 2;
    let compare = words[16];
    let compares = (2..=7).contains(&compare);
    let reduction = match mode {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    // boxon-gpu-vk `sampler::Fields::host`: anisotropic with point mips (Vulkan has it, so its
    // `aniso_point_mip` is true here), LODs made finite, max at least min, and no mip filter
    // clamping sampling to the minimum LOD.
    let filter = if aniso { 0x54 | u32::from(mip == 2) } else { linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2) };
    let lod = |w: u32, fallback: f32| {
        let v = f32::from_bits(w);
        if v.is_nan() { fallback } else { v.clamp(-f32::MAX, f32::MAX) }
    };
    let min_lod = lod(words[9], 0.0);
    let max_lod = if mip == 0 { min_lod } else { lod(words[10], min_lod).max(min_lod) };
    let bias = f32::from_bits(words[11]);
    let bias = if bias.is_nan() { 0.0 } else { bias.clamp(-16.0, 15.99) };
    // Address modes outside 1..=5 become clamp, as there (boxon-gpu-vk sampler.rs `address_mode`). The
    // console's encoding of these words is not proven (the reference's 1..=5 are D3D12's enum): a value
    // outside it is a rule-32 error, so a title that uses another encoding shows up at once.
    let address = |m: u32| {
        if (1..=5).contains(&m) {
            m
        } else {
            umem::loud::fail("console sampler address mode outside 1..5 (clamp taken)", || format!("vkback: mode {m}; sampler words {words:x?}"));
            3
        }
    };
    if aniso && !(1..=16).contains(&words[13]) {
        // boxon-gpu-vk `Fields::host` clamps to 1..=16 too; a log2 encoding would land here (rule 32).
        umem::loud::fail("console sampler anisotropy outside 1..16 (clamped)", || format!("vkback: anisotropy word {}; sampler words {words:x?}", words[13]));
    }
    [
        reduction << 7 | filter,
        address(words[6]),
        address(words[7]),
        address(words[8]),
        bias.to_bits(),
        if aniso { words[13].clamp(1, 16) } else { 1 },
        if reduction == 1 { compare } else { 1 },
        words[17],
        words[18],
        words[19],
        words[20],
        min_lod.to_bits(),
        max_lod.to_bits(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unions_sit_where_the_windows_abi_puts_them() {
        assert_eq!((SRV_UNION, UAV_UNION, RTV_UNION, DSV_UNION), (4, 2, 2, 3));
        assert_eq!(SAMPLER_WORDS, 13);
    }

    // Words as the title wrote them (instance-node run b1-structview, vk.log census sample).
    #[test]
    fn a_structure_views_location_is_the_unions_first_quadword() {
        // D3D12_SHADER_RESOURCE_VIEW_DESC { Format 0, ViewDimension 11, Shader4ComponentMapping 0x1688, pad,
        // RaytracingAccelerationStructure.Location }: words 4 and 5 (boxon-gpu-vk `view_address`,
        // 9a9091d1, reads the same two).
        assert_eq!(structure(&[0, SRV_STRUCTURE, 0x1688, 0, 0x605a_9300, 0xd, 0, 0, 0, 0]), 0xd_605a_9300);
        assert_eq!(structure(&[0, SRV_STRUCTURE, 0x1688, 0, 0x5f60_f700, 0xd, 0, 0, 0, 0]), 0xd_5f60_f700);
        // The padding word and what follows the union's first quadword do not count.
        assert_eq!(structure(&[0, SRV_STRUCTURE, 0x1688, 0xdead_beef, 0x3456_7800, 0x12, 7, 8, 9, 10]), 0x12_3456_7800);
        assert_eq!(structure(&[0, SRV_STRUCTURE, 0x1688, 0, 0, 0, 0, 0, 0, 0]), 0);
    }

    // Words as the title wrote them (port2 vk13 trace frame).
    #[test]
    fn buffer_srvs_read_the_union_from_word_4() {
        // Structured: 32768 elements of 64 bytes.
        assert_eq!(buffer(true, &[0, 1, 5768, 0, 0, 0, 32768, 64, 0, 0]), (0, 32768, 64, false));
        // Typed R32_UINT: 16386 elements.
        assert_eq!(buffer(true, &[42, 1, 5768, 0, 0, 0, 16386, 0, 0, 0]), (0, 16386, 0, false));
        // Raw (placed, R32_TYPELESS): 72 dwords, flags RAW.
        assert_eq!(buffer(true, &[39, 1, 5768, 0, 0, 0, 72, 0, 1, 13]), (0, 72, 0, true));
    }

    // Words as the title wrote them (textures t13 trace): the two UAVs of the 2560x1440 D16S8
    // texture the tiled lighting writes, R16_UNORM of the depth plane and R8_UINT of plane 1.
    #[test]
    fn uav_planes_follow_twin_uav() {
        assert!(!uav_stencil(&[56, 4, 0, 0, 0, 0, 0, 0, 54066480, 0]));
        assert!(uav_stencil(&[62, 4, 0, 1, 0, 0, 0, 0, 54066480, 0]));
        // 2D array: PlaneSlice after MipSlice, FirstArraySlice, ArraySize.
        assert!(uav_stencil(&[62, 5, 0, 0, 2, 1, 0, 0, 0, 0]));
        assert!(!uav_stencil(&[62, 5, 0, 1, 1, 0, 0, 0, 0, 0]));
        // A stencil view format names the plane without PlaneSlice.
        assert!(uav_stencil(&[47, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn components_follow_vkd3d() {
        use vk::ComponentSwizzle as S;
        let m = |w: u32| { let c = mapping(w); [c.r, c.g, c.b, c.a] };
        let srv = |fmt: u32, map: u32| [fmt, 4, map, 0, 0, 1, 0, 0, 0, 0];
        // The default mapping on a plain format: identity.
        assert_eq!(components(true, &srv(28, 5768), false), 0);
        // A8_UNORM uses native A8_UNORM_KHR: identity swizzle already samples (0, 0, 0, A).
        assert_eq!(components(true, &srv(65, 5768), false), 0);
        // A stencil view of a depth image: the stencil aspect, read as green.
        let w = components(true, &srv(22, 5768), true);
        assert_ne!(w & STENCIL_ASPECT, 0);
        assert_eq!(m(w), [S::ZERO, S::R, S::ZERO, S::ZERO]);
        // X8: alpha 1. A mapping (r from memory 2, then 1, 0, force 1): composed after the format's.
        assert_eq!(mapping(components(true, &srv(88, 5768), false)).a, S::ONE);
        let bgr1 = 2 | 1 << 3 | 5 << 9;
        assert_eq!(m(components(true, &srv(28, bgr1), false)), [S::B, S::G, S::R, S::ONE]);
        // UAVs: none.
        assert_eq!(components(false, &srv(65, 5768), false), 0);
    }

    #[test]
    fn buffer_uavs_read_the_union_from_word_2() {
        // Raw R32_TYPELESS UAV of 8192 dwords: flags RAW at word 8 (after the counter offset).
        assert_eq!(buffer(false, &[39, 1, 0, 0, 8192, 0, 0, 0, 1, 28671]), (0, 8192, 0, true));
        assert_eq!(buffer(false, &[0, 1, 0, 0, 384, 16, 0, 0, 0, 28671]), (0, 384, 16, false));
    }

    #[test]
    fn array_and_multisampled_dimensions_decode() {
        // SRV 1D array (dim 3): MostDetailedMip 1, MipLevels -1, FirstArraySlice 2, ArraySize 3.
        let d = [28, 3, 5768, 0, 1, u32::MAX, 2, 3, 0, 0];
        assert_eq!(range(true, &d, 4, 8), Some((vk::ImageViewType::TYPE_1D_ARRAY, 1, 3, 2, 3)));
        // SRV 2DMS array (dim 7): FirstArraySlice 1, ArraySize 9 (clamped to the 4 layers left).
        let d = [28, 7, 5768, 0, 1, 9, 0, 0, 0, 0];
        assert_eq!(range(true, &d, 1, 5), Some((vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, 1, 4)));
        // UAV 1D array (dim 3): MipSlice 2, FirstArraySlice 0, ArraySize 2.
        let d = [28, 3, 2, 0, 2, 0, 0, 0, 0, 0];
        assert_eq!(range(false, &d, 4, 2), Some((vk::ImageViewType::TYPE_1D_ARRAY, 2, 1, 0, 2)));
        assert_eq!(range(true, &[28, 6, 5768, 0, 0, 0, 0, 0, 0, 0], 1, 1), Some((vk::ImageViewType::TYPE_2D, 0, 1, 0, 1)));
    }

    #[test]
    fn texture_views_take_their_mip_range() {
        // The depth pyramid's levels: MostDetailedMip 3, MipLevels 1; the culling's whole pyramid.
        assert_eq!(range(true, &[41, 4, 5768, 0, 3, 1, 0, 0, 0, 0], 10, 1), Some((vk::ImageViewType::TYPE_2D, 3, 1, 0, 1)));
        assert_eq!(range(true, &[41, 4, 5768, 0, 0, 10, 0, 0, 0, 0], 10, 1), Some((vk::ImageViewType::TYPE_2D, 0, 10, 0, 1)));
        assert_eq!(range(true, &[41, 4, 5768, 0, 0, u32::MAX, 0, 0, 0, 0], 10, 1), Some((vk::ImageViewType::TYPE_2D, 0, 10, 0, 1)));
        // A 7-slice array, one level.
        assert_eq!(range(true, &[10, 5, 5768, 0, 0, 1, 0, 7, 0, 0], 1, 7), Some((vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, 0, 7)));
        // UAV of pyramid level 6.
        assert_eq!(range(false, &[41, 4, 6, 0, 4206993264, 28671, 4072257730, 28671, 427620288, 13], 10, 1), Some((vk::ImageViewType::TYPE_2D, 6, 1, 0, 1)));
    }

    #[test]
    fn srv_min_lod_clamp_sits_per_dimension() {
        let c = 3.0f32.to_bits();
        // 2D: MostDetailedMip, MipLevels, PlaneSlice, clamp (word 7).
        assert_eq!(srv_min_lod(&[71, 4, 5768, 0, 0, u32::MAX, 0, c, 0, 0]), 3.0);
        // 2D array: clamp after PlaneSlice (word 9); cube (dim 9) and 3D (8) at word 6.
        assert_eq!(srv_min_lod(&[71, 5, 5768, 0, 0, u32::MAX, 0, 4, 0, c]), 3.0);
        assert_eq!(srv_min_lod(&[71, 9, 5768, 0, 0, u32::MAX, c, 0, 0, 0]), 3.0);
        // Cube array (10): word 8. Buffers and multisampled have none.
        assert_eq!(srv_min_lod(&[71, 10, 5768, 0, 0, u32::MAX, 0, 1, c, 0]), 3.0);
        assert_eq!(srv_min_lod(&[71, 1, 5768, 0, 0, 0, c, 0, 0, 0]), 0.0);
        assert_eq!(srv_min_lod(&[71, 4, 5768, 0, 0, u32::MAX, 0, 0, 0, 0]), 0.0);
    }

    #[test]
    fn border_colours_keep_standard_enums_and_customs() {
        use ash::vk::BorderColor as B;
        let q = |c: [f32; 4]| crate::shader::SamplerDesc { filter: 0, address: [4; 3], bias: 0.0, aniso: 1, cmp: 1, border: 0, border_rgba: Some(c), min_lod: 0.0, max_lod: 1.0 };
        assert_eq!(border_color(&q([0.0, 0.0, 0.0, 1.0]), true), (B::FLOAT_OPAQUE_BLACK, None));
        assert_eq!(border_color(&q([1.0; 4]), true), (B::FLOAT_OPAQUE_WHITE, None));
        assert_eq!(border_color(&q([0.5, 0.25, 0.0, 1.0]), true), (B::FLOAT_CUSTOM_EXT, Some([0.5, 0.25, 0.0, 1.0])));
        assert_eq!(border_color(&q([0.0, 0.0, 0.0, 0.5]), false), (B::FLOAT_TRANSPARENT_BLACK, None));
        let st = crate::shader::SamplerDesc { border: 2, border_rgba: None, ..q([0.0; 4]) };
        assert_eq!(border_color(&st, true), (B::FLOAT_OPAQUE_WHITE, None));
    }

    #[test]
    fn samplers_get_valid_lods_and_bias() {
        let q = crate::shader::SamplerDesc { filter: 0x55, address: [1; 3], bias: f32::NAN, aniso: 0, cmp: 1, border: 0, border_rgba: None, min_lod: f32::NAN, max_lod: -3.0 };
        let s = sanitise_sampler(&q, 15.99);
        assert_eq!((s.min_lod, s.max_lod, s.bias, s.aniso), (0.0, 0.0, 0.0, 0));
        let q = crate::shader::SamplerDesc { bias: 40.0, aniso: 64, min_lod: 2.0, max_lod: f32::INFINITY, ..q };
        let s = sanitise_sampler(&q, 15.99);
        assert_eq!((s.min_lod, s.max_lod, s.bias, s.aniso), (2.0, f32::MAX, 15.99, 16));
        assert_eq!(sanitise_sampler(&crate::shader::SamplerDesc { max_lod: f32::NAN, ..q }, 15.99).max_lod, 2.0);
    }

    #[test]
    fn typed_null_targets_keep_their_slot() {
        assert!(null_target_keeps_slot(Some([28, 4, 0, 0, 0, 0])));
        assert!(!null_target_keeps_slot(Some([0, 4, 0, 0, 0, 0])));
        assert!(!null_target_keeps_slot(Some([28, 0, 0, 0, 0, 0])));
        assert!(!null_target_keeps_slot(None));
    }

    #[test]
    fn target_views_take_their_subresource() {
        // RTV 2D array, MipSlice 1, slices 2..5: union at word 2.
        assert_eq!(target(false, &[10, 5, 1, 2, 3, 0]), (1, 2, 3));
        assert_eq!(target(false, &[28, 4, 2, 0, 0, 0]), (2, 0, 1));
        // DSV 2D (dimension 3), MipSlice 1: union at word 3 (after Flags).
        assert_eq!(target(true, &[40, 3, 0, 1, 0, 0]), (1, 0, 1));
        assert_eq!(target(true, &[40, 4, 0, 0, 5, 1]), (0, 5, 1));
        assert_eq!(dsv_read_only(&[20, 3, 3, 0, 0, 0]), (true, true));
        assert_eq!(dsv_read_only(&[20, 3, 1, 0, 0, 0]), (true, false));
    }

    #[test]
    fn samplers_decode() {
        // The pyramid's static sampler as a heap description: point, clamp, NEVER, LOD 0..12.
        let w = [0, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 12.0f32.to_bits()];
        let s = sampler(&w);
        assert_eq!((s.filter, s.address, s.aniso, s.cmp, s.border, s.max_lod), (0, [3, 3, 3], 1, 1, 0, 12.0));
        let mut w = w;
        w[10] = 1.0f32.to_bits();
        assert_eq!(sampler(&w).border, 1);
    }
}

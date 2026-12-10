//! DXGI format numbers to Vulkan formats.
use ash::vk::Format as F;

/// (Vulkan format, bytes per texel). `depth_ok`: the resource may be a depth
/// target, so typeless formats with a depth twin map to the depth format.
pub fn dxgi(f: u32, depth_ok: bool) -> Option<(F, u32)> {
    Some(match f {
        1 | 3 => (F::R32G32B32A32_UINT, 16),
        2 => (F::R32G32B32A32_SFLOAT, 16),
        4 => (F::R32G32B32A32_SINT, 16),
        5 | 7 => (F::R32G32B32_UINT, 12),
        6 => (F::R32G32B32_SFLOAT, 12),
        8 => (F::R32G32B32_SINT, 12),
        9 | 12 => (F::R16G16B16A16_UINT, 8),
        10 => (F::R16G16B16A16_SFLOAT, 8),
        11 => (F::R16G16B16A16_UNORM, 8),
        13 => (F::R16G16B16A16_SNORM, 8),
        14 => (F::R16G16B16A16_SINT, 8),
        15 | 17 => (F::R32G32_UINT, 8),
        16 => (F::R32G32_SFLOAT, 8),
        18 => (F::R32G32_SINT, 8),
        19 | 20 | 21 | 22 => (F::D32_SFLOAT_S8_UINT, 8),
        23 | 25 => (F::A2B10G10R10_UINT_PACK32, 4),
        24 => (F::A2B10G10R10_UNORM_PACK32, 4),
        26 => (F::B10G11R11_UFLOAT_PACK32, 4),
        27 | 30 => (F::R8G8B8A8_UINT, 4),
        28 => (F::R8G8B8A8_UNORM, 4),
        29 => (F::R8G8B8A8_SRGB, 4),
        31 => (F::R8G8B8A8_SNORM, 4),
        32 => (F::R8G8B8A8_SINT, 4),
        33 | 36 => (F::R16G16_UINT, 4),
        34 => (F::R16G16_SFLOAT, 4),
        35 => (F::R16G16_UNORM, 4),
        37 => (F::R16G16_SNORM, 4),
        38 => (F::R16G16_SINT, 4),
        39 if depth_ok => (F::D32_SFLOAT, 4),
        39 | 42 => (F::R32_UINT, 4),
        40 => (F::D32_SFLOAT, 4),
        41 => (F::R32_SFLOAT, 4),
        43 => (F::R32_SINT, 4),
        // D24_UNORM_S8_UINT and its views: RADV offers no D24S8 (AMD hardware has none);
        // D32_SFLOAT_S8_UINT is the depth/stencil format it does offer (bytes: the console's).
        44 | 45 | 46 | 47 => (F::D32_SFLOAT_S8_UINT, 4),
        48 | 50 => (F::R8G8_UINT, 2),
        49 => (F::R8G8_UNORM, 2),
        51 => (F::R8G8_SNORM, 2),
        52 => (F::R8G8_SINT, 2),
        53 if depth_ok => (F::D16_UNORM, 2),
        53 | 57 => (F::R16_UINT, 2),
        54 => (F::R16_SFLOAT, 2),
        55 => (F::D16_UNORM, 2),
        56 => (F::R16_UNORM, 2),
        58 => (F::R16_SNORM, 2),
        59 => (F::R16_SINT, 2),
        60 | 62 => (F::R8_UINT, 1),
        61 => (F::R8_UNORM, 1),
        65 => (F::A8_UNORM_KHR, 1),
        63 => (F::R8_SNORM, 1),
        64 => (F::R8_SINT, 1),
        70 | 71 => (F::BC1_RGBA_UNORM_BLOCK, 8),
        72 => (F::BC1_RGBA_SRGB_BLOCK, 8),
        73 | 74 => (F::BC2_UNORM_BLOCK, 16),
        75 => (F::BC2_SRGB_BLOCK, 16),
        76 | 77 => (F::BC3_UNORM_BLOCK, 16),
        78 => (F::BC3_SRGB_BLOCK, 16),
        79 | 80 => (F::BC4_UNORM_BLOCK, 8),
        81 => (F::BC4_SNORM_BLOCK, 8),
        82 | 83 => (F::BC5_UNORM_BLOCK, 16),
        84 => (F::BC5_SNORM_BLOCK, 16),
        85 => (F::R5G6B5_UNORM_PACK16, 2),
        86 => (F::A1R5G5B5_UNORM_PACK16, 2),
        94 | 95 => (F::BC6H_UFLOAT_BLOCK, 16),
        96 => (F::BC6H_SFLOAT_BLOCK, 16),
        97 | 98 => (F::BC7_UNORM_BLOCK, 16),
        99 => (F::BC7_SRGB_BLOCK, 16),
        87 => (F::B8G8R8A8_UNORM, 4),
        // Console formats (d3d12_x): D16_UNORM_S8_UINT and its depth and stencil views.
        118 => (F::D16_UNORM_S8_UINT, 4),
        119 if depth_ok => (F::D16_UNORM_S8_UINT, 4),
        119 => (F::R16_UNORM, 2),
        120 if depth_ok => (F::D16_UNORM_S8_UINT, 4),
        120 => (F::R8_UINT, 1),
        91 => (F::B8G8R8A8_SRGB, 4),
        _ => {
            let m = frame::vkformat::vk_format(f).filter(|m| m.vk != 0)?;
            // Bytes per texel (per block) from the console layout's table, not a guess of 4
            // (115, B4G4R4A4, is 2).
            // A format the table lacks still gets 4 (as before), but loudly (rule 32).
            let bytes = frame::tiling::format(f).map_or_else(
                || {
                    umem::loud::fail("format without bytes per texel in the tiling table (4 assumed)", || format!("vkback: DXGI format {f} -> Vulkan {}", m.vk));
                    4
                },
                |t| t.bytes,
            );
            (F::from_raw(m.vk as i32), bytes)
        }
    })
}

/// The linear twin of an sRGB format a storage view can name (boxon-gpu-vk resource.rs:636 `SRGB`:
/// DXGI 29 -> 28, 91 -> 87, 93 -> 88).
pub fn linear_of(f: F) -> Option<F> {
    match f {
        F::R8G8B8A8_SRGB => Some(F::R8G8B8A8_UNORM),
        F::B8G8R8A8_SRGB => Some(F::B8G8R8A8_UNORM),
        F::A8B8G8R8_SRGB_PACK32 => Some(F::A8B8G8R8_UNORM_PACK32),
        _ => None,
    }
}

/// The sRGB twin of a linear UNORM format, if one exists (`VK_KHR_image_format_list` DCC-compatible pair).
pub fn srgb_of(f: F) -> Option<F> {
    match f {
        F::R8G8B8A8_UNORM => Some(F::R8G8B8A8_SRGB),
        F::B8G8R8A8_UNORM => Some(F::B8G8R8A8_SRGB),
        F::A8B8G8R8_UNORM_PACK32 => Some(F::A8B8G8R8_SRGB_PACK32),
        _ => None,
    }
}

/// Returns `true` when `a` and `b` belong to the same `_UNORM <-> _SRGB` DCC-compatible format pair.
#[inline]
pub fn dcc_view_compatible(a: F, b: F) -> bool {
    a == b || linear_of(a) == Some(b) || linear_of(b) == Some(a)
}

/// Returns `true` for DXGI `_TYPELESS` resource format codes that may be reinterpreted across
/// `UINT`/`SINT`/`FLOAT`/`UNORM` view families via `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`.
#[inline]
pub const fn is_typeless_dxgi(f: u32) -> bool {
    matches!(
        f,
        1 | 5 | 9 | 15 | 19 | 21 | 22 | 23 | 27 | 33 | 39 | 44 | 46 | 47 | 48 | 53 | 60
            | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97 | 119 | 120
    )
}

pub fn is_depth(f: F) -> bool {
    matches!(f, F::D32_SFLOAT | F::D16_UNORM | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT | F::D16_UNORM_S8_UINT)
}
pub fn has_stencil(f: F) -> bool {
    matches!(f, F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT | F::D16_UNORM_S8_UINT)
}

/// D3D12_BLEND to a Vulkan blend factor.
pub fn blend_factor(b: u32) -> ash::vk::BlendFactor {
    use ash::vk::BlendFactor as B;
    match b {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

/// D3D12_BLEND_OP to a Vulkan blend op.
pub fn blend_op(o: u32) -> ash::vk::BlendOp {
    use ash::vk::BlendOp as O;
    match o {
        2 => O::SUBTRACT,
        3 => O::REVERSE_SUBTRACT,
        4 => O::MIN,
        5 => O::MAX,
        _ => O::ADD,
    }
}

/// Total byte size declared in a DXBC container header, if valid and within `container.len()`.
pub fn container_size(container: &[u8]) -> Option<usize> {
    if container.get(..4) != Some(b"DXBC") || container.len() < 32 {
        return None;
    }
    let sz = u32::from_le_bytes(container.get(24..28)?.try_into().ok()?) as usize;
    (sz >= 32 && sz <= container.len()).then_some(sz)
}

/// Shader store stage name (`"pixel"`, `"vertex"`, `"compute"`, `"mesh"`, `"amplification"`)
/// parsed from a DXBC container's `DXIL`, `SHDR`, `SHEX`, or `ACCC` part.
pub fn container_stage(container: &[u8]) -> Option<&'static str> {
    let sz = container_size(container)?;
    let slice = &container[..sz];
    let u = |o: usize| slice.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let parts = u(28)? as usize;
    for i in 0..parts {
        let off = u(32 + 4 * i)? as usize;
        match slice.get(off..off + 4) {
            Some(b"DXIL" | b"SHDR" | b"SHEX") => {
                let ver = u(off + 8)?;
                return match (ver >> 16) as u16 {
                    0 => Some("pixel"),
                    1 => Some("vertex"),
                    5 => Some("compute"),
                    13 => Some("mesh"),
                    14 => Some("amplification"),
                    _ => None,
                };
            }
            Some(b"ACCC") => return Some("compute"),
            _ => {}
        }
    }
    None
}

/// The input signature of a DXBC container (ISG1, or ISGN): (semantic name, index, register,
/// system value).
pub fn input_signature(container: &[u8]) -> Vec<(String, u32, u32, u32)> {
    let u = |o: usize| container.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut out = vec![];
    if container.get(..4) != Some(b"DXBC") {
        return out;
    }
    let Some(parts) = u(28) else { return out };
    for i in 0..parts as usize {
        let Some(off) = u(32 + 4 * i) else { break };
        let off = off as usize;
        let four = container.get(off..off + 4);
        let (stride, isg1) = match four {
            Some(b"ISG1") => (32, true),
            Some(b"ISGN") => (24, false),
            _ => continue,
        };
        let data = off + 8;
        let (Some(n), Some(first)) = (u(data), u(data + 4)) else { break };
        for e in 0..n as usize {
            let at = data + first as usize + e * stride;
            let at = if isg1 { at + 4 } else { at };
            let (Some(name_off), Some(index), Some(sysval), Some(reg)) = (u(at), u(at + 4), u(at + 8), u(at + 16)) else { break };
            let name_at = data + name_off as usize;
            let name: String = container.get(name_at..).unwrap_or(&[]).iter().take_while(|&&c| c != 0).map(|&c| c as char).collect();
            out.push((name, index, reg, sysval));
        }
        break;
    }
    out
}

pub fn is_bc(f: F) -> bool {
    matches!(f.as_raw(), 131..=146)
}

/// DXGI integer formats (UINT/SINT): typed integer views, for the stride table.
pub fn is_integer(f: u32) -> bool {
    integer_signed(f).is_some()
}

/// Whether a DXGI format is an integer one, and if so whether signed: `Some(false)` UINT,
/// `Some(true)` SINT, `None` otherwise (boxon-gpu-vk descriptor/host.rs `view_kind`).
pub fn integer_signed(f: u32) -> Option<bool> {
    match f {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// Stride table bits of a typed buffer view of an integer format, and of a signed one: copies of
/// boxon-vkshader's `VIEW_INTEGER` and `VIEW_SIGNED` (vkback links boxon-vkshader only for tests;
/// `view_kind_marks_integer_formats` fails when they drift).
pub const VIEW_AS: u32 = 1 << 29;
pub const VIEW_INTEGER: u32 = 1 << 31;
pub const VIEW_SIGNED: u32 = 1 << 30;
/// Typed 16-bit view has a valid `R16*_UINT` companion at `index + RAW_TWIN` (`_FLOAT`/`_UINT`/`_SINT` only).
pub const VIEW_RAW_TWIN: u32 = 1 << 28;

/// Format-kind bits for the stride table (`SLOT_STRIDES`), matching `boxon_vkshader::emit`
/// (`VIEW_INTEGER`, `VIEW_SIGNED`, `VIEW_RAW_TWIN`).
pub fn view_kind(f: u32) -> u32 {
    let mut k = match integer_signed(f) {
        Some(false) => VIEW_INTEGER,
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        None => 0,
    };
    if raw_u16_twin(f).is_some() {
        k |= VIEW_RAW_TWIN;
    }
    k
}

/// Unsigned 16-bit integer DXGI twin format for typed buffer views bound as 16-bit float/int
/// formats when shaders consume their channels as raw 16-bit bit patterns (`half_views`).
///
/// INVARIANT (#160, #207): Only twin `_FLOAT`, `_UINT`, and `_SINT` 16-bit formats to `R16*_UINT`.
/// Never twin `_UNORM`/`_SNORM` (`11, 13, 35, 37, 56, 58`): hardware normalizes those to
/// `[0, 1]` / `[-1, 1]` f16, so raw `UINT` reads turn negative `SNORM` morph deltas into `NaN`/`Inf`.
pub fn raw_u16_twin(f: u32) -> Option<u32> {
    match f {
        10 | 12 | 14 => Some(12), // R16G16B16A16_{FLOAT,UINT,SINT} -> R16G16B16A16_UINT
        34 | 36 | 38 => Some(36), // R16G16_{FLOAT,UINT,SINT} -> R16G16_UINT
        54 | 57 | 59 => Some(57), // R16_{FLOAT,UINT,SINT} -> R16_UINT
        _ => None,
    }
}

/// Integer colour formats (UINT or SINT channels). Vulkan offers no COLOR_ATTACHMENT_BLEND for them,
/// so a pipeline must not blend into one (VUID-VkGraphicsPipelineCreateInfo-renderPass-06041). Agrees
/// with `is_integer` (boxon-gpu-vk pipeline/host.rs:132 `integer_format`) on every typed DXGI format
/// `dxgi` maps (test `vk_integer_agrees_with_the_dxgi_list`), and covers typeless and console formats
/// that map to an integer format too.
pub fn is_vk_integer(f: F) -> bool {
    matches!(
        f,
        F::R8_UINT
            | F::R8_SINT
            | F::R8G8_UINT
            | F::R8G8_SINT
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::B8G8R8A8_UINT
            | F::B8G8R8A8_SINT
            | F::A8B8G8R8_UINT_PACK32
            | F::A8B8G8R8_SINT_PACK32
            | F::A2B10G10R10_UINT_PACK32
            | F::A2B10G10R10_SINT_PACK32
            | F::A2R10G10B10_UINT_PACK32
            | F::A2R10G10B10_SINT_PACK32
            | F::R16_UINT
            | F::R16_SINT
            | F::R16G16_UINT
            | F::R16G16_SINT
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::R32G32B32_UINT
            | F::R32G32B32_SINT
            | F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R64_UINT
            | F::R64_SINT
    )
}

/// boxon-gpu-vk's `resource::pc_format`: the console's depth formats 118-120 as the PC's 45-47.
pub fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

pub fn half_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_integer_agrees_with_the_dxgi_list() {
        // DXGI typeless formats: no pipeline names one as a target (D3D12 wants typed formats), and `dxgi`
        // maps the colour ones to UINT.
        const TYPELESS: [u32; 16] = [1, 5, 9, 15, 19, 21, 22, 23, 27, 33, 39, 44, 46, 48, 53, 60];
        // Console formats (from 116) are left out: 120, the stencil view of D16S8, is R8_UINT here.
        for f in 1..=115 {
            let Some((v, _)) = dxgi(f, false) else { continue };
            if TYPELESS.contains(&f) {
                continue;
            }
            assert_eq!(is_vk_integer(v), is_integer(f), "DXGI {f} -> {v:?}");
        }
        assert!(is_vk_integer(dxgi(27, false).unwrap().0), "typeless RGBA8 maps to UINT: no blending either");
    }

    /// Typed buffer views of integer formats carry their kind in the stride table, signed ones
    /// with VIEW_SIGNED (boxon-gpu-vk `integer_typed_buffer_views_are_marked_in_the_stride_table`).
    #[test]
    fn view_kind_marks_integer_formats() {
        assert_eq!(VIEW_INTEGER, boxon_vkshader::emit::VIEW_INTEGER);
        assert_eq!(VIEW_SIGNED, boxon_vkshader::emit::VIEW_SIGNED);
        assert_eq!(VIEW_RAW_TWIN, boxon_vkshader::emit::VIEW_RAW_TWIN);
        assert_eq!(view_kind(12), VIEW_INTEGER | VIEW_RAW_TWIN, "R16G16B16A16_UINT");
        assert_eq!(view_kind(57), VIEW_INTEGER | VIEW_RAW_TWIN, "R16_UINT");
        assert_eq!(view_kind(59), VIEW_INTEGER | VIEW_SIGNED | VIEW_RAW_TWIN, "R16_SINT");
        assert_eq!(view_kind(64), VIEW_INTEGER | VIEW_SIGNED, "R8_SINT");
        assert_eq!(view_kind(10), VIEW_RAW_TWIN, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(58), 0, "R16_SNORM must not set VIEW_RAW_TWIN");
        for norm in [11, 13, 35, 37, 56, 58] {
            assert_eq!(raw_u16_twin(norm), None, "DXGI norm format {norm} must not twin to UINT");
            assert_eq!(view_kind(norm) & VIEW_RAW_TWIN, 0);
        }
    }

    #[test]
    fn raw_u16_twin_maps_16bit_formats_to_unsigned_int_twins() {
        for f in [10, 12, 14] {
            assert_eq!(raw_u16_twin(f), Some(12));
            assert_eq!(dxgi(raw_u16_twin(f).unwrap(), false).unwrap().0, F::R16G16B16A16_UINT);
        }
        for f in [34, 36, 38] {
            assert_eq!(raw_u16_twin(f), Some(36));
            assert_eq!(dxgi(raw_u16_twin(f).unwrap(), false).unwrap().0, F::R16G16_UINT);
        }
        for f in [54, 57, 59] {
            assert_eq!(raw_u16_twin(f), Some(57));
            assert_eq!(dxgi(raw_u16_twin(f).unwrap(), false).unwrap().0, F::R16_UINT);
        }
        for norm_or_non16 in [0, 2, 11, 13, 28, 35, 37, 39, 41, 42, 56, 58, 61] {
            assert_eq!(raw_u16_twin(norm_or_non16), None);
        }
    }

    #[test]
    fn b4g4r4a4_is_two_bytes_and_d24s8_maps_to_a_format_radv_offers() {
        assert_eq!(dxgi(115, false).map(|f| f.1), frame::tiling::format(115).map(|t| t.bytes));
        assert_eq!(dxgi(115, false).unwrap().1, 2);
        assert_eq!(dxgi(45, true).unwrap().0, F::D32_SFLOAT_S8_UINT);
        assert_eq!(dxgi(65, false), Some((F::A8_UNORM_KHR, 1)));
    }

    fn fake_dxbc(fourcc: &[u8; 4], version: u32) -> Vec<u8> {
        let part_off = 36u32;
        let total = 48u32;
        let mut out = vec![0u8; total as usize];
        out[0..4].copy_from_slice(b"DXBC");
        out[24..28].copy_from_slice(&total.to_le_bytes());
        out[28..32].copy_from_slice(&1u32.to_le_bytes());
        out[32..36].copy_from_slice(&part_off.to_le_bytes());
        out[36..40].copy_from_slice(fourcc);
        out[40..44].copy_from_slice(&4u32.to_le_bytes());
        out[44..48].copy_from_slice(&version.to_le_bytes());
        out
    }

    #[test]
    fn container_size_and_stage_parse_dxbc_parts() {
        let mut ps = fake_dxbc(b"DXIL", (0 << 16) | 0x60);
        ps.extend_from_slice(&[0xAA; 16]);
        assert_eq!(container_size(&ps), Some(48));
        assert_eq!(container_stage(&ps), Some("pixel"));
        assert_eq!(container_stage(&fake_dxbc(b"SHDR", 1 << 16)), Some("vertex"));
        assert_eq!(container_stage(&fake_dxbc(b"SHEX", 5 << 16)), Some("compute"));
        assert_eq!(container_stage(&fake_dxbc(b"DXIL", 13 << 16)), Some("mesh"));
        assert_eq!(container_stage(&fake_dxbc(b"DXIL", 14 << 16)), Some("amplification"));
        assert_eq!(container_stage(&fake_dxbc(b"ACCC", 0)), Some("compute"));
        assert_eq!(container_size(b"NOT_DXBC"), None);
        assert_eq!(container_stage(&ps[..40]), None);
    }
}

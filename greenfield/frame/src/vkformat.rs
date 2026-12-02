//! DXGI format number to Vulkan format (`VkFormat` numeric value), for the
//! formats the console's D3D12.X uses. Typeless formats map to the family's
//! usual typed format and are flagged; the views decide the real one.
//! Console-only formats (116/117, 118..=120, 189..=191) are listed
//! unmapped where Vulkan has no equal.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkMap {
    /// `VkFormat` value; 0 = no Vulkan equivalent.
    pub vk: u32,
    pub name: &'static str,
    /// The DXGI format is typeless (the Vulkan format is a default pick).
    pub typeless: bool,
    /// Depth and/or stencil aspect formats.
    pub depth: bool,
}

macro_rules! t {
    ($vk:expr, $n:expr) => {
        VkMap { vk: $vk, name: $n, typeless: false, depth: false }
    };
    (typeless $vk:expr, $n:expr) => {
        VkMap { vk: $vk, name: $n, typeless: true, depth: false }
    };
    (depth $vk:expr, $n:expr) => {
        VkMap { vk: $vk, name: $n, typeless: false, depth: true }
    };
}

/// The mapping; `None` for formats not in the table (1-bit, video, unknown).
pub fn vk_format(dxgi: u32) -> Option<VkMap> {
    Some(match dxgi {
        1 => t!(typeless 109, "R32G32B32A32_SFLOAT"),
        2 => t!(109, "R32G32B32A32_SFLOAT"),
        3 => t!(107, "R32G32B32A32_UINT"),
        4 => t!(108, "R32G32B32A32_SINT"),
        5 => t!(typeless 106, "R32G32B32_SFLOAT"),
        6 => t!(106, "R32G32B32_SFLOAT"),
        7 => t!(104, "R32G32B32_UINT"),
        8 => t!(105, "R32G32B32_SINT"),
        9 => t!(typeless 97, "R16G16B16A16_SFLOAT"),
        10 => t!(97, "R16G16B16A16_SFLOAT"),
        11 => t!(91, "R16G16B16A16_UNORM"),
        12 => t!(95, "R16G16B16A16_UINT"),
        13 => t!(92, "R16G16B16A16_SNORM"),
        14 => t!(96, "R16G16B16A16_SINT"),
        15 => t!(typeless 103, "R32G32_SFLOAT"),
        16 => t!(103, "R32G32_SFLOAT"),
        17 => t!(101, "R32G32_UINT"),
        18 => t!(102, "R32G32_SINT"),
        19 => t!(depth 130, "D32_SFLOAT_S8_UINT (typeless)"),
        20 => t!(depth 130, "D32_SFLOAT_S8_UINT"),
        21 => t!(depth 130, "D32_SFLOAT_S8_UINT (depth view)"),
        22 => t!(depth 130, "D32_SFLOAT_S8_UINT (stencil view)"),
        23 => t!(typeless 64, "A2B10G10R10_UNORM_PACK32"),
        24 => t!(64, "A2B10G10R10_UNORM_PACK32"),
        25 => t!(68, "A2B10G10R10_UINT_PACK32"),
        26 => t!(122, "B10G11R11_UFLOAT_PACK32"),
        27 => t!(typeless 37, "R8G8B8A8_UNORM"),
        28 => t!(37, "R8G8B8A8_UNORM"),
        29 => t!(43, "R8G8B8A8_SRGB"),
        30 => t!(41, "R8G8B8A8_UINT"),
        31 => t!(38, "R8G8B8A8_SNORM"),
        32 => t!(42, "R8G8B8A8_SINT"),
        33 => t!(typeless 83, "R16G16_SFLOAT"),
        34 => t!(83, "R16G16_SFLOAT"),
        35 => t!(77, "R16G16_UNORM"),
        36 => t!(81, "R16G16_UINT"),
        37 => t!(78, "R16G16_SNORM"),
        38 => t!(82, "R16G16_SINT"),
        39 => t!(typeless 100, "R32_SFLOAT"),
        40 => t!(depth 126, "D32_SFLOAT"),
        41 => t!(100, "R32_SFLOAT"),
        42 => t!(98, "R32_UINT"),
        43 => t!(99, "R32_SINT"),
        44 => t!(depth 129, "D24_UNORM_S8_UINT (typeless)"),
        45 => t!(depth 129, "D24_UNORM_S8_UINT"),
        46 => t!(depth 129, "D24_UNORM_S8_UINT (depth view)"),
        47 => t!(depth 129, "D24_UNORM_S8_UINT (stencil view)"),
        48 => t!(typeless 16, "R8G8_UNORM"),
        49 => t!(16, "R8G8_UNORM"),
        50 => t!(20, "R8G8_UINT"),
        51 => t!(17, "R8G8_SNORM"),
        52 => t!(21, "R8G8_SINT"),
        53 => t!(typeless 76, "R16_SFLOAT"),
        54 => t!(76, "R16_SFLOAT"),
        55 => t!(depth 124, "D16_UNORM"),
        56 => t!(70, "R16_UNORM"),
        57 => t!(74, "R16_UINT"),
        58 => t!(71, "R16_SNORM"),
        59 => t!(75, "R16_SINT"),
        60 => t!(typeless 9, "R8_UNORM"),
        61 => t!(9, "R8_UNORM"),
        62 => t!(13, "R8_UINT"),
        63 => t!(10, "R8_SNORM"),
        64 => t!(14, "R8_SINT"),
        65 => t!(9, "R8_UNORM (A8, alpha in red)"),
        67 => t!(123, "E5B9G9R9_UFLOAT_PACK32"),
        70 => t!(typeless 133, "BC1_RGBA_UNORM_BLOCK"),
        71 => t!(133, "BC1_RGBA_UNORM_BLOCK"),
        72 => t!(134, "BC1_RGBA_SRGB_BLOCK"),
        73 => t!(typeless 135, "BC2_UNORM_BLOCK"),
        74 => t!(135, "BC2_UNORM_BLOCK"),
        75 => t!(136, "BC2_SRGB_BLOCK"),
        76 => t!(typeless 137, "BC3_UNORM_BLOCK"),
        77 => t!(137, "BC3_UNORM_BLOCK"),
        78 => t!(138, "BC3_SRGB_BLOCK"),
        79 => t!(typeless 139, "BC4_UNORM_BLOCK"),
        80 => t!(139, "BC4_UNORM_BLOCK"),
        81 => t!(140, "BC4_SNORM_BLOCK"),
        82 => t!(typeless 141, "BC5_UNORM_BLOCK"),
        83 => t!(141, "BC5_UNORM_BLOCK"),
        84 => t!(142, "BC5_SNORM_BLOCK"),
        85 => t!(4, "R5G6B5_UNORM_PACK16"),
        86 => t!(8, "A1R5G5B5_UNORM_PACK16"),
        87 => t!(44, "B8G8R8A8_UNORM"),
        88 => t!(44, "B8G8R8A8_UNORM (X8)"),
        90 => t!(typeless 44, "B8G8R8A8_UNORM"),
        91 => t!(50, "B8G8R8A8_SRGB"),
        92 => t!(typeless 44, "B8G8R8A8_UNORM (X8)"),
        93 => t!(50, "B8G8R8A8_SRGB (X8)"),
        94 => t!(typeless 143, "BC6H_UFLOAT_BLOCK"),
        95 => t!(143, "BC6H_UFLOAT_BLOCK"),
        96 => t!(144, "BC6H_SFLOAT_BLOCK"),
        97 => t!(typeless 145, "BC7_UNORM_BLOCK"),
        98 => t!(145, "BC7_UNORM_BLOCK"),
        99 => t!(146, "BC7_SRGB_BLOCK"),
        115 => t!(1000340000, "A4R4G4B4_UNORM_PACK16 (EXT)"),
        // Console-only formats.
        116 | 117 => t!(0, "console 10-bit float colour"),
        118..=120 => VkMap { vk: 0, name: "console D16_UNORM_S8_UINT", typeless: false, depth: true },
        189 | 190 | 191 => t!(0, "console only"),
        _ => return None,
    })
}

//! `vk-texdiff <capture> [--presents N] [--dump DIR] [--per-class K]`
//!
//! CPU differential of texture fills (tex-diff, 2026-11-27). For every texture the replayed presents
//! reference, and every first level a view of it starts at, the texels vkback puts into its image
//! against those the D3D12 path put into its host copy:
//!
//! - vkback: `frame::texture::TextureInfo` (frame texture.rs + the tiling.rs copy of addrlib), the
//!   live fill paths (vkback live.rs `provide` CPU detile of memory outside umem, and fill.rs
//!   `gpu_fill_prepare` + detile.comp, which copies `detile_runs` runs word by word), the image's first
//!   level (lib.rs `make_image`: `base_level` for placed textures) and levels below `hold_from`
//!   cleared, vkback fmt.rs formats and viewdesc.rs `components`.
//! - D3D12 path, mirrored here from its source (rule 9): boxon-gpu-vk resource.rs `texture_layout`
//!   (:152), `fills` (:1559), `read_from` (:1324), `base_level` (:1336), `pc_format` (:245),
//!   texture.rs `staging` (:1845) and `Staging::detile` (:1500: levels it does not hold are zeros)
//!   over boxon-formats' detile; vkd3d-proton's DXGI to Vulkan table (utils.c:48-168) and view
//!   swizzles (resource.c:5590-5730).
//!
//! Title memory is read at the window start (`memory.bin`). Textures the host renders (render target,
//! depth, unordered access) have no title contents on either path; for them only formats compare.
//! Why a home-made tool (rule 19): RenderDoc shows one path's texture at a time; this compares the
//! decoded texels of every texture of a capture across both paths' fill logic, without a GPU run.

use frame::backend::{Backend, SlotView};
use frame::d3d::ResourceDesc;
use frame::replay::Replayer;
use frame::scan::Scan;
use frame::texture::{Source, TexKey, TextureInfo};
use frame::views::{Resolved, View};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use boxon_formats::texture as vf;

/// The D3D12 path's decisions, mirrored from boxon-gpu-vk and vkd3d-proton (each with its source).
mod d3d12 {
    use super::*;

    /// boxon-gpu-vk resource.rs:1559 `fills`.
    pub fn fills(d: &ResourceDesc) -> bool {
        d.dimension != 1 && d.flags & 7 == 0
    }

    /// boxon-gpu-vk resource.rs:245 `pc_format`.
    pub fn pc_format(f: u32) -> u32 {
        match f {
            118 => 45,
            119 => 46,
            120 => 47,
            o => o,
        }
    }

    /// boxon-gpu-vk resource.rs:152 `texture_layout`.
    pub fn texture_layout(desc: &ResourceDesc) -> Option<vf::Texture> {
        use vf::{Dimension, Swizzle, TextureDesc};
        let dimension = match desc.dimension {
            2 => Dimension::Tex1d,
            3 => Dimension::Tex2d,
            4 => Dimension::Tex3d,
            _ => return None,
        };
        let swizzle = match desc.layout {
            0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
            0 if desc.flags & 2 != 0 => Swizzle::SW_64KB_Z_X,
            0 if desc.flags & 1 != 0 => Swizzle::SW_64KB_R_X,
            0 => Swizzle::SW_4KB_S,
            1 => Swizzle::LINEAR,
            l if l & !0xff == 0x100 => Swizzle(l & 0xff),
            _ => return None,
        };
        vf::Texture::new(&TextureDesc {
            dimension,
            width: u32::try_from(desc.width).ok()?,
            height: desc.height,
            depth_or_array: u32::from(desc.depth_or_array),
            mips: u32::from(desc.mips),
            format: desc.format,
            samples: desc.samples.max(1),
            swizzle,
        })
        .ok()
    }

    /// boxon-gpu-vk resource.rs:1324 `read_from`.
    pub fn read_from(layout: &vf::Layout, first: u32) -> u32 {
        if layout.slices != 1 || layout.mips.is_empty() {
            return 0;
        }
        let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
        if layout.bytes_from(first) < layout.size { first } else { 0 }
    }

    /// boxon-gpu-vk resource.rs:1336 `base_level`.
    pub fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
        if first == 0 || !fills(desc) || desc.dimension != 3 || desc.depth_or_array != 1 || desc.mip_levels() <= 1 || desc.samples > 1 {
            return 0;
        }
        let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else { return 0 };
        let layout = &t.planes[0].layout;
        if layout.desc.swizzle.xor() {
            return 0;
        }
        let block = u64::from(layout.desc.block.max(1));
        let mut base = read_from(layout, first).min(desc.mip_levels() - 1);
        let whole = |side: u64| side != 0 && side.is_multiple_of(block);
        while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
            base -= 1;
        }
        base
    }

    /// What the host copy holds after boxon-gpu-vk texture.rs `staging` + `Staging::detile`, per
    /// (mip, layer): tightly packed rows, `None` for levels below the host copy's first level.
    /// Err: the D3D12 path uploads nothing (its reason).
    // reason: one-off diagnostic tool; the nested result/tuple types are local and read once.
    #[allow(clippy::type_complexity)]
    pub fn contents(desc: &ResourceDesc, placed: bool, first: u32, tiled: &[u8]) -> Result<(u32, BTreeMap<(u32, u32), Vec<u8>>), &'static str> {
        if !fills(desc) {
            return Err("host-written (render target, depth or UAV)");
        }
        let t = texture_layout(desc).ok_or("texture contents without a console layout not uploaded")?;
        let layout = &t.planes[0].layout;
        if layout.desc.swizzle.xor() {
            return Err("texture contents in an XOR mode not uploaded");
        }
        // The host copy's first level: placed textures (boxon-gpu-vk `want_level`) only.
        let level0 = if placed { base_level(desc, first) } else { 0 };
        let mips = desc.mip_levels();
        let first = read_from(layout, first).max(level0).min(mips - 1);
        let read = (layout.bytes_from(first) as usize).min(tiled.len());
        let tiled = &tiled[..read];
        let (bpe, block) = (layout.desc.element_bytes as usize, layout.desc.block.max(1));
        let slices = if desc.dimension == 4 { 1 } else { u32::from(desc.depth_or_array.max(1)) };
        let mut out = BTreeMap::new();
        for slice in 0..slices {
            for mip in level0..mips {
                let w = ((desc.width as u32) >> mip).max(1);
                let h = if desc.dimension == 2 { 1 } else { (desc.height >> mip).max(1) };
                let d = if desc.dimension == 4 { (u32::from(desc.depth_or_array) >> mip).max(1) } else { 1 };
                let row = w.div_ceil(block) as usize * bpe;
                let rows = h.div_ceil(block) as usize;
                // GetCopyableFootprints: rows 256-byte aligned.
                let pitch = row.next_multiple_of(256);
                let mut lin = vec![0u8; pitch * rows * d as usize];
                if mip >= first {
                    layout.detile(tiled, mip, slice, &mut lin, pitch, pitch * rows).map_err(|_| "texture not detiled")?;
                }
                let mut packed = Vec::with_capacity(row * rows * d as usize);
                for r in 0..rows * d as usize {
                    packed.extend_from_slice(&lin[r * pitch..r * pitch + row]);
                }
                out.insert((mip, slice), packed);
            }
        }
        Ok((level0, out))
    }

    /// vkd3d-proton utils.c:48-168 (`vkd3d_formats`, `vkd3d_depth_stencil_formats` for depth-capable
    /// resources): the Vulkan format of a DXGI format, as a raw `VkFormat`. `None`: vkd3d has none.
    pub fn vk_format(f: u32, depth: bool) -> Option<i32> {
        use ash::vk::Format as F;
        if depth {
            let d = match f {
                19..=22 => Some(F::D32_SFLOAT_S8_UINT),
                39 | 41 => Some(F::D32_SFLOAT),
                40 => Some(F::D32_SFLOAT),
                44..=47 => Some(F::D24_UNORM_S8_UINT),
                53 | 55 | 56 => Some(F::D16_UNORM),
                _ => None,
            };
            if let Some(d) = d {
                return Some(d.as_raw());
            }
        }
        Some(
            match f {
                1 | 2 => F::R32G32B32A32_SFLOAT,
                3 => F::R32G32B32A32_UINT,
                4 => F::R32G32B32A32_SINT,
                5 | 6 => F::R32G32B32_SFLOAT,
                7 => F::R32G32B32_UINT,
                8 => F::R32G32B32_SINT,
                9 | 10 => F::R16G16B16A16_SFLOAT,
                11 => F::R16G16B16A16_UNORM,
                12 => F::R16G16B16A16_UINT,
                13 => F::R16G16B16A16_SNORM,
                14 => F::R16G16B16A16_SINT,
                15 | 16 => F::R32G32_SFLOAT,
                17 => F::R32G32_UINT,
                18 => F::R32G32_SINT,
                23 | 24 => F::A2B10G10R10_UNORM_PACK32,
                25 => F::A2B10G10R10_UINT_PACK32,
                26 => F::B10G11R11_UFLOAT_PACK32,
                48 | 49 => F::R8G8_UNORM,
                50 => F::R8G8_UINT,
                51 => F::R8G8_SNORM,
                52 => F::R8G8_SINT,
                27 | 28 => F::R8G8B8A8_UNORM,
                29 => F::R8G8B8A8_SRGB,
                30 => F::R8G8B8A8_UINT,
                31 => F::R8G8B8A8_SNORM,
                32 => F::R8G8B8A8_SINT,
                33 | 34 => F::R16G16_SFLOAT,
                35 => F::R16G16_UNORM,
                36 => F::R16G16_UINT,
                37 => F::R16G16_SNORM,
                38 => F::R16G16_SINT,
                39 => F::R32_UINT,
                40 => F::D32_SFLOAT,
                41 => F::R32_SFLOAT,
                42 => F::R32_UINT,
                43 => F::R32_SINT,
                53 => F::R16_UINT,
                54 => F::R16_SFLOAT,
                55 => F::D16_UNORM,
                56 => F::R16_UNORM,
                57 => F::R16_UINT,
                58 => F::R16_SNORM,
                59 => F::R16_SINT,
                60 | 61 => F::R8_UNORM,
                62 => F::R8_UINT,
                63 => F::R8_SNORM,
                64 => F::R8_SINT,
                65 => F::A8_UNORM_KHR,
                87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
                91 | 93 => F::B8G8R8A8_SRGB,
                67 => F::E5B9G9R9_UFLOAT_PACK32,
                85 => F::R5G6B5_UNORM_PACK16,
                86 => F::A1R5G5B5_UNORM_PACK16,
                70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
                72 => F::BC1_RGBA_SRGB_BLOCK,
                73 | 74 => F::BC2_UNORM_BLOCK,
                75 => F::BC2_SRGB_BLOCK,
                76 | 77 => F::BC3_UNORM_BLOCK,
                78 => F::BC3_SRGB_BLOCK,
                79 | 80 => F::BC4_UNORM_BLOCK,
                81 => F::BC4_SNORM_BLOCK,
                82 | 83 => F::BC5_UNORM_BLOCK,
                84 => F::BC5_SNORM_BLOCK,
                94 | 95 => F::BC6H_UFLOAT_BLOCK,
                96 => F::BC6H_SFLOAT_BLOCK,
                97 | 98 => F::BC7_UNORM_BLOCK,
                99 => F::BC7_SRGB_BLOCK,
                115 => F::A4R4G4B4_UNORM_PACK16,
                44..=47 => F::D24_UNORM_S8_UINT,
                19..=22 => F::D32_SFLOAT_S8_UINT,
                _ => return None,
            }
            .as_raw(),
        )
    }

    /// The typeless DXGI formats (vkd3d's TYPELESS rows): the image format is a default pick, views
    /// decide.
    pub fn typeless(f: u32) -> bool {
        matches!(f, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
    }

    /// vkd3d-proton resource.c:5590 `vkd3d_set_view_swizzle_for_format` then
    /// `vk_component_mapping_compose` with the SRV's `Shader4ComponentMapping` (:5646-5730):
    /// components as 0 zero, 1 one, 2 r, 3 g, 4 b, 5 a (VkComponentSwizzle numbers 1..6 minus 1),
    /// and whether the view reads the stencil aspect. A8 is A8_UNORM_KHR on RADV (no swizzle).
    pub fn view_components(view_fmt: u32, mapping: u32, srv: bool, depth_image: bool) -> ([u8; 4], bool) {
        let f = pc_format(view_fmt);
        let stencil = depth_image && matches!(f, 22 | 47);
        let mut c = [2u8, 3, 4, 5];
        if !srv {
            return (c, stencil);
        }
        if stencil {
            c = [0, 2, 0, 0];
        }
        if matches!(f, 88 | 93) {
            c[3] = 1;
        }
        if mapping != 0x1688 {
            let a = c;
            for (i, out) in c.iter_mut().enumerate() {
                *out = match (mapping >> (3 * i)) & 7 {
                    m @ 0..=3 => a[m as usize],
                    4 => 0,
                    5 => 1,
                    _ => a[i],
                };
            }
        }
        if f == 65 {
            c = c.map(|x| match x { 2..=4 => 0, o => o });
        }
        (c, stencil)
    }
}

/// What a sampled view reads: (channel source per output: 0 zero, 1 one, 2.. memory r,g,b,a).
fn vk_view_components(view_fmt: u32, desc: &[u32; 10], srv: bool, depth_image: bool) -> ([u8; 4], bool) {
    let w = vkback::viewdesc::components(srv, desc, depth_image);
    let stencil = w & vkback::viewdesc::STENCIL_ASPECT != 0;
    let mut c = if w & !vkback::viewdesc::STENCIL_ASPECT == 0 {
        [2, 3, 4, 5]
    } else {
        let m = vkback::viewdesc::mapping(w);
        [m.r, m.g, m.b, m.a].map(|s| match s.as_raw() {
            0 => 2,
            x => (x - 1) as u8,
        })
    };
    if srv && view_fmt == 65 {
        c = c.map(|x| match x { 2..=4 => 0, o => o });
    }
    (c, stencil)
}

#[derive(Default)]
struct Collect {
    /// Views seen per texture: (srv, view words 0..10).
    views: HashMap<TexKey, BTreeSet<(bool, [u32; 10])>>,
}

impl Collect {
    fn note(&mut self, v: &SlotView) {
        let Resolved::View(view) = &v.resolved else { return };
        match view {
            View::Shader { resource, desc } if *resource != 0 => {
                self.views.entry(TexKey::Object(*resource)).or_default().insert((true, desc.unwrap_or_default()));
            }
            View::Unordered { resource, desc, .. } if *resource != 0 => {
                self.views.entry(TexKey::Object(*resource)).or_default().insert((false, desc.unwrap_or_default()));
            }
            View::Placed { unordered, resource, desc } if resource[0] != 1 => {
                let address = view.placed_address().unwrap_or(0);
                let mut w = [0u32; 10];
                w.copy_from_slice(&desc[..10]);
                self.views.entry(TexKey::Placed { address, desc: *resource }).or_default().insert((!*unordered, w));
            }
            _ => {}
        }
    }
}

impl Backend for Collect {
    fn write_view(&mut self, v: &SlotView) {
        self.note(v);
    }
    fn slot_read(&mut self, v: &SlotView) {
        self.note(v);
    }
}

/// The first level a 2D SRV starts at (boxon-gpu-vk resource.rs:1312 `first_mip`: word 4 of a
/// TEXTURE2D view).
fn first_mip(srv: bool, d: &[u32; 10]) -> u32 {
    if srv && d[1] == 4 { d[4].min(15) } else { 0 }
}

/// vkback's contents per (mip, layer) for `first`: (image first level, levels; `None` = cleared).
/// `gpu`: the umem path (hold_from + detile.comp runs); else the CPU path of memory outside umem
/// (live.rs `provide`: whole texture detiled, uploaded to the image's levels).
// reason: one-off diagnostic tool; the nested result/tuple types are local and read once.
#[allow(clippy::type_complexity)]
fn vk_contents(live: &TextureInfo, placed: bool, first: u32, tiled: &[u8], gpu: bool) -> Result<(u32, BTreeMap<(u32, u32), Option<Vec<u8>>>), String> {
    let base = if placed && live.desc.flags & 7 == 0 { live.base_level(first).min(live.mips - 1) } else { 0 };
    let mut info = live.clone();
    let mut out = BTreeMap::new();
    let data = if gpu {
        let from = info.hold_from(first);
        let Source::TitleMemory { tiled_bytes, .. } = info.source else { return Err("no title source".into()) };
        let runs = info.detile_runs().map_err(|e| format!("runs {e:?}"))?;
        let mut lin = vec![0u8; info.contents_bytes as usize];
        for [t, l, n] in runs {
            if t + n > tiled_bytes {
                return Err(format!("run past the held bytes {t:#x}+{n:#x} > {tiled_bytes:#x}"));
            }
            lin[l as usize..][..n as usize].copy_from_slice(&tiled[t as usize..][..n as usize]);
        }
        for m in base..from {
            for layer in 0..info.layers {
                out.insert((m, layer), None);
            }
        }
        lin
    } else {
        info.detile(tiled).map_err(|e| format!("CPU detile {e:?}"))?
    };
    for s in &info.subresources {
        if s.mip < base {
            continue;
        }
        out.insert((s.mip, s.layer), Some(data[s.offset as usize..][..s.size as usize].to_vec()));
    }
    Ok((base, out))
}

/// `--shapes`: which texture shapes the GPU fill refuses (runs not on 4 bytes), over the formats
/// and swizzle modes the title uses: full chains of power-of-two sizes.
fn shapes() {
    let mut hit: BTreeMap<(u32, u32), Vec<String>> = BTreeMap::new();
    let mut total = 0;
    for fmt in [61u32, 49, 56, 54, 57, 85, 86, 115, 28, 71, 98] {
        for layout in [1u32, 0x102, 0x105, 0x10a, 0x109] {
            for lw in 0..=12 {
                for lh in [lw.max(1) - 1, lw] {
                    let desc = ResourceDesc { dimension: 3, alignment: 0, width: 1 << lw, height: 1 << lh, depth_or_array: 1, mips: 0, format: fmt, samples: 1, quality: 0, layout, flags: 0 };
                    let Some(info) = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0) else { continue };
                    let Ok(runs) = info.detile_runs() else { continue };
                    total += 1;
                    // Runs off 4 bytes: buffer copies take them (fill.rs `split_runs`).
                    if runs.iter().any(|r| r[0] % 4 != 0 || r[1] % 4 != 0 || r[2] % 4 != 0) {
                        hit.entry((fmt, layout)).or_default().push(format!("{}x{}", 1 << lw, 1 << lh));
                    }
                }
            }
        }
    }
    println!("{total} shapes (full chains); with runs not on 4 bytes (filled by buffer copies), by (dxgi, layout):");
    for ((f, l), v) in hit {
        println!("  fmt {f:3} layout {l:#x}: {} shapes: {}", v.len(), v.join(" "));
    }
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut folder, mut presents, mut dump, mut per) = (None, 3u32, None, 2usize);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--presents" => presents = a.next().unwrap().parse().unwrap(),
            "--dump" => dump = Some(std::path::PathBuf::from(a.next().unwrap())),
            "--per-class" => per = a.next().unwrap().parse().unwrap(),
            "--shapes" => return shapes(),
            p => folder = Some(std::path::PathBuf::from(p)),
        }
    }
    let folder = folder.expect("usage: vk-texdiff <capture> [--presents N] [--dump DIR] [--per-class K]");
    let scan = Scan::open(&folder).unwrap();
    let mut rep = Replayer::new(&scan).unwrap();
    let mut col = Collect::default();
    for p in 0..presents.min(scan.presents.len() as u32) {
        rep.run(p, &mut col);
    }
    let textures = rep.textures.clone();
    println!("{} textures referenced by presents 1..={presents}", textures.len());

    // Classes: name -> (count, examples).
    let mut classes: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let add = |classes: &mut BTreeMap<String, (usize, Vec<String>)>, c: String, ex: String| {
        let e = classes.entry(c).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push(ex);
        }
    };

    // Title memory at the window start, every title-filled texture's range in one pass.
    let mut lives: Vec<(TexKey, TextureInfo)> = vec![];
    for (k, t) in &textures {
        let Some(live) = TextureInfo::build(*k, t.desc, t.address, None, 0) else { continue };
        lives.push((*k, live));
    }
    let ranges: Vec<(u64, u64)> = lives.iter().filter_map(|(_, i)| match i.source {
        Source::TitleMemory { address, tiled_bytes } if tiled_bytes < (1 << 30) => Some((address, tiled_bytes)),
        _ => None,
    }).collect();
    let mem = frame::memrestore::restore_ranges(&scan, &ranges, scan.window_start_seq).unwrap();
    println!("{} title-filled textures, {} MiB of title memory", ranges.len(), ranges.iter().map(|r| r.1).sum::<u64>() >> 20);

    // reason: one-off diagnostic tool; the nested result/tuple types are local and read once.
    #[allow(clippy::type_complexity)]
    let mut dumps: Vec<(String, TexKey, TextureInfo, u32, Vec<u8>, Vec<u8>)> = vec![];
    let mut per_class: HashMap<String, usize> = HashMap::new();
    let (mut compared, mut same) = (0usize, 0usize);
    for (k, live) in &lives {
        let d = live.desc;
        let placed = matches!(k, TexKey::Placed { .. });
        let name = format!("{} {}x{}x{} m{} f{} sw {:?} flags {:#x}", match k { TexKey::Object(id) => format!("obj {id:#x}"), TexKey::Placed { address, .. } => format!("placed {address:#x}") }, live.width, live.height, live.layers.max(live.depth), live.mips, live.format, live.swizzle, d.flags);
        let depth_cap = d.flags & 2 != 0;

        // --- Formats: the image's.
        let vk_img = vkback::fmt::dxgi(d.format, depth_cap).map(|f| f.0.as_raw());
        let host_fmt = d3d12::pc_format(d.format);
        let dx_img = d3d12::vk_format(host_fmt, depth_cap);
        if vk_img != dx_img {
            let both_typeless = d3d12::typeless(d.format);
            let cls = if vk_img.is_none() { "format: vkback has no image format" } else if dx_img.is_none() { "format: D3D12 path (vkd3d) has none" } else if both_typeless { "format: typeless image default differs (views decide)" } else { "format: image format differs" };
            add(&mut classes, format!("{cls} (dxgi {} vk {:?} vs vkd3d {:?})", d.format, vk_img.map(ash::vk::Format::from_raw), dx_img.map(ash::vk::Format::from_raw)), name.clone());
        }
        // A render target the device cannot render in the title's format: the D3D12 path renders a
        // stand-in (boxon-gpu-vk resource.rs:276 `target_format`: 67 -> 10, 86/115 -> 28 where refused).
        if d.flags & 1 != 0 && matches!(d.format, 67) {
            add(&mut classes, format!("format: render target in a format RADV cannot render (dxgi {}), D3D12 path renders R16G16B16A16_FLOAT", d.format), name.clone());
        }

        // --- Views: format and components.
        let views = col.views.get(k).cloned().unwrap_or_default();
        let img_depth = vk_img.is_some_and(|f| vkback::fmt::is_depth(ash::vk::Format::from_raw(f)));
        for (srv, w) in &views {
            let vf_ = if w[0] == 0 { d.format } else { w[0] };
            let vk_view = if w[0] == 0 || img_depth { vk_img } else { vkback::fmt::dxgi(w[0], false).map(|f| f.0.as_raw()).or(vk_img) };
            let dx_view = if img_depth { dx_img } else { d3d12::vk_format(d3d12::pc_format(vf_), false) };
            if vk_view != dx_view {
                add(&mut classes, format!("view format differs ({} view dxgi {vf_}: vk {:?} vs vkd3d {:?})", if *srv { "SRV" } else { "UAV" }, vk_view.map(ash::vk::Format::from_raw), dx_view.map(ash::vk::Format::from_raw)), name.clone());
            }
            let vc = vk_view_components(vf_, w, *srv, img_depth);
            let dc = d3d12::view_components(vf_, if w[0] == 0 { 0x1688 } else { w[2] }, *srv, img_depth);
            if vc != dc {
                add(&mut classes, format!("view components differ (view dxgi {vf_} mapping {:#x}: vk {:?} vs vkd3d {:?})", w[2], vc, dc), name.clone());
            }
        }

        // --- Contents.
        let Source::TitleMemory { address, tiled_bytes } = live.source else {
            let dx_fills = live.address.is_some_and(|a| a != 0) && d3d12::fills(&d) && d3d12::texture_layout(&d).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            if dx_fills && live.samples == 1 {
                let why = match live.source { Source::None(w) => w, _ => "?" };
                add(&mut classes, format!("fill decision: D3D12 path fills from title memory, vkback does not ({why})"), name.clone());
            }
            continue;
        };
        if !d3d12::fills(&d) {
            add(&mut classes, "fill decision: vkback fills a host-written texture from title memory".into(), name.clone());
            continue;
        }
        let mut tiled = vec![0u8; tiled_bytes as usize];
        if !mem.read(address, &mut tiled) {
            add(&mut classes, "capture: title memory not restorable".into(), name.clone());
            continue;
        }
        let mut firsts: BTreeSet<u32> = views.iter().map(|(s, w)| first_mip(*s, w)).collect();
        firsts.insert(0);
        // Every level a streaming title may start at (synthetic, beyond the captured views).
        let synthetic: BTreeSet<u32> = (1..live.mips).filter(|f| !firsts.contains(f)).collect();
        for (first, from_view) in firsts.iter().map(|&f| (f, true)).chain(synthetic.iter().map(|&f| (f, false))) {
            let dx = d3d12::contents(&d, placed, first, &tiled);
            for gpu in [true, false] {
                let path = if gpu { "GPU fill" } else { "CPU fill" };
                let tag = if from_view { "" } else { " [synthetic first level]" };
                let vk = vk_contents(live, placed, first, &tiled, gpu);
                compared += 1;
                let (dx_base, dx_levels) = match &dx {
                    Ok(x) => x,
                    Err(e) => {
                        add(&mut classes, format!("contents: D3D12 path uploads none ({e}){tag}"), name.clone());
                        continue;
                    }
                };
                let (vk_base, vk_levels) = match vk {
                    Ok(x) => x,
                    Err(e) => {
                        let cls = format!("contents: {path} fails: {}{tag}", e.split(' ').take(4).collect::<Vec<_>>().join(" "));
                        // The image stays clear: dump that against the D3D12 path's level.
                        let n = per_class.entry(cls.clone()).or_default();
                        if let (Some(x), true) = (dx_levels.get(&(*dx_base, 0)), *n < per) {
                            *n += 1;
                            dumps.push((format!("{}-{}-first{first}", if gpu { "gpu" } else { "cpu" }, dumps.len()), *k, live.clone(), *dx_base, vec![0; x.len()], x.clone()));
                        }
                        add(&mut classes, cls, format!("{name} first {first}: {e}"));
                        continue;
                    }
                };
                if vk_base != *dx_base {
                    add(&mut classes, format!("mip: image first level differs{tag}"), format!("{name} first {first}: vk {vk_base} vs d3d12 {dx_base}"));
                }
                let mut differs: Vec<String> = vec![];
                let mut bad: Option<(u32, Vec<u8>, Vec<u8>)> = None;
                for ((mip, layer), dxb) in dx_levels {
                    let Some(vkb) = vk_levels.get(&(*mip, *layer)) else { continue };
                    let dx_zero = dxb.iter().all(|&b| b == 0);
                    match vkb {
                        None if dx_zero => {}
                        None => differs.push(format!("m{mip}l{layer}: vk cleared, d3d12 has data")),
                        Some(v) if v.len() != dxb.len() => differs.push(format!("m{mip}l{layer}: size {} vs {}", v.len(), dxb.len())),
                        Some(v) if v != dxb => {
                            let n = v.iter().zip(dxb).filter(|(a, b)| a != b).count();
                            differs.push(format!("m{mip}l{layer}: {n}/{} bytes{}", v.len(), if dx_zero { " (d3d12 zeros: a level it does not hold)" } else { "" }));
                            if bad.is_none() && *layer == 0 {
                                bad = Some((*mip, v.clone(), dxb.clone()));
                            }
                        }
                        Some(_) => {}
                    }
                }
                if differs.is_empty() {
                    same += 1;
                } else {
                    let zeros = differs.iter().all(|s| s.contains("d3d12 zeros"));
                    let cls = format!("contents: {path} texels differ{}{tag}", if zeros { " only in levels the D3D12 path leaves zero" } else { "" });
                    let n = per_class.entry(cls.clone()).or_default();
                    if let (Some((mip, v, x)), true) = (bad, *n < per) {
                        *n += 1;
                        dumps.push((format!("{}-{}-first{first}", if gpu { "gpu" } else { "cpu" }, dumps.len()), *k, live.clone(), mip, v, x));
                    }
                    add(&mut classes, cls, format!("{name} first {first}: {}", differs.join(", ")));
                }
            }
        }
    }
    println!("contents compared (texture x first level x path): {compared}, identical {same}");
    println!("classes (count, examples):");
    for (c, (n, ex)) in &classes {
        println!("  {n:6}  {c}");
        for e in ex {
            println!("            {e}");
        }
    }
    if let Some(dir) = dump {
        std::fs::create_dir_all(&dir).unwrap();
        let mut idx = std::fs::File::create(dir.join("index.tsv")).unwrap();
        for (tag, _, info, mip, vk, dx) in dumps {
            let w = (info.width >> mip).max(1);
            let h = (info.height >> mip).max(1);
            let row = w.div_ceil(info.block) * info.element_bytes;
            for (side, bytes) in [("vkback", vk), ("d3d12", dx)] {
                let file = format!("{tag}-m{mip}-{w}x{h}-f{}-{side}.raw", info.format);
                let n = (row * h.div_ceil(info.block)) as usize;
                std::fs::write(dir.join(&file), &bytes[..n.min(bytes.len())]).unwrap();
                writeln!(idx, "{file}\t{w}\t{h}\t{}\t{row}\t{side}\t{}", info.format, info.mips).unwrap();
            }
        }
    }
}

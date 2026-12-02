//! Texture materialisation: what a Vulkan backend needs to create a texture
//! of the capture and fill it.
//!
//! Dimensions, mips, array size and format come from the CREATE arguments'
//! `D3D12_RESOURCE_DESC` (objects) or from the placed view's resource words
//! (textures the title placed in its own memory without an object). The
//! console tiling mode is the description's `layout` field (`0x100 | swizzle
//! mode`, 1 = linear, 0 = the library's pick: standard 4 KiB, 64 KiB `R_X`
//! for render targets, `Z_X` for depth), as `boxon-gpu-vk`'s
//! `resource::texture_layout`; sizes and offsets come from the ported
//! addrlib layout (`crate::tiling`), not estimates.
//!
//! Contents come from one of three sources ([`Source`]): `host.bin` (the
//! host copy of a host-only texture at the window start), title memory
//! (detiled with `tiling`; of the pipe/bank XOR modes only `SW_64KB_R_X`
//! textures the GPU does not write, through boxon-formats' `xor` equation),
//! or none (render targets, depth and UAV textures in XOR modes: the host
//! renders them, the capture holds them in `host.bin` or not at all; other
//! XOR layouts have no equation).
//!
//! Output layout of [`TextureInfo::subresources`] and the contents bytes:
//! array layers outer, mips inner; each subresource is tightly packed block
//! rows (depth slices of a 3D mip follow each other). That is the order and
//! row packing for `vkCmdCopyBufferToImage` regions (`bufferRowLength` 0).

use crate::d3d::ResourceDesc;
use crate::hostbin::{HostIndex, HostTexture};
use crate::tiling::{self, Dimension, Swizzle, TextureDesc};
use crate::vkformat::{VkMap, vk_format};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TexKey {
    /// A resource object (CreateAtAddress, committed or placed).
    Object(u64),
    /// A texture the title placed in its own memory (a view without a
    /// resource object): address and the 14 resource-description words.
    Placed { address: u64, desc: [u32; 14] },
}

pub mod usage {
    pub const SRV: u32 = 1;
    pub const UAV: u32 = 2;
    pub const RTV: u32 = 4;
    pub const DSV: u32 = 8;
    pub const COPY_SRC: u32 = 16;
    pub const COPY_DST: u32 = 32;
    pub const RESOLVE: u32 = 64;
    pub const BARRIER: u32 = 128;
    pub const PRESENT: u32 = 256;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiling {
    Linear,
    /// Swizzle mode (addrlib `ADDR_SW_*` number) without pipe/bank XOR:
    /// detilable.
    Swizzled(u32),
    /// `_T` / `_X` modes (render targets, depth): need the GPU's pipe
    /// configuration, not addressable.
    Xor(u32),
    Unknown(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Record `index` of `host.bin` (the host copy).
    HostBin { index: usize },
    /// Title memory at `address`, `tiled_bytes` long, console tiled.
    TitleMemory { address: u64, tiled_bytes: u64 },
    /// No contents at the window start: why.
    None(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subresource {
    pub mip: u32,
    pub layer: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_bytes: u32,
    pub rows: u32,
    /// Byte offset in the contents; size = `row_bytes * rows * depth`.
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct TextureInfo {
    pub key: TexKey,
    pub desc: ResourceDesc,
    pub address: Option<u64>,
    /// 1 = 1D, 2 = 2D, 3 = 3D.
    pub dimensions: u32,
    pub width: u32,
    pub height: u32,
    /// Depth for 3D, else 1.
    pub depth: u32,
    /// Array layers (1 for 3D).
    pub layers: u32,
    pub mips: u32,
    pub samples: u32,
    pub format: u32,
    pub vk: Option<VkMap>,
    /// Format of the contents bytes (differs from `format` when the host
    /// copy uses a stand-in).
    pub contents_format: u32,
    pub tiling: Tiling,
    pub swizzle: Option<u32>,
    /// Bytes per element and texels per element side.
    pub element_bytes: u32,
    pub block: u32,
    /// Console size of the texture (plane 0 for depth+stencil formats).
    pub tiled_bytes: Option<u64>,
    pub source: Source,
    pub usage: u32,
    pub subresources: Vec<Subresource>,
    pub contents_bytes: u64,
    /// Event sequence of the first reference.
    pub first_seq: u64,
}

/// Resource flags the GPU writes through: render target, depth stencil, unordered access.
const GPU_WRITTEN: u32 = 1 | 2 | 4;

fn swizzle_of(desc: &ResourceDesc) -> Option<Swizzle> {
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    Some(match desc.layout {
        0 if desc.dimension == 2 => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    })
}

impl TextureInfo {
    /// Builds the info of a texture description; `None` for buffers and
    /// descriptions that make no texture.
    pub fn build(key: TexKey, desc: ResourceDesc, address: Option<u64>, host: Option<(usize, &HostTexture)>, seq: u64) -> Option<TextureInfo> {
        if desc.is_buffer() || !(2..=4).contains(&desc.dimension) {
            return None;
        }
        let dimension = match desc.dimension {
            2 => Dimension::Tex1d,
            3 => Dimension::Tex2d,
            _ => Dimension::Tex3d,
        };
        let width = u32::try_from(desc.width).ok()?;
        let (height, depth, layers) = if dimension == Dimension::Tex3d {
            (desc.height, u32::from(desc.depth_or_array), 1)
        } else {
            (if dimension == Dimension::Tex1d { 1 } else { desc.height }, 1, u32::from(desc.depth_or_array.max(1)))
        };
        let mips = desc.mip_levels();
        let sw = swizzle_of(&desc);
        let tiling = match sw {
            Some(s) if s == Swizzle::LINEAR => Tiling::Linear,
            Some(s) if s.block_log2().is_none() => Tiling::Unknown(s.0),
            Some(s) if s.xor() => Tiling::Xor(s.0),
            Some(s) => Tiling::Swizzled(s.0),
            None => Tiling::Unknown(desc.layout),
        };
        let fmt = tiling::format(desc.format);
        let layout = sw.and_then(|swizzle| {
            tiling::Texture::new(&TextureDesc {
                dimension,
                width,
                height,
                depth_or_array: if dimension == Dimension::Tex3d { depth } else { layers },
                mips: u32::from(desc.mips),
                format: desc.format,
                samples: desc.samples.max(1),
                swizzle,
            })
            .ok()
        });
        let tiled_bytes = layout.as_ref().map(|t| t.planes[0].layout.size);
        let (mut element_bytes, block) = fmt.map_or((0, 1), |f| (f.bytes, f.block));
        let mut contents_format = desc.format;
        let source = if let Some((index, t)) = host {
            // The host copy may use a stand-in format (86 and 115 as RGBA8).
            if let Some(f) = t.footprints.first().map(|f| f.format) {
                if f != desc.format {
                    if let Some(hf) = tiling::format(f) {
                        element_bytes = hf.bytes;
                        contents_format = f;
                    }
                }
            }
            Source::HostBin { index }
        } else {
            match (tiling, address, tiled_bytes) {
                _ if desc.samples > 1 => Source::None("multisampled: not in title memory"),
                // GPU-written XOR textures (render target, depth, UAV) are the host's: never filled
                // from title memory, as `boxon-gpu` (`staging`: "host
                // render targets never stage title data"). The others are filled like any swizzled
                // texture where the layout has an address equation (`SW_64KB_R_X`, tiling.rs).
                (Tiling::Xor(_), _, _) if desc.flags & GPU_WRITTEN != 0 => Source::None("render target or depth in an XOR swizzle mode: host-rendered, no contents recorded"),
                (Tiling::Xor(_), _, _) if !layout.as_ref().is_some_and(|t| t.planes[0].layout.addressable()) => Source::None("XOR swizzle mode without an address equation, not GPU-written: title contents not read"),
                (Tiling::Unknown(_), _, _) => Source::None("unknown swizzle mode"),
                (_, None, _) | (_, Some(0), _) => Source::None("no address (null placed view) and not in host.bin"),
                (_, _, None) => Source::None("layout not computable"),
                (_, Some(address), Some(tiled_bytes)) => Source::TitleMemory { address, tiled_bytes },
            }
        };
        let mut subresources = Vec::new();
        let mut off = 0u64;
        if element_bytes > 0 {
            for layer in 0..layers {
                for mip in 0..mips {
                    let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
                    let d = if dimension == Dimension::Tex3d { (depth >> mip).max(1) } else { 1 };
                    let row_bytes = w.div_ceil(block) * element_bytes;
                    let rows = h.div_ceil(block);
                    let size = u64::from(row_bytes) * u64::from(rows) * u64::from(d);
                    subresources.push(Subresource { mip, layer, width: w, height: h, depth: d, row_bytes, rows, offset: off, size });
                    off += size;
                }
            }
        }
        Some(TextureInfo {
            key,
            desc,
            address,
            dimensions: desc.dimension - 1,
            width,
            height,
            depth,
            layers,
            mips,
            samples: desc.samples.max(1),
            format: desc.format,
            vk: vk_format(desc.format),
            contents_format,
            tiling,
            swizzle: sw.map(|s| s.0),
            element_bytes,
            block,
            tiled_bytes,
            source,
            usage: 0,
            subresources,
            contents_bytes: off,
            first_seq: seq,
        })
    }

    /// Converts the bytes of a `host.bin` record (D3D12 placed footprints,
    /// rows `row_pitch` apart) to the packed output layout.
    pub fn pack_host(&self, t: &HostTexture, data: &[u8]) -> Option<Vec<u8>> {
        let mut out = vec![0u8; self.contents_bytes as usize];
        let planes_skipped = t.footprints.len() as u32 >= self.mips * self.layers;
        if !planes_skipped {
            return None;
        }
        for s in &self.subresources {
            let fp = t.footprints.get((s.mip + s.layer * self.mips) as usize)?;
            let rows_fp = fp.height.div_ceil(self.block);
            for z in 0..s.depth {
                for r in 0..s.rows {
                    let src = fp.offset as usize + (z * rows_fp + r) as usize * fp.row_pitch as usize;
                    let dst = (s.offset + u64::from(z * s.rows + r) * u64::from(s.row_bytes)) as usize;
                    out[dst..dst + s.row_bytes as usize].copy_from_slice(data.get(src..src + s.row_bytes as usize)?);
                }
            }
        }
        Some(out)
    }

    /// The console's layout of this texture ([`tiling::Texture`]), from its description.
    /// The byte range [start, end) from the texture's start of each level (single-slice 2D textures in a detilable
    /// mode; None otherwise): the mip tail is the first block (`Layout::bytes_from`). For telling which levels a
    /// partly mapped texture holds (vkback fill.rs).
    pub fn level_ranges(&self) -> Option<Vec<(u64, u64)>> {
        if self.layers != 1 || self.dimensions != 2 || !matches!(self.tiling, Tiling::Linear | Tiling::Swizzled(_)) {
            return None;
        }
        let t = self.console_texture().ok()?;
        let l = &t.planes[0].layout;
        if l.slices != 1 {
            return None;
        }
        Some(l.mips.iter().map(|m| match m.tail {
            Some(_) => (0, l.alignment),
            None => (m.offset, m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(l.desc.element_bytes)),
        }).collect())
    }

    fn console_texture(&self) -> Result<tiling::Texture, tiling::Error> {
        let sw = Swizzle(self.swizzle.ok_or(tiling::Error::Invalid)?);
        let dimension = match self.dimensions {
            1 => Dimension::Tex1d,
            2 => Dimension::Tex2d,
            _ => Dimension::Tex3d,
        };
        tiling::Texture::new(&TextureDesc {
            dimension,
            width: self.width,
            height: self.height,
            depth_or_array: if dimension == Dimension::Tex3d { self.depth } else { self.layers },
            mips: self.mips,
            format: self.format,
            samples: self.samples,
            swizzle: sw,
        })
    }

    /// Narrows a texture filled from title memory to what a view starting at level `first` reads:
    /// the levels from [`tiling::Layout::read_from`] on, and the title memory they lie in
    /// ([`tiling::Layout::bytes_from`], a prefix: the smaller a level, the nearer the start). A
    /// streaming title holds only those levels; the memory of the larger ones is uncommitted or
    /// holds the next texture (boxon-gpu-vk `resource::placed_bytes_from`, resource.rs, and the
    /// upload from `read_from` on, texture.rs:1877). Returns the first level kept (0: unchanged).
    /// Subresource offsets are packed again from 0.
    pub fn hold_from(&mut self, first: u32) -> u32 {
        let Source::TitleMemory { address, .. } = self.source else { return 0 };
        if first == 0 || !matches!(self.tiling, Tiling::Linear | Tiling::Swizzled(_)) {
            return 0;
        }
        let Ok(t) = self.console_texture() else { return 0 };
        let layout = &t.planes[0].layout;
        let from = layout.read_from(first);
        if from == 0 {
            return 0;
        }
        self.subresources.retain(|s| s.mip >= from);
        let mut off = 0;
        for s in &mut self.subresources {
            s.offset = off;
            off += s.size;
        }
        self.contents_bytes = off;
        self.source = Source::TitleMemory { address, tiled_bytes: layout.bytes_from(from) };
        from
    }

    /// The level a host image of this texture begins at for views that start at `first`: one a
    /// host image can have as its level 0 ([`tiling::Layout::read_from`], block-compressed formats
    /// in whole blocks). 0 for anything but single-layer, single-sample 2D textures with levels,
    /// filled from title memory in a detilable mode. As boxon-gpu-vk `resource::base_level`
    /// (resource.rs:1336).
    pub fn base_level(&self, first: u32) -> u32 {
        if first == 0 || self.dimensions != 2 || self.layers != 1 || self.mips <= 1 || self.samples > 1 || !matches!(self.tiling, Tiling::Linear | Tiling::Swizzled(_)) || !matches!(self.source, Source::TitleMemory { .. }) {
            return 0;
        }
        let Ok(t) = self.console_texture() else { return 0 };
        if t.planes.len() != 1 {
            return 0;
        }
        let block = self.block.max(1);
        let mut base = t.planes[0].layout.read_from(first).min(self.mips - 1);
        let whole = |side: u32| side != 0 && side % block == 0;
        while base > 0 && !(whole(self.width >> base) && whole(self.height >> base)) {
            base -= 1;
        }
        base
    }

    /// The copy runs of [`TextureInfo::detile`]: (tiled offset, contents offset, length) for every
    /// subresource, for a detile done on the GPU.
    pub fn detile_runs(&self) -> Result<Vec<[u64; 3]>, tiling::Error> {
        let t = self.console_texture()?;
        let layout = &t.planes[0].layout;
        let mut out = Vec::new();
        for s in &self.subresources {
            layout.runs(s.mip, s.layer, s.size as usize, s.row_bytes as usize, (s.row_bytes * s.rows) as usize, s.offset as usize, &mut out)?;
        }
        Ok(out)
    }

    /// [`TextureInfo::detile`], with a failure counted by kind for [`detile_errors`] (rule 5: the
    /// caller falls back to the GPU fill, which may not take it either).
    pub fn detile_counted(&self, tiled: &[u8]) -> Option<Vec<u8>> {
        self.detile(tiled).map_err(|e| DETILE_ERRORS.note(e, || format!("{}x{} fmt {} swizzle {:?} tiled {}/{:?}", self.width, self.height, self.format, self.swizzle, tiled.len(), self.tiled_bytes))).ok()
    }

    /// [`TextureInfo::detile_runs`] factored by row ([`tiling::Layout::row_runs`]): the same
    /// runs in the same order, O(width + height) per subresource instead of one entry per run.
    pub fn detile_row_runs(&self) -> Result<RowRuns, tiling::Error> {
        let t = self.console_texture()?;
        let layout = &t.planes[0].layout;
        let mut r = RowRuns::default();
        for s in &self.subresources {
            let (p0, r0) = (r.pattern.len(), r.rows.len());
            layout.row_runs(s.mip, s.layer, s.size as usize, s.row_bytes as usize, (s.row_bytes * s.rows) as usize, s.offset as usize, &mut r.pattern, &mut r.rows)?;
            let (np, nr) = ((r.pattern.len() - p0) as u64, (r.rows.len() - r0) as u64);
            if np == 0 || nr == 0 {
                continue;
            }
            r.segments.push([r.count, r0 as u64, p0 as u64, np]);
            r.count += np * nr;
        }
        Ok(r)
    }

    /// Detiles title memory (`tiled` = the whole console texture, plane 0)
    /// to the packed output layout.
    pub fn detile(&self, tiled: &[u8]) -> Result<Vec<u8>, tiling::Error> {
        let t = self.console_texture()?;
        let layout = &t.planes[0].layout;
        let mut out = vec![0u8; self.contents_bytes as usize];
        for s in &self.subresources {
            let n = s.size as usize;
            let dst = &mut out[s.offset as usize..s.offset as usize + n];
            layout.detile(tiled, s.mip, s.layer, dst, s.row_bytes as usize, (s.row_bytes * s.rows) as usize)?;
        }
        Ok(out)
    }
}

/// CPU detile failures by kind (`Invalid`, `Unsupported`, `TooSmall`), each with its first example.
struct DetileErrors([std::sync::atomic::AtomicU64; 3], [std::sync::OnceLock<String>; 3]);

static DETILE_ERRORS: DetileErrors = DetileErrors([const { std::sync::atomic::AtomicU64::new(0) }; 3], [const { std::sync::OnceLock::new() }; 3]);

impl DetileErrors {
    fn note(&self, e: tiling::Error, example: impl FnOnce() -> String) {
        let i = match e {
            tiling::Error::Invalid => 0,
            tiling::Error::Unsupported => 1,
            tiling::Error::TooSmall => 2,
        };
        self.0[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.1[i].get_or_init(example);
    }
}

/// The CPU detile failures so far, for a summary line: "invalid N unsupported N too small N" and
/// the first example of each kind that happened.
pub fn detile_errors() -> String {
    let e = &DETILE_ERRORS;
    let mut s = String::new();
    for (i, name) in ["invalid", "unsupported", "too small"].into_iter().enumerate() {
        let n = e.0[i].load(std::sync::atomic::Ordering::Relaxed);
        s += &format!("{}{name} {n}", if i > 0 { " " } else { "" });
        if let Some(x) = e.1[i].get() {
            s += &format!(" (first {x})");
        }
    }
    s
}

/// Detile runs factored by row, as vkback's `detile_rows.comp` reads them: run `i` lies in the
/// last segment whose first invocation is <= `i`; inside it, row `(i - first) / runs` and pattern
/// run `(i - first) % runs`; the run is the row's bases plus the pattern run's offsets.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RowRuns {
    /// One row's runs per subresource (tiled offset, linear offset, length; relative to the row).
    pub pattern: Vec<[u64; 3]>,
    /// Each row's bases (tiled offset, linear offset).
    pub rows: Vec<[u64; 2]>,
    /// Per subresource: first invocation, first row, first pattern run, pattern runs.
    pub segments: Vec<[u64; 4]>,
    /// Runs in all (invocations).
    pub count: u64,
}

impl RowRuns {
    /// Run `i` as the shader computes it (binary search over the segments).
    pub fn run(&self, i: u64) -> [u64; 3] {
        let s = self.segments.partition_point(|g| g[0] <= i) - 1;
        let [first, row0, pat0, runs] = self.segments[s];
        let (row, k) = ((i - first) / runs, (i - first) % runs);
        let [bt, bl] = self.rows[(row0 + row) as usize];
        let [t, l, n] = self.pattern[(pat0 + k) as usize];
        [bt + t, bl + l, n]
    }

    /// Every run, in order (the flat list [`TextureInfo::detile_runs`] returns).
    pub fn expand(&self) -> Vec<[u64; 3]> {
        (0..self.count).map(|i| self.run(i)).collect()
    }

    /// The table `detile_rows.comp` reads, in u32 words: [row section start, pattern section
    /// start, segment count], the segments (4 words each), the pattern (3 each), the rows (2
    /// each). None when an offset does not fit 32 bits.
    pub fn words(&self) -> Option<Vec<u32>> {
        let w = |v: u64| u32::try_from(v).ok();
        let segs = 3 + self.segments.len() * 4;
        let rows_at = segs + self.pattern.len() * 3;
        let mut out = vec![w(rows_at as u64)?, w(segs as u64)?, w(self.segments.len() as u64)?];
        for g in &self.segments {
            for v in g {
                out.push(w(*v)?);
            }
        }
        for p in &self.pattern {
            for v in p {
                out.push(w(*v)?);
            }
        }
        for r in &self.rows {
            for v in r {
                out.push(w(*v)?);
            }
        }
        Some(out)
    }
}

/// `host.bin` records by resource, host copies (`which == 0`) only.
pub fn host_lookup(idx: &HostIndex) -> std::collections::HashMap<u64, usize> {
    let mut m = std::collections::HashMap::new();
    for (i, t) in idx.textures.iter().enumerate() {
        if t.which == 0 {
            m.entry(t.resource).or_insert(i);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A streamed 512x256 BC1 texture (4 KiB standard swizzle, full chain) read from level 2 on:
    /// only levels 2.. are kept, in a prefix of its memory, and every detile run stays inside it.
    #[test]
    fn hold_from_keeps_the_small_levels_in_a_prefix() {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 512, height: 256, depth_or_array: 1, mips: 0, format: 71, samples: 1, quality: 0, layout: 0, flags: 0 };
        let mut info = TextureInfo::build(TexKey::Placed { address: 0x10000, desc: [0; 14] }, desc, Some(0x10000), None, 0).unwrap();
        let Source::TitleMemory { tiled_bytes: whole, .. } = info.source else { panic!("{:?}", info.source) };
        let whole_contents = info.contents_bytes;
        assert_eq!(info.hold_from(2), 2);
        let Source::TitleMemory { address, tiled_bytes } = info.source else { panic!() };
        assert_eq!(address, 0x10000);
        assert!(tiled_bytes < whole, "{tiled_bytes:#x} of {whole:#x}");
        assert!(info.subresources.iter().all(|s| s.mip >= 2));
        assert_eq!(info.subresources[0].offset, 0);
        assert_eq!(info.contents_bytes, whole_contents - (512 * 256 / 2) - (256 * 128 / 2));
        let runs = info.detile_runs().unwrap();
        assert!(runs.iter().all(|r| r[0] + r[2] <= tiled_bytes && r[1] + r[2] <= info.contents_bytes));
        // The CPU detile reads the held prefix alone too (live.rs reads `tiled_bytes` of title
        // memory), with the levels the whole texture's detile gives (boxon-formats).
        let full: Vec<u8> = (0..whole).map(|i| (i * 7 >> 3) as u8).collect();
        let held = info.detile(&full[..tiled_bytes as usize]).unwrap();
        let whole_out = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap().detile(&full).unwrap();
        assert_eq!(held[..], whole_out[whole_out.len() - held.len()..]);
        assert!(info.detile(&full[..tiled_bytes as usize - 1]).is_err());
        assert_eq!(TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap().base_level(2), 2);
        // A view of the whole chain keeps everything.
        let mut all = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
        assert_eq!(all.hold_from(0), 0);
        assert_eq!(all.source, Source::TitleMemory { address: 0x10000, tiled_bytes: whole });
    }

    /// `SW_64KB_R_X` (layout 0x11b): a texture the GPU does not write fills from title memory
    /// through the XOR equation, on the CPU and as GPU runs alike; a render target stays the host's;
    /// a mip chain (no equation) is named, not filled.
    #[test]
    fn render_xor_textures_fill_from_title_memory_unless_gpu_written() {
        let desc = ResourceDesc { dimension: 3, alignment: 0, width: 513, height: 357, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0x100 | 27, flags: 0 };
        let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0).unwrap();
        assert_eq!(info.tiling, Tiling::Xor(27));
        let Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!("{:?}", info.source) };
        let eq = boxon_formats::xor::RenderXor::new(false, 4, 513, 357).unwrap();
        assert_eq!(tiled_bytes, eq.size());
        let tiled: Vec<u8> = (0..tiled_bytes).map(|i| (i * 13 >> 2) as u8).collect();
        let out = info.detile(&tiled).unwrap();
        let mut want = vec![0u8; out.len()];
        assert!(eq.detile(&tiled, 513, 357, &mut want, 513 * 4));
        assert_eq!(out, want);
        let mut gpu = vec![0u8; out.len()];
        for [t, l, n] in info.detile_runs().unwrap() {
            gpu[l as usize..][..n as usize].copy_from_slice(&tiled[t as usize..][..n as usize]);
        }
        assert_eq!(gpu, out);
        let rt = TextureInfo::build(TexKey::Object(1), ResourceDesc { flags: 1, ..desc }, Some(0x10000), None, 0).unwrap();
        assert!(matches!(rt.source, Source::None(w) if w.starts_with("render target")));
        let chain = TextureInfo::build(TexKey::Object(1), ResourceDesc { mips: 2, ..desc }, Some(0x10000), None, 0).unwrap();
        assert!(matches!(chain.source, Source::None(w) if w.starts_with("XOR swizzle mode without")));
    }

    /// The row-factored runs expand to exactly the flat runs, in order, for swizzled 2D chains,
    /// arrays, 3D, linear and a held-from-level texture; the table is much smaller than the list.
    #[test]
    fn row_runs_expand_to_the_flat_runs() {
        let mk = |dimension: u32, width: u64, height: u32, depth: u16, format: u32, layout: u32| ResourceDesc { dimension, alignment: 0, width, height, depth_or_array: depth, mips: 0, format, samples: 1, quality: 0, layout, flags: 0 };
        let mut cases = vec![];
        for desc in [mk(3, 512, 256, 1, 71, 0), mk(3, 1024, 1024, 1, 28, 0), mk(3, 256, 256, 6, 98, 0), mk(4, 64, 64, 32, 28, 0), mk(3, 300, 200, 1, 28, 1), mk(3, 2048, 2048, 1, 98, 0)] {
            if let Some(info) = TextureInfo::build(TexKey::Object(1), desc, Some(0x10000), None, 0) {
                cases.push(info);
            }
        }
        let mut held = TextureInfo::build(TexKey::Placed { address: 0x10000, desc: [0; 14] }, mk(3, 512, 256, 1, 71, 0), Some(0x10000), None, 0).unwrap();
        held.hold_from(2);
        cases.push(held);
        let mut checked = 0;
        for info in &cases {
            let Ok(flat) = info.detile_runs() else { continue };
            let rr = info.detile_row_runs().unwrap();
            assert_eq!(rr.count as usize, flat.len(), "{}x{} fmt {}", info.width, info.height, info.format);
            assert_eq!(rr.expand(), flat, "{}x{} fmt {}", info.width, info.height, info.format);
            let w = rr.words().unwrap();
            assert!(w.len() <= flat.len() * 3, "{} words vs {} runs", w.len(), flat.len());
            checked += 1;
        }
        assert!(checked >= 4, "only {checked} cases built");
        // Shapes with runs off 4 bytes (a 1-byte format's small levels: vkback's byte runs) factor the
        // same way; an XOR mode has no row form (its runs come from the equation per row) and says so.
        let r8 = TextureInfo::build(TexKey::Object(1), mk(3, 256, 256, 1, 61, 0x105), Some(0x10000), None, 0).unwrap();
        let flat = r8.detile_runs().unwrap();
        assert!(flat.iter().any(|r| r.iter().any(|v| v % 4 != 0)));
        assert_eq!(r8.detile_row_runs().unwrap().expand(), flat);
        let xor = TextureInfo::build(TexKey::Object(1), ResourceDesc { mips: 1, ..mk(3, 513, 357, 1, 28, 0x100 | 27) }, Some(0x10000), None, 0).unwrap();
        assert_eq!(xor.tiling, Tiling::Xor(27));
        assert!(xor.detile_runs().is_ok());
        assert_eq!(xor.detile_row_runs(), Err(tiling::Error::Unsupported));
    }
}

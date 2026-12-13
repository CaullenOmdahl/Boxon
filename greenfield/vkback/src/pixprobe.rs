//! Pixel history of one frame (`<VKB_LIVE_SHOT>.probe`): which op of the frame writes what at given
//! screen points, over every render target and UAV texture. RenderDoc's pixel history, for world
//! frames whose RenderDoc replay does not fit in RAM (running-the-game.md; shore-jar 2026-11-29).
//!
//! Owner shore-jar (greenfield/shore-jar); reason: find the pass that leaves surface regions black
//! and the glass speckles (the roadmap); remove when a RenderDoc world replay fits in RAM.
//! Needs `VKB_LIVE_SHOT` (the request file) and nothing else; listed under `VKB_LIVE_SHOT` in toggles.txt.
//!
//! The file's lines: `<x> <y> [win]`, a point in the frame (0..1 of each image's width and height, so
//! half-size targets are looked at in the same place) and the side of the square read around it
//! (texels, default 16). At the next present the frame after runs in per-op mode (every op submitted
//! and waited for alone, as a `<shot>.trace` frame); after each op, the square at each point of every
//! 2D colour/UAV image (mip 0, layer 0, one sample) is copied back in one submission, and every
//! square whose bytes changed is written to `<shot>.probe.txt`: op number, op, image, format, the centre
//! texel and the square's per-channel minimum, maximum and count of NaN/Inf channels. Lines `pipe ...`
//! name each pipeline's shaders the first time it shows.
//!
//! Threads: everything runs on the renderer, inside the per-op frame it already stalls (debug frame,
//! never in normal play; rule 31 is about the frames the user plays).
use ash::vk;
use std::fmt::Write as _;
use std::io::Write as _;

use crate::{HashMap, HashSet, VulkanBackend};

pub(crate) struct Probe {
    points: Vec<(f32, f32, u32)>,
    out: std::io::BufWriter<std::fs::File>,
    /// (image id, point index) -> (vk image, bytes of the square last time).
    last: HashMap<(u64, usize), (vk::Image, Vec<u8>)>,
    pipes_named: HashSet<u64>,
    ops: u64,
    buf: Option<crate::dev::Buf>,
    buf_size: u64,
}

/// The points of a request file (`x y [win]` per line, `#` comments).
fn parse(text: &str) -> Vec<(f32, f32, u32)> {
    text.lines()
        .map(|l| l.split('#').next().unwrap_or(""))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let x: f32 = it.next()?.parse().ok()?;
            let y: f32 = it.next()?.parse().ok()?;
            let w: u32 = it.next().and_then(|w| w.parse().ok()).unwrap_or(16);
            Some((x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), w.clamp(1, 256)))
        })
        .collect()
}

/// The channels of one texel as numbers, for the formats the frame's targets use; `None` for the rest.
fn decode(fmt: vk::Format, px: &[u8]) -> Option<Vec<f32>> {
    let u32_at = |i: usize| u32::from_le_bytes([px[i], px[i + 1], px[i + 2], px[i + 3]]);
    let f11 = |v: u32, mbits: u32| -> f32 {
        let e = (v >> mbits) & 0x1f;
        let m = (v & ((1 << mbits) - 1)) as f32 / (1u32 << mbits) as f32;
        match e {
            0 => m * 2f32.powi(-14),
            31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
            _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
        }
    };
    use vk::Format as F;
    Some(match fmt {
        F::R16G16B16A16_SFLOAT | F::R16G16_SFLOAT | F::R16_SFLOAT => px.as_chunks::<2>().0.iter().map(|c| crate::half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        F::R32G32B32A32_SFLOAT | F::R32G32_SFLOAT | F::R32_SFLOAT => px.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        F::R32G32B32A32_UINT | F::R32G32_UINT | F::R32_UINT => px.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::R8G8_UNORM | F::R8_UNORM | F::A8_UNORM_KHR => px.iter().map(|&b| f32::from(b) / 255.0).collect(),
        F::R8G8B8A8_UINT | F::R8G8_UINT | F::R8_UINT => px.iter().map(|&b| f32::from(b)).collect(),
        F::R8G8B8A8_SNORM | F::R8G8_SNORM | F::R8_SNORM => px.iter().map(|&b| (f32::from(b as i8) / 127.0).max(-1.0)).collect(),
        F::R16G16B16A16_UNORM | F::R16G16_UNORM | F::R16_UNORM => px.as_chunks::<2>().0.iter().map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0).collect(),
        F::R16G16B16A16_UINT | F::R16G16_UINT | F::R16_UINT => px.as_chunks::<2>().0.iter().map(|c| f32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        F::R16G16B16A16_SNORM | F::R16G16_SNORM | F::R16_SNORM => px.as_chunks::<2>().0.iter().map(|c| (f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0).max(-1.0)).collect(),
        F::B10G11R11_UFLOAT_PACK32 => {
            let v = u32_at(0);
            vec![f11(v & 0x7ff, 6), f11((v >> 11) & 0x7ff, 6), f11(v >> 22, 5)]
        }
        F::A2B10G10R10_UNORM_PACK32 => {
            let v = u32_at(0);
            vec![(v & 0x3ff) as f32 / 1023.0, ((v >> 10) & 0x3ff) as f32 / 1023.0, ((v >> 20) & 0x3ff) as f32 / 1023.0, (v >> 30) as f32 / 3.0]
        }
        F::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32_at(0);
            let s = 2f32.powi(((v >> 27) as i32) - 15 - 9);
            vec![(v & 0x1ff) as f32 * s, ((v >> 9) & 0x1ff) as f32 * s, ((v >> 18) & 0x1ff) as f32 * s]
        }
        _ => return None,
    })
}

fn fmt_vals(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{x:.4}");
    }
    s.push(']');
    s
}

impl VulkanBackend {
    /// At a present: arms a probe frame when `<shot>.probe` exists (the next frame), or ends the one
    /// that just ran: `Some(true)` the next frame is a probe frame (per-op mode), `Some(false)` one ended.
    pub(crate) fn probe_at_present(&mut self, base: &std::path::Path, log: &mut dyn FnMut(&str)) -> Option<bool> {
        let req = base.with_extension("probe");
        if let Some(mut p) = self.probe.take() {
            let _ = writeln!(p.out, "end: {} ops", p.ops);
            let _ = p.out.flush();
            if let Some(b) = p.buf.take() {
                self.d.free_buf(b);
            }
            log(&format!("vkback live: probe frame done, {} ops", p.ops));
            let _ = std::fs::remove_file(&req);
            // After the request is gone: the dump may ask for the next probe frame itself (spv_pass/valdump.rs).
            if let Some(l) = crate::spv_pass::valdump::take(base) {
                log(&l);
            }
            return Some(false);
        }
        let Ok(text) = std::fs::read_to_string(&req) else { return None };
        let points = parse(&text);
        let path = base.with_extension("probe.txt");
        let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) else {
            let _ = std::fs::remove_file(&req);
            return None;
        };
        if points.is_empty() {
            let _ = std::fs::remove_file(&req);
            log("vkback live: probe request without points, ignored");
            return None;
        }
        let mut out = std::io::BufWriter::new(f);
        let _ = writeln!(out, "probe frame: points {points:?}");
        log(&format!("vkback live: probe frame armed, {} points -> {}", points.len(), path.display()));
        if let Some(l) = crate::spv_pass::valdump::arm(points[0].0, points[0].1) {
            log(&l);
        }
        self.probe = Some(Probe { points, out, last: HashMap::default(), pipes_named: HashSet::default(), ops: 0, buf: None, buf_size: 0 });
        Some(true)
    }

    /// Per-op mode, after an op has run and the GPU is idle: the squares that changed (module doc).
    pub(crate) fn probe_after_op(&mut self, label: &str) {
        let Some(mut p) = self.probe.take() else { return };
        p.ops += 1;
        // (image id, point, vk image, x0, y0, w, h, fmt as decoded, bpp, buffer offset, aspect)
        let mut regions = vec![];
        let mut off = 0u64;
        for (&id, i) in self.res.images.iter() {
            if i.desc.flags & 7 == 0 || i.desc.dimension != 3 || i.desc.samples > 1 || i.base != 0 {
                continue;
            }
            // Depth images: the depth plane, read as the float or 16-bit unorm it holds.
            let (aspect, fmt, bpp) = match i.fmt {
                _ if !i.depth => (vk::ImageAspectFlags::COLOR, i.fmt, i.bpp.max(1)),
                vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => (vk::ImageAspectFlags::DEPTH, vk::Format::R32_SFLOAT, 4),
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => (vk::ImageAspectFlags::DEPTH, vk::Format::R16_UNORM, 2),
                _ => continue,
            };
            let (w, h) = (i.desc.width as u32, i.desc.height.max(1));
            // Frame-sized and half/quarter-sized targets only: shadow maps, tiles and probes are many
            // and do not hold the screen point (and each one costs a copy per op).
            if w < 320 || h < 180 {
                continue;
            }
            for (k, &(x, y, win)) in p.points.iter().enumerate() {
                let (rw, rh) = (win.min(w), win.min(h));
                let cx = ((x * w as f32) as u32).min(w - 1);
                let cy = ((y * h as f32) as u32).min(h - 1);
                let x0 = cx.saturating_sub(rw / 2).min(w - rw);
                let y0 = cy.saturating_sub(rh / 2).min(h - rh);
                regions.push((id, k, i.image, x0, y0, rw, rh, fmt, bpp, off, aspect));
                off += u64::from(rw) * u64::from(rh) * u64::from(bpp);
                off = (off + 15) & !15;
            }
        }
        if off == 0 {
            self.probe = Some(p);
            return;
        }
        if p.buf_size < off {
            if let Some(b) = p.buf.take() {
                self.d.free_buf(b);
            }
            p.buf = self.d.buffer_readback(off * 2, vk::BufferUsageFlags::TRANSFER_DST).ok();
            p.buf_size = if p.buf.is_some() { off * 2 } else { 0 };
        }
        let Some(buf) = p.buf.as_ref().map(|b| (b.buf, b.ptr)) else {
            self.probe = Some(p);
            return;
        };
        let r = self.d.one_shot(|cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
            for &(_, _, img, x0, y0, rw, rh, _, _, o, aspect) in &regions {
                let opt_layout = self.res.opt_layout_images.contains(&img);
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(o)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                    .image_offset(vk::Offset3D { x: x0 as i32, y: y0 as i32, z: 0 })
                    .image_extent(vk::Extent3D { width: rw, height: rh, depth: 1 });
                if opt_layout {
                    let to_src = crate::optlayout::to_transfer_src(img);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
                }
                self.vk.cmd_copy_image_to_buffer(cb, img, crate::optlayout::transfer_src_layout(opt_layout), buf.0, &[region]);
                if opt_layout {
                    let to_rest = crate::optlayout::from_transfer_src(img);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                }
            }
        });
        if let Err(e) = r {
            let _ = writeln!(p.out, "op {} {label}: copy failed: {e}", p.ops);
            self.probe = Some(p);
            return;
        }
        let data = unsafe { std::slice::from_raw_parts(buf.1, off as usize) };
        let pipe = self.rec.cur_pipeline;
        let mut named = false;
        for &(id, k, img, x0, y0, rw, rh, fmt, bpp, o, _) in &regions {
            let n = (u64::from(rw) * u64::from(rh) * u64::from(bpp)) as usize;
            let bytes = &data[o as usize..o as usize + n];
            let changed = match p.last.get(&(id, k)) {
                Some((li, lb)) => *li != img || lb.as_slice() != bytes,
                None => bytes.iter().any(|&b| b != 0),
            };
            if !changed {
                p.last.entry((id, k)).or_insert_with(|| (img, bytes.to_vec()));
                continue;
            }
            p.last.insert((id, k), (img, bytes.to_vec()));
            if !named {
                named = true;
                if p.pipes_named.insert(pipe) {
                    let _ = writeln!(p.out, "pipe {pipe:#x} {}", self.pipeline_desc(pipe));
                }
            }
            let i = &self.res.images[&id];
            let (w, h) = (i.desc.width as u32, i.desc.height.max(1));
            let mut line = format!("op {} {label} | p{k} img {id:#x} {w}x{h} {:?} at {x0},{y0} {rw}x{rh}", p.ops, i.fmt);
            let texels: Vec<Option<Vec<f32>>> = bytes.chunks_exact(bpp as usize).map(|t| decode(fmt, t)).collect();
            let centre = ((rh / 2) * rw + rw / 2) as usize;
            match &texels[centre] {
                Some(c) => {
                    let nch = c.len();
                    let (mut mn, mut mx, mut bad) = (vec![f32::INFINITY; nch], vec![f32::NEG_INFINITY; nch], 0usize);
                    for t in texels.iter().flatten() {
                        for (j, &v) in t.iter().enumerate().take(nch) {
                            if v.is_finite() {
                                mn[j] = mn[j].min(v);
                                mx[j] = mx[j].max(v);
                            } else {
                                bad += 1;
                            }
                        }
                    }
                    let _ = write!(line, " c={} min={} max={} nan/inf={bad}", fmt_vals(c), fmt_vals(&mn), fmt_vals(&mx));
                }
                None => {
                    let c = &bytes[centre * bpp as usize..(centre + 1) * bpp as usize];
                    let _ = write!(line, " c=raw {c:02x?}");
                }
            }
            let _ = writeln!(p.out, "{line}");
        }
        if p.ops % 64 == 0 {
            let _ = p.out.flush();
        }
        self.probe = Some(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_points() {
        assert_eq!(parse("0.5 0.25\n# c\n0.1 0.2 32\nbad"), vec![(0.5, 0.25, 16), (0.1, 0.2, 32)]);
    }

    #[test]
    fn decodes_r11g11b10() {
        // 1.0 in each: exponent 15, mantissa 0.
        let v: u32 = (15 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22);
        assert_eq!(decode(vk::Format::B10G11R11_UFLOAT_PACK32, &v.to_le_bytes()), Some(vec![1.0, 1.0, 1.0]));
    }
}

//! The pipeline graphics-state blob (`GraphicsState::to_bytes` /
//! `from_bytes`, `pipeline/host.rs` on the capture branch): plain D3D12
//! descriptions as bytes, in this order: blend desc (328), sample mask (4),
//! rasterizer (44), depth-stencil (52), input element count (u32), each as
//! name length (u32) + name + `D3D12_INPUT_ELEMENT_DESC` (32, name pointer
//! zeroed), strip cut (u32), topology type (u32), render target formats
//! (8 x u32 + count u32), depth format (u32), sample desc (2 x u32), then
//! `DepthBoundsTestEnable` (u32, from subobject 21 `DEPTH_STENCIL1`), then the title's own
//! render target formats (8 x u32 + count u32) and depth format (u32).
//!
//! The formats in the middle are the PE side's host formats: boxon-gpu-vk `pc_format` (D16S8,
//! 118-120, becomes D24S8, 45-47) and `target_format` (86/115 -> 28, 67 -> 10 on a host that
//! cannot render to them). vkback makes its images in the title's formats, so `rt_formats` and
//! `depth_format` are the title's own and the host ones are kept apart (`host_rt_formats`,
//! `host_depth_format`). Older recordings: without the depth bounds flag it reads as `false`;
//! without the title's formats the host ones stand for both.

use crate::rd::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtBlend {
    pub blend_enable: bool,
    pub logic_enable: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
    pub logic_op: u32,
    pub write_mask: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputElement {
    pub name: String,
    pub semantic_index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub class: u32,
    pub step_rate: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GraphicsState {
    pub alpha_to_coverage: bool,
    pub independent_blend: bool,
    pub blend: [RtBlend; 8],
    pub sample_mask: u32,
    /// Fill, cull, front-ccw, bias, bias clamp, slope bias, depth clip,
    /// multisample, aa line, forced samples, conservative raster.
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_ccw: bool,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_bias: f32,
    pub depth_clip: bool,
    pub multisample: bool,
    pub aa_lines: bool,
    pub forced_samples: u32,
    pub conservative: u32,
    pub depth_enable: bool,
    pub depth_write_mask: u32,
    pub depth_func: u32,
    /// `D3D12_DEPTH_STENCIL_DESC1::DepthBoundsTestEnable`.
    pub depth_bounds: bool,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    /// Per face (front, back): fail, depth fail, pass, func.
    pub stencil_faces: [[u32; 4]; 2],
    pub inputs: Vec<InputElement>,
    pub strip_cut: u32,
    /// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`.
    pub topology: u32,
    /// The title's own target formats (the host ones in recordings that lack them).
    pub rt_formats: [u32; 8],
    pub rt_count: u32,
    /// The title's own depth format (the host one in recordings that lack it).
    pub depth_format: u32,
    /// The formats the PE side's host pipeline names (`pc_format`, `target_format` stand-ins).
    pub host_rt_formats: [u32; 8],
    pub host_depth_format: u32,
    pub samples: u32,
    pub sample_quality: u32,
}

/// `D3D12_RT_FORMAT_ARRAY`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RtFormatArray {
    formats: [u32; 8],
    count: u32,
}

/// The part after the input elements that every recording has: `D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`,
/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`, the host target formats, the host depth format, `DXGI_SAMPLE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FixedTail {
    strip_cut: u32,
    topology: u32,
    targets: RtFormatArray,
    depth_format: u32,
    samples: [u32; 2],
}

/// The tail with what later recordings append: the depth bounds flag, then the title's own target
/// and depth formats.
struct Tail {
    fixed: FixedTail,
    depth_bounds: bool,
    title: Option<(RtFormatArray, u32)>,
}

impl Tail {
    fn read(b: &[u8]) -> Option<Tail> {
        fn pod<T: Copy + Default>(b: &[u8]) -> Option<T> {
            let b = b.get(..size_of::<T>())?;
            let mut v = T::default();
            // SAFETY: T is a repr(C) struct of u32s: every byte pattern is a value.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (&raw mut v).cast::<u8>(), size_of::<T>()) };
            Some(v)
        }
        const FIXED: usize = size_of::<FixedTail>();
        const BOUNDS: usize = FIXED + 4;
        const TITLE: usize = BOUNDS + size_of::<RtFormatArray>() + 4;
        let fixed = pod::<FixedTail>(b)?;
        let (depth_bounds, title) = match b.len() {
            FIXED => (false, None),
            BOUNDS => (pod::<u32>(&b[FIXED..])? != 0, None),
            TITLE => (pod::<u32>(&b[FIXED..])? != 0, Some((pod::<RtFormatArray>(&b[BOUNDS..])?, pod::<u32>(&b[TITLE - 4..])?))),
            _ => return None,
        };
        Some(Tail { fixed, depth_bounds, title })
    }
}

impl GraphicsState {
    pub fn parse(b: &[u8]) -> Option<GraphicsState> {
        const BLEND: usize = 8 + 8 * 40;
        let fixed = BLEND + 4 + 44 + 52 + 4;
        if b.len() < fixed {
            return None;
        }
        let mut blend = [RtBlend {
            blend_enable: false,
            logic_enable: false,
            src: 0,
            dst: 0,
            op: 0,
            src_alpha: 0,
            dst_alpha: 0,
            op_alpha: 0,
            logic_op: 0,
            write_mask: 0,
        }; 8];
        for (i, rt) in blend.iter_mut().enumerate() {
            let o = 8 + 40 * i;
            *rt = RtBlend {
                blend_enable: u32_at(b, o) != 0,
                logic_enable: u32_at(b, o + 4) != 0,
                src: u32_at(b, o + 8),
                dst: u32_at(b, o + 12),
                op: u32_at(b, o + 16),
                src_alpha: u32_at(b, o + 20),
                dst_alpha: u32_at(b, o + 24),
                op_alpha: u32_at(b, o + 28),
                logic_op: u32_at(b, o + 32),
                write_mask: b[o + 36],
            };
        }
        let mut at = BLEND;
        let sample_mask = u32_at(b, at);
        at += 4;
        let r = at;
        at += 44;
        let d = at;
        at += 52;
        let n = u32_at(b, at) as usize;
        at += 4;
        if n > 64 {
            return None;
        }
        let mut inputs = Vec::with_capacity(n);
        for _ in 0..n {
            let len = u32_at(b, at) as usize;
            at += 4;
            let name = String::from_utf8_lossy(b.get(at..at + len)?).into_owned();
            at += len;
            let e = b.get(at..at + 32)?;
            at += 32;
            inputs.push(InputElement {
                name,
                semantic_index: u32_at(e, 8),
                format: u32_at(e, 12),
                slot: u32_at(e, 16),
                offset: u32_at(e, 20),
                class: u32_at(e, 24),
                step_rate: u32_at(e, 28),
            });
        }
        let tail = Tail::read(b.get(at..)?)?;
        let (rt_formats, depth_format) = match tail.title {
            Some(t) => (t.0.formats, t.1),
            None => (tail.fixed.targets.formats, tail.fixed.depth_format),
        };
        let face = |o: usize| [u32_at(b, d + o), u32_at(b, d + o + 4), u32_at(b, d + o + 8), u32_at(b, d + o + 12)];
        Some(GraphicsState {
            alpha_to_coverage: u32_at(b, 0) != 0,
            independent_blend: u32_at(b, 4) != 0,
            blend,
            sample_mask,
            fill_mode: u32_at(b, r),
            cull_mode: u32_at(b, r + 4),
            front_ccw: u32_at(b, r + 8) != 0,
            depth_bias: i32_at(b, r + 12),
            depth_bias_clamp: f32_at(b, r + 16),
            slope_scaled_bias: f32_at(b, r + 20),
            depth_clip: u32_at(b, r + 24) != 0,
            multisample: u32_at(b, r + 28) != 0,
            aa_lines: u32_at(b, r + 32) != 0,
            forced_samples: u32_at(b, r + 36),
            conservative: u32_at(b, r + 40),
            depth_enable: u32_at(b, d) != 0,
            depth_write_mask: u32_at(b, d + 4),
            depth_func: u32_at(b, d + 8),
            depth_bounds: tail.depth_bounds,
            stencil_enable: u32_at(b, d + 12) != 0,
            stencil_read_mask: b[d + 16],
            stencil_write_mask: b[d + 17],
            stencil_faces: [face(20), face(36)],
            inputs,
            strip_cut: tail.fixed.strip_cut,
            topology: tail.fixed.topology,
            rt_formats,
            rt_count: tail.fixed.targets.count,
            depth_format,
            host_rt_formats: tail.fixed.targets.formats,
            host_depth_format: tail.fixed.depth_format,
            samples: tail.fixed.samples[0],
            sample_quality: tail.fixed.samples[1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The PE side's blob (boxon-gpu `pipeline/host.rs` `GraphicsState::to_bytes`) with no input
    /// elements: a D16S8 depth target (118, sent as D24S8 45) and a B5G5R5A1 target (86, sent as its
    /// stand-in 28).
    fn blob() -> Vec<u8> {
        let mut b = vec![0u8; 328 + 4 + 44 + 52 + 4];
        let w = |b: &mut Vec<u8>, v: &[u32]| v.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
        w(&mut b, &[0, 3]);
        w(&mut b, &[28, 10, 0, 0, 0, 0, 0, 0, 2, 45, 1, 0]);
        w(&mut b, &[1]);
        w(&mut b, &[86, 10, 0, 0, 0, 0, 0, 0, 2, 118]);
        b
    }

    #[test]
    fn the_tail_layout_is_d3d12s() {
        assert_eq!((size_of::<RtFormatArray>(), size_of::<FixedTail>()), (36, 56));
        assert_eq!(std::mem::offset_of!(FixedTail, depth_format), 44);
    }

    #[test]
    fn title_formats_win_and_old_recordings_still_decode() {
        let b = blob();
        let g = GraphicsState::parse(&b).unwrap();
        assert_eq!((g.rt_count, g.rt_formats[..2].to_vec(), g.depth_format), (2, vec![86, 10], 118));
        assert_eq!((g.host_rt_formats[0], g.host_depth_format, g.topology, g.samples), (28, 45, 3, 1));
        assert!(g.depth_bounds);
        // Before the title's formats were sent: the host ones stand for both.
        let old = GraphicsState::parse(&b[..b.len() - 40]).unwrap();
        assert!(old.depth_bounds);
        assert_eq!((old.rt_formats[0], old.depth_format), (28, 45));
        // Before the depth bounds flag.
        let older = GraphicsState::parse(&b[..b.len() - 44]).unwrap();
        assert!(!older.depth_bounds);
        assert_eq!(older.rt_formats, older.host_rt_formats);
        assert!(GraphicsState::parse(&b[..b.len() - 2]).is_none(), "a torn tail");
    }
}

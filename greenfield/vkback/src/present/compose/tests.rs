//! #216: the compositor model against analytic linear-light references, a CPU reference of
//! `shaders/present_scale.comp` driven by the same [`Push`], and the shader's own text (flag bits,
//! pass order, the single encode site) so the GPU path cannot drift from what is tested here.
//! #217 extends the reference with the HDR10 paths (PQ / scRGB scenes, the UI at paper white, PQ
//! output, an HDR scene on an SDR swapchain) and binds the shaders' HDR constants to `hdr.rs`.

use super::*;
use frame::d3d::Rect;
use frame::present::PresentPlane;

const SHADER: &str = include_str!("../../../shaders/present_scale.comp");
const BLEND_FRAG: &str = include_str!("../blend.frag");

fn decode(c: f32) -> f32 {
    if c > 0.04045 {
        ((c + 0.055) / 1.055).powf(2.4)
    } else {
        c / 12.92
    }
}

fn encode(c: f32) -> f32 {
    if c > 0.003_130_8 {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    } else {
        c * 12.92
    }
}

/// An image of stored values (what the title wrote).
#[derive(Clone, Debug, PartialEq)]
struct Img {
    w: usize,
    h: usize,
    px: Vec<[f32; 4]>,
}

impl Img {
    fn fill(w: usize, h: usize, c: [f32; 4]) -> Img {
        Img {
            w,
            h,
            px: vec![c; w * h],
        }
    }
    fn at(&self, x: i32, y: i32) -> [f32; 4] {
        self.px[y as usize * self.w + x as usize]
    }
    fn set(&mut self, x: usize, y: usize, c: [f32; 4]) {
        self.px[y * self.w + x] = c;
    }
}

fn mix4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// The CPU reference of `present_scale.comp` for the area (shrink / 1:1) and bilinear scene paths
/// and the UI composite, in the shader's order.
fn reference(p: &Push, scene: &Img, ui: Option<&Img>) -> Img {
    let (dw, dh) = (p.dst[0] as usize, p.dst[1] as usize);
    let mut out = Img::fill(dw, dh, [0.0; 4]);
    let bounds = |r: [f32; 4], w: usize, h: usize| -> [i32; 4] {
        let lo = [
            (r[0].floor() as i32).clamp(0, w as i32 - 1),
            (r[1].floor() as i32).clamp(0, h as i32 - 1),
        ];
        [
            lo[0],
            lo[1],
            (r[2].ceil() as i32).clamp(lo[0] + 1, w as i32),
            (r[3].ceil() as i32).clamp(lo[1] + 1, h as i32),
        ]
    };
    let fetch_scene = |x: i32, y: i32, b: [i32; 4]| -> [f32; 4] {
        let mut c = scene.at(x.clamp(b[0], b[2] - 1), y.clamp(b[1], b[3] - 1));
        if p.flags & flags::DECODE_SCENE != 0 {
            for v in &mut c[..3] {
                *v = decode(*v);
            }
        } else if p.flags & flags::SCENE_PQ != 0 {
            for v in &mut c[..3] {
                *v = crate::hdr::pq::eotf(*v);
            }
        } else if p.flags & flags::SCENE_SCRGB != 0 {
            let y = crate::hdr::mul3(&crate::hdr::BT709_TO_BT2020, [c[0], c[1], c[2]]);
            c[..3].copy_from_slice(
                &y.map(|v| v * crate::hdr::SCRGB_WHITE_NITS / crate::hdr::PQ_MAX_NITS),
            );
        }
        c
    };
    let absolute = p.flags & (flags::SCENE_PQ | flags::SCENE_SCRGB) != 0;
    let fetch_ui = |img: &Img, x: i32, y: i32| -> [f32; 4] {
        let mut c = img.at(x, y);
        let dec = p.flags & flags::DECODE_UI != 0;
        match (p.flags >> flags::UI_ALPHA_SHIFT) & 3 {
            2 => {
                c[3] = 1.0;
                if dec {
                    c[..3].iter_mut().for_each(|v| *v = decode(*v));
                }
            }
            1 => {
                let a = c[3];
                c[..3]
                    .iter_mut()
                    .for_each(|v| *v = if dec { decode(*v) } else { *v } * a);
            }
            _ if dec => {
                let a = c[3];
                c[..3].iter_mut().for_each(|x| {
                    let v = x.clamp(0.0, a);
                    let lin = if a > 0.0 { decode(v / a) * a } else { 0.0 };
                    *x = lin + decode((*x - v).max(0.0));
                });
            }
            _ => {}
        }
        c
    };
    for oy in 0..dh {
        for ox in 0..dw {
            let pc = [ox as f32 + 0.5, oy as f32 + 0.5];
            let inside =
                |r: [f32; 4]| pc[0] >= r[0] && pc[1] >= r[1] && pc[0] < r[2] && pc[1] < r[3];
            let mut r = [0.0, 0.0, 0.0, 1.0];
            let sd = [
                p.scene_dst[2] - p.scene_dst[0],
                p.scene_dst[3] - p.scene_dst[1],
            ];
            if inside(p.scene_dst) && sd[0] > 0.0 && sd[1] > 0.0 {
                let b = bounds(p.scene_src, scene.w, scene.h);
                let sc = [
                    (p.scene_src[2] - p.scene_src[0]) / sd[0],
                    (p.scene_src[3] - p.scene_src[1]) / sd[1],
                ];
                let lo = [
                    p.scene_src[0] + (ox as f32 - p.scene_dst[0]) * sc[0],
                    p.scene_src[1] + (oy as f32 - p.scene_dst[1]) * sc[1],
                ];
                if p.flags & flags::BILINEAR != 0 {
                    let uv = [lo[0] + 0.5 * sc[0] - 0.5, lo[1] + 0.5 * sc[1] - 0.5];
                    let base = [uv[0].floor() as i32, uv[1].floor() as i32];
                    let f = [uv[0] - base[0] as f32, uv[1] - base[1] as f32];
                    let a = mix4(
                        fetch_scene(base[0], base[1], b),
                        fetch_scene(base[0] + 1, base[1], b),
                        f[0],
                    );
                    let c = mix4(
                        fetch_scene(base[0], base[1] + 1, b),
                        fetch_scene(base[0] + 1, base[1] + 1, b),
                        f[0],
                    );
                    r = mix4(a, c, f[1]);
                } else {
                    assert!(
                        sc[0] >= 1.0 && sc[1] >= 1.0,
                        "the reference covers the area path only"
                    );
                    let hi = [lo[0] + sc[0], lo[1] + sc[1]];
                    let clo = [lo[0].max(b[0] as f32), lo[1].max(b[1] as f32)];
                    let chi = [hi[0].min(b[2] as f32), hi[1].min(b[3] as f32)];
                    let (mut sum, mut ws) = ([0.0f32; 4], 0.0f32);
                    for y in clo[1].floor() as i32..chi[1].ceil() as i32 {
                        let wy = chi[1].min(y as f32 + 1.0) - clo[1].max(y as f32);
                        for x in clo[0].floor() as i32..chi[0].ceil() as i32 {
                            let w =
                                ((chi[0].min(x as f32 + 1.0) - clo[0].max(x as f32)) * wy).max(0.0);
                            let c = fetch_scene(x, y, b);
                            (0..4).for_each(|i| sum[i] += c[i] * w);
                            ws += w;
                        }
                    }
                    r = sum.map(|v| v / ws);
                }
                if p.sharpen > 0.0 {
                    let cx = ((lo[0] + 0.5 * sc[0]).floor() as i32).clamp(b[0], b[2] - 1);
                    let cy = ((lo[1] + 0.5 * sc[1]).floor() as i32).clamp(b[1], b[3] - 1);
                    let (sx, sy) = ((sc[0].round() as i32).max(1), (sc[1].round() as i32).max(1));
                    let nb = [
                        fetch_scene(cx, cy - sy, b),
                        fetch_scene(cx, cy + sy, b),
                        fetch_scene(cx + sx, cy, b),
                        fetch_scene(cx - sx, cy, b),
                    ];
                    for i in 0..3 {
                        let mn = nb.iter().fold(r[i], |m, c| m.min(c[i]));
                        let mx = nb.iter().fold(r[i], |m, c| m.max(c[i]));
                        let avg = 0.25 * nb.iter().map(|c| c[i]).sum::<f32>();
                        let amp = (mn.min(1.0 - mx) / mx.max(1e-4)).clamp(0.0, 1.0);
                        r[i] =
                            (r[i] + p.sharpen * 0.65 * amp.sqrt() * (r[i] - avg)).clamp(0.0, 1.0);
                    }
                }
            }
            if p.flags & flags::COMPOSITE != 0 {
                let img = ui.expect("a UI image with COMPOSITE");
                let ud = [p.ui_dst[2] - p.ui_dst[0], p.ui_dst[3] - p.ui_dst[1]];
                if inside(p.ui_dst) && ud[0] > 0.0 && ud[1] > 0.0 {
                    let ub = bounds(p.ui_src, img.w, img.h);
                    let us = [
                        (p.ui_src[2] - p.ui_src[0]) / ud[0],
                        (p.ui_src[3] - p.ui_src[1]) / ud[1],
                    ];
                    let o0 = [
                        (p.ui_src[0] + (ox as f32 - p.ui_dst[0]) * us[0]).max(ub[0] as f32),
                        (p.ui_src[1] + (oy as f32 - p.ui_dst[1]) * us[1]).max(ub[1] as f32),
                    ];
                    let o1 = [
                        (o0[0] + us[0]).min(ub[2] as f32),
                        (o0[1] + us[1]).min(ub[3] as f32),
                    ];
                    let (mut oa, mut ow) = ([0.0f32; 4], 0.0f32);
                    let (x0, x1) = (
                        (o0[0].floor() as i32).clamp(ub[0], ub[2] - 1),
                        (o1[0].ceil() as i32 - 1).clamp(ub[0], ub[2] - 1),
                    );
                    let (y0, y1) = (
                        (o0[1].floor() as i32).clamp(ub[1], ub[3] - 1),
                        (o1[1].ceil() as i32 - 1).clamp(ub[1], ub[3] - 1),
                    );
                    for y in y0..=y1 {
                        let wy = o1[1].min(y as f32 + 1.0) - o0[1].max(y as f32);
                        for x in x0..=x1 {
                            let w =
                                ((o1[0].min(x as f32 + 1.0) - o0[0].max(x as f32)) * wy).max(0.0);
                            let c = fetch_ui(img, x, y);
                            (0..4).for_each(|i| oa[i] += c[i] * w);
                            ow += w;
                        }
                    }
                    let mut ov = if ow > 0.0 {
                        oa.map(|v| v / ow)
                    } else {
                        [0.0; 4]
                    };
                    if absolute {
                        let y =
                            crate::hdr::mul3(&crate::hdr::BT709_TO_BT2020, [ov[0], ov[1], ov[2]]);
                        ov[..3].copy_from_slice(&y.map(|v| v * p.hdr[0]));
                    }
                    let a = ov[3].clamp(0.0, 1.0);
                    (0..3).for_each(|i| r[i] = ov[i] + r[i] * (1.0 - a));
                }
                r[3] = 1.0;
            }
            // INVARIANT (#399): Sheet dim and HDR highlight roll-off run after the UI composite.
            if p.hdr[1] > 0.0 {
                if p.hdr[2] > 0.0 && absolute {
                    for v in &mut r[..3] {
                        *v = *v * p.hdr[2] / v.max(p.hdr[2]);
                    }
                }
                for v in &mut r[..3] {
                    *v *= 1.0 - p.hdr[1];
                }
            }
            // encode_output: the one transfer-function site.
            let t = (p.flags >> flags::OUT_TRANSFER_SHIFT) & 3;
            if t == Transfer::Pq as u32 {
                let y = if absolute {
                    [r[0], r[1], r[2]]
                } else {
                    crate::hdr::mul3(&crate::hdr::BT709_TO_BT2020, [r[0], r[1], r[2]])
                        .map(|v| v * p.hdr[0])
                };
                r[..3].copy_from_slice(&y.map(crate::hdr::pq::oetf));
            } else {
                if absolute {
                    let c = sdr_from_absolute([r[0], r[1], r[2]]);
                    r[..3].copy_from_slice(&c);
                }
                for v in &mut r[..3] {
                    *v = v.clamp(0.0, 1.0);
                    if t == Transfer::Srgb as u32 {
                        *v = encode(*v);
                    }
                }
            }
            out.set(ox, oy, r);
        }
    }
    out
}

fn plane(w: u32, h: u32, desc: PlaneDesc) -> PlaneIn {
    PlaneIn {
        w,
        h,
        enc: Encoding::SrgbValues,
        desc,
    }
}

fn frame(
    scene: (u32, u32),
    ui: Option<(u32, u32, AlphaMode)>,
    out: (u32, u32),
    sharpen: f32,
) -> Frame {
    Frame {
        scene: plane(scene.0, scene.1, PlaneDesc::default()),
        ui: ui.map(|(w, h, alpha)| {
            plane(
                w,
                h,
                PlaneDesc {
                    alpha,
                    ..Default::default()
                },
            )
        }),
        out,
        filter: PresentFilter::Scale,
        sharpen,
        pq_out: false,
    }
}

fn close(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn srgb_round_trip_every_8bit_code() {
    for i in 0..=255u32 {
        let c = i as f32 / 255.0;
        assert!(close(encode(decode(c)), c, 2e-6), "code {i}");
    }
    assert!(close(encode(0.5), 0.735_357, 1e-5));
    assert!(close(decode(0.5), 0.214_041, 1e-5));
}

/// 50% translucent white UI over a black scene and 50% black UI over a white scene: linear light
/// gives `encode(0.5)` = 0.7354 for both; the old gamma-space blend gave 0.5 (darkened).
#[test]
fn translucent_ui_edges_match_the_linear_light_reference() {
    for (alpha, ui_px) in [
        (AlphaMode::Premultiplied, [0.5, 0.5, 0.5, 0.5]),
        (AlphaMode::Straight, [1.0, 1.0, 1.0, 0.5]),
    ] {
        let f = frame((4, 4), Some((4, 4, alpha)), (4, 4), 0.0);
        let out = reference(
            &f.push(),
            &Img::fill(4, 4, [0.0, 0.0, 0.0, 1.0]),
            Some(&Img::fill(4, 4, ui_px)),
        );
        assert!(
            close(out.at(1, 1)[0], encode(0.5), 1e-5),
            "{alpha:?} white over black: {}",
            out.at(1, 1)[0]
        );
        assert!(out.at(1, 1)[0] - 0.5 > 0.2, "not the gamma-space 0.5");
        assert_eq!(out.at(1, 1)[3], 1.0);
    }
    let f = frame((4, 4), Some((4, 4, AlphaMode::Premultiplied)), (4, 4), 0.0);
    let out = reference(
        &f.push(),
        &Img::fill(4, 4, [1.0; 4]),
        Some(&Img::fill(4, 4, [0.0, 0.0, 0.0, 0.5])),
    );
    assert!(
        close(out.at(2, 2)[1], encode(0.5), 1e-5),
        "black over white: {}",
        out.at(2, 2)[1]
    );
    // An opaque UI plane covers the scene; a transparent one leaves it exactly.
    let f = frame((4, 4), Some((4, 4, AlphaMode::Opaque)), (4, 4), 0.0);
    let out = reference(
        &f.push(),
        &Img::fill(4, 4, [1.0; 4]),
        Some(&Img::fill(4, 4, [0.25, 0.25, 0.25, 0.0])),
    );
    assert!(close(out.at(0, 0)[2], 0.25, 1e-5));
    let f = frame((4, 4), Some((4, 4, AlphaMode::Premultiplied)), (4, 4), 0.0);
    let out = reference(
        &f.push(),
        &Img::fill(4, 4, [0.3, 0.6, 0.9, 1.0]),
        Some(&Img::fill(4, 4, [0.0; 4])),
    );
    assert!(close(out.at(3, 3)[0], 0.3, 1e-5) && close(out.at(3, 3)[2], 0.9, 1e-5));
}

/// A one-texel white stroke in a 2x-supersampled UI plane (4K over a 1080p output) averages to 50%
/// coverage in linear light: `encode(0.5)`, not the gamma-space 0.5 that thinned the strokes.
#[test]
fn subpixel_ui_strokes_downsample_in_linear_light() {
    let mut ui = Img::fill(4, 2, [0.0; 4]);
    for y in 0..2 {
        ui.set(1, y, [1.0; 4]);
    }
    let f = frame((2, 1), Some((4, 2, AlphaMode::Premultiplied)), (2, 1), 0.0);
    let out = reference(&f.push(), &Img::fill(2, 1, [0.0, 0.0, 0.0, 1.0]), Some(&ui));
    assert!(
        close(out.at(0, 0)[0], encode(0.5), 1e-5),
        "{}",
        out.at(0, 0)[0]
    );
    assert!(close(out.at(1, 0)[0], 0.0, 1e-6));
    // The scene's own shrink is linear light too (black/white columns -> encode(0.5)).
    let mut scene = Img::fill(4, 2, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..2 {
        scene.set(0, y, [1.0; 4]);
    }
    let out = reference(&frame((4, 2), None, (2, 1), 0.0).push(), &scene, None);
    assert!(close(out.at(0, 0)[0], encode(0.5), 1e-5));
}

fn checker(w: usize, h: usize) -> Img {
    let mut s = Img::fill(w, h, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..h {
        for x in 0..w {
            let v = if (x + y) % 2 == 0 { 0.3 } else { 0.7 };
            s.set(x, y, [v, v, v, 1.0]);
        }
    }
    s
}

/// RCAS runs on the scene before the UI: an opaque UI pixel is the same with any sharpening, and a
/// translucent one is exactly `ui + sharpened_scene * (1 - a)` (the UI itself never sharpened).
#[test]
fn rcas_sharpens_the_scene_before_the_ui_and_never_the_ui() {
    let scene = checker(8, 8);
    let mut ui = Img::fill(8, 8, [0.0; 4]);
    for y in 0..8 {
        for x in 0..4 {
            ui.set(
                x,
                y,
                if (x + y) % 2 == 0 {
                    [0.2, 0.2, 0.2, 1.0]
                } else {
                    [0.8, 0.8, 0.8, 1.0]
                },
            );
        }
    }
    let soft = reference(
        &frame((8, 8), Some((8, 8, AlphaMode::Premultiplied)), (8, 8), 0.0).push(),
        &scene,
        Some(&ui),
    );
    let sharp = reference(
        &frame((8, 8), Some((8, 8, AlphaMode::Premultiplied)), (8, 8), 1.0).push(),
        &scene,
        Some(&ui),
    );
    for y in 0..8 {
        for x in 0..4 {
            assert_eq!(
                soft.at(x, y),
                sharp.at(x, y),
                "UI pixel ({x},{y}) changed by sharpening"
            );
        }
    }
    assert!(
        (0..8).any(|y| (4..8).any(|x| soft.at(x, y) != sharp.at(x, y))),
        "the scene is sharpened"
    );

    let tui = Img::fill(8, 8, [0.25, 0.25, 0.25, 0.5]);
    let with_ui = reference(
        &frame((8, 8), Some((8, 8, AlphaMode::Premultiplied)), (8, 8), 1.0).push(),
        &scene,
        Some(&tui),
    );
    let scene_only = reference(&frame((8, 8), None, (8, 8), 1.0).push(), &scene, None);
    let ui_lin = decode(0.25 / 0.5) * 0.5;
    for y in 0..8 {
        for x in 0..8 {
            let want = encode(ui_lin + decode(scene_only.at(x, y)[0]) * 0.5);
            assert!(
                close(with_ui.at(x, y)[0], want, 2e-5),
                "({x},{y}): {} vs {want}",
                with_ui.at(x, y)[0]
            );
        }
    }
}

/// The plane rectangles: a source crop and a normalized destination placement map to output pixels.
#[test]
fn plane_rectangles_map_to_output_pixels() {
    let d = PlaneDesc {
        src_rect: Some([10, 20, 110, 70]),
        dst_rect: Some([0.25, 0.0, 0.75, 1.0]),
        ..Default::default()
    };
    assert_eq!(
        d.rects((1920, 1080), (1000, 500)),
        ([250.0, 0.0, 750.0, 500.0], [10.0, 20.0, 110.0, 70.0])
    );
    assert_eq!(
        PlaneDesc::default().rects((1920, 1080), (1280, 720)),
        ([0.0, 0.0, 1280.0, 720.0], [0.0, 0.0, 1920.0, 1080.0])
    );
    // Outside the scene's destination rectangle the output is black; inside it the crop is shown.
    let mut f = frame((4, 2), None, (4, 2), 0.0);
    f.scene.desc = PlaneDesc {
        src_rect: Some([2, 0, 4, 2]),
        dst_rect: Some([0.5, 0.0, 1.0, 1.0]),
        ..Default::default()
    };
    let mut scene = Img::fill(4, 2, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..2 {
        scene.set(2, y, [1.0; 4]);
        scene.set(3, y, [1.0; 4]);
    }
    let out = reference(&f.push(), &scene, None);
    assert_eq!((out.at(0, 0)[0], out.at(1, 1)[0]), (0.0, 0.0));
    assert!(close(out.at(2, 0)[0], 1.0, 1e-6) && close(out.at(3, 1)[0], 1.0, 1e-6));
}

#[test]
fn present_plane_parameters_validate_and_map() {
    let p = PresentPlane {
        token: 1,
        resources: vec![1],
        color_space: COLOR_SPACE_SRGB,
        flags: 2,
        src_rects: Some(vec![Rect {
            left: 0,
            top: 0,
            right: 3840,
            bottom: 2160,
        }]),
        dst_rects: Some(vec![[0.0f32, 0.0, 1.0, 1.0].map(f32::to_bits)]),
    };
    let (d, r) = PlaneDesc::from_present(&p, 1, 3840, 2160);
    assert!(r.is_empty());
    assert_eq!(
        (d.src_rect, d.dst_rect, d.alpha, d.linear),
        (
            Some([0, 0, 3840, 2160]),
            Some([0.0, 0.0, 1.0, 1.0]),
            AlphaMode::Straight,
            false
        )
    );
    assert_eq!(
        PlaneDesc::from_present(&p, 0, 3840, 2160).0.alpha,
        AlphaMode::Opaque,
        "the scene plane is opaque"
    );
    for (flags, want) in [
        (0, AlphaMode::Premultiplied),
        (1, AlphaMode::Premultiplied),
        (3, AlphaMode::Opaque),
    ] {
        assert_eq!(
            PlaneDesc::from_present(&PresentPlane { flags, ..p.clone() }, 1, 3840, 2160)
                .0
                .alpha,
            want
        );
    }
    let lin = PresentPlane {
        color_space: COLOR_SPACE_LINEAR,
        ..p.clone()
    };
    assert!(PlaneDesc::from_present(&lin, 1, 3840, 2160).0.linear);
    let hdr10 = PresentPlane {
        color_space: COLOR_SPACE_HDR10,
        ..p.clone()
    };
    let (_, r) = PlaneDesc::from_present(&hdr10, 1, 3840, 2160);
    assert_eq!(r, vec!["HDR10 colour space on the UI plane"]);
    // #217: HDR10 on the scene plane is taken: PQ whatever the format says.
    let (d, r) = PlaneDesc::from_present(&hdr10, 0, 3840, 2160);
    assert!(r.is_empty() && d.hdr10);
    assert_eq!(d.encoding(Encoding::SrgbValues), Encoding::Pq);
    let bad = PresentPlane {
        src_rects: Some(vec![Rect {
            left: 0,
            top: 0,
            right: 4000,
            bottom: 2160,
        }]),
        dst_rects: Some(vec![[f32::NAN, 0.0, 1.0, 1.0].map(f32::to_bits)]),
        color_space: 99,
        ..p
    };
    let (d, r) = PlaneDesc::from_present(&bad, 1, 3840, 2160);
    assert_eq!((d.src_rect, d.dst_rect), (None, None));
    assert_eq!(
        r,
        vec!["source rectangle", "destination rectangle", "colour space"]
    );
}

#[test]
fn flags_follow_formats_alpha_filter_and_transfer() {
    assert_eq!(encoding(vk::Format::R8G8B8A8_UNORM), Encoding::SrgbValues);
    assert_eq!(encoding(vk::Format::B8G8R8A8_SRGB), Encoding::SrgbView);
    assert_eq!(encoding(vk::Format::R16G16B16A16_SFLOAT), Encoding::Linear);
    let f = frame(
        (1920, 1080),
        Some((3840, 2160, AlphaMode::Premultiplied)),
        (2560, 1440),
        0.0,
    );
    assert_eq!(
        f.flags(),
        flags::DECODE_SCENE
            | flags::COMPOSITE
            | flags::DECODE_UI
            | (Transfer::Srgb as u32) << flags::OUT_TRANSFER_SHIFT
    );
    let p = f.push();
    assert_eq!(
        (p.src, p.dst, p.over),
        ([1920, 1080], [2560, 1440], [3840, 2160])
    );
    let mut g = frame(
        (1920, 1080),
        Some((3840, 2160, AlphaMode::Straight)),
        (1920, 1080),
        0.0,
    );
    g.filter = PresentFilter::Blit;
    g.scene.enc = Encoding::SrgbView;
    assert_eq!(
        g.flags(),
        flags::BILINEAR
            | flags::COMPOSITE
            | flags::DECODE_UI
            | 1 << flags::UI_ALPHA_SHIFT
            | 1 << flags::OUT_TRANSFER_SHIFT
    );
    g.scene.enc = Encoding::Linear;
    assert_eq!(
        g.transfer(),
        Transfer::Linear,
        "a float scene passes through unencoded, as the blit did"
    );
    g.scene.enc = Encoding::SrgbValues;
    g.scene.desc.linear = true;
    assert_eq!(
        g.transfer(),
        Transfer::Linear,
        "a linear colour space overrides the format"
    );
    assert_eq!(f.push().sharpen, 0.0);
    assert_eq!(
        frame((8, 8), None, (8, 8), 3.0).push().sharpen,
        1.0,
        "clamped"
    );
}

/// #217: the plain-blit fallback never copies an HDR frame raw (SDR values into PQ, or PQ codes into
/// SDR); an SDR frame keeps the #216 fallback.
#[test]
fn the_blit_fallback_never_copies_an_hdr_frame() {
    let sdr = frame((1920, 1080), None, (3840, 2160), 0.0);
    assert!(sdr.blit_may_copy_source());
    let mut pq_out = sdr;
    pq_out.pq_out = true;
    assert!(!pq_out.blit_may_copy_source());
    assert!(pq_out.needs_compute(false));
    let mut hdr_scene = sdr;
    hdr_scene.scene.enc = Encoding::Pq;
    assert!(!hdr_scene.blit_may_copy_source());
    hdr_scene.scene.enc = Encoding::ScRgb;
    assert!(!hdr_scene.blit_may_copy_source());
}

#[test]
fn the_compositor_is_used_whenever_the_blit_cannot_do_the_frame() {
    let one = |ui, out, sharpen, filter, fsr| {
        let mut f = frame((1920, 1080), ui, out, sharpen);
        f.filter = filter;
        f.needs_compute(fsr)
    };
    let ui = Some((3840, 2160, AlphaMode::Premultiplied));
    use PresentFilter::{Blit, Scale};
    // The UI plane is composited whatever the filter, size or format: never bypassed at 1:1.
    for filter in [Scale, Blit] {
        for out in [(1920, 1080), (2560, 1440), (1280, 720)] {
            assert!(one(ui, out, 0.0, filter, false), "{filter:?} {out:?}");
        }
        assert!(
            one(None, (1920, 1080), 0.5, filter, false),
            "sharpening needs the compositor"
        );
        assert!(
            !one(None, (1920, 1080), 0.0, filter, true),
            "1:1 alone is a copy"
        );
    }
    assert!(
        one(None, (1280, 720), 0.0, Scale, false),
        "scale: a shrink is area filtered"
    );
    assert!(
        !one(None, (1280, 720), 0.0, Blit, false),
        "blit: the plain blit"
    );
    assert!(
        !one(None, (2560, 1440), 0.0, Scale, false),
        "plain enlargement: the blit"
    );
    assert!(
        one(None, (2560, 1440), 0.0, Scale, true),
        "an allowed compute enlargement"
    );
    let mut f = frame((1920, 1080), None, (1920, 1080), 0.0);
    f.scene.desc.src_rect = Some([0, 0, 960, 540]);
    assert!(
        f.needs_compute(false),
        "plane rectangles need the compositor"
    );
}

/// The shader's `#define`s are the Rust constants (one source of truth for the wire between them).
#[test]
fn shader_flag_bits_match_rust() {
    let defs: std::collections::HashMap<&str, u32> = SHADER
        .lines()
        .filter_map(|l| l.strip_prefix("#define "))
        .filter_map(|l| l.split_once(' '))
        .map(|(k, v)| {
            let v = v.trim().trim_end_matches('u');
            (
                k,
                v.strip_prefix("0x").map_or_else(
                    || v.parse().unwrap(),
                    |h| u32::from_str_radix(h, 16).unwrap(),
                ),
            )
        })
        .collect();
    assert_eq!(defs["F_DECODE_SCENE"], flags::DECODE_SCENE);
    assert_eq!(defs["F_COMPOSITE"], flags::COMPOSITE);
    assert_eq!(defs["F_DECODE_UI"], flags::DECODE_UI);
    assert_eq!(defs["F_BILINEAR"], flags::BILINEAR);
    assert_eq!(defs["UI_ALPHA_SHIFT"], flags::UI_ALPHA_SHIFT);
    assert_eq!(defs["OUT_TRANSFER_SHIFT"], flags::OUT_TRANSFER_SHIFT);
    assert_eq!(
        defs["UI_ALPHA_PREMULTIPLIED"],
        AlphaMode::Premultiplied as u32
    );
    assert_eq!(defs["UI_ALPHA_STRAIGHT"], AlphaMode::Straight as u32);
    assert_eq!(defs["UI_ALPHA_OPAQUE"], AlphaMode::Opaque as u32);
    assert_eq!(defs["OUT_LINEAR"], Transfer::Linear as u32);
    assert_eq!(defs["OUT_SRGB"], Transfer::Srgb as u32);
    assert_eq!(defs["OUT_PQ"], Transfer::Pq as u32);
    assert_eq!(defs["F_SCENE_PQ"], flags::SCENE_PQ);
    assert_eq!(defs["F_SCENE_SCRGB"], flags::SCENE_SCRGB);
    // The push block: the Rust struct's 112 bytes in the shader's order.
    let block = &SHADER[SHADER.find("uniform P {").unwrap()..SHADER.find("} p;").unwrap()];
    let fields: Vec<&str> = block
        .lines()
        .map(str::trim)
        .filter(|l| l.ends_with(';'))
        .map(|l| l.trim_end_matches(';').rsplit(' ').next().unwrap())
        .collect();
    assert_eq!(
        fields,
        [
            "src_size",
            "dst_size",
            "over_size",
            "flags",
            "sharpen",
            "scene_dst",
            "scene_src",
            "ui_dst",
            "ui_src",
            "hdr"
        ]
    );
}

/// INVARIANT (#216): in the shader, RCAS precedes the UI composite, reads only the scene, and the
/// output is encoded exactly once, after the composite (one transfer-function site for #217).
#[test]
fn shader_pass_order_is_rcas_then_ui_then_one_encode() {
    let main = &SHADER[SHADER.find("void main()").unwrap()..];
    let rcas = main.find("if (p.sharpen > 0.0)").unwrap();
    let ui = main.find("if ((p.flags & F_COMPOSITE) != 0u)").unwrap();
    let dim = main.find("if (p.hdr.y > 0.0)").unwrap();
    let store = main.find("imageStore(dst, o, encode_output(r));").unwrap();
    assert!(
        rcas < ui && ui < dim && dim < store,
        "RCAS, then the UI, then overlay dim/roll-off (#399), then the encode"
    );
    let sharpen_block = &main[rcas..ui];
    assert!(
        !sharpen_block.contains("fetch_ui") && !sharpen_block.contains("over"),
        "RCAS never reads the UI plane"
    );
    assert_eq!(
        SHADER.matches("encode(").count(),
        2,
        "encode is defined once and called only by encode_output"
    );
    assert_eq!(
        SHADER.matches("encode_output(").count(),
        2,
        "encode_output is defined once and called once"
    );
    assert!(
        !main[..store].contains("encode_output("),
        "nothing is encoded before the composite"
    );
}

fn frame_hdr(scene_enc: Encoding, ui: bool, pq_out: bool) -> Frame {
    let mut f = frame(
        (4, 4),
        ui.then_some((4, 4, AlphaMode::Premultiplied)),
        (4, 4),
        0.0,
    );
    f.scene.enc = scene_enc;
    f.pq_out = pq_out;
    f
}

fn pq_nits(nits: f32) -> f32 {
    crate::hdr::pq::oetf(nits / crate::hdr::PQ_MAX_NITS)
}

/// INVARIANT (#217): an SDR scene on an SDR swapchain gets exactly #216's flags and push values
/// (the `hdr` word stays zero, no HDR bit is set) and takes the `rgba8` pipeline, so the SDR path is
/// unchanged; the shader's SDR branch of `encode_output` is #216's clamp-then-encode.
#[test]
fn sdr_frames_are_unchanged_by_hdr10() {
    for enc in [Encoding::SrgbValues, Encoding::SrgbView, Encoding::Linear] {
        for ui in [false, true] {
            let f = frame_hdr(enc, ui, false);
            assert!(!f.hdr());
            let p = f.push();
            assert_eq!(p.hdr, [0.0; 4]);
            assert_eq!(p.flags & (flags::SCENE_PQ | flags::SCENE_SCRGB), 0);
            assert_ne!(
                (p.flags >> flags::OUT_TRANSFER_SHIFT) & 3,
                Transfer::Pq as u32
            );
            assert_eq!(
                super::super::scale::inter_format(f.pq_out),
                vk::Format::R8G8B8A8_UNORM
            );
        }
    }
    let enc_out = &SHADER[SHADER.find("vec4 encode_output(vec4 c)").unwrap()..];
    let enc_out = &enc_out[..enc_out.find("\n}\n").unwrap()];
    assert!(enc_out.contains(
        "vec3 rgb = clamp(absolute_space() ? sdr_from_absolute(c.rgb) : c.rgb, 0.0, 1.0);\n    if (t == OUT_SRGB) rgb = encode(rgb);\n    return vec4(rgb, c.a);"
    ));
    let fetch = &SHADER[SHADER.find("vec4 fetch_scene(").unwrap()..];
    assert!(
        fetch.contains("if ((p.flags & F_DECODE_SCENE) != 0u) c.rgb = decode(c.rgb);\n    else if")
    );
    // The SDR reference itself: sRGB 0.5 grey through the area path stays 0.5.
    let f = frame_hdr(Encoding::SrgbValues, false, false);
    let out = reference(&f.push(), &Img::fill(4, 4, [0.5, 0.5, 0.5, 1.0]), None);
    assert!(out.px.iter().all(|c| close(c[0], 0.5, 1e-6)));
}

/// The encoding of a scene follows what the title was told: PQ for its 10-bit formats and scRGB
/// for float ones only when it was told HDR10; everything else as before.
#[test]
fn scene_encoding_follows_the_title() {
    use crate::hdr::TitleHdr::*;
    use vk::Format as F;
    assert_eq!(
        scene_encoding(F::A2B10G10R10_UNORM_PACK32, Hdr10),
        Encoding::Pq
    );
    assert_eq!(
        scene_encoding(F::A2R10G10B10_UNORM_PACK32, Hdr10),
        Encoding::Pq
    );
    assert_eq!(
        scene_encoding(F::R16G16B16A16_SFLOAT, Hdr10),
        Encoding::ScRgb
    );
    assert_eq!(
        scene_encoding(F::R8G8B8A8_UNORM, Hdr10),
        Encoding::SrgbValues
    );
    for t in [NotAsked, Sdr] {
        assert_eq!(
            scene_encoding(F::A2B10G10R10_UNORM_PACK32, t),
            Encoding::SrgbValues
        );
        assert_eq!(scene_encoding(F::R16G16B16A16_SFLOAT, t), Encoding::Linear);
    }
    let f = frame_hdr(Encoding::Pq, false, true);
    assert_eq!(
        f.flags(),
        flags::SCENE_PQ | (Transfer::Pq as u32) << flags::OUT_TRANSFER_SHIFT
    );
    assert_eq!(
        f.push().hdr,
        [crate::hdr::SDR_REFERENCE_WHITE_NITS / 10000.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        super::super::scale::inter_format(true),
        vk::Format::R16G16B16A16_SFLOAT
    );
    let g = frame_hdr(Encoding::ScRgb, false, false);
    assert_eq!(
        g.flags(),
        flags::SCENE_SCRGB | (Transfer::Srgb as u32) << flags::OUT_TRANSFER_SHIFT
    );
    for pq_out in [false, true] {
        for enc in [Encoding::Pq, Encoding::ScRgb, Encoding::SrgbValues] {
            let f = frame_hdr(enc, false, pq_out);
            assert_eq!(
                f.needs_compute(false),
                pq_out || enc.absolute(),
                "{enc:?} pq_out {pq_out}: only the shader converts"
            );
        }
    }
}

/// An SDR title on an HDR10 swapchain: SDR white lands at paper white (203 nits = PQ 0.5807),
/// grey and colours go BT.709 -> BT.2020 -> paper white -> PQ.
#[test]
fn sdr_content_on_hdr10_lands_at_paper_white() {
    let f = frame_hdr(Encoding::SrgbValues, false, true);
    let p = f.push();
    let white = reference(&p, &Img::fill(4, 4, [1.0, 1.0, 1.0, 1.0]), None);
    assert!(
        white
            .px
            .iter()
            .all(|c| c[..3].iter().all(|&v| close(v, 0.580_689, 3e-5))),
        "{:?}",
        white.px[0]
    );
    let grey = reference(&p, &Img::fill(4, 4, [0.5, 0.5, 0.5, 1.0]), None);
    assert!(close(grey.px[0][0], pq_nits(decode(0.5) * 203.0), 1e-5));
    let red = reference(&p, &Img::fill(4, 4, [1.0, 0.0, 0.0, 1.0]), None);
    let want = crate::hdr::BT709_TO_BT2020.map(|row| pq_nits(row[0] * 203.0));
    assert!(
        (0..3).all(|i| close(red.px[0][i], want[i], 1e-5)),
        "{:?} vs {want:?}",
        red.px[0]
    );
}

/// An HDR10 title on an HDR10 swapchain: its PQ values pass through (decode, filter at 1:1, encode),
/// and its scRGB 1.0 is 80 nits.
#[test]
fn hdr10_scenes_pass_through_on_an_hdr10_swapchain() {
    let p = frame_hdr(Encoding::Pq, false, true).push();
    for nits in [0.0, 100.0, 203.0, 1000.0, 4000.0, 10000.0] {
        let e = pq_nits(nits);
        let out = reference(&p, &Img::fill(4, 4, [e, e * 0.5, e * 0.25, 1.0]), None);
        for (i, k) in [1.0, 0.5, 0.25].iter().enumerate() {
            assert!(
                close(out.px[5][i], e * k, 2e-4),
                "{nits} nits ch {i}: {} vs {}",
                out.px[5][i],
                e * k
            );
        }
    }
    let p = frame_hdr(Encoding::ScRgb, false, true).push();
    let out = reference(&p, &Img::fill(4, 4, [1.0, 1.0, 1.0, 1.0]), None);
    assert!(close(out.px[0][1], pq_nits(80.0), 2e-5), "{}", out.px[0][1]);
}

/// The SDR UI plane over an HDR scene is composited in absolute linear light at paper white: 50%
/// white over 1000 nits is 0.5 * 203 + 0.5 * 1000 nits.
#[test]
fn the_ui_joins_an_hdr_scene_at_paper_white() {
    let p = frame_hdr(Encoding::Pq, true, true).push();
    let scene = Img::fill(
        4,
        4,
        [pq_nits(1000.0), pq_nits(1000.0), pq_nits(1000.0), 1.0],
    );
    let ui = Img::fill(4, 4, [0.5, 0.5, 0.5, 0.5]);
    let out = reference(&p, &scene, Some(&ui));
    let want = pq_nits(0.5 * 203.0 + 0.5 * 1000.0);
    assert!(
        out.px.iter().all(|c| close(c[1], want, 1e-4)),
        "{} vs {want}",
        out.px[0][1]
    );
    // The same UI over the same scene on an SDR swapchain: clipped at paper white.
    let p = frame_hdr(Encoding::Pq, true, false).push();
    assert!(
        reference(&p, &scene, Some(&ui))
            .px
            .iter()
            .all(|c| close(c[0], 1.0, 1e-6))
    );
}

/// An HDR scene on an SDR swapchain: paper white is SDR white, 100 nits is 100 / 203 of it, and
/// highlights clip with their hue kept.
#[test]
fn an_hdr_scene_on_an_sdr_swapchain_is_shown_up_to_paper_white() {
    let p = frame_hdr(Encoding::Pq, false, false).push();
    let px = |nits: [f32; 3]| {
        reference(
            &p,
            &Img::fill(
                4,
                4,
                [pq_nits(nits[0]), pq_nits(nits[1]), pq_nits(nits[2]), 1.0],
            ),
            None,
        )
        .px[0]
    };
    assert!(px([203.0; 3])[..3].iter().all(|&v| close(v, 1.0, 1e-3)));
    assert!(close(px([100.0; 3])[0], encode(100.0 / 203.0), 1e-3));
    let hot = px([4000.0, 2000.0, 0.0]);
    assert!(
        close(hot[0], 1.0, 1e-6) && hot[1] < hot[0] && hot[1] > 0.5,
        "{hot:?}"
    );
    let c = sdr_from_absolute([0.0203, 0.0203, 0.0203]);
    assert!(c.iter().all(|&v| close(v, 1.0, 1e-4)), "{c:?}");
}

/// The shaders' HDR constants are hdr.rs's (one source of truth: matrices, ST.2084, scRGB).
#[test]
fn shader_hdr_constants_match_hdr_rs() {
    let flat = |m: &[[f32; 3]; 3]| m.iter().flatten().copied().collect::<Vec<f32>>();
    let mat = |text: &str, name: &str| -> Vec<f32> {
        let at = &text[text.find(&format!("const mat3 {name} = mat3(")).unwrap()..];
        let body = &at[at.find("mat3(").unwrap() + 5..at.find(");").unwrap()];
        body.replace("vec3(", "")
            .replace(')', "")
            .split(',')
            .map(|t| t.trim().parse().unwrap())
            .collect()
    };
    for text in [SHADER, BLEND_FRAG] {
        assert_eq!(
            mat(text, "BT709_TO_BT2020"),
            flat(&crate::hdr::BT709_TO_BT2020)
        );
    }
    assert_eq!(
        mat(SHADER, "BT2020_TO_BT709"),
        flat(&crate::hdr::BT2020_TO_BT709)
    );
    let konst = |name: &str| -> f32 {
        let at =
            &SHADER[SHADER.find(&format!("const float {name} = ")).unwrap() + name.len() + 15..];
        at[..at.find(';').unwrap()].parse().unwrap()
    };
    use crate::hdr::pq;
    assert_eq!(
        [
            konst("PQ_M1"),
            konst("PQ_M2"),
            konst("PQ_C1"),
            konst("PQ_C2"),
            konst("PQ_C3")
        ],
        [pq::M1, pq::M2, pq::C1, pq::C2, pq::C3]
    );
    assert_eq!(
        konst("SCRGB_SCALE"),
        crate::hdr::SCRGB_WHITE_NITS / crate::hdr::PQ_MAX_NITS
    );
    for c in [
        "0.1593017578125",
        "0.8359375",
        "18.8515625",
        "18.6875",
        "78.84375",
    ] {
        assert!(BLEND_FRAG.contains(c), "blend.frag's PQ constant {c}");
    }
}

/// INVARIANT (#216): a premultiplied UNORM UI texel whose colour exceeds its alpha (additive light:
/// glows, `a` rounded down to a few 8-bit steps) stays bounded and continuous in `a`. Dividing the
/// colour by a tiny alpha before the decode blew `rgb = 0.5, a = 1/255` up to ~390 (saturated white),
/// while `a = 0` gave `decode(0.5)` = 0.21.
#[test]
fn premultiplied_ui_with_tiny_alpha_stays_bounded_and_continuous() {
    let black = Img::fill(1, 1, [0.0, 0.0, 0.0, 1.0]);
    let at = |a: f32| {
        let f = frame((1, 1), Some((1, 1, AlphaMode::Premultiplied)), (1, 1), 0.0);
        reference(&f.push(), &black, Some(&Img::fill(1, 1, [0.5, 0.5, 0.5, a])))
            .at(0, 0)[0]
    };
    let zero = at(0.0);
    assert!(close(zero, 0.5, 1e-5), "a = 0: additive, {zero}");
    for k in 1..=8 {
        let a = k as f32 / 255.0;
        let v = at(a);
        assert!(
            (v - zero).abs() < 0.03,
            "a = {k}/255: {v} jumps away from the a = 0 value {zero}"
        );
    }
    // A valid premultiplied texel (colour <= alpha) is unchanged by the excess term.
    let valid = at(0.5);
    assert!(close(valid, encode(decode(1.0) * 0.5), 1e-5), "{valid}");
}

/// A pass-through (linear transfer, never encoded) scene: the UI plane is composited as stored, as
/// before #216. Decoding it to linear and then writing it unencoded darkened every UI pixel (an
/// opaque 0.5 grey was shown as 0.21).
#[test]
fn a_pass_through_scene_composites_the_ui_unencoded() {
    let mut f = frame((2, 2), Some((2, 2, AlphaMode::Opaque)), (2, 2), 0.0);
    f.scene.enc = Encoding::Linear;
    assert_eq!(f.transfer(), Transfer::Linear);
    assert_eq!(f.flags() & flags::DECODE_UI, 0, "no decode without an encode");
    let out = reference(
        &f.push(),
        &Img::fill(2, 2, [0.0, 0.0, 0.0, 1.0]),
        Some(&Img::fill(2, 2, [0.5, 0.5, 0.5, 1.0])),
    );
    assert!(close(out.at(1, 1)[0], 0.5, 1e-6), "{}", out.at(1, 1)[0]);
    // The same through a linear colour-space override of a UNORM scene.
    let mut g = frame((2, 2), Some((2, 2, AlphaMode::Premultiplied)), (2, 2), 0.0);
    g.scene.desc.linear = true;
    assert_eq!(g.flags() & flags::DECODE_UI, 0);
    // An encoding (sRGB) output still decodes the UI.
    let h = frame((2, 2), Some((2, 2, AlphaMode::Premultiplied)), (2, 2), 0.0);
    assert_ne!(h.flags() & flags::DECODE_UI, 0);
}

/// INVARIANT (#399): With Quick Menu dimming active (`overlay_dim > 0.0`), both the title's scene
/// and its composited UI plane (HUD/subtitles) are dimmed before output encoding.
#[test]
fn overlay_dim_applies_to_ui_plane_in_sdr_399() {
    let f = frame((2, 2), Some((2, 2, AlphaMode::Opaque)), (2, 2), 0.0);
    let scene = Img::fill(2, 2, [0.2, 0.2, 0.2, 1.0]);
    let ui = Img::fill(2, 2, [1.0, 1.0, 1.0, 1.0]);
    let undimmed = reference(&f.push_with_overlay(0.0, 0.0), &scene, Some(&ui)).at(0, 0)[0];
    let dimmed = reference(&f.push_with_overlay(0.60, 0.0), &scene, Some(&ui)).at(0, 0)[0];
    assert!(close(undimmed, 1.0, 1e-5), "undimmed white UI: {undimmed}");
    assert!(
        close(dimmed, encode(0.40), 1e-5),
        "dimmed white UI must encode 0.40 linear, got {dimmed}"
    );
}

/// INVARIANT (#399): In HDR10 (`absolute_space()`), Quick Menu highlight roll-off (`overlay_max_y`)
/// and dimming (`overlay_dim`) apply after the title's UI plane is composited.
#[test]
fn overlay_dim_and_hdr_rolloff_apply_to_ui_plane_in_hdr_399() {
    let f = frame_hdr(Encoding::Pq, true, true);
    let scene = Img::fill(4, 4, [0.0, 0.0, 0.0, 1.0]);
    // Opaque white SDR UI joins absolute BT.2020 at paper white (~203 nits = 0.0203).
    let ui = Img::fill(4, 4, [1.0, 1.0, 1.0, 1.0]);
    let max_y = 100.0 / crate::hdr::PQ_MAX_NITS;
    let dim = 0.75;
    let out = reference(&f.push_with_overlay(dim, max_y), &scene, Some(&ui)).at(0, 0)[0];
    let expected_lin = max_y * (1.0 - dim);
    assert!(
        close(out, crate::hdr::pq::oetf(expected_lin), 1e-4),
        "HDR UI plane must roll off to {max_y} and dim by {dim}: expected {}, got {out}",
        crate::hdr::pq::oetf(expected_lin)
    );
}

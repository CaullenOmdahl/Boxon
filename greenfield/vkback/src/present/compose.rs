//! The present compositor's model (#216): what `shaders/present_scale.comp` is told per frame.
//!
//! Ownership: pure data and functions, used on the thread that calls `present::Window::show` (the
//! renderer) when it records a title frame (`Presenter::compose`), and by `live/present.rs` to turn
//! the bridge's `PresentX` plane parameters into [`PlaneDesc`]s. No GPU objects here: `scale.rs` owns
//! the pipeline and records the dispatch with the [`Push`] built here.
//!
//! The compositor works in linear light, in this order (INVARIANT (#216); the shader and the CPU
//! reference in `compose/tests.rs` are held to it):
//! 1. plane 0 (the scene) is decoded to linear and filtered into its destination rectangle
//!    (area / Catmull-Rom with [`PresentFilter::Scale`], bilinear with [`PresentFilter::Blit`]);
//! 2. RCAS sharpens the scene alone;
//! 3. plane 1 (the UI) is decoded to linear premultiplied alpha ([`AlphaMode`]), area filtered and
//!    composited `ui + scene * (1 - a)`;
//! 4. when the Quick Menu is open (`p.hdr.y > 0.0`), HDR highlight roll-off (`p.hdr.z`) and scene+UI
//!    dimming (`1.0 - p.hdr.y`) apply to the composited frame (#339, INVARIANT (#399));
//! 5. the result is encoded once, by the output [`Transfer`] (the single transfer-function site).
//!
//! HDR10 (#217): the working space depends on the scene. An SDR scene is linear BT.709 relative to
//! SDR white (1.0 = paper white = `hdr::SDR_REFERENCE_WHITE_NITS`, 203 nits), as before. A scene the title renders in HDR ([`Encoding::Pq`]:
//! ST.2084 BT.2020 10-bit; [`Encoding::ScRgb`]: linear BT.709 float, 1.0 = 80 nits) is decoded to
//! *absolute* linear BT.2020 with 1.0 = 10000 nits, and the SDR UI plane is converted into it at paper
//! white (`BT.709 -> BT.2020`, times paper white / 10000) before the composite. The output transfer
//! is [`Transfer::Pq`] on an HDR10 swapchain (an SDR scene goes BT.709 -> BT.2020 -> paper white ->
//! PQ there), and the sRGB curve on an SDR swapchain (an HDR scene is then converted back to BT.709
//! relative to paper white, highlights clipped with their hue kept, [`sdr_from_absolute`]). `pq_out` needs an `rgba16f`
//! intermediate (`present_scale_hdr`), as 8 bits are too few for PQ.
//!
//! INVARIANT (#217): with an SDR scene and an SDR swapchain the flags, push values and shader math
//! are exactly #216's (test `sdr_frames_are_unchanged_by_hdr10`).
//!
//! The flag bits ([`flags`]) are lockstep with the shader's `#define`s (test
//! `shader_flag_bits_match_rust`).

use crate::config_overlay::PresentFilter;
use ash::vk;

/// Push-constant flag bits (shader `F_*`, `*_SHIFT`).
pub mod flags {
    /// Decode the scene's fetched values from sRGB (a UNORM image holding sRGB-encoded values).
    pub const DECODE_SCENE: u32 = 0x1;
    /// The scene holds ST.2084 (PQ) BT.2020 code values: decode to absolute linear BT.2020 (#217).
    pub const SCENE_PQ: u32 = 0x2;
    /// Composite the UI plane.
    pub const COMPOSITE: u32 = 0x4;
    /// Decode the UI's fetched values from sRGB.
    pub const DECODE_UI: u32 = 0x8;
    /// Filter the scene with one bilinear tap (the `blit` present filter) instead of area / Catmull-Rom.
    pub const BILINEAR: u32 = 0x10;
    /// Two bits: the UI plane's [`super::AlphaMode`].
    pub const UI_ALPHA_SHIFT: u32 = 5;
    /// Two bits: the output [`super::Transfer`].
    pub const OUT_TRANSFER_SHIFT: u32 = 8;
    /// The scene is scRGB (linear BT.709 float, 1.0 = 80 nits): to absolute linear BT.2020 (#217).
    pub const SCENE_SCRGB: u32 = 0x400;
}

/// How a UI plane's alpha relates to its colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    /// Colour already multiplied by alpha (in the image's own encoding): the console UI plane's
    /// convention and the default.
    #[default]
    Premultiplied = 0,
    /// Colour not multiplied by alpha.
    Straight = 1,
    /// Alpha ignored: the plane covers what is under it.
    Opaque = 2,
}

/// The output transfer function: how linear light is written to the intermediate (and so the
/// UNORM swapchain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// Written as is: a float (linear) scene is passed through unencoded, as the blit always did;
    /// the UI plane is then composited as stored (not decoded), so it keeps its stored look.
    Linear = 0,
    /// The piecewise sRGB curve (SDR).
    Srgb = 1,
    /// SMPTE ST.2084 (PQ) in BT.2020: an HDR10 swapchain (#217).
    Pq = 2,
}

/// How an image's values hold light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// A UNORM (or other non-float) image holding sRGB-encoded values: decoded in the shader.
    SrgbValues,
    /// An `_SRGB` format: the view's sampler decodes.
    SrgbView,
    /// A float image: linear already.
    Linear,
    /// ST.2084 (PQ) BT.2020 code values: a 10-bit scene of a title told HDR10 (#217).
    Pq,
    /// scRGB: linear BT.709, 1.0 = 80 nits (a float scene of a title told HDR10, #217).
    ScRgb,
}

impl Encoding {
    /// Decoded into the absolute (BT.2020, 1.0 = 10000 nits) working space.
    pub fn absolute(self) -> bool {
        matches!(self, Encoding::Pq | Encoding::ScRgb)
    }
}

/// The encoding of an image of format `fmt`.
pub fn encoding(fmt: vk::Format) -> Encoding {
    use vk::Format as F;
    match fmt {
        F::R16_SFLOAT
        | F::R16G16_SFLOAT
        | F::R16G16B16A16_SFLOAT
        | F::R32_SFLOAT
        | F::R32G32_SFLOAT
        | F::R32G32B32A32_SFLOAT
        | F::B10G11R11_UFLOAT_PACK32 => Encoding::Linear,
        F::R8G8B8A8_SRGB | F::B8G8R8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 => Encoding::SrgbView,
        _ => Encoding::SrgbValues,
    }
}

/// The encoding of the scene image of format `fmt` given what the title was told (#217): a title
/// told HDR10 presents PQ in its 10-bit UNORM formats and scRGB in float ones (the console's HDR10 and
/// scRGB swap formats); anything else, and every frame of an SDR title, is [`encoding`]. This is the
/// default path: it does not depend on the hypothesised plane colour-space word (U28).
pub fn scene_encoding(fmt: vk::Format, title: crate::hdr::TitleHdr) -> Encoding {
    use vk::Format as F;
    match (title, encoding(fmt)) {
        (crate::hdr::TitleHdr::Hdr10, _)
            if matches!(
                fmt,
                F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32
            ) =>
        {
            Encoding::Pq
        }
        (crate::hdr::TitleHdr::Hdr10, Encoding::Linear) => Encoding::ScRgb,
        (_, e) => e,
    }
}

/// One plane's validated `PresentX` parameters (defaults: the whole image into the whole letterbox
/// rectangle, premultiplied, encoded as its format says).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlaneDesc {
    /// Source rectangle in texels (left, top, right, bottom).
    pub src_rect: Option<[i32; 4]>,
    /// Destination rectangle, normalized to the letterbox rectangle (left, top, right, bottom).
    pub dst_rect: Option<[f32; 4]>,
    pub alpha: AlphaMode,
    /// The plane's colour space says linear light (overrides the format's encoding).
    pub linear: bool,
    /// The plane's colour space says HDR10 (ST.2084 BT.2020; scene plane only, #217).
    pub hdr10: bool,
}

/// The scene's and the UI's parameters for one present.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Planes {
    pub scene: PlaneDesc,
    pub ui: PlaneDesc,
}

/// DXGI colour-space values (public `DXGI_COLOR_SPACE_TYPE`) the plane colour-space word is read as.
pub const COLOR_SPACE_SRGB: u32 = 0;
pub const COLOR_SPACE_LINEAR: u32 = 1;
pub const COLOR_SPACE_HDR10: u32 = 12;

impl PlaneDesc {
    /// Validates plane `index`'s decoded parameters for an image of `w` x `h`: what is implausible
    /// (out of the image, empty, not finite, an unknown colour space, HDR10 on the UI plane) is left
    /// at its default and named in the returned list. HDR10 on the scene plane is taken (#217;
    /// confirmed at the 72-byte `PresentX` plane stride, U28).
    ///
    /// The plane's alpha mode is read from the low two bits of its flags word (U28: 0/1
    /// premultiplied, 2 straight, 3 opaque); plane 0 (the scene, nothing under it) is opaque.
    pub fn from_present(
        p: &frame::present::PresentPlane,
        index: usize,
        w: u32,
        h: u32,
    ) -> (PlaneDesc, Vec<&'static str>) {
        let mut d = PlaneDesc::default();
        let mut rejected = Vec::new();
        if let Some(r) = p.src_rects.as_ref().and_then(|v| v.first()) {
            let ok = r.left >= 0
                && r.top >= 0
                && r.left < r.right
                && r.top < r.bottom
                && r.right as i64 <= i64::from(w)
                && r.bottom as i64 <= i64::from(h);
            if ok {
                d.src_rect = Some([r.left, r.top, r.right, r.bottom]);
            } else {
                rejected.push("source rectangle");
            }
        }
        if let Some(words) = p.dst_rects.as_ref().and_then(|v| v.first()) {
            let r = words.map(f32::from_bits);
            let ok = r.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                && r[0] < r[2]
                && r[1] < r[3];
            if ok {
                d.dst_rect = Some(r);
            } else {
                rejected.push("destination rectangle");
            }
        }
        match p.color_space {
            COLOR_SPACE_SRGB => {}
            COLOR_SPACE_LINEAR => d.linear = true,
            COLOR_SPACE_HDR10 if index == 0 => d.hdr10 = true,
            COLOR_SPACE_HDR10 => rejected.push("HDR10 colour space on the UI plane"),
            _ => rejected.push("colour space"),
        }
        d.alpha = if index == 0 {
            AlphaMode::Opaque
        } else {
            match p.flags & 3 {
                2 => AlphaMode::Straight,
                3 => AlphaMode::Opaque,
                _ => AlphaMode::Premultiplied,
            }
        };
        (d, rejected)
    }

    /// Whether the plane maps anything but the whole image onto the whole rectangle.
    pub fn has_rects(&self) -> bool {
        self.src_rect.is_some() || self.dst_rect.is_some()
    }

    fn encoding(&self, fmt_enc: Encoding) -> Encoding {
        if self.hdr10 {
            Encoding::Pq
        } else if self.linear && fmt_enc != Encoding::ScRgb {
            Encoding::Linear
        } else {
            fmt_enc
        }
    }

    /// (destination rectangle in output pixels, source rectangle in texels) for an image of
    /// `size` shown in an `out`-sized rectangle.
    pub fn rects(&self, size: (u32, u32), out: (u32, u32)) -> ([f32; 4], [f32; 4]) {
        let (ow, oh) = (out.0 as f32, out.1 as f32);
        let dst = self.dst_rect.map_or([0.0, 0.0, ow, oh], |r| {
            [r[0] * ow, r[1] * oh, r[2] * ow, r[3] * oh]
        });
        let src = self
            .src_rect
            .map_or([0.0, 0.0, size.0 as f32, size.1 as f32], |r| {
                r.map(|v| v as f32)
            });
        (dst, src)
    }
}

/// The shader's push constants (`present_scale.comp` `P`; 112 bytes, under the 128 every device has).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub src: [i32; 2],
    pub dst: [i32; 2],
    pub over: [i32; 2],
    pub flags: u32,
    pub sharpen: f32,
    pub scene_dst: [f32; 4],
    pub scene_src: [f32; 4],
    pub ui_dst: [f32; 4],
    pub ui_src: [f32; 4],
    /// #217: x = SDR reference white / 10000 (`hdr::SDR_REFERENCE_WHITE_NITS`; SDR white in the absolute working space and the PQ output);
    /// zero for an SDR frame (unused there).
    /// #339: y = `overlay_dim` (`0.0` = off, `0.60` = keep `0.40` game brightness in SDR, `0.75` = keep `0.25` in HDR);
    /// z = `overlay_max_y` (`0.0` = off, else `ui_nits / 10000.0` in absolute linear BT.2020 space).
    pub hdr: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<Push>() == 112);
const _: () = assert!(std::mem::offset_of!(Push, hdr) == 96);
const _: () = assert!(std::mem::offset_of!(Push, scene_dst) == 32);

/// A plane going into the compositor: its image size, how its values hold light, its parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneIn {
    pub w: u32,
    pub h: u32,
    pub enc: Encoding,
    pub desc: PlaneDesc,
}

/// One frame for the compositor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub scene: PlaneIn,
    pub ui: Option<PlaneIn>,
    /// The letterbox rectangle's size (the intermediate's).
    pub out: (u32, u32),
    pub filter: PresentFilter,
    pub sharpen: f32,
    /// The swapchain is HDR10 (ST.2084): encode PQ (#217).
    pub pq_out: bool,
}

impl Frame {
    fn scene_encoding(&self) -> Encoding {
        self.scene.desc.encoding(self.scene.enc)
    }

    /// Whether this frame works in the absolute HDR space or writes PQ (needs the `hdr` push values).
    pub fn hdr(&self) -> bool {
        self.pq_out || self.scene_encoding().absolute()
    }

    /// The output transfer: PQ on an HDR10 swapchain; else sRGB for a display-encoded (or HDR,
    /// converted back to SDR) scene, pass-through for a linear one.
    pub fn transfer(&self) -> Transfer {
        if self.pq_out {
            return Transfer::Pq;
        }
        match self.scene_encoding() {
            Encoding::Linear => Transfer::Linear,
            Encoding::SrgbValues | Encoding::SrgbView | Encoding::Pq | Encoding::ScRgb => {
                Transfer::Srgb
            }
        }
    }

    pub fn flags(&self) -> u32 {
        let mut f = (self.transfer() as u32) << flags::OUT_TRANSFER_SHIFT;
        match self.scene_encoding() {
            Encoding::SrgbValues => f |= flags::DECODE_SCENE,
            Encoding::Pq => f |= flags::SCENE_PQ,
            Encoding::ScRgb => f |= flags::SCENE_SCRGB,
            Encoding::SrgbView | Encoding::Linear => {}
        }
        if self.filter == PresentFilter::Blit {
            f |= flags::BILINEAR;
        }
        if let Some(ui) = self.ui {
            f |= flags::COMPOSITE | (ui.desc.alpha as u32) << flags::UI_ALPHA_SHIFT;
            // INVARIANT (#216): the UI is decoded only when the output is encoded again. A
            // pass-through (`Transfer::Linear`) scene is written as stored, so its UI is composited
            // as stored too (as before #216); decoding it without the encode darkened every UI
            // pixel (`compose::tests::a_pass_through_scene_composites_the_ui_unencoded`).
            if self.transfer() != Transfer::Linear && ui.desc.encoding(ui.enc) == Encoding::SrgbValues {
                f |= flags::DECODE_UI;
            }
        }
        f
    }

    pub fn push(&self) -> Push {
        self.push_with_overlay(0.0, 0.0)
    }

    /// Builds [`Push`] with optional external-overlay scene dimming (`overlay_dim` in `p.hdr.y`)
    /// and HDR highlight roll-off ceiling (`overlay_max_y` in `p.hdr.z`) (#339).
    ///
    /// INVARIANT (#217, #339): when `overlay_dim <= 0.0`, `p.hdr` is bit-identical to
    /// `[paper_white, 0.0, 0.0, 0.0]` (or `[0.0; 4]` for SDR), leaving normal frames unchanged.
    pub fn push_with_overlay(&self, overlay_dim: f32, overlay_max_y: f32) -> Push {
        let (scene_dst, scene_src) = self
            .scene
            .desc
            .rects((self.scene.w, self.scene.h), self.out);
        let (ui_dst, ui_src, over) = match self.ui {
            Some(ui) => {
                let (d, s) = ui.desc.rects((ui.w, ui.h), self.out);
                (d, s, [ui.w as i32, ui.h as i32])
            }
            None => ([0.0; 4], [0.0; 4], [0, 0]),
        };
        let paper_white = if self.hdr() {
            crate::hdr::SDR_REFERENCE_WHITE_NITS / crate::hdr::PQ_MAX_NITS
        } else {
            0.0
        };
        let dim = if overlay_dim.is_finite() && overlay_dim > 0.0 {
            overlay_dim.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let max_y = if dim > 0.0 && overlay_max_y.is_finite() && overlay_max_y > 0.0 {
            overlay_max_y
        } else {
            0.0
        };
        Push {
            src: [self.scene.w as i32, self.scene.h as i32],
            dst: [self.out.0 as i32, self.out.1 as i32],
            over,
            flags: self.flags(),
            sharpen: self.sharpen.clamp(0.0, 1.0),
            scene_dst,
            scene_src,
            ui_dst,
            ui_src,
            hdr: [paper_white, dim, max_y, 0.0],
        }
    }

    /// Whether the frame goes through the compute compositor (`fsr_on`: the upscaler hook allows a
    /// compute enlargement) rather than one `vkCmdBlitImage`. A UI plane, sharpening or plane
    /// rectangles always need it (the blit can do none of them), and so does HDR10 (#217: PQ output or
    /// an HDR scene, which only the shader converts); with the `scale` filter a shrink or an allowed
    /// enlargement does too, with `blit` the plain blit takes those.
    pub fn needs_compute(&self, fsr_on: bool) -> bool {
        self.needs_compute_with_overlay(fsr_on, 0.0)
    }

    /// Like [`Frame::needs_compute`], also requiring the compute compositor whenever external
    /// overlay dimming (`overlay_dim > 0.0`) is active (#339).
    pub fn needs_compute_with_overlay(&self, fsr_on: bool, overlay_dim: f32) -> bool {
        let (w, h, (bw, bh)) = (self.scene.w, self.scene.h, self.out);
        let shrink = bw < w || bh < h;
        let enlarge = bw > w || bh > h;
        (overlay_dim.is_finite() && overlay_dim > 0.0)
            || self.hdr()
            || self.ui.is_some()
            || self.sharpen > 0.0
            || self.scene.desc.has_rects()
            || (self.filter == PresentFilter::Scale && (shrink || (enlarge && fsr_on)))
    }

    /// Whether the plain-blit fallback (the compositor could not take the frame: source not
    /// sampleable, or `Scale::prepare` failed) may copy the title's image into the swapchain.
    ///
    /// INVARIANT (#217): never for an HDR frame. The blit copies values as they are, so SDR values
    /// in a PQ swapchain would read as up to 10000 nits, and PQ codes in an SDR one as a washed-out
    /// picture; such a frame is left black (the cleared image) instead.
    pub fn blit_may_copy_source(&self) -> bool {
        !self.hdr()
    }
}

/// An absolute linear BT.2020 colour (1.0 = 10000 nits) as linear BT.709 relative to SDR white
/// ([`crate::hdr::SDR_REFERENCE_WHITE_NITS`])
/// for an SDR swapchain (#217: a title told HDR10 whose swapchain came out SDR, and HDR10 shots):
/// negatives clipped, then a colour brighter than paper white scaled down to it with its hue kept,
/// so everything up to paper white is shown as an SDR display would and highlights clip. The
/// shader's `sdr_from_absolute` is this (CPU reference, `compose/tests.rs`).
pub fn sdr_from_absolute(rgb: [f32; 3]) -> [f32; 3] {
    let s = crate::hdr::PQ_MAX_NITS / crate::hdr::SDR_REFERENCE_WHITE_NITS;
    let r = crate::hdr::mul3(&crate::hdr::BT2020_TO_BT709, rgb).map(|v| (v * s).max(0.0));
    let m = r[0].max(r[1]).max(r[2]).max(1.0);
    r.map(|v| v / m)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod overlay_tests {
    use super::*;

    #[test]
    fn overlay_dim_and_hdr_rolloff_push_constants_preserve_invariants() {
        let sdr = Frame {
            scene: PlaneIn {
                w: 1920,
                h: 1080,
                enc: Encoding::SrgbValues,
                desc: PlaneDesc::default(),
            },
            ui: None,
            out: (1920, 1080),
            filter: PresentFilter::Scale,
            sharpen: 0.0,
            pq_out: false,
        };
        // INVARIANT (#217): overlay_dim == 0.0 keeps SDR push constants identically zero.
        assert_eq!(sdr.push_with_overlay(0.0, 0.025).hdr, [0.0; 4]);
        assert!(!sdr.needs_compute_with_overlay(false, 0.0));

        // Open overlay in SDR forces compute path and packs dim in hdr.y.
        assert!(sdr.needs_compute_with_overlay(false, 0.60));
        let p_sdr = sdr.push_with_overlay(0.60, 0.0203);
        assert_eq!(p_sdr.hdr[0], 0.0);
        assert!((p_sdr.hdr[1] - 0.60).abs() < 1e-6);
        assert!((p_sdr.hdr[2] - 0.0203).abs() < 1e-6);
        assert_eq!(p_sdr.hdr[3], 0.0);

        // HDR10 scene packs paper white in hdr.x, dim in hdr.y, and max_y in hdr.z.
        let hdr = Frame {
            scene: PlaneIn {
                w: 3840,
                h: 2160,
                enc: Encoding::Pq,
                desc: PlaneDesc::default(),
            },
            ui: None,
            out: (3840, 2160),
            filter: PresentFilter::Scale,
            sharpen: 0.0,
            pq_out: true,
        };
        let pw = crate::hdr::SDR_REFERENCE_WHITE_NITS / crate::hdr::PQ_MAX_NITS;
        assert_eq!(hdr.push_with_overlay(0.0, 0.025).hdr, [pw, 0.0, 0.0, 0.0]);
        let p_hdr = hdr.push_with_overlay(0.75, 0.025);
        assert_eq!(p_hdr.hdr[0], pw);
        assert!((p_hdr.hdr[1] - 0.75).abs() < 1e-6);
        assert!((p_hdr.hdr[2] - 0.025).abs() < 1e-6);
        assert_eq!(p_hdr.hdr[3], 0.0);
    }
}

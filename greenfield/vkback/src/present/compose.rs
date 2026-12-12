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
//! 4. the result is encoded once, by the output [`Transfer`] (the single transfer-function site:
//!    #217 adds HDR10/PQ there).
//!
//! The flag bits ([`flags`]) are lockstep with the shader's `#define`s (test
//! `shader_flag_bits_match_rust`).

use crate::config_overlay::PresentFilter;
use ash::vk;

/// Push-constant flag bits (shader `F_*`, `*_SHIFT`).
pub mod flags {
    /// Decode the scene's fetched values from sRGB (a UNORM image holding sRGB-encoded values).
    pub const DECODE_SCENE: u32 = 0x1;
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
    /// (out of the image, empty, not finite, an unknown colour space, HDR10 before #217) is left at
    /// its default and named in the returned list.
    ///
    /// The plane's alpha mode is read from the low two bits of its flags word (U-TBD(#216): 0/1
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
            COLOR_SPACE_HDR10 => rejected.push("HDR10 colour space (#217)"),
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
        if self.linear {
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

/// The shader's push constants (`present_scale.comp` `P`; 96 bytes, under the 128 every device has).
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
}
const _: () = assert!(std::mem::size_of::<Push>() == 96);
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
}

impl Frame {
    /// The output transfer: sRGB for a display-encoded scene, pass-through for a linear one.
    pub fn transfer(&self) -> Transfer {
        match self.scene.desc.encoding(self.scene.enc) {
            Encoding::Linear => Transfer::Linear,
            Encoding::SrgbValues | Encoding::SrgbView => Transfer::Srgb,
        }
    }

    pub fn flags(&self) -> u32 {
        let mut f = (self.transfer() as u32) << flags::OUT_TRANSFER_SHIFT;
        if self.scene.desc.encoding(self.scene.enc) == Encoding::SrgbValues {
            f |= flags::DECODE_SCENE;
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
        }
    }

    /// Whether the frame goes through the compute compositor (`fsr_on`: the upscaler hook allows a
    /// compute enlargement) rather than one `vkCmdBlitImage`. A UI plane, sharpening or plane
    /// rectangles always need it (the blit can do none of them); with the `scale` filter a shrink or
    /// an allowed enlargement does too, with `blit` the plain blit takes those.
    pub fn needs_compute(&self, fsr_on: bool) -> bool {
        let (w, h, (bw, bh)) = (self.scene.w, self.scene.h, self.out);
        let shrink = bw < w || bh < h;
        let enlarge = bw > w || bh > h;
        self.ui.is_some()
            || self.sharpen > 0.0
            || self.scene.desc.has_rects()
            || (self.filter == PresentFilter::Scale && (shrink || (enlarge && fsr_on)))
    }
}

#[cfg(test)]
mod tests;

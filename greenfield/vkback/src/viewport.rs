//! Every viewport and scissor the title set, as vkd3d-proton records them (command.c:8406-8466:
//! vkCmdSetViewportWithCount / vkCmdSetScissorWithCount with the RSSetViewports count, each scissor
//! clamped to its viewport and the render area, "out of spec in Vulkan" otherwise). vkback used
//! index 0 only, so geometry shaders and vertex outputs that pick SV_ViewportArrayIndex > 0 drew
//! through viewport 0.
//!
//! Deliberately different: with no viewport set, vkback keeps its full-target default viewport and
//! scissor where vkd3d-proton records a dummy that draws nothing (D3D12 rasterizes nothing then);
//! every list sets its own before drawing, and the default predates this port.

use ash::vk;
use frame::d3d::{Rect, Viewport};

/// D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE.
const MOST: usize = 16;

/// The Vulkan viewports (negative height: D3D clip space orientation) and clamped scissors for the
/// title's `vps` and `scs` over a render area of `ext`. Missing ones are the whole render area.
pub(crate) fn rects(vps: &[Viewport], scs: &[Rect], ext: vk::Extent2D) -> ([vk::Viewport; MOST], [vk::Rect2D; MOST], usize) {
    let n = vps.len().clamp(1, MOST);
    let full_vp = Viewport { x: 0.0, y: 0.0, w: ext.width as f32, h: ext.height as f32, min_depth: 0.0, max_depth: 1.0 };
    let full_sc = Rect { left: 0, top: 0, right: ext.width as i32, bottom: ext.height as i32 };
    let mut out_vp = [vk::Viewport::default(); MOST];
    let mut out_sc = [vk::Rect2D::default(); MOST];
    for i in 0..n {
        let vp = vps.get(i).copied().unwrap_or(full_vp);
        let sc = scs.get(i).copied().unwrap_or(full_sc);
        out_vp[i] = vk::Viewport { x: vp.x, y: vp.y + vp.h, width: vp.w, height: -vp.h, min_depth: vp.min_depth, max_depth: vp.max_depth };
        // command.c:8429-8448, in D3D terms (y down, the height as the title gave it).
        let tl_x = sc.left.max(vp.x.max(0.0) as i32);
        let tl_y = sc.top.max(vp.y.min(vp.y + vp.h).max(0.0) as i32);
        let br_x = (ext.width as i32).min((vp.x + vp.w).max(0.0) as i32).max(tl_x);
        let br_y = (ext.height as i32).min(vp.y.max(vp.y + vp.h).max(0.0) as i32).max(tl_y);
        let (sw, sh) = ((sc.right - sc.left).max(0) as u32, (sc.bottom - sc.top).max(0) as u32);
        out_sc[i] = vk::Rect2D { offset: vk::Offset2D { x: tl_x, y: tl_y }, extent: vk::Extent2D { width: sw.min((br_x - tl_x) as u32), height: sh.min((br_y - tl_y) as u32) } };
    }
    (out_vp, out_sc, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXT: vk::Extent2D = vk::Extent2D { width: 1920, height: 1080 };

    #[test]
    fn every_viewport_is_kept_and_flipped() {
        let a = Viewport { x: 0.0, y: 0.0, w: 960.0, h: 540.0, min_depth: 0.0, max_depth: 1.0 };
        let b = Viewport { x: 960.0, y: 540.0, w: 960.0, h: 540.0, min_depth: 0.0, max_depth: 1.0 };
        let (v, s, n) = rects(&[a, b], &[], EXT);
        let (v, s) = (&v[..n], &s[..n]);
        assert_eq!(v.len(), 2);
        assert_eq!((v[1].x, v[1].y, v[1].height), (960.0, 1080.0, -540.0));
        // No scissors given: each is the render area, clamped to its viewport.
        assert_eq!(s[1], vk::Rect2D { offset: vk::Offset2D { x: 960, y: 540 }, extent: vk::Extent2D { width: 960, height: 540 } });
    }

    #[test]
    fn scissors_are_clamped_to_the_render_area() {
        let a = Viewport { x: -100.0, y: 0.0, w: 4000.0, h: 2000.0, min_depth: 0.0, max_depth: 1.0 };
        let (_, s, n) = rects(&[a], &[Rect { left: -50, top: -50, right: 5000, bottom: 5000 }], EXT);
        assert_eq!(s[..n][0], vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: EXT });
    }

    #[test]
    fn no_viewport_draws_over_the_whole_target() {
        let (v, s, n) = rects(&[], &[], EXT);
        let (v, s) = (&v[..n], &s[..n]);
        assert_eq!((v.len(), v[0].width, v[0].height), (1, 1920.0, -1080.0));
        assert_eq!(s[0].extent, EXT);
    }
}

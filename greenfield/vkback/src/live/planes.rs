//! The `PresentX` planes of one live present (#216): which resources are the scene and the UI
//! plane, and their validated parameters (`present::compose::PlaneDesc`).
//!
//! Runs on `vkback-live` inside `Live::present`. Dataflow: boxon-gpu-vk `present_planes` records
//! every plane's parameters -> frame `present::parse` -> here -> `Source::Title { planes }` ->
//! `present::compose` -> `shaders/present_scale.comp`.
//!
//! The field offsets the bridge reads past the first 24 bytes of a plane are a hypothesis
//! (U-TBD(#216), docs/wiki/unknowns.md). So the decoded parameters are applied only with
//! `VKB_PRESENT_PLANE_PARAMS=1` (the live run that confirms them), and validated even then
//! (`PlaneDesc::from_present`); without it the planes are chosen as before (plane 0's resources,
//! then the textures handed to the display) with default parameters. Either way [`PlaneProbe`]
//! writes what was decoded to vk.log whenever it changes (a few lines a run): the read-only
//! evidence that settles the hypothesis.

use crate::present::compose::{PlaneDesc, Planes};
use frame::present::PresentPlanes;

/// Whether decoded plane parameters are applied (`VKB_PRESENT_PLANE_PARAMS=1`; read once).
pub(super) fn apply_params() -> bool {
    crate::envc!("VKB_PRESENT_PLANE_PARAMS").is_ok_and(|v| v.trim() == "1")
}

/// The scene resource and the UI plane's, if any.
///
/// `resources` are plane 0's (the Present record's), `hinted` the textures handed to the display
/// since the last present (in order), `hint` the last of them. With `use_params`, the decoded
/// plane 1's first resource is the UI plane when it names one.
pub(super) fn choose(
    resources: &[u64],
    hinted: &[u64],
    hint: Option<u64>,
    decoded: Option<&PresentPlanes>,
    use_params: bool,
) -> Option<(u64, Option<u64>)> {
    let scene = resources
        .first()
        .copied()
        .or_else(|| hinted.first().copied())
        .or(hint)?;
    let from_params = use_params
        .then(|| {
            decoded
                .and_then(|d| d.planes.get(1))
                .and_then(|p| p.resources.first().copied())
        })
        .flatten()
        .filter(|&r| r != 0 && r != scene);
    let ui = from_params
        .or_else(|| resources.get(1).copied().filter(|&r| r != scene))
        .or_else(|| hinted.iter().copied().rfind(|&r| r != scene));
    Some((scene, ui))
}

/// The two planes' parameters (`scene`: its image size; `ui`: the UI image shown and its size) and
/// what validation refused.
///
/// INVARIANT (#216): plane 1's parameters describe the resource plane 1 names; when the UI image
/// shown is another one (the decoded resource was not a known image and the old choice was taken),
/// they are refused and the UI keeps the defaults
/// (`tests::ui_parameters_apply_only_to_the_plane_they_name`).
pub(super) fn descs(
    decoded: Option<&PresentPlanes>,
    scene: (u32, u32),
    ui: Option<(u64, u32, u32)>,
    use_params: bool,
) -> (Planes, Vec<&'static str>) {
    let mut planes = Planes::default();
    let mut refused = Vec::new();
    let Some(d) = decoded.filter(|_| use_params) else {
        return (planes, refused);
    };
    if let Some(p) = d.planes.first() {
        let (desc, r) = PlaneDesc::from_present(p, 0, scene.0, scene.1);
        planes.scene = desc;
        refused.extend(r);
    }
    if let (Some(p), Some((id, w, h))) = (d.planes.get(1), ui) {
        if p.resources.first() == Some(&id) {
            let (desc, r) = PlaneDesc::from_present(p, 1, w, h);
            planes.ui = desc;
            refused.extend(r);
        } else {
            refused.push("UI plane parameters (plane 1 names another resource than the UI shown)");
        }
    }
    (planes, refused)
}

/// Writes the decoded plane parameters to the log when they change, at most [`PlaneProbe::LINES`]
/// times a run.
#[derive(Default)]
pub(super) struct PlaneProbe {
    last: Option<String>,
    lines: u32,
}

impl PlaneProbe {
    pub(super) const LINES: u32 = 8;

    /// The line to log for this present's planes, if they changed (and the budget is not spent).
    pub(super) fn note(
        &mut self,
        decoded: Option<&PresentPlanes>,
        applied: bool,
        refused: &[&str],
    ) -> Option<String> {
        let d = decoded?;
        // The frame token changes every present: it is shown, not compared.
        let mut sig = format!("stride {} planes {}", d.stride, d.planes.len());
        for (i, p) in d.planes.iter().enumerate() {
            let dst = p
                .dst_rects
                .as_ref()
                .and_then(|v| v.first())
                .map(|w| (w.map(f32::from_bits), *w));
            sig += &format!(
                "; plane {i}: resources {:x?} colour space {} flags {:#x} src {:?} dst {:?}",
                p.resources,
                p.color_space,
                p.flags,
                p.src_rects
                    .as_ref()
                    .and_then(|v| v.first())
                    .map(|r| [r.left, r.top, r.right, r.bottom]),
                dst
            );
        }
        if self.last.as_deref() == Some(sig.as_str()) || self.lines >= Self::LINES {
            return None;
        }
        self.lines += 1;
        let line = format!(
            "vkback live: PresentX plane parameters (layout U-TBD(#216)): tokens {:x?} {sig}; {}{}",
            d.planes.iter().map(|p| p.token).collect::<Vec<_>>(),
            if applied {
                "applied (VKB_PRESENT_PLANE_PARAMS=1)"
            } else {
                "not applied (VKB_PRESENT_PLANE_PARAMS unset)"
            },
            if refused.is_empty() {
                String::new()
            } else {
                format!("; refused: {}", refused.join(", "))
            }
        );
        self.last = Some(sig);
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::present::compose::AlphaMode;
    use frame::d3d::Rect;
    use frame::present::PresentPlane;

    fn two_planes() -> PresentPlanes {
        PresentPlanes {
            stride: 48,
            planes: vec![
                PresentPlane {
                    token: 1,
                    resources: vec![0xA],
                    color_space: 0,
                    flags: 0,
                    src_rects: Some(vec![Rect {
                        left: 0,
                        top: 0,
                        right: 1920,
                        bottom: 1080,
                    }]),
                    dst_rects: None,
                },
                PresentPlane {
                    token: 1,
                    resources: vec![0xB],
                    color_space: 0,
                    flags: 2,
                    src_rects: None,
                    dst_rects: Some(vec![[0.0f32, 0.0, 1.0, 1.0].map(f32::to_bits)]),
                },
            ],
        }
    }

    #[test]
    fn ui_plane_comes_from_params_only_when_applied() {
        let d = two_planes();
        // Without the switch: plane 0's resources, then the hinted textures (the old choice).
        assert_eq!(
            choose(&[0xA], &[0xA, 0xC], Some(0xC), Some(&d), false),
            Some((0xA, Some(0xC)))
        );
        // With it: the decoded plane 1.
        assert_eq!(
            choose(&[0xA], &[0xA, 0xC], Some(0xC), Some(&d), true),
            Some((0xA, Some(0xB)))
        );
        // No decoded planes: unchanged.
        assert_eq!(choose(&[0xA], &[], None, None, true), Some((0xA, None)));
        assert_eq!(choose(&[], &[], None, None, true), None);
    }

    #[test]
    fn plane_parameters_map_only_when_applied_and_valid() {
        let d = two_planes();
        let (off, r) = descs(Some(&d), (1920, 1080), Some((0xB, 3840, 2160)), false);
        assert_eq!((off, r.len()), (Planes::default(), 0));
        let (on, r) = descs(Some(&d), (1920, 1080), Some((0xB, 3840, 2160)), true);
        assert!(r.is_empty());
        assert_eq!(on.scene.src_rect, Some([0, 0, 1920, 1080]));
        assert_eq!(
            on.ui.alpha,
            AlphaMode::Straight,
            "flags low bits 2 = straight alpha"
        );
        assert_eq!(on.ui.dst_rect, Some([0.0, 0.0, 1.0, 1.0]));
        // A scene source rectangle past the image is refused and left at the default.
        let (on, r) = descs(Some(&d), (1280, 720), Some((0xB, 3840, 2160)), true);
        assert_eq!((on.scene.src_rect, r), (None, vec!["source rectangle"]));
    }

    #[test]
    fn ui_parameters_apply_only_to_the_plane_they_name() {
        let d = two_planes();
        // The UI shown is the hinted 0xC (plane 1's 0xB was not a known image): plane 1's
        // straight alpha and rectangle are not applied to it.
        let (on, r) = descs(Some(&d), (1920, 1080), Some((0xC, 3840, 2160)), true);
        assert_eq!(on.ui, PlaneDesc::default());
        assert_eq!(on.scene.src_rect, Some([0, 0, 1920, 1080]), "the scene's still apply");
        assert_eq!(r.len(), 1);
        assert!(r[0].starts_with("UI plane parameters"));
    }

    #[test]
    fn probe_logs_on_change_within_budget() {
        let mut p = PlaneProbe::default();
        let d = two_planes();
        let first = p.note(Some(&d), false, &[]).expect("first line");
        assert!(first.contains("plane 1: resources [b]") && first.contains("not applied"));
        assert!(p.note(Some(&d), false, &[]).is_none(), "unchanged: no line");
        let mut next = d.clone();
        next.planes[0].token = 2;
        assert!(
            p.note(Some(&next), false, &[]).is_none(),
            "a new frame token alone: no line"
        );
        assert!(p.note(None, false, &[]).is_none());
        let mut d2 = d.clone();
        for i in 0..20u32 {
            d2.planes[1].flags = i + 3;
            let _ = p.note(Some(&d2), true, &["colour space"]);
        }
        assert_eq!(p.lines, PlaneProbe::LINES, "bounded");
    }
}

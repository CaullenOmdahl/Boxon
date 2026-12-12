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

/// `bytes` as hex in 8-byte groups, in memory order (`0102030405060708 090a...`): the raw plane
/// records exactly as the title stored them, so a reader sees tokens, counts and pointers at their
/// offsets whatever stride the bridge assumed.
fn hex_groups(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2 + bytes.len() / 8);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && i % 8 == 0 {
            out.push(' ');
        }
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Whether `raw` holds a plausible plane record at `at`: a resource count of `1..=16` at `+8` and a
/// user-space, 8-aligned, non-null resource array pointer at `+16` (the 24 bytes the present path
/// has always read). `None` when `raw` ends before the record does.
fn plausible_record(raw: &[u8], at: usize) -> Option<bool> {
    let rec = raw.get(at..at + 24)?;
    let count = u32::from_le_bytes(rec[8..12].try_into().unwrap());
    let ptr = u64::from_le_bytes(rec[16..24].try_into().unwrap());
    Some((1..=16).contains(&count) && ptr % 8 == 0 && (0x1_0000..1 << 47).contains(&ptr))
}

/// What the raw bytes say about the plane-record stride: for each candidate, whether record 0 and
/// record 1 (at `+stride`) both look like plane records (`plausible_record`). The stride that is
/// `yes` while its neighbours are `no` is the layout; `n/a` means the dump ended before it (a
/// one-plane present proves nothing about the stride). U-TBD(#216).
pub(super) fn stride_check(raw: &[u8], planes: usize) -> String {
    const CANDIDATES: [usize; 6] = [24, 32, 40, 48, 56, 64];
    // One plane proves nothing: a 48-byte dump is one record at stride 48 or two at stride 24.
    let first = plausible_record(raw, 0).filter(|_| planes >= 2);
    CANDIDATES
        .iter()
        .map(|&s| {
            let verdict = match (first, plausible_record(raw, s)) {
                (Some(true), Some(true)) => "yes",
                (Some(_), Some(_)) => "no",
                _ => "n/a",
            };
            format!("{s}:{verdict}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A cheap signature of what is decoded (FNV-1a over every field but the per-frame token and the
/// raw bytes), so an unchanged present costs no allocation.
fn signature(d: &PresentPlanes) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |w: u64| {
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3);
    };
    mix(u64::from(d.stride));
    mix(d.planes.len() as u64);
    for p in &d.planes {
        mix(u64::from(p.color_space) << 32 | u64::from(p.flags));
        p.resources.iter().for_each(|&r| mix(r));
        mix(u64::MAX - p.resources.len() as u64);
        for r in p.src_rects.iter().flatten() {
            mix(u64::from(r.left as u32) << 32 | u64::from(r.top as u32));
            mix(u64::from(r.right as u32) << 32 | u64::from(r.bottom as u32));
        }
        mix(p.src_rects.is_some() as u64);
        for w in p.dst_rects.iter().flatten() {
            mix(u64::from(w[0]) << 32 | u64::from(w[1]));
            mix(u64::from(w[2]) << 32 | u64::from(w[3]));
        }
        mix(p.dst_rects.is_some() as u64);
    }
    h
}

/// Writes the decoded plane parameters to the log when they change, at most [`PlaneProbe::LINES`]
/// times a run (the line, once the budget is spent or when nothing changed, costs a hash and no
/// allocation).
///
/// The line carries the title's raw plane records as hex next to the decoded fields and a stride
/// check over the raw bytes, so one 2-plane run confirms or refutes the stride and offsets
/// (`docs/wiki/unknowns.md`, U-TBD(#216)).
#[derive(Default)]
pub(super) struct PlaneProbe {
    last: Option<u64>,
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
        if self.lines >= Self::LINES {
            return None;
        }
        // The frame token changes every present: it is shown, not compared.
        let sig = signature(d);
        if self.last == Some(sig) {
            return None;
        }
        self.lines += 1;
        self.last = Some(sig);
        let mut fields = String::new();
        for (i, p) in d.planes.iter().enumerate() {
            let dst = p
                .dst_rects
                .as_ref()
                .and_then(|v| v.first())
                .map(|w| (w.map(f32::from_bits), *w));
            fields += &format!(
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
        Some(format!(
            "vkback live: PresentX plane parameters (layout U-TBD(#216)): tokens {:x?} stride {} planes {}{fields}; raw {} bytes [{}]; stride check {}; {}{}",
            d.planes.iter().map(|p| p.token).collect::<Vec<_>>(),
            d.stride,
            d.planes.len(),
            d.raw.len(),
            hex_groups(&d.raw),
            stride_check(&d.raw, d.planes.len()),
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
        ))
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
            raw: Vec::new(),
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
        assert_eq!(
            on.scene.src_rect,
            Some([0, 0, 1920, 1080]),
            "the scene's still apply"
        );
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

    /// One plane record as the hypothesis lays it out: token, count, resources pointer, then `pad`.
    fn record(token: u64, count: u32, ptr: u64, tail: &[u8]) -> Vec<u8> {
        let mut r = token.to_le_bytes().to_vec();
        r.extend_from_slice(&count.to_le_bytes());
        r.extend_from_slice(&[0; 4]);
        r.extend_from_slice(&ptr.to_le_bytes());
        r.extend_from_slice(tail);
        r
    }

    #[test]
    fn hex_is_memory_order_in_eight_byte_groups() {
        assert_eq!(hex_groups(&[]), "");
        assert_eq!(hex_groups(&[0xab]), "ab");
        let b: Vec<u8> = (0..10u8).collect();
        assert_eq!(hex_groups(&b), "0001020304050607 0809");
        assert_eq!(
            hex_groups(&0x1122_3344_5566_7788u64.to_le_bytes()),
            "8877665544332211"
        );
    }

    #[test]
    fn stride_check_picks_the_stride_the_second_record_sits_at() {
        // Two records at stride 48 (24 bytes of fields past the header each).
        let mut raw = record(9, 1, 0x7ff0_0000_1000, &[0; 24]);
        raw.extend(record(9, 1, 0x7ff0_0000_2000, &[0; 24]));
        assert_eq!(
            stride_check(&raw, 2),
            "24:no 32:no 40:no 48:yes 56:no 64:no",
            "only 48 puts a plausible record 1 in the dump (56 and 64 land inside record 1)"
        );
        // The same records at stride 24 (header only).
        let mut raw = record(9, 1, 0x7ff0_0000_1000, &[]);
        raw.extend(record(9, 2, 0x7ff0_0000_2000, &[]));
        raw.extend_from_slice(&[0; 48]);
        let c = stride_check(&raw, 2);
        assert!(c.starts_with("24:yes 32:no 40:no 48:no"), "{c}");
    }

    #[test]
    fn stride_check_is_not_applicable_to_one_plane_and_rejects_garbage() {
        let one = record(1, 1, 0x1000_0000, &[0; 24]);
        assert_eq!(
            stride_check(&one, 1),
            "24:n/a 32:n/a 40:n/a 48:n/a 56:n/a 64:n/a"
        );
        assert_eq!(
            stride_check(&[], 2),
            "24:n/a 32:n/a 40:n/a 48:n/a 56:n/a 64:n/a"
        );
        // Record 0 itself implausible (count 0, null pointer): everything `no`.
        let bad = vec![0u8; 96];
        assert!(
            stride_check(&bad, 2)
                .split(' ')
                .all(|v| v.ends_with(":no") || v.ends_with(":n/a"))
        );
        assert!(!stride_check(&bad, 2).contains("yes"));
        // An odd (unaligned) or kernel-range pointer is not a plausible resources array.
        assert_eq!(plausible_record(&record(1, 1, 0x1001, &[]), 0), Some(false));
        assert_eq!(
            plausible_record(&record(1, 1, 1 << 48, &[]), 0),
            Some(false)
        );
        assert_eq!(
            plausible_record(&record(1, 17, 0x1000_0000, &[]), 0),
            Some(false)
        );
    }

    #[test]
    fn the_logged_line_carries_raw_hex_and_the_stride_check() {
        let mut d = two_planes();
        let mut raw = record(0xAB, 1, 0x7ff0_0000_1000, &[0; 24]);
        raw.extend(record(0xAB, 1, 0x7ff0_0000_2000, &[0; 24]));
        d.raw = raw.clone();
        let line = PlaneProbe::default().note(Some(&d), false, &[]).unwrap();
        assert!(
            line.contains(&format!("raw 96 bytes [{}]", hex_groups(&raw))),
            "{line}"
        );
        assert!(
            line.contains("stride check 24:no 32:no 40:no 48:yes"),
            "{line}"
        );
        assert!(
            line.contains("stride 48 planes 2; plane 0: resources [a]"),
            "{line}"
        );
        // A recording from before the dump decodes with no raw bytes: the line says so.
        d.raw.clear();
        let line = PlaneProbe::default().note(Some(&d), false, &[]).unwrap();
        assert!(
            line.contains("raw 0 bytes []") && line.contains("24:n/a"),
            "{line}"
        );
    }

    #[test]
    fn signature_ignores_the_token_and_raw_but_not_the_fields() {
        let d = two_planes();
        let mut e = d.clone();
        e.planes[0].token = 99;
        e.raw = vec![1, 2, 3];
        assert_eq!(signature(&d), signature(&e));
        e.planes[1].flags = 3;
        assert_ne!(signature(&d), signature(&e));
        let mut f = d.clone();
        f.planes[1].dst_rects = None;
        assert_ne!(signature(&d), signature(&f));
    }
}

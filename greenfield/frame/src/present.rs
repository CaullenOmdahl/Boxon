//! PresentX plane parameters as the bridge records them (#216).
//!
//! Ownership and dataflow: boxon-gpu-vk `queue::present` (the PE side, on the title's presenting
//! thread) reads each `PresentX` plane's parameters with fault-safe copies and appends them to the
//! `Present` call record as one blob in the layout below; [`crate::decode::decode_call`] parses it
//! into [`PresentPlane`]s; vkback `live/present.rs` validates and applies them
//! (`present::compose::PlaneDesc`). Pure data, no threads.
//!
//! Wire layout (ours, little-endian, version [`WIRE_VERSION`]); `queue::plane_wire` in
//! boxon-gpu-vk writes exactly this (lockstep: both crates test the same byte fixture):
//!
//! ```text
//! u32 version, u32 struct stride the bridge read the planes with
//! version 2 only: u32 raw length r (<= RAW_MAX), r raw bytes: the title's plane records as read from
//! the start of the plane array (the layout probe, U-TBD(#216)), then the planes:
//! per plane:
//!   u64 token, u32 resource count n, u32 colour space, u32 flags, u32 present bits
//!   n x u64 resource objects
//!   if present bit 0: n x [i32; 4] source rectangles (left, top, right, bottom; texels)
//!   if present bit 1: n x [u32; 4] destination placement words (raw; vkback reads them as f32)
//! ```
//!
//! Older recordings have no blob: their `Present` decodes with no plane parameters.
//!
//! The offsets the bridge reads these fields at in the title's structure are a hypothesis
//! (U-TBD(#216), docs/wiki/unknowns.md): vkback only applies them when `VKB_PRESENT_PLANE_PARAMS=1`
//! and they validate, and logs what it decoded either way.

use crate::d3d::Rect;
use crate::rd::Rd;

/// The blob's version word (2: adds the raw plane-record dump; version 1 blobs still parse, without it).
pub const WIRE_VERSION: u32 = 2;
/// The first version, without the raw dump.
const WIRE_VERSION_1: u32 = 1;
/// At most this many raw bytes of the title's plane records are carried (`4 x 48`).
pub const RAW_MAX: u32 = 192;
/// Present bit: the plane carries source rectangles.
pub const HAS_SRC_RECTS: u32 = 1;
/// Present bit: the plane carries destination placement rectangles.
pub const HAS_DST_RECTS: u32 = 2;
/// At most this many resources per plane are recorded (and decoded).
pub const MAX_PLANE_RESOURCES: u32 = 16;

/// One `PresentX` plane's parameters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresentPlane {
    pub token: u64,
    pub resources: Vec<u64>,
    /// The plane's colour-space word, raw.
    pub color_space: u32,
    /// The plane's flags word, raw.
    pub flags: u32,
    /// Source rectangles, one per resource, in texels.
    pub src_rects: Option<Vec<Rect>>,
    /// Destination placement, one per resource, as raw words (read as `f32` by vkback).
    pub dst_rects: Option<Vec<[u32; 4]>>,
}

/// The decoded blob: the stride the bridge used and the planes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresentPlanes {
    pub stride: u32,
    /// The title's plane records as read from the start of the plane array (at most [`RAW_MAX`]
    /// bytes; empty for version 1 blobs): the evidence for the stride and field layout (U-TBD(#216)).
    pub raw: Vec<u8>,
    pub planes: Vec<PresentPlane>,
}

/// Parses a plane blob; `None` for an unknown version or a truncated blob.
// INVARIANT (#216): boxon-gpu-vk `present_planes::plane_wire` writes this layout; both crates test the
// same bytes (`wire_bytes_are_the_documented_layout`).
pub fn parse(blob: &[u8]) -> Option<PresentPlanes> {
    let mut a = Rd::new(blob);
    let version = a.u32();
    if version != WIRE_VERSION && version != WIRE_VERSION_1 {
        return None;
    }
    let stride = a.u32();
    let mut raw = Vec::new();
    if version == WIRE_VERSION {
        let len = a.u32();
        if len > RAW_MAX || a.over {
            return None;
        }
        raw = (0..len).map(|_| a.u8()).collect();
        if a.over {
            return None;
        }
    }
    let mut planes = Vec::new();
    while a.rest() > 0 {
        let token = a.u64();
        let n = a.u32();
        let color_space = a.u32();
        let flags = a.u32();
        let has = a.u32();
        if a.over || n > MAX_PLANE_RESOURCES {
            return None;
        }
        let resources = (0..n).map(|_| a.u64()).collect();
        let src_rects = (has & HAS_SRC_RECTS != 0).then(|| {
            (0..n)
                .map(|_| Rect {
                    left: a.i32(),
                    top: a.i32(),
                    right: a.i32(),
                    bottom: a.i32(),
                })
                .collect()
        });
        let dst_rects = (has & HAS_DST_RECTS != 0).then(|| {
            (0..n)
                .map(|_| [a.u32(), a.u32(), a.u32(), a.u32()])
                .collect()
        });
        if a.over {
            return None;
        }
        planes.push(PresentPlane {
            token,
            resources,
            color_space,
            flags,
            src_rects,
            dst_rects,
        });
    }
    Some(PresentPlanes {
        stride,
        raw,
        planes,
    })
}

/// Writes `planes` in the wire layout (the bridge's writer does the same; used by tests and tools).
pub fn encode(stride: u32, raw: &[u8], planes: &[PresentPlane]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&stride.to_le_bytes());
    let raw = &raw[..raw.len().min(RAW_MAX as usize)];
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(raw);
    for p in planes {
        let n = p.resources.len().min(MAX_PLANE_RESOURCES as usize);
        let src = p.src_rects.as_ref().filter(|r| r.len() >= n);
        let dst = p.dst_rects.as_ref().filter(|r| r.len() >= n);
        let has = if src.is_some() { HAS_SRC_RECTS } else { 0 }
            | if dst.is_some() { HAS_DST_RECTS } else { 0 };
        out.extend_from_slice(&p.token.to_le_bytes());
        for w in [n as u32, p.color_space, p.flags, has] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for r in &p.resources[..n] {
            out.extend_from_slice(&r.to_le_bytes());
        }
        for r in src.into_iter().flat_map(|v| &v[..n]) {
            for w in [r.left, r.top, r.right, r.bottom] {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for r in dst.into_iter().flat_map(|v| &v[..n]) {
            for w in r {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture boxon-gpu-vk's `queue::plane_wire` test writes byte for byte (lockstep).
    pub(crate) fn fixture() -> (u32, Vec<PresentPlane>) {
        let scene = PresentPlane {
            token: 0x11,
            resources: vec![0xA000],
            color_space: 0,
            flags: 0,
            src_rects: Some(vec![Rect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1080,
            }]),
            dst_rects: Some(vec![[
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                1.0f32.to_bits(),
            ]]),
        };
        let ui = PresentPlane {
            token: 0x11,
            resources: vec![0xB000],
            color_space: 0,
            flags: 2,
            src_rects: None,
            dst_rects: None,
        };
        (48, vec![scene, ui])
    }

    #[test]
    fn plane_rects_and_modes_round_trip() {
        let (stride, planes) = fixture();
        let blob = encode(stride, &[], &planes);
        let back = parse(&blob).expect("decodes");
        assert_eq!(back.stride, 48);
        assert_eq!(back.planes, planes);
        assert_eq!(back.planes[1].flags, 2, "the alpha-mode word survives");
        assert_eq!(
            f32::from_bits(back.planes[0].dst_rects.as_ref().unwrap()[0][2]),
            1.0
        );
    }

    #[test]
    fn truncated_or_unknown_blobs_are_refused() {
        let (stride, planes) = fixture();
        let blob = encode(stride, &[], &planes);
        assert!(parse(&blob[..blob.len() - 1]).is_none());
        let mut v3 = blob.clone();
        v3[0] = 3;
        assert!(parse(&v3).is_none());
        let mut many = encode(
            stride,
            &[],
            &[PresentPlane {
                resources: vec![1],
                ..Default::default()
            }],
        );
        many[20..24].copy_from_slice(&(MAX_PLANE_RESOURCES + 1).to_le_bytes());
        assert!(
            parse(&many).is_none(),
            "an absurd resource count is refused"
        );
    }

    /// The byte layout itself (the bridge's writer is tested against these same bytes).
    #[test]
    fn wire_bytes_are_the_documented_layout() {
        let p = PresentPlane {
            token: 7,
            resources: vec![0x1234],
            color_space: 12,
            flags: 1,
            src_rects: Some(vec![Rect {
                left: 1,
                top: 2,
                right: 3,
                bottom: 4,
            }]),
            dst_rects: None,
        };
        let b = encode(48, &[], &[p]);
        let mut want = Vec::new();
        for w in [2u32, 48, 0] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        want.extend_from_slice(&7u64.to_le_bytes());
        for w in [1u32, 12, 1, HAS_SRC_RECTS] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        want.extend_from_slice(&0x1234u64.to_le_bytes());
        for w in [1i32, 2, 3, 4] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(b, want);
    }

    /// Version 2 carries the title's raw plane records (the layout probe, U-TBD(#216)); version 1
    /// blobs (no raw section) still parse, and an oversized or truncated raw section is refused.
    #[test]
    fn raw_plane_records_round_trip_and_version_1_still_parses() {
        let (stride, planes) = fixture();
        let raw: Vec<u8> = (0..96u8).collect();
        let back = parse(&encode(stride, &raw, &planes)).expect("decodes");
        assert_eq!(
            (back.raw.as_slice(), &back.planes),
            (raw.as_slice(), &planes)
        );
        // Version 1: the same planes without the length word and the raw bytes.
        let v2 = encode(stride, &[], &planes);
        let mut v1 = v2[..8].to_vec();
        v1[0] = 1;
        v1.extend_from_slice(&v2[12..]);
        let old = parse(&v1).expect("a version 1 blob parses");
        assert_eq!((old.raw.len(), &old.planes), (0, &planes));
        // Longer than RAW_MAX is clamped by the writer and refused by the reader.
        let long = vec![7u8; RAW_MAX as usize + 40];
        assert_eq!(
            parse(&encode(stride, &long, &[])).unwrap().raw.len(),
            RAW_MAX as usize
        );
        let mut bad = encode(stride, &[], &[]);
        bad[8..12].copy_from_slice(&(RAW_MAX + 1).to_le_bytes());
        bad.extend(std::iter::repeat_n(0u8, RAW_MAX as usize + 1));
        assert!(parse(&bad).is_none());
        // A raw length past the end of the blob is refused.
        let mut cut = encode(stride, &raw, &[]);
        cut.truncate(cut.len() - 1);
        assert!(parse(&cut).is_none());
    }
}

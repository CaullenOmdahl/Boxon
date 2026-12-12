//! `PresentX` plane parameters for vkback's compositor (#216).
//!
//! Dataflow: `queue::present` (the title's presenting thread) calls [`record_blob`], which reads
//! every plane's parameter structure and the arrays it points to with fault-safe copies
//! (`safecopy::read_into`: a wrong pointer fails the read instead of faulting), and returns one blob
//! in the wire layout of frame `present.rs` (lockstep: both crates test the same bytes). The blob is
//! the `Present` record's trailing argument; vkback decodes, validates and (opt-in) applies it.
//!
//! Layout of the title's per-plane structure as read here. Only the first 24 bytes (token, resource
//! count, resource array) are confirmed by the present path working since the first recordings; the
//! rest is a hypothesis, U-TBD(#216) in docs/wiki/unknowns.md, confirmed or refuted by the
//! `PresentX plane parameters` vk.log line of a live 2-plane run:
//!
//! ```text
//!  0 u64 token          8 u32 resource count     16 ptr resources (object pointers)
//! 24 ptr source rects (4 x i32 each, nullable)   32 ptr destination placement (4 x f32 each, nullable)
//! 40 u32 colour space  44 u32 flags              stride 48
//! ```

/// The per-plane structure stride assumed (U-TBD(#216)).
pub(crate) const PLANE_STRIDE: usize = 48;
/// Resources per plane read at most (frame `present::MAX_PLANE_RESOURCES`).
pub(crate) const MAX_RESOURCES: u32 = 16;
/// Planes read at most.
#[cfg(all(windows, feature = "vklive"))]
pub(crate) const MAX_PLANES: u32 = 4;
const WIRE_VERSION: u32 = 1;
const HAS_SRC: u32 = 1;
const HAS_DST: u32 = 2;

/// One plane structure's fields as laid out above.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub token: u64,
    pub count: u32,
    pub resources: u64,
    pub src_rects: u64,
    pub dst_rects: u64,
    pub color_space: u32,
    pub flags: u32,
}

impl Header {
    pub(crate) fn parse(b: &[u8; PLANE_STRIDE]) -> Header {
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Header {
            token: u64_at(0),
            count: u32_at(8),
            resources: u64_at(16),
            src_rects: u64_at(24),
            dst_rects: u64_at(32),
            color_space: u32_at(40),
            flags: u32_at(44),
        }
    }
}

/// One plane as read: the header and the arrays that could be read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlaneRead {
    pub token: u64,
    pub color_space: u32,
    pub flags: u32,
    pub resources: Vec<u64>,
    pub src_rects: Option<Vec<[i32; 4]>>,
    pub dst_rects: Option<Vec<[u32; 4]>>,
}

/// The wire blob (frame `present.rs` layout) for `planes`.
// INVARIANT (#216): this is frame `present::parse`'s layout byte for byte; change both together with
// their shared fixture (`wire_bytes_match_the_frame_decoder_fixture` / `wire_bytes_are_the_documented_layout`).
pub(crate) fn plane_wire(planes: &[PlaneRead]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + planes.len() * 64);
    let put32 = |out: &mut Vec<u8>, w: u32| out.extend_from_slice(&w.to_le_bytes());
    put32(&mut out, WIRE_VERSION);
    put32(&mut out, PLANE_STRIDE as u32);
    for p in planes {
        let n = p.resources.len().min(MAX_RESOURCES as usize);
        let src = p.src_rects.as_ref().filter(|r| r.len() >= n);
        let dst = p.dst_rects.as_ref().filter(|r| r.len() >= n);
        out.extend_from_slice(&p.token.to_le_bytes());
        put32(&mut out, n as u32);
        put32(&mut out, p.color_space);
        put32(&mut out, p.flags);
        put32(
            &mut out,
            if src.is_some() { HAS_SRC } else { 0 } | if dst.is_some() { HAS_DST } else { 0 },
        );
        for r in &p.resources[..n] {
            out.extend_from_slice(&r.to_le_bytes());
        }
        for r in src.into_iter().flat_map(|v| &v[..n]) {
            r.iter()
                .for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
        }
        for r in dst.into_iter().flat_map(|v| &v[..n]) {
            r.iter().for_each(|w| put32(&mut out, *w));
        }
    }
    out
}

/// Reads `planes` plane structures at `params` (and their arrays) with fault-safe copies; a plane
/// whose structure cannot be read ends the list, an array that cannot be read is left out.
#[cfg(all(windows, feature = "vklive"))]
pub(crate) fn record_blob(params: *const u8, planes: u32) -> Vec<u8> {
    fn read<const N: usize>(at: u64, n: usize) -> Option<Vec<[u8; N]>> {
        if at == 0 || n == 0 {
            return None;
        }
        let mut buf = vec![0u8; N * n];
        crate::safecopy::read_into(at as *const u8, &mut buf)
            .then(|| buf.as_chunks::<N>().0.to_vec())
    }
    let mut out = Vec::new();
    if params.is_null() {
        return plane_wire(&out);
    }
    for i in 0..planes.min(MAX_PLANES) as usize {
        let mut b = [0u8; PLANE_STRIDE];
        if !crate::safecopy::read_into(params.wrapping_add(i * PLANE_STRIDE), &mut b) {
            break;
        }
        let h = Header::parse(&b);
        let n = h.count.min(MAX_RESOURCES) as usize;
        let words = |c: &[u8; 16]| -> [u32; 4] {
            std::array::from_fn(|k| u32::from_le_bytes(c[k * 4..k * 4 + 4].try_into().unwrap()))
        };
        out.push(PlaneRead {
            token: h.token,
            color_space: h.color_space,
            flags: h.flags,
            resources: read::<8>(h.resources, n)
                .map(|v| v.iter().map(|c| u64::from_le_bytes(*c)).collect())
                .unwrap_or_default(),
            src_rects: read::<16>(h.src_rects, n)
                .map(|v| v.iter().map(|c| words(c).map(|w| w as i32)).collect()),
            dst_rects: read::<16>(h.dst_rects, n).map(|v| v.iter().map(words).collect()),
        });
    }
    plane_wire(&out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same bytes as frame `present.rs` `wire_bytes_are_the_documented_layout` (lockstep).
    #[test]
    fn wire_bytes_match_the_frame_decoder_fixture() {
        let p = PlaneRead {
            token: 7,
            color_space: 12,
            flags: 1,
            resources: vec![0x1234],
            src_rects: Some(vec![[1, 2, 3, 4]]),
            dst_rects: None,
        };
        let b = plane_wire(&[p]);
        let mut want = Vec::new();
        for w in [1u32, 48] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        want.extend_from_slice(&7u64.to_le_bytes());
        for w in [1u32, 12, 1, HAS_SRC] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        want.extend_from_slice(&0x1234u64.to_le_bytes());
        for w in [1i32, 2, 3, 4] {
            want.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(b, want);
    }

    #[test]
    fn header_fields_at_the_hypothesis_offsets() {
        let mut b = [0u8; PLANE_STRIDE];
        b[0..8].copy_from_slice(&0x55u64.to_le_bytes());
        b[8..12].copy_from_slice(&2u32.to_le_bytes());
        b[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        b[24..32].copy_from_slice(&0x2000u64.to_le_bytes());
        b[32..40].copy_from_slice(&0x3000u64.to_le_bytes());
        b[40..44].copy_from_slice(&12u32.to_le_bytes());
        b[44..48].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            Header::parse(&b),
            Header {
                token: 0x55,
                count: 2,
                resources: 0x1000,
                src_rects: 0x2000,
                dst_rects: 0x3000,
                color_space: 12,
                flags: 3
            }
        );
    }

    #[test]
    fn short_arrays_are_left_out_of_the_wire() {
        let p = PlaneRead {
            resources: vec![1, 2],
            src_rects: Some(vec![[0; 4]]),
            ..Default::default()
        };
        let b = plane_wire(&[p]);
        assert_eq!(
            u32::from_le_bytes(b[28..32].try_into().unwrap()),
            0,
            "no present bits for a short array"
        );
        assert_eq!(b.len(), 8 + 24 + 16);
    }
}

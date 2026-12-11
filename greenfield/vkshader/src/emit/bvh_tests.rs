//! The ray-tracing node test over title memory (`emit/intersect.rs`) reads a box node's dwords
//! sixteen bytes at a time (#277): synthetic compute programs with an `image_bvh_intersect_ray`
//! whose descriptor is a ray-tracing structure (`resource::BvhNodes::Memory`). (No title window
//! here: these check the lowering, not the bytes.)

use super::bitcode::RawLoad;
use super::memflat_tests::lowered;
use crate::bvh;

/// `s_mov_b32 s<dst>, <literal>`.
fn mov_literal(dst: u32, value: u32) -> [u32; 2] {
    [0xBE80_03FF | dst << 16, value]
}

/// The node test over a structure descriptor at s[8:11] with `word1` (the box sort bit and the
/// base's high byte), the node pointer in v8 (the thread's lane, any kind), the ray in v[9:18]
/// from root constant s0, the result in v[3:6].
fn body(word1: u32) -> Vec<u32> {
    let mut w = Vec::new();
    w.extend([0xBE88_0380, 0xBE8A_0380]); // s_mov_b32 s8, 0; s_mov_b32 s10, 0
    w.extend(mov_literal(9, word1));
    w.extend(mov_literal(11, bvh::DESCRIPTOR_TYPE << 28 | bvh::RETURN_BARYCENTRICS));
    w.push(0x7E00_0300 | 8 << 17); // v_mov_b32 v8, v0
    for k in 9..=18 {
        w.push(0x7E00_0200 | k << 17); // v_mov_b32 v<k>, s0
    }
    // image_bvh_intersect_ray v[3:6], v[8:18], s[8:11]
    w.extend([0x3C << 26 | 0x66 << 18 | 1 | 0xF << 8 | 1 << 15, 8 | 3 << 8 | 2 << 16]);
    w
}

/// Every read of a node's dwords: the claimed alignment may exceed the proven one nowhere.
fn node_loads(word1: u32) -> Vec<RawLoad> {
    lowered(&body(word1)).raw_loads
}

#[test]
fn the_node_test_decodes_as_written() {
    let mut words = body(0);
    words.push(0xBF81_0000); // s_endpgm
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let text: Vec<String> = crate::gfx10::decode(&bytes).unwrap().iter().map(|i| i.text(false)).collect();
    let last = &text[text.len() - 2];
    assert!(last.starts_with("image_bvh_intersect_ray v[3:6], v[8:18], s[8:11]"), "{text:?}");
}

/// INVARIANT (#277): a box node's 128-bit reads of title memory claim 16 bytes of alignment and
/// the byte offset proves it (a left shift by 6 of the slice's byte, plus the 16/32/48 of the
/// read), where the `and` with the slice mask proved nothing and `dxil-spirv` split every one
/// into four scalar loads.
#[test]
fn box_node_reads_are_sixteen_byte_aligned() {
    for word1 in [0, bvh::BOX_SORT] {
        let loads = node_loads(word1);
        let wide: Vec<_> = loads.iter().filter(|l| l.mask == 0xF).collect();
        // The 32-bit box: its children (1) and 12 dwords of two halves (3 + 3); the 16-bit box
        // reads in 128-bit groups too.
        assert!(wide.len() >= 7, "{loads:?}");
        for l in &wide {
            assert_eq!(l.claimed, 16, "{loads:?}");
            assert!(l.proven >= 16, "{loads:?}");
        }
        // The id dword and the triangle's vertices are at arbitrary bytes: nothing claimed.
        for l in loads.iter().filter(|l| l.mask != 0xF) {
            assert!(l.claimed <= 4, "{loads:?}");
        }
    }
}

/// A claim of 16 on a load the byte does not prove would send a wider read through the host
/// compiler at a byte it may not be aligned at: no load claims more than it proves.
#[test]
fn no_load_claims_more_than_its_offset_proves() {
    for l in node_loads(bvh::BOX_SORT) {
        assert!(u64::from(l.claimed) <= l.proven.max(4), "{l:?}");
    }
}

//! Extracts triangles, instance pointers, and procedural counts from console
//! GPU BVH node buffers (`boxon-vkshader::bvh` layout) for host `VK_KHR_acceleration_structure`
//! BLAS/TLAS lifting.

use std::collections::HashSet;

/// Sentinel child pointer indicating an absent BVH child (matches `boxon_vkshader::bvh::NONE`).
pub const BVH_NONE: u32 = 0xffff_ffff;

/// Default maximum visited nodes per traversal (matches `boxon_vkshader::bvh::RAY_PROCEED_LIMIT`).
pub const BVH_MAX_NODES_DEFAULT: usize = 4096;

/// Triangle vertex indices within a 5-vertex leaf node (matches `boxon_vkshader::bvh::TRIANGLE_VERTICES`).
const TRIANGLE_VERTICES: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// Decoded output from walking a console BVH buffer from a root node pointer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtractedBvh {
    /// Flat list of valid finite triangles (`[[f32; 3]; 3]` positions in object space).
    pub triangles: Vec<[[f32; 3]; 3]>,
    /// Encountered instance node pointers (`kind == 6`, raw node pointer values).
    pub instance_ptrs: Vec<u32>,
    /// Number of procedural / user nodes (`kind == 7`) encountered (excluding `BVH_NONE`).
    pub procedural_nodes: usize,
    /// Number of unique nodes visited during extraction.
    pub visited_nodes: usize,
    /// `true` if `max_nodes` or a cycle guard stopped traversal early.
    pub truncated: bool,
}

#[inline]
fn read_u32_le(mem: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = mem.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
fn decode_leaf_triangle(mem: &[u8], base: usize, kind: u32) -> Option<[[f32; 3]; 3]> {
    // Leaf nodes are 64 bytes: 5x [f32; 3] vertices at bytes 0..60, id dword at bytes 60..64.
    let mut words = [0u32; 16];
    for (idx, slot) in words.iter_mut().enumerate() {
        *slot = read_u32_le(mem, base + idx * 4)?;
    }
    let k = (kind & 3) as usize;
    let id = words[15] >> (8 * k);
    let i = id & 3;
    let j = (id >> 2) & 3;
    let first = 3u32.wrapping_sub(i).wrapping_sub(j) & 3;
    let tri_map = TRIANGLE_VERTICES[k];
    let vmap = tri_map[0] | (tri_map[1] << 4) | (tri_map[2] << 8);

    let mut tri = [[0.0f32; 3]; 3];
    for (out_idx, n) in [first, i, j].into_iter().enumerate() {
        let v_slot = ((vmap >> (4 * n)) & 0xf) as usize;
        if v_slot >= 5 {
            return None;
        }
        let v = [
            f32::from_bits(words[3 * v_slot]),
            f32::from_bits(words[3 * v_slot + 1]),
            f32::from_bits(words[3 * v_slot + 2]),
        ];
        if !v.iter().all(|c| c.is_finite()) {
            return None;
        }
        tri[out_idx] = v;
    }
    Some(tri)
}

/// Walks a console BVH node buffer starting at `root_ptr` (where byte offset is `(ptr >> 3) << 6`
/// and `kind = ptr & 7`), extracting triangles, instance pointers, and procedural node counts.
/// Enforces a `visited` cycle guard and stops cleanly after `max_nodes` nodes (`truncated = true`).
pub fn extract_console_bvh(mem: &[u8], root_ptr: u32, max_nodes: usize) -> ExtractedBvh {
    let mut out = ExtractedBvh::default();
    if root_ptr == BVH_NONE || max_nodes == 0 {
        return out;
    }
    let mut stack = vec![root_ptr];
    let mut visited = HashSet::new();

    while let Some(ptr) = stack.pop() {
        if ptr == BVH_NONE || !visited.insert(ptr) {
            continue;
        }
        if out.visited_nodes >= max_nodes {
            out.truncated = true;
            break;
        }
        out.visited_nodes += 1;

        let kind = ptr & 7;
        let offset = ((ptr >> 3) as usize) << 6;
        match kind {
            0..=3 => {
                if let Some(tri) = decode_leaf_triangle(mem, offset, kind) {
                    out.triangles.push(tri);
                }
            }
            4 | 5 => {
                // Both 64-byte (kind 4, f16) and 128-byte (kind 5, f32) box nodes store their
                // 4 little-endian child pointers in the first 16 bytes. Push in reverse so
                // slot 0 is visited first.
                let min_bytes = if kind == 5 { 112 } else { 64 };
                if mem.len().saturating_sub(offset) < min_bytes {
                    continue;
                }
                for child_slot in (0..4).rev() {
                    if let Some(child) = read_u32_le(mem, offset + child_slot * 4) {
                        if child != BVH_NONE && !visited.contains(&child) {
                            stack.push(child);
                        }
                    }
                }
            }
            6 => out.instance_ptrs.push(ptr),
            _ => out.procedural_nodes += 1,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ptr_for(node_index_64b: u32, kind: u32) -> u32 {
        (node_index_64b << 3) | (kind & 7)
    }

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_vertex(buf: &mut [u8], base: usize, slot: usize, v: [f32; 3]) {
        for (c, &val) in v.iter().enumerate() {
            write_u32(buf, base + (slot * 3 + c) * 4, val.to_bits());
        }
    }

    #[test]
    fn constants_match_vkshader_bvh() {
        assert_eq!(BVH_NONE, boxon_vkshader::bvh::NONE);
        assert_eq!(BVH_MAX_NODES_DEFAULT, boxon_vkshader::bvh::RAY_PROCEED_LIMIT as usize);
        assert_eq!(TRIANGLE_VERTICES, boxon_vkshader::bvh::TRIANGLE_VERTICES);
    }

    #[test]
    fn extract_console_bvh_walks_boxes_triangles_and_instances() {
        // Layout in 64-byte blocks:
        // blocks 0..2 (128B): 32-bit box node (kind 5) -> [child f16 box @ block 2, instance @ block 4, NONE, NONE]
        // block 2 (64B):      16-bit box node (kind 4) -> [tri leaf k=0 @ block 3, tri leaf k=1 @ block 3, NONE, NONE]
        // block 3 (64B):      triangle leaf with vertices 0..=4 and ids (i=1, j=2 -> byte 0x09)
        // block 4 (64B):      instance node (kind 6)
        let mut mem = vec![0u8; 64 * 5];

        let root_ptr = ptr_for(0, 5);
        let f16_box_ptr = ptr_for(2, 4);
        let tri0_ptr = ptr_for(3, 0);
        let tri1_ptr = ptr_for(3, 1);
        let inst_ptr = ptr_for(4, 6);

        write_u32(&mut mem, 0, f16_box_ptr);
        write_u32(&mut mem, 4, inst_ptr);
        write_u32(&mut mem, 8, BVH_NONE);
        write_u32(&mut mem, 12, BVH_NONE);

        write_u32(&mut mem, 2 * 64, tri0_ptr);
        write_u32(&mut mem, 2 * 64 + 4, tri1_ptr);
        write_u32(&mut mem, 2 * 64 + 8, BVH_NONE);
        write_u32(&mut mem, 2 * 64 + 12, BVH_NONE);

        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ];
        for (slot, vert) in v.iter().enumerate() {
            write_vertex(&mut mem, 3 * 64, slot, *vert);
        }
        // id dword at byte 60: i=1, j=2 => 0b00_10_01 = 0x09 per byte lane.
        write_u32(&mut mem, 3 * 64 + 60, 0x0909_0909);

        let extracted = extract_console_bvh(&mem, root_ptr, BVH_MAX_NODES_DEFAULT);
        assert!(!extracted.truncated);
        assert_eq!(extracted.instance_ptrs, vec![inst_ptr]);
        assert_eq!(extracted.procedural_nodes, 0);
        assert_eq!(extracted.triangles.len(), 2);
        // k=0 uses vertices [0, 1, 2]; k=1 uses vertices [1, 3, 2].
        assert_eq!(extracted.triangles[0], [v[0], v[1], v[2]]);
        assert_eq!(extracted.triangles[1], [v[1], v[3], v[2]]);
    }

    #[test]
    fn extract_console_bvh_handles_cycles_and_truncation_safely() {
        let mut mem = vec![0u8; 64 * 4];
        let a = ptr_for(0, 4);
        let b = ptr_for(1, 4);
        // Cycle: a -> b -> a, plus self-edge and a procedural node.
        write_u32(&mut mem, 0, b);
        write_u32(&mut mem, 4, ptr_for(2, 7));
        write_u32(&mut mem, 8, BVH_NONE);
        write_u32(&mut mem, 12, BVH_NONE);
        write_u32(&mut mem, 64, a);
        write_u32(&mut mem, 68, b);
        write_u32(&mut mem, 72, BVH_NONE);
        write_u32(&mut mem, 76, BVH_NONE);

        let full = extract_console_bvh(&mem, a, 64);
        assert!(!full.truncated);
        assert_eq!(full.procedural_nodes, 1);
        assert_eq!(full.visited_nodes, 3);

        let capped = extract_console_bvh(&mem, a, 2);
        assert!(capped.truncated);
        assert_eq!(capped.visited_nodes, 2);
    }

    #[test]
    fn extract_console_bvh_ignores_oob_pointers_and_nan_vertices() {
        let mut mem = vec![0u8; 64 * 2];
        let tri_nan = ptr_for(0, 0);
        write_vertex(&mut mem, 0, 0, [f32::NAN, 0.0, 0.0]);
        write_vertex(&mut mem, 0, 1, [1.0, 0.0, 0.0]);
        write_vertex(&mut mem, 0, 2, [0.0, 1.0, 0.0]);
        write_u32(&mut mem, 60, 0x0000_0009);

        let got_nan = extract_console_bvh(&mem, tri_nan, 16);
        assert!(got_nan.triangles.is_empty());

        let oob_ptr = ptr_for(99, 5);
        let got_oob = extract_console_bvh(&mem, oob_ptr, 16);
        assert!(got_oob.triangles.is_empty());
        assert_eq!(got_oob.visited_nodes, 1);
    }
}

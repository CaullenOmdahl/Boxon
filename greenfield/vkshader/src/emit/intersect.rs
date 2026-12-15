//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the views over the title window ([`Lower::memory`]), one view
//! per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): all ones, the node not read (bvh::USER_NODE: the hardware's answer for
//!              the "user nodes" a program walks itself)
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no title window.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the view over the slice holding the node's bytes
    /// ([`Lower::bvh_memory`]), the node's byte in it, and whether the
    /// address lies in the title window.
    ///
    /// // INVARIANT (#228): Every 2 GiB flat view carries a 64 KiB tail
    /// // (`vkback::flatviews::FLAT_VIEW_BYTES`) and `flatbda` maps the full
    /// // 128 GiB title window contiguously, so bytes `64..112` of a 128-byte
    /// // `Box32` node sit at `byte + 64` on the same handle without a second
    /// // `bvh_memory` slice lookup.
    Memory { handle: V, byte: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_node = self.s.m.cmp(head, pred::IULT, kind, k6);
        let (node_block, box_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_node, node_block, join));
        // INVARIANT (#228): Compute node address and view inside `begin_guarded(guard)`
        // and only for active box/triangle lanes (`kind < 6`) so inactive lanes and
        // user nodes (6/7) never pay for 64-bit address/BDA setup.
        self.cur = node_block;
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(node_block, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(node_block, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                let (handle, byte, mapped) = self.bvh_memory(low, high, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    mapped,
                }
            }
        };
        let node_end = self.cur;
        self.s
            .m
            .terminate(node_end, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): all ones in
        // the four dwords, as the hardware answers for these "user nodes"
        // (AMD GPURT IntersectCommon.hlsl: "User defined node. HW returns
        // -1"; `bvh::USER_NODE`). A triangle miss before.
        // The node's own bytes are the program's to read: the box and
        // triangle readers above are not run for these lanes.
        let other = bvh::USER_NODE.map(|v| self.s.m.i32(v));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], head),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the view over the
    /// title window's slice holding the address, the byte in that view, and
    /// whether the address lies in the window ([`Lower::memory`]).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = self.memory(low, high, guard, false);
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// `count` dwords of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    ///
    /// // INVARIANT (#228): Computed in pure 32-bit arithmetic (`base` in
    /// // SGPRs, `(pointer & !7) << 3` and `(pointer_high << 3) | (pointer >> 29)`
    /// // in 32-bit VALU, plus 32-bit carry-add) so RADV ACO avoids `join64`
    /// // (`v_lshlrev_b64 32`) and half-rate 64-bit `v_lshrrev_b64`/`v_lshlrev_b64`
    /// // shifts at every `image_bvh*_intersect_ray` site, and constant-folds
    /// // the carry completely when `word0`/`word1` are zero. Bit-exact with
    /// // [`bvh::node_address`].
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let (k3, k8, k24, k29, byte, mask_low) = (
            self.s.m.i32(3),
            self.s.m.i32(8),
            self.s.m.i32(24),
            self.s.m.i32(29),
            self.s.m.i32(0xff),
            self.s.m.i32(!7u32),
        );
        let base_lo = self.s.m.bin(c, Bin::Shl, word0, k8);
        let w1_lo = self.s.m.bin(c, Bin::And, word1, byte);
        let w1_shl = self.s.m.bin(c, Bin::Shl, w1_lo, k8);
        let w0_shr = self.s.m.bin(c, Bin::LShr, word0, k24);
        let base_hi = self.s.m.bin(c, Bin::Or, w1_shl, w0_shr);
        let p_masked = self.s.m.bin(c, Bin::And, pointer, mask_low);
        let p_lo = self.s.m.bin(c, Bin::Shl, p_masked, k3);
        let p_carry_hi = self.s.m.bin(c, Bin::LShr, pointer, k29);
        let p_hi = match pointer_high {
            Some(ph) => {
                let ph_shl = self.s.m.bin(c, Bin::Shl, ph, k3);
                self.s.m.bin(c, Bin::Or, ph_shl, p_carry_hi)
            }
            None => p_carry_hi,
        };
        let lo = self.s.m.bin(c, Bin::Add, base_lo, p_lo);
        let carry = self.s.m.cmp(c, pred::IULT, lo, base_lo);
        let carry = self.s.m.cast(c, Cast::ZExt, carry, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::Add, base_hi, p_hi);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        (lo, hi)
    }

    /// One BVH box slab test ([`bvh::boxes`]) against `bx = [minx, miny, minz, maxx, maxy, maxz]`.
    fn bvh_slab_test(
        &mut self,
        bx: [V; 6],
        child_id: V,
        ray: &Ray,
        inverse: [V; 3],
        mapped: Option<V>,
    ) -> (V, V) {
        let c = self.cur;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
            let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
            let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
            let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
            near[a] = self.binary(36, low, high);
            far[a] = self.binary(35, low, high);
        }
        let enter = self.binary(35, near[0], near[1]);
        let enter = self.binary(35, enter, near[2]);
        let leave = self.binary(36, far[0], far[1]);
        let leave = self.binary(36, leave, far[2]);
        let from = self.binary(35, enter, fzero);
        // Ordered compares: a NaN anywhere is a miss.
        // INVARIANT (#228): On RDNA hosts (`host_rdna() != 0`), `OEQ(bx[0], bx[0])`
        // lowers directly to `v_cmp_eq_f32` (wide boxes) and fuses with
        // `legacyF16ToF32` into `v_cmp_eq_f16` (half boxes), preserving NaN
        // rejection while avoiding the integer bitmask `abs(bits) <= 0x7f800000`
        // sequence. Non-RDNA hosts keep the integer bitmask fallback so aggressive
        // fast-math drivers cannot fold `fcmp oeq x, x` to `true`.
        let through = self.s.m.cmp(c, pred::OGE, leave, from);
        let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        let on = if crate::emit::lower::host_rdna() != 0 {
            self.s.m.cmp(c, pred::OEQ, bx[0], bx[0])
        } else {
            let off = self.is_nan_f32(bx[0]);
            let yes = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, off, yes)
        };
        let hit = self.s.m.bin(c, Bin::And, through, before);
        let hit = self.s.m.bin(c, Bin::And, hit, on);
        let child = self.s.m.cmp(c, pred::NE, child_id, none);
        let hit = self.s.m.bin(c, Bin::And, hit, child);
        let hit = match mapped {
            Some(m) => self.s.m.bin(c, Bin::And, hit, m),
            None => hit,
        };
        let id = self.s.m.select(c, hit, child_id, none);
        let dist = self.s.m.select(c, hit, enter, infinity);
        (id, dist)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    ///
    /// // INVARIANT (#228): Loads the first 64-byte cacheline (`children` +
    /// // `words_lo`) once in `head`, then runs [`Self::bvh_slab_test`] inside
    /// // `wide_block` (testing boxes 0..1 before loading bytes `64..112` on the
    /// // same handle) and `half_block` (unpacking one box at a time so RADV ACO
    /// // fuses `legacyF16ToF32` + `Sub` into `v_fma_mix_f32` and `join` merges
    /// // only 4 `(id, dist)` pairs instead of 24 `f32` coordinates).
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let words_lo = self.bvh_node_words(at, None, 16, 12);
        let mapped = match at {
            NodeAt::Memory { mapped, .. } => Some(mapped),
            NodeAt::Buffer { .. } => None,
        };
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));

        // 32-bit floats: boxes 0 & 1 from words_lo (killing words_lo before loading
        // bytes 64..112), then boxes 2 & 3 from words_hi on the same handle.
        self.cur = wide_block;
        let (mut wide_ids, mut wide_dists) = ([children[0]; 4], [inverse[0]; 4]);
        for n in 0..2 {
            let bx: [V; 6] = std::array::from_fn(|k| self.as_float(words_lo[6 * n + k]));
            let (id, dist) = self.bvh_slab_test(bx, children[n], ray, inverse, mapped);
            wide_ids[n] = id;
            wide_dists[n] = dist;
        }
        let words_hi = self.bvh_node_words(at, None, 64, 12);
        for n in 0..2 {
            let bx: [V; 6] = std::array::from_fn(|k| self.as_float(words_hi[6 * n + k]));
            let (id, dist) = self.bvh_slab_test(bx, children[2 + n], ray, inverse, mapped);
            wide_ids[2 + n] = id;
            wide_dists[2 + n] = dist;
        }
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));

        // 16-bit floats: 24 halves in words_lo, unpacked one box at a time so peak
        // live coordinates stay at 6 f32s instead of 24.
        self.cur = half_block;
        let (k16, f32t) = (self.s.m.i32(16), self.s.t.f32);
        let (mut half_ids, mut half_dists) = ([children[0]; 4], [inverse[0]; 4]);
        for n in 0..4 {
            let bx: [V; 6] = std::array::from_fn(|k| {
                let idx = 6 * n + k;
                let mut h = words_lo[idx / 2];
                if idx % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                self.s.op(
                    half_block,
                    "legacyF16ToF32",
                    Attr::ReadNone,
                    f32t,
                    131,
                    &[h],
                )
            });
            let (id, dist) = self.bvh_slab_test(bx, children[n], ray, inverse, mapped);
            half_ids[n] = id;
            half_dists[n] = dist;
        }
        self.s.m.terminate(half_block, Term::Br(join));

        self.cur = join;
        let i32t = self.s.t.i32;
        let mut ids: [V; 4] = std::array::from_fn(|n| {
            let phi = self.s.m.phi(join, i32t);
            self.s
                .m
                .set_phi(phi, vec![(wide_ids[n], wide_end), (half_ids[n], half_block)]);
            phi
        });
        if sort {
            let mut distances: [V; 4] = std::array::from_fn(|n| {
                let phi = self.s.m.phi(join, f32t);
                self.s.m.set_phi(
                    phi,
                    vec![(wide_dists[n], wide_end), (half_dists[n], half_block)],
                );
                phi
            });
            let c = join;
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        // INVARIANT (#228): `kind` is guaranteed 0..=3 in `bvh_triangle`
        // (`is_triangle = kind < 4`). Packing the four 12-bit vertex maps
        // (0x210, 0x231, 0x432, 0x042) into one 64-bit constant at 16-bit
        // strides replaces 3 compares + 3 selects + 3 SGPR masks per site
        // while preserving `(map >> (n << 2)) & 15` (and zero for nibble 3).
        let packed_maps = u64::from(bvh::vertex_map(0))
            | (u64::from(bvh::vertex_map(1)) << 16)
            | (u64::from(bvh::vertex_map(2)) << 32)
            | (u64::from(bvh::vertex_map(3)) << 48);
        let i64t = self.s.m.int(64);
        let packed = self.s.m.int_const(i64t, packed_maps as i64);
        let k4 = k(self, 4);
        let map_shift = self.s.m.bin(c, Bin::Shl, kind, k4);
        let map_shift64 = self.s.m.cast(c, Cast::ZExt, map_shift, i64t);
        let map64 = self.s.m.bin(c, Bin::LShr, packed, map_shift64);
        let map = self.s.m.cast(c, Cast::Trunc, map64, self.s.t.i32);
        self.s.flags |= flags::INT64;
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        // INVARIANT (#228): Swapping (x, y) when `dz < 0.0` negates every
        // 2D cross product (`u, v, w`), `det`, and `t` while leaving `inside`
        // and `ahead` invariant (and `dz == -0.0` or `NaN` always misses).
        // Skipping the 8 per-axis `backwards` selects and XORing `[t, det, v, w]`
        // with `dz`'s sign bit at the end preserves hit/miss and signed outputs.
        let dz = pick(self, ray.direction, 0);
        let dz_bits = self.as_int(dz);
        let sign_bit = self.s.m.i32(0x8000_0000);
        let flip = self.s.m.bin(c, Bin::And, dz_bits, sign_bit);
        let axes = |l: &mut Self, q: [V; 3]| [pick(l, q, 1), pick(l, q, 2), pick(l, q, 0)];
        let dx = pick(self, ray.direction, 1);
        let dy = pick(self, ray.direction, 2);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, dx, sz);
        let sy = self.s.m.bin(c, Bin::Mul, dy, sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let bits = self.as_int(out[n]);
            let bits = self.s.m.bin(c, Bin::Xor, bits, flip);
            self.s.m.select(c, hit, bits, miss[n])
        })
    }
}

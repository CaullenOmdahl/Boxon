//! Flat global memory, SMEM, constant code-table loads, and descriptor sizing checks.
//!
//! Title memory by address (`memory`, `memory_read`): the view of a lane's 2 GiB slice. Reads go
//! through `memory_read`, which under `BOXON_SHADER_OPT` bit 512 (`opt::SLICE`, #228) asks the host
//! wave for one slice and reads through one uniform view (no waterfall loop) where every lane that
//! runs agrees, else through the per-lane view. Runs on the lowering thread of one shader; the
//! wave operations are the host wave's own (compute only).

use super::*;

/// The view of one slice of title memory ([`Lower::memory_slot`]): the heap index of the
/// slice's view (`base + slice`), the slice (clamped to the null view), the heap index of
/// slice 0, and the view's `heap_handle` properties.
#[derive(Clone, Copy)]
struct Slot {
    index: V,
    slice: V,
    base: V,
    props: (u32, u32),
}

impl<'a> Lower<'a> {
    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    pub(super) fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    pub(super) fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        self.root_copy = None;
        let name = inst.name();
        if self.flat_done.remove(&(b, i)) {
            // Lowered with the first load of its run.
            return Ok(());
        }
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.effect_guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            match self.root_memory(&src, off, guard, false, None) {
                Some((h, byte)) => {
                    off = byte;
                    Some(h)
                }
                None => Some(self.handle((b, i), &src, false, (11, 0))?),
            }
        };
        let c = self.cur;
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }


    /// The kind of a view no instruction uses (in this program, or through
    /// another load of its address), by what the code reads of the
    /// descriptor the load `inst` at `site` writes to the SGPRs from `code`:
    /// `Some(true)` for a 2D image, read only for its size, `Some(false)`
    /// for a structured buffer, read only for its record count.
    ///
    /// - Eight dwords are an image's. `GetDimensions` of a 2D one reads the
    ///   width (dwords 1 and 2), the height (dword 2, bits 14-29, with one
    ///   `s_bfe_u32`) and the base level or the last (dword 3); of an array,
    ///   a cube or a volume also dword 4.
    /// - Four dwords at a table entry the used resources list as an SRV or
    ///   UAV are a buffer's. A stride above 4 bytes there is an element's
    ///   (a typed or raw view has at most 4): a test for a null view reads
    ///   the record count, nothing else.
    pub(super) fn sized_view(&self, inst: &Inst, site: Site, code: u8, count: u32) -> Option<bool> {
        let dword = |k: u8| inst.write(Reg::S(code + k));
        let read = |v: Value| {
            self.x.p.blocks.iter().any(|b| {
                b.insts.iter().any(|i| i.reads.iter().any(|r| r.1 == v))
                    || b.phis.iter().any(|p| p.args.contains(&v))
            })
        };
        let only = |allowed: &[u8]| {
            (0..count as u8).all(|k| allowed.contains(&k) || !dword(k).is_some_and(read))
        };
        match count {
            8 => {
                const HEIGHT: u32 = 16 << 16 | 14;
                let v = dword(2)?;
                let height = self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    i.name() == "s_bfe_u32"
                        && i.reads.iter().any(|r| r.1 == v)
                        && matches!(&i.fields, Fields::Sop { src, .. }
                            if matches!(src.get(1), Some(Operand::Literal(HEIGHT))))
                });
                (height && only(&[1, 2, 3])).then_some(true)
            }
            4 => {
                let used = self.used_kind(&Source::Loaded { load: site, first: 0 })?;
                let a = self.scalar.get(&site)?;
                let buffer = used.dwords == 4
                    && a.dynamic.is_none()
                    && used.table_offset_dwords == a.offset / 4
                    && matches!(used.kind, ResourceType::Srv | ResourceType::Uav)
                    && used.stride > 4
                    && used.stride.is_multiple_of(4);
                (buffer && only(&[2])).then_some(false)
            }
            _ => None,
        }
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    pub(super) fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// [`Self::view_address`] of a buffer view the program picks at an
    /// index it computes, from a table or the heap: the view's title
    /// address from the host's table by view heap slot
    /// ([`super::shader::VIEW_ADDRESSES`], after the strides in
    /// [`super::shader::SLOT_STRIDES`]), dword 0 its low 32 bits, dword 1
    /// the rest. None for a load at a fixed place (that is
    /// [`Self::view_address`]'s) or not of whole descriptors.
    // shortcut: dword 1 holds the address bits only (a buffer's stride and
    // swizzle bits read 0); the computed part of the offset is taken as
    // whole descriptors (32-byte multiples), as `heap_index` does.
    pub(super) fn heap_view_address(&mut self, site: Site) -> Result<Option<(V, V)>, Why> {
        use super::shader::{SLOT_STRIDES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        let Some(a) = self.scalar.get(&site).copied() else {
            return Ok(None);
        };
        let Some(rp) = self.x.native.layout.get(a.param) else {
            return Ok(None);
        };
        let picked = match rp.root {
            RootType::ResourceHeap => true,
            RootType::Table => a.dynamic.is_some(),
            _ => false,
        };
        if !picked || a.offset % 32 != 0 {
            return Ok(None);
        }
        let c = self.cur;
        let slot = self.heap_index(site, 0, false)?;
        // Inside the table whatever the index: a root view has no bounds.
        let last = self.s.m.i32(SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let three = self.s.m.i32(3);
        let byte = self.s.m.bin(c, Bin::Shl, slot, three);
        let base = self.s.m.i32(VIEW_ADDRESSES);
        let byte = self.s.m.bin(c, Bin::Add, byte, base);
        let h = self.s.root_srv_handle(SLOT_STRIDES);
        let words = self.raw_dwords(h, byte, 2);
        Ok(Some((words[0], words[1])))
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    pub(super) fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    /// Title memory at the 40-bit address `lo`, `hi` (`shader.rs`
    /// `TITLE_ADDRESS_BITS`): the handle of the view over the title window's
    /// slice holding it and the byte in that view. An address at or above the
    /// window's end gets the null view (zeros, writes dropped) and
    /// [`Self::page_there`] false, and is counted for the host (`shader.rs`
    /// `FLAT_PAST`) where `guard` holds (the lanes that run, and not an
    /// address a caller sent past the window on purpose). `store` picks the
    /// writable binding; no page is closed to stores (flatimpl dropped the t254
    /// directory, its u253 notes and the bounded-stores guard, user decision
    /// 2026-11-29). The handle is made in the current block, for every lane
    /// (`NonUniform`); [`Self::memory_read`] reads through a uniform one where it can.
    pub(super) fn memory(&mut self, lo: V, hi: V, _guard: Option<V>, store: bool) -> (V, V) {
        let c = self.cur;
        let slot = self.memory_slot(lo, hi, store);
        let h = self.s.heap_handle(c, slot.index, false, true, slot.props);
        let byte = self.memory_byte(lo);
        (h, byte)
    }

    /// The byte of address `lo` in its slice's view.
    fn memory_byte(&mut self, lo: V) -> V {
        use super::shader::FLAT_SLICE_BITS;
        let c = self.cur;
        let within = self.s.m.i32((1 << FLAT_SLICE_BITS) - 1);
        // INVARIANT (#196): Out-of-bounds addresses clamp to `FLAT_VIEWS` (null view) in
        // `memory_slot`; do not emit per-access inline `FLAT_PAST` atomic/store diamonds here,
        // which bloat RADV ISA by 2-3x and halve wave occupancy.
        self.s.m.bin(c, Bin::And, lo, within)
    }

    /// The view of the slice holding address `lo`, `hi`: its [`Slot`]. Sets
    /// [`Self::page_there`]. Counts the lookup.
    fn memory_slot(&mut self, lo: V, hi: V, store: bool) -> Slot {
        use super::shader::{FLAT_SLICE_BITS, FLAT_VIEWS, TITLE_ADDRESS_BITS, USER_MEMORY_BASE};
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The slice: address bits 31-39 (`hi` holds bits 32 up; the console's addresses have 40).
        let (k_hi, k_lo, k8) = (k(self, 32 - FLAT_SLICE_BITS), k(self, FLAT_SLICE_BITS), k(self, 0xFF));
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k_hi);
        let low = self.s.m.bin(c, Bin::LShr, lo, k_lo);
        let slice = self.s.m.bin(c, Bin::Or, high, low);
        // At or above the window's end: the null view after the slices' views.
        let views = k(self, FLAT_VIEWS);
        debug_assert_eq!(FLAT_VIEWS, 1 << (TITLE_ADDRESS_BITS - FLAT_SLICE_BITS));
        let slice = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slice, views]);
        self.s.m.tag(slice, Tag::Clamp);
        self.page_there = Some(self.s.m.cmp(c, pred::IULT, slice, views));
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, slice);
        // The builder's threads read what others of the dispatch wrote (a
        // refit climbs from children to parents): globally coherent.
        let coherent = if crate::spill::is_spilled(self.x.native) { 0x4000 } else { 0 };
        // A load in a program that never stores by address: the read-only binding (the same bytes,
        // a load the host compiler may reorder, so RADV shares one waterfall loop among the loads;
        // Mesa `nir_lower_non_uniform_access` groups only `nir_intrinsic_can_reorder` accesses).
        let read_only = !store && self.memory_read_only;
        let uav = if read_only { 0 } else { 0x1000 | coherent };
        self.memory_lookups += 1;
        self.memory_read_handles += u32::from(read_only);
        Slot { index: slot, slice, base, props: (11 | uav, 0) }
    }

    /// Whether a read of title memory by address asks the host wave for one slice first
    /// (`opt::SLICE` of `BOXON_SHADER_OPT`): in compute, where the lanes of a wave are the
    /// console's.
    fn uniform_slice_lookup(&self) -> bool {
        super::shader_opt() & super::bitcode::opt::SLICE != 0
            && self.s.threads.is_some()
            && self.s.mesh.is_none()
    }

    /// A read of title memory at the 40-bit address `lo`, `hi` (as [`Self::memory`]: the view of
    /// its slice and the byte in it, [`Self::page_there`]): `read(self, handle, byte)` emits the
    /// loads and gives their dwords, which come back (a phi of them where there are two arms).
    /// `guard`: the lanes that run, as `memory`'s.
    ///
    /// With `opt::SLICE` the host wave is asked whether every lane that runs holds the first
    /// lane's slice (`waveReadLaneFirst`, `waveAllTrue`). If so `read` runs on a handle made
    /// from the first lane's index without `NonUniform` (the driver loads one descriptor into
    /// scalar registers: no waterfall loop); if not, on the per-lane handle `memory` makes. The
    /// view of a slice is the same bytes through either, so each lane reads what it read.
    /// Goes on in another block (the join).
    ///
    /// INVARIANT (#228): the read is made in each arm and its dwords joined, never the *handle*:
    /// dxil-spirv aborts on a phi (or select) of resource handles (`get_type_id` of the handle
    /// struct in `emit_phi_instruction`), and a handle that is not made in the block that reads
    /// it would lose the `NonUniform` decoration's meaning. The uniform arm's index is
    /// `waveReadLaneFirst` of the *clamped* slice; a lane that does not run (`guard` false)
    /// never sends the wave to the per-lane arm, and every running lane then holds the index.
    /// A wave with no running lane takes the uniform arm on an index `heap_handle` clamps.
    pub(super) fn memory_read(
        &mut self,
        lo: V,
        hi: V,
        guard: Option<V>,
        read: &mut dyn FnMut(&mut Self, V, V) -> Vec<V>,
    ) -> Vec<V> {
        let c = self.cur;
        let slot = self.memory_slot(lo, hi, false);
        let Slot { index, slice, base, props } = slot;
        if !self.uniform_slice_lookup() {
            let h = self.s.heap_handle(c, index, false, true, props);
            let byte = self.memory_byte(lo);
            return read(self, h, byte);
        }
        let (i32t, i1t) = (self.s.t.i32, self.s.t.i1);
        let byte = self.memory_byte(lo);
        self.s.flags |= flags::WAVE_OPS;
        let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[slice]);
        let same = self.s.m.cmp(c, pred::EQ, slice, first);
        let same = match guard {
            Some(g) => {
                let yes = self.s.m.bool(true);
                let off = self.s.m.bin(c, Bin::Xor, g, yes);
                self.s.m.bin(c, Bin::Or, same, off)
            }
            None => same,
        };
        let all = self.s.op(c, "waveAllTrue", Attr::NoUnwind, i1t, 114, &[same]);
        let (one, per_lane, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(all, one, per_lane));
        self.cur = one;
        let first_slot = self.s.m.bin(one, Bin::Add, base, first);
        let h = self.s.heap_handle(one, first_slot, false, false, props);
        let from_one = read(self, h, byte);
        let one_end = self.cur;
        self.s.m.terminate(one_end, Term::Br(join));
        self.cur = per_lane;
        let h = self.s.heap_handle(per_lane, index, false, true, props);
        let from_each = read(self, h, byte);
        let each_end = self.cur;
        self.s.m.terminate(each_end, Term::Br(join));
        debug_assert_eq!(from_one.len(), from_each.len());
        self.cur = join;
        #[cfg(test)]
        {
            self.uniform_slice_lookups += 1;
        }
        from_one
            .into_iter()
            .zip(from_each)
            .map(|(a, b)| {
                let ty = self.s.m.type_of(a);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(a, one_end), (b, each_end)]);
                phi
            })
            .collect()
    }

    /// The title address in the root view `src` is built around, in a program
    /// with a spilled user-data table (`shader.rs` `USER_ROOT_ADDRESS`).
    pub(super) fn root_address(&mut self, src: &Source) -> Option<(V, V)> {
        use super::shader::USER_ROOT_ADDRESS;
        let Source::Built { address, .. } = src else {
            return None;
        };
        let rp = *self.x.native.layout.get(address.param)?;
        if rp.root != RootType::Descriptor || !crate::spill::is_spilled(self.x.native) {
            return None;
        }
        let used = self.x.native.used.iter().find(|u| u.user_data == rp.user_data)?;
        if !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_ROOT_ADDRESS), rp.slot, 0);
        let hi = self.host_word(RootType::Other(USER_ROOT_ADDRESS + 1), rp.slot, 0);
        Some((lo, hi))
    }

    /// For an access through such a root view: the view over title memory
    /// and the byte in it of the view's byte `off` (signed: an offset below
    /// the address stays below it). [`Lower::handle`] gives the same view for
    /// the rest of the instruction. None for any other source. Lanes where
    /// `inside` is false touch nothing: they get the null view (loads read
    /// zeros, stores are dropped), as the console's range check does. An
    /// access of several dwords stays in its view: each view reaches 64 KiB
    /// past its slice (`shader.rs` `FLAT_VIEW_BYTES`).
    pub(super) fn root_memory(
        &mut self,
        src: &Source,
        off: V,
        guard: Option<V>,
        store: bool,
        inside: Option<V>,
    ) -> Option<(V, V)> {
        let (lo, hi) = self.root_address(src)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let sum = self.s.m.bin(c, Bin::Add, lo, off);
        let wrapped = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let k31 = self.s.m.i32(31);
        let sign = self.s.m.bin(c, Bin::AShr, off, k31);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        let mut hi = self.s.m.bin(c, Bin::Add, hi, sign);
        let mut sum = sum;
        let mut guard = guard;
        if let Some(inside) = inside {
            // Past the title window: the null view (on purpose: not counted as an address past it).
            let (zero, past) = (self.s.m.i32(0), self.s.m.i32(0xFF));
            sum = self.s.m.select(c, inside, sum, zero);
            hi = self.s.m.select(c, inside, hi, past);
            guard = Some(match guard {
                Some(g) => self.s.m.bin(c, Bin::And, g, inside),
                None => inside,
            });
        }
        if super::builder_bounds() {
            // No structure is near 64 MiB (the greatest seen has 14). One
            // whose memory was written over says it has gigabytes, and the
            // builder's copy of it went through all other structures' memory
            // after it and, past 2 GiB, before it. Nothing is there instead
            // (the null view, past the title window).
            let (below, all, zero, past) = (self.s.m.i32(16 << 20), self.s.m.i32(80 << 20), self.s.m.i32(0), self.s.m.i32(0xFF));
            let at = self.s.m.bin(c, Bin::Add, off, below);
            let near = self.s.m.cmp(c, pred::IULT, at, all);
            sum = self.s.m.select(c, near, sum, zero);
            hi = self.s.m.select(c, near, hi, past);
            guard = Some(match guard {
                Some(g) => self.s.m.bin(c, Bin::And, g, near),
                None => near,
            });
        }
        let (h, byte) = self.memory(sum, hi, guard, store);
        self.root_copy = Some(h);
        Some((h, byte))
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    pub(super) fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        if inst.name().starts_with("global_load_") {
            // Loads right after this one from the same address registers: one lookup.
            let run = self.flat_load_run(b, i);
            if run.len() > 1 {
                return self.memory_load_run(b, &run);
            }
        }
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.effect_guard(b, i)?;
        let (i32t, res, void) = (self.s.t.i32, self.s.t.res_ret, self.s.t.void);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count = |rest: &str| match rest {
            "dword" => Ok(1u8),
            "dwordx2" => Ok(2),
            "dwordx3" => Ok(3),
            "dwordx4" => Ok(4),
            _ => Err(name),
        };
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            if self.uniform_slice_lookup() {
                // INVARIANT (#228): see `memory_read`; the dwords are written after the join.
                // One read in each arm of the wave's slice vote; the dwords join, then are written.
                let words = self.memory_read(lo, hi, guard, &mut |l, h, byte| {
                    let c = l.cur;
                    let mask = l.s.m.i8((1u8 << n) - 1);
                    let r = l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
                    (0..n)
                        .map(|k| {
                            let x = l.s.m.extract(c, r, u32::from(k));
                            l.as_int(x)
                        })
                        .collect()
                });
                for (k, x) in words.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            // Without `opt::SLICE`: the order the module has always had (a dword is written before
            // the next is read out), so the module is byte for byte what it was.
            let (h, byte) = self.memory(lo, hi, guard, false);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::V(reg + k), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            let (h, byte) = self.memory(lo, hi, guard, true);
            let mut args = vec![h, byte, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(align);
            let at = self.begin_guarded(guard);
            self.s
                .op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let (h, byte) = self.memory(lo, hi, guard, true);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let mask = self.s.m.i8(1);
                let first = self.s.op(
                    head,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res,
                    139,
                    &[h, byte, iu, mask, align],
                );
                let first = self.s.m.extract(head, first, 0);
                let first = self.as_int(first);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted = self
                    .s
                    .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    pub(super) fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory access by address"),
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let i32t = self.s.t.i32;
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            // An offset register counts up from the address.
            let so = self.operand(inst, &soffset)?;
            let sum = self.s.m.bin(c, Bin::Add, lo, so);
            let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
            let carry = self.s.m.cast(c, Cast::ZExt, carry, i32t);
            hi = self.s.m.bin(c, Bin::Add, hi, carry);
            lo = sum;
        }
        // Four dwords at a time, through one lookup ([`Self::memory_loads`]).
        let parts: Vec<(i32, u8)> = (0..count)
            .step_by(4)
            .map(|first| (offset + 4 * i32::from(first), (count - first).min(4)))
            .collect();
        let words: Vec<Vec<V>> = self.memory_loads(lo, hi, &parts, None);
        for (k, x) in words.into_iter().flatten().enumerate() {
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

}

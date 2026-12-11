//! Buffer load, store, atomic, and `RAW_TWIN` / `VIEW_INTEGER` format-branching lowering
//! for both `d16` and 32-bit typed buffer accesses.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.root_copy = None;
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // Lowered to nothing, which is right only while no program has one: the host's
            // compute units do cache buffer lines (GFX12: a CU-scope load may be answered by
            // the unit's own cache; learnings known-wrong.md), and DXIL cannot say
            // "invalidate". None of the title's 19,112 containers holds either instruction
            // (census 2026-11-29). A program that does needs the loads after it in the device
            // scope (a globally coherent view, `Lower::coherent`), not this.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let site = (b, i);
        let guard = self.effect_guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first (buffer and
        // tbuffer formats alike).
        let d16 = name.contains("_format_d16_");
        let plain = name.replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = self.s.m.bin(c, Bin::Add, off, o);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        // The element the console's range check sees, before the host's
        // byte offset is made from it.
        let asked = index;
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = self.s.m.bin(c, Bin::Add, off, b);
        }
        if let Some(x) = extra {
            off = self.s.m.bin(c, Bin::Add, off, x);
        }
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        if let Some(stride) = self.slot_stride(src)?
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = self.s.m.bin(c, Bin::Mul, element, stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.s.m.bin(c, Bin::Mul, element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.s.m.bin(c, Bin::Mul, i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            for k in 0..count {
                let four = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, byte, four);
                let x = self.cbuffer_dword(h, a);
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if self.root_address(src).is_some() {
            // Title memory by address: the byte in the view over it from here on.
            if let Some(element) = index {
                if used.is_none_or(|u| u.stride != 1) {
                    return Err("an indexed access through a root view by address");
                }
                off = self.s.m.bin(c, Bin::Add, element, off);
                index = None;
            }
            // RDNA2 range checking with dword 3's OOB_SELECT 1 (structured,
            // element only): an element at or past num_records touches
            // nothing. Other modes go unchecked, as before; check them once
            // their offsets and strides are known exactly.
            let inside = match (&src, asked) {
                (Source::Built { words, .. }, Some(element)) if (words[1] >> 28) & 3 == 1 => {
                    let n = self.s.m.i32(words[0]);
                    Some(self.s.m.cmp(c, pred::IULT, element, n))
                }
                _ => None,
            };
            let written = store || atomic.is_some();
            if let Some((_, byte)) = self.root_memory(src, off, guard, written, inside) {
                off = byte;
            }
        }
        let c = self.cur;
        let is_coherent_load = matches!(
            src,
            Source::Loaded { load, first } if self.coherent_loads.contains(&(*load, *first))
        );
        // INVARIANT (#154, #207): Propagate WGP coherency (`0x4000`) and UAV bit (`0x1000`)
        // to `ResourceHeap` and dynamic-table buffer UAVs matched in `find_coherent`.
        let uav = store
            || atomic.is_some()
            || used.is_some_and(|u| u.kind == ResourceType::Uav)
            || is_coherent_load;
        let mut u = if uav { 0x1000 } else { 0 };
        if uav && self.is_coherent(src) {
            u |= 0x4000;
        }
        let iu = self.s.m.undef(self.s.t.i32);
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with two atomic operations that touch
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    self.s.m.bin(c, Bin::Add, index, off)
                }
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            if !store {
                let mask = self.s.m.i8(1);
                let align = self.s.m.i32(4);
                let dword = |l: &mut Self, at: V| {
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, at, iu, mask, align],
                    );
                    let f = l.s.m.extract(c, r, 0);
                    l.as_int(f)
                };
                // INVARIANT (#261): one call for the two dwords reads the
                // same bytes the two calls did (the second one is read
                // whether the value reaches into it or not).
                let both = bits == 16 && super::shader_opt() & super::bitcode::opt::USHORT != 0;
                let (low, high) = if both {
                    let two = self.s.m.i8(3);
                    let r = self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, aligned, iu, two, align],
                    );
                    let (low, high) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
                    (self.as_int(low), Some(self.as_int(high)))
                } else {
                    (dword(self, aligned), None)
                };
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                if bits == 16 {
                    // With the switch off the second call stays after the
                    // shift, so that translation does not change by a byte.
                    let high = high.unwrap_or_else(|| dword(self, next));
                    let high = self.s.m.bin(c, Bin::Shl, high, k8);
                    let high = self.s.m.select(c, straddles, high, zero);
                    x = self.s.m.bin(c, Bin::Or, x, high);
                }
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let v = self.vgprs(inst, d, 1)?[0];
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let (and, or) = (self.s.m.i32(1), self.s.m.i32(2));
            let i32t = self.s.t.i32;
            let at = self.begin_guarded(guard);
            for (op, x) in [(and, keep), (or, set)] {
                let args = [h, op, aligned, iu, iu, x];
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
            }
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                for (op, x) in [(and, keep_next), (or, set_next)] {
                    let args = [h, op, next, iu, iu, x];
                    self.s
                        .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                }
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            let vals = self.vgprs(inst, d, if op == u32::MAX { 2 } else { 1 })?;
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            let emit_atomic = |l: &mut Self, h: V, coords: [V; 3]| -> V {
                let i32t = l.s.t.i32;
                if op == u32::MAX {
                    let mut args = vec![h];
                    args.extend(coords);
                    args.extend([vals[1], vals[0]]);
                    l.s.op(
                        l.cur,
                        "atomicCompareExchange.i32",
                        Attr::NoUnwind,
                        i32t,
                        79,
                        &args,
                    )
                } else {
                    let mut args = vec![h, l.s.m.i32(op)];
                    args.extend(coords);
                    args.push(vals[0]);
                    l.s.op(l.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args)
                }
            };
            // #147: Heap-picked `buffer_atomic_*` may target a typed R32_UINT / R32_SINT UAV
            // (stride 4 with VIEW_INTEGER set in SLOT_STRIDES); route those through typed
            // integer UAV handles at element index `off >> 2` while keeping raw/structured fast.
            let heap_word = if index.is_none() && used.is_none() {
                self.slot_word(src, false)?
            } else {
                None
            };
            if let Some(word) = heap_word {
                let at = self.begin_guarded(guard);
                let c = self.cur;
                let zero = self.s.m.i32(0);
                let int_bit = self.s.m.i32(super::shader::VIEW_INTEGER);
                let sgn_bit = self.s.m.i32(super::shader::VIEW_SIGNED);
                let mask_stride = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
                let four = self.s.m.i32(4);
                let two = self.s.m.i32(2);
                let is_int = self.s.m.bin(c, Bin::And, word, int_bit);
                let is_int = self.s.m.cmp(c, pred::NE, is_int, zero);
                let stride = self.s.m.bin(c, Bin::And, word, mask_stride);
                let stride4 = self.s.m.cmp(c, pred::EQ, stride, four);
                let typed_int = self.s.m.bin(c, Bin::And, is_int, stride4);
                let is_sgn = self.s.m.bin(c, Bin::And, word, sgn_bit);
                let is_sgn = self.s.m.cmp(c, pred::NE, is_sgn, zero);
                let elem = self.s.m.bin(c, Bin::LShr, off, two);

                let bb_typed = self.s.m.new_block();
                let bb_u32 = self.s.m.new_block();
                let bb_i32 = self.s.m.new_block();
                let bb_raw = self.s.m.new_block();
                let bb_join = self.s.m.new_block();
                self.s.m.terminate(c, Term::CondBr(typed_int, bb_typed, bb_raw));

                self.cur = bb_typed;
                self.s.m.terminate(bb_typed, Term::CondBr(is_sgn, bb_i32, bb_u32));

                self.cur = bb_u32;
                let hu = self.handle(site, src, false, (10 | u, 0x405))?;
                let ru = emit_atomic(self, hu, [elem, iu, iu]);
                let bb_u32_end = self.cur;
                self.s.m.terminate(bb_u32_end, Term::Br(bb_join));

                self.cur = bb_i32;
                let hi = self.handle(site, src, false, (10 | u, 0x404))?;
                let ri = emit_atomic(self, hi, [elem, iu, iu]);
                let bb_i32_end = self.cur;
                self.s.m.terminate(bb_i32_end, Term::Br(bb_join));

                self.cur = bb_raw;
                let hr = self.handle(site, src, false, (11 | u, 0))?;
                let rr = emit_atomic(self, hr, [off, iu, iu]);
                let bb_raw_end = self.cur;
                self.s.m.terminate(bb_raw_end, Term::Br(bb_join));

                self.cur = bb_join;
                let i32t = self.s.t.i32;
                let joined = self.s.m.phi(bb_join, i32t);
                self.s.m.set_phi(
                    joined,
                    vec![(ru, bb_u32_end), (ri, bb_i32_end), (rr, bb_raw_end)],
                );
                let r = self.end_guarded(at, &[(joined, old)])[0];
                if returns {
                    self.write(inst, Reg::V(reg), r, None);
                }
                return Ok(());
            }
            let (h, coords) = match index {
                // A raw buffer (stride 1) read by index: the index is the byte.
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    let byte = self.s.m.bin(c, Bin::Add, index, off);
                    (self.handle(site, src, false, (11 | u, 0))?, [byte, iu, iu])
                }
                Some(index) => {
                    let stride = used.map_or(0, |u| u.stride);
                    if stride < 4 || !stride.is_multiple_of(4) {
                        return Err("a structured buffer of unknown stride");
                    }
                    let h = self.handle(site, src, false, (12 | u, stride))?;
                    (h, [index, off, iu])
                }
                None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
            };
            let at = self.begin_guarded(guard);
            let r = emit_atomic(self, h, coords);
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if typed {
                if *offen || *offset != 0 || matches!(off, V::Inst(_)) {
                    return Err("a typed buffer store at an offset");
                }
                if let Some((int, signed)) = self.integer_view(src)? {
                    // INVARIANT (#207): Branch typed buffer stores (`d16` and `!d16`) to
                    // `bufferStore.i32` on integer views (`0x404` SINT / `0x405` UINT) vs
                    // `bufferStore.f32` (`0x409`) so `OpTypeImage` matches Vulkan integer
                    // `VkBufferView`s.
                    let (vals_sint, vals_uint, vals_f32) = if d16 {
                        let (mut f32v, mut u32v, mut s32v) = (Vec::new(), Vec::new(), Vec::new());
                        let (f32t, k16, low) =
                            (self.s.t.f32, self.s.m.i32(16), self.s.m.i32(0xFFFF));
                        for k in 0..count {
                            let mut x = vals[(k / 2) as usize];
                            if k % 2 == 1 {
                                x = self.s.m.bin(c, Bin::LShr, x, k16);
                            }
                            f32v.push(self.s.op(
                                c,
                                "legacyF16ToF32",
                                Attr::ReadNone,
                                f32t,
                                131,
                                &[x],
                            ));
                            u32v.push(self.s.m.bin(c, Bin::And, x, low));
                            let up = self.s.m.bin(c, Bin::Shl, x, k16);
                            s32v.push(self.s.m.bin(c, Bin::AShr, up, k16));
                        }
                        (s32v, u32v, f32v)
                    } else {
                        let f32v = vals.iter().map(|&x| self.as_float(x)).collect();
                        (vals.clone(), vals, f32v)
                    };
                    let elem = index.unwrap_or(self.s.m.i32(0));
                    return self.emit_typed_store_int_branch(
                        site,
                        src,
                        u,
                        elem,
                        iu,
                        guard,
                        int,
                        signed,
                        &vals_sint,
                        &vals_uint,
                        &vals_f32,
                    );
                }
            }
            if d16 {
                // d16 data is taken as f16, widened for the 32-bit float store
                // when no integer view metadata is available.
                let mut wide = Vec::new();
                for k in 0..count {
                    let mut x = vals[(k / 2) as usize];
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    wide.push(self.as_int(f));
                }
                vals = wide;
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores without integer view metadata are taken to
                // write a float format; missing channels are zero-padded.
                args.push(self.handle(site, src, false, (10 | u, 0x409))?);
                args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                for x in vals {
                    args.push(self.as_float(x));
                }
                args.resize(3 + 4, self.s.m.f32(0));
                (69, "bufferStore.f32")
            } else {
                match index {
                    // A raw buffer (stride 1) written by index: the index is the byte.
                    Some(index) if used.is_some_and(|u| u.stride == 1) => {
                        let byte = self.s.m.bin(c, Bin::Add, index, off);
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([byte, iu]);
                    }
                    Some(index) => {
                        let stride = used.map_or(0, |u| u.stride);
                        if stride < 4 || !stride.is_multiple_of(4) {
                            return Err("a structured buffer of unknown stride");
                        }
                        args.push(self.handle(site, src, false, (12 | u, stride))?);
                        args.extend([index, off]);
                    }
                    None => {
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([off, iu]);
                    }
                }
                args.extend(&vals);
                args.resize(3 + 4, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            if index.is_some() {
                return Err("a typed-format load by index");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            let mut xs = self.format_load(h, off, f, count)?;
            if d16 {
                xs = self.d16_channels(f, xs)?;
            }
            for (k, x) in xs.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let half_view = typed && !store && self.half_view_info.sites.contains(&site);
        if half_view {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            let index_v = index.unwrap_or(self.s.m.i32(0));
            // INVARIANT (#160, #207): Only fetch `index + VKBACK_RAW_VIEWS` as `bufferLoad.i32`
            // when `VIEW_RAW_TWIN` is set in `SLOT_STRIDES` (`R16*_{FLOAT,UINT,SINT}`); for
            // `R16*_{UNORM,SNORM}` and other normalized/float formats, branch to `bufferLoad.f32`
            // (+ `legacyF32ToF16` for `d16`) so hardware normalization is preserved.
            // INVARIANT (#207): Coherent `s_barrier` typed `R16*_{FLOAT,UINT,SINT}` UAV loads
            // route through binding-5 `rawBufferLoad.f32` (`RWByteAddressBuffer`) instead of
            // texel `bufferLoad.i32`, bypassing RADV's typed texel L0/L1 barrier hazard.
            let coherent_word = if uav && self.is_coherent(src) {
                self.slot_word(src, true)?
            } else {
                None
            };
            if let Some(has_twin) = self.raw_twin_view(src)? {
                let n_out = if d16 { count.div_ceil(2) } else { count } as usize;
                let (then_blk, else_blk, join_blk) =
                    (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(self.cur, Term::CondBr(has_twin, then_blk, else_blk));

                let mut incoming: Vec<Vec<(V, usize)>> = vec![Vec::with_capacity(4); n_out];

                self.cur = then_blk;
                if let Some(word) = coherent_word {
                    self.emit_coherent_raw_half_load(
                        site,
                        src,
                        u,
                        word,
                        index_v,
                        iu,
                        count,
                        d16,
                        join_blk,
                        &mut incoming,
                    )?;
                } else {
                    let h_twin = self.handle_with_twin(site, src, false, (10 | u, 0x405), true)?;
                    let r_i32 = self.s.op(
                        self.cur,
                        "bufferLoad.i32",
                        Attr::ReadOnly,
                        self.s.t.res_ret_i32,
                        68,
                        &[h_twin, index_v, iu],
                    );
                    for (k, val) in self
                        .unpack_typed_load(r_i32, count, d16, true, true)
                        .into_iter()
                        .enumerate()
                    {
                        incoming[k].push((val, self.cur));
                    }
                    self.s.m.terminate(self.cur, Term::Br(join_blk));
                }

                self.cur = else_blk;
                // INVARIANT (#207): preserve integer VkBufferView type match on R32_UINT/R32_SINT
                // when VIEW_RAW_TWIN == 0 and convert float/norm via legacyF32ToF16 for UnpackHalf2x16.
                if let Some((int, signed)) = self.integer_view(src)? {
                    self.emit_typed_load_int_branch(
                        site,
                        src,
                        u,
                        index_v,
                        iu,
                        count,
                        d16,
                        true,
                        int,
                        signed,
                        join_blk,
                        &mut incoming,
                    )?;
                } else {
                    let h_f32 = self.handle(site, src, false, (10 | u, 0x409))?;
                    let r_f32 = self.s.op(
                        self.cur,
                        "bufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        68,
                        &[h_f32, index_v, iu],
                    );
                    for (k, val) in self
                        .unpack_typed_load(r_f32, count, d16, false, true)
                        .into_iter()
                        .enumerate()
                    {
                        incoming[k].push((val, self.cur));
                    }
                    self.s.m.terminate(self.cur, Term::Br(join_blk));
                }

                self.cur = join_blk;
                for (k, inc) in incoming.into_iter().enumerate() {
                    let phi = self.s.m.phi(join_blk, self.s.t.i32);
                    self.s.m.set_phi(phi, inc);
                    self.write(inst, Reg::V(reg + k as u8), phi, guard);
                }
                return Ok(());
            }
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let index = index.unwrap_or(self.s.m.i32(0));
            if half_view {
                let h = self.handle_with_twin(site, src, false, (10 | u, 0x405), true)?;
                self.s.op(
                    c,
                    "bufferLoad.i32",
                    Attr::ReadOnly,
                    self.s.t.res_ret_i32,
                    68,
                    &[h, index, iu],
                )
            } else if let Some((int, signed)) = self.integer_view(src)? {
                // INVARIANT (#207): Branch typed buffer loads (`d16` and `!d16`) to
                // `bufferLoad.i32` on integer views (`0x404` SINT / `0x405` UINT) vs
                // `bufferLoad.f32` (`0x409`) so `OpTypeImage` matches Vulkan integer `VkBufferView`s.
                let regs = if d16 { count.div_ceil(2) } else { count } as usize;
                let blk_done = self.s.m.new_block();
                let mut incoming: Vec<Vec<(V, usize)>> = vec![Vec::with_capacity(3); regs];
                self.emit_typed_load_int_branch(
                    site,
                    src,
                    u,
                    index,
                    iu,
                    count,
                    d16,
                    false,
                    int,
                    signed,
                    blk_done,
                    &mut incoming,
                )?;
                self.cur = blk_done;
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                for (k, inc) in incoming.into_iter().enumerate() {
                    let phi = self.s.m.phi(blk_done, self.s.t.i32);
                    self.s.m.set_phi(phi, inc);
                    self.write(inst, Reg::V(reg + k as u8), phi, guard);
                }
                return Ok(());
            } else {
                let h = self.handle(site, src, false, (10 | u, 0x409))?;
                self.s.op(
                    c,
                    "bufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    68,
                    &[h, index, iu],
                )
            }
        } else {
            let mask = self.s.m.i8((1u8 << count) - 1);
            let align = self.s.m.i32(4);
            match index {
                // A raw buffer (stride 1) read by index: the index is the byte.
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    let byte = self.s.m.bin(c, Bin::Add, index, off);
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, byte, iu, mask, align],
                    )
                }
                Some(index) => {
                    let stride = used.map_or(0, |u| u.stride);
                    if stride < 4 || !stride.is_multiple_of(4) {
                        return Err("a structured buffer of unknown stride");
                    }
                    let h = self.handle(site, src, false, (12 | u, stride))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, index, off, mask, align],
                    )
                }
                None => {
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, off, iu, mask, align],
                    )
                }
            }
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        let vals = self.unpack_typed_load(r, count, d16, half_view, half_view);
        for (k, x) in vals.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Branches a typed `buffer_store_format_*` across `blk_sint` (`0x404`, `bufferStore.i32`),
    /// `blk_uint` (`0x405`, `bufferStore.i32`), and `blk_f32` (`0x409`, `bufferStore.f32`)
    /// so `OpTypeImage` matches integer `VkBufferView`s for both `d16` and `!d16` stores.
    #[allow(clippy::too_many_arguments)]
    fn emit_typed_store_int_branch(
        &mut self,
        site: Site,
        src: &Source,
        u: u32,
        elem: V,
        iu: V,
        guard: Option<V>,
        int: V,
        signed: V,
        vals_sint: &[V],
        vals_uint: &[V],
        vals_f32: &[V],
    ) -> Result<(), Why> {
        let at = self.begin_guarded(guard);
        let (blk_int, blk_sint, blk_uint, blk_f32, blk_done) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(self.cur, Term::CondBr(int, blk_int, blk_f32));
        self.s.m.terminate(blk_int, Term::CondBr(signed, blk_sint, blk_uint));
        let void = self.s.t.void;
        for (blk, component, is_int, branch_vals) in [
            (blk_sint, 0x404u32, true, vals_sint),
            (blk_uint, 0x405u32, true, vals_uint),
            (blk_f32, 0x409u32, false, vals_f32),
        ] {
            self.cur = blk;
            let h = self.handle(site, src, false, (10 | u, component))?;
            let pad = if is_int { self.s.m.i32(0) } else { self.s.m.f32(0) };
            let mut branch_args = vec![h, elem, iu];
            branch_args.extend_from_slice(branch_vals);
            branch_args.resize(3 + 4, pad);
            branch_args.push(self.s.m.i8(0xF));
            let store_name = if is_int {
                "bufferStore.i32"
            } else {
                "bufferStore.f32"
            };
            self.s.op(self.cur, store_name, Attr::NoUnwind, void, 69, &branch_args);
            self.s.m.terminate(self.cur, Term::Br(blk_done));
        }
        self.cur = blk_done;
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Emits a 3-way `(blk_sint, blk_uint, blk_f32)` typed buffer load branch for `(int, signed)`
    /// starting from `self.cur`, appending `(val, pred_blk)` for each result channel into
    /// `incoming`, and terminating each branch with `Br(join_blk)`.
    #[allow(clippy::too_many_arguments)]
    fn emit_typed_load_int_branch(
        &mut self,
        site: Site,
        src: &Source,
        u: u32,
        index: V,
        iu: V,
        count: u32,
        d16: bool,
        half_view: bool,
        int: V,
        signed: V,
        join_blk: usize,
        incoming: &mut [Vec<(V, usize)>],
    ) -> Result<(), Why> {
        let (blk_int, blk_sint, blk_uint, blk_f32) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(self.cur, Term::CondBr(int, blk_int, blk_f32));
        self.s.m.terminate(blk_int, Term::CondBr(signed, blk_sint, blk_uint));
        for (blk, component, is_int) in [
            (blk_sint, 0x404u32, true),
            (blk_uint, 0x405u32, true),
            (blk_f32, 0x409u32, false),
        ] {
            self.cur = blk;
            let h = self.handle(site, src, false, (10 | u, component))?;
            let (name, ret_ty) = if is_int {
                ("bufferLoad.i32", self.s.t.res_ret_i32)
            } else {
                ("bufferLoad.f32", self.s.t.res_ret)
            };
            let r = self.s.op(self.cur, name, Attr::ReadOnly, ret_ty, 68, &[h, index, iu]);
            let vals = self.unpack_typed_load(r, count, d16, is_int, half_view);
            for (k, val) in vals.into_iter().enumerate() {
                incoming[k].push((val, self.cur));
            }
            self.s.m.terminate(self.cur, Term::Br(join_blk));
        }
        Ok(())
    }

    /// Extracts `count` typed-buffer load channels from `r` in `self.cur`, packing pairs
    /// into 16-bit halves when `d16` and converting `f32` channels via `legacyF32ToF16`
    /// (`d16` or `half_view`) or `as_int` (`!d16 && !half_view`).
    fn unpack_typed_load(
        &mut self,
        r: V,
        count: u32,
        d16: bool,
        is_int: bool,
        half_view: bool,
    ) -> Vec<V> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        if d16 {
            let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
            (0..count.div_ceil(2))
                .map(|k| {
                    let mut x = None;
                    for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                        let f = self.s.m.extract(c, r, ch);
                        let h = if is_int {
                            self.s.m.bin(c, Bin::And, f, low)
                        } else {
                            self.s
                                .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
                        };
                        x = Some(match x {
                            Some(hi) => {
                                let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                                self.s.m.bin(c, Bin::Or, h, hi)
                            }
                            None => h,
                        });
                    }
                    x.expect("a channel")
                })
                .collect()
        } else {
            (0..count)
                .map(|k| {
                    let f = self.s.m.extract(c, r, k);
                    if is_int {
                        f
                    } else if half_view {
                        self.s
                            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
                    } else {
                        self.as_int(f)
                    }
                })
                .collect()
        }
    }

    /// Reads a coherent `VIEW_RAW_TWIN` typed buffer UAV via `rawBufferLoad.f32` on binding 5
    /// (`RWByteAddressBuffer`) instead of texel `bufferLoad.i32`, avoiding RADV's texel L0/L1
    /// coherency hazard across `s_barrier` in compute shaders.
    #[allow(clippy::too_many_arguments)]
    fn emit_coherent_raw_half_load(
        &mut self,
        site: Site,
        src: &Source,
        u: u32,
        word: V,
        index: V,
        iu: V,
        count: u32,
        d16: bool,
        join_blk: usize,
        incoming: &mut [Vec<(V, usize)>],
    ) -> Result<(), Why> {
        let c = self.cur;
        let stride_mask = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
        let elem_bytes = self.s.m.bin(c, Bin::And, word, stride_mask);
        let byte_off = self.s.m.bin(c, Bin::Mul, index, elem_bytes);
        let k3 = self.s.m.i32(3);
        let within = self.s.m.bin(c, Bin::And, byte_off, k3);
        let aligned = self.s.m.bin(c, Bin::Sub, byte_off, within);
        let h_raw = self.handle(site, src, false, (11 | u, 0))?;
        let mask = self.s.m.i8(if count <= 2 { 1 } else { 3 });
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h_raw, aligned, iu, mask, align],
        );
        let raw0 = self.s.m.extract(c, r, 0);
        let dw0 = self.as_int(raw0);
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        if count == 1 {
            // R16_* elements (stride 2) can land at byte_off = 4k + 2; extract the active half.
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let shifted = self.s.m.bin(c, Bin::LShr, dw0, shift);
            let ch0 = self.s.m.bin(c, Bin::And, shifted, low);
            incoming[0].push((ch0, c));
        } else {
            let dw1 = if count >= 3 {
                let raw1 = self.s.m.extract(c, r, 1);
                Some(self.as_int(raw1))
            } else {
                None
            };
            if d16 {
                incoming[0].push((dw0, c));
                if count == 3 {
                    let ch2 = self.s.m.bin(c, Bin::And, dw1.expect("dw1"), low);
                    incoming[1].push((ch2, c));
                } else if count == 4 {
                    incoming[1].push((dw1.expect("dw1"), c));
                }
            } else {
                let lo0 = self.s.m.bin(c, Bin::And, dw0, low);
                incoming[0].push((lo0, c));
                if count >= 2 {
                    let hi0 = self.s.m.bin(c, Bin::LShr, dw0, k16);
                    incoming[1].push((hi0, c));
                }
                if let Some(dw1) = dw1 {
                    let lo1 = self.s.m.bin(c, Bin::And, dw1, low);
                    incoming[2].push((lo1, c));
                    if count >= 4 {
                        let hi1 = self.s.m.bin(c, Bin::LShr, dw1, k16);
                        incoming[3].push((hi1, c));
                    }
                }
            }
        }
        self.s.m.terminate(c, Term::Br(join_blk));
        Ok(())
    }
}

//! Image sample, load, store, atomic, and cube-array coordinate lowering.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let sampler = self.descriptors.get(&((b, i), true)).copied();
        if let Some(Source::Phi { block, args }) = sampler
            && let [first @ Source::Constant(_), second @ Source::Constant(_)] = args.as_slice()
            && let [left, right] = self.x.p.blocks[*block].preds.as_slice()
        {
            // Immediate samplers are separate static bindings. Sample both with
            // the original derivatives, then select the texel on the same edge
            // that supplied the console's sampler.
            if self.block[*left].is_none() {
                return self.image_with_sampler(inst, b, i, Some(second));
            }
            if self.block[*right].is_none() {
                return self.image_with_sampler(inst, b, i, Some(first));
            }
            let edge = |pred: usize| {
                self.edges.get(&(pred, *block)).copied().or(self.tail[pred])
                    .ok_or("a sampler choice with an unfinished predecessor")
            };
            let (left, right) = (edge(*left)?, edge(*right)?);
            let join = self.block[*block].ok_or("a sampler choice without a host block")?;
            let chosen = self.s.m.phi(join, self.s.t.i1);
            let (yes, no) = (self.s.m.bool(true), self.s.m.bool(false));
            self.s.m.set_phi(chosen, vec![(yes, left), (no, right)]);
            self.image_with_sampler(inst, b, i, Some(first))?;
            let left = inst.writes.iter()
                .map(|&(_, v)| self.i32_of(v))
                .collect::<Result<Vec<_>, _>>()?;
            self.image_with_sampler(inst, b, i, Some(second))?;
            for (&(_, v), a) in inst.writes.iter().zip(left) {
                let b = self.i32_of(v)?;
                let result = self.s.m.select(self.cur, chosen, a, b);
                self.vals.insert(v, Val::I32(result));
            }
            return Ok(());
        }
        self.image_with_sampler(inst, b, i, sampler)
    }

    pub(super) fn image_with_sampler(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        sampler: Option<&Source>,
    ) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.effect_guard(b, i)?;
        let c = self.cur;
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let is_cube_array = *dim == 3
            && !*a16
            && (name.starts_with("image_sample") || name.starts_with("image_gather"))
            && {
                let offset_word = name.ends_with("_o");
                let cmp = name.starts_with("image_sample_c");
                let first = usize::from(offset_word)
                    + usize::from(name.starts_with("image_sample_b"))
                    + usize::from(cmp);
                let deriv_regs = usize::from(matches!(
                    name,
                    "image_sample_d" | "image_sample_d_cl"
                )) * 2;
                let face_at = first + 2 * deriv_regs + 2;
                regs.get(face_at)
                    .and_then(|&r| inst.read(Reg::V(r)))
                    .is_some_and(|v| self.is_cube_array_face(v, 4))
            };
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only; CubeArray (`kind = 9`) when `face = 8 * slice + face_id`.
            3 if is_cube_array => (9, 3),
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (5, 3)
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
        let addr_u32 = |l: &mut Self, reg_idx: usize| -> Result<V, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.i32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<V, Why> {
            let x = addr_u32(l, base_reg + if *a16 { k / 2 } else { k })?;
            if !*a16 {
                return Ok(x);
            }
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> { addr_packed(l, 0, k) };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let is_coherent_load = matches!(
            src,
            Source::Loaded { load, first } if self.coherent_loads.contains(&(*load, *first))
        );
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav)
            || is_coherent_load;
        // A UAV inside an ordered section is a rasterizer ordered view.
        let ordered = uav && self.ordered.contains(&site);
        if ordered {
            self.s.flags |= flags::ROVS;
        }
        let rov = if ordered { 0x2000 } else { 0 };
        // INVARIANT (#207): Propagate `find_coherent` `0x4000` flag to cross-barrier image UAVs.
        let coh = if uav && self.is_coherent(src) { 0x4000 } else { 0 };
        let props = (kind | if uav { 0x1000 } else { 0 } | rov | coh, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // GLC returns the old value. DXIL implements subtraction by adding
            // the two's complement of the operand at the same width.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            // 16-bit coordinates (a16) are read as `addr_val` reads them.
            if *d16 {
                return Err("a 16-bit image atomic");
            }
            // Compare-exchange consumes a replacement followed by a comparand.
            let compare = code == u32::MAX;
            let wide = match (compare, *dmask) {
                (false, 1) | (true, 3) => false,
                (false, 3) | (true, 15) => true,
                _ => return Err("an image atomic data mask"),
            };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let width = if wide { 2 } else { 1 };
            let vals = self.vgprs(inst, data, if compare { 2 * width } else { width })?;
            let (ty, component) = if wide {
                self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
                (self.s.m.int(64), 0x107) // one uint64_t in an R32G32_UINT view
            } else {
                (self.s.t.i32, 0x105)
            };
            let original = if wide {
                self.join64(vals[0], vals[1])
            } else {
                vals[0]
            };
            let value = if op == "sub" {
                let zero = self.s.m.int_const(ty, 0);
                self.s.m.bin(c, Bin::Sub, zero, original)
            } else {
                original
            };
            let h = self.handle(site, src, false, (kind | 0x1000 | rov | coh, component))?;
            let mut args = vec![h];
            let (intrinsic, opcode) = if compare {
                let comparand = if wide {
                    self.join64(vals[2], vals[3])
                } else {
                    vals[1]
                };
                args.extend(cs);
                args.extend([comparand, value]);
                let intrinsic = if wide {
                    "atomicCompareExchange.i64"
                } else {
                    "atomicCompareExchange.i32"
                };
                (intrinsic, 79)
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                (
                    if wide {
                        "atomicBinOp.i64"
                    } else {
                        "atomicBinOp.i32"
                    },
                    78,
                )
            };
            let at = self.begin_guarded(guard);
            let r = self
                .s
                .op(self.cur, intrinsic, Attr::NoUnwind, ty, opcode, &args);
            if cache.glc {
                let old = self.end_guarded(at, &[(r, original)])[0];
                if wide {
                    let (lo, hi) = self.split64(old);
                    self.write(inst, Reg::V(reg), lo, None);
                    self.write(inst, Reg::V(reg + 1), hi, None);
                } else {
                    self.write(inst, Reg::V(reg), old, None);
                }
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if store {
            if name != "image_store" {
                return Err("an image store to a mip level");
            }
            // shortcut: stores are taken to write all four channels of a
            // float format (the console converts by the view's format).
            // One channel goes into a view the program also counts in.
            let counter = *dmask == 1 && self.is_counter(src);
            if *dmask != 0xF && !counter {
                return Err("an image store of some channels");
            }
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            if counter {
                let v = inst.read(Reg::V(reg)).ok_or("image store data")?;
                let x = self.i32_of(v)?;
                // A 16-bit integer, extended by the view's sign: the same
                // number either way only if it is known to be small.
                if *d16 && !self.s.m.int_k(x).is_some_and(|(_, k)| k < 0x8000) {
                    return Err("a 16-bit image store of one channel");
                }
                let h = self.handle(site, src, false, (kind | 0x1000 | rov | coh, 0x105))?;
                let at = self.begin_guarded(guard);
                // All four channels are written (the validator wants them
                // all): the view has the first alone.
                let mut args = vec![h];
                args.extend(cs);
                args.extend([x; 4]);
                args.push(self.s.m.i8(0xF));
                let void = self.s.t.void;
                self.s.op(
                    self.cur,
                    "textureStore.i32",
                    Attr::NoUnwind,
                    void,
                    67,
                    &args,
                );
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let src_int = if *d16 { self.integer_view(src)? } else { None };
            let mut vals = Vec::new();
            for k in 0..4u8 {
                // d16: two f16 or integer channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals.push(if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    if let Some((int, signed)) = src_int {
                        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
                        let zero_ext = self.s.m.bin(self.cur, Bin::And, x, low);
                        let up = self.s.m.bin(self.cur, Bin::Shl, x, k16);
                        let sign_ext = self.s.m.bin(self.cur, Bin::AShr, up, k16);
                        let n = self.s.m.select(self.cur, signed, sign_ext, zero_ext);
                        let wf = self.as_int(f);
                        let w = self.s.m.select(self.cur, int, n, wf);
                        self.as_float(w)
                    } else {
                        f
                    }
                } else {
                    self.float_of(v)?
                });
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let has_cl = name.ends_with("_cl");
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => (62, true),
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            let mip = if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        // #146, #207: For `image_load` / `image_load_mip` whose consumers strictly
        // treat the loaded dwords as integers (no float ops), declare ElementType::U32
        // (0x405) and emit `textureLoad.i32` so Vulkan integer image views match OpTypeImage.
        let int_tex_load = op == 66 && !uav && self.image_load_is_integer(inst);
        let props = if int_tex_load { (props.0, 0x405) } else { props };
        let h = self.handle(site, src, false, props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        // A gather at a named level, done as four texel reads (below).
        let mut gathered: Option<[V; 4]> = None;
        let r = if sample {
            let ss = sampler.ok_or("an untracked sampler")?;
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let mut sampler_choice: Option<(V, Vec<u32>)> = None;
            let sh = match ss {
                Source::Phi { block, args } => {
                    match self.sampler_phi_choice(*block, args, cmp, 8) {
                        Ok((None, regs)) => self.s.sampler_handle(self.cur, regs[0]),
                        Ok((Some(idx), regs)) => {
                            let first = self.s.sampler_handle(self.cur, regs[0]);
                            sampler_choice = Some((idx, regs));
                            first
                        }
                        Err(_) => {
                            self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?
                        }
                    }
                }
                _ => self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?,
            };
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only).
            let offset_word = name.ends_with("_o");
            let first = usize::from(offset_word)
                + usize::from(name.starts_with("image_sample_b"))
                + usize::from(cmp);
            // Coordinates the size divides (not the array slice); explicit
            // gradients (x then y) come before the coordinates.
            let spatial = coords - usize::from(kind == 6 || kind == 7);
            // A cube's gradients are the two of its face coordinates.
            let cube = kind == 5 || kind == 9;
            let grads = if cube { 2 } else { spatial };
            let deriv_regs = if op == 63 {
                if *a16 {
                    grads.div_ceil(2)
                } else {
                    grads
                }
            } else {
                0
            };
            let coord_base = first + 2 * deriv_regs;
            let mut cs = vec![fu; 4];
            // With a16, sampling coordinates, gradients, LOD and clamp are f16.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    let f = l.s.t.f32;
                    l.s.op(l.cur, "legacyF16ToF32", Attr::ReadNone, f, 131, &[x])
                } else {
                    l.as_float(x)
                }
            };
            if cube && (*unorm || op == 81) {
                return Err("a cube sample with texel coordinates or a level query");
            }
            // A level query takes no array slice (the code may pass anything
            // there, e.g. an unwritten register; DXIL wants it undefined).
            let read = if op == 81 { spatial } else { coords };
            for (k, slot) in cs.iter_mut().enumerate().take(read) {
                let x = addr_packed(self, coord_base, k)?;
                *slot = to_float(self, x);
            }
            if cube {
                let (dir, slice) = self.cube_direction(cs[0], cs[1], cs[2]);
                cs[..3].copy_from_slice(&dir);
                if kind == 9 {
                    cs[3] = slice;
                }
            }
            if *unorm {
                // Texel coordinates: divided by the size of level 0.
                let i32t = self.s.t.i32;
                let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                let z = self.s.m.i32(0);
                let d = self
                    .s
                    .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                    let n = self.s.m.extract(c, d, k as u32);
                    let n = self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32);
                    *slot = self.s.m.bin(c, Bin::SDiv, *slot, n);
                }
            }
            if op == 81 {
                // The clamped then the unclamped level of detail. An array's
                // slice is not part of the coordinates here: the host's
                // `calculateLOD` wants it undef (a 2D array's third
                // coordinate, a 1D array's second and third).
                let (x0, x1, x2) = match kind {
                    6 => (cs[0], fu, fu),
                    7 => (cs[0], cs[1], fu),
                    _ => (cs[0], cs[1], cs[2]),
                };
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                let f32t = self.s.t.f32;
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, x0, x1, x2, clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            let offsets = if cube {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            if offset_word && offsets > 0 {
                let w = addr_val(self, 0)?;
                for (k, at) in [(0, 26), (1, 18)].into_iter().take(offsets.min(2)) {
                    // Bits at..at+5 sign-extended: shift up, then down.
                    let left = self.s.m.i32(at);
                    let t = self.s.m.bin(c, Bin::Shl, w, left);
                    let k26 = self.s.m.i32(26);
                    os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                }
            }
            let mut args = vec![h, sh];
            args.extend(&cs);
            let clamp = if has_cl {
                let x = addr_packed(self, coord_base, coords)?;
                to_float(self, x)
            } else {
                fu
            };
            let call_sample = |l: &mut Self,
                                   intrinsic: &str,
                                   opcode: u32,
                                   args: &[V],
                                   gathered: &mut Option<[V; 4]>|
             -> V {
                let Some((idx, ref regs)) = sampler_choice else {
                    return l
                        .s
                        .op(c, intrinsic, Attr::ReadOnly, l.s.t.res_ret, opcode, args);
                };
                let merge = l.s.m.new_block();
                let mut cur_test = c;
                let mut per_ch: [Vec<(V, usize)>; 4] = Default::default();
                let mut last_r = args[0];
                for (i, &reg) in regs.iter().enumerate() {
                    let arm = if i + 1 == regs.len() {
                        cur_test
                    } else {
                        let arm = l.s.m.new_block();
                        let next = l.s.m.new_block();
                        let k = l.s.m.i32(i as u32);
                        let cond = l.s.m.cmp(cur_test, pred::EQ, idx, k);
                        l.s.m.terminate(cur_test, Term::CondBr(cond, arm, next));
                        cur_test = next;
                        arm
                    };
                    let mut arm_args = args.to_vec();
                    arm_args[1] = l.s.sampler_handle(arm, reg);
                    let r_i = l.s.op(
                        arm,
                        intrinsic,
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        opcode,
                        &arm_args,
                    );
                    for (ch, slot) in per_ch.iter_mut().enumerate() {
                        let v = l.s.m.extract(arm, r_i, ch as u32);
                        slot.push((v, arm));
                    }
                    l.s.m.terminate(arm, Term::Br(merge));
                    last_r = r_i;
                }
                let mut phis = [fu; 4];
                for (ch, incoming) in per_ch.into_iter().enumerate() {
                    let phi = l.s.m.phi(merge, l.s.t.f32);
                    l.s.m.set_phi(phi, incoming);
                    phis[ch] = phi;
                }
                *gathered = Some(phis);
                l.cur = merge;
                last_r
            };
            match op {
                // Outside a pixel shader there are no screen derivatives:
                // the validator refuses `sample` there ("features
                // incompatible with the shader stage": 730 compute programs,
                // among them the G-buffer resolves and the sky), and what a
                // driver does with it is its own affair.
                // shortcut: such a sample reads level 0 (a bias: that
                // level). The console takes derivatives from neighbouring
                // lanes there; compute them from the lanes if a resolve
                // shows the wrong mip.
                60 if !self.s.pixel => {
                    args.extend(&os);
                    args.push(self.s.m.f32(0));
                    call_sample(self, "sampleLevel.f32", 62, &args, &mut gathered)
                }
                60 => {
                    if offset_word {
                        // DXIL wants immediate offsets in -8..=7 here; the
                        // console's are 6-bit and may be computed. A
                        // constant word in range becomes immediates
                        // (upstream PR #634); anything else keeps the
                        // offsets computed above (upstream refuses those).
                        let w = addr_val(self, 0)?;
                        if let Some(w) = self.s.m.int_value(w) {
                            let w = w as u32;
                            let field = |k: usize| {
                                let x = (w >> (8 * k) & 0x3F) as i32;
                                if x >= 32 { x - 64 } else { x }
                            };
                            let n = offsets.min(2);
                            if (0..n).all(|k| (-8..=7).contains(&field(k))) {
                                for (k, o) in os.iter_mut().enumerate().take(n) {
                                    *o = self.s.m.i32(field(k) as u32);
                                }
                            }
                        }
                    }
                    args.extend(&os);
                    args.push(clamp);
                    call_sample(self, "sample.f32", 60, &args, &mut gathered)
                }
                61 => {
                    // With a16 the bias is an f16 in the low half of its
                    // word (the word is whole, the value is not).
                    let bias = addr_u32(self, usize::from(offset_word))?;
                    let bias = if *a16 {
                        let low = self.s.m.i32(0xFFFF);
                        let bias = self.s.m.bin(c, Bin::And, bias, low);
                        to_float(self, bias)
                    } else {
                        self.as_float(bias)
                    };
                    args.extend(&os);
                    if self.s.pixel {
                        args.extend([bias, clamp]);
                        call_sample(self, "sampleBias.f32", 61, &args, &mut gathered)
                    } else {
                        // As above: the bias is the level.
                        args.push(bias);
                        call_sample(self, "sampleLevel.f32", 62, &args, &mut gathered)
                    }
                }
                63 if cube => {
                    // A cube with explicit gradients: the host wants them
                    // as changes of the direction, the console gives the
                    // changes of the face coordinates (the face is one
                    // unit wide). The level they select is taken from the
                    // longer of the two, in texels, and sampled directly.
                    // shortcut: no anisotropic filtering for these samples
                    // (the longer axis alone decides the level).
                    let mut len = [fu; 2];
                    for (axis, slot) in len.iter_mut().enumerate() {
                        let mut sum = self.s.m.f32(0);
                        for k in 0..2 {
                            let x = addr_packed(self, first + axis * deriv_regs, k)?;
                            let x = to_float(self, x);
                            let sq = self.s.m.bin(c, Bin::Mul, x, x);
                            sum = self.s.m.bin(c, Bin::Add, sum, sq);
                        }
                        *slot = self.unary(24, sum); // square root
                    }
                    let longer = self.binary(35, len[0], len[1]); // maximum
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let width = self.s.m.extract(c, d, 0);
                    let width = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
                    let texels = self.s.m.bin(c, Bin::Mul, longer, width);
                    // DXIL's logarithm is the one to base 2 (it was taken for
                    // the natural one: every level came out 1.44 times too
                    // high; upstream bit-insert order). A length of 0 gives
                    // minus infinity, which the sampler clamps to level 0.
                    // SampleLevel takes no clamp: the instruction's least
                    // level is applied here.
                    let lod = self.unary(23, texels);
                    let lod = if has_cl { self.binary(35, lod, clamp) } else { lod };
                    args.extend(&os);
                    args.push(lod);
                    call_sample(self, "sampleLevel.f32", 62, &args, &mut gathered)
                }
                63 => {
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_packed(self, first, k)?;
                        g[k] = to_float(self, x);
                        let y = addr_packed(self, first + deriv_regs, k)?;
                        g[3 + k] = to_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    call_sample(self, "sampleGrad.f32", 63, &args, &mut gathered)
                }
                64 | 65 => {
                    let reference = addr_u32(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let name = if op == 64 {
                        args.push(clamp);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    call_sample(self, name, op, &args, &mut gathered)
                }
                62 => {
                    let lod = if name == "image_sample_l" {
                        let x = addr_packed(self, coord_base, coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    call_sample(self, "sampleLevel.f32", 62, &args, &mut gathered)
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if matches!(name, "image_gather4_l" | "image_gather4_l_o")
                        && coords == 2
                        && spatial == 2
                    {
                        // The host's gather has no level: it read level 0
                        // where the title names one (the depth pyramid its
                        // occlusion tests read: most of the world was
                        // culled against the wrong depths). The four texels
                        // are read at the level instead, in the gather's
                        // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
                        // With an offset too (`image_gather4_l_o`): the
                        // offset is in texels of that level.
                        // The title's meshlet culling takes a 4x4 block of
                        // the pyramid as one gather and three offset ones
                        // ((2,0), (0,2), (2,2)); the three read level 0,
                        // two texels beside the first one's place, so a
                        // meshlet three or four texels wide was tested
                        // against a quarter of what it covers.
                        // shortcut: the level is rounded to a whole one and
                        // coordinates past the edge are clamped, whatever
                        // the sampler says.
                        let lod = addr_packed(self, coord_base, coords)?;
                        let lod = to_float(self, lod);
                        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
                        let zero = self.s.m.f32(0);
                        let lod = self.binary(35, lod, zero); // maximum
                        let lod = self.unary(26, lod); // round to nearest
                        let mip = self.s.m.cast(c, Cast::FpToUi, lod, i32t);
                        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                        let d = self
                            .s
                            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let (mut lo, mut hi) = ([iu; 2], [iu; 2]);
                        for k in 0..2 {
                            let n = self.s.m.extract(c, d, k as u32);
                            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
                            let last = self.s.m.bin(c, Bin::Sub, n, one);
                            let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
                            let t = self.s.m.bin(c, Bin::Sub, t, half);
                            let first = self.unary(27, t); // round down
                            // The offset word's field (0 without one).
                            let by = self.s.m.cast(c, Cast::SiToFp, os[k], f32t);
                            let first = self.s.m.bin(c, Bin::Add, first, by);
                            let next = self.s.m.bin(c, Bin::Add, first, one);
                            for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                                let x = self.binary(35, x, zero); // maximum
                                let x = self.binary(36, x, last); // minimum
                                *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
                            }
                        }
                        let ch = dmask.trailing_zeros();
                        let mut g = [fu; 4];
                        let mut read = None;
                        let texels = [(lo[0], hi[1]), (hi[0], hi[1]), (hi[0], lo[1]), (lo[0], lo[1])];
                        for (slot, (x, y)) in g.iter_mut().zip(texels) {
                            let r = self.s.op(
                                c,
                                "textureLoad.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                66,
                                &[h, mip, x, y, iu, iu, iu, iu],
                            );
                            *slot = self.s.m.extract(c, r, ch);
                            read = Some(r);
                        }
                        gathered = Some(g);
                        read.expect("four reads")
                    } else {
                        args.extend(&os[..2]);
                        args.push(self.s.m.i32(dmask.trailing_zeros()));
                        call_sample(self, "textureGather.f32", 73, &args, &mut gathered)
                    }
                }
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            if int_tex_load {
                self.s.op(
                    c,
                    "textureLoad.i32",
                    Attr::ReadOnly,
                    self.s.t.res_ret_i32,
                    66,
                    &args,
                )
            } else {
                self.s.op(
                    c,
                    "textureLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    66,
                    &args,
                )
            }
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let res_int = if *d16 { self.integer_view(src)? } else { None };
        let mut xs = Vec::new();
        for ch in channels {
            let x = match gathered {
                Some(g) => g[ch as usize],
                None => self.s.m.extract(c, r, ch),
            };
            xs.push(if *d16 {
                if int_tex_load {
                    let low = self.s.m.i32(0xFFFF);
                    self.s.m.bin(c, Bin::And, x, low)
                } else {
                    let i32t = self.s.t.i32;
                    let h16 = self
                        .s
                        .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[x]);
                    if let Some((int, _)) = res_int {
                        let bits = self.as_int(x);
                        let low = self.s.m.i32(0xFFFF);
                        let low = self.s.m.bin(c, Bin::And, bits, low);
                        self.s.m.select(c, int, low, h16)
                    } else {
                        h16
                    }
                }
            } else if int_tex_load {
                x
            } else {
                self.as_int(x)
            });
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Returns whether the face coordinate `Value` in an `SQ_RSRC_IMG_CUBE` MIMG instruction
    /// carries an array slice (`face = 8 * slice + face_id`) rather than a bare `v_cubeid_f32`
    /// or small literal constant (`0..=5`).
    pub(super) fn is_cube_array_face(&self, v: Value, depth: u32) -> bool {
        let Some(&db) = self.def_block.get(&v) else {
            return false;
        };
        let blk = &self.x.p.blocks[db];
        if let Some(phi) = blk.phis.iter().find(|p| p.value == v) {
            return depth > 0
                && phi
                    .args
                    .iter()
                    .any(|&a| self.is_cube_array_face(a, depth - 1));
        }
        let Some(def) = blk.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) else {
            return false;
        };
        if def.name() == "v_cubeid_f32" {
            return false;
        }
        if def.name() == "v_mov_b32"
            && let Fields::Valu(valu) = &def.fields
            && let Some(op) = valu.src.first()
        {
            match *op {
                Operand::Literal(bits) => return f32::from_bits(bits) >= 6.0,
                Operand::Const(k) => {
                    return crate::resource::inline(k)
                        .is_some_and(|bits| f32::from_bits(bits) >= 6.0);
                }
                Operand::Vector { reg, .. } if depth > 0 => {
                    if let Some(sv) = def.read(Reg::V(reg)) {
                        return self.is_cube_array_face(sv, depth - 1);
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// The direction and array slice a cube / cube-array sample's face coordinates stand for:
    /// the console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over `|v_cubema|`, plus 1.5)
    /// and the encoded face id (`v_cubeid + 8 * slice`), extracting `face & 7` for face
    /// selection and `(face >> 3)` (converted to `f32`) for the array slice coordinate.
    pub(super) fn cube_direction(&mut self, s: V, t: V, face: V) -> ([V; 3], V) {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, three) = (k(self, 2.0), k(self, 3.0));
        let u = self.s.m.bin(c, Bin::Mul, s, two);
        let u = self.s.m.bin(c, Bin::Sub, u, three);
        let v = self.s.m.bin(c, Bin::Mul, t, two);
        let v = self.s.m.bin(c, Bin::Sub, v, three);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let f_all = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        let k7 = self.s.m.i32(7);
        let f = self.s.m.bin(c, Bin::And, f_all, k7);
        let k3 = self.s.m.i32(3);
        let slice_i = self.s.m.bin(c, Bin::LShr, f_all, k3);
        let slice = self.s.m.cast(c, Cast::UiToFp, slice_i, self.s.t.f32);
        // Per face +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        let dir = table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.s.m.i32(n as u32);
                let is = self.s.m.cmp(c, pred::EQ, f, kn);
                r = self.s.m.select(c, is, x, r);
            }
            r
        });
        (dir, slice)
    }

}

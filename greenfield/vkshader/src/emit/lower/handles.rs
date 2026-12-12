//! Descriptor handle resolution, `slot_word`, sampler indices, and typed buffer format loads.
//!
//! The normalized channels of a typed load ([`unorm_channel`], [`snorm_channel`]) are free
//! functions of the [`Shader`] and the block, so `exact_tests` runs the very instructions
//! they emit for every code of every width; their quotient is [`norm_quotient_at`]: integer
//! division by default, two float multiplies under `BOXON_SHADER_OPT`'s
//! [`bitcode::opt::NORMDIV`] (#261). Both give the float nearest `a / (2^w - 1)`.

use super::*;

/// The bits of the float of an unsigned normalized channel `field` of `w` bits (`field`
/// zero-extended): `field / (2^w - 1)`, exactly 1.0 at the top code.
pub(super) fn unorm_channel(s: &mut Shader, c: usize, field: V, w: u32) -> V {
    let f32t = s.t.f32;
    let top = (1u64 << w) - 1;
    let q = if w <= 16 {
        let q = norm_quotient_at(s, c, field, w);
        s.m.cast(c, Cast::Bitcast, q, f32t)
    } else {
        let f = s.m.cast(c, Cast::UiToFp, field, f32t);
        let max = s.m.f32((top as f32).to_bits());
        s.m.bin(c, Bin::SDiv, f, max)
    };
    let (high, one) = (s.m.i32(top as u32), s.m.f32(1.0f32.to_bits()));
    let at_top = s.m.cmp(c, pred::EQ, field, high);
    let q = s.m.select(c, at_top, one, q);
    s.m.cast(c, Cast::Bitcast, q, s.t.i32)
}

/// The bits of the float of a signed normalized channel of `w` bits, `sv` its code
/// sign-extended: `sv / (2^(w-1) - 1)`, exactly 1.0 at the top code and -1.0 at the
/// lowest two.
pub(super) fn snorm_channel(s: &mut Shader, c: usize, sv: V, w: u32) -> V {
    let f32t = s.t.f32;
    let top = (1u32 << (w - 1)) - 1;
    let q = if w <= 17 {
        // The magnitude's quotient, signed (codes at and
        // below -top are -1.0 below).
        let (zero, sign) = (s.m.i32(0), s.m.i32(0x8000_0000));
        let neg = s.m.cmp(c, pred::SLT, sv, zero);
        let minus = s.m.bin(c, Bin::Sub, zero, sv);
        let m = s.m.select(c, neg, minus, sv);
        let q = norm_quotient_at(s, c, m, w - 1);
        let sign = s.m.select(c, neg, sign, zero);
        let q = s.m.bin(c, Bin::Or, q, sign);
        s.m.cast(c, Cast::Bitcast, q, f32t)
    } else {
        let f = s.m.cast(c, Cast::SiToFp, sv, f32t);
        let max = s.m.f32((top as f32).to_bits());
        s.m.bin(c, Bin::SDiv, f, max)
    };
    // The lowest value is -1.0 too, as is the one above it.
    let (high, one) = (s.m.i32(top), s.m.f32(1.0f32.to_bits()));
    let at_top = s.m.cmp(c, pred::SGE, sv, high);
    let q = s.m.select(c, at_top, one, q);
    let low = s.m.i32(top.wrapping_neg());
    let minus_one = s.m.f32((-1.0f32).to_bits());
    let at_bottom = s.m.cmp(c, pred::SLE, sv, low);
    let q = s.m.select(c, at_bottom, minus_one, q);
    s.m.cast(c, Cast::Bitcast, q, s.t.i32)
}

/// The bits of the float nearest `a / (2^w - 1)` for a code `0 <= a < 2^w - 1`, `w <= 16`
/// (the callers select the top codes' ±1.0 themselves): [`split_norm`] where
/// `BOXON_SHADER_OPT` asks for [`bitcode::opt::NORMDIV`], else [`norm_quotient_int`]. The
/// same bits either way (`exact_tests`).
pub(super) fn norm_quotient_at(s: &mut Shader, c: usize, a: V, w: u32) -> V {
    if shader_opt() & bitcode::opt::NORMDIV != 0 {
        return split_norm(s, c, a, w);
    }
    norm_quotient_int(s, c, a, w)
}

/// The bits of the float nearest `a / d`, `d = 2^w - 1`, for every code
/// `0 <= a <= d` of every width `1 <= w <= 16`, by two float multiplies
/// and an add ([`bitcode::opt::NORMDIV`], #261): no integer division.
///
/// `1 / d = 2^-w + 2^-w / d`: `a * 2^-w` is exact (`a` has at most 16
/// bits), and `a * lo`, `lo` the float nearest `2^-w / d`, is the rest to
/// within far less than half an ulp of the quotient. Their sum rounds to
/// the correctly rounded quotient for every such code, whether the host
/// fuses either multiply into the add or not, and `a / d` is never a tie
/// for `0 < a < d` (checked for all of them: `exact_tests`). The integer
/// `a` converts exactly (at most 2^16), and no operand or product is an f32
/// denormal (the smallest, `lo`, is above 2^-33), so flushing changes
/// nothing either.
// INVARIANT (#261): the two products stay apart. `a * (2^-w + lo)` is not
// the quotient (one rounding of the sum of the constants loses `lo`'s low
// bits); dxil-spirv marks these operations NoContraction, which also keeps
// a driver from factoring `a` out.
pub(super) fn split_norm(s: &mut Shader, c: usize, a: V, w: u32) -> V {
    let hi = 1.0 / f64::from(1u32 << w);
    let lo = (1.0 / f64::from((1u32 << w) - 1) - hi) as f32;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let a = s.m.cast(c, Cast::UiToFp, a, f32t);
    let (hi, lo) = (s.m.f32((hi as f32).to_bits()), s.m.f32(lo.to_bits()));
    let x = s.m.bin(c, Bin::Mul, a, hi);
    let y = s.m.bin(c, Bin::Mul, a, lo);
    let q = s.m.bin(c, Bin::Add, x, y);
    s.m.cast(c, Cast::Bitcast, q, i32t)
}

/// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes
/// `0 <= a < d` and `w <= 16`: what the console's buffer unit gives for
/// a normalized code. The host's division is not exact (the RX 6700 XT
/// returns 8-bit codes one ulp high and some 16-bit codes one ulp low),
/// and titles truncate `x * d` back to the code (a material index in a
/// vertex colour's alpha), which a quotient one ulp low turns into the
/// code below.
///
/// `Q = floor(a * 2^32 / d) = a * K + floor(a * r / d)` with `K =
/// floor(2^32 / d)` and `r = 2^32 mod d` (no division when `r` is 1:
/// widths dividing 32). `a / d` is never exact for `0 < a < d` (`d`
/// odd, `r` coprime to it), so `Q` rounds to 24 bits up exactly when
/// its highest dropped bit is set, and the result is that integer (at
/// most 2^24, so its conversion is exact on any host) scaled by a power
/// of two; `Q` itself when it fits, the quotient's further bits then
/// lying below half an ulp. That holds for every code of every width but
/// 11 and 12 (checked for all codes of widths 2 to 16), which take
/// [`exact_norm_at`]. The host's conversion of a larger integer is
/// not relied on: WARP rounds those above 2^31 otherwise.
fn norm_quotient_int(s: &mut Shader, c: usize, a: V, w: u32) -> V {
    if matches!(w, 11 | 12) {
        return exact_norm_at(s, c, a, w);
    }
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let k = |s: &mut Shader, v: u64| s.m.i32(v as u32);
    let (one, kv) = (k(s, 1), k(s, kk));
    let mut q = s.m.bin(c, Bin::Mul, a, kv);
    if r != 1 {
        let (rv, dv) = (k(s, r), k(s, d));
        let t = s.m.bin(c, Bin::Mul, a, rv);
        let more = s.m.bin(c, Bin::UDiv, t, dv);
        q = s.m.bin(c, Bin::Add, q, more);
    }
    // The bits to drop (1 to 8) from the exponent of `q >> 8`, which
    // converts exactly (fewer than 25 bits); none when `q` fits.
    let k8 = k(s, 8);
    let top = s.m.bin(c, Bin::LShr, q, k8);
    let top = s.m.cast(c, Cast::UiToFp, top, s.t.f32);
    let top = s.m.cast(c, Cast::Bitcast, top, s.t.i32);
    let k23 = k(s, 23);
    let e = s.m.bin(c, Bin::LShr, top, k23);
    let bias = k(s, 127 + 15);
    let shift = s.m.bin(c, Bin::Sub, e, bias);
    let (zero, b24) = (k(s, 0), k(s, 1 << 24));
    let fits = s.m.cmp(c, pred::IULT, q, b24);
    let shift = s.m.select(c, fits, zero, shift);
    // Rounded up when the highest dropped bit is set: `a / d` is never
    // exact, so a dropped half is more than half, never a tie.
    let up = s.m.bin(c, Bin::Shl, q, one);
    let up = s.m.bin(c, Bin::LShr, up, shift);
    let up = s.m.bin(c, Bin::And, up, one);
    let m = s.m.bin(c, Bin::LShr, q, shift);
    let m = s.m.bin(c, Bin::Add, m, up);
    // At most 2^24: exact as a float, and so its scale by 2^(shift - 32).
    let f = s.m.cast(c, Cast::UiToFp, m, s.t.f32);
    let b95 = k(s, 127 - 32);
    let scale = s.m.bin(c, Bin::Add, shift, b95);
    let scale = s.m.bin(c, Bin::Shl, scale, k23);
    let scale = s.m.cast(c, Cast::Bitcast, scale, s.t.f32);
    let f = s.m.bin(c, Bin::Mul, f, scale);
    s.m.cast(c, Cast::Bitcast, f, s.t.i32)
}

/// [`norm_quotient_int`] in integers only, for any width up to 16: `Q`
/// as there, 8 more bits when that leaves fewer than 25 (codes of wide
/// formats near 0), then rounded to 24 bits to nearest even with the
/// remainder as sticky bit, and assembled as float bits.
fn exact_norm_at(s: &mut Shader, c: usize, a: V, w: u32) -> V {
    let d = (1u64 << w) - 1;
    let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
    let k = |s: &mut Shader, v: u64| s.m.i32(v as u32);
    let (one, zero, dv, k8) = (k(s, 1), k(s, 0), k(s, d), k(s, 8));
    let kv = k(s, kk);
    let mut q = s.m.bin(c, Bin::Mul, a, kv);
    let mut rem = a;
    if r != 1 {
        let rv = k(s, r);
        let t = s.m.bin(c, Bin::Mul, a, rv);
        let more = s.m.bin(c, Bin::UDiv, t, dv);
        q = s.m.bin(c, Bin::Add, q, more);
        rem = s.m.bin(c, Bin::URem, t, dv);
    }
    // The exponent's bias less the 32 (or 40) fraction bits of `q`; the
    // shift below is added.
    let mut bias = k(s, 127 + 23 - 32);
    if kk < 1 << 24 {
        // Fewer than 25 bits for the smallest codes: 8 more.
        let t = s.m.bin(c, Bin::Shl, rem, k8);
        let more = s.m.bin(c, Bin::UDiv, t, dv);
        let rest = s.m.bin(c, Bin::URem, t, dv);
        let wide = s.m.bin(c, Bin::Shl, q, k8);
        let wide = s.m.bin(c, Bin::Or, wide, more);
        let limit = k(s, 1 << 24);
        let small = s.m.cmp(c, pred::IULT, q, limit);
        q = s.m.select(c, small, wide, q);
        rem = s.m.select(c, small, rest, rem);
        let b40 = k(s, 127 + 23 - 40);
        bias = s.m.select(c, small, b40, bias);
    }
    // Bits to drop: the bit length less 24, 1 to 8.
    let mut shift = one;
    for bit in 25..32 {
        let at = k(s, 1 << bit);
        let ge = s.m.cmp(c, pred::IUGE, q, at);
        let add = s.m.select(c, ge, one, zero);
        shift = s.m.bin(c, Bin::Add, shift, add);
    }
    let mant = s.m.bin(c, Bin::LShr, q, shift);
    let below = s.m.bin(c, Bin::Sub, shift, one);
    let half = s.m.bin(c, Bin::LShr, q, below);
    let half = s.m.bin(c, Bin::And, half, one);
    let low = s.m.bin(c, Bin::Shl, one, below);
    let low = s.m.bin(c, Bin::Sub, low, one);
    let low = s.m.bin(c, Bin::And, q, low);
    let rest = s.m.bin(c, Bin::Or, low, rem);
    let sticky = s.m.cmp(c, pred::NE, rest, zero);
    let odd = s.m.bin(c, Bin::And, mant, one);
    let tie = s.m.select(c, sticky, one, odd);
    let up = s.m.bin(c, Bin::And, half, tie);
    let mant = s.m.bin(c, Bin::Add, mant, up);
    // Rounding up to 2^24 moves to the next exponent.
    let k24 = k(s, 24);
    let carry = s.m.bin(c, Bin::LShr, mant, k24);
    let mant = s.m.bin(c, Bin::LShr, mant, carry);
    let e = s.m.bin(c, Bin::Add, bias, shift);
    let e = s.m.bin(c, Bin::Add, e, carry);
    let k23 = k(s, 23);
    let e = s.m.bin(c, Bin::Shl, e, k23);
    let fraction = k(s, 0x7F_FFFF);
    let m = s.m.bin(c, Bin::And, mant, fraction);
    let bits = s.m.bin(c, Bin::Or, e, m);
    let is_zero = s.m.cmp(c, pred::EQ, a, zero);
    s.m.select(c, is_zero, zero, bits)
}

impl<'a> Lower<'a> {
    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // shortcut: the descriptor's channel swizzle is taken as the identity
    // (it is for raw views and the descriptors code builds), elements of 4
    // bytes or more as dword-aligned.
    pub(super) fn format_load(&mut self, h: V, off: V, format: u8, channels: u32) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, k);
                    l.as_int(x)
                })
                .collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            // A normalized format's ends are exactly 1.0 and -1.0. The host
            // may divide through a reciprocal and land just below 1.0: RDNA
            // 4 loaded 16_16_UNORM's 65535 as the half 0x3BFF, not 0x3C00.
            let x = match numeric {
                Numeric::Unorm => unorm_channel(&mut self.s, c, field, w),
                Numeric::Snorm => {
                    let s = signed(self);
                    snorm_channel(&mut self.s, c, s, w)
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            out.push(x);
        }
        let one = match numeric {
            Numeric::Uint | Numeric::Sint => 1,
            _ => 1.0f32.to_bits(),
        };
        for k in out.len() as u32..channels {
            out.push(self.s.m.i32(if k == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        Ok(out)
    }

    /// Channels of buffer format `format`, as [`Self::format_load`] gives
    /// them, as d16 data: 16 bits each, two per dword, low half first (an
    /// odd last high half 0). Integer formats keep their low 16 bits; the
    /// others become f16.
    pub(super) fn d16_channels(&mut self, format: u8, channels: Vec<V>) -> Result<Vec<V>, Why> {
        let (_, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let mut halves = Vec::new();
        for x in channels {
            halves.push(if matches!(numeric, Numeric::Uint | Numeric::Sint) {
                let m = self.s.m.i32(0xFFFF);
                self.s.m.bin(c, Bin::And, x, m)
            } else {
                let (f, i32t) = (self.as_float(x), self.s.t.i32);
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            });
        }
        let mut out = Vec::new();
        for pair in halves.chunks(2) {
            out.push(match *pair {
                [lo, hi] => {
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                }
                [lo] => lo,
                _ => unreachable!("chunks of one or two"),
            });
        }
        Ok(out)
    }

    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    pub(super) fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV (root SRVs keep the views they
    /// have).
    pub(super) fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        // (Title memory by address where the user-data table is spilled:
        // [`Lower::root_memory`].)
        if rp.root != RootType::Descriptor || crate::spill::is_spilled(self.x.native) {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        (kind == Some(ResourceType::Uav)).then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    pub(super) fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    pub(super) fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        self.handle_with_twin(site, src, sampler, props, false)
    }

    /// [`Lower::handle`]; `force_twin` shifts typed `half_view` buffer loads onto their
    /// immutable `R16*_UINT` companion slot (`index + VKBACK_RAW_VIEWS`) on bindings 2..=3.
    pub(super) fn handle_with_twin(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
        force_twin: bool,
    ) -> Result<V, Why> {
        let cache_props = if force_twin { (props.0, props.1 | 0x8000_0000) } else { props };
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, cache_props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                let (index, bounded) = self.shift_twin(src, index, sampler, props, force_twin);
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle_at(self.cur, index, sampler, per_lane, props, bounded);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let n = self.register_sampler(words, props.0 & 0x8000 != 0)?;
                Ok(self.s.sampler_handle(self.cur, n))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { .. } if self.root_copy.is_some() => self.root_copy.ok_or("no copy"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                let (index, bounded) = self.shift_twin(src, phi, sampler, props, force_twin);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                let (index, bounded) = self.shift_twin(src, index, sampler, props, force_twin);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, false, props, bounded))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                let (index, bounded) = self.shift_twin(src, index, sampler, props, force_twin);
                Ok(self.s.heap_handle_at(self.cur, index, sampler, true, props, bounded))
            }
        }
    }

    /// The heap index to read descriptor `src` at, `index` being the title's:
    /// for a buffer read as raw bytes (or `force_twin` `half_view` typed buffer
    /// reads on bindings 2..=3), through a table or picked from the heap itself
    /// (or picked and read as a constant buffer), the host's companion twin of
    /// that slot ([`super::shader::raw_views`]).
    ///
    /// Tables too: a view that does not begin on 16 bytes cannot be raw, and
    /// a pixel program of the main pass (3711fdad456538a1, stopped at in the
    /// device losses of runs n03 and n04) reads a structured one of 8 byte
    /// elements at 8 as raw bytes per lane.
    pub(super) fn shift_twin(&mut self, src: &Source, index: V, sampler: bool, props: (u32, u32), force_twin: bool) -> (V, bool) {
        // Raw and constant buffers (DXIL resource kinds 11 and 13).
        const RAW: u32 = 11;
        const CONSTANT: u32 = 13;
        let first = super::shader::raw_views();
        let is_raw = matches!(props.0 & 0xFF, RAW | CONSTANT);
        let leaves = src.leaves();
        let mut saw_heap_leaf = false;
        let all_ok = leaves.iter().all(|leaf| match leaf {
            Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                let ok = self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| {
                        p.root == RootType::ResourceHeap
                            || (p.root == RootType::Table && (force_twin || props.0 & 0xFF == RAW))
                    });
                saw_heap_leaf |= ok;
                ok
            }
            // Control-flow fallback arm (e.g. `Phi`/`Select` mixing a constant 0 null slot with a heap/table leaf):
            // shifting `0 | first` lands on `first` (whose companion slot mirrors null) as long as at least one
            // leaf is an eligible heap/table descriptor.
            Source::Constant(_) | Source::Built { .. } => true,
            _ => false,
        });
        if first == 0 || sampler || (!force_twin && !is_raw) || !saw_heap_leaf || !all_ok {
            return (index, false);
        }
        let c = self.cur;
        let (last, first) = (self.s.m.i32(first - 1), self.s.m.i32(first));
        let i32t = self.s.t.i32;
        // (As `dx.op.binary` UMin, see `heap_handle`.)
        let index = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
        self.s.m.tag(index, Tag::Clamp);
        (self.s.m.bin(c, Bin::Or, index, first), true)
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    pub(super) fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// Registers an immediate sampler constant and returns its slot index: a
    /// constant used with and without comparison takes one slot for each.
    pub(super) fn register_sampler(&mut self, words: &[u32], cmp: bool) -> Result<u32, Why> {
        let words: [u32; 4] = words
            .get(..4)
            .and_then(|w| w.try_into().ok())
            .ok_or("a sampler constant")?;
        let slot = self
            .samplers
            .iter()
            .enumerate()
            .position(|(n, w)| *w == words && (self.s.cmp_samplers >> n & 1 != 0) == cmp);
        let n = match slot {
            Some(n) => n,
            None => {
                let n = self.samplers.len();
                if n >= u64::BITS as usize {
                    return Err("more than 64 immediate sampler slots");
                }
                self.samplers.push(words);
                self.s.cmp_samplers |= u64::from(cmp) << n;
                n
            }
        };
        Ok(n as u32)
    }

    /// Resolves a control-flow phi of immediate sampler constants into either a
    /// single static sampler register (`One`) or a uniform `i32` phi index over
    /// `regs` (`Many`) for branch dispatch at the sample site.
    pub(super) fn sampler_phi_choice(
        &mut self,
        block: usize,
        args: &[Source],
        cmp: bool,
        depth: u32,
    ) -> Result<(Option<V>, Vec<u32>), Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let mut distinct: Vec<[u32; 4]> = Vec::new();
        self.collect_constant_samplers(block, args, depth, &mut distinct)?;
        if distinct.is_empty() {
            return Err(WHY);
        }
        let mut regs = Vec::with_capacity(distinct.len());
        for w in &distinct {
            regs.push(self.register_sampler(w, cmp)?);
        }
        if regs.len() == 1 {
            return Ok((None, regs));
        }
        let idx = self.sampler_index_phi(block, args, 0, &distinct, depth)?;
        Ok((Some(idx), regs))
    }

    pub(super) fn collect_constant_samplers(
        &self,
        block: usize,
        args: &[Source],
        depth: u32,
        distinct: &mut Vec<[u32; 4]>,
    ) -> Result<(), Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    if !distinct.contains(&k) {
                        distinct.push(k);
                    }
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.collect_constant_samplers(*inner, inner_args, depth - 1, distinct)?;
                }
                _ => return Err(WHY),
            }
        }
        Ok(())
    }

    pub(super) fn sampler_index_phi(
        &mut self,
        block: usize,
        args: &[Source],
        lower: u32,
        distinct: &[[u32; 4]],
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let idx = match arg {
                Source::Constant(w) if w.len() >= 4 => {
                    let k: [u32; 4] = w[..4].try_into().unwrap();
                    let pos = distinct.iter().position(|d| *d == k).ok_or(WHY)? as u32;
                    self.s.m.i32(lower + pos)
                }
                Source::Phi {
                    block: inner,
                    args: inner_args,
                } if depth > 0 => {
                    self.sampler_index_phi(*inner, inner_args, lower, distinct, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((idx, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block.
    pub(super) fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let word = self.slot_word(src, false)?;
        Ok(word.map(|word| {
            let bits = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
            self.s.m.bin(self.cur, Bin::And, word, bits)
        }))
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one, from the host's table by heap slot: for a
    /// view the program picks from the heap and for one in a descriptor table
    /// alike, reading the kind for every heap-made handle.
    /// Some compute_graph_ops programs take all their d16 views from descriptor
    /// tables; with only heap-picked views known, their halves came out as zeros
    /// and downstream outputs did not move. `None`: a view chosen per lane or by
    /// a condition (their accesses convert as halves).
    pub(super) fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(word) = self.slot_word(src, true)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [super::shader::VIEW_INTEGER, super::shader::VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// Whether the typed buffer view `src` names has a valid `R16*_UINT` companion twin at
    /// `index + VKBACK_RAW_VIEWS` (`_FLOAT`/`_UINT`/`_SINT` only; false for `_UNORM`/`_SNORM`).
    pub(super) fn raw_twin_view(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Some(word) = self.slot_word(src, true)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let bit = self.s.m.i32(super::shader::VIEW_RAW_TWIN);
        let x = self.s.m.bin(c, Bin::And, word, bit);
        Ok(Some(self.s.m.cmp(c, pred::NE, x, zero)))
    }

    /// The view-heap slot index of `src` when it comes from a descriptor table or
    /// heap (`Loaded`, `Phi`, or per-lane `Select`/`Fetched`/`Lanes`/`LanePhi`).
    pub(super) fn heap_slot(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Phi { block, args } => {
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let Some(tail) = self.tail[q] else {
                        return Err("a descriptor chosen by control flow");
                    };
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = match arg {
                        Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
                        Source::Phi { .. } | Source::Select { .. } => self.heap_slot(arg, sampler),
                        _ => Err("a descriptor chosen by control flow"),
                    };
                    self.cur = here;
                    incoming.push((index?, at));
                }
                let join = self.block[*block].ok_or("a descriptor chosen by control flow")?;
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => self.lane_heap_index(src, sampler),
        }
    }

    /// The host's word for the buffer view `src` names: its stride and
    /// format kind ([`super::shader::SLOT_STRIDES`]). For a view picked
    /// from the heap (`ResourceHeap`), and with `tables` for one in a
    /// descriptor table too (including `Phi`/`Select`/`Fetched`/`Lanes`/`LanePhi`
    /// heap/table views).
    pub(super) fn slot_word(&mut self, src: &Source, tables: bool) -> Result<Option<V>, Why> {
        let (key, slot) = match src {
            Source::Loaded { load, first } => {
                let heap = self
                    .scalar
                    .get(load)
                    .and_then(|a| self.x.native.layout.get(a.param))
                    .is_some_and(|p| p.root == RootType::ResourceHeap || tables && p.root == RootType::Table);
                if !heap {
                    return Ok(None);
                }
                let key = (self.cur, *load, *first);
                if let Some(&v) = self.strides.get(&key) {
                    return Ok(Some(v));
                }
                (Some(key), self.heap_index(*load, *first, false)?)
            }
            // INVARIANT (#207): Resolve control-flow/per-lane heap and table descriptors via
            // `heap_slot` instead of returning `Ok(None)`, so `raw_twin_view` and
            // `integer_view` do not bypass `VIEW_RAW_TWIN` / `VIEW_INTEGER`.
            Source::Phi { .. }
            | Source::Select { .. }
            | Source::Fetched { .. }
            | Source::Lanes { .. }
            | Source::LanePhi { .. }
                if tables =>
            {
                let leaves = src.leaves();
                let mut saw_heap = false;
                let all_heap = leaves.iter().all(|leaf| match leaf {
                    Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                        let ok = self
                            .scalar
                            .get(load)
                            .and_then(|a| self.x.native.layout.get(a.param))
                            .is_some_and(|p| {
                                p.root == RootType::ResourceHeap || p.root == RootType::Table
                            });
                        saw_heap |= ok;
                        ok
                    }
                    _ => false,
                });
                if !saw_heap || !all_heap {
                    return Ok(None);
                }
                let Ok(slot) = self.heap_slot(src, false) else {
                    return Ok(None);
                };
                (None, slot)
            }
            _ => return Ok(None),
        };
        let c = self.cur;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        let last = self.s.m.i32(super::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(super::shader::SLOT_STRIDES);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        let v = self.as_int(f);
        if let Some(key) = key {
            self.strides.insert(key, v);
        }
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    pub(super) fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    pub(super) fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, at, shift))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    pub(super) fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, addr, shift))
    }

}

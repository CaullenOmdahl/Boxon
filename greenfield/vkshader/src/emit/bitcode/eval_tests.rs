//! Test-only: runs the straight-line integer and float instructions of one block as a host
//! would, so a lowering's arithmetic is checked on the very instructions it emits (#261).
//! The choices D3D leaves to the host ([`Host`]: how `f32tof16` rounds, whether f32
//! denormals are flushed, whether a multiply is fused into the add that reads it, what NaN
//! an operation makes, whether the driver takes float values as never NaN or infinite) are
//! inputs, so one sequence can be compared with another on every host at once.
//!
//! Every value is 32 bits wide in a slot (`i1` as 0 or 1); the block's one input is slot 0.
//! An instruction the evaluator does not model panics, and so does a shift by 32 or more
//! (undefined in SPIR-V), so a test cannot pass by skipping one.

use super::{Bin, Cast, Const, Module, Op, TypeDef, V, pred};

/// What differs between hosts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Host {
    /// `legacyF32ToF16` rounds toward zero, a finite overflow to the largest half (else to
    /// nearest even, an overflow to infinity).
    pub toward_zero: bool,
    /// f32 denormals are flushed to a zero of their sign on the way into and out of every
    /// float operation.
    pub flush: bool,
    /// A float add takes the multiply that made its first (1) or second (2) operand into
    /// one fused multiply-add (0: never).
    pub fuse: u8,
    /// A float operation that makes a NaN makes the canonical `0x7FC0_0000` (else its first
    /// NaN operand, quieted, or `0xFFC0_0000` when no operand is a NaN).
    pub canonical_nan: bool,
    /// The driver takes float values as never NaN or infinite (fast-math `nnan ninf`, which
    /// Vulkan allows without `SignedZeroInfNanPreserve`): `fcmp uno` folds to false, an
    /// ordered comparison with a NaN operand may come out true, and a float operation
    /// (`fabs` and `Round_ne` included) that takes or makes a NaN or an infinity gives
    /// [`POISON`]. Integer tests on the bits and the conversions are unaffected (#261,
    /// review of #305).
    pub finite_only: bool,
}

/// What a [`Host::finite_only`] float operation on a NaN or an infinity gives: 1.0, which
/// a correct sequence leaves in an arm it does not select.
pub(crate) const POISON: u32 = 0x3F80_0000;

#[derive(Clone, Copy)]
enum Step {
    Int(Bin, usize, usize),
    FMul(usize, usize),
    FAdd(usize, usize),
    FSub(usize, usize),
    Fused(usize, usize, usize),
    Same(usize),
    UiToFp(usize),
    SiToFp(usize),
    Cmp(u8, usize, usize),
    Select(usize, usize, usize),
    FAbs(usize),
    RoundNe(usize),
    UMax(usize, usize),
    UMin(usize, usize),
    ToHalf(usize),
    FromHalf(usize),
}

/// One block compiled for one host: values are slots, the input is slot 0.
pub(crate) struct Straight {
    constants: Vec<u32>,
    steps: Vec<(usize, Step)>,
    out: usize,
    host: Host,
    /// The block's instructions but its input and bitcasts (which no hardware runs).
    pub ops: usize,
}

impl Module {
    /// Compiles the body of `block` (but `input`, which reads slot 0) for the value `out`.
    pub(crate) fn straight(&self, block: usize, input: V, out: V, host: Host) -> Straight {
        let n = self.insts.len();
        let slot = |v: V| match v {
            x if x == input => 0,
            V::Inst(i) => 1 + i as usize,
            V::Const(c) => 1 + n + c as usize,
            _ => panic!("a global or a function as an operand"),
        };
        let mut constants = vec![0u32; 1 + n + self.consts.len()];
        for (c, (_, k)) in self.consts.iter().enumerate() {
            constants[1 + n + c] = match k {
                Const::Int(x) => *x as u32,
                Const::Float(bits) => *bits,
                _ => 0,
            };
        }
        let float = |v: V| matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float);
        let product = |v: V| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(Bin::Mul, a, b) if float(v) => Some((a, b)),
                _ => None,
            },
            _ => None,
        };
        let opcode = |args: &[V]| self.int_k(args[0]).map(|k| k.1).expect("a constant opcode");
        let mut ops = 0;
        let steps = self.blocks[block]
            .body
            .iter()
            .filter(|&&i| V::Inst(i) != input)
            .map(|&i| {
                let here = V::Inst(i);
                let step = match &self.insts[i as usize].op {
                    Op::Bin(Bin::Mul, a, b) if float(here) => Step::FMul(slot(*a), slot(*b)),
                    Op::Bin(Bin::Sub, a, b) if float(here) => Step::FSub(slot(*a), slot(*b)),
                    Op::Bin(Bin::Add, a, b) if float(here) => {
                        let fused = match host.fuse {
                            1 => product(*a).map(|p| (p, *b)),
                            2 => product(*b).map(|p| (p, *a)),
                            _ => None,
                        };
                        match fused {
                            Some(((x, y), z)) => Step::Fused(slot(x), slot(y), slot(z)),
                            None => Step::FAdd(slot(*a), slot(*b)),
                        }
                    }
                    Op::Bin(op, _, _) if float(here) => panic!("float {op:?} is not modelled"),
                    Op::Bin(op, a, b) => Step::Int(*op, slot(*a), slot(*b)),
                    Op::Cast(Cast::Bitcast, a) => Step::Same(slot(*a)),
                    Op::Cast(Cast::UiToFp, a) => Step::UiToFp(slot(*a)),
                    Op::Cast(Cast::SiToFp, a) => Step::SiToFp(slot(*a)),
                    Op::Cmp(p, a, b) => Step::Cmp(*p, slot(*a), slot(*b)),
                    Op::Select(c, a, b) => Step::Select(slot(*c), slot(*a), slot(*b)),
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        match (name, opcode(args)) {
                            ("dx.op.unary.f32", 6) => Step::FAbs(slot(args[1])),
                            ("dx.op.unary.f32", 26) => Step::RoundNe(slot(args[1])),
                            ("dx.op.binary.i32", 39) => Step::UMax(slot(args[1]), slot(args[2])),
                            ("dx.op.binary.i32", 40) => Step::UMin(slot(args[1]), slot(args[2])),
                            ("dx.op.legacyF32ToF16", 130) => Step::ToHalf(slot(args[1])),
                            ("dx.op.legacyF16ToF32", 131) => Step::FromHalf(slot(args[1])),
                            (other, op) => panic!("{other} ({op}) is not modelled"),
                        }
                    }
                    _ => panic!("an instruction that is not modelled"),
                };
                if !matches!(step, Step::Same(_)) {
                    ops += 1;
                }
                (1 + i as usize, step)
            })
            .collect();
        Straight {
            constants,
            steps,
            out: slot(out),
            host,
            ops,
        }
    }
}

/// The half `f32tof16` gives for a non-NaN `f`: nearest, ties to even (an overflow to
/// infinity), or toward zero (a finite overflow to the largest half).
pub(crate) fn half_of(f: f32, toward_zero: bool) -> u32 {
    let bits = f.to_bits();
    let (sign, a) = ((bits >> 16) & 0x8000, bits & 0x7FFF_FFFF);
    assert!(a <= 0x7F80_0000, "a NaN has no nearest half");
    if a == 0x7F80_0000 {
        return sign | 0x7C00;
    }
    // The value as an integer count of 2^-149, exactly.
    let (e, m) = (a >> 23, u64::from(a & 0x007F_FFFF));
    let m = if e == 0 { m } else { m | 0x0080_0000 };
    let exp = e.max(1) as i32 - 127;
    if exp > 15 {
        return sign | if toward_zero { 0x7BFF } else { 0x7C00 };
    }
    // The half's spacing, as a power of two over the f32's.
    let spacing = ((exp.max(-14) - 10) - (e.max(1) as i32 - 150)) as u32;
    let (mut q, rest) = if spacing >= 64 {
        (0, m)
    } else {
        (m >> spacing, m & ((1 << spacing) - 1))
    };
    if !toward_zero && spacing < 64 && spacing > 0 {
        let half = 1u64 << (spacing - 1);
        if rest > half || (rest == half && q & 1 == 1) {
            q += 1;
        }
    }
    // `q` counts spacings; add the exponent field (a carry out of the mantissa moves it).
    let magnitude = (((exp.max(-14) + 14) as u64) << 10) + q;
    let top = if toward_zero { 0x7BFF } else { 0x7C00 };
    sign | magnitude.min(top) as u32
}

/// The modelled host conversion of a NaN to a half: its payload's top bits, quieted.
pub(crate) fn nan_half(bits: u32) -> u32 {
    (bits >> 16) & 0x8000 | 0x7E00 | (bits >> 13) & 0x3FF
}

/// The f32 of the half in the low 16 bits of `h`, exactly (a NaN keeps its payload).
fn widen(h: u32) -> u32 {
    let (sign, e, m) = ((h & 0x8000) << 16, (h >> 10) & 31, h & 0x3FF);
    match e {
        0 if m == 0 => sign,
        0 => sign | (m as f32 * 2f32.powi(-24)).to_bits(),
        31 => sign | 0x7F80_0000 | m << 13,
        _ => sign | (e + 112) << 23 | m << 13,
    }
}

impl Straight {
    /// The NaN a float operation on `operands` makes.
    fn nan(&self, operands: &[u32]) -> u32 {
        let first = operands.iter().find(|&&x| x & 0x7FFF_FFFF > 0x7F80_0000);
        match first {
            _ if self.host.canonical_nan => 0x7FC0_0000,
            Some(x) => x | 0x0040_0000,
            None => 0xFFC0_0000,
        }
    }

    /// The output's bits for the input's bits; `slots` is scratch space.
    pub(crate) fn run(&self, input: u32, slots: &mut Vec<u32>) -> u32 {
        slots.clear();
        slots.extend_from_slice(&self.constants);
        slots[0] = input;
        let flush = self.host.flush;
        let daz = |x: u32| {
            if flush && x & 0x7F80_0000 == 0 {
                f32::from_bits(x & 0x8000_0000)
            } else {
                f32::from_bits(x)
            }
        };
        let finite_only = self.host.finite_only;
        // A float result: flushed if denormal, the host's NaN if a NaN.
        let done = |r: f32, operands: &[u32]| {
            let wild = |x: f32| !x.is_finite();
            if finite_only && (wild(r) || operands.iter().any(|&x| wild(f32::from_bits(x)))) {
                POISON
            } else if r.is_nan() {
                self.nan(operands)
            } else {
                daz(r.to_bits()).to_bits()
            }
        };
        for &(to, step) in &self.steps {
            let s = &*slots;
            slots[to] = match step {
                Step::Int(op, a, b) => {
                    let (a, b) = (s[a], s[b]);
                    let shift = |b: u32| {
                        assert!(b < 32, "a shift by {b}");
                        b
                    };
                    match op {
                        Bin::Add => a.wrapping_add(b),
                        Bin::Sub => a.wrapping_sub(b),
                        Bin::Mul => a.wrapping_mul(b),
                        Bin::UDiv => a / b,
                        Bin::URem => a % b,
                        Bin::Shl => a << shift(b),
                        Bin::LShr => a >> shift(b),
                        Bin::AShr => ((a as i32) >> shift(b)) as u32,
                        Bin::And => a & b,
                        Bin::Or => a | b,
                        Bin::Xor => a ^ b,
                        Bin::SDiv => panic!("integer SDiv is not modelled"),
                    }
                }
                Step::FMul(a, b) => done(daz(s[a]) * daz(s[b]), &[s[a], s[b]]),
                Step::FAdd(a, b) => done(daz(s[a]) + daz(s[b]), &[s[a], s[b]]),
                Step::FSub(a, b) => done(daz(s[a]) - daz(s[b]), &[s[a], s[b]]),
                Step::Fused(a, b, c) => {
                    let r = daz(s[a]).mul_add(daz(s[b]), daz(s[c]));
                    done(r, &[s[a], s[b], s[c]])
                }
                Step::Same(a) => s[a],
                Step::UiToFp(a) => (s[a] as f32).to_bits(),
                Step::SiToFp(a) => (s[a] as i32 as f32).to_bits(),
                Step::Cmp(p, a, b) => {
                    let (x, y) = (s[a], s[b]);
                    let (f, g) = (daz(x), daz(y));
                    let unordered = f.is_nan() || g.is_nan();
                    let folded = finite_only && p < 16;
                    u32::from(match p {
                        pred::UNO if folded => false,
                        pred::OEQ..=pred::OLE if folded && unordered => true,
                        pred::OEQ => f == g,
                        pred::OGT => f > g,
                        pred::OGE => f >= g,
                        pred::OLT => f < g,
                        pred::OLE => f <= g,
                        pred::UNO => unordered,
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => (x as i32) > (y as i32),
                        pred::SGE => (x as i32) >= (y as i32),
                        pred::SLT => (x as i32) < (y as i32),
                        pred::SLE => (x as i32) <= (y as i32),
                        _ => panic!("comparison {p} is not modelled"),
                    })
                }
                Step::Select(c, a, b) => {
                    if s[c] != 0 {
                        s[a]
                    } else {
                        s[b]
                    }
                }
                Step::FAbs(a) if finite_only && !f32::from_bits(s[a]).is_finite() => POISON,
                Step::FAbs(a) => daz(s[a]).to_bits() & 0x7FFF_FFFF,
                Step::RoundNe(a) => done(daz(s[a]).round_ties_even(), &[s[a]]),
                Step::UMax(a, b) => s[a].max(s[b]),
                Step::UMin(a, b) => s[a].min(s[b]),
                Step::ToHalf(a) => {
                    let f = daz(s[a]);
                    if f.is_nan() {
                        nan_half(s[a])
                    } else {
                        half_of(f, self.host.toward_zero)
                    }
                }
                Step::FromHalf(a) => widen(s[a] & 0xFFFF),
            };
        }
        slots[self.out]
    }
}

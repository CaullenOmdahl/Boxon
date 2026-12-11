//! Test-only: runs the straight-line float and integer instructions of one
//! block as a host would, so a lowering's arithmetic is checked on the very
//! instructions it emits. The host's choices that D3D leaves open
//! ([`Host`]) are inputs.

use super::{Bin, Cast, Const, Module, Op, TypeDef, V, pred};

/// What differs between hosts.
#[derive(Clone, Copy, Default)]
pub(crate) struct Host {
    /// `f32tof16` rounds toward zero (else to nearest even).
    pub toward_zero: bool,
    /// f32 denormals are flushed on the way into a float multiply.
    pub flush: bool,
    /// An add takes the multiply that made its first (1) or second (2)
    /// operand into one fused operation.
    pub fuse: u8,
}

#[derive(Clone, Copy)]
enum Step {
    Bits(Bin, usize, usize),
    FMul(usize, usize),
    FAdd(usize, usize),
    FFused(usize, usize, usize),
    Same(usize),
    UiToFp(usize),
    Cmp(u8, usize, usize),
    Select(usize, usize, usize),
    RoundNe(usize),
    ToHalf(usize),
}

/// One block compiled: values are slots, the input is slot 0.
pub(crate) struct Straight {
    constants: Vec<u32>,
    steps: Vec<(usize, Step)>,
    out: usize,
    host: Host,
}

impl Module {
    /// Compiles `block`'s body, reading `input` as the given value, for the
    /// value `out`.
    pub(crate) fn straight(&self, block: usize, input: V, out: V, host: Host) -> Straight {
        let n = self.insts.len();
        let slot = |v: V| match v {
            x if x == input => 0,
            V::Inst(i) => 1 + i as usize,
            V::Const(c) => 1 + n + c as usize,
            _ => panic!("a global or function"),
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
        let steps = self.blocks[block]
            .body
            .iter()
            .filter(|&&i| V::Inst(i) != input)
            .map(|&i| {
                let here = V::Inst(i);
                let step = match &self.insts[i as usize].op {
                    Op::Bin(Bin::Mul, a, b) if float(here) => Step::FMul(slot(*a), slot(*b)),
                    Op::Bin(Bin::Add, a, b) if float(here) => {
                        let fused = match host.fuse {
                            1 => product(*a).map(|p| (p, *b)),
                            2 => product(*b).map(|p| (p, *a)),
                            _ => None,
                        };
                        match fused {
                            Some(((x, y), z)) => Step::FFused(slot(x), slot(y), slot(z)),
                            None => Step::FAdd(slot(*a), slot(*b)),
                        }
                    }
                    Op::Bin(op, a, b) => Step::Bits(*op, slot(*a), slot(*b)),
                    Op::Cast(Cast::Bitcast, a) => Step::Same(slot(*a)),
                    Op::Cast(Cast::UiToFp, a) => Step::UiToFp(slot(*a)),
                    Op::Cmp(p, a, b) => Step::Cmp(*p, slot(*a), slot(*b)),
                    Op::Select(c, a, b) => Step::Select(slot(*c), slot(*a), slot(*b)),
                    Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                        "dx.op.unary.f32" => {
                            assert_eq!(self.int_k(args[0]).map(|x| x.1), Some(26), "Round_ne");
                            Step::RoundNe(slot(args[1]))
                        }
                        "dx.op.legacyF32ToF16" => Step::ToHalf(slot(args[1])),
                        other => panic!("{other} is not modelled"),
                    },
                    _ => panic!("an instruction that is not modelled"),
                };
                (1 + i as usize, step)
            })
            .collect();
        Straight {
            constants,
            steps,
            out: slot(out),
            host,
        }
    }
}

/// The half nearest `f`, ties to even, or toward zero.
pub(crate) fn half_of(f: f32, toward_zero: bool) -> u32 {
    let bits = f.to_bits();
    let (sign, a) = ((bits >> 16) & 0x8000, bits & 0x7FFF_FFFF);
    if a > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if a == 0x7F80_0000 {
        return sign | 0x7C00;
    }
    // The value as an integer count of 2^-149, exactly.
    let (e, m) = (a >> 23, u64::from(a & 0x007F_FFFF));
    let m = if e == 0 { m } else { m | 0x0080_0000 };
    // The half's spacing, as a power of two over 2^-149.
    let exp = e.max(1) as i32 - 127;
    if exp > 15 {
        return sign | if toward_zero { 0x7BFF } else { 0x7C00 };
    }
    let spacing = (exp.max(-14) - 10) - (e.max(1) as i32 - 150);
    let spacing = spacing as u32;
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
    // `q` counts spacings; add the exponent field (the leading bit carries).
    let magnitude = (((exp.max(-14) + 14) as u64) << 10) + q;
    let top = if toward_zero { 0x7BFF } else { 0x7C00 };
    sign | magnitude.min(top) as u32
}

impl Straight {
    /// The output's bits for the input's bits; `slots` is scratch space.
    pub(crate) fn run(&self, input: u32, slots: &mut Vec<u32>) -> u32 {
        slots.clear();
        slots.extend_from_slice(&self.constants);
        slots[0] = input;
        let flush = |x: u32| {
            if self.host.flush && x & 0x7F80_0000 == 0 {
                f32::from_bits(x & 0x8000_0000)
            } else {
                f32::from_bits(x)
            }
        };
        for &(to, step) in &self.steps {
            let s = &*slots;
            let f = |i: usize| f32::from_bits(s[i]);
            slots[to] = match step {
                Step::Bits(op, a, b) => {
                    let (a, b) = (s[a], s[b]);
                    match op {
                        Bin::Add => a.wrapping_add(b),
                        Bin::Sub => a.wrapping_sub(b),
                        Bin::And => a & b,
                        Bin::Or => a | b,
                        _ => panic!("an operation that is not modelled"),
                    }
                }
                Step::FMul(a, b) => (flush(s[a]) * flush(s[b])).to_bits(),
                Step::FAdd(a, b) => (f(a) + f(b)).to_bits(),
                Step::FFused(a, b, c) => f(a).mul_add(f(b), f(c)).to_bits(),
                Step::Same(a) => s[a],
                Step::UiToFp(a) => (s[a] as f32).to_bits(),
                Step::Cmp(p, a, b) => u32::from(match p {
                    pred::IUGT => s[a] > s[b],
                    pred::IULT => s[a] < s[b],
                    _ => panic!("a comparison that is not modelled"),
                }),
                Step::Select(c, a, b) => {
                    if s[c] != 0 {
                        s[a]
                    } else {
                        s[b]
                    }
                }
                Step::RoundNe(a) => f(a).round_ties_even().to_bits(),
                Step::ToHalf(a) => half_of(f(a), self.host.toward_zero),
            };
        }
        slots[self.out]
    }
}

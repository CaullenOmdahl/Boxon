//! Static unsigned-range and counted-loop induction-variable bounds folding for
//! synthetic LDS bounds checks emitted by [`super::super::lower::ds`] (`#228`).
//!
//! ## Purpose & Scope
//! On the console, out-of-bounds `ds_*` accesses read `0` and drop writes; on
//! host Vulkan/DXIL, out-of-bounds Workgroup-array accesses are undefined (and
//! translation-private LDS slots follow the program's own `title_lds_dwords`).
//! `Lower::ds` therefore guards every LDS access with `index < title_lds_dwords`
//! and records those comparison instruction IDs in [`Module::lds_bounds`].
//!
//! Driver compilers (including RADV NIR) frequently fail to fold these checks
//! when `title_lds_dwords` is non-power-of-two (e.g. `384`, `768`, `896`) or
//! when the address depends on a counted loop induction variable with an
//! equality exit (`s_cmp_eq_i32 iv, N`), leaving per-dword `v_lshrrev_b32`,
//! `v_cmp_gt_u32`, `v_cndmask_b32`, `v_lshlrev_b32`, post-wait `v_cndmask_b32`,
//! and per-dword `ds_write` branches on hot inner loops.
//!
//! ## Invariants & Soundness
//! - **Restricted blast radius:** This pass ONLY folds `Cmp(IULT, index, limit)`
//!   instructions explicitly registered in [`Module::lds_bounds`]. Shaders with
//!   no LDS bounds checks bail out in O(1) without touching a single instruction.
//! - **Exact soundness:** Every [`Range`] over-approximates all reachable 32-bit
//!   unsigned values (`lo <= v <= hi`, `(v & zeros) == 0`, `(v & ones) == ones`).
//!   Arithmetic transfer functions fall back to conservative top whenever 32-bit
//!   unsigned overflow or underflow cannot be ruled out. An LDS bounds check is
//!   folded to `true` ONLY when `range(index).hi < limit`.
//! - **Single-threaded ownership:** Mutates `&mut Module` in place during
//!   [`Module::optimise_for`]; downstream `Module::prune` and `Module::merge`
//!   collapse the resulting `select(true, ...)` and `CondBr(true, ...)`.

use std::collections::{HashMap, HashSet};

use super::opt::{Tree, map_operands};
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// Conservative 32-bit unsigned value domain: interval `[lo, hi]` paired with
/// known-zero (`zeros`) and known-one (`ones`) bitmasks.
///
/// INVARIANT (#228): For every runtime 32-bit value `v` represented by `self`,
/// `self.lo <= v <= self.hi`, `(v & self.zeros) == 0`, and
/// `(v & self.ones) == self.ones`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Range {
    lo: u32,
    hi: u32,
    zeros: u32,
    ones: u32,
}

impl Range {
    const TOP: Self = Self {
        lo: 0,
        hi: u32::MAX,
        zeros: 0,
        ones: 0,
    };

    /// Exact compile-time constant `c`.
    const fn exact(c: u32) -> Self {
        Self {
            lo: c,
            hi: c,
            zeros: !c,
            ones: c,
        }
    }

    /// Strict unsigned upper bound `v < exclusive_hi` (`[0, exclusive_hi - 1]`).
    fn below(exclusive_hi: u32) -> Self {
        if exclusive_hi == 0 {
            return Self::TOP;
        }
        Self::interval(0, exclusive_hi - 1)
    }

    /// Unsigned interval `[lo, hi]` with high-bit prefix masks tightened.
    fn interval(lo: u32, hi: u32) -> Self {
        if lo > hi {
            return Self::TOP;
        }
        Self {
            lo,
            hi,
            zeros: 0,
            ones: 0,
        }
        .tighten()
    }

    /// Reconciles `[lo, hi]` with `(zeros, ones)` without ever narrowing out a
    /// valid concrete value.
    fn tighten(mut self) -> Self {
        // Known-1 bits set a lower bound; known-0 bits set an upper bound.
        let lo = self.lo.max(self.ones);
        let hi = self.hi.min(!self.zeros);
        if lo > hi {
            // Contradictory (e.g. unreachable branch): fall back to TOP so we
            // never derive unsound facts.
            return Self::TOP;
        }
        self.lo = lo;
        self.hi = hi;
        // Any bit strictly above the highest differing bit of `lo` and `hi` is
        // constant across the entire interval `[lo, hi]`.
        let diff = self.lo ^ self.hi;
        let common_mask = if diff == 0 {
            u32::MAX
        } else {
            let lz = diff.leading_zeros();
            if lz == 0 {
                0
            } else {
                !((1u32 << (32 - lz)) - 1)
            }
        };
        self.ones |= self.lo & common_mask;
        self.zeros |= (!self.lo) & common_mask;
        self
    }

    /// Least upper bound (union) of two reachable sets of values.
    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            zeros: self.zeros & other.zeros,
            ones: self.ones & other.ones,
        }
        .tighten()
    }

    /// Greatest lower bound (intersection) when both facts hold simultaneously.
    /// Returns `None` if the intersection is empty (contradictory/unreachable).
    fn intersect(self, other: Self) -> Option<Self> {
        let zeros = self.zeros | other.zeros;
        let ones = self.ones | other.ones;
        if (zeros & ones) != 0 {
            return None;
        }
        let lo = self.lo.max(other.lo).max(ones);
        let hi = self.hi.min(other.hi).min(!zeros);
        if lo > hi {
            return None;
        }
        Some(
            Self {
                lo,
                hi,
                zeros,
                ones,
            }
            .tighten(),
        )
    }

    /// Guaranteed number of trailing zero bits (`0..=32`).
    fn trailing_zeros(self) -> u32 {
        self.zeros.trailing_ones()
    }

    /// Exact constant value if `[lo, hi]` is a singleton.
    fn as_const(self) -> Option<u32> {
        (self.lo == self.hi).then_some(self.lo)
    }

    /// Mask with the lowest `n` bits set (`n` in `0..=32`).
    fn low_mask(n: u32) -> u32 {
        if n >= 32 {
            u32::MAX
        } else {
            (1u32 << n) - 1
        }
    }

    fn eval_bin(op: Bin, a: Self, b: Self) -> Self {
        match op {
            Bin::Add => {
                let tz = a.trailing_zeros().min(b.trailing_zeros());
                let lo_zeros = Self::low_mask(tz);
                // If no bit position can be 1 in both operands simultaneously,
                // addition produces zero carries (`a + b == a | b`).
                let disjoint = (!a.zeros & !b.zeros) == 0;
                if let Some(hi) = a.hi.checked_add(b.hi) {
                    let lo = a.lo.saturating_add(b.lo);
                    let (zeros, ones) = if disjoint {
                        (a.zeros & b.zeros, a.ones | b.ones)
                    } else {
                        (lo_zeros, 0)
                    };
                    Self {
                        lo,
                        hi,
                        zeros,
                        ones,
                    }
                    .tighten()
                } else {
                    Self {
                        lo: 0,
                        hi: u32::MAX,
                        zeros: lo_zeros,
                        ones: 0,
                    }
                    .tighten()
                }
            }
            Bin::Sub => {
                let tz = a.trailing_zeros().min(b.trailing_zeros());
                let lo_zeros = Self::low_mask(tz);
                if a.lo >= b.hi {
                    Self {
                        lo: a.lo - b.hi,
                        hi: a.hi - b.lo,
                        zeros: lo_zeros,
                        ones: 0,
                    }
                    .tighten()
                } else {
                    Self {
                        lo: 0,
                        hi: u32::MAX,
                        zeros: lo_zeros,
                        ones: 0,
                    }
                    .tighten()
                }
            }
            Bin::Mul => {
                let tz = (a.trailing_zeros() + b.trailing_zeros()).min(32);
                let lo_zeros = Self::low_mask(tz);
                if let Some(hi) = a.hi.checked_mul(b.hi) {
                    Self {
                        lo: a.lo.saturating_mul(b.lo),
                        hi,
                        zeros: lo_zeros,
                        ones: 0,
                    }
                    .tighten()
                } else {
                    Self {
                        lo: 0,
                        hi: u32::MAX,
                        zeros: lo_zeros,
                        ones: 0,
                    }
                    .tighten()
                }
            }
            Bin::And => {
                let zeros = a.zeros | b.zeros;
                let ones = a.ones & b.ones;
                Self {
                    lo: ones,
                    hi: a.hi.min(b.hi).min(!zeros),
                    zeros,
                    ones,
                }
                .tighten()
            }
            Bin::Or => {
                let zeros = a.zeros & b.zeros;
                let ones = a.ones | b.ones;
                let disjoint = (!a.zeros & !b.zeros) == 0;
                let hi = if disjoint {
                    a.hi.checked_add(b.hi).unwrap_or(!zeros).min(!zeros)
                } else {
                    !zeros
                };
                Self {
                    lo: a.lo.max(b.lo).max(ones),
                    hi,
                    zeros,
                    ones,
                }
                .tighten()
            }
            Bin::Xor => {
                let zeros = (a.zeros & b.zeros) | (a.ones & b.ones);
                let ones = (a.zeros & b.ones) | (a.ones & b.zeros);
                Self {
                    lo: ones,
                    hi: !zeros,
                    zeros,
                    ones,
                }
                .tighten()
            }
            Bin::Shl => {
                let Some(k) = b.as_const() else {
                    return Self::TOP;
                };
                if k >= 32 {
                    return Self::TOP;
                }
                if k == 0 {
                    return a;
                }
                let zeros = (a.zeros << k) | Self::low_mask(k);
                let ones = a.ones << k;
                let shifted_hi = u64::from(a.hi) << k;
                let (lo, hi) = if shifted_hi <= u64::from(u32::MAX) {
                    (a.lo << k, shifted_hi as u32)
                } else {
                    (0, u32::MAX)
                };
                Self {
                    lo,
                    hi,
                    zeros,
                    ones,
                }
                .tighten()
            }
            Bin::LShr => {
                if let Some(k) = b.as_const() {
                    if k >= 32 {
                        return Self::TOP;
                    }
                    if k == 0 {
                        return a;
                    }
                    let hi_zeros = !Self::low_mask(32 - k);
                    Self {
                        lo: a.lo >> k,
                        hi: a.hi >> k,
                        zeros: (a.zeros >> k) | hi_zeros,
                        ones: a.ones >> k,
                    }
                    .tighten()
                } else if b.hi < 32 {
                    Self::interval(a.lo >> b.hi, a.hi >> b.lo)
                } else {
                    Self::TOP
                }
            }
            Bin::UDiv => match (a.lo.checked_div(b.hi), a.hi.checked_div(b.lo)) {
                (Some(lo), Some(hi)) => Self::interval(lo, hi),
                _ => Self::TOP,
            },
            Bin::URem => {
                if b.lo > 0 {
                    Self::interval(0, a.hi.min(b.hi - 1))
                } else {
                    Self::TOP
                }
            }
            Bin::AShr | Bin::SDiv => Self::TOP,
        }
    }
}

/// Dominance timestamps on [`Tree`] for O(1) `dominates(a, b)` queries.
struct DomTimes {
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomTimes {
    fn build(tree: &Tree, n: usize) -> Self {
        let mut tin = vec![u32::MAX; n];
        let mut tout = vec![0u32; n];
        let mut clock = 0u32;
        if n > 0 && !tree.order.is_empty() {
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            tin[0] = clock;
            clock += 1;
            while let Some(top) = stack.last_mut() {
                let (b, idx) = *top;
                if idx < tree.children[b].len() {
                    let c = tree.children[b][idx];
                    top.1 += 1;
                    tin[c] = clock;
                    clock += 1;
                    stack.push((c, 0));
                } else {
                    tout[b] = clock;
                    stack.pop();
                }
            }
        }
        Self { tin, tout }
    }

    fn dominates(&self, a: usize, b: usize) -> bool {
        self.tin[a] != u32::MAX && self.tin[b] != u32::MAX && self.tin[a] <= self.tin[b] && self.tout[b] <= self.tout[a]
    }
}

/// Returns whether `v` is an `i32` module constant and its `u32` bits.
fn const_u32(m: &Module, v: V) -> Option<u32> {
    let V::Const(id) = v else {
        return None;
    };
    let (ty, Const::Int(k)) = &m.consts[id as usize] else {
        return None;
    };
    matches!(m.types[ty.0 as usize], TypeDef::Int(32)).then_some(*k as u32)
}

/// Returns whether `v` has type `i32`.
fn is_i32(m: &Module, v: V) -> bool {
    matches!(m.types[m.type_of(v).0 as usize], TypeDef::Int(32))
}

/// Evaluates a single `V` in the current range map (constants + active narrowing).
fn lookup(m: &Module, base: &[Range], narrow: &HashMap<V, Range>, v: V) -> Range {
    if let Some(c) = const_u32(m, v) {
        return Range::exact(c);
    }
    let r = match v {
        V::Inst(i) => base[i as usize],
        _ => Range::TOP,
    };
    match narrow.get(&v) {
        Some(&n) => r.intersect(n).unwrap_or(r),
        None => r,
    }
}

/// Evaluates an instruction's unsigned 32-bit range from its operands.
fn eval_inst(
    m: &Module,
    base: &[Range],
    narrow: &HashMap<V, Range>,
    threads: Option<[u32; 3]>,
    wave_size: Option<u32>,
    i: u32,
) -> Range {
    let inst = &m.insts[i as usize];
    if !matches!(m.types[inst.ty.0 as usize], TypeDef::Int(32)) {
        return Range::TOP;
    }
    match &inst.op {
        Op::Bin(op, a, b) => {
            let ra = lookup(m, base, narrow, *a);
            let rb = lookup(m, base, narrow, *b);
            Range::eval_bin(*op, ra, rb)
        }
        Op::Cast(Cast::ZExt, x) => {
            if let TypeDef::Int(bits) = m.types[m.type_of(*x).0 as usize]
                && bits > 0
                && bits < 32
            {
                return Range::interval(0, (1u32 << bits) - 1);
            }
            Range::TOP
        }
        Op::Select(cond, t, f) => {
            let rt = lookup(m, base, narrow, *t);
            let rf = lookup(m, base, narrow, *f);
            // Recognise `umin(x, y)` / `umax(x, y)` encoded as `select(cmp, x, y)`.
            if let V::Inst(ci) = *cond
                && let Op::Cmp(p, x, y) = m.insts[ci as usize].op
            {
                let is_umin = (matches!(p, pred::IULT | pred::IULE) && *t == x && *f == y)
                    || (matches!(p, pred::IUGT | pred::IUGE) && *t == y && *f == x);
                if is_umin {
                    return Range::interval(rt.lo.min(rf.lo), rt.hi.min(rf.hi));
                }
                let is_umax = (matches!(p, pred::IUGT | pred::IUGE) && *t == x && *f == y)
                    || (matches!(p, pred::IULT | pred::IULE) && *t == y && *f == x);
                if is_umax {
                    return Range::interval(rt.lo.max(rf.lo), rt.hi.max(rf.hi));
                }
            }
            rt.join(rf)
        }
        Op::Call(f, args) => {
            let name = m.funcs[*f as usize]
                .name
                .strip_prefix("dx.op.")
                .unwrap_or(&m.funcs[*f as usize].name);
            let op_code = args.first().and_then(|&v| const_u32(m, v));
            match (name, op_code) {
                // `dx.op.threadIdInGroup.i32(95, component)` -> `[0, threads[comp] - 1]`
                ("threadIdInGroup.i32", Some(95)) => {
                    if let (Some(t), Some(comp)) = (threads, args.get(1).and_then(|&v| const_u32(m, v)))
                        && (comp as usize) < 3
                        && t[comp as usize] > 0
                    {
                        return Range::below(t[comp as usize]);
                    }
                    Range::TOP
                }
                // `dx.op.flattenedThreadIdInGroup.i32(96)` -> `[0, tx*ty*tz - 1]`
                ("flattenedThreadIdInGroup.i32", Some(96)) => {
                    if let Some([tx, ty, tz]) = threads
                        && let Some(total) = tx.checked_mul(ty).and_then(|xy| xy.checked_mul(tz))
                        && total > 0
                    {
                        return Range::below(total);
                    }
                    Range::TOP
                }
                // `dx.op.waveGetLaneIndex(111)` -> `[0, wave - 1]`
                ("waveGetLaneIndex", Some(111)) => {
                    let w = wave_size.unwrap_or(64).clamp(1, 64);
                    Range::below(w)
                }
                // `dx.op.binary.i32`: opcode 38 = UMax, 39 = UMin.
                ("binary.i32", Some(39)) if args.len() >= 3 => {
                    let ra = lookup(m, base, narrow, args[1]);
                    let rb = lookup(m, base, narrow, args[2]);
                    Range::interval(ra.lo.min(rb.lo), ra.hi.min(rb.hi))
                }
                ("binary.i32", Some(38)) if args.len() >= 3 => {
                    let ra = lookup(m, base, narrow, args[1]);
                    let rb = lookup(m, base, narrow, args[2]);
                    Range::interval(ra.lo.max(rb.lo), ra.hi.max(rb.hi))
                }
                // `dx.op.unaryBits.i32`: opcode 31 = countbits -> `[0, 32]`.
                ("unaryBits.i32", Some(31)) => Range::interval(0, 32),
                // `dx.op.tertiary.i32`: opcode 52 = ubfe(width, offset, val).
                ("tertiary.i32", Some(52)) if args.len() >= 4 => {
                    if let Some(width) = const_u32(m, args[1]) {
                        let w = width & 31;
                        if w == 0 {
                            return Range::exact(0);
                        }
                        return Range::interval(0, Range::low_mask(w));
                    }
                    Range::TOP
                }
                _ => Range::TOP,
            }
        }
        _ => Range::TOP,
    }
}

/// Collects all `(cond, holds)` pairs guaranteed to hold along the CFG edge
/// `from -> to`, walking up through single-predecessor chain blocks (such as
/// `control_flow.rs`'s synthetic `BOXON_SHADER_LOOP_LIMIT` latch block) up to
/// 4 hops.
fn collect_edge_conditions(
    m: &Module,
    preds: &[Vec<usize>],
    from: usize,
    to: usize,
    out: &mut Vec<(V, bool)>,
) {
    let mut cur_from = from;
    let mut cur_to = to;
    for _ in 0..4 {
        match m.blocks[cur_from].term {
            Some(Term::CondBr(c, t, f)) if t != f => {
                if t == cur_to {
                    out.push((c, true));
                } else if f == cur_to {
                    out.push((c, false));
                } else {
                    break;
                }
            }
            Some(Term::Br(dst)) if dst == cur_to => {}
            _ => break,
        }
        if preds[cur_from].len() != 1 {
            break;
        }
        cur_to = cur_from;
        cur_from = preds[cur_from][0];
    }
}

/// Collects atomic `(cmp_pred, lhs, rhs, holds)` facts implied by `(cond, holds)`.
fn collect_cond_facts(m: &Module, cond: V, holds: bool, depth: u8, out: &mut Vec<(u8, V, V, bool)>) {
    if depth == 0 {
        return;
    }
    let V::Inst(i) = cond else {
        return;
    };
    match m.insts[i as usize].op {
        Op::Cmp(p, a, b) => out.push((p, a, b, holds)),
        Op::Bin(Bin::And, a, b) if holds => {
            collect_cond_facts(m, a, true, depth - 1, out);
            collect_cond_facts(m, b, true, depth - 1, out);
        }
        Op::Bin(Bin::Or, a, b) if !holds => {
            collect_cond_facts(m, a, false, depth - 1, out);
            collect_cond_facts(m, b, false, depth - 1, out);
        }
        Op::Bin(Bin::Xor, a, b) => {
            if let Some((_, k)) = m.int_k(b) {
                collect_cond_facts(m, a, holds != (k != 0), depth - 1, out);
            } else if let Some((_, k)) = m.int_k(a) {
                collect_cond_facts(m, b, holds != (k != 0), depth - 1, out);
            }
        }
        _ => {}
    }
}

/// Flips a comparison predicate when swapping its operands (`a op b` <=> `b swap(op) a`).
fn swap_pred(p: u8) -> u8 {
    match p {
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        other => other,
    }
}

/// Derives a narrowed [`Range`] for an `i32` value `x` from `(pred, x, K)` holding.
fn range_from_cmp_const(p: u8, k: u32, cur: Range) -> Option<Range> {
    match p {
        pred::EQ => Some(Range::exact(k)),
        pred::NE => {
            if cur.lo == k && cur.hi > k {
                Some(Range::interval(k + 1, cur.hi))
            } else if cur.hi == k && cur.lo < k {
                Some(Range::interval(cur.lo, k - 1))
            } else {
                None
            }
        }
        pred::IULT => (k > 0).then(|| Range::interval(0, k - 1)),
        pred::IULE => Some(Range::interval(0, k)),
        pred::IUGT => (k < u32::MAX).then(|| Range::interval(k + 1, u32::MAX)),
        pred::IUGE => Some(Range::interval(k, u32::MAX)),
        // Signed comparisons with a non-negative constant on a known non-negative value.
        pred::SLT if (k as i32) > 0 && cur.hi <= i32::MAX as u32 => Some(Range::interval(0, k - 1)),
        pred::SLE if (k as i32) >= 0 && cur.hi <= i32::MAX as u32 => Some(Range::interval(0, k)),
        pred::SGE if (k as i32) >= 0 && cur.hi <= i32::MAX as u32 => {
            Some(Range::interval(k, i32::MAX as u32))
        }
        pred::SGT if (k as i32) >= 0 && k < i32::MAX as u32 && cur.hi <= i32::MAX as u32 => {
            Some(Range::interval(k + 1, i32::MAX as u32))
        }
        _ => None,
    }
}

/// Bounds on a value `target` implied by a slice of dominating `(cond, holds)`
/// edge conditions.
#[derive(Default)]
struct EdgeBounds {
    /// Strict unsigned upper bound `target <= u_hi`.
    u_hi: Option<u32>,
    /// Strict unsigned lower bound `target >= u_lo`.
    u_lo: Option<u32>,
    /// Signed non-negative upper bound `target <=s s_hi` (with `s_hi <= i32::MAX`).
    s_hi_nonneg: Option<u32>,
    /// Constants `K` for which `target != K` holds.
    ne_consts: Vec<u32>,
}

/// Extracts bounds on `target` implied by dominating edge conditions `conds`.
fn edge_bounds(m: &Module, conds: &[(V, bool)], target: V) -> EdgeBounds {
    let mut facts = Vec::new();
    for &(cond, holds) in conds {
        collect_cond_facts(m, cond, holds, 6, &mut facts);
    }
    let mut out = EdgeBounds::default();
    for (p, a, b, h) in facts {
        let p = if h { p } else { super::opt::opposite(p) };
        let (eff_p, k) = if a == target {
            let Some(k) = const_u32(m, b) else {
                continue;
            };
            (p, k)
        } else if b == target {
            let Some(k) = const_u32(m, a) else {
                continue;
            };
            (swap_pred(p), k)
        } else {
            continue;
        };
        match eff_p {
            pred::IULT if k > 0 => {
                out.u_hi = Some(out.u_hi.map_or(k - 1, |prev| prev.min(k - 1)));
            }
            pred::IULE => {
                out.u_hi = Some(out.u_hi.map_or(k, |prev| prev.min(k)));
            }
            pred::IUGT if k < u32::MAX => {
                out.u_lo = Some(out.u_lo.map_or(k + 1, |prev| prev.max(k + 1)));
            }
            pred::IUGE => {
                out.u_lo = Some(out.u_lo.map_or(k, |prev| prev.max(k)));
            }
            pred::SLT if (k as i32) > 0 => {
                let hi = k - 1;
                out.s_hi_nonneg = Some(out.s_hi_nonneg.map_or(hi, |prev| prev.min(hi)));
            }
            pred::SLE if (k as i32) >= 0 => {
                out.s_hi_nonneg = Some(out.s_hi_nonneg.map_or(k, |prev| prev.min(k)));
            }
            pred::NE => out.ne_consts.push(k),
            _ => {}
        }
    }
    out
}

/// Checks whether `v` is `Add(phi, Const(step))` (returning `Some((step, true))`)
/// or `Sub(phi, Const(step))` (returning `Some((step, false))`).
fn iv_step(m: &Module, v: V, phi: V) -> Option<(u32, bool)> {
    let V::Inst(i) = v else {
        return None;
    };
    match m.insts[i as usize].op {
        Op::Bin(Bin::Add, a, b) => {
            if a == phi {
                const_u32(m, b).map(|s| (s, true))
            } else if b == phi {
                const_u32(m, a).map(|s| (s, true))
            } else {
                None
            }
        }
        Op::Bin(Bin::Sub, a, b) if a == phi => const_u32(m, b).map(|s| (s, false)),
        _ => None,
    }
}

/// Proves a conservative unsigned range for a loop header `Phi` instruction `p`
/// in block `h`, using only already-computed preheader ranges and latch/header
/// exit tests.
fn prove_loop_phi(
    m: &Module,
    tree: &Tree,
    dom: &DomTimes,
    base: &[Range],
    h: usize,
    p: u32,
) -> Option<Range> {
    if !matches!(m.types[m.insts[p as usize].ty.0 as usize], TypeDef::Int(32)) {
        return None;
    }
    let Op::Phi(incoming) = &m.insts[p as usize].op else {
        return None;
    };
    if incoming.is_empty() {
        return None;
    }
    let mut pre_vals = Vec::new();
    let mut back_edges = Vec::new();
    for &(v, from) in incoming {
        if dom.dominates(h, from) {
            back_edges.push((v, from));
        } else {
            pre_vals.push(v);
        }
    }
    if pre_vals.is_empty() || back_edges.is_empty() {
        return None;
    }
    let empty_narrow = HashMap::new();
    let mut init = lookup(m, base, &empty_narrow, pre_vals[0]);
    for &v in &pre_vals[1..] {
        init = init.join(lookup(m, base, &empty_narrow, v));
    }

    // Collect dominating edge conditions for every backedge once.
    let back_conds: Vec<Vec<(V, bool)>> = back_edges
        .iter()
        .map(|&(_, latch)| {
            let mut cs = Vec::new();
            collect_edge_conditions(m, &tree.preds, latch, h, &mut cs);
            cs
        })
        .collect();

    // Rule L0 (Single-iteration / dead backedge): if every backedge requires
    // `phi >= L` while `init.hi < L`, then on iteration 0 `phi = init < L`, so
    // no backedge can ever execute; `phi` is strictly bounded by `init`.
    if back_conds.iter().all(|cs| {
        edge_bounds(m, cs, V::Inst(p))
            .u_lo
            .is_some_and(|lo| init.hi < lo)
    }) {
        return Some(init);
    }

    // Rule L1: Every backedge `(v_next, latch)` is guarded by `v_next <= K`
    // (unsigned, or signed `<=s K` when `init` and `phi + step` stay strictly
    // within `[0, i32::MAX]`). At entry to `h`, `phi <= max(init.hi, max_K)`.
    if init.hi < u32::MAX {
        let mut all_bounded = true;
        let mut overall_hi = init.hi;
        let mut all_non_wrapping_up = true;
        for (&(v_next, _), cs) in back_edges.iter().zip(&back_conds) {
            let eb = edge_bounds(m, cs, v_next);
            let step_info = iv_step(m, v_next, V::Inst(p));
            let bound_hi = if let Some(hi_k) = eb.u_hi {
                Some(hi_k)
            } else if let Some(s_hi) = eb.s_hi_nonneg
                && init.hi <= i32::MAX as u32
                && let Some((step, true)) = step_info
                && step > 0
                && u64::from(s_hi.max(init.hi)) + u64::from(step) <= u64::from(i32::MAX as u32)
            {
                Some(s_hi)
            } else {
                None
            };
            let Some(hi_k) = bound_hi else {
                all_bounded = false;
                break;
            };
            overall_hi = overall_hi.max(hi_k);
            // Check whether `v_next = phi + step` cannot wrap past `u32::MAX`
            // so `init.lo` is preserved as a lower bound too.
            match step_info {
                Some((step, true))
                    if step > 0
                        && u64::from(overall_hi) + u64::from(step) <= u64::from(u32::MAX) => {}
                _ => all_non_wrapping_up = false,
            }
        }
        if all_bounded {
            let lo = if all_non_wrapping_up { init.lo } else { 0 };
            return Some(Range::interval(lo, overall_hi));
        }
    }

    // Rules L2 & L3 require a single backedge `(v_next, latch)` with constant
    // step and exact constant initial value `c0`.
    if back_edges.len() == 1
        && let Some(c0) = init.as_const()
    {
        let (v_next, _) = back_edges[0];
        let cs = &back_conds[0];
        if let Some((step, is_add)) = iv_step(m, v_next, V::Inst(p))
            && step > 0
            && !cs.is_empty()
        {
            let ne_next = edge_bounds(m, cs, v_next).ne_consts;
            let ne_phi = edge_bounds(m, cs, V::Inst(p)).ne_consts;
            if is_add {
                // Rule L2: `phi = c0; ...; next = phi + step; if (next != K) goto h`.
                // Because `c0 < K` and `(K - c0) % step == 0`, `phi` visits
                // `c0, c0 + step, ..., K - step` without wrapping and exits at `K`.
                for k in ne_next {
                    if c0 < k && (k - c0).is_multiple_of(step) {
                        let mut r = Range::interval(c0, k - step);
                        if step.is_power_of_two() && c0.is_multiple_of(step) {
                            r.zeros |= step - 1;
                            r = r.tighten();
                        }
                        return Some(r);
                    }
                }
                // Also handle `phi != K_last` checked before stepping to `next`.
                for k in ne_phi {
                    if c0 <= k && (k - c0).is_multiple_of(step) {
                        let mut r = Range::interval(c0, k);
                        if step.is_power_of_two() && c0.is_multiple_of(step) {
                            r.zeros |= step - 1;
                            r = r.tighten();
                        }
                        return Some(r);
                    }
                }
            } else {
                // Rule L3: Down-counting `phi = c0; ...; next = phi - step; if (next != K) goto h`.
                for k in ne_next {
                    if k < c0 && (c0 - k).is_multiple_of(step) {
                        let mut r = Range::interval(k + step, c0);
                        if step.is_power_of_two() && c0.is_multiple_of(step) {
                            r.zeros |= step - 1;
                            r = r.tighten();
                        }
                        return Some(r);
                    }
                }
                for k in ne_phi {
                    if k <= c0 && (c0 - k).is_multiple_of(step) {
                        let mut r = Range::interval(k, c0);
                        if step.is_power_of_two() && c0.is_multiple_of(step) {
                            r.zeros |= step - 1;
                            r = r.tighten();
                        }
                        return Some(r);
                    }
                }
            }
        }
    }

    None
}

/// Attempts to fold registered LDS bounds comparisons (`Module::lds_bounds`)
/// whose index operand is statically proven `< limit`.
///
/// Returns `true` if at least one LDS bounds check was replaced with `true`.
pub(super) fn fold(m: &mut Module, threads: Option<[u32; 3]>, wave_size: Option<u32>) -> bool {
    if m.lds_bounds.is_empty() || m.blocks.is_empty() {
        return false;
    }
    let tree = m.dominator_tree();
    let dom = DomTimes::build(&tree, m.blocks.len());

    // Pass 1 (flow-insensitive RPO): compute conservative `base` ranges across
    // all instructions (including counted loop `Phi`s and acyclic merge `Phi`s).
    // Two RPO sweeps allow a second loop-derived `Phi` or post-loop expression
    // to pick up an earlier loop's proven bound.
    let mut base = vec![Range::TOP; m.insts.len()];
    let empty_narrow = HashMap::new();
    for _ in 0..2 {
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                if !matches!(m.types[m.insts[p as usize].ty.0 as usize], TypeDef::Int(32)) {
                    continue;
                }
                if let Some(loop_r) = prove_loop_phi(m, &tree, &dom, &base, b, p) {
                    base[p as usize] = loop_r;
                } else if let Op::Phi(incoming) = &m.insts[p as usize].op
                    && !incoming.is_empty()
                    && incoming.iter().all(|&(_, from)| !dom.dominates(b, from))
                {
                    // Acyclic merge Phi: join all incoming ranges.
                    let mut r = lookup(m, &base, &empty_narrow, incoming[0].0);
                    for &(v, _) in &incoming[1..] {
                        r = r.join(lookup(m, &base, &empty_narrow, v));
                    }
                    base[p as usize] = r;
                }
            }
            for &i in &m.blocks[b].body {
                base[i as usize] = eval_inst(m, &base, &empty_narrow, threads, wave_size, i);
            }
        }
    }

    // Pass 2 (dominator-tree DFS with branch-narrowed ranges): refine values
    // under dominating `if (x < K)` / `if (x == K)` guards and identify every
    // `lds_bounds` comparison whose index is strictly `< limit`.
    let mut narrow: HashMap<V, Range> = HashMap::new();
    let mut fold_true: HashSet<u32> = HashSet::new();

    // Re-evaluates a value expression up to `depth` steps under active branch
    // `narrow`ings so address expressions hoisted above a dominating branch
    // (e.g. `v = (tid.y * 4 + tid.x) << 3` used inside `if (tid.y < 32)`) pick
    // up the narrowed operand bounds.
    fn eval_deep(
        m: &Module,
        base: &[Range],
        narrow: &HashMap<V, Range>,
        v: V,
        depth: u8,
    ) -> Range {
        let cur = lookup(m, base, narrow, v);
        if depth == 0 || narrow.is_empty() {
            return cur;
        }
        let V::Inst(i) = v else {
            return cur;
        };
        if !matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(32)) {
            return cur;
        }
        let recomputed = match m.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let ra = eval_deep(m, base, narrow, a, depth - 1);
                let rb = eval_deep(m, base, narrow, b, depth - 1);
                Range::eval_bin(op, ra, rb)
            }
            Op::Select(cond, t, f) => {
                let rt = eval_deep(m, base, narrow, t, depth - 1);
                let rf = eval_deep(m, base, narrow, f, depth - 1);
                if let V::Inst(ci) = cond
                    && let Op::Cmp(p, x, y) = m.insts[ci as usize].op
                {
                    let is_umin = (matches!(p, pred::IULT | pred::IULE) && t == x && f == y)
                        || (matches!(p, pred::IUGT | pred::IUGE) && t == y && f == x);
                    if is_umin {
                        Range::interval(rt.lo.min(rf.lo), rt.hi.min(rf.hi))
                    } else {
                        rt.join(rf)
                    }
                } else {
                    rt.join(rf)
                }
            }
            _ => return cur,
        };
        cur.intersect(recomputed).unwrap_or(cur)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        m: &Module,
        tree: &Tree,
        threads: Option<[u32; 3]>,
        wave_size: Option<u32>,
        base: &mut [Range],
        narrow: &mut HashMap<V, Range>,
        fold_true: &mut HashSet<u32>,
        b: usize,
    ) {
        let mut undo: Vec<(V, Option<Range>)> = Vec::new();
        // If `b` has a unique reached predecessor ending in a conditional
        // branch, learn range narrowings from the branch predicate.
        if tree.preds[b].len() == 1 {
            let mut conds = Vec::new();
            collect_edge_conditions(m, &tree.preds, tree.preds[b][0], b, &mut conds);
            let mut facts = Vec::new();
            for (cond, holds) in conds {
                collect_cond_facts(m, cond, holds, 6, &mut facts);
            }
            for (p, a, rhs, h) in facts {
                let p = if h { p } else { super::opt::opposite(p) };
                let (x, eff_p, k) = if let Some(k) = const_u32(m, rhs)
                    && is_i32(m, a)
                {
                    (a, p, k)
                } else if let Some(k) = const_u32(m, a)
                    && is_i32(m, rhs)
                {
                    (rhs, swap_pred(p), k)
                } else {
                    continue;
                };
                let cur = lookup(m, base, narrow, x);
                if let Some(bound) = range_from_cmp_const(eff_p, k, cur)
                    && let Some(refined) = cur.intersect(bound)
                    && refined != cur
                {
                    let prev = narrow.insert(x, refined);
                    undo.push((x, prev));
                }
            }
        }

        // Re-evaluate body instructions in `b` using any active narrowings so
        // expressions built inside a guarded block inherit the narrowed operands.
        for &i in &m.blocks[b].body {
            let r = eval_inst(m, base, narrow, threads, wave_size, i);
            if let Some(inter) = base[i as usize].intersect(r) {
                base[i as usize] = inter;
            }
            if m.lds_bounds.contains(&i)
                && let Op::Cmp(pred::IULT, idx, limit_v) = m.insts[i as usize].op
                && let Some(limit) = const_u32(m, limit_v)
                && eval_deep(m, base, narrow, idx, 6).hi < limit
            {
                fold_true.insert(i);
            }
        }

        for &child in &tree.children[b] {
            walk(m, tree, threads, wave_size, base, narrow, fold_true, child);
        }

        while let Some((v, prev)) = undo.pop() {
            match prev {
                Some(r) => {
                    narrow.insert(v, r);
                }
                None => {
                    narrow.remove(&v);
                }
            }
        }
    }

    walk(
        m,
        &tree,
        threads,
        wave_size,
        &mut base,
        &mut narrow,
        &mut fold_true,
        0,
    );

    if fold_true.is_empty() {
        return false;
    }

    let k_true = m.bool(true);
    let replace = |v: V| -> V {
        if let V::Inst(i) = v
            && fold_true.contains(&i)
        {
            k_true
        } else {
            v
        }
    };
    for b in 0..m.blocks.len() {
        for &p in &m.blocks[b].phis {
            map_operands(&mut m.insts[p as usize].op, replace);
        }
        for &i in &m.blocks[b].body {
            map_operands(&mut m.insts[i as usize].op, replace);
        }
        if let Some(Term::CondBr(c, t, f)) = m.blocks[b].term {
            m.blocks[b].term = Some(Term::CondBr(replace(c), t, f));
        }
    }
    for i in &fold_true {
        m.lds_bounds.remove(i);
    }
    true
}

//! [`opt::FORWARD`](super::opt::FORWARD) (#228): a guarded write's new value
//! read straight by the instructions that only matter under its guard.
//!
//! The console runs a straight-line stretch under a narrowed EXEC (an
//! `s_and_saveexec` without a skip branch) and its hardware masks every
//! write for free. The lowering has no EXEC: each VGPR write in the stretch
//! becomes `select(guard, new, old)` (`lower::write_placed`, [`Tag::Guard`]),
//! and the next guarded instruction reads that select, not `new`. So every
//! write keeps a select, and RADV emits one `v_cndmask_b32` per write and
//! keeps `old` and `new` live together across the whole stretch (`2dc364df`:
//! 728 `v_cndmask` against the console's 100, 96 VGPRs against 64).
//!
//! In the lanes where `guard` holds the select *is* `new`; in the others
//! nothing reads what a guarded instruction made from it except the false
//! arm of a later select on the same guard, which ignores it. So a use of
//! `s = select(c, x, o)` by an instruction whose result is only ever
//! observed where `c` holds reads `x` instead. Only the last select of each
//! register in the stretch stays (the one a later unguarded reader needs);
//! the others are left without readers and [`DEAD`](super::opt::DEAD) drops them.
//!
//! A result is "observed only where `c` holds" ([`Forward::covered`]) when
//! every reader is the true arm of a select on `c` (or on an `and` with `c`
//! as a term), or a lane-local instruction with no effect whose own result is
//! observed only where `c` holds. Anything else is a reader in every lane:
//! a join (phi), a branch, memory (an address or a stored value), a call
//! with an effect, and every cross-lane operation (wave, quad, derivative:
//! they read the value in *other* lanes, where `c` may not hold). Integer
//! division is left out too (a divisor that is 0 only in lanes outside `c`).
//!
//! A console `v_cndmask_b32` under a narrowed EXEC is a select inside the
//! guard's select, both keeping the same old value:
//! `select(c, select(d, a, o), o)`. The console runs one instruction; the
//! two selects are one on the lanes where both hold, `select(c & d, a, o)`
//! (the `and` of two lane masks is one scalar instruction, shared by every
//! register the pair guards), and `select(c, a, select(d, a, o))` is
//! `select(c | d, a, o)` ([`nest`]). Only an inner select read by nothing
//! else is folded in, so no select is added.
//!
//! Exact: the module computes the same values in every lane where they are
//! observed, and has the same effects. Off unless `BOXON_SHADER_OPT` asks
//! for bit 1024 (an A/B prototype; not in `opt::DEFAULT`).
//!
//! # Soundness of rewriting with a once-computed coverage
//!
//! The lanes in which a value is observed never grow under a rewrite: a
//! reader `u` of `s` moves to `x` only when `u` is observed inside `c`, and
//! `x` was already observed wherever `s` was and `c` holds. So the coverage
//! computed on the module before any rewrite stays true after all of them.
//!
//! [`Tag::Guard`]: super::Tag::Guard

use std::collections::HashMap;

use super::opt::{Effect, map_operands};
use super::{Bin, Inst, Module, Op, Term, V};

/// How deep [`Forward::covered`] follows readers of readers.
const DEPTH: u32 = 48;
/// How deep [`implies`] looks into `and`s.
const AND_DEPTH: u32 = 6;

struct Forward<'m> {
    m: &'m Module,
    /// Per instruction: the reached instructions that read it (once per
    /// reading instruction).
    users: Vec<Vec<u32>>,
    /// Per instruction: read by a join or a branch.
    escapes: Vec<bool>,
    /// Per instruction: lane-local and without an effect.
    local: Vec<bool>,
    memo: HashMap<(u32, V), bool>,
}

/// The values `op` reads.
fn operands(op: &Op) -> Vec<V> {
    let mut out = Vec::new();
    let mut op = op.clone();
    map_operands(&mut op, |v| {
        out.push(v);
        v
    });
    out
}

/// The DXIL operation codes of the derivatives (`DerivCoarseX` to
/// `DerivFineY`), declared as `dx.op.unary.*` but reading the quad.
const DERIVATIVES: std::ops::RangeInclusive<u64> = 83..=86;

/// Whether instruction `i` computes its result from its operands in its own
/// lane alone, with no effect and no undefined behaviour for any operand.
fn lane_local(m: &Module, effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(op, _, _) => {
            // INVARIANT (#228): integer division and remainder stay readers in
            // every lane: the divisor may be 0 only where the guard fails.
            !(matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) && m.int_bits(inst.ty).is_some())
        }
        Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
        Op::Call(f, args) => {
            let func = &m.funcs[*f as usize];
            if effects[*f as usize] != Effect::Pure || func.attr != Some(super::Attr::ReadNone) {
                return false;
            }
            let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
            // INVARIANT (#228): only lane-local arithmetic; derivatives share the
            // `unary` declaration and read other lanes, handles name resources.
            const ARITH: [&str; 9] = [
                "unary",
                "binary",
                "tertiary",
                "quaternary",
                "legacyF",
                "makeDouble",
                "splitDouble",
                "dot",
                "isSpecialFloat",
            ];
            let derivative = name.starts_with("unary")
                && args
                    .first()
                    .and_then(|&a| m.int_k(a))
                    .is_some_and(|(_, code)| DERIVATIVES.contains(&code));
            ARITH.iter().any(|p| name.starts_with(p)) && !derivative
        }
        Op::Phi(_)
        | Op::Gep(..)
        | Op::Load(_)
        | Op::Store(..)
        | Op::AtomicRmw(..)
        | Op::CmpXchg(..) => false,
    }
}

/// Whether lanes where `a` holds are lanes where `c` holds, as far as an
/// `and` of `i1`s shows it.
fn implies(m: &Module, a: V, c: V, depth: u32) -> bool {
    if a == c {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let V::Inst(i) = a else { return false };
    match m.insts[i as usize].op {
        Op::Bin(Bin::And, x, y) if m.int_bits(m.insts[i as usize].ty) == Some(1) => {
            implies(m, x, c, depth - 1) || implies(m, y, c, depth - 1)
        }
        _ => false,
    }
}

impl<'m> Forward<'m> {
    fn new(m: &'m Module) -> Self {
        let n = m.insts.len();
        let effects = m.effects();
        let reached = m.reached();
        let mut users = vec![Vec::new(); n];
        let mut escapes = vec![false; n];
        let mut local = vec![false; n];
        for (b, block) in m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &block.phis {
                for v in operands(&m.insts[p as usize].op) {
                    if let V::Inst(j) = v {
                        escapes[j as usize] = true;
                    }
                }
            }
            for &i in &block.body {
                local[i as usize] = lane_local(m, &effects, i);
                let mut ops = operands(&m.insts[i as usize].op);
                ops.sort();
                ops.dedup();
                for v in ops {
                    if let V::Inst(j) = v {
                        users[j as usize].push(i);
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(j), _, _)) = block.term {
                escapes[j as usize] = true;
            }
        }
        Self {
            m,
            users,
            escapes,
            local,
            memo: HashMap::new(),
        }
    }

    /// Whether a reader of `v` in [`Self::users`] reads it only in the true
    /// arm of a select on a condition that implies `c`.
    fn true_arm_only(&self, u: u32, v: V, c: V) -> bool {
        matches!(self.m.insts[u as usize].op,
            Op::Select(c2, t, f) if t == v && c2 != v && f != v && implies(self.m, c2, c, AND_DEPTH))
    }

    /// Whether instruction `i`'s result is observed only in lanes where `c`
    /// holds.
    fn covered(&mut self, i: u32, c: V, depth: u32) -> bool {
        if let Some(&k) = self.memo.get(&(i, c)) {
            return k;
        }
        let k = depth > 0
            && !self.escapes[i as usize]
            && (0..self.users[i as usize].len()).all(|n| {
                let u = self.users[i as usize][n];
                self.true_arm_only(u, V::Inst(i), c)
                    || (self.local[u as usize] && self.covered(u, c, depth - 1))
            });
        // A `false` from running out of depth is kept as well: it only
        // leaves a select in place.
        self.memo.insert((i, c), k);
        k
    }
}

/// Runs the pass; whether it changed anything.
pub(super) fn run(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    forward(m) | nest(m)
}

/// The forwarding of the module docs: readers observed only under a select's
/// condition read its true arm.
fn forward(m: &mut Module) -> bool {
    let mut rewrites: Vec<(u32, V, V, bool)> = Vec::new();
    {
        let mut f = Forward::new(m);
        for i in 0..m.insts.len() as u32 {
            let Op::Select(c @ V::Inst(_), x, _) = m.insts[i as usize].op else {
                continue;
            };
            if x == V::Inst(i) || f.users[i as usize].is_empty() {
                continue;
            }
            let s = V::Inst(i);
            for n in 0..f.users[i as usize].len() {
                let u = f.users[i as usize][n];
                if f.local[u as usize] && f.covered(u, c, DEPTH) {
                    // Every operand: the reader's result only counts under `c`.
                    rewrites.push((u, s, x, false));
                } else if f.true_arm_only(u, s, c) {
                    rewrites.push((u, s, x, true));
                }
            }
        }
    }
    let changed = !rewrites.is_empty();
    for (u, s, x, arm) in rewrites {
        let op = &mut m.insts[u as usize].op;
        if arm {
            if let Op::Select(_, t, _) = op
                && *t == s
            {
                *t = x;
            }
        } else {
            map_operands(op, |v| if v == s { x } else { v });
        }
    }
    changed
}

/// `select(c, select(d, a, o), o)` as `select(c & d, a, o)` and
/// `select(c, a, select(d, a, o))` as `select(c | d, a, o)`, where nothing
/// else reads the inner select (it is left unread for [`opt::DEAD`]). When
/// one condition implies the other (an `and` with it as a term) that one is
/// the condition, and no `and` is made.
///
/// [`opt::DEAD`]: super::opt::DEAD
fn nest(m: &mut Module) -> bool {
    let reached = m.reached();
    let mut reads = vec![0u32; m.insts.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &i in block.phis.iter().chain(&block.body) {
            for v in operands(&m.insts[i as usize].op) {
                if let V::Inst(j) = v {
                    reads[j as usize] += 1;
                }
            }
        }
        if let Some(Term::CondBr(V::Inst(j), _, _)) = block.term {
            reads[j as usize] += 1;
        }
    }
    let mut changed = false;
    for (b, _) in reached.iter().enumerate().filter(|r| *r.1) {
        let body = std::mem::take(&mut m.blocks[b].body);
        let mut kept = Vec::with_capacity(body.len());
        for i in body {
            if let Op::Select(c, t, f) = m.insts[i as usize].op
                && let Some((inner, d, a, both, or)) = match (t, f) {
                    (V::Inst(s), _)
                        if let Op::Select(d, a, o) = m.insts[s as usize].op
                            && o == f =>
                    {
                        Some((s, d, a, f, false))
                    }
                    (_, V::Inst(s))
                        if let Op::Select(d, a, o) = m.insts[s as usize].op
                            && a == t =>
                    {
                        Some((s, d, a, o, true))
                    }
                    _ => None,
                }
                && inner != i
                && reads[inner as usize] == 1
            {
                // INVARIANT (#228): the inner select's only reader is this one,
                // so folding it in leaves one select where there were two.
                let cond = if !or && implies(m, d, c, AND_DEPTH) {
                    d
                } else if !or && implies(m, c, d, AND_DEPTH) {
                    c
                } else {
                    let ty = m.type_of(c);
                    let op = Op::Bin(if or { Bin::Or } else { Bin::And }, c, d);
                    let n = m.insts.len() as u32;
                    m.insts.push(Inst { ty, op });
                    reads.push(1);
                    kept.push(n);
                    V::Inst(n)
                };
                m.insts[i as usize].op = Op::Select(cond, a, both);
                reads[inner as usize] = 0;
                changed = true;
            }
            kept.push(i);
        }
        m.blocks[b].body = kept;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::opt::{DEFAULT, FORWARD};
    use super::super::{Attr, pred};
    use super::*;

    /// `main` with one block, a read, a store, a wave read and a phi-free
    /// layout; `x`, `o1`, `o2` are read values and `c` a lane condition.
    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
        wave: V,
        x: V,
        o: [V; 3],
        c: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let wave = m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let k: Vec<V> = (0..5).map(|n| m.i32(n)).collect();
        let x = m.call(b, reads, vec![k[0], k[0]]);
        let o = [1, 2, 3].map(|n| m.call(b, reads, vec![k[n], k[n]]));
        let c = m.cmp(b, pred::IULT, x, o[0]);
        Kit {
            m,
            b,
            reads,
            writes,
            wave,
            x,
            o,
            c,
        }
    }

    fn selects(m: &Module) -> Vec<(V, V, V)> {
        let reached = m.reached();
        m.blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| reached[b])
            .flat_map(|(_, b)| &b.body)
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Select(c, t, f) => Some((c, t, f)),
                _ => None,
            })
            .collect()
    }

    fn is_select(m: &Module, v: V) -> bool {
        matches!(v, V::Inst(i) if matches!(m.insts[i as usize].op, Op::Select(..)))
    }

    /// INVARIANT (#228): three guarded writes in a row, each reading the
    /// last, keep one select: the last, whose true arm reads no select.
    #[test]
    fn a_stretch_under_one_guard_keeps_one_select() {
        let Kit {
            mut m,
            b,
            writes,
            x,
            o,
            c,
            ..
        } = kit();
        let (one, three, five) = (m.i32(1), m.i32(3), m.i32(5));
        let a = m.bin(b, Bin::Add, x, one);
        let s1 = m.select(b, c, a, o[1]);
        let p = m.bin(b, Bin::Mul, s1, three);
        let s2 = m.select(b, c, p, o[2]);
        let q = m.bin(b, Bin::Xor, s2, five);
        let s3 = m.select(b, c, q, o[1]);
        m.call(b, writes, vec![s3, s2]);
        m.terminate(b, Term::Ret);
        m.optimise(DEFAULT);
        assert_eq!(selects(&m).len(), 3, "without the pass every write keeps its select");

        let Kit {
            mut m,
            b,
            writes,
            x,
            o,
            c,
            ..
        } = kit();
        let a = m.bin(b, Bin::Add, x, one);
        let s1 = m.select(b, c, a, o[1]);
        let p = m.bin(b, Bin::Mul, s1, three);
        let s2 = m.select(b, c, p, o[2]);
        let q = m.bin(b, Bin::Xor, s2, five);
        let s3 = m.select(b, c, q, o[1]);
        // s2 is read outside the guard (stored as it is): it stays.
        m.call(b, writes, vec![s3, s2]);
        m.terminate(b, Term::Ret);
        m.optimise(DEFAULT | FORWARD);
        let left = selects(&m);
        assert_eq!(left.len(), 2, "s1 is gone, s2 and s3 stay: {left:?}");
        for (_, t, _) in left {
            let V::Inst(t) = t else { panic!() };
            let ops = operands(&m.insts[t as usize].op);
            assert!(ops.iter().all(|&v| !is_select(&m, v)), "a true arm reads a select");
        }
        m.write();
    }

    /// INVARIANT (#228): a wave read, a join, an integer division, a load
    /// address and a branch read the select in lanes outside the guard.
    #[test]
    fn readers_in_every_lane_keep_the_select() {
        // Wave read and division, each feeding a guarded write.
        let Kit {
            mut m,
            b,
            reads,
            writes,
            wave,
            x,
            o,
            c,
        } = kit();
        let one = m.i32(1);
        let a = m.bin(b, Bin::Add, x, one);
        let s1 = m.select(b, c, a, o[1]);
        let w = m.call(b, wave, vec![s1, one]);
        let s2 = m.select(b, c, w, o[2]);
        let d = m.bin(b, Bin::UDiv, o[2], s1);
        let s3 = m.select(b, c, d, o[2]);
        let l = m.call(b, reads, vec![s1, one]);
        let s4 = m.select(b, c, l, o[2]);
        m.call(b, writes, vec![s2, s3]);
        m.call(b, writes, vec![s4, s4]);
        m.terminate(b, Term::Ret);
        m.optimise(DEFAULT | FORWARD);
        // The first argument each call to `f` reads (the select or its arm).
        let first_args = |m: &Module, f: V| -> Vec<V> {
            let V::Func(f) = f else { unreachable!() };
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(g, args) if *g == f => Some(args[0]),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(first_args(&m, wave), [s1], "the wave read reads the select");
        assert!(first_args(&m, reads).contains(&s1), "the load reads the select");
        let div = m.blocks[b]
            .body
            .iter()
            .find_map(|&i| match m.insts[i as usize].op {
                Op::Bin(Bin::UDiv, _, by) => Some(by),
                _ => None,
            });
        assert_eq!(div, Some(s1), "the division reads the select");
        m.write();

        // A join and a branch.
        let Kit {
            mut m,
            b,
            writes,
            x,
            o,
            c,
            ..
        } = kit();
        let a = m.bin(b, Bin::Add, x, one);
        let s1 = m.select(b, c, a, o[1]);
        let t = m.cmp(b, pred::EQ, s1, one);
        let (then, join) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(t, then, join));
        let s2 = m.select(then, c, s1, o[2]);
        m.terminate(then, Term::Br(join));
        let i32t = m.int(32);
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(s1, b), (s2, then)]);
        m.call(join, writes, vec![phi, phi]);
        m.terminate(join, Term::Ret);
        m.optimise(FORWARD);
        let Op::Phi(inc) = &m.insts[match phi {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!()
        };
        assert_eq!(inc[0].0, s1, "the join reads the select");
        let V::Inst(t) = t else { panic!() };
        assert!(matches!(m.insts[t as usize].op, Op::Cmp(_, v, _) if v == s1), "the branch's test reads the select");
        m.write();
    }

    /// INVARIANT (#228): a console `v_cndmask_b32` under a narrowed EXEC is one
    /// select on both conditions, or on the inner one when it implies the
    /// outer.
    #[test]
    fn a_select_inside_a_guard_is_one_select() {
        let Kit {
            mut m,
            b,
            writes,
            x,
            o,
            c,
            ..
        } = kit();
        let d = m.cmp(b, pred::IULT, o[1], o[2]);
        let inner = m.select(b, d, x, o[2]);
        let outer = m.select(b, c, inner, o[2]);
        // The `or` form: the guard keeps the new value, the select the old.
        let e = m.cmp(b, pred::IULT, o[2], x);
        let inner2 = m.select(b, e, x, o[1]);
        let outer2 = m.select(b, c, x, inner2);
        // An inner condition that is the guard and more.
        let ce = m.bin(b, Bin::And, c, e);
        let inner3 = m.select(b, ce, o[0], o[1]);
        let outer3 = m.select(b, c, inner3, o[1]);
        m.call(b, writes, vec![outer, outer2]);
        m.call(b, writes, vec![outer3, outer3]);
        m.terminate(b, Term::Ret);
        let made = m.insts.len();
        m.optimise(DEFAULT | FORWARD);
        let left = selects(&m);
        assert_eq!(left.len(), 3, "{left:?}");
        let cond = |v: V| match v {
            V::Inst(i) => m.insts[i as usize].op.clone(),
            _ => panic!(),
        };
        let conds: Vec<Op> = left.iter().map(|s| cond(s.0)).collect();
        assert!(
            conds.iter().any(|op| matches!(op, Op::Bin(Bin::And, a, z) if [*a, *z] == [c, d] || [*a, *z] == [d, c]))
        );
        assert!(
            conds.iter().any(|op| matches!(op, Op::Bin(Bin::Or, a, z) if [*a, *z] == [c, e] || [*a, *z] == [e, c]))
        );
        assert!(left.iter().any(|s| s.0 == ce), "no `and` made where one implies the other");
        assert_eq!(m.insts.len(), made + 2, "one `and` and one `or` made");
        m.write();
    }
}

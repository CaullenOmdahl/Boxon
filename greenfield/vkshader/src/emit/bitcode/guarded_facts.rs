//! Monotone guarded-demand simplification over `i1` conditions and `Select`
//! arms.
//!
//! Walking the dominator tree with scoped branch facts `(known_true,
//! known_false)`, we transiently refine each demanded operand slot (`Select`
//! true/false arms and `i1` `And`/`Or` inputs) without mutating shared
//! multi-use producers in place.

use super::opt::{Facts, Learned, Tree};
use super::{Bin, Module, Op, Term, V};

/// Maximum depth when evaluating a demanded value under temporary `i1` facts.
const MAX_DEPTH: u8 = 8;

/// Applies guarded-demand simplification to `Select`, `And`/`Or` (`i1`), and
/// conditional branches across reachable blocks. Returns `true` if modified.
pub(super) fn run(m: &mut Module, tree: &Tree) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let (yes, no) = (m.bool(true), m.bool(false));
    let mut facts = Facts::default();
    let mut changed = false;

    enum Step {
        Enter(usize),
        Leave(Learned),
    }

    let mut steps = vec![Step::Enter(0)];
    while let Some(step) = steps.pop() {
        let b = match step {
            Step::Enter(b) => b,
            Step::Leave(learned) => {
                m.forget_facts(&mut facts, learned);
                continue;
            }
        };
        let mut learned = Learned::default();
        if let [p] = tree.preds[b][..]
            && let Some(Term::CondBr(c, t, f)) = m.blocks[p].term
            && t != f
        {
            m.learn(c, b == t, &mut facts, &mut learned, 8);
        }

        let body = m.blocks[b].body.clone();
        for i in body {
            let ty = m.insts[i as usize].ty;
            match m.insts[i as usize].op {
                Op::Select(c, mut t, mut f) => {
                    let c_eval = eval_demand(m, c, &facts, yes, no, MAX_DEPTH).unwrap_or(c);
                    if let Some(kc) = m.int_k(c_eval) {
                        let arm = if kc.1 != 0 { t } else { f };
                        if c_eval != c {
                            m.insts[i as usize].op = Op::Select(c_eval, t, f);
                            changed = true;
                        }
                        // `FOLD` will collapse constant-condition selects on the
                        // next cleanup step; still refine the taken arm now.
                        let _ = arm;
                    } else {
                        let mut tl = Learned::default();
                        m.learn(c_eval, true, &mut facts, &mut tl, 8);
                        if let Some(nt) = eval_demand(m, t, &facts, yes, no, MAX_DEPTH) {
                            t = nt;
                        }
                        m.forget_facts(&mut facts, tl);

                        let mut fl = Learned::default();
                        m.learn(c_eval, false, &mut facts, &mut fl, 8);
                        if let Some(nf) = eval_demand(m, f, &facts, yes, no, MAX_DEPTH) {
                            f = nf;
                        }
                        m.forget_facts(&mut facts, fl);

                        let orig = m.insts[i as usize].op.clone();
                        if !matches!(orig, Op::Select(oc, ot, of) if oc == c_eval && ot == t && of == f) {
                            m.insts[i as usize].op = Op::Select(c_eval, t, f);
                            changed = true;
                        }
                    }
                }
                Op::Bin(op @ (Bin::And | Bin::Or), mut a, mut b_op) if m.int_bits(ty) == Some(1) => {
                    let assume = op == Bin::And;
                    if let Some(na) = eval_demand(m, a, &facts, yes, no, MAX_DEPTH) {
                        a = na;
                    }
                    if let Some(nb) = eval_demand(m, b_op, &facts, yes, no, MAX_DEPTH) {
                        b_op = nb;
                    }

                    // Refine `b_op` under `a == assume`.
                    let mut al = Learned::default();
                    m.learn(a, assume, &mut facts, &mut al, 8);
                    let mut refined_b = false;
                    if let Some(nb) = eval_demand(m, b_op, &facts, yes, no, MAX_DEPTH)
                        && nb != b_op
                    {
                        b_op = nb;
                        refined_b = true;
                    }
                    m.forget_facts(&mut facts, al);

                    // If `b_op` stayed independent, symmetrically refine `a` under `b_op == assume`.
                    if !refined_b {
                        let mut bl = Learned::default();
                        m.learn(b_op, assume, &mut facts, &mut bl, 8);
                        if let Some(na) = eval_demand(m, a, &facts, yes, no, MAX_DEPTH)
                            && na != a
                        {
                            a = na;
                        }
                        m.forget_facts(&mut facts, bl);
                    }

                    if let Op::Bin(_, oa, ob) = m.insts[i as usize].op
                        && (oa != a || ob != b_op)
                    {
                        m.insts[i as usize].op = Op::Bin(op, a, b_op);
                        changed = true;
                    }
                }
                _ => {}
            }
        }

        if let Some(Term::CondBr(c, t, f)) = m.blocks[b].term
            && let Some(nc) = eval_demand(m, c, &facts, yes, no, MAX_DEPTH)
            && nc != c
        {
            m.blocks[b].term = Some(Term::CondBr(nc, t, f));
            changed = true;
        }

        steps.push(Step::Leave(learned));
        for &c in tree.children[b].iter().rev() {
            steps.push(Step::Enter(c));
        }
    }

    changed
}

/// Evaluates `v` read-only under `facts`, returning `Some(simplified)` only when
/// an already-existing dominating value (`Const` or operand of `v`) matches.
fn eval_demand(
    m: &Module,
    v: V,
    facts: &Facts,
    yes: V,
    no: V,
    depth: u8,
) -> Option<V> {
    if let Some(&b) = facts.bits.get(&v) {
        return Some(if b { yes } else { no });
    }
    if depth == 0 {
        return None;
    }
    let V::Inst(i) = v else {
        return None;
    };
    let ty = m.insts[i as usize].ty;
    match &m.insts[i as usize].op {
        Op::Cmp(p, x, y) => facts
            .compares
            .get(&(*p, *x, *y))
            .map(|&holds| if holds { yes } else { no }),
        Op::Select(c, t, f) => {
            let cv = eval_demand(m, *c, facts, yes, no, depth - 1).unwrap_or(*c);
            if let Some((_, k)) = m.int_k(cv) {
                let arm = if k != 0 { *t } else { *f };
                return Some(eval_demand(m, arm, facts, yes, no, depth - 1).unwrap_or(arm));
            }
            if m.int_bits(ty) == Some(1) {
                let tv = eval_demand(m, *t, facts, yes, no, depth - 1).unwrap_or(*t);
                let fv = eval_demand(m, *f, facts, yes, no, depth - 1).unwrap_or(*f);
                if tv == yes && fv == no {
                    return Some(cv);
                }
            }
            None
        }
        Op::Bin(Bin::And, a, b) if m.int_bits(ty) == Some(1) => {
            let av = eval_demand(m, *a, facts, yes, no, depth - 1).unwrap_or(*a);
            let bv = eval_demand(m, *b, facts, yes, no, depth - 1).unwrap_or(*b);
            if m.int_k(av).is_some_and(|k| k.1 == 0) || m.int_k(bv).is_some_and(|k| k.1 == 0) {
                Some(no)
            } else if m.int_k(av).is_some_and(|k| k.1 != 0) {
                Some(bv)
            } else if m.int_k(bv).is_some_and(|k| k.1 != 0) {
                Some(av)
            } else {
                None
            }
        }
        Op::Bin(Bin::Or, a, b) if m.int_bits(ty) == Some(1) => {
            let av = eval_demand(m, *a, facts, yes, no, depth - 1).unwrap_or(*a);
            let bv = eval_demand(m, *b, facts, yes, no, depth - 1).unwrap_or(*b);
            if m.int_k(av).is_some_and(|k| k.1 != 0) || m.int_k(bv).is_some_and(|k| k.1 != 0) {
                Some(yes)
            } else if m.int_k(av).is_some_and(|k| k.1 == 0) {
                Some(bv)
            } else if m.int_k(bv).is_some_and(|k| k.1 == 0) {
                Some(av)
            } else {
                None
            }
        }
        Op::Bin(Bin::Xor, a, b) if m.int_bits(ty) == Some(1) => {
            let flip = |val: V, k: u64| {
                let ev = eval_demand(m, val, facts, yes, no, depth - 1)?;
                let (_, bval) = m.int_k(ev)?;
                Some(if (bval != 0) ^ (k != 0) { yes } else { no })
            };
            if let Some((1, k)) = m.int_k(*b) {
                flip(*a, k)
            } else if let Some((1, k)) = m.int_k(*a) {
                flip(*b, k)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::opt::DEFAULT;
    use super::super::pred;
    use super::*;

    #[test]
    fn nested_select_and_and_collapse_under_guard() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let ld = m.function("dx.op.bufferLoad.i32", fty, Some(super::super::Attr::ReadOnly), false);
        let st = m.function("dx.op.bufferStore.i32", fty, Some(super::super::Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k7 = m.i32(7);
        let a = m.call(b0, ld, vec![k0, k0]);
        let b = m.call(b0, ld, vec![k0, k1]);
        let c = m.cmp(b0, pred::EQ, a, k0);
        // `and(c, cmp_ne(a, 0))` => under `c=true`, `cmp_ne(a, 0)` is false => `false`.
        let opp = m.cmp(b0, pred::NE, a, k0);
        let redundant_and = m.bin(b0, Bin::And, c, opp);
        // `select(c, and(c, cond2), false)` => inner `c` collapses to `cond2`.
        let cond2 = m.cmp(b0, pred::IUGT, b, k7);
        let guarded_and = m.bin(b0, Bin::And, c, cond2);
        let outer_sel = m.select(b0, c, guarded_and, redundant_and);
        let picked = m.select(b0, outer_sel, k1, k2);
        let _ = m.call(b0, st, vec![k0, picked]);
        m.terminate(b0, Term::Ret);

        m.optimise(DEFAULT | crate::emit::bitcode::opt::EXTRA);
        assert_eq!(
            m.blocks[b0].body.len(),
            7,
            "expected redundant guarded ops collapsed, left {} insts",
            m.blocks[b0].body.len()
        );
        // `opp` (pred::NE) and both redundant `and`s should be eliminated.
        assert!(
            !m.blocks[b0]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Cmp(pred::NE, ..) | Op::Bin(Bin::And, ..))),
            "opposite comparison and redundant guarded ands should be eliminated"
        );
    }
}

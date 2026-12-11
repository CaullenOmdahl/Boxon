//! The `#261` graph passes: each against the interpreter on random programs
//! with side-entered joins and limited loops, and on the shapes they exist for.

use super::super::{Attr, Bin, Module, Op, Term, V, for_each_operand, pred, successors};
use super::cfg::{Doms, loops};
use super::tests::{Kit, inputs_for, kit, run, wild_program};
use super::*;

/// Every use dominated by its definition and every join with one value per
/// edge into it: what DXIL (LLVM 3.7) requires of the function.
fn verify(m: &Module, what: &str) {
    let tree = m.dominator_tree();
    let doms = Doms::new(&tree);
    let mut at = std::collections::HashMap::new();
    for &b in &tree.order {
        for (n, &i) in m.blocks[b].phis.iter().chain(&m.blocks[b].body).enumerate() {
            assert!(
                at.insert(i, (b, n)).is_none(),
                "{what}: an instruction twice"
            );
        }
    }
    let defined = |v: V, b: usize, n: usize| match v {
        V::Inst(d) => {
            let &(def, k) = at
                .get(&d)
                .unwrap_or_else(|| panic!("{what}: a value of no block"));
            if def == b {
                k < n
            } else {
                doms.dominates(def, b)
            }
        }
        _ => true,
    };
    for &b in &tree.order {
        for (n, &i) in m.blocks[b].phis.iter().chain(&m.blocks[b].body).enumerate() {
            match &m.insts[i as usize].op {
                Op::Phi(incoming) => {
                    let mut from: Vec<usize> = incoming.iter().map(|x| x.1).collect();
                    let mut preds = tree.preds[b].clone();
                    from.sort_unstable();
                    preds.sort_unstable();
                    assert_eq!(from, preds, "{what}: a join's edges in block {b}");
                    for &(v, p) in incoming {
                        assert!(
                            defined(v, p, usize::MAX),
                            "{what}: a join of block {b} from {p}"
                        );
                    }
                }
                op => for_each_operand(op, |v| {
                    assert!(
                        defined(v, b, n),
                        "{what}: a read in block {b} before its value"
                    );
                }),
            }
        }
        if let Some(Term::CondBr(c, ..)) = m.blocks[b].term {
            assert!(defined(c, b, usize::MAX), "{what}: the branch of block {b}");
        }
        assert!(
            m.blocks[b].term.is_some(),
            "{what}: block {b} without an end"
        );
    }
}

const SEEDS: u64 = 250;

#[test]
fn jumps_tails_and_hoisting_leave_what_random_programs_store() {
    let mut did = [0usize; 3];
    for seed in 1..=SEEDS {
        let plain = wild_program(seed);
        verify(&plain, "the generator");
        let inputs = inputs_for(seed);
        let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
        for passes in [
            JUMPS,
            TAILDUP,
            LICM,
            JUMPS | TAILDUP | LICM,
            DEFAULT | OPT261 & !LIMITEXIT,
        ] {
            let mut m = wild_program(seed);
            m.optimise(passes);
            verify(&m, &format!("seed {seed}, passes {passes}"));
            for (i, want) in inputs.iter().zip(&expected) {
                assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
            }
            m.write();
        }
        let mut m = wild_program(seed);
        did[0] += usize::from(m.forward_jumps());
        did[1] += usize::from(m.duplicate_tails());
        did[2] += usize::from(m.hoist_invariants());
        verify(&m, &format!("seed {seed}"));
    }
    assert!(
        did.iter().all(|&n| n > 20),
        "the programs give each pass work: {did:?}"
    );
}

/// A lane below every limit stores exactly what it did; one that meets a
/// limit stores the same up to there and still ends.
#[test]
fn limit_exits_change_nothing_below_the_limit() {
    let (mut changed, mut stopped, mut clean) = (0usize, 0usize, 0usize);
    for seed in 1..=SEEDS {
        let plain = wild_program(seed);
        let inputs = inputs_for(seed);
        for passes in [LIMITEXIT, DEFAULT | OPT261] {
            let mut m = wild_program(seed);
            if passes == LIMITEXIT {
                changed += usize::from(m.limit_exits());
            } else {
                m.optimise(passes);
            }
            verify(&m, &format!("seed {seed}, passes {passes}"));
            for i in &inputs {
                let (want, got) = (run(&plain, i), run(&m, i));
                assert_eq!(
                    got.last().map(|x| x.0.as_str()),
                    Some("ret"),
                    "seed {seed} ends"
                );
                match want.iter().position(|x| x.0 == "dx.op.limit.i32") {
                    None => {
                        assert_eq!(got, want, "seed {seed}, passes {passes}");
                        clean += 1;
                    }
                    Some(k) => {
                        assert_eq!(
                            got[..k],
                            want[..k],
                            "seed {seed}, passes {passes}: before the limit"
                        );
                        stopped += 1;
                    }
                }
            }
            m.write();
        }
    }
    assert!(
        changed > 50 && stopped > 50 && clean > 200,
        "changed {changed}, stopped {stopped}, clean {clean}"
    );
}

/// `entry -> {a: br -> tail | other, b: br -> tail | other} -> latch`, in a
/// loop: `tail` is entered from both sides and gone round by `other`.
#[test]
fn a_side_entered_tail_is_copied_into_its_predecessors() {
    let Kit {
        mut m,
        b: entry,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let [head, a, c, tail, other, latch, exit] = std::array::from_fn(|_| m.new_block());
    let (zero, one, three) = (m.i32(0), m.i32(1), m.i32(3));
    m.terminate(entry, Term::Br(head));
    let count = m.phi(head, i32t);
    // Enough around it for one copy of the tail to fit in an eighth more.
    for n in 0..60 {
        let n = m.i32(100 + n);
        m.call(head, writes, vec![n, count]);
    }
    let x = m.call(head, reads, vec![count, zero]);
    let p = m.cmp(head, pred::NE, x, zero);
    m.terminate(head, Term::CondBr(p, a, c));
    let q = m.cmp(a, pred::IUGT, x, one);
    m.terminate(a, Term::CondBr(q, tail, other));
    let r = m.cmp(c, pred::IULT, count, one);
    m.terminate(c, Term::CondBr(r, tail, other));
    let from = m.phi(tail, i32t);
    m.set_phi(from, vec![(x, a), (count, c)]);
    let made = m.bin(tail, Bin::Add, from, three);
    m.call(tail, writes, vec![zero, made]);
    m.terminate(tail, Term::Br(latch));
    m.call(other, writes, vec![one, x]);
    m.terminate(other, Term::Br(latch));
    let join = m.phi(latch, i32t);
    m.set_phi(join, vec![(made, tail), (x, other)]);
    m.call(latch, writes, vec![three, join]);
    let next = m.bin(latch, Bin::Add, count, one);
    let more = m.cmp(latch, pred::IULT, next, three);
    m.set_phi(count, vec![(zero, entry), (next, latch)]);
    m.terminate(latch, Term::CondBr(more, head, exit));
    m.terminate(exit, Term::Ret);
    verify(&m, "before");
    let want = run(&m, &[1]);
    assert!(m.duplicate_tails());
    verify(&m, "after");
    assert_eq!(run(&m, &[1]), want);
    let tree = m.dominator_tree();
    let writers =
        tree.order
            .iter()
            .filter(|&&b| {
                m.blocks[b].body.iter().any(
                    |&i| matches!(&m.insts[i as usize].op, Op::Bin(Bin::Add, _, k) if *k == three),
                )
            })
            .count();
    assert_eq!(writers, 2, "one copy per predecessor");
    for b in [a, c] {
        let into = successors(m.blocks[b].term)
            .iter()
            .filter(|&&s| tree.preds[s].len() > 1 && s != other)
            .count();
        assert_eq!(into, 0, "no predecessor still enters a shared tail");
    }
    m.write();
}

/// A tail too large for the budget leaves the module as it was.
#[test]
fn tail_duplication_over_budget_changes_nothing() {
    let mut found = 0;
    for seed in 1..=SEEDS {
        let mut m = wild_program(seed);
        let size = |m: &Module| {
            let tree = m.dominator_tree();
            tree.order
                .iter()
                .map(|&b| m.blocks[b].body.len() + m.blocks[b].phis.len() + 1)
                .sum::<usize>()
        };
        let before = (size(&m), m.insts.len(), m.blocks.len());
        if m.duplicate_tails() {
            assert!(
                size(&m) <= before.0 + before.0 / 8,
                "seed {seed}: grew past an eighth"
            );
        } else {
            assert_eq!(
                (size(&m), m.insts.len(), m.blocks.len()),
                before,
                "seed {seed}: rolled back"
            );
            found += 1;
        }
    }
    assert!(found > 0);
}

#[test]
fn only_arithmetic_leaves_a_loop() {
    let Kit {
        mut m,
        b: entry,
        reads,
        writes,
        ..
    } = kit();
    let i32t = m.int(32);
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let create = m.function(
        "dx.op.createHandleFromHeap",
        fty,
        Some(Attr::ReadNone),
        false,
    );
    let [head, exit] = std::array::from_fn(|_| m.new_block());
    let (zero, one, four) = (m.i32(0), m.i32(1), m.i32(4));
    let outside = m.call(entry, reads, vec![zero, zero]);
    m.terminate(entry, Term::Br(head));
    let count = m.phi(head, i32t);
    // Invariant arithmetic, a chain of it.
    let a = m.bin(head, Bin::Mul, outside, four);
    let b = m.bin(head, Bin::Add, a, one);
    // Invariant but not arithmetic: a load, a handle, a
    // condition, a division that could be by zero.
    let load = m.call(head, reads, vec![outside, one]);
    let handle = m.call(head, create, vec![outside, one]);
    let cond = m.cmp(head, pred::EQ, outside, zero);
    let by = m.bin(head, Bin::UDiv, four, outside);
    let varying = m.bin(head, Bin::Add, b, count);
    for v in [load, handle, by, varying] {
        m.call(head, writes, vec![zero, v]);
    }
    let z = m.cast(head, super::super::Cast::ZExt, cond, i32t);
    m.call(head, writes, vec![one, z]);
    let next = m.bin(head, Bin::Add, count, one);
    let more = m.cmp(head, pred::IULT, next, four);
    m.set_phi(count, vec![(zero, entry), (next, head)]);
    m.terminate(head, Term::CondBr(more, head, exit));
    m.terminate(exit, Term::Ret);
    assert!(m.hoist_invariants());
    verify(&m, "after");
    let has = |block: usize, v: V| m.blocks[block].body.iter().any(|&i| V::Inst(i) == v);
    assert!(
        has(entry, a) && has(entry, b),
        "the chain is in front of the loop"
    );
    for v in [load, handle, cond, by, varying] {
        assert!(has(head, v), "{v:?} stays");
    }
    m.write();
}

#[test]
fn derivatives_are_not_hoisted() {
    let mut m = Module::default();
    let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
    let fty = m.func_ty(f32t, vec![i32t, f32t]);
    m.ptr(fty);
    let unary = m.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let [entry, head, exit] = std::array::from_fn(|_| m.new_block());
    let (ddx, sin, x) = (m.i32(83), m.i32(13), m.f32(1.0f32.to_bits()));
    m.terminate(entry, Term::Br(head));
    let count = m.phi(head, i32t);
    let d = m.call(head, unary, vec![ddx, x]);
    let s = m.call(head, unary, vec![sin, x]);
    let (zero, one, four) = (m.i32(0), m.i32(1), m.i32(4));
    let next = m.bin(head, Bin::Add, count, one);
    let more = m.cmp(head, pred::IULT, next, four);
    m.set_phi(count, vec![(zero, entry), (next, head)]);
    m.terminate(head, Term::CondBr(more, head, exit));
    m.terminate(exit, Term::Ret);
    assert!(m.hoist_invariants());
    let has = |block: usize, v: V| m.blocks[block].body.iter().any(|&i| V::Inst(i) == v);
    assert!(has(entry, s) && has(head, d));
}

#[test]
fn jump_only_blocks_are_bypassed_but_loops_keep_their_edges() {
    let Kit {
        mut m,
        b: entry,
        reads,
        writes,
        ..
    } = kit();
    let [t, f, join, pre, head, latch, exit] = std::array::from_fn(|_| m.new_block());
    let (zero, one) = (m.i32(0), m.i32(1));
    let x = m.call(entry, reads, vec![zero, zero]);
    let c = m.cmp(entry, pred::NE, x, zero);
    m.terminate(entry, Term::CondBr(c, t, f));
    m.call(t, writes, vec![zero, one]);
    m.terminate(t, Term::Br(join));
    // Jump only: bypassed.
    m.terminate(f, Term::Br(join));
    m.terminate(join, Term::Br(pre));
    // Enters the loop: kept.
    m.terminate(pre, Term::Br(head));
    let d = m.cmp(head, pred::EQ, x, zero);
    m.terminate(head, Term::CondBr(d, latch, exit));
    // Closes the loop: kept.
    m.terminate(latch, Term::Br(head));
    m.terminate(exit, Term::Ret);
    assert!(m.forward_jumps());
    verify(&m, "after");
    let reached = m.reached();
    assert!(!reached[f] && !reached[join], "jump-only blocks gone");
    assert!(
        reached[pre] && reached[latch],
        "the preheader and latch stay"
    );
    let tree = m.dominator_tree();
    assert_eq!(loops(&tree, &Doms::new(&tree)).len(), 1);
    m.write();
}

/// The generator's shapes reach the passes they are for.
#[test]
fn the_generator_makes_limited_loops() {
    let limited = (1..=SEEDS).filter(|&s| wild_program(s).limit_abort.is_some());
    assert!(limited.count() > 100);
}

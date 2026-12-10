//! Conservative group-uniformity fixed-point analysis over DXIL values.
//!
//! A value is group-uniform (`uniform[i] == true`) only when every thread in a
//! compute workgroup (or draw wave/group) computes the exact same bit pattern,
//! including across group-uniform loops and reconvergent branches.

use super::opt::{Effect, Tree};
use super::{Attr, Module, Op, Term, V, successors};

/// Computes per-instruction group uniformity over reachable blocks.
pub(super) fn group_uniform(m: &Module, tree: &Tree, effects: &[Effect]) -> Vec<bool> {
    let n_insts = m.insts.len();
    let n_blocks = m.blocks.len();
    if n_blocks == 0 {
        return Vec::new();
    }

    let ipdom = post_dominators(m);
    let backedge = is_loop_header(m, tree);

    // Greatest fixed point: optimistically mark uniform-capable instructions
    // `true` and non-uniform instructions (`threadId*`, memory reads, wave ops,
    // writes) `false`, then iterate until stabilization.
    let mut uniform = vec![false; n_insts];
    for &b in &tree.order {
        for &p in &m.blocks[b].phis {
            uniform[p as usize] = true;
        }
        for &i in &m.blocks[b].body {
            uniform[i as usize] = can_be_uniform(m, effects, i);
        }
    }

    let mut exec_uniform = vec![false; n_blocks];
    for &b in &tree.order {
        exec_uniform[b] = true;
    }

    let is_u = |uniform: &[bool], v: V| match v {
        V::Const(_) | V::Func(_) | V::Global(_) => true,
        V::Inst(i) => uniform[i as usize],
    };
    let branch_edge_u = |m: &Module, uniform: &[bool], exec_u: &[bool], p: usize| -> bool {
        if !exec_u[p] {
            return false;
        }
        match m.blocks[p].term {
            Some(Term::Br(_)) => true,
            Some(Term::CondBr(c, t, f)) => t == f || is_u(uniform, c),
            _ => false,
        }
    };

    for _ in 0..(n_blocks + n_insts + 4) {
        let mut changed = false;

        // Recompute block execution uniformity from dominator / CFG state.
        let mut next_exec = vec![false; n_blocks];
        next_exec[0] = true;
        for &b in &tree.order[1..] {
            let preds = &tree.preds[b];
            let all_preds_u = !preds.is_empty()
                && preds
                    .iter()
                    .all(|&p| branch_edge_u(m, &uniform, &exec_uniform, p));
            let reconverged = !backedge[b]
                && tree.order.iter().any(|&d| {
                    d != b
                        && exec_uniform[d]
                        && matches!(m.blocks[d].term, Some(Term::CondBr(..)))
                        && ipdom[d] == b
                });
            next_exec[b] = all_preds_u || reconverged;
        }
        if next_exec != exec_uniform {
            exec_uniform = next_exec;
            changed = true;
        }

        // Recompute instruction value uniformity.
        for &b in &tree.order {
            let preds_u = !tree.preds[b].is_empty()
                && tree.preds[b]
                    .iter()
                    .all(|&p| branch_edge_u(m, &uniform, &exec_uniform, p));
            for &p in &m.blocks[b].phis {
                if !uniform[p as usize] {
                    continue;
                }
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    uniform[p as usize] = false;
                    changed = true;
                    continue;
                };
                let ok = preds_u && incoming.iter().all(|&(v, _)| is_u(&uniform, v));
                if !ok {
                    uniform[p as usize] = false;
                    changed = true;
                }
            }
            for &i in &m.blocks[b].body {
                if !uniform[i as usize] {
                    continue;
                }
                let ok = match &m.insts[i as usize].op {
                    Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(&uniform, *a) && is_u(&uniform, *b),
                    Op::Cast(_, v) | Op::Extract(v, _) => is_u(&uniform, *v),
                    Op::Select(c, t, f) => {
                        is_u(&uniform, *c) && is_u(&uniform, *t) && is_u(&uniform, *f)
                    }
                    Op::Gep(_, ptr, idx) => {
                        is_u(&uniform, *ptr) && idx.iter().all(|&x| is_u(&uniform, x))
                    }
                    Op::Load(ptr) => is_const_table_ptr(m, *ptr) && is_u(&uniform, *ptr),
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize]
                            .name
                            .strip_prefix("dx.op.")
                            .unwrap_or(&m.funcs[*f as usize].name);
                        if name.starts_with("createHandleFromHeap") {
                            // `nonUniform` (arg 3) may be conservatively set; uniformity depends on index+sampler.
                            args.get(1).is_none_or(|&idx| is_u(&uniform, idx))
                                && args.get(2).is_none_or(|&smp| is_u(&uniform, smp))
                        } else {
                            args.iter().all(|&a| is_u(&uniform, a))
                        }
                    }
                    _ => false,
                };
                if !ok {
                    uniform[i as usize] = false;
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    uniform
}

fn can_be_uniform(m: &Module, effects: &[Effect], i: u32) -> bool {
    match &m.insts[i as usize].op {
        Op::Bin(..)
        | Op::Cast(..)
        | Op::Cmp(..)
        | Op::Select(..)
        | Op::Extract(..)
        | Op::Gep(..)
        | Op::Phi(..) => true,
        Op::Load(ptr) => is_const_table_ptr(m, *ptr),
        Op::Call(f, _) => {
            let func = &m.funcs[*f as usize];
            let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
            if name.starts_with("groupId")
                || name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name.starts_with("createHandleFromHeap")
                || name.starts_with("annotateHandle")
            {
                return true;
            }
            if name.starts_with("threadId")
                || name.starts_with("flattenedThreadId")
                || name.starts_with("wave")
                || name.starts_with("quad")
            {
                return false;
            }
            matches!(effects[*f as usize], Effect::Pure)
                && func.attr == Some(Attr::ReadNone)
                && !name.contains("Lane")
        }
        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
    }
}

fn is_const_table_ptr(m: &Module, ptr: V) -> bool {
    let base = match ptr {
        V::Inst(g) => match &m.insts[g as usize].op {
            Op::Gep(_, base, _) => *base,
            _ => ptr,
        },
        _ => ptr,
    };
    matches!(base, V::Global(g) if m.globals[g as usize].init.is_some())
}

fn is_loop_header(m: &Module, tree: &Tree) -> Vec<bool> {
    let n = m.blocks.len();
    let mut rpo_idx = vec![usize::MAX; n];
    for (k, &b) in tree.order.iter().enumerate() {
        rpo_idx[b] = k;
    }
    let mut header = vec![false; n];
    for &b in &tree.order {
        if tree.preds[b]
            .iter()
            .any(|&p| rpo_idx[p] != usize::MAX && rpo_idx[p] >= rpo_idx[b])
        {
            header[b] = true;
        }
    }
    header
}

/// Immediate post-dominator per block using a virtual exit block `n`.
fn post_dominators(m: &Module) -> Vec<usize> {
    let n = m.blocks.len();
    let virt = n;
    let total = n + 1;

    let mut succs_rev: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut preds_rev: Vec<Vec<usize>> = vec![Vec::new(); total];
    // reason: `b` indexes the block list and both reverse-edge tables.
    #[allow(clippy::needless_range_loop)]
    for b in 0..n {
        let s = successors(m.blocks[b].term);
        if matches!(m.blocks[b].term, Some(Term::Ret)) {
            preds_rev[b].push(virt);
            succs_rev[virt].push(b);
        } else {
            for &t in s.iter() {
                preds_rev[b].push(t);
                succs_rev[t].push(b);
            }
        }
    }

    // Reverse postorder from virtual exit on reversed CFG.
    let mut seen = vec![false; total];
    let mut post = Vec::new();
    let mut stack = vec![(virt, 0usize)];
    seen[virt] = true;
    while let Some(top) = stack.last_mut() {
        let (u, k) = *top;
        top.1 += 1;
        match succs_rev[u].get(k) {
            Some(&v) if !seen[v] => {
                seen[v] = true;
                stack.push((v, 0));
            }
            Some(_) => {}
            None => {
                post.push(u);
                stack.pop();
            }
        }
    }
    post.reverse();

    let mut number = vec![usize::MAX; total];
    for (k, &b) in post.iter().enumerate() {
        number[b] = k;
    }

    let mut ipdom = vec![virt; total];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in post.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds_rev[b] {
                if ipdom[p] == usize::MAX || number[p] == usize::MAX {
                    continue;
                }
                if new == usize::MAX {
                    new = p;
                    continue;
                }
                let (mut x, mut y) = (p, new);
                while x != y {
                    while number[x] > number[y] {
                        x = ipdom[x];
                    }
                    while number[y] > number[x] {
                        y = ipdom[y];
                    }
                }
                new = x;
            }
            if new != usize::MAX && ipdom[b] != new {
                ipdom[b] = new;
                changed = true;
            }
        }
    }

    ipdom[..n].to_vec()
}

#[cfg(test)]
mod tests {
    use super::super::pred;
    use super::*;

    #[test]
    fn uniform_loop_and_divergent_diamond_distinguished() {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let tid = m.function("dx.op.threadIdInGroup.i32", gid_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let (entry, lhead, lbody, exit, div_t, div_f, join) = (
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
        );
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let g = m.call(entry, gid, vec![k0, k0]);
        let t = m.call(entry, tid, vec![k0, k0]);
        m.terminate(entry, Term::Br(lhead));

        let iv = m.phi(lhead, i32t);
        let lcond = m.cmp(lhead, pred::IULT, iv, g);
        m.terminate(lhead, Term::CondBr(lcond, lbody, exit));

        let next = m.bin(lbody, super::super::Bin::Add, iv, k1);
        m.terminate(lbody, Term::Br(lhead));
        m.set_phi(iv, vec![(k0, entry), (next, lbody)]);

        let dcond = m.cmp(exit, pred::EQ, t, k0);
        m.terminate(exit, Term::CondBr(dcond, div_t, div_f));
        m.terminate(div_t, Term::Br(join));
        m.terminate(div_f, Term::Br(join));
        let div_phi = m.phi(join, i32t);
        m.set_phi(div_phi, vec![(k1, div_t), (k2, div_f)]);
        m.terminate(join, Term::Ret);

        let tree = m.dominator_tree();
        let effects = m.effects();
        let u = group_uniform(&m, &tree, &effects);
        let V::Inst(gi) = g else { unreachable!() };
        let V::Inst(ti) = t else { unreachable!() };
        let V::Inst(ivi) = iv else { unreachable!() };
        let V::Inst(dp) = div_phi else { unreachable!() };
        assert!(u[gi as usize], "groupId is uniform");
        assert!(!u[ti as usize], "threadIdInGroup is divergent");
        assert!(u[ivi as usize], "uniform loop induction PHI stays uniform");
        assert!(!u[dp as usize], "divergent diamond PHI is non-uniform");
    }
}

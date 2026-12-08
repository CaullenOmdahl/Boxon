//! Cross-block uniform descriptor canonicalization and write-free SRV load
//! reuse across dominated blocks.

use std::collections::HashMap;

use super::opt::{Effect, Key, Tree, map_operands};
use super::uniformity;
use super::{Const, Module, Op, Term, V};

/// Clears `nonUniform` on `dx.op.createHandleFromHeap` when group-uniformity
/// proves its index is uniform, and reuses read-only SRV/heap loads across
/// dominated blocks whenever no `Effect::Writes` can intervene.
pub(super) fn run(m: &mut Module, tree: &Tree, effects: &[Effect]) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let uniform = uniformity::group_uniform(m, tree, effects);
    let mut changed = false;

    // 1. Canonicalize provably uniform `createHandleFromHeap(op, index, sampler, nonUniform=true)`
    // calls to `nonUniform=false` so downstream `REUSE` merges them.
    let no = m.bool(false);
    for &b in &tree.order {
        for &i in &m.blocks[b].body {
            if let Op::Call(f, args) = &m.insts[i as usize].op
                && m.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                && args.len() >= 4
                && m.int_k(args[3]).is_some_and(|k| k.1 != 0)
                && is_uniform(&uniform, args[1])
                && is_uniform(&uniform, args[2])
                && let Op::Call(_, args) = &mut m.insts[i as usize].op
            {
                args[3] = no;
                changed = true;
            }
        }
    }

    // 2. Cross-block reuse for read-only SRV loads (`Effect::Reads` whose
    // handle annotation does not carry the UAV bit `0x1000`) across dominated
    // blocks when no write intervenes along any path from `idom[b]` to `b`.
    let block_writes: Vec<bool> = m
        .blocks
        .iter()
        .map(|blk| {
            blk.body
                .iter()
                .any(|&i| m.class(effects, i) == Effect::Writes)
        })
        .collect();
    let any_writes = block_writes.iter().any(|&w| w);

    let mut idom = vec![usize::MAX; m.blocks.len()];
    idom[0] = 0;
    for (p, kids) in tree.children.iter().enumerate() {
        for &c in kids {
            idom[c] = p;
        }
    }

    let mut read_srv_handles = vec![false; m.insts.len()];
    for blk in &m.blocks {
        for &i in &blk.body {
            if is_srv_handle(m, i) {
                read_srv_handles[i as usize] = true;
            }
        }
    }

    let mut repl: Vec<Option<V>> = vec![None; m.insts.len()];
    let mut srv_cache: HashMap<Key, V> = HashMap::new();

    enum Step {
        Enter(usize),
        Leave(Option<HashMap<Key, V>>, Vec<Key>),
    }

    let mut steps = vec![Step::Enter(0)];
    while let Some(step) = steps.pop() {
        let b = match step {
            Step::Enter(b) => b,
            Step::Leave(saved, added) => {
                if let Some(prev) = saved {
                    srv_cache = prev;
                } else {
                    for k in added {
                        srv_cache.remove(&k);
                    }
                }
                continue;
            }
        };

        let mut saved =
            if b != 0 && any_writes && !path_write_free(m, tree, &block_writes, idom[b], b) {
                Some(std::mem::take(&mut srv_cache))
            } else {
                None
            };
        let mut added = Vec::new();

        let body = std::mem::take(&mut m.blocks[b].body);
        let mut kept = Vec::with_capacity(body.len());
        for i in body {
            map_operands(&mut m.insts[i as usize].op, |v| resolve(&repl, v));
            let class = m.class(effects, i);
            if class == Effect::Writes {
                if saved.is_none() {
                    saved = Some(std::mem::take(&mut srv_cache));
                } else {
                    srv_cache.clear();
                }
                added.clear();
                kept.push(i);
                continue;
            }

            if class == Effect::Reads
                && is_srv_load(m, &read_srv_handles, i)
                && let Some(key) = m.key(i)
            {
                if let Some(&first) = srv_cache.get(&key) {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if saved.is_none() {
                    added.push(key.clone());
                }
                srv_cache.insert(key, V::Inst(i));
            }
            kept.push(i);
        }
        m.blocks[b].body = kept;
        steps.push(Step::Leave(saved, added));
        for &c in tree.children[b].iter().rev() {
            steps.push(Step::Enter(c));
        }
    }

    if changed {
        for blk in &mut m.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut m.insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
    }
    changed
}

fn is_uniform(uniform: &[bool], v: V) -> bool {
    match v {
        V::Const(_) | V::Func(_) | V::Global(_) => true,
        V::Inst(i) => uniform[i as usize],
    }
}

fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Checks whether every path from `dom = idom[b]` to `b` passes through zero
/// intermediate `Writes` blocks (excluding `dom` itself, and checking `b` if a
/// cycle returns to `b`).
fn path_write_free(m: &Module, tree: &Tree, block_writes: &[bool], dom: usize, b: usize) -> bool {
    if dom == usize::MAX || tree.preds[b].is_empty() {
        return false;
    }
    if tree.preds[b] == [dom] {
        return true;
    }
    let mut visited = vec![false; m.blocks.len()];
    let mut stack = Vec::new();
    for &p in &tree.preds[b] {
        if p != dom {
            if block_writes[p] {
                return false;
            }
            if !visited[p] {
                visited[p] = true;
                stack.push(p);
            }
        }
    }
    while let Some(cur) = stack.pop() {
        for &p in &tree.preds[cur] {
            if p == dom {
                continue;
            }
            if (p == b && block_writes[b]) || block_writes[p] {
                return false;
            }
            if !visited[p] {
                visited[p] = true;
                stack.push(p);
            }
        }
    }
    true
}

fn is_srv_handle(m: &Module, i: u32) -> bool {
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return false;
    };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let Some(&V::Const(props)) = args.get(2) else {
        return false;
    };
    let Const::Aggregate(fields) = &m.consts[props as usize].1 else {
        return false;
    };
    let Some((_, Const::Int(kind))) = fields.first().map(|&id| &m.consts[id as usize]) else {
        return false;
    };
    (*kind & 0x1000) == 0
}

fn is_srv_load(m: &Module, srv_handles: &[bool], i: u32) -> bool {
    let Op::Call(f, args) = &m.insts[i as usize].op else {
        return false;
    };
    let name = &m.funcs[*f as usize].name;
    if !name.starts_with("dx.op.rawBufferLoad") && !name.starts_with("dx.op.bufferLoad") {
        return false;
    }
    matches!(args.get(1), Some(&V::Inst(h)) if srv_handles[h as usize])
}

#[cfg(test)]
mod tests {
    use super::super::opt::DEFAULT;
    use super::super::pred;
    use super::super::{Attr, Bin, Term};
    use super::*;

    #[test]
    fn uniform_heap_handle_clears_nonuniform_and_reuses_srv_load_across_blocks() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let h_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let a_ty = m.func_ty(handle, vec![i32t, handle, props]);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let ld_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let st_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, f32t]);
        let main_ty = m.func_ty(void, vec![]);
        for ft in [h_ty, a_ty, gid_ty, ld_ty, st_ty, main_ty] {
            m.ptr(ft);
        }

        let fn_heap = m.function("dx.op.createHandleFromHeap", h_ty, Some(Attr::ReadNone), false);
        let fn_ann = m.function("dx.op.annotateHandle", a_ty, Some(Attr::ReadNone), false);
        let fn_gid = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let fn_ld = m.function("dx.op.rawBufferLoad.f32", ld_ty, Some(Attr::ReadOnly), false);
        let fn_st = m.function("dx.op.rawBufferStore.f32", st_ty, Some(Attr::NoUnwind), false);
        m.function("main", main_ty, None, true);

        let (b0, b1, exit) = (m.new_block(), m.new_block(), m.new_block());
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_ld = m.i32(139);
        let mask1 = m.i8(1);
        let c_false = m.bool(false);
        let c_true = m.bool(true);
        let k11 = m.i32(11);
        let k11u = m.i32(11 | 0x1000);
        let srv_props = m.aggregate(props, &[k11, k0]);
        let uav_props = m.aggregate(props, &[k11u, k0]);

        let g = m.call(b0, fn_gid, vec![k0, k0]);
        let h_srv1 = m.call(b0, fn_heap, vec![op_heap, g, c_false, c_true]);
        let a_srv1 = m.call(b0, fn_ann, vec![op_ann, h_srv1, srv_props]);
        let l1 = m.call(b0, fn_ld, vec![op_ld, a_srv1, k0, k0, mask1, k4]);
        let cond = m.cmp(b0, pred::NE, g, k0);
        m.terminate(b0, Term::CondBr(cond, b1, exit));

        let h_srv2 = m.call(b1, fn_heap, vec![op_heap, g, c_false, c_true]);
        let a_srv2 = m.call(b1, fn_ann, vec![op_ann, h_srv2, srv_props]);
        let l2 = m.call(b1, fn_ld, vec![op_ld, a_srv2, k0, k0, mask1, k4]);
        let v1 = m.extract(b1, l1, 0);
        let v2 = m.extract(b1, l2, 0);
        let sum = m.bin(b1, Bin::Add, v1, v2);
        let h_uav = m.call(b1, fn_heap, vec![op_heap, k1, c_false, c_false]);
        let a_uav = m.call(b1, fn_ann, vec![op_ann, h_uav, uav_props]);
        let _ = m.call(b1, fn_st, vec![k0, a_uav, k0, k0, sum]);
        m.terminate(b1, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise(DEFAULT | crate::emit::bitcode::opt::EXTRA);

        let heap_calls: Vec<_> = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap")
            })
            .copied()
            .collect();
        assert_eq!(heap_calls.len(), 2, "expected 1 merged SRV heap handle + 1 UAV handle");
        let ld_calls = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32")
            })
            .count();
        assert_eq!(ld_calls, 1, "dominated block should reuse SRV load from b0");
    }
}

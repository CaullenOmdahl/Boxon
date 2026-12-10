//! Post-lowering CFG simplification, dead-code elimination, float-PHI retyping,
//! and module usage/table/function cleanup for [`Module`].
//!
//! All methods in this module operate single-threaded on `&self` or `&mut self`
//! (`Module`), mutating `blocks`, `insts`, `globals`, `funcs`, `func_ids`, and
//! `mds` in place while preserving exact shader semantics:
//!
//! - [`Module::prune`]: folds constant conditional branches into unconditional
//!   branches and strips unreachable predecessor edges from `Op::Phi` nodes.
//! - [`Module::drop_dead`]: marks effectful instructions and reachable branch
//!   conditions live, propagates backward through operands, narrows
//!   `dx.op.rawBufferLoad` masks to the highest live extracted component, clears
//!   unreachable blocks, and compacts unused global tables and external
//!   function declarations (keeping `main` at index `0`).
//! - [`Module::usage`]: scans reachable blocks to compute the [`Usage`] flags
//!   required by DXIL validation.
//! - [`Module::simplify_cfg`]: collapses degenerate `CondBr(c, t, t)` branches,
//!   bypasses empty trampoline blocks, and merges single-predecessor `Br(b)`
//!   chains.
//! - [`Module::retype_float_phis`]: retypes `i32` `Op::Phi` and `Op::Select`
//!   chains that exclusively transport bitcast `f32` values (plus non-NaN bit
//!   constants or `undef`) into `f32` to eliminate `bitcast` churn.

use std::collections::{HashMap, HashSet};

use super::super::{
    Cast, Const, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors,
};
use super::{Effect, Usage, map_operands, resolve};

impl Module {
    /// [`FOLD`](super::FOLD): a branch on a constant goes one way. The side not
    /// taken loses the branching block's values at its joins, and so do the
    /// joins of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    pub(super) fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`](super::DEAD): keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(super) fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        self.narrow_raw_loads(&live);
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// A live `dx.op.rawBufferLoad` whose result only live `Extract`s read,
    /// of components 0 to 3, asks for components 0 up to the highest one
    /// read and no more (its mask, argument 4). The same values reach every
    /// read; dwords nothing reads are not asked for, so a load near a view's
    /// end does not reach past it for them. Any other read of the result
    /// (the status, component 4, or the whole value) leaves the mask alone.
    fn narrow_raw_loads(&mut self, live: &[bool]) {
        // Per load: the highest component read, or `None` once something
        // else reads it.
        let mut most: HashMap<u32, Option<u32>> = HashMap::new();
        let loads: Vec<u32> = (0..self.insts.len() as u32)
            .filter(|&i| {
                live[i as usize]
                    && matches!(&self.insts[i as usize].op, Op::Call(f, args)
                        if args.len() == 6 && self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad"))
            })
            .collect();
        if loads.is_empty() {
            return;
        }
        for &i in &loads {
            most.insert(i, Some(0));
        }
        for (i, inst) in self.insts.iter().enumerate() {
            if !live[i] {
                continue;
            }
            match &inst.op {
                Op::Extract(V::Inst(src), n) if most.contains_key(src) => {
                    let entry = most.get_mut(src).unwrap();
                    *entry = match *entry {
                        Some(m) if *n <= 3 => Some(m.max(*n)),
                        _ => None,
                    };
                }
                op => for_each_operand(op, |v| {
                    if let V::Inst(src) = v
                        && let Some(entry) = most.get_mut(&src)
                    {
                        *entry = None;
                    }
                }),
            }
        }
        for i in loads {
            let Some(Some(m)) = most.get(&i).copied() else {
                continue;
            };
            let want = (1u8 << (m + 1)) - 1;
            let Op::Call(_, args) = &self.insts[i as usize].op else {
                continue;
            };
            let V::Const(c) = args[4] else { continue };
            let Const::Int(old) = self.consts[c as usize].1 else {
                continue;
            };
            // Only ever fewer components, never a different set.
            if (old as u8) & want != want || old as u8 == want {
                continue;
            }
            let mask = self.i8(want);
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[4] = mask;
            }
        }
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    /// Simplifies the control-flow graph:
    /// - Collapses degenerate `CondBr(c, t, t)` to `Br(t)`.
    /// - Bypasses empty trampoline blocks (`phis.is_empty() && body.is_empty()`).
    /// - Merges single-predecessor `Br(b)` chains into their predecessor.
    pub(crate) fn simplify_cfg(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut total_changed = false;
        loop {
            let mut round_changed = false;
            let reached = self.reached();

            // 1. Collapse `CondBr(c, t, t)` -> `Br(t)` when target PHIs agree on `b`.
            // reason: `b` indexes several parallel per-block tables; an iterator over one would not help.
            #[allow(clippy::needless_range_loop)]
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let ok = self.blocks[t].phis.iter().all(|&p| {
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        return false;
                    };
                    let mut seen = None;
                    for &(v, from) in inc {
                        if from == b {
                            match seen {
                                None => seen = Some(v),
                                Some(prev) if prev == v => {}
                                Some(_) => return false,
                            }
                        }
                    }
                    true
                });
                if !ok {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        inc.retain(|&(_, from)| {
                            if from != b {
                                true
                            } else if !kept_one {
                                kept_one = true;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                round_changed = true;
            }

            // Compute reached predecessors after folding same-target branches.
            let reached = self.reached();
            let mut preds = vec![Vec::new(); self.blocks.len()];
            // reason: `b` indexes several parallel per-block tables; an iterator over one would not help.
            #[allow(clippy::needless_range_loop)]
            for b in 0..self.blocks.len() {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    preds[s].push(b);
                }
            }

            // 2. Bypass empty trampoline blocks (`u != 0`).
            for u in 1..self.blocks.len() {
                if !reached[u] || preds[u].is_empty() {
                    continue;
                }
                let blk = &self.blocks[u];
                let Some(Term::Br(t)) = blk.term else {
                    continue;
                };
                if t == u || !blk.phis.is_empty() || !blk.body.is_empty() {
                    continue;
                }
                // Check predecessor uniqueness and avoid creating duplicate edges to `t` with PHIs.
                let t_has_phis = !self.blocks[t].phis.is_empty();
                let mut seen_p = HashSet::new();
                let safe = preds[u].iter().all(|&p| {
                    if p == u {
                        return false;
                    }
                    if !t_has_phis {
                        return true;
                    }
                    seen_p.insert(p) && !successors(self.blocks[p].term).contains(&t)
                });
                if !safe {
                    continue;
                }
                for &p in &preds[u] {
                    match self.blocks[p].term {
                        Some(Term::Br(dst)) if dst == u => {
                            self.blocks[p].term = Some(Term::Br(t));
                        }
                        Some(Term::CondBr(c, dt, df)) => {
                            let nt = if dt == u { t } else { dt };
                            let nf = if df == u { t } else { df };
                            self.blocks[p].term = Some(Term::CondBr(c, nt, nf));
                        }
                        _ => {}
                    }
                }
                for &phi_id in &self.blocks[t].phis {
                    if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                        let val = inc.iter().find(|&&(_, from)| from == u).map(|&(v, _)| v);
                        inc.retain(|&(_, from)| from != u);
                        if let Some(v) = val {
                            for &p in &preds[u] {
                                inc.push((v, p));
                            }
                        }
                    }
                }
                self.blocks[u].term = None;
                round_changed = true;
                break;
            }
            if round_changed {
                total_changed = true;
                continue;
            }

            // 3. Merge single-predecessor `Br(b)` chains.
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut merged = false;
            // reason: `p` indexes several parallel per-block tables; an iterator over one would not help.
            #[allow(clippy::needless_range_loop)]
            for p in 0..self.blocks.len() {
                if !reached[p] {
                    continue;
                }
                let Some(Term::Br(b)) = self.blocks[p].term else {
                    continue;
                };
                if b == 0 || b == p || preds[b].len() != 1 || preds[b][0] != p {
                    continue;
                }
                let phis = std::mem::take(&mut self.blocks[b].phis);
                let mut phi_ok = true;
                for &phi_id in &phis {
                    if let Op::Phi(inc) = &self.insts[phi_id as usize].op
                        && let [(v, from)] = inc[..]
                        && from == p
                        && v != V::Inst(phi_id)
                    {
                        repl[phi_id as usize] = Some(v);
                    } else {
                        phi_ok = false;
                        break;
                    }
                }
                if !phi_ok {
                    self.blocks[b].phis = phis;
                    continue;
                }
                let mut b_body = std::mem::take(&mut self.blocks[b].body);
                let b_term = self.blocks[b].term.take();
                self.blocks[p].body.append(&mut b_body);
                self.blocks[p].term = b_term;
                for &s in successors(b_term).iter() {
                    for &phi_id in &self.blocks[s].phis {
                        if let Op::Phi(inc) = &mut self.insts[phi_id as usize].op {
                            for &mut (_, ref mut from) in inc.iter_mut() {
                                if *from == b {
                                    *from = p;
                                }
                            }
                        }
                    }
                }
                merged = true;
                round_changed = true;
                break;
            }
            if merged {
                let has_repl = repl.iter().any(|r| r.is_some());
                if has_repl {
                    let reached = self.reached();
                    for (blk_idx, blk) in self.blocks.iter_mut().enumerate() {
                        if !reached[blk_idx] {
                            continue;
                        }
                        if let Some(Term::CondBr(c, t, f)) = blk.term {
                            blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                        }
                        for &i in blk.phis.iter().chain(&blk.body) {
                            map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                        }
                    }
                }
            }
            if round_changed {
                total_changed = true;
            } else {
                break;
            }
        }
        if total_changed {
            let reached = self.reached();
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &p in &blk.phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        inc.retain(|&(_, from)| reached[from]);
                    }
                }
            }
        }
        total_changed
    }

    /// Retypes `i32` block-entry PHIs (and `Select`s) that strictly transport
    /// bitcast `f32` values into `f32` operations, eliminating `bitcast` churn.
    pub(crate) fn retype_float_phis(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let i32t = self.int(32);
        let f32t = self.float();
        let reached = self.reached();
        let n = self.insts.len();
        let mut cand = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                if inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..)) {
                    cand[i as usize] = true;
                }
            }
        }
        if !cand.iter().any(|&c| c) {
            return false;
        }

        let is_float_const = |v: V| -> Option<u32> {
            let V::Const(ci) = v else { return None };
            match self.consts[ci as usize].1 {
                Const::Int(x) => {
                    let bits = (x as u64 & 0xFFFF_FFFF) as u32;
                    (!f32::from_bits(bits).is_nan()).then_some(bits)
                }
                _ => None,
            }
        };
        let is_undef_i32 = |v: V| matches!(v, V::Const(ci) if self.consts[ci as usize] == (i32t, Const::Undef));
        let is_f32_bitcast = |v: V| -> Option<V> {
            let V::Inst(j) = v else { return None };
            match self.insts[j as usize].op {
                Op::Cast(Cast::Bitcast, inner) if self.type_of(inner) == f32t => Some(inner),
                _ => None,
            }
        };

        // Fixed-point elimination of invalid float-carrying candidates.
        loop {
            let mut pruned = false;
            // 1. Check operands of each candidate.
            for i in 0..n {
                if !cand[i] {
                    continue;
                }
                let ok_src = |v: V| {
                    matches!(v, V::Inst(s) if cand[s as usize])
                        || is_f32_bitcast(v).is_some()
                        || is_undef_i32(v)
                        || is_float_const(v).is_some()
                };
                let ok = match &self.insts[i].op {
                    Op::Phi(inc) => inc.iter().all(|&(v, _)| ok_src(v)),
                    Op::Select(_, t, f) => ok_src(*t) && ok_src(*f),
                    _ => false,
                };
                if !ok {
                    cand[i] = false;
                    pruned = true;
                }
            }

            // 2. Check every reachable consumer of each candidate.
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                    && cand[c as usize]
                {
                    cand[c as usize] = false;
                    pruned = true;
                }
                for &u in blk.phis.iter().chain(&blk.body) {
                    let check_val = |v: V, cand: &mut [bool], pruned: &mut bool| {
                        if let V::Inst(s) = v
                            && cand[s as usize]
                        {
                            let valid_user = if cand[u as usize] {
                                match &self.insts[u as usize].op {
                                    Op::Phi(_) => true,
                                    Op::Select(cond, _, _) => *cond != v,
                                    _ => false,
                                }
                            } else {
                                self.insts[u as usize].ty == f32t
                                    && matches!(
                                        self.insts[u as usize].op,
                                        Op::Cast(Cast::Bitcast, inner) if inner == v
                                    )
                            };
                            if !valid_user {
                                cand[s as usize] = false;
                                *pruned = true;
                            }
                        }
                    };
                    let op = self.insts[u as usize].op.clone();
                    for_each_operand(&op, |v| check_val(v, &mut cand, &mut pruned));
                }
            }
            for md in &self.mds {
                if let MdDef::Value(_, V::Inst(i)) = md
                    && cand[*i as usize]
                {
                    cand[*i as usize] = false;
                    pruned = true;
                }
            }

            if !pruned {
                break;
            }
        }

        // Only retype components connected to at least one actual float bitcast
        // (avoids retyping isolated constant-zero or undef integer PHIs).
        // Propagate along BOTH directions of candidate edges so every operand
        // candidate of a retyped node stays retyped.
        let mut connected = vec![false; n];
        let mut work = Vec::new();
        for i in 0..n {
            if !cand[i] {
                continue;
            }
            let has_src = match &self.insts[i].op {
                Op::Phi(inc) => inc.iter().any(|&(v, _)| is_f32_bitcast(v).is_some()),
                Op::Select(_, t, f) => {
                    is_f32_bitcast(*t).is_some() || is_f32_bitcast(*f).is_some()
                }
                _ => false,
            };
            if has_src {
                connected[i] = true;
                work.push(i as u32);
            }
        }
        while let Some(u) = work.pop() {
            let push_if_cand = |v: V, connected: &mut [bool], work: &mut Vec<u32>| {
                if let V::Inst(s) = v
                    && cand[s as usize]
                    && !connected[s as usize]
                {
                    connected[s as usize] = true;
                    work.push(s);
                }
            };
            match &self.insts[u as usize].op {
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        push_if_cand(v, &mut connected, &mut work);
                    }
                }
                Op::Select(_, t, f) => {
                    push_if_cand(*t, &mut connected, &mut work);
                    push_if_cand(*f, &mut connected, &mut work);
                }
                _ => {}
            }
            for i in 0..n {
                if cand[i] && !connected[i] {
                    let reads_u = match &self.insts[i].op {
                        Op::Phi(inc) => inc.iter().any(|&(v, _)| v == V::Inst(u)),
                        Op::Select(_, t, f) => *t == V::Inst(u) || *f == V::Inst(u),
                        _ => false,
                    };
                    if reads_u {
                        connected[i] = true;
                        work.push(i as u32);
                    }
                }
            }
        }
        for i in 0..n {
            cand[i] &= connected[i];
        }
        if !cand.iter().any(|&c| c) {
            return false;
        }

        let undef_f32 = self.undef(f32t);
        for i in 0..n {
            if !cand[i] {
                continue;
            }
            let unwrap = |m: &mut Module, v: V| -> V {
                if let V::Inst(s) = v
                    && cand[s as usize]
                {
                    return v;
                }
                if let V::Inst(j) = v
                    && let Op::Cast(Cast::Bitcast, inner) = m.insts[j as usize].op
                {
                    return inner;
                }
                if let V::Const(ci) = v {
                    match m.consts[ci as usize].1 {
                        Const::Undef => return undef_f32,
                        Const::Int(x) => return m.f32((x as u64 & 0xFFFF_FFFF) as u32),
                        _ => {}
                    }
                }
                v
            };
            self.insts[i].ty = f32t;
            match self.insts[i].op.clone() {
                Op::Phi(mut inc) => {
                    for entry in &mut inc {
                        entry.0 = unwrap(self, entry.0);
                    }
                    self.insts[i].op = Op::Phi(inc);
                }
                Op::Select(c, t, f) => {
                    let nt = unwrap(self, t);
                    let nf = unwrap(self, f);
                    self.insts[i].op = Op::Select(c, nt, nf);
                }
                _ => {}
            }
        }
        true
    }
}

//! The `#261` passes that change the control-flow graph: jump-only blocks
//! bypassed ([`JUMPS`](super::JUMPS)), side-entered loop tails duplicated
//! ([`TAILDUP`](super::TAILDUP)) and iteration-limit exits routed through
//! the loop's own exit ([`LIMITEXIT`](super::LIMITEXIT)), with the loop
//! analysis [`licm`](super::licm) shares and the SSA repair both need.
//!
//! Single-threaded over the `&mut Module` it is given; nothing outside the
//! module's `blocks` and `insts` (and the constants it adds) is changed.
//! Blocks no branch reaches are left as they are: nothing writes them.

use std::collections::{BTreeMap, HashMap};

use super::super::{
    Attr, Bin, Block, Inst, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors,
};
use super::{Effect, Tree, map_operands};

/// A block copied by [`Module::duplicate_tails`] has at most this many
/// instructions.
const TAIL_MOST: usize = 48;

/// Dominance by the numbers of a walk of the dominator tree.
pub(super) struct Doms {
    enter: Vec<usize>,
    leave: Vec<usize>,
    /// Per block, its immediate dominator (itself for the entry).
    pub(super) idom: Vec<usize>,
}

impl Doms {
    pub(super) fn new(tree: &Tree) -> Doms {
        let n = tree.children.len();
        let mut d = Doms {
            enter: vec![usize::MAX; n],
            leave: vec![0; n],
            idom: (0..n).collect(),
        };
        let mut clock = 0;
        let mut stack = vec![(0usize, 0usize)];
        d.enter[0] = 0;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match tree.children[b].get(k) {
                Some(&c) => {
                    clock += 1;
                    d.enter[c] = clock;
                    d.idom[c] = b;
                    stack.push((c, 0));
                }
                None => {
                    d.leave[b] = clock;
                    stack.pop();
                }
            }
        }
        d
    }

    /// Whether every path to `b` goes through `a` (both reached).
    pub(super) fn dominates(&self, a: usize, b: usize) -> bool {
        self.enter[a] <= self.enter[b] && self.enter[b] <= self.leave[a]
    }
}

/// A natural loop: the blocks that reach a back edge to `header` without
/// passing it.
pub(super) struct Loop {
    pub(super) header: usize,
    pub(super) body: Vec<bool>,
    pub(super) size: usize,
    /// The sources of the back edges.
    pub(super) latches: Vec<usize>,
}

/// The loops, smallest first (so a loop comes before those around it).
pub(super) fn loops(tree: &Tree, doms: &Doms) -> Vec<Loop> {
    let mut latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &h in &tree.order {
        for &p in &tree.preds[h] {
            if doms.dominates(h, p) {
                let of = latches.entry(h).or_default();
                if !of.contains(&p) {
                    of.push(p);
                }
            }
        }
    }
    let mut out: Vec<Loop> = latches
        .into_iter()
        .map(|(header, latches)| {
            let mut body = vec![false; tree.preds.len()];
            body[header] = true;
            let mut size = 1;
            let mut work = latches.clone();
            while let Some(b) = work.pop() {
                if !body[b] {
                    body[b] = true;
                    size += 1;
                    work.extend(&tree.preds[b]);
                }
            }
            Loop {
                header,
                body,
                size,
                latches,
            }
        })
        .collect();
    out.sort_by_key(|l| l.size);
    out
}

/// One variable being made SSA again: `defs` are its values at the end of the
/// blocks that make it, and a path with none brings `none`.
struct Rejoin<'a> {
    preds: &'a [Vec<usize>],
    defs: HashMap<usize, V>,
    entry: HashMap<usize, V>,
    pending: Vec<(V, usize)>,
    none: V,
}

impl<'a> Rejoin<'a> {
    fn new(preds: &'a [Vec<usize>], none: V) -> Self {
        Rejoin {
            preds,
            defs: HashMap::new(),
            entry: HashMap::new(),
            pending: Vec::new(),
            none,
        }
    }

    fn at_end(&mut self, m: &mut Module, ty: Ty, b: usize) -> V {
        match self.defs.get(&b) {
            Some(&v) => v,
            None => self.at_entry(m, ty, b),
        }
    }

    /// The value on entering `b`: up the single-predecessor chain to a
    /// definition or a join, which gets a phi (filled by [`Self::finish`]).
    fn at_entry(&mut self, m: &mut Module, ty: Ty, mut b: usize) -> V {
        let mut chain = Vec::new();
        let v = loop {
            if let Some(&v) = self.entry.get(&b) {
                break v;
            }
            chain.push(b);
            match self.preds[b][..] {
                [] => break self.none,
                [p] => match self.defs.get(&p) {
                    Some(&v) => break v,
                    None if chain.contains(&p) => break self.none,
                    None => b = p,
                },
                _ => {
                    let phi = m.phi(b, ty);
                    self.pending.push((phi, b));
                    break phi;
                }
            }
        };
        for b in chain {
            self.entry.insert(b, v);
        }
        v
    }

    /// Fills the phis made so far (filling one may make more).
    fn finish(&mut self, m: &mut Module, ty: Ty) {
        while let Some((phi, b)) = self.pending.pop() {
            let preds = self.preds;
            let incoming = preds[b]
                .iter()
                .map(|&p| (self.at_end(m, ty, p), p))
                .collect();
            m.set_phi(phi, incoming);
        }
    }
}

/// What a pass that may give up puts back.
struct Snapshot {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
}

impl Module {
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            blocks: self.blocks.clone(),
            insts: self.insts.clone(),
        }
    }

    fn restore(&mut self, s: Snapshot) {
        self.tags.retain(|&i, _| (i as usize) < s.insts.len());
        self.blocks = s.blocks;
        self.insts = s.insts;
    }

    /// Whether a value of `v`'s type may be joined by a phi in DXIL (not a
    /// handle, an aggregate or a pointer).
    fn joinable(&self, v: V) -> bool {
        matches!(
            self.types[self.type_of(v).0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double
        )
    }

    fn zero_of(&mut self, v: V) -> V {
        let ty = self.type_of(v);
        match self.types[ty.0 as usize] {
            TypeDef::Float => self.f32(0),
            TypeDef::Int(_) => self.int_const(ty, 0),
            _ => self.undef(ty),
        }
    }

    /// Points `b`'s branches to `from` at `to`.
    fn retarget(&mut self, b: usize, from: usize, to: usize) {
        let pick = |t: usize| if t == from { to } else { t };
        self.blocks[b].term = match self.blocks[b].term {
            Some(Term::Br(t)) => Some(Term::Br(pick(t))),
            Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, pick(t), pick(f))),
            other => other,
        };
    }

    fn phi_value(&self, phi: u32, from: usize) -> Option<V> {
        match &self.insts[phi as usize].op {
            Op::Phi(inc) => inc.iter().find(|x| x.1 == from).map(|x| x.0),
            _ => None,
        }
    }

    /// [`JUMPS`](super::JUMPS): a block with nothing but a jump is left out
    /// and its predecessors jump to where it did. Not a loop's header, nor a
    /// block that enters or closes a loop (the loop keeps its preheader and
    /// latch), nor where that would make two edges between one pair of
    /// blocks.
    // INVARIANT (#261): no block jumping to a loop header is bypassed, so no
    // loop gains a second back edge or entry.
    pub(super) fn forward_jumps(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let doms = Doms::new(&tree);
        let mut header = vec![false; self.blocks.len()];
        for l in loops(&tree, &doms) {
            header[l.header] = true;
        }
        let mut preds = tree.preds.clone();
        let mut changed = false;
        for &u in tree.order.iter().skip(1) {
            let blk = &self.blocks[u];
            let Some(Term::Br(t)) = blk.term else {
                continue;
            };
            if t == u || header[u] || header[t] || !blk.phis.is_empty() || !blk.body.is_empty() {
                continue;
            }
            let from = preds[u].clone();
            let one_edge_each = from.iter().enumerate().all(|(k, &p)| {
                p != u && !from[..k].contains(&p) && !successors(self.blocks[p].term).contains(&t)
            });
            if from.is_empty() || !one_edge_each {
                continue;
            }
            for &p in &from {
                self.retarget(p, u, t);
            }
            for k in 0..self.blocks[t].phis.len() {
                let phi = self.blocks[t].phis[k];
                let value = self.phi_value(phi, u);
                if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                    inc.retain(|x| x.1 != u);
                    if let Some(v) = value {
                        inc.extend(from.iter().map(|&p| (v, p)));
                    }
                }
            }
            preds[t].retain(|&p| p != u);
            preds[t].extend(&from);
            preds[u].clear();
            self.blocks[u].term = None;
            changed = true;
        }
        changed
    }

    /// A join inside a loop that its dominator does not always reach before
    /// the iteration ends (a path goes round it to a back edge), with one
    /// way out, and small and safe to copy.
    fn side_entered_tail(&self, tree: &Tree, doms: &Doms, all: &[Loop]) -> Option<usize> {
        let effects = self.effects();
        tree.order.iter().copied().find(|&t| {
            // The innermost loop around it.
            let Some(l) = all.iter().find(|l| l.body[t]) else {
                return false;
            };
            let Some(Term::Br(s)) = self.blocks[t].term else {
                return false;
            };
            let preds = &tree.preds[t];
            let distinct = preds
                .iter()
                .enumerate()
                .all(|(k, p)| !preds[..k].contains(p));
            if t == l.header
                || s == t
                || all.iter().any(|o| o.header == s || o.header == t)
                || preds.len() < 2
                || !distinct
                || !preds.iter().all(|&p| l.body[p])
                || self.blocks[t].body.len() > TAIL_MOST
                || !self.blocks[t]
                    .body
                    .iter()
                    .all(|&i| self.copyable(&effects, i))
            {
                return false;
            }
            // Round `t` from its dominator to a back edge.
            let mut seen = vec![false; self.blocks.len()];
            let mut work = vec![doms.idom[t]];
            while let Some(b) = work.pop() {
                if l.latches.contains(&b) && b != t {
                    return true;
                }
                for &n in successors(self.blocks[b].term).iter() {
                    if n != t && n != l.header && l.body[n] && !seen[n] {
                        seen[n] = true;
                        work.push(n);
                    }
                }
            }
            false
        })
    }

    /// Whether a second copy of instruction `i` means the same: nothing that
    /// depends on which lanes run it together.
    fn copyable(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => {
                let f_ = &self.funcs[*f as usize];
                effects[*f as usize] != Effect::Lanes
                    && f_.attr != Some(Attr::NoDuplicate)
                    && !f_.name.starts_with("dx.op.sample")
                    && !f_.name.starts_with("dx.op.calculateLOD")
            }
            _ => true,
        }
    }

    /// Copies `t` for every predecessor but its first, and repairs the reads
    /// of its values elsewhere. Nothing happens, and `false`, where such a
    /// value cannot be joined.
    fn duplicate_block(&mut self, tree: &Tree, t: usize) -> bool {
        let Some(Term::Br(s)) = self.blocks[t].term else {
            return false;
        };
        let defs: Vec<u32> = self.blocks[t]
            .phis
            .iter()
            .chain(&self.blocks[t].body)
            .copied()
            .collect();
        let is_def: HashMap<u32, usize> = defs.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        // Reads outside `t`: (block, instruction or terminator, def, edge).
        let mut used = vec![false; defs.len()];
        for &b in tree.order.iter().filter(|&&b| b != t) {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    // What `s` takes from `t` is given it edge by edge below.
                    Op::Phi(inc) => {
                        for &(v, from) in inc {
                            if let V::Inst(d) = v
                                && from != t
                                && let Some(&k) = is_def.get(&d)
                            {
                                used[k] = true;
                            }
                        }
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(d) = v
                            && let Some(&k) = is_def.get(&d)
                        {
                            used[k] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(d), ..)) = self.blocks[b].term
                && let Some(&k) = is_def.get(&d)
            {
                used[k] = true;
            }
        }
        if defs
            .iter()
            .zip(&used)
            .any(|(&d, &u)| u && !self.joinable(V::Inst(d)))
        {
            return false;
        }
        let preds = tree.preds[t].clone();
        let phis = self.blocks[t].phis.clone();
        let body = self.blocks[t].body.clone();
        // Per def: its value at the end of each version of `t`.
        let mut versions: Vec<Vec<(usize, V)>> = vec![Vec::new(); defs.len()];
        for (k, &p) in preds.iter().enumerate() {
            let mut map: HashMap<V, V> = HashMap::new();
            let copy = if k == 0 { t } else { self.new_block() };
            for &phi in &phis {
                let v = self.phi_value(phi, p).expect("a value for each edge");
                map.insert(V::Inst(phi), if k == 0 { V::Inst(phi) } else { v });
            }
            if k > 0 {
                for &i in &body {
                    let mut inst = self.insts[i as usize].clone();
                    map_operands(&mut inst.op, |v| map.get(&v).copied().unwrap_or(v));
                    let new = self.insts.len() as u32;
                    self.insts.push(inst);
                    self.blocks[copy].body.push(new);
                    if let Some(&tag) = self.tags.get(&i) {
                        self.tags.insert(new, tag);
                    }
                    map.insert(V::Inst(i), V::Inst(new));
                }
                self.blocks[copy].term = Some(Term::Br(s));
                self.retarget(p, t, copy);
                for n in 0..self.blocks[s].phis.len() {
                    let phi = self.blocks[s].phis[n];
                    if let Some(v) = self.phi_value(phi, t) {
                        let v = map.get(&v).copied().unwrap_or(v);
                        if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                            inc.push((v, copy));
                        }
                    }
                }
            }
            for (d, &i) in defs.iter().enumerate() {
                versions[d].push((copy, map.get(&V::Inst(i)).copied().unwrap_or(V::Inst(i))));
            }
        }
        // The original keeps its first predecessor alone.
        for &phi in &phis {
            if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                inc.retain(|x| x.1 == preds[0]);
            }
        }
        let after = self.dominator_tree();
        let copies: Vec<usize> = versions
            .first()
            .map_or_else(Vec::new, |v| v.iter().map(|x| x.0).collect());
        for (k, &d) in defs.iter().enumerate() {
            if !used[k] {
                continue;
            }
            let d = V::Inst(d);
            let (ty, none) = (self.type_of(d), self.zero_of(d));
            let mut var = Rejoin::new(&after.preds, none);
            var.defs.extend(versions[k].iter().copied());
            // The reads there are before any phi is made for this value.
            let reads: Vec<(usize, u32)> = after
                .order
                .iter()
                .filter(|&&b| !copies.contains(&b))
                .flat_map(|&b| {
                    let blk = &self.blocks[b];
                    blk.phis.iter().chain(&blk.body).map(move |&i| (b, i))
                })
                .collect();
            for (b, i) in reads {
                let mut op = self.insts[i as usize].op.clone();
                match &mut op {
                    Op::Phi(inc) => {
                        for x in inc.iter_mut() {
                            // `s` already has the edges from the versions.
                            if x.0 == d && !copies.contains(&x.1) {
                                x.0 = var.at_end(self, ty, x.1);
                            }
                        }
                    }
                    other => {
                        map_operands(
                            other,
                            |v| if v == d { var.at_entry(self, ty, b) } else { v },
                        )
                    }
                }
                self.insts[i as usize].op = op;
            }
            for &b in after.order.iter().filter(|&&b| !copies.contains(&b)) {
                if let Some(Term::CondBr(c, x, y)) = self.blocks[b].term
                    && c == d
                {
                    let c = var.at_entry(self, ty, b);
                    self.blocks[b].term = Some(Term::CondBr(c, x, y));
                }
            }
            var.finish(self, ty);
        }
        true
    }

    /// [`TAILDUP`](super::TAILDUP): every side-entered loop tail is copied
    /// into its predecessors, or, where that would grow the module by more
    /// than an eighth, none is.
    // INVARIANT (#261): all or nothing within the budget; never a wave or
    // quad operation, a barrier or an implicit-derivative sample copied, and
    // never a latch or header (a loop keeps its back edges).
    pub(super) fn duplicate_tails(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let before = self.snapshot();
        let size = |m: &Module, order: &[usize]| -> usize {
            order
                .iter()
                .map(|&b| m.blocks[b].body.len() + m.blocks[b].phis.len() + 1)
                .sum()
        };
        let start = size(self, &self.dominator_tree().order);
        let most = start + start / 8;
        let mut changed = false;
        // Each round removes one join; a bound all the same.
        for _ in 0..256 {
            let tree = self.dominator_tree();
            let doms = Doms::new(&tree);
            let all = loops(&tree, &doms);
            let Some(t) = self.side_entered_tail(&tree, &doms, &all) else {
                return changed;
            };
            if !self.duplicate_block(&tree, t) {
                break;
            }
            changed = true;
            if size(self, &self.dominator_tree().order) > most {
                break;
            }
        }
        self.restore(before);
        false
    }

    /// Where a loop goes when it ends: the one block outside it that its
    /// exits lead to, through blocks that only jump on. `None` for none or
    /// several, for the abort block, or where it is a loop's header.
    fn own_exit(&self, l: &Loop, all: &[Loop], abort: usize) -> Option<usize> {
        let follow = |mut b: usize| {
            for _ in 0..self.blocks.len() {
                let blk = &self.blocks[b];
                match blk.term {
                    Some(Term::Br(t)) if blk.phis.is_empty() && blk.body.is_empty() => b = t,
                    _ => break,
                }
            }
            b
        };
        let mut exit = None;
        for (b, _) in l.body.iter().enumerate().filter(|x| *x.1) {
            for &n in successors(self.blocks[b].term).iter() {
                if l.body[n] || n == abort {
                    continue;
                }
                let n = follow(n);
                if exit.is_some_and(|e| e != n) {
                    return None;
                }
                exit = Some(n);
            }
        }
        exit.filter(|&e| e != abort && !l.body[e] && all.iter().all(|o| o.header != e))
    }

    /// [`LIMITEXIT`](super::LIMITEXIT): a back edge that leaves the program
    /// at the iteration limit (`CondBr(below, header, abort)`) leaves the
    /// loop by its own exit instead, notes that this lane was stopped, and
    /// every loop around it is left at its next back edge by such a lane.
    /// A lane below the limit runs exactly as before; a stopped one goes on
    /// after the loops with the values its registers last had (0 where none
    /// was made), as a lane stopped at a conditional back edge already does.
    // INVARIANT (#261): all or nothing per nest: a loop whose own exit, or
    // whose surrounding loops' back edges, cannot take this stays as it was.
    pub(super) fn limit_exits(&mut self) -> bool {
        let Some(abort) = self.limit_abort else {
            return false;
        };
        let tree = self.dominator_tree();
        let doms = Doms::new(&tree);
        let all = loops(&tree, &doms);
        // The latches to change, and the changes to the loops around them.
        let mut stops: Vec<(usize, usize, usize, V)> = Vec::new();
        let mut around: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for (n, l) in all.iter().enumerate() {
            for &b in &l.latches {
                let Some(Term::CondBr(ok, h, no)) = self.blocks[b].term else {
                    continue;
                };
                if h != l.header || no != abort {
                    continue;
                }
                let Some(exit) = self.own_exit(l, &all, abort) else {
                    continue;
                };
                let mut outer = Vec::new();
                let fits = all
                    .iter()
                    .enumerate()
                    .filter(|(m, o)| *m != n && o.body[l.header])
                    .all(|(m, o)| {
                        let Some(to) = self.own_exit(o, &all, abort) else {
                            return false;
                        };
                        o.latches.iter().all(|&c| {
                            outer.push(((m, c), to));
                            match self.blocks[c].term {
                                Some(Term::Br(_)) => true,
                                // The side that is not the back edge leaves.
                                Some(Term::CondBr(_, x, y)) => {
                                    let other = if x == o.header { y } else { x };
                                    x != y && !o.body[other]
                                }
                                _ => false,
                            }
                        })
                    });
                if fits {
                    stops.push((b, h, exit, ok));
                    around.extend(outer);
                }
            }
        }
        if stops.is_empty() {
            return false;
        }
        let before = self.snapshot();
        // What each exit's joins took from inside the loop, for the new edge.
        let mut joins: Vec<(u32, usize, V)> = Vec::new();
        for &(b, h, exit, _) in &stops {
            let l = all
                .iter()
                .find(|l| l.header == h)
                .expect("the latch's loop");
            for &phi in &self.blocks[exit].phis {
                let Op::Phi(inc) = &self.insts[phi as usize].op else {
                    continue;
                };
                // From the loop, directly or over jump-only blocks.
                let inside = inc.iter().find(|x| {
                    let mut p = x.1;
                    while !l.body[p] && self.blocks[p].body.is_empty() && tree.preds[p].len() == 1 {
                        p = tree.preds[p][0];
                    }
                    l.body[p]
                });
                if let Some(&(v, _)) = inside {
                    joins.push((phi, b, v));
                } else {
                    self.restore(before);
                    return false;
                }
            }
        }
        let i1 = self.int(1);
        let (yes, no) = (self.bool(true), self.bool(false));
        // The new edges first: every join is made over the final graph.
        let mut flags = Vec::new();
        for &(b, h, exit, ok) in &stops {
            let over = self.bin(b, Bin::Xor, ok, yes);
            // `or` of what the lane had; filled in once the graph is final.
            let flag = self.bin(b, Bin::Or, over, over);
            self.blocks[b].term = Some(Term::CondBr(ok, h, exit));
            flags.push((b, flag, over));
        }
        for (&(m, c), &to) in &around {
            let h = all[m].header;
            if let Some(Term::Br(t)) = self.blocks[c].term
                && t == h
            {
                // A placeholder condition, set with the flag below.
                self.blocks[c].term = Some(Term::CondBr(no, to, h));
                for k in 0..self.blocks[to].phis.len() {
                    let phi = self.blocks[to].phis[k];
                    let l = &all[m];
                    let value = match &self.insts[phi as usize].op {
                        Op::Phi(inc) => inc
                            .iter()
                            .find(|x| l.body[x.1])
                            .or(inc.first())
                            .map(|x| x.0),
                        _ => None,
                    };
                    if let Some(v) = value {
                        joins.push((phi, c, v));
                    }
                }
            }
        }
        for &(phi, b, v) in &joins {
            if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                inc.push((v, b));
            }
        }
        let after = self.dominator_tree();
        let mut stopped = Rejoin::new(&after.preds, no);
        for &(b, flag, _) in &flags {
            stopped.defs.insert(b, flag);
        }
        for &(b, flag, over) in &flags {
            let had = stopped.at_entry(self, i1, b);
            if let V::Inst(i) = flag {
                self.insts[i as usize].op = Op::Bin(Bin::Or, had, over);
            }
        }
        for &(m, c) in around.keys() {
            let h = all[m].header;
            let Some(Term::CondBr(cond, x, y)) = self.blocks[c].term else {
                continue;
            };
            // This latch's own stop, if it is one, is in its flag.
            let flag = stopped.at_end(self, i1, c);
            // A placeholder made above: leave when stopped.
            if cond == no && y == h {
                self.blocks[c].term = Some(Term::CondBr(flag, x, y));
            } else if x == h {
                let go = self.bin(c, Bin::Xor, flag, yes);
                let cond = self.bin(c, Bin::And, cond, go);
                self.blocks[c].term = Some(Term::CondBr(cond, x, y));
            } else {
                let cond = self.bin(c, Bin::Or, cond, flag);
                self.blocks[c].term = Some(Term::CondBr(cond, x, y));
            }
        }
        stopped.finish(self, i1);
        if !self.rejoin_broken_reads() {
            self.restore(before);
            return false;
        }
        true
    }

    /// Makes SSA of every read whose definition no longer dominates it (a new
    /// edge goes round it): the value last made, or 0. `false` where such a
    /// value cannot be joined.
    fn rejoin_broken_reads(&mut self) -> bool {
        let tree = self.dominator_tree();
        let doms = Doms::new(&tree);
        let mut at: HashMap<u32, usize> = HashMap::new();
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                at.insert(i, b);
            }
        }
        let broken = |v: V, here: usize| match v {
            V::Inst(d) => at.get(&d).is_some_and(|&def| !doms.dominates(def, here)),
            _ => false,
        };
        // (reader block, instruction or the terminator, value read)
        let mut reads: BTreeMap<u32, Vec<(usize, Option<u32>)>> = BTreeMap::new();
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Phi(inc) => {
                        for &(v, from) in inc {
                            if broken(v, from)
                                && let V::Inst(d) = v
                            {
                                reads.entry(d).or_default().push((b, Some(i)));
                            }
                        }
                    }
                    op => for_each_operand(op, |v| {
                        if broken(v, b)
                            && let V::Inst(d) = v
                        {
                            reads.entry(d).or_default().push((b, Some(i)));
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term
                && broken(c, b)
                && let V::Inst(d) = c
            {
                reads.entry(d).or_default().push((b, None));
            }
        }
        for (d, readers) in reads {
            let value = V::Inst(d);
            if !self.joinable(value) {
                return false;
            }
            let (ty, none) = (self.type_of(value), self.zero_of(value));
            let mut var = Rejoin::new(&tree.preds, none);
            var.defs.insert(at[&d], value);
            for (b, reader) in readers {
                match reader {
                    Some(i) => {
                        let mut op = self.insts[i as usize].op.clone();
                        match &mut op {
                            Op::Phi(inc) => {
                                for x in inc.iter_mut() {
                                    if x.0 == value && !doms.dominates(at[&d], x.1) {
                                        x.0 = var.at_end(self, ty, x.1);
                                    }
                                }
                            }
                            other => map_operands(other, |v| {
                                if v == value {
                                    var.at_entry(self, ty, b)
                                } else {
                                    v
                                }
                            }),
                        }
                        self.insts[i as usize].op = op;
                    }
                    None => {
                        if let Some(Term::CondBr(c, x, y)) = self.blocks[b].term
                            && c == value
                        {
                            let c = var.at_entry(self, ty, b);
                            self.blocks[b].term = Some(Term::CondBr(c, x, y));
                        }
                    }
                }
            }
            var.finish(self, ty);
        }
        true
    }
}

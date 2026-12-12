//! Wave64-on-32 lane/region analysis, local wave masks, and host wave settings.

use super::*;

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(in crate::emit) const LOOP_LIMIT: u32 = 1 << 20;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(in crate::emit) const LANE_MASK: Why = "a lane mask read as data";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(in crate::emit) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(in crate::emit) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(in crate::emit) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n).map(|b| if succ[b].is_empty() { let mut v = vec![0; words]; v[b / 64] |= 1 << (b % 64); v } else { full.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        // (a branch each host wave takes for itself separates the halves of a console wave)
        if st.wide.contains(&d) && !st.host_wide.contains(&d)
            || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(in crate::emit) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// The per-lane branches (by block) around a scalar the console's wave writes once for every
/// lane: a scalar instruction (or `v_readfirstlane`, `v_readlane`, an SCC) in the region of a
/// per-lane branch whose result a join after the region mixes with another value that is
/// read. The console runs such a region when any lane needs it (scalar instructions ignore
/// EXEC), so after the join every lane has the region's value; lowered per lane, only the
/// lanes that ran the region would. Taking those branches wave-wide
/// ([`crate::structure::structure_wide`]) is what the console does. A copy (`s_mov`) of a
/// value from before the region counts as that value. A scalar the region writes that a block
/// outside it reads directly (a loop's, read after the loop) counts too. Branches whose
/// wave-wide meaning is not known ([`Structured::wave_any`]) are left out. None with an
/// indirect exit (kind `salu_in_branch`). Branches whose region writes or reads a lane by number
/// (`v_writelane_b32`, `v_readlane_b32`, which ignore EXEC) are taken wave-wide too.
pub(in crate::emit) fn scalar_splits(p: &Program, st: &Structured) -> Option<Vec<usize>> {
    let scalar = |reg: Reg, v: Value| match reg {
        Reg::Scc => true,
        Reg::S(code) => {
            code != EXEC && code != EXEC + 1 && !st.masks.contains_key(&v) && !st.highs.contains_key(&v)
        }
        Reg::V(_) => false,
    };
    let mut copy: HashMap<Value, Value> = HashMap::new();
    let mut read: HashSet<Value> = HashSet::new();
    for block in &p.blocks {
        for phi in &block.phis {
            read.extend(phi.args.iter().copied());
        }
        for inst in &block.insts {
            read.extend(inst.reads.iter().map(|r| r.1));
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64") {
                let from: Vec<Value> = inst.reads.iter().filter(|r| matches!(r.0, Reg::S(_))).map(|r| r.1).collect();
                let to: Vec<Value> = inst.writes.iter().filter(|w| matches!(w.0, Reg::S(_))).map(|w| w.1).collect();
                if from.len() == to.len() {
                    for (t, f) in to.into_iter().zip(from) {
                        copy.insert(t, f);
                    }
                }
            }
        }
    }
    let origin = |mut v: Value| {
        for _ in 0..64 {
            match copy.get(&v) {
                Some(&u) => v = u,
                None => break,
            }
        }
        v
    };
    let mut def_at: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            def_at.insert(phi.value, b);
        }
        for inst in &block.insts {
            for w in &inst.writes {
                def_at.insert(w.1, b);
            }
        }
    }
    // What the per-region tests below look at, gathered once (a region test is then a walk over
    // these short lists, not over every instruction of the program: lane_regions gives one region
    // per lane branch, and big programs have hundreds).
    // A scalar read in one block of a value another block defines: (reading block, defining block).
    let mut cross: Vec<(usize, usize)> = Vec::new();
    // A scalar phi that is read and whose values (copies seen through) are not one: its block.
    let mut split_joins: Vec<usize> = Vec::new();
    // Blocks with a lane write or read by number.
    let mut lane_ops: Vec<usize> = Vec::new();
    for (j, block) in p.blocks.iter().enumerate() {
        for i in &block.insts {
            for &(r, v) in &i.reads {
                if let Some(&d) = def_at.get(&v)
                    && d != j
                    && scalar(r, v)
                {
                    cross.push((j, d));
                }
            }
        }
        if lane_op_in_block(p, st, j) {
            lane_ops.push(j);
        }
        let joins = block.phis.iter().any(|phi| {
            if !scalar(phi.reg, phi.value) || !read.contains(&phi.value) {
                return false;
            }
            let first = phi.args.first().map(|&a| origin(a));
            phi.args.iter().any(|&a| Some(origin(a)) != first)
        });
        if joins {
            split_joins.push(j);
        }
    }
    cross.sort_unstable();
    cross.dedup();
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if st.wave_any.get(d).copied().flatten().is_none() {
            continue;
        }
        // A scalar the region writes and a block outside it reads with no join between: a loop's,
        // read after lanes left it at different iterations (only a back edge brings a region's
        // value out without a join). The console's wave runs the loop until its last lane leaves,
        // so every lane reads the last iteration's value; lowered per lane, each lane would read
        // its own last iteration's (divergent loop-exit scalar preservation under wave-wide branches).
        // (A read in the defining block itself is inside the region exactly when the definition
        // is, so `cross` leaves those out.)
        let leaves = cross.iter().any(|&(j, def)| !region[j] && region[def]);
        // A scalar join outside the region reached through it whose values are not one: which
        // value a lane gets depends on its way through the region.
        let mixes = leaves
            || split_joins.iter().any(|&j| {
                !region[j] && p.blocks[j].preds.iter().any(|&q| q == d || region.get(q).copied().unwrap_or(false))
            });
        // A lane write or read by number in the region (`v_writelane_b32`, `v_readlane_b32`,
        // constant or computed lane; parked scalars are moves by now, `ir::unspill`): the console
        // writes or reads the lane it names whatever EXEC holds, also a lane the branch left out.
        // Lowered per lane, that lane does not run the region: the write is lost, and the read
        // (`WaveReadLaneAt` of a lane that is not running) is undefined (e.g., walkers' node stack
        // in lanes of v23: wild node pointers, distshadow.md). Wave-wide, every lane runs the region, the write takes no EXEC guard
        // ([`Lower::valu`]), and a lane outside EXEC holds its value from before. The other
        // instructions that ignore EXEC write scalars (above); the full list is in
        // <scratch>/coord/merge-checks/distshadow.md.
        let lane_op = lane_ops.iter().any(|&b| region[b]);
        if mixes || lane_op {
            out.push(d);
        }
    }
    Some(out)
}

/// Whether block `j` has a lane write or read by number whose result depends on
/// enclosing per-lane branches running every lane (not lowered by a whole-wave section,
/// nor reading the first active lane of current `EXEC`).
pub(in crate::emit) fn lane_op_in_block(p: &Program, st: &Structured, j: usize) -> bool {
    let insts = &p.blocks[j].insts;
    if !insts.iter().any(|i| matches!(i.name(), "v_writelane_b32" | "v_readlane_b32")) {
        return false;
    }
    let sections = super::wave::sections(p, j);
    let safe_read_shape = |sh: &super::wave::Shape| {
        use super::wave::Shape;
        matches!(sh, Shape::K(..) | Shape::Value(..) | Shape::Active(..) | Shape::ActiveF64(..))
    };
    let mut defs: HashMap<Value, usize> = HashMap::new();
    for (idx, inst) in insts.iter().enumerate() {
        for &(_, w) in &inst.writes {
            defs.insert(w, idx);
        }
    }
    let mask_covers_and_exec = |v: Value| -> bool {
        let Some(&idx) = defs.get(&v) else {
            return false;
        };
        let def = &insts[idx];
        if !matches!(def.name(), "s_ff1_i32_b32" | "s_ff1_i32_b64") {
            return false;
        }
        let Some((src_reg, src_val)) = def.reads.first().copied() else {
            return false;
        };
        let exec_ok = |ev: Value| {
            st.masks.get(&ev).is_some_and(|&eb| {
                st.bools.implies_active_ro(eb, st.reach[j]) && st.bools.implies_ro(st.reach[j], eb)
            })
        };
        if src_reg == Reg::S(EXEC) {
            return exec_ok(src_val);
        }
        let Some(&and_idx) = defs.get(&src_val) else {
            return false;
        };
        let and = &insts[and_idx];
        if !matches!(and.name(), "s_and_b32" | "s_and_b64") {
            return false;
        }
        let Fields::Sop { src, .. } = &and.fields else {
            return false;
        };
        let (Some(Operand::Scalar { code: c0, .. }), Some(Operand::Scalar { code: c1, .. })) =
            (src.first(), src.get(1))
        else {
            return false;
        };
        let (Some(a), Some(b)) = (
            and.reads.iter().find(|r| r.0 == Reg::S(*c0)),
            and.reads.iter().find(|r| r.0 == Reg::S(*c1)),
        ) else {
            return false;
        };
        let (ev, ov) = if a.0 == Reg::S(EXEC) {
            (a.1, b.1)
        } else if b.0 == Reg::S(EXEC) {
            (b.1, a.1)
        } else {
            return false;
        };
        exec_ok(ev)
            && st
                .masks
                .get(&ov)
                .is_some_and(|&ob| st.bools.implies_ro(st.reach[j], ob))
    };
    for (idx, inst) in insts.iter().enumerate() {
        match inst.name() {
            "v_writelane_b32" => return true,
            "v_readlane_b32" => {
                let in_section = inst.writes.first().is_some_and(|&(_, w)| {
                    sections.iter().any(|(&start, sec)| {
                        (start <= idx && idx <= sec.end && sec.shapes.get(&w).is_some_and(safe_read_shape))
                            || (sec.end < idx && sec.reads.get(&w).is_some_and(safe_read_shape))
                    })
                });
                if in_section {
                    continue;
                }
                let lane_val = match &inst.fields {
                    Fields::Valu(v) => match v.src.get(1) {
                        Some(&Operand::Scalar { code, .. }) if code != EXEC && code != EXEC + 1 => {
                            inst.reads.iter().find(|&&(r, _)| r == Reg::S(code)).map(|&(_, val)| val)
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if !lane_val.is_some_and(mask_covers_and_exec) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(in crate::emit) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// Puts back what [`take_needs`] gave (a lowering tried in between is forgotten).
pub(in crate::emit) fn set_needs(needs: Vec<usize>) {
    NEEDS.set(needs);
}

/// The per-lane branches (by block) that close a loop or leave one, whose wave-wide meaning
/// is known ([`Structured::wave_any`]): the ones a host wave takes together
/// ([`crate::structure::structure_wide_host`]) so that its lanes stay one wave behind the
/// loop. Not the branches the wave takes together already, nor those on scalar conditions.
pub(in crate::emit) fn loop_branches(p: &Program, st: &Structured) -> HashSet<usize> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let succ = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            Exit::Jump(t) => vec![t],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            _ => Vec::new(),
        }
    };
    let mut out = HashSet::new();
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in succ(latch).into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            // the loop's blocks: the head, and what reaches the latch without passing it
            let mut body = vec![false; n];
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if body[b] {
                    continue;
                }
                body[b] = true;
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
            for b in (0..n).filter(|&b| body[b]) {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else { continue };
                let leaves = !body[taken] || !body[not_taken] || b == latch;
                let per_lane = !st.wide.contains(&b)
                    && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                if leaves && per_lane && st.wave_any.get(b).copied().flatten().is_some() {
                    out.insert(b);
                }
            }
        }
    }
    out
}

pub(in crate::emit) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

// `lane_uniform` was superseded by `super::made` and `super::alike`.

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::emit) enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(super::wave::Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

/// Whether a console wave64 program may run with each host wave as a wave of its own
/// ([`with_local_waves`]): its wave-wide values are used only as the allocation idiom uses
/// them, which does not care how the threads are divided into waves. A first-lane number only
/// picks the first lane; a count or sum only goes into that lane's atomic on a shared counter;
/// a prefix only goes onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group (a tile's result,
/// say) and is refused, with the offset and what was found.
/// Lane masks read as numbers by other instructions and lane reads outside whole-wave sections
/// are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken as it is (this
// host wave's first lane), and a guarded write of a plain value over a wave-dependent one is
// the only mix of old and new lanes that is looked at.
pub(in crate::emit) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    use super::wave::{Op, Shape};
    pub(in crate::emit) const FIRST: Why = "a wave's first-lane number used as data";
    pub(in crate::emit) const TOTAL: Why = "a count or sum over the wave used as data";
    pub(in crate::emit) const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    pub(in crate::emit) const MIXED: Why = "a value that depends on the wave on some paths only";
    pub(in crate::emit) const EFFECT: Why = "a write by the wave's first lane other than its reservation";
    pub(in crate::emit) fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    pub(in crate::emit) fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    // a mask (by its low dword) under which only a wave's first lane runs
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    // One instruction outside a section: the kind of what it writes, and whether it is a
    // first lane's reservation.
    let step = |inst: &Inst, kind: &HashMap<Value, Wave>, firsts: &mut HashSet<Value>| -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
                data.iter().copied().collect()
            }
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        // Everything else it reads (addresses, descriptors, SCC, the high dwords of wide
        // operands) must not depend on the wave. Not EXEC, and not the old value of a VGPR it
        // writes, which only the lanes outside EXEC keep.
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds.iter().copied().find(|&k| wild(k)).unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            // bits of a mask below the lane; with -1 for the mask, the lane's number
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            // nothing wave-dependent goes in; what derives from a reserved base stays marked
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) { Wave::Base } else { Wave::Plain }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                // the lane whose own number is the first lane's
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => Wave::Prefix,
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            // the reservation: the first lane adds its wave's total to a shared counter
            (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
                let want = match op {
                    Op::AddU => "buffer_atomic_add",
                    Op::MinU => "buffer_atomic_umin",
                    Op::MaxU => "buffer_atomic_umax",
                    Op::MinI => "buffer_atomic_smin",
                    Op::MaxI => "buffer_atomic_smax",
                    Op::Or => "buffer_atomic_or",
                    Op::And => "buffer_atomic_and",
                    Op::Xor => "buffer_atomic_xor",
                    _ => "",
                };
                if name != want || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len()).map(|b| super::wave::sections(p, b)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>, firsts: &mut HashSet<Value>, check: bool| -> Result<(), (usize, Why)> {
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // inside a whole-wave section: what the simulation found each value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                // the first lane's own sum of a total is that total
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => Wave::Total(op),
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Prefix,
                                Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => Wave::Prefix,
                                _ => Wave::Mixed,
                            },
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                let (k, reserved) = match step(inst, kind, firsts) {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // the same test as `Lower::inst`'s `effect`
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                let guarded = st.guards[b][i].is_some();
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "some lane is counted" keeps the count's kind; any other SCC is one bit of data
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    // a guarded write leaves the old value in the lanes outside EXEC
                    if guarded
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                        && matches!(of(kind, inst.read(r)), Wave::First | Wave::Total(_) | Wave::Prefix)
                    {
                        kw = Wave::Mixed;
                    }
                    put(kind, w, kw);
                }
            }
            // a branch on "some lane is counted": fine where the structure made it the lane's
            // own bit (the mask is EXEC under a scalar condition)
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    // to a fixpoint (values carried around loops), then once more to say what is wrong
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `BOXON_GROUP_SYNC=0` ([`super::group_sync`]).
pub(in crate::emit) fn meeting_mode() -> u32 {
    if super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
pub(in crate::emit) fn lds_meetings(p: &crate::ir::Program, st: &Structured, all: &[bool]) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    pub(in crate::emit) fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    // A region that reads and writes LDS is still taken when it only raises flags
    // ([`lds_flags::only_raises_flags`]): a read that misses the other host wave's write
    // changes nothing the region leaves behind.
    let unflagged = (0..n).filter(|&r| reads[r] && writes[r]).any(|r| {
        let blocks: Vec<usize> = (0..n).filter(|&b| !all[b] && find(&mut region, b) == r).collect();
        !lds_flags::only_raises_flags(p, st, &blocks)
    });
    if unflagged {
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
pub(in crate::emit) fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(in crate::emit) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(in crate::emit) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(in crate::emit) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(in crate::emit) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `BOXON_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it adds instructions to every such operation. The wave sum of 16-bit
/// floats ([`Lower::half_sum`]) is always exact.
pub(in crate::emit) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env_var_os("BOXON_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `BOXON_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::own_bits`]).
pub(in crate::emit) fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env_var_os("BOXON_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// What the translator was told of the host, for a cache's key: the widest
/// wave, the view heap's limit, where the raw twins of its views start, and
/// what it writes for the console's own hardware.
pub fn host_settings() -> [u32; 4] {
    [
        host_max_wave(),
        super::shader::view_heap_limit(),
        super::shader::raw_views(),
        host_rdna(),
    ]
}

/// The host vkback runs translated shaders on: waves of up to 64 lanes, RDNA's float behaviour,
/// raw twins of the views 2^21 slots above the title's, and the null view slot below them. One
/// definition for vkback's translate-dir and the PE side's translation of the same shaders
/// (`boxon-gpu-vk`, for the descriptor slots a draw reads). These were the D3D12 host device's
/// probed values on the RX 9070 XT (host.rs, descriptor/host.rs `probe_view_limit`) until that
/// device went (cleanup, 2026-11-29). Says nothing of the GPU's vendor: each translating process
/// calls [`set_host_vendor_amd`] from its own device (#261).
pub fn set_vkback_host() {
    set_host_max_wave(64);
    set_host_rdna(true);
    super::shader::set_raw_views(VKBACK_RAW_VIEWS);
    super::shader::set_view_heap_limit(VKBACK_RAW_VIEWS - 1);
}

/// Where vkback's raw twins of the views start ([`set_vkback_host`]; vkback `RAW_TWIN`).
pub const VKBACK_RAW_VIEWS: u32 = 1 << 21;

static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(in crate::emit) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The PCI vendor id of AMD (`VkPhysicalDeviceProperties::vendorID`).
pub const AMD_VENDOR_ID: u32 = 0x1002;

/// The environment variable a translating process's parent names the GPU's PCI vendor in
/// (hex, `1002`), for a child that translates (vkback's translate-dir): see
/// [`set_host_vendor_amd`]. Not a `BOXON_*` switch, so its value is no part of the
/// translation fingerprint by itself.
pub const HOST_VENDOR_ENV: &str = "VKB_HOST_VENDOR";

/// Whether [`HOST_VENDOR_ENV`]'s value names AMD; unset, empty or unreadable is not AMD.
/// Pure, for testing.
pub fn vendor_is_amd(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .map(|v| v.strip_prefix("0x").unwrap_or(v))
        .and_then(|v| u32::from_str_radix(v, 16).ok())
        == Some(AMD_VENDOR_ID)
}

static HOST_VENDOR_AMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator whether the GPU its shaders run on is AMD's (PCI vendor
/// [`AMD_VENDOR_ID`]): the gate of [`super::bitcode::opt::F16STEP`] (#261) and nothing else.
/// Not AMD until said: a process that does not know its GPU keeps the halves sequence.
/// Each translating process says it from the device it translates for (vkback-bridge from
/// umem's device, `vk-store` / `vk-replay` from the GPU a run would select, translate-dir from
/// [`HOST_VENDOR_ENV`]).
// INVARIANT (#261): separate from [`set_host_rdna`], which [`set_vkback_host`] declares on
// every vendor and which keys [`host_settings`] and [`super::rdna_float`]'s bits: moving that
// fact per vendor would change the default output and cache key on NVIDIA. This one is keyed
// only while `F16STEP` is on (`emit::translation_fingerprint`), and `set_vkback_host` leaves
// it alone.
pub fn set_host_vendor_amd(on: bool) {
    HOST_VENDOR_AMD.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// What [`set_host_vendor_amd`] was last told (false until it is called).
pub fn host_vendor_amd() -> bool {
    HOST_VENDOR_AMD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the host's GPU is AMD's ([`set_host_vendor_amd`]): the gate of
/// [`super::bitcode::opt::F16STEP`] (#261).
pub(in crate::emit) fn host_is_amd() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HOST_AMD.get() {
        return on;
    }
    host_vendor_amd()
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_is_amd`], for its thread only.
    pub(in crate::emit) static TEST_HOST_AMD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The bits of [`super::rdna`] that count on this host.
pub(in crate::emit) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) { super::rdna_float() } else { 0 }
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(in crate::emit) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(in crate::emit) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`BOXON_FIRST_HALF=0`: refused again, as before).
pub(in crate::emit) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

thread_local! {
    /// Whether a mask operation on numbers read as data is the number it
    /// computes ([`with_mask_ops_on_numbers`]).
    pub(in crate::emit) static MASK_OPS_ON_NUMBERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with 32-bit scalar bit operations that structurisation
/// took for lane masks, but whose operands are numbers, read as data as the
/// numbers they compute (`Lower::mask_op_on_numbers`): the translation of a
/// program refused with [`MASK_ELSEWHERE`] and only of such a program, so
/// no program that translated without it changes.
pub(in crate::emit) fn with_mask_ops_on_numbers<R>(translate: impl FnOnce() -> R) -> R {
    let before = MASK_OPS_ON_NUMBERS.replace(true);
    let result = translate();
    MASK_OPS_ON_NUMBERS.set(before);
    result
}

pub(in crate::emit) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(in crate::emit) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(in crate::emit) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// A select (`v_cndmask_b32`) on a mask the code holds as a number, not one it
/// tracks as lanes (a constant bit pattern, one loaded from memory): the
/// lowering takes this lane's bit of it, which is the console's bit only where
/// host lanes are the console's.
pub(in crate::emit) fn selects_on_mask_data(st: &Structured, i: &Inst) -> bool {
    let Fields::Valu(v) = &i.fields else {
        return false;
    };
    i.name() == "v_cndmask_b32"
        && matches!(v.src.get(2), Some(&Operand::Scalar { code, .. })
            if i.read(Reg::S(code)).is_some_and(|m| !st.masks.contains_key(&m)))
}


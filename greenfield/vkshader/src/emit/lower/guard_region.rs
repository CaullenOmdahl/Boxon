//! Structured guarded-region coalescing (`bitcode::opt::REGIONS`, #228).
//!
//! Baseline lowering has no `EXEC` register, so every guarded VGPR write emits
//! `select(guard, new, old)` (`Tag::Guard`) and every guarded memory/image/LDS
//! access opens its own `begin_guarded`/`end_guarded` diamond. Default-on via
//! [`super::bitcode::opt::REGIONS`] (`2048`, in `DEFAULT = 2367`; `319` opts
//! out), this module scans compute and graphics (`CS`/`MS`/`PS`/`VS`) IR blocks
//! for maximal contiguous stretches of guarded vector instructions sharing an
//! outer guard `G` (including nested sub-guards `g2` with `implies_ro(g2, G)`)
//! and lowers each qualifying stretch as one `head -> then -> join` diamond:
//!
//! - **I1 (Hard splitters):** `s_barrier`, `Exp`, `Vintrp`/`v_interp_*`
//!   (unguarded `io::interp` pixel attribute writes), `s_quadmask*`/`s_wqm*`,
//!   PS implicit-derivative `Image` ops (`image_sample*`, `image_sample_b*`,
//!   `image_sample_c*`, `image_get_lod`, `image_gather4`), PS `ordered` ROV
//!   sites, `Ds` under `split_lds`, whole-wave sections (`self.sections`,
//!   inclusive `s..=sec.end`), waterfall compares, `Atom::Opaque`
//!   guard/selector/descriptor consumers, DPP, and cross-lane/wave ops
//!   (`ds_swizzle*`, `ds_*permute*`, `v_mbcnt*`, `v_readlane*`,
//!   `v_readfirstlane*`, `v_writelane*`, `v_permlane*`) split. Pure-`Atom::Quad`
//!   outer guards in `PS` are skipped so narrower lane sub-guards inside start
//!   their own region without a dead `CondBr(true)` wrapper.
//! - **I2 (Mask-as-data / ballot splitters):** Any op reading a lane mask or
//!   `scc_some` as data (including untracked `v_cndmask_b32`/`_co_ci_` `src[2]`
//!   low/high dwords), or writing a mask/`scc_some` read as data elsewhere,
//!   splits so wave-wide ballots always run with full block participation.
//! - **I3 (Scalar handling):** `s_nop`/`s_waitcnt*` and pure DXIL-no-op
//!   `EXEC`/mask `Sop`s pass through; independent pure `Sop`s and pre-write
//!   `Smem` loads (tracking `Source::Lanes` mask atoms) hoist into `head`
//!   before `CondBr` up to `MAX_HOISTED_SGPR_DWORDS` (`16`) per region so long
//!   scalar-interleaved stretches split cleanly instead of spilling SGPRs.
//! - **I4 (Guard & `DispatchX` preservation):** `self.cur_ir_guard` keeps the
//!   original IR guard (`valu_ops.rs`) and `effect_guard` keeps `partial_active`.
//! - **I5 (Exact `join` merges):** Live-out VGPR entering values resolve in
//!   `head` before `CondBr` (`0` fallback matches `write_placed`; `mask_ok` is
//!   restored before `boolean(region.guard)`), `self.sections` `Shape` inputs
//!   and masks count as external uses, and live-out `lane_bits` merge via
//!   `Phi(then_bit, false)` (`0`-outside-`EXEC`).
//! - **I6 (Float cache, flat-run bounds, cost filter):** Inner writes are
//!   evicted from `self.floats` on exit, `flat_load_run` never crosses region
//!   bounds, and regions require `mem_ops >= 1 || valu_writes >= min_valu` (`6`,
//!   or `4` with [`super::bitcode::opt::REGIONS_T4`]), where `mem_ops` counts
//!   only ops that open `begin_guarded` in baseline (`Buffer`/`Image`/`Flat`/
//!   non-`ds_read` `Ds`; `ds_read*` counts as `valu_writes`).
//!
//! Ownership & Threading: Single-threaded methods on `&mut Lower<'a>` invoked
//! per shader translation with no shared global mutable state.

use std::collections::{HashMap, HashSet};

use super::*;
use crate::emit::rayquery;

/// One live-out VGPR SSA value produced inside a [`GuardRegion`].
#[derive(Debug, Clone, Copy)]
pub(super) struct LiveOutVgpr {
    pub val: Value,
    pub first_entering: Option<Value>,
}

/// A maximal contiguous guarded stretch in one IR block, lowered as one
/// structured `head -> then -> join` diamond.
#[derive(Debug, Clone)]
pub(super) struct GuardRegion {
    pub start: usize,
    pub end: usize,
    pub guard: Bool,
    pub hoisted_scalars: Vec<usize>,
    pub live_out_vgprs: Vec<LiveOutVgpr>,
    pub live_out_lane_bits: Vec<Value>,
    pub dead_lane_bits: Vec<Value>,
    pub inner_writes: Vec<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UseSite {
    Inst(usize, usize),
    Outside,
}

/// Whole-program reader index built once per compute shader when `REGIONS` is on.
struct UseIndex {
    val_uses: HashMap<Value, Vec<UseSite>>,
    lane_atom_uses: HashMap<Value, Vec<UseSite>>,
    uniform_atoms: HashSet<Value>,
    masks_read_as_data: HashSet<Value>,
    /// Instructions whose guard, VALU selector mask, or descriptor `Source::Lanes`
    /// mask depends on an `Atom::Opaque` (requires lazy `mask_dword` / full-wave
    /// participation; must split in `is_hard_splitter`).
    opaque_sites: HashSet<(usize, usize)>,
}

struct UseBuilder<'a, F: Fn(Value) -> Option<Value>> {
    x: &'a Parts<'a>,
    pair_high: F,
    idx: UseIndex,
    opaque: HashSet<Value>,
    cache: HashMap<Bool, Vec<Atom>>,
}

impl<'a, F: Fn(Value) -> Option<Value>> UseBuilder<'a, F> {
    fn record_atoms(&mut self, b: Bool, site: UseSite, origin: Option<(usize, usize)>) {
        let st = self.x.st;
        let atoms = self.cache.entry(b).or_insert_with(|| st.bools.support(b));
        for &a in atoms.iter() {
            match a {
                Atom::Lane(lo) => self.idx.lane_atom_uses.entry(lo).or_default().push(site),
                Atom::Uniform(v) => {
                    self.idx.uniform_atoms.insert(v);
                    self.idx.val_uses.entry(v).or_default().push(site);
                }
                Atom::Opaque(v) => {
                    if let Some(pos) = origin {
                        self.idx.opaque_sites.insert(pos);
                    }
                    for x in std::iter::once(v).chain((self.pair_high)(v)) {
                        self.opaque.insert(x);
                        self.idx.val_uses.entry(x).or_default().push(site);
                    }
                }
                Atom::Phi(_) | Atom::Quad(_) | Atom::Constant(_) => {}
            }
        }
    }

    fn add_data_mask(&mut self, v: Value) {
        self.idx.masks_read_as_data.insert(v);
        if let Some(&lo) = self.x.st.highs.get(&v) {
            self.idx.masks_read_as_data.insert(lo);
        }
    }

    fn record_source(
        &mut self,
        scalar: &HashMap<Site, Address>,
        src: &Source,
        site: UseSite,
        origin: Option<(usize, usize)>,
    ) {
        let mut masks = Vec::new();
        walk_source(
            self.x.p,
            scalar,
            src,
            false,
            &mut |v, out| self.idx.val_uses.entry(v).or_default().push(if out { UseSite::Outside } else { site }),
            &mut |m, out| masks.push((m, if out { UseSite::Outside } else { site })),
        );
        for (m, s) in masks {
            if let Some(&mb) = self.x.st.masks.get(&m) {
                self.record_atoms(mb, s, origin);
            }
        }
    }
}

impl UseIndex {
    fn build(
        x: &Parts<'_>,
        sections: &HashMap<usize, HashMap<usize, super::wave::Section>>,
        pair_high: impl Fn(Value) -> Option<Value>,
    ) -> Self {
        let (p, st) = (x.p, x.st);
        let mut bld = UseBuilder {
            x,
            pair_high,
            idx: UseIndex {
                val_uses: HashMap::new(),
                lane_atom_uses: HashMap::new(),
                uniform_atoms: HashSet::new(),
                masks_read_as_data: HashSet::new(),
                opaque_sites: HashSet::new(),
            },
            opaque: HashSet::new(),
            cache: HashMap::new(),
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let phi_is_mask = is_tracked_mask(st, phi.value);
                for &a in &phi.args {
                    bld.idx.val_uses.entry(a).or_default().push(UseSite::Outside);
                    if is_tracked_mask(st, a) && !phi_is_mask {
                        bld.add_data_mask(a);
                    }
                    if phi.reg == Reg::Scc && st.scc_some.contains_key(&a) {
                        bld.idx.masks_read_as_data.insert(a);
                    }
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let site = UseSite::Inst(b, i);
                let data_mask_op = reads_mask_as_data(st, inst) || reads_mask_operand_as_data(p.wave64, st, inst);
                for &(r, v) in &inst.reads {
                    bld.idx.val_uses.entry(v).or_default().push(site);
                    if data_mask_op && is_tracked_mask(st, v) {
                        bld.add_data_mask(v);
                    }
                    if r == Reg::Scc && st.scc_some.contains_key(&v) {
                        bld.idx.masks_read_as_data.insert(v);
                    }
                }
                if let Some(g) = st.guards[b][i] {
                    bld.record_atoms(g, site, Some((b, i)));
                }
                if let Fields::Valu(vf) = &inst.fields {
                    let name = inst.name();
                    let mask_val = if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                        && let Some(&Operand::Scalar { code, .. }) = vf.src.get(2)
                        && code != NULL
                    {
                        inst.read(Reg::S(code))
                    } else if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64") {
                        inst.read(Reg::S(crate::ir::VCC))
                    } else {
                        None
                    };
                    if let Some(mv) = mask_val
                        && let Some(&mb) = st.masks.get(&mv)
                    {
                        bld.record_atoms(mb, site, Some((b, i)));
                    }
                }
            }
            if let LaneExit::Branch { when, .. } = st.exits[b] {
                bld.record_atoms(when, UseSite::Outside, None);
            }
        }
        for args in st.phi_masks.values() {
            args.iter().for_each(|&g| bld.record_atoms(g, UseSite::Outside, None));
        }
        // INVARIANT (#228): whole-wave sections materialize `Shape` values/masks
        // in `wave_ops::shape`, bypassing inner reads; mark them live outside.
        for sec in sections.values().flat_map(|m| m.values()) {
            for &shape in sec.shapes.values().chain(sec.reads.values()) {
                let mut mark = |v| bld.idx.val_uses.entry(v).or_default().push(UseSite::Outside);
                match shape {
                    super::wave::Shape::K(_) => {}
                    super::wave::Shape::Value(src) => mark(src),
                    super::wave::Shape::Masked(src, mask, _)
                    | super::wave::Shape::Active(_, src, mask, _)
                    | super::wave::Shape::Prefix(_, src, mask, _, _) => {
                        mark(src);
                        mark(mask);
                        if let Some(&mb) = st.masks.get(&mask) { bld.record_atoms(mb, UseSite::Outside, None); }
                    }
                    super::wave::Shape::ActiveF64(lo, hi, mask, _) => {
                        mark(lo);
                        mark(hi);
                        mark(mask);
                        if let Some(&mb) = st.masks.get(&mask) { bld.record_atoms(mb, UseSite::Outside, None); }
                    }
                }
            }
        }
        let scalar_map: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
        for &(site, addr) in &x.res.scalar {
            if let Some(v) = addr.dynamic {
                bld.idx.val_uses.entry(v).or_default().push(UseSite::Inst(site.0, site.1));
            }
        }
        for d in &x.res.descriptors {
            bld.record_source(&scalar_map, &d.source, UseSite::Inst(d.site.0, d.site.1), Some(d.site));
        }
        for u in bld.idx.uniform_atoms.iter().copied().collect::<Vec<_>>() {
            if st.scc_some.contains_key(&u) || is_tracked_mask(st, u) {
                bld.add_data_mask(u);
            }
        }
        for o in bld.opaque.iter().copied().collect::<Vec<_>>() {
            bld.add_data_mask(o);
        }
        for m in bld.idx.masks_read_as_data.iter().copied().collect::<Vec<_>>() {
            if let Some(&b) = st.masks.get(&m).or_else(|| st.scc_some.get(&m)) {
                bld.record_atoms(b, UseSite::Outside, None);
            }
        }
        bld.idx
    }

    fn has_external(map: &HashMap<Value, Vec<UseSite>>, v: Value, b: usize, start: usize, end: usize) -> bool {
        map.get(&v).is_some_and(|uses| {
            uses.iter().any(|u| match *u {
                UseSite::Outside => true,
                UseSite::Inst(ub, ui) => ub != b || ui < start || ui >= end,
            })
        })
    }
}

fn is_tracked_mask(st: &Structured, v: Value) -> bool {
    st.masks.contains_key(&v) || st.highs.contains_key(&v)
}

/// Catches scalar mask operands read as data beyond `reads_mask_as_data`
/// (`src[0]`/`src[1]` of `v_cndmask_b32`/`_co_ci_`, or non-`EXEC` mask scalars
/// on memory/image/buffer ops).
pub(in super::super) fn reads_mask_operand_as_data(wave64: bool, st: &Structured, inst: &Inst) -> bool {
    let reads_non_exec = || {
        inst.reads.iter().any(|&(r, v)| matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && is_tracked_mask(st, v))
    };
    match &inst.fields {
        Fields::Sop { .. } => {
            inst.write(Reg::S(EXEC)).is_none()
                && !inst.writes.iter().any(|&(r, w)| matches!(r, Reg::S(_)) && is_tracked_mask(st, w))
                && reads_non_exec()
        }
        Fields::Valu(v) => {
            let sel2 = inst.name() == "v_cndmask_b32" || inst.name().contains("_co_ci_");
            v.src.iter().enumerate().any(|(k, op)| {
                let Operand::Scalar { code, .. } = *op else { return false };
                if code == NULL { return false; }
                let lo_val = inst.read(Reg::S(code));
                if sel2 && k == 2 && lo_val.is_some_and(|val| st.masks.contains_key(&val)) { return false; }
                lo_val.is_some_and(|val| is_tracked_mask(st, val))
                    || (sel2 && k == 2 && wave64
                        && inst.read(Reg::S(code.wrapping_add(1))).is_some_and(|val| is_tracked_mask(st, val)))
            })
        }
        Fields::Buffer { .. } | Fields::Image { .. } | Fields::Ds { .. } | Fields::Flat { .. } => reads_non_exec(),
        _ => false,
    }
}

fn is_mem_write(inst: &Inst) -> bool {
    let n = inst.name();
    n.contains("store")
        || n.contains("atomic")
        || (matches!(inst.fields, Fields::Ds { .. })
            && !(n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute")))
}

fn guarded_vector_writes_ok(st: &Structured, inst: &Inst, masks_read_as_data: &HashSet<Value>) -> bool {
    inst.writes.iter().all(|&(reg, w)| match reg {
        Reg::V(_) => true,
        Reg::S(c) => (c == EXEC || c == EXEC + 1 || is_tracked_mask(st, w)) && !masks_read_as_data.contains(&w),
        Reg::Scc => false,
    })
}

/// Walks a descriptor [`Source`] tree, invoking `on_val` for each indirectly
/// read SSA [`Value`] and `on_mask` for each `Source::Lanes` selector mask.
fn walk_source(
    p: &Program,
    scalar: &HashMap<Site, Address>,
    src: &Source,
    out: bool,
    on_val: &mut impl FnMut(Value, bool),
    on_mask: &mut impl FnMut(Value, bool),
) {
    match src {
        Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
            p.blocks[load.0].insts[load.1].reads.iter().for_each(|&(_, v)| on_val(v, out));
            scalar.get(load).and_then(|a| a.dynamic).into_iter().for_each(|v| on_val(v, out));
        }
        Source::Built { address, .. } => address.dynamic.into_iter().for_each(|v| on_val(v, out)),
        Source::Constant(_) => {}
        Source::Phi { args, .. } => args.iter().for_each(|a| walk_source(p, scalar, a, true, on_val, on_mask)),
        Source::Select { scc, args } => {
            on_val(*scc, out);
            args.iter().for_each(|a| walk_source(p, scalar, a, out, on_val, on_mask));
        }
        Source::Lanes { mask, args } => {
            on_mask(*mask, out);
            args.iter().for_each(|a| walk_source(p, scalar, a, out, on_val, on_mask));
        }
        Source::LanePhi { args, .. } => {
            args.iter().flatten().for_each(|a| walk_source(p, scalar, a, true, on_val, on_mask));
        }
    }
}

/// Collects all SSA values read (directly or via `Resources`) by a candidate
/// hoistable scalar instruction at `(b, k)`.
pub(in super::super) fn scalar_inst_reads(
    p: &Program,
    st: &Structured,
    scalar: &HashMap<Site, Address>,
    descriptors: &HashMap<(Site, bool), &Source>,
    pair_high: impl Fn(Value) -> Option<Value>,
    b: usize,
    k: usize,
) -> Vec<Value> {
    let mut out: Vec<Value> = p.blocks[b].insts[k].reads.iter().map(|r| r.1).collect();
    out.extend(scalar.get(&(b, k)).and_then(|a| a.dynamic));
    if let Some(&src) = descriptors.get(&((b, k), false)) {
        let mut masks = Vec::new();
        walk_source(p, scalar, src, false, &mut |v, _| out.push(v), &mut |m, _| masks.push(m));
        for m in masks {
            out.push(m);
            if let Some(&mb) = st.masks.get(&m) {
                for a in st.bools.support(mb) {
                    match a {
                        Atom::Lane(v) | Atom::Uniform(v) => out.push(v),
                        Atom::Opaque(v) => { out.push(v); out.extend(pair_high(v)); }
                        Atom::Phi(_) | Atom::Quad(_) | Atom::Constant(_) => {}
                    }
                }
            }
        }
    }
    out
}

/// Returns true if an `Image` instruction uses implicit 2x2 pixel-quad derivatives
/// (`sample`, `sampleBias`, `sampleCmp`, `calculateLOD`, or implicit-LOD `gather4`)
/// and therefore must execute at full quad participation outside any divergent
/// [`GuardRegion`] in pixel shaders.
pub(in super::super) fn is_implicit_deriv_image(name: &str) -> bool {
    matches!(
        name,
        "image_sample"
            | "image_sample_o"
            | "image_sample_cl"
            | "image_sample_b"
            | "image_sample_b_cl"
            | "image_sample_c"
            | "image_sample_c_cl"
            | "image_get_lod"
            | "image_gather4"
    )
}

impl<'a> Lower<'a> {
    /// Pre-scans compute and graphics (`CS`/`MS`/`PS`/`VS`) IR blocks for qualifying
    /// [`GuardRegion`]s when [`super::bitcode::opt::REGIONS`] is enabled (default-on;
    /// `319` opts out).
    ///
    /// Preconditions: `self.find_sections()` has already run (`I1`).
    pub(super) fn find_guard_regions(&mut self, lifted_loops: &HashMap<usize, rayquery::LiftedLoop>) {
        let opt = super::shader_opt();
        if opt & super::bitcode::opt::REGIONS == 0
            || !matches!(self.x.native.stage, HwStage::Cs | HwStage::Ms | HwStage::Ps | HwStage::Vs)
            || (self.x.native.stage == HwStage::Cs && self.s.threads.is_none())
            || self.pairs.is_some()
        {
            return;
        }
        let min_valu: usize = if opt & super::bitcode::opt::REGIONS_T4 != 0 { 4 } else { 6 };
        let uses = UseIndex::build(self.x, &self.sections, |lo| self.pair_high(lo));
        for b in 0..self.x.p.blocks.len() {
            if lifted_loops.contains_key(&b) || self.x.p.blocks[b].insts.is_empty() {
                continue;
            }
            let regions = self.scan_block_guard_regions(b, min_valu, &uses);
            if !regions.is_empty() {
                self.guard_regions.insert(b, regions);
            }
        }
    }

    fn is_hard_splitter(&self, b: usize, k: usize, in_section: &[bool], uses: &UseIndex) -> bool {
        if in_section[k]
            || self.x.res.waterfall.compares.contains(&(b, k))
            || uses.opaque_sites.contains(&(b, k))
            || self.ordered.contains(&(b, k))
        {
            return true;
        }
        let inst = &self.x.p.blocks[b].insts[k];
        let (name, st) = (inst.name(), self.x.st);
        // INVARIANT (#228, I1): barriers, exports, interpolation (unguarded `io::interp`
        // writes), split-LDS, PS implicit-derivative samples, WQM/quadmask ops, DPP,
        // and cross-lane ops split so helper-lane/quad/wave semantics stay exact.
        let cross_lane = name == "s_barrier"
            || matches!(inst.fields, Fields::Exp { .. } | Fields::Vintrp { .. })
            || name.starts_with("v_interp_")
            || name.starts_with("s_quadmask")
            || name.starts_with("s_wqm")
            || (self.s.pixel && matches!(inst.fields, Fields::Image { .. }) && is_implicit_deriv_image(name))
            || (self.split_lds && matches!(inst.fields, Fields::Ds { .. }))
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
            || name.starts_with("v_mbcnt")
            || matches!(name, "v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32")
            || name.starts_with("v_permlane")
            || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some());
        // INVARIANT (#228, I2): ballot / mask-as-data / scc_some ops split.
        let mask_data = reads_mask_as_data(st, inst)
            || reads_mask_operand_as_data(self.x.p.wave64, st, inst)
            || inst.reads.iter().any(|&(r, v)| r == Reg::Scc && st.scc_some.contains_key(&v))
            || inst.writes.iter().any(|&(_, w)| uses.masks_read_as_data.contains(&w));
        cross_lane || mask_data
    }

    fn scan_block_guard_regions(&self, b: usize, min_valu: usize, uses: &UseIndex) -> HashMap<usize, GuardRegion> {
        let (p, st) = (self.x.p, self.x.st);
        let insts = &p.blocks[b].insts;
        let mut in_section = vec![false; insts.len()];
        if let Some(secs) = self.sections.get(&b) {
            for (&s, sec) in secs {
                in_section[s..sec.end.saturating_add(1).min(insts.len())].fill(true);
            }
        }
        // INVARIANT (#228): Only ops opening `begin_guarded` in baseline count as
        // `guarded_mem`; `ds_read*` loads unconditionally (`ds.rs:425-499`) and
        // counts as `valu_writes` so tiny `ds_read` stretches stay branchless.
        let is_guarded_mem = |inst: &Inst| match &inst.fields {
            Fields::Buffer { .. } | Fields::Image { .. } | Fields::Flat { .. } => true,
            Fields::Ds { .. } => !inst.name().starts_with("ds_read"),
            _ => false,
        };
        // INVARIANT (#228): Cap hoisted SGPR dwords per region at 16 so long
        // scalar-interleaved stretches split rather than blowing RDNA's SGPR file.
        const MAX_HOISTED_SGPR_DWORDS: usize = 16;
        let sgpr_write_dwords = |inst: &Inst| inst.writes.iter().filter(|&&(r, _)| matches!(r, Reg::S(_))).count();
        let (mut out, mut i) = (HashMap::new(), 0);
        while i < insts.len() {
            let Some(outer_g) = st.guards[b][i] else {
                i += 1;
                continue;
            };
            // INVARIANT (#228): `Atom::Quad(_)` lowers to constant `true` (`wave_ops.rs`),
            // so in pixel shaders a guard built solely from `Quad`/`Constant` atoms opens
            // a dead branch; skip it as an outer region guard so any narrower lane
            // sub-guard inside starts the region while leaving CS byte-identical.
            if matches!(outer_g, Bool::TRUE | Bool::FALSE)
                || (self.s.pixel
                    && st
                        .bools
                        .support(outer_g)
                        .into_iter()
                        .all(|a| matches!(a, Atom::Quad(_) | Atom::Constant(_))))
                || self.is_hard_splitter(b, i, &in_section, uses)
                || !guarded_vector_writes_ok(st, &insts[i], &uses.masks_read_as_data)
            {
                i += 1;
                continue;
            }
            let (start, mut last_vec_end, mut hoisted_at_last_vec) = (i, i + 1, 0usize);
            let mut hoisted_scalars = Vec::new();
            let mut hoisted_sgpr_dwords = 0usize;
            let mut inner_defs: HashSet<Value> = insts[i].writes.iter().map(|w| w.1).collect();
            let mut seen_mem_write = is_mem_write(&insts[i]);
            let mut mem_ops = usize::from(is_guarded_mem(&insts[i]));
            let mut valu_writes = usize::from(
                !is_guarded_mem(&insts[i]) && insts[i].writes.iter().any(|&(r, _)| matches!(r, Reg::V(_))),
            );
            for (k, inst) in insts.iter().enumerate().skip(i + 1) {
                if self.is_hard_splitter(b, k, &in_section, uses) {
                    break;
                }
                let name = inst.name();
                match &inst.fields {
                    Fields::Valu(_) | Fields::Buffer { .. } | Fields::Image { .. } | Fields::Ds { .. }
                    | Fields::Flat { .. } | Fields::Vintrp { .. } | Fields::Exp { .. } => {
                        let Some(g2) = st.guards[b][k] else { break };
                        if (g2 != outer_g && !st.bools.implies_ro(g2, outer_g))
                            || !guarded_vector_writes_ok(st, inst, &uses.masks_read_as_data)
                        {
                            break;
                        }
                        inner_defs.extend(inst.writes.iter().map(|w| w.1));
                        seen_mem_write |= is_mem_write(inst);
                        if is_guarded_mem(inst) {
                            mem_ops += 1;
                        } else if inst.writes.iter().any(|&(r, _)| matches!(r, Reg::V(_))) {
                            valu_writes += 1;
                        }
                        (last_vec_end, hoisted_at_last_vec) = (k + 1, hoisted_scalars.len());
                    }
                    Fields::Sopp { .. } if name == "s_nop" || name.starts_with("s_waitcnt") => {}
                    Fields::Sopp { .. } => break,
                    Fields::Sop { dst, .. } => {
                        let dst_lo = match dst {
                            Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(*code)),
                            _ => None,
                        };
                        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(dst_lo) {
                            // INVARIANT (#228, I3): mask `Sop` emits zero DXIL (`salu.rs:124`).
                            if inst.write(Reg::Scc).is_some_and(|scc| {
                                uses.val_uses.contains_key(&scc) || uses.uniform_atoms.contains(&scc)
                            }) {
                                break;
                            }
                            inner_defs.extend(inst.writes.iter().map(|w| w.1));
                            continue;
                        }
                        let dwords = sgpr_write_dwords(inst);
                        if hoisted_sgpr_dwords + dwords > MAX_HOISTED_SGPR_DWORDS
                            || matches!(name, "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version")
                            || name.starts_with("s_waitcnt")
                            || scalar_inst_reads(p, st, &self.scalar, &self.descriptors, |lo| self.pair_high(lo), b, k)
                                .iter()
                                .any(|v| inner_defs.contains(v))
                        {
                            break;
                        }
                        hoisted_sgpr_dwords += dwords;
                        hoisted_scalars.push(k);
                    }
                    Fields::Smem { .. } => {
                        let dwords = sgpr_write_dwords(inst);
                        if seen_mem_write
                            || hoisted_sgpr_dwords + dwords > MAX_HOISTED_SGPR_DWORDS
                            || !(name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
                            || self.x.res.waterfall.loads.contains(&(b, k))
                            || scalar_inst_reads(p, st, &self.scalar, &self.descriptors, |lo| self.pair_high(lo), b, k)
                                .iter()
                                .any(|v| inner_defs.contains(v))
                        {
                            break;
                        }
                        hoisted_sgpr_dwords += dwords;
                        hoisted_scalars.push(k);
                    }
                }
            }
            hoisted_scalars.truncate(hoisted_at_last_vec);
            let end = last_vec_end;
            // INVARIANT (#228, I6): cost gate (`mem >= 1 || valu >= min_valu`).
            if mem_ops == 0 && valu_writes < min_valu {
                i += 1;
                continue;
            }
            out.insert(start, Self::build_guard_region(insts, b, start, end, outer_g, hoisted_scalars, uses));
            i = end;
        }
        out
    }

    fn build_guard_region(
        insts: &[Inst],
        b: usize,
        start: usize,
        end: usize,
        guard: Bool,
        hoisted_scalars: Vec<usize>,
        uses: &UseIndex,
    ) -> GuardRegion {
        let mut hoisted = hoisted_scalars.iter().copied().peekable();
        let (mut first_entering, mut seen_lane_bits) = (HashMap::<u8, Option<Value>>::new(), HashSet::new());
        let (mut live_out_vgprs, mut live_out_lane_bits, mut dead_lane_bits, mut inner_writes) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, inst) in insts.iter().enumerate().take(end).skip(start) {
            if hoisted.next_if_eq(&k).is_some() {
                continue;
            }
            for &(reg, w) in &inst.writes {
                inner_writes.push(w);
                match reg {
                    Reg::V(r) => {
                        let enter = *first_entering.entry(r).or_insert_with(|| inst.read(Reg::V(r)));
                        if UseIndex::has_external(&uses.val_uses, w, b, start, end) {
                            live_out_vgprs.push(LiveOutVgpr { val: w, first_entering: enter });
                        }
                    }
                    Reg::S(_) if matches!(inst.fields, Fields::Valu(_)) && seen_lane_bits.insert(w) => {
                        if UseIndex::has_external(&uses.lane_atom_uses, w, b, start, end) {
                            live_out_lane_bits.push(w);
                        } else {
                            dead_lane_bits.push(w);
                        }
                    }
                    _ => {}
                }
            }
        }
        GuardRegion { start, end, guard, hoisted_scalars, live_out_vgprs, live_out_lane_bits, dead_lane_bits, inner_writes }
    }

    /// Lowers a pre-scanned [`GuardRegion`] as a single `head -> then -> join`
    /// diamond in block `b`.
    ///
    /// Postconditions: `self.cur == join_blk`, `self.active_region_guard == None`,
    /// inner writes are evicted from `self.floats`, and live-out VGPRs / `lane_bits`
    /// resolve to their `join` `Op::Phi`s.
    pub(super) fn lower_guard_region(&mut self, b: usize, region: &GuardRegion) -> Result<(), Stop> {
        for &k in &region.hoisted_scalars {
            self.inst(b, k)?;
        }
        // Pre-resolve live-out VGPR entering values in `head` (I5).
        self.mask_ok = false;
        let entering: Vec<(Value, V)> = region
            .live_out_vgprs
            .iter()
            .map(|lv| (lv.val, lv.first_entering.and_then(|o| self.i32_of(o).ok()).unwrap_or_else(|| self.s.m.i32(0))))
            .collect();
        self.mask_ok = self.mask_data == MaskData::Console;
        let offset = self.x.p.blocks[b].insts[region.start].machine.offset;
        let cond = self.boolean(region.guard, self.cur).map_err(|w| unsupported(offset, w))?;
        let head_blk = self.cur;
        let (then_blk, join_blk) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head_blk, Term::CondBr(cond, then_blk, join_blk));

        self.cur = then_blk;
        self.active_region_guard = Some((region.guard, region.end));
        let mut hoisted = region.hoisted_scalars.iter().copied().peekable();
        let body_res: Result<(), Stop> = (region.start..region.end)
            .filter(|k| hoisted.next_if_eq(k).is_none())
            .try_for_each(|k| self.inst(b, k));
        self.active_region_guard = None;
        body_res?;

        let then_end = self.cur;
        self.s.m.terminate(then_end, Term::Br(join_blk));
        self.cur = join_blk;
        // Evict inner writes from `self.floats` so post-`join` float readers use `Phi` (I6).
        region.inner_writes.iter().for_each(|w| { self.floats.remove(w); });
        for (v_out, enter_v) in entering {
            if let Some(&Val::I32(then_v)) = self.vals.get(&v_out) {
                let phi = self.s.m.phi(join_blk, self.s.t.i32);
                self.s.m.set_phi(phi, vec![(then_v, then_end), (enter_v, head_blk)]);
                self.vals.insert(v_out, Val::I32(phi));
            }
        }
        for &lo in &region.live_out_lane_bits {
            if let Some(&then_bit) = self.lane_bits.get(&lo) {
                let (false_bit, phi) = (self.s.m.bool(false), self.s.m.phi(join_blk, self.s.t.i1));
                self.s.m.set_phi(phi, vec![(then_bit, then_end), (false_bit, head_blk)]);
                self.lane_bits.insert(lo, phi);
            }
        }
        region.dead_lane_bits.iter().for_each(|lo| { self.lane_bits.remove(lo); });
        Ok(())
    }
}

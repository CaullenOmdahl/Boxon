//! DXIL 1.5 inline ray-query emission (`dx.op.allocateRayQuery` / `dx.op.rayQuery_*`),
//! guarded by finite-ray checks (`is_finite_f32`, non-zero direction, `0 <= t_min <= t_max`) and a
//! hard [`bvh::RAY_PROCEED_LIMIT`] iteration cap with `dx.op.rayQuery_Abort` to prevent GPU TDRs.

#![allow(dead_code)] // Entry points are tested in-crate ahead of live ray-traced capture cutover.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::Shader;
use crate::bvh;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType};
use crate::resource::{Address, MEMORY, Resources, Site};
use crate::structure::{Atom, Structured};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

/// DXIL 1.5 RayQuery opcodes (Microsoft DirectX Shader Compiler `DxilConstants.h`).
pub(crate) const OP_ALLOCATE_RAY_QUERY: u32 = 178;
pub(crate) const OP_RAY_QUERY_TRACE_RAY_INLINE: u32 = 179;
pub(crate) const OP_RAY_QUERY_PROCEED: u32 = 180;
pub(crate) const OP_RAY_QUERY_ABORT: u32 = 181;
pub(crate) const OP_RAY_QUERY_COMMITTED_STATUS: u32 = 184;
pub(crate) const OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
pub(crate) const OP_RAY_QUERY_COMMITTED_RAY_T: u32 = 200;

/// Committed hit values produced by `emit_inline_ray_query`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayQueryResult {
    pub status: V,
    pub t: V,
    pub bary_u: V,
    pub bary_v: V,
}

fn is_finite_f32(s: &mut Shader, block: usize, x: V) -> V {
    let bits = s.m.cast(block, Cast::Bitcast, x, s.t.i32);
    let exp_mask = s.m.i32(0x7f80_0000);
    let exp = s.m.bin(block, Bin::And, bits, exp_mask);
    s.m.cmp(block, pred::NE, exp, exp_mask)
}

fn emit_finite_ray_guard(
    s: &mut Shader,
    block: usize,
    origin: [V; 3],
    t_min: V,
    direction: [V; 3],
    t_max: V,
) -> V {
    let mut ok = is_finite_f32(s, block, t_min);
    let fmax = is_finite_f32(s, block, t_max);
    ok = s.m.bin(block, Bin::And, ok, fmax);
    for c in origin.into_iter().chain(direction) {
        let fc = is_finite_f32(s, block, c);
        ok = s.m.bin(block, Bin::And, ok, fc);
    }

    let zero_f = s.m.f32(0);
    let mut non_zero_dir = s.m.bool(false);
    for d in direction {
        let nz = s.m.cmp(block, pred::UNE, d, zero_f);
        non_zero_dir = s.m.bin(block, Bin::Or, non_zero_dir, nz);
    }
    ok = s.m.bin(block, Bin::And, ok, non_zero_dir);

    let min_ok = s.m.cmp(block, pred::OGE, t_min, zero_f);
    let range_ok = s.m.cmp(block, pred::OGE, t_max, t_min);
    let bounds_ok = s.m.bin(block, Bin::And, min_ok, range_ok);
    s.m.bin(block, Bin::And, ok, bounds_ok)
}

/// DXIL `ResourceKind::RTAccelerationStructure` (`16`, matching `probe.cpp` `KIND[16] = "rtas"`).
pub(crate) const RESOURCE_KIND_RTAS: u32 = 16;

/// Creates an SM 6.6 `ResourceDescriptorHeap[]` handle annotated as `RTAccelerationStructure`
/// (`set = 0, binding = 7` in `vkback` / `dxil-probe`).
pub(crate) fn emit_heap_tlas_handle(s: &mut Shader, block: usize, slot_index: V) -> V {
    s.heap_handle(block, slot_index, false, false, (RESOURCE_KIND_RTAS, 0))
}

/// Guards a heap-picked RTAS slot (`#157`): returns `i1 true` iff `slot_index` is in range of
/// `SLOT_STRIDES` and its stride word carries `VIEW_AS` (confirming a live TLAS is bound).
pub(crate) fn emit_heap_tlas_guard(s: &mut Shader, block: usize, slot_index: V) -> V {
    let limit = s.m.i32(super::shader::SLOT_STRIDES_COUNT);
    let in_bounds = s.m.cmp(block, pred::ULT, slot_index, limit);
    let zero = s.m.i32(0);
    let safe_idx = s.m.select(block, in_bounds, slot_index, zero);
    let two = s.m.i32(2);
    let byte_off = s.m.bin(block, Bin::Shl, safe_idx, two);
    let h = s.root_srv_handle(super::shader::SLOT_STRIDES);
    let iu = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let r = s.op(
        block,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[h, byte_off, iu, mask, align],
    );
    let f = s.m.extract(block, r, 0);
    let word = s.m.cast(block, Cast::Bitcast, f, s.t.i32);
    let bit = s.m.i32(super::shader::VIEW_AS);
    let masked = s.m.bin(block, Bin::And, word, bit);
    let is_as = s.m.cmp(block, pred::NE, masked, zero);
    s.m.bin(block, Bin::And, in_bounds, is_as)
}

/// Emits a bounded, NaN-guarded DXIL 1.5 inline `RayQuery` sequence into `s`, returning the
/// continuation basic block index and committed hit phis (`RayQueryResult`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_ray_query(
    s: &mut Shader,
    block: usize,
    tlas_handle: V,
    ray_flags: V,
    instance_mask: V,
    origin: [V; 3],
    t_min: V,
    direction: [V; 3],
    t_max: V,
) -> (usize, RayQueryResult) {
    emit_inline_ray_query_guarded(
        s,
        block,
        tlas_handle,
        None,
        ray_flags,
        instance_mask,
        origin,
        t_min,
        direction,
        t_max,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_ray_query_guarded(
    s: &mut Shader,
    block: usize,
    tlas_handle: V,
    extra_guard: Option<V>,
    ray_flags: V,
    instance_mask: V,
    origin: [V; 3],
    t_min: V,
    direction: [V; 3],
    t_max: V,
) -> (usize, RayQueryResult) {
    let finite_ok = emit_finite_ray_guard(s, block, origin, t_min, direction, t_max);
    let entry_ok = match extra_guard {
        Some(g) => s.m.bin(block, Bin::And, finite_ok, g),
        None => finite_ok,
    };
    let trace_bb = s.m.new_block();
    let loop_hdr = s.m.new_block();
    let loop_check = s.m.new_block();
    let loop_cont = s.m.new_block();
    let abort_bb = s.m.new_block();
    let read_bb = s.m.new_block();
    let merge_bb = s.m.new_block();

    s.m.terminate(block, Term::CondBr(entry_ok, trace_bb, merge_bb));

    // trace_bb: allocate query + start inline traversal
    let rq_handle = s.op(
        trace_bb,
        "allocateRayQuery",
        Attr::NoUnwind,
        s.t.i32,
        OP_ALLOCATE_RAY_QUERY,
        &[ray_flags],
    );
    s.op(
        trace_bb,
        "rayQuery_TraceRayInline",
        Attr::NoUnwind,
        s.t.void,
        OP_RAY_QUERY_TRACE_RAY_INLINE,
        &[
            rq_handle,
            tlas_handle,
            ray_flags,
            instance_mask,
            origin[0],
            origin[1],
            origin[2],
            t_min,
            direction[0],
            direction[1],
            direction[2],
            t_max,
        ],
    );
    s.m.terminate(trace_bb, Term::Br(loop_hdr));

    // loop_hdr: phi step counter capped at bvh::RAY_PROCEED_LIMIT
    let count_phi = s.m.phi(loop_hdr, s.t.i32);
    let proceed = s.op(
        loop_hdr,
        "rayQuery_Proceed.i1",
        Attr::NoUnwind,
        s.t.i1,
        OP_RAY_QUERY_PROCEED,
        &[rq_handle],
    );
    s.m.terminate(loop_hdr, Term::CondBr(proceed, loop_check, read_bb));

    let limit = s.m.i32(bvh::RAY_PROCEED_LIMIT);
    let under_limit = s.m.cmp(loop_check, pred::IULT, count_phi, limit);
    s.m.terminate(loop_check, Term::CondBr(under_limit, loop_cont, abort_bb));

    let one = s.m.i32(1);
    let next_count = s.m.bin(loop_cont, Bin::Add, count_phi, one);
    s.m.terminate(loop_cont, Term::Br(loop_hdr));
    let zero_i = s.m.i32(0);
    s.m.set_phi(count_phi, vec![(zero_i, trace_bb), (next_count, loop_cont)]);

    // abort_bb: terminate degenerate / over-limit traversal cleanly
    s.op(
        abort_bb,
        "rayQuery_Abort",
        Attr::NoUnwind,
        s.t.void,
        OP_RAY_QUERY_ABORT,
        &[rq_handle],
    );
    s.m.terminate(abort_bb, Term::Br(read_bb));

    // read_bb: collect committed status, hit distance, and triangle barycentrics
    let status = s.op(
        read_bb,
        "rayQuery_CommittedStatus",
        Attr::ReadOnly,
        s.t.i32,
        OP_RAY_QUERY_COMMITTED_STATUS,
        &[rq_handle],
    );
    let hit_t = s.op(
        read_bb,
        "rayQuery_CommittedRayT.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_RAY_T,
        &[rq_handle],
    );
    let b0 = s.m.i8(0);
    let b1 = s.m.i8(1);
    let bary_u = s.op(
        read_bb,
        "rayQuery_CommittedTriangleBarycentrics.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        &[rq_handle, b0],
    );
    let bary_v = s.op(
        read_bb,
        "rayQuery_CommittedTriangleBarycentrics.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        &[rq_handle, b1],
    );
    s.m.terminate(read_bb, Term::Br(merge_bb));

    // merge_bb: join finite-ray traversal outcome with non-finite miss fallback
    let zero_f = s.m.f32(0);
    let out_status = s.m.phi(merge_bb, s.t.i32);
    let out_t = s.m.phi(merge_bb, s.t.f32);
    let out_u = s.m.phi(merge_bb, s.t.f32);
    let out_v = s.m.phi(merge_bb, s.t.f32);
    s.m.set_phi(out_status, vec![(zero_i, block), (status, read_bb)]);
    s.m.set_phi(out_t, vec![(t_max, block), (hit_t, read_bb)]);
    s.m.set_phi(out_u, vec![(zero_f, block), (bary_u, read_bb)]);
    s.m.set_phi(out_v, vec![(zero_f, block), (bary_v, read_bb)]);

    (
        merge_bb,
        RayQueryResult {
            status: out_status,
            t: out_t,
            bary_u: out_u,
            bary_v: out_v,
        },
    )
}

/// DXR `RAY_FLAG_FORCE_OPAQUE`.
pub(crate) const RAY_FLAG_FORCE_OPAQUE: u32 = 0x01;
/// DXR `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH`.
pub(crate) const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;

static HW_RT_LIFT_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets or clears an explicit in-process override for [`hw_rt_lift_enabled`] (e.g. `vkback`
/// honoring `vkback.conf` `rt_enabled` / `VKB_HW_RT` identically to `translate-dir` subprocesses).
pub fn set_hw_rt_lift_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    HW_RT_LIFT_OVERRIDE.store(val, std::sync::atomic::Ordering::Relaxed);
}

/// Whether hardware ray-query BVH loop lifting is enabled (`BOXON_HW_RT_LIFT`, default on; also
/// respects `BOXON_HW_RT` and `BOXON_RT` so disabled-RT runs never emit or share `OpRayQueryKHR` caches).
pub(crate) fn hw_rt_lift_enabled() -> bool {
    match HW_RT_LIFT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    for name in ["BOXON_HW_RT_LIFT", "BOXON_HW_RT", "BOXON_RT"] {
        if let Ok(v) = crate::env_var(name) {
            let t = v.trim();
            let disabled = (name == "BOXON_HW_RT_LIFT" && t.is_empty())
                || t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("off");
            if disabled {
                return false;
            }
        }
    }
    true
}

/// Meaning of an IR [`Value`] defined inside a lifted BVH traversal loop and read outside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiftedOut {
    /// Committed hit status / node type (`0` = miss, `1` = triangle).
    Status,
    /// Committed ray hit distance (`t_max` when miss).
    HitT,
    /// Committed triangle barycentric `u` (`0.0` when miss).
    BaryU,
    /// Committed triangle barycentric `v` (`0.0` when miss).
    BaryV,
    /// Constant zero (loop iteration-limit abort flag / step count).
    Zero,
    /// Unmodified value forwarded from outside the loop (`header` preheader value).
    PassThrough(Value),
}

/// Description of one software BVH outer loop lifted into inline `VK_KHR_ray_query`.
#[derive(Debug, Clone)]
pub(crate) struct LiftedLoop {
    /// IR loop header block (also carries all interior blocks except `exit_trampolines` to skip).
    pub header: usize,
    /// Unique IR preheader block entering `header`.
    pub preheader: usize,
    /// Target IR block entered when the lifted ray query finishes.
    pub next_ir: usize,
    /// Representative IR predecessor block of `next_ir` whose `tail` should alias `merge_bb`.
    pub exit_pred: usize,
    /// Empty jump-only trampoline blocks that can be skipped (only one kept as `next_ir`).
    pub skipped_trampolines: HashSet<usize>,
    /// All IR blocks belonging to the software BVH loop body (including `header`).
    pub body: HashSet<usize>,
    /// Scalar descriptor load site (`s_load_dwordx4`) providing the TLAS heap slot.
    pub tlas_load_site: Site,
    /// Pre-loop IR values for world-space ray `origin.xyz`, `direction.xyz`, and `t_max`.
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub t_max: Value,
    /// DXR `RAY_FLAG_*` mask passed to `TraceRayInline`.
    pub ray_flags: u32,
    /// Every IR value defined in `body` needed downstream, paired with its lifted value kind.
    pub outputs: Vec<(Value, LiftedOut)>,
}

fn is_exec_reg(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

fn operand_has_reg(o: &Operand, r: Reg) -> bool {
    match *o {
        Operand::Vector { reg, dwords } => {
            matches!(r, Reg::V(c) if c >= reg && c < reg + dwords)
        }
        Operand::Scalar { code, dwords } => {
            matches!(r, Reg::S(c) if c >= code && c < code + dwords)
        }
        _ => false,
    }
}

fn is_real_read(inst: &Inst, r: Reg) -> bool {
    if !inst.writes.iter().any(|&(wr, _)| wr == r) {
        return true;
    }
    if inst.reads.iter().filter(|&&(rr, _)| rr == r).count() > 1 {
        return true;
    }
    match &inst.fields {
        Fields::Valu(v) => v.src.iter().any(|o| operand_has_reg(o, r)),
        Fields::Sop { src, .. } => src.iter().any(|o| operand_has_reg(o, r)),
        Fields::Smem { base, soffset, .. } => operand_has_reg(base, r) || operand_has_reg(soffset, r),
        Fields::Ds { addr, data, .. } => {
            addr.as_ref().is_some_and(|o| operand_has_reg(o, r))
                || data.iter().any(|o| operand_has_reg(o, r))
        }
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            addr.as_ref().is_some_and(|o| operand_has_reg(o, r))
                || data.as_ref().is_some_and(|o| operand_has_reg(o, r))
                || saddr.as_ref().is_some_and(|o| operand_has_reg(o, r))
        }
        Fields::Buffer {
            addr,
            rsrc,
            soffset,
            data,
            ..
        } => {
            let in_data = inst.name().contains("store")
                && data.as_ref().is_some_and(|o| operand_has_reg(o, r));
            operand_has_reg(addr, r)
                || operand_has_reg(rsrc, r)
                || operand_has_reg(soffset, r)
                || in_data
        }
        Fields::Image {
            addr,
            rsrc,
            sampler,
            data,
            ..
        } => {
            let in_data = inst.name().contains("store") && operand_has_reg(data, r);
            addr.iter().any(|o| operand_has_reg(o, r))
                || operand_has_reg(rsrc, r)
                || sampler.as_ref().is_some_and(|o| operand_has_reg(o, r))
                || in_data
        }
        _ => true,
    }
}

fn reach_and_dom(p: &Program) -> (Vec<bool>, Vec<Vec<u64>>) {
    let nb = p.blocks.len();
    let mut reach = vec![false; nb];
    if nb == 0 {
        return (reach, Vec::new());
    }
    let mut st = vec![0usize];
    while let Some(b) = st.pop() {
        if !reach[b] {
            reach[b] = true;
            for s in p.blocks[b].exit.successors() {
                if s < nb && !reach[s] {
                    st.push(s);
                }
            }
        }
    }
    let words = nb.div_ceil(64);
    let mut all_mask = vec![!0u64; words];
    if nb % 64 != 0 {
        all_mask[words - 1] = (1u64 << (nb % 64)) - 1;
    }
    let mut dom = vec![all_mask; nb];
    dom[0] = vec![0u64; words];
    dom[0][0] = 1;
    loop {
        let mut changed = false;
        for b in 1..nb {
            if !reach[b] {
                continue;
            }
            let mut rpreds = p.blocks[b].preds.iter().copied().filter(|&x| reach[x]);
            let Some(first) = rpreds.next() else {
                continue;
            };
            let mut new_dom = dom[first].clone();
            for pr in rpreds {
                for (w, slot) in new_dom.iter_mut().enumerate() {
                    *slot &= dom[pr][w];
                }
            }
            new_dom[b / 64] |= 1u64 << (b % 64);
            if new_dom != dom[b] {
                dom[b] = new_dom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (reach, dom)
}

fn dom_contains(dom: &[Vec<u64>], a: usize, b: usize) -> bool {
    (dom[b][a / 64] >> (a % 64)) & 1 != 0
}

fn find_tlas_load_site(
    p: &Program,
    native: &NativeProgram,
    scalar_map: &HashMap<Site, Address>,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    dom: &[Vec<u64>],
    header: usize,
    body: &HashSet<usize>,
    bvh_site: Site,
) -> Option<Site> {
    let bvh_inst = &p.blocks[bvh_site.0].insts[bvh_site.1];
    let is64 = bvh_inst.name() == "image_bvh64_intersect_ray";
    let mut q = VecDeque::new();
    let ptr_regs = if is64 { 2 } else { 1 };
    for &(_, v) in bvh_inst.reads.iter().take(ptr_regs) {
        q.push_back(v);
    }
    let mut seen = HashSet::new();
    let mut found = HashSet::new();
    while let Some(v) = q.pop_front() {
        if !seen.insert(v) || seen.len() > 256 {
            continue;
        }
        let Some(&(db, di)) = def_block.get(&v) else {
            continue;
        };
        match di {
            None => {
                let phi = p.blocks[db].phis.iter().find(|ph| ph.value == v)?;
                for (&pr, &av) in p.blocks[db].preds.iter().zip(&phi.args) {
                    if db == header && body.contains(&pr) {
                        continue;
                    }
                    q.push_back(av);
                }
            }
            Some(ii) => {
                let ins = &p.blocks[db].insts[ii];
                if let Some(addr) = scalar_map.get(&(db, ii))
                    && addr.param != MEMORY
                {
                    let count_ok = matches!(
                        &ins.fields,
                        Fields::Smem { base: Operand::Scalar { .. }, data: Some(Operand::Scalar { dwords, .. }), .. } if *dwords <= 4
                    );
                    let rp_opt = native.layout.get(addr.param);
                    let root_ok = matches!(
                        rp_opt.map(|rp| rp.root),
                        Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)
                    );
                    let kind_ok = match rp_opt {
                        Some(rp) if rp.root == RootType::Table && addr.dynamic.is_none() => {
                            let dword = addr.offset / 4;
                            native
                                .used
                                .iter()
                                .filter(|u| {
                                    u.root == RootType::Table
                                        && u.user_data == rp.user_data
                                        && u.table_offset_dwords <= dword
                                })
                                .max_by_key(|u| u.table_offset_dwords)
                                .is_some_and(|u| {
                                    u.dwords == 4
                                        && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
                                })
                        }
                        _ => true,
                    };
                    if count_ok
                        && root_ok
                        && kind_ok
                        && addr.offset % 32 == 0
                        && !body.contains(&db)
                        && dom_contains(dom, db, header)
                    {
                        found.insert((db, ii));
                    }
                    continue;
                }
                for &(r, rv) in &ins.reads {
                    if !is_exec_reg(r) && is_real_read(ins, r) {
                        q.push_back(rv);
                    }
                }
            }
        }
    }
    (found.len() == 1).then(|| *found.iter().next().unwrap())
}

fn trace_preloop_ray_value(
    p: &Program,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    reach: &[bool],
    header: usize,
    preheader: usize,
    body: &HashSet<usize>,
    start: Value,
) -> Option<Value> {
    let mut cur = start;
    let mut seen = HashSet::new();
    for _ in 0..16 {
        if !def_block.get(&cur).is_some_and(|&(db, _)| body.contains(&db)) {
            return Some(cur);
        }
        if !seen.insert(cur) {
            return None;
        }
        let &(db, di) = def_block.get(&cur)?;
        match di {
            None => {
                let phi = p.blocks[db].phis.iter().find(|ph| ph.value == cur)?;
                if db == header {
                    let arg = p.blocks[db]
                        .preds
                        .iter()
                        .zip(&phi.args)
                        .find_map(|(&pr, &av)| (pr == preheader).then_some(av))?;
                    cur = arg;
                } else {
                    let ext_args: Vec<Value> = p.blocks[db]
                        .preds
                        .iter()
                        .zip(&phi.args)
                        .filter_map(|(&pr, &av)| (reach[pr] && !body.contains(&pr)).then_some(av))
                        .collect();
                    if ext_args.len() == 1 {
                        cur = ext_args[0];
                    } else if let Some(&a0) = phi.args.first()
                        && phi.args.iter().all(|&a| a == a0)
                    {
                        cur = a0;
                    } else {
                        return None;
                    }
                }
            }
            Some(ii) => {
                let ins = &p.blocks[db].insts[ii];
                if ins.name() == "v_mov_b32" || ins.name() == "v_cndmask_b32" {
                    // For GPURT `v_cndmask_b32` switching between world ray (`src0`, from header phi)
                    // and BLAS object ray (`src1`), follow `src0` (or whichever VGPR traces to preheader).
                    let v_reads: Vec<Value> = ins
                        .reads
                        .iter()
                        .filter(|&&(r, _)| !is_exec_reg(r) && !matches!(r, Reg::S(_)) && is_real_read(ins, r))
                        .map(|&(_, rv)| rv)
                        .collect();
                    if v_reads.is_empty() {
                        return None;
                    }
                    cur = v_reads[0];
                } else {
                    return None;
                }
            }
        }
    }
    None
}

fn is_abort_const_pair(ins: &Inst) -> bool {
    if ins.name() != "v_cndmask_b32" {
        return false;
    }
    let Fields::Valu(v) = &ins.fields else {
        return false;
    };
    if v.src.len() < 2 {
        return false;
    }
    let is_0_or_m1 = |op: &Operand| match *op {
        Operand::Const(128) | Operand::Literal(0) => true,
        Operand::Const(193) | Operand::Literal(u32::MAX) => true,
        _ => false,
    };
    is_0_or_m1(&v.src[0]) && is_0_or_m1(&v.src[1])
}

fn user_tests_abort_minus_one(ins: &Inst) -> bool {
    if ins.name() != "v_cmp_eq_u32" {
        return false;
    }
    let Fields::Valu(v) = &ins.fields else {
        return false;
    };
    v.src.iter().any(|o| matches!(*o, Operand::Const(193) | Operand::Literal(u32::MAX)))
}

fn user_tests_step_limit(ins: &Inst, v_val: Value) -> bool {
    let Some(r_of_v) = ins.reads.iter().find_map(|&(r, rv)| (rv == v_val && is_real_read(ins, r)).then_some(r)) else {
        return false;
    };
    let Fields::Valu(vf) = &ins.fields else {
        return false;
    };
    if vf.src.len() != 2 {
        return false;
    }
    let is_pos_const = |o: &Operand| match *o {
        Operand::Const(c) if c > 128 && c < 193 => Some(u32::from(c - 128)),
        Operand::Literal(l) if l > 0 && l < 0x8000_0000 => Some(l),
        _ => None,
    };
    match ins.name() {
        "v_cmp_lt_u32"
        | "v_cmp_le_u32"
        | "v_cmp_gt_u32"
        | "v_cmp_ge_u32"
        | "v_cmp_lt_i32"
        | "v_cmp_le_i32"
        | "v_cmp_gt_i32"
        | "v_cmp_ge_i32" => {
            (is_pos_const(&vf.src[0]).is_some() && operand_has_reg(&vf.src[1], r_of_v))
                || (operand_has_reg(&vf.src[0], r_of_v) && is_pos_const(&vf.src[1]).is_some())
        }
        _ => false,
    }
}

fn is_float_compare_user(ins: &Inst) -> bool {
    ins.name().ends_with("_f32") && ins.name().starts_with("v_cmp_")
}

fn is_float_result_user(ins: &Inst) -> bool {
    is_float_compare_user(ins)
        || matches!(
            ins.name(),
            "v_cndmask_b32"
                | "v_mov_b32"
                | "v_mul_f32"
                | "v_mul_legacy_f32"
                | "v_add_f32"
                | "v_sub_f32"
                | "v_subrev_f32"
                | "v_fma_f32"
                | "v_mad_f32"
                | "v_min_f32"
                | "v_max_f32"
        )
}

fn is_status_user(ins: &Inst) -> bool {
    match ins.name() {
        "v_cmp_ne_u32" | "v_cmp_eq_u32" => {
            let Fields::Valu(v) = &ins.fields else {
                return false;
            };
            v.src.iter().any(|o| matches!(*o, Operand::Const(128) | Operand::Literal(0)))
        }
        "v_and_b32" => {
            let Fields::Valu(v) = &ins.fields else {
                return false;
            };
            v.src.iter().any(|o| matches!(*o, Operand::Const(132) | Operand::Literal(4)))
        }
        _ => false,
    }
}

fn trace_body_slice_ops(
    p: &Program,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    body: &HashSet<usize>,
    start: Value,
) -> (Vec<&'static str>, HashSet<Value>) {
    let mut ops = Vec::new();
    let mut ext_seeds = HashSet::new();
    let mut q = VecDeque::from([start]);
    let mut seen = HashSet::new();
    while let Some(v) = q.pop_front() {
        if !seen.insert(v) || seen.len() > 96 {
            continue;
        }
        let Some(&(db, di)) = def_block.get(&v) else {
            ext_seeds.insert(v);
            continue;
        };
        if !body.contains(&db) {
            ext_seeds.insert(v);
            continue;
        }
        match di {
            None => {
                if let Some(phi) = p.blocks[db].phis.iter().find(|ph| ph.value == v) {
                    for &av in &phi.args {
                        q.push_back(av);
                    }
                }
            }
            Some(ii) => {
                let ins = &p.blocks[db].insts[ii];
                ops.push(ins.name());
                if ins.name().starts_with("image_bvh") {
                    continue;
                }
                if ins.name() == "v_cndmask_b32"
                    && let Fields::Valu(vf) = &ins.fields
                {
                    // Follow only selected data values (src0, src1), not the scalar condition src2,
                    // so `HitT` distance dataflow stays separate from `Status` / hit-test conditions.
                    for op in vf.src.iter().take(2) {
                        for &(r, rv) in &ins.reads {
                            if !is_exec_reg(r) && is_real_read(ins, r) && operand_has_reg(op, r) {
                                q.push_back(rv);
                            }
                        }
                    }
                    continue;
                }
                for &(r, rv) in &ins.reads {
                    if !is_exec_reg(r) && is_real_read(ins, r) {
                        q.push_back(rv);
                    }
                }
            }
        }
    }
    (ops, ext_seeds)
}

fn trace_bvh_output_lanes(
    p: &Program,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    body: &HashSet<usize>,
    start: Value,
) -> BTreeSet<usize> {
    let mut lanes = BTreeSet::new();
    let mut q = VecDeque::from([start]);
    let mut seen = HashSet::new();
    while let Some(v) = q.pop_front() {
        if !seen.insert(v) || seen.len() > 96 {
            continue;
        }
        let Some(&(db, di)) = def_block.get(&v) else {
            continue;
        };
        if !body.contains(&db) {
            continue;
        }
        match di {
            None => {
                if let Some(phi) = p.blocks[db].phis.iter().find(|ph| ph.value == v) {
                    for &av in &phi.args {
                        q.push_back(av);
                    }
                }
            }
            Some(ii) => {
                let ins = &p.blocks[db].insts[ii];
                if ins.name().starts_with("image_bvh") {
                    if let Some(lane) = ins.writes.iter().position(|&(_, w)| w == v) {
                        lanes.insert(lane);
                    }
                    continue;
                }
                if ins.name() == "v_cndmask_b32"
                    && let Fields::Valu(vf) = &ins.fields
                {
                    for op in vf.src.iter().take(2) {
                        for &(r, rv) in &ins.reads {
                            if !is_exec_reg(r) && is_real_read(ins, r) && operand_has_reg(op, r) {
                                q.push_back(rv);
                            }
                        }
                    }
                    continue;
                }
                for &(r, rv) in &ins.reads {
                    if !is_exec_reg(r) && is_real_read(ins, r) {
                        q.push_back(rv);
                    }
                }
            }
        }
    }
    lanes
}

fn classify_live_out(
    p: &Program,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    body: &HashSet<usize>,
    passthrough: &HashSet<Value>,
    val_alias: &HashMap<Value, Value>,
    t_max: Value,
    rv: Value,
    users: &[(usize, usize)],
) -> Option<LiftedOut> {
    if passthrough.contains(&rv) {
        if let Some(&ext) = val_alias.get(&rv)
            && !def_block.get(&ext).is_some_and(|&(db, _)| body.contains(&db))
        {
            return Some(LiftedOut::PassThrough(ext));
        }
    }
    if let Some(&ext) = val_alias.get(&rv)
        && !def_block.get(&ext).is_some_and(|&(db, _)| body.contains(&db))
    {
        return Some(LiftedOut::PassThrough(ext));
    }
    if users.is_empty() {
        return Some(LiftedOut::Zero);
    }

    // 1. Loop abort flag (`v_cndmask` over 0/-1) checked with `== -1`.
    if let Some(&(db, Some(ii))) = def_block.get(&rv)
        && body.contains(&db)
        && is_abort_const_pair(&p.blocks[db].insts[ii])
        && users
            .iter()
            .all(|&(ub, ui)| user_tests_abort_minus_one(&p.blocks[ub].insts[ui]))
    {
        return Some(LiftedOut::Zero);
    }

    let (ops, ext_seeds) = trace_body_slice_ops(p, def_block, body, rv);
    let has_step_inc = ops.iter().any(|&n| n == "v_add_nc_u32");
    let has_bvh = ops.iter().any(|&n| n.starts_with("image_bvh"));
    let has_rcp = ops.iter().any(|&n| n == "v_rcp_f32");
    let has_fmul = ops
        .iter()
        .any(|&n| n == "v_mul_f32" || n == "v_mul_legacy_f32" || n == "v_min_f32");

    // 2. Step counter (`v_add_nc_u32` loop counter without `image_bvh*` dependency).
    if has_step_inc
        && !has_bvh
        && users
            .iter()
            .all(|&(ub, ui)| user_tests_step_limit(&p.blocks[ub].insts[ui], rv))
    {
        return Some(LiftedOut::Zero);
    }

    // 3. Committed ray distance `HitT` (`v_rcp_f32` + `v_mul*_f32`/`v_min_f32` from `t_max`)
    //    or triangle barycentrics `BaryU` / `BaryV`.
    if has_bvh && has_rcp && has_fmul && users.iter().all(|&(ub, ui)| is_float_result_user(&p.blocks[ub].insts[ui])) {
        let lanes = trace_bvh_output_lanes(p, def_block, body, rv);
        if !lanes.contains(&2)
            && !lanes.contains(&3)
            && ext_seeds.iter().all(|&s| s == t_max || trace_mov_eq(p, def_block, s, t_max))
        {
            return Some(LiftedOut::HitT);
        }
        if lanes.contains(&2) && !lanes.contains(&0) && !lanes.contains(&3) {
            return Some(LiftedOut::BaryU);
        }
        if lanes.contains(&3) && !lanes.contains(&0) && !lanes.contains(&2) {
            return Some(LiftedOut::BaryV);
        }
    }

    // 4. Hit status / node type (`!= 0`, `== 0`, or `& 4`), without float distance math.
    let has_bvh_node = has_bvh
        || ops
            .iter()
            .any(|&n| n == "ds_wrxchg_rtn_b32" || n == "global_load_dword");
    if has_bvh_node
        && !has_rcp
        && !has_fmul
        && users
            .iter()
            .all(|&(ub, ui)| is_status_user(&p.blocks[ub].insts[ui]))
    {
        return Some(LiftedOut::Status);
    }

    None
}

fn trace_mov_eq(
    p: &Program,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    a: Value,
    b: Value,
) -> bool {
    if a == b {
        return true;
    }
    let Some(&(db, Some(ii))) = def_block.get(&a) else {
        return false;
    };
    let ins = &p.blocks[db].insts[ii];
    if ins.name() == "v_mov_b32" {
        return ins
            .reads
            .iter()
            .any(|&(r, rv)| !is_exec_reg(r) && is_real_read(ins, r) && trace_mov_eq(p, def_block, rv, b));
    }
    false
}

fn is_empty_jump_block(p: &Program, b: usize, target: usize) -> bool {
    let blk = &p.blocks[b];
    if !blk.phis.is_empty() || blk.preds.len() != 1 {
        return false;
    }
    if !matches!(blk.exit, crate::ir::Exit::Jump(t) if t == target) {
        return false;
    }
    blk.insts
        .iter()
        .all(|i| i.writes.is_empty() && i.name() == "s_branch")
}

fn find_loop_exit(
    p: &Program,
    reach: &[bool],
    body: &HashSet<usize>,
) -> Option<(usize, usize, usize, HashSet<usize>)> {
    let mut exit_edges = Vec::new();
    for &b in body {
        for s in p.blocks[b].exit.successors() {
            if s < reach.len() && reach[s] && !body.contains(&s) {
                exit_edges.push((b, s));
            }
        }
    }
    if exit_edges.is_empty() {
        return None;
    }
    if exit_edges.len() == 1 {
        let (ep, ei) = exit_edges[0];
        return Some((ep, ei, ei, HashSet::new()));
    }
    // Collapse multiple exits that all step through phi-free jump-only trampolines into one merge target.
    let first_target = match p.blocks[exit_edges[0].1].exit {
        crate::ir::Exit::Jump(t) if is_empty_jump_block(p, exit_edges[0].1, t) => t,
        _ => return None,
    };
    if !exit_edges
        .iter()
        .all(|&(_, s)| is_empty_jump_block(p, s, first_target))
    {
        return None;
    }
    let (ep, rep) = exit_edges[0];
    let skipped_trampolines: HashSet<usize> = exit_edges.iter().skip(1).map(|&(_, s)| s).collect();
    Some((ep, rep, rep, skipped_trampolines))
}

fn uses_body_in_masks(
    p: &Program,
    st: &Structured,
    def_block: &HashMap<Value, (usize, Option<usize>)>,
    reach: &[bool],
    all_skipped: &HashSet<usize>,
    header_blocks: &HashSet<usize>,
    body: &HashSet<usize>,
) -> bool {
    let in_body = |b: usize| body.contains(&b);
    let mut phi_block = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for ph in &blk.phis {
            phi_block.insert(ph.value, b);
        }
    }
    let bool_touches_body = |bid| {
        st.bools.support(bid).iter().any(|a| match a {
            Atom::Phi(id) => phi_block.get(&id).is_some_and(|&pb| in_body(pb)),
            Atom::Lane(v) | Atom::Opaque(v) => {
                def_block.get(&v).is_some_and(|&(db, _)| in_body(db))
            }
            _ => false,
        })
    };
    for b in 0..p.blocks.len() {
        if !reach[b] || in_body(b) || all_skipped.contains(&b) || header_blocks.contains(&b) {
            continue;
        }
        match st.exits[b] {
            crate::structure::LaneExit::Branch { when, .. } if bool_touches_body(when) => {
                return true;
            }
            _ => {}
        }
        for g in &st.guards[b] {
            if let Some(gb) = *g
                && bool_touches_body(gb)
            {
                return true;
            }
        }
        for ph in &p.blocks[b].phis {
            if let Some(args) = st.phi_masks.get(&ph.value) {
                for (&pr, &ab) in p.blocks[b].preds.iter().zip(args) {
                    if !in_body(pr) && !all_skipped.contains(&pr) && bool_touches_body(ab) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Identifies pure outer BVH traversal loops that can be lifted into inline `VK_KHR_ray_query`.
///
/// Any loop that does not meet every safety invariant is left out so the emitter falls back
/// cleanly to software node traversal in [`super::lower::intersect`].
pub(crate) fn find_liftable_bvh_loops(
    p: &Program,
    native: &NativeProgram,
    res: &Resources,
    st: &Structured,
) -> HashMap<usize, LiftedLoop> {
    if !hw_rt_lift_enabled() || native.stage != HwStage::Cs || res.bvh.is_empty() {
        return HashMap::new();
    }
    let nb = p.blocks.len();
    let (reach, dom) = reach_and_dom(p);

    let mut loops_by_hdr: BTreeMap<usize, HashSet<usize>> = BTreeMap::new();
    for l in 0..nb {
        if !reach[l] {
            continue;
        }
        for h in p.blocks[l].exit.successors() {
            if h < nb && reach[h] && dom_contains(&dom, h, l) {
                let body = loops_by_hdr.entry(h).or_default();
                body.insert(h);
                if body.insert(l) {
                    let mut wl = vec![l];
                    while let Some(cur) = wl.pop() {
                        for &pr in &p.blocks[cur].preds {
                            if reach[pr] && body.insert(pr) {
                                wl.push(pr);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut bvh_loops: Vec<(usize, HashSet<usize>)> = loops_by_hdr
        .into_iter()
        .filter(|(_, body)| res.bvh.iter().any(|(s, _)| body.contains(&s.0)))
        .collect();
    let all_bodies: Vec<HashSet<usize>> = bvh_loops.iter().map(|(_, b)| b.clone()).collect();
    bvh_loops.retain(|(h, body)| !all_bodies.iter().any(|ob| ob.len() > body.len() && ob.contains(h)));

    let mut def_block: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            def_block.insert(phi.value, (b, None));
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def_block.insert(w, (b, Some(ii)));
            }
        }
    }
    let scalar_map: HashMap<Site, Address> = res.scalar.iter().copied().collect();

    struct Cand {
        header: usize,
        preheader: usize,
        exit_pred: usize,
        next_ir: usize,
        skipped_trampolines: HashSet<usize>,
        body: HashSet<usize>,
        tlas_load_site: Site,
        origin: [Value; 3],
        direction: [Value; 3],
        t_max: Value,
        def_in_body: HashSet<Value>,
        passthrough: HashSet<Value>,
        val_alias: HashMap<Value, Value>,
    }

    let mut cands = Vec::new();
    for (header, body) in bvh_loops {
        let mut pure = true;
        for &b in &body {
            for inst in &p.blocks[b].insts {
                let n = inst.name();
                if (n.starts_with("image_") && !n.starts_with("image_bvh"))
                    || n.starts_with("buffer_")
                    || n.starts_with("global_store")
                    || n.starts_with("flat_store")
                {
                    pure = false;
                    break;
                }
            }
            if !pure {
                break;
            }
        }
        if !pure {
            continue;
        }
        let entries: Vec<usize> = p.blocks[header]
            .preds
            .iter()
            .copied()
            .filter(|&pr| reach[pr] && !body.contains(&pr))
            .collect();
        if entries.len() != 1 {
            continue;
        }
        let preheader = entries[0];
        let Some((exit_pred, next_ir, _rep_check, skipped_trampolines)) =
            find_loop_exit(p, &reach, &body)
        else {
            continue;
        };

        // Pick the outer BVH site in the loop (closest to header in dominator/RPO order, or first).
        let Some(&(outer_site, _)) = res
            .bvh
            .iter()
            .filter(|(s, _)| body.contains(&s.0))
            .min_by_key(|(s, _)| (s.0 != header, s.0, s.1))
        else {
            continue;
        };
        let Some(tlas_load_site) =
            find_tlas_load_site(p, native, &scalar_map, &def_block, &dom, header, &body, outer_site)
        else {
            continue;
        };

        let outer_inst = &p.blocks[outer_site.0].insts[outer_site.1];
        let is64 = outer_inst.name() == "image_bvh64_intersect_ray";
        let skip = if is64 { 2 } else { 1 };
        let mut ray_v = Vec::with_capacity(7);
        for &(_, v) in outer_inst.reads.iter().skip(skip).take(7) {
            let Some(ext_v) =
                trace_preloop_ray_value(p, &def_block, &reach, header, preheader, &body, v)
            else {
                ray_v.clear();
                break;
            };
            ray_v.push(ext_v);
        }
        if ray_v.len() != 7 {
            continue;
        }
        let t_max = ray_v[0];
        let origin = [ray_v[1], ray_v[2], ray_v[3]];
        let direction = [ray_v[4], ray_v[5], ray_v[6]];

        let mut def_in_body = HashSet::new();
        for &b in &body {
            for phi in &p.blocks[b].phis {
                def_in_body.insert(phi.value);
            }
            for inst in &p.blocks[b].insts {
                for &(_, w) in &inst.writes {
                    def_in_body.insert(w);
                }
            }
        }

        let mut passthrough = HashSet::new();
        let mut fwd_ext = HashMap::new();
        for phi in &p.blocks[header].phis {
            let ext_vs: Vec<Value> = p.blocks[header]
                .preds
                .iter()
                .zip(&phi.args)
                .filter_map(|(&pr, &v)| (reach[pr] && !body.contains(&pr)).then_some(v))
                .collect();
            if ext_vs.len() == 1 {
                fwd_ext.insert(phi.value, ext_vs[0]);
            }
        }
        let mut val_alias = fwd_ext.clone();
        loop {
            let mut ch = false;
            for &b in &body {
                if b == header {
                    for phi in &p.blocks[b].phis {
                        let Some(&ext_v) = fwd_ext.get(&phi.value) else {
                            continue;
                        };
                        let all_same = p.blocks[b].preds.iter().zip(&phi.args).all(|(&pr, &av)| {
                            !reach[pr]
                                || !body.contains(&pr)
                                || av == ext_v
                                || val_alias.get(&av) == Some(&phi.value)
                                || val_alias.get(&av) == Some(&ext_v)
                        });
                        if all_same && passthrough.insert(phi.value) {
                            ch = true;
                        }
                    }
                    continue;
                }
                for phi in &p.blocks[b].phis {
                    let mut targets = phi.args.iter().filter_map(|av| {
                        val_alias
                            .get(av)
                            .copied()
                            .or_else(|| (!def_in_body.contains(av)).then_some(*av))
                    });
                    if let Some(first) = targets.next()
                        && !phi.args.is_empty()
                        && targets.clone().count() + 1 == phi.args.len()
                        && targets.all(|t| t == first)
                        && val_alias.insert(phi.value, first).is_none()
                    {
                        ch = true;
                    }
                }
            }
            if !ch {
                break;
            }
        }

        cands.push(Cand {
            header,
            preheader,
            exit_pred,
            next_ir,
            skipped_trampolines,
            body,
            tlas_load_site,
            origin,
            direction,
            t_max,
            def_in_body,
            passthrough,
            val_alias,
        });
    }

    // Iterate to a fixed point so live-outs consumed solely inside another lifted loop's skipped
    // body do not block lifting when both loops qualify.
    let mut kept = vec![true; cands.len()];
    let mut outputs_per_cand: Vec<Vec<(Value, LiftedOut)>> = vec![Vec::new(); cands.len()];
    loop {
        let mut changed = false;
        let mut all_skipped = HashSet::new();
        let mut all_headers = HashSet::new();
        for (idx, c) in cands.iter().enumerate() {
            if kept[idx] {
                all_headers.insert(c.header);
                for &b in &c.body {
                    if b != c.header {
                        all_skipped.insert(b);
                    }
                }
                all_skipped.extend(&c.skipped_trampolines);
            }
        }
        let non_skipped_post: Vec<usize> = (0..nb)
            .filter(|&b| reach[b] && !all_skipped.contains(&b) && !all_headers.contains(&b))
            .collect();

        for (idx, c) in cands.iter().enumerate() {
            if !kept[idx] {
                continue;
            }
            if uses_body_in_masks(p, st, &def_block, &reach, &all_skipped, &all_headers, &c.body) {
                kept[idx] = false;
                changed = true;
                continue;
            }

            // Collect transitive roots reaching any real instruction outside all_skipped + body.
            let mut ext_phi_roots: HashMap<Value, BTreeSet<Value>> = HashMap::new();
            for _pass in 0..8 {
                let mut grow = false;
                for &b in &non_skipped_post {
                    if c.body.contains(&b) {
                        continue;
                    }
                    for phi in &p.blocks[b].phis {
                        if is_exec_reg(phi.reg) {
                            continue;
                        }
                        let mut set = ext_phi_roots.get(&phi.value).cloned().unwrap_or_default();
                        for (&pr, &av) in p.blocks[b].preds.iter().zip(&phi.args) {
                            if !reach[pr] || all_skipped.contains(&pr) && pr != c.exit_pred {
                                continue;
                            }
                            if c.def_in_body.contains(&av) {
                                if set.insert(av) {
                                    grow = true;
                                }
                            } else if let Some(s) = ext_phi_roots.get(&av) {
                                let before = set.len();
                                set.extend(s.iter().copied());
                                if set.len() != before {
                                    grow = true;
                                }
                            }
                        }
                        if !set.is_empty() {
                            ext_phi_roots.insert(phi.value, set);
                        }
                    }
                }
                if !grow {
                    break;
                }
            }

            let mut real_uses: BTreeMap<Value, Vec<(usize, usize)>> = BTreeMap::new();
            let mut all_phi_vals: BTreeSet<Value> = BTreeSet::new();
            for &b in &non_skipped_post {
                if c.body.contains(&b) {
                    continue;
                }
                for phi in &p.blocks[b].phis {
                    if is_exec_reg(phi.reg) {
                        continue;
                    }
                    for (&pr, &av) in p.blocks[b].preds.iter().zip(&phi.args) {
                        if (!all_skipped.contains(&pr) || pr == c.exit_pred) && c.def_in_body.contains(&av) {
                            all_phi_vals.insert(av);
                        }
                    }
                }
                for (ii, inst) in p.blocks[b].insts.iter().enumerate() {
                    for &(r, v) in &inst.reads {
                        if is_exec_reg(r) || !is_real_read(inst, r) {
                            continue;
                        }
                        if c.def_in_body.contains(&v) {
                            real_uses.entry(v).or_default().push((b, ii));
                        } else if let Some(roots) = ext_phi_roots.get(&v) {
                            for &rv in roots {
                                real_uses.entry(rv).or_default().push((b, ii));
                            }
                        }
                    }
                }
            }

            let mut out_map: BTreeMap<Value, LiftedOut> = BTreeMap::new();
            let mut ok = true;
            for (&rv, users) in &real_uses {
                if let Some(kind) = classify_live_out(
                    p,
                    &def_block,
                    &c.body,
                    &c.passthrough,
                    &c.val_alias,
                    c.t_max,
                    rv,
                    users,
                ) {
                    out_map.insert(rv, kind);
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                kept[idx] = false;
                changed = true;
                continue;
            }
            for pv in all_phi_vals {
                out_map.entry(pv).or_insert_with(|| {
                    if let Some(&ext) = c.val_alias.get(&pv)
                        && !c.def_in_body.contains(&ext)
                    {
                        LiftedOut::PassThrough(ext)
                    } else {
                        LiftedOut::Zero
                    }
                });
            }
            outputs_per_cand[idx] = out_map.into_iter().collect();
        }
        if !changed {
            break;
        }
    }

    let mut result = HashMap::new();
    for (idx, c) in cands.into_iter().enumerate() {
        if !kept[idx] {
            continue;
        }
        let outputs = std::mem::take(&mut outputs_per_cand[idx]);
        let need_closest = outputs
            .iter()
            .any(|&(_, k)| matches!(k, LiftedOut::HitT | LiftedOut::BaryU | LiftedOut::BaryV));
        let ray_flags = if need_closest {
            RAY_FLAG_FORCE_OPAQUE
        } else {
            RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
        };
        result.insert(
            c.header,
            LiftedLoop {
                header: c.header,
                preheader: c.preheader,
                next_ir: c.next_ir,
                exit_pred: c.exit_pred,
                skipped_trampolines: c.skipped_trampolines,
                body: c.body,
                tlas_load_site: c.tlas_load_site,
                origin: c.origin,
                direction: c.direction,
                t_max: c.t_max,
                ray_flags,
                outputs,
            },
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_guarded_inline_ray_query_with_proceed_cap_and_abort() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let bind = [s.m.i32(0), s.m.i32(0), s.m.i32(0), s.m.i8(0)];
        let bind_v = s.m.aggregate(s.t.bind, &bind);
        let c0 = s.m.i32(0);
        let b_false = s.m.bool(false);
        let tlas_handle = s.op(
            entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            s.t.handle,
            217,
            &[bind_v, c0, b_false],
        );
        let origin = [s.m.f32(0), s.m.f32(0), s.m.f32(0)];
        let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
        let t_min = s.m.f32(0);
        let t_max = s.m.f32(100.0f32.to_bits());
        let mask = s.m.i32(0xff);
        let (done_bb, res) = emit_inline_ray_query(
            &mut s,
            entry,
            tlas_handle,
            c0,
            mask,
            origin,
            t_min,
            direction,
            t_max,
        );
        // Keep phi results referenced so dead-code pruning retains the ray-query outputs.
        let cast_t = s.m.cast(done_bb, Cast::FpToUi, res.t, s.t.i32);
        let _keep = s.m.bin(done_bb, Bin::Add, res.status, cast_t);
        s.m.terminate(done_bb, Term::Ret);

        let bitcode = s.m.write();
        assert!(bitcode.starts_with(b"BC\xC0\xDE"));

        let void_fn_ty = s.m.func_ty(s.t.void, vec![]);
        let V::Func(sentinel_idx) = s.m.function("__test_sentinel", void_fn_ty, None, false) else {
            unreachable!()
        };
        for expected in [
            "dx.op.allocateRayQuery",
            "dx.op.rayQuery_TraceRayInline",
            "dx.op.rayQuery_Proceed.i1",
            "dx.op.rayQuery_Abort",
            "dx.op.rayQuery_CommittedStatus",
            "dx.op.rayQuery_CommittedRayT.f32",
            "dx.op.rayQuery_CommittedTriangleBarycentrics.f32",
        ] {
            let re_id = s.m.function(expected, void_fn_ty, None, false);
            assert!(
                matches!(re_id, V::Func(idx) if idx > 0 && idx < sentinel_idx),
                "expected {expected} to be pre-registered before sentinel"
            );
        }
    }

    #[test]
    fn compiles_inline_ray_query_to_spirv_via_dxil_probe() {
        let home = std::env::var("HOME").unwrap_or_default();
        let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
        if !probe.is_file() {
            return;
        }
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let tlas_handle = emit_heap_tlas_handle(&mut s, entry, zero);
        let origin = [s.m.f32(0), s.m.f32(0), s.m.f32(0)];
        let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
        let t_min = s.m.f32(0);
        let t_max = s.m.f32(100.0f32.to_bits());
        let mask = s.m.i32(0xff);
        let (done_bb, res) = emit_inline_ray_query(
            &mut s,
            entry,
            tlas_handle,
            zero,
            mask,
            origin,
            t_min,
            direction,
            t_max,
        );
        let uav = s.heap_handle(done_bb, one, false, false, (10 | 0x1000, 0x409));
        let status_f = s.m.cast(done_bb, Cast::UiToFp, res.status, s.t.f32);
        let mask_f = s.m.i8(0xF);
        s.op(
            done_bb,
            "bufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            69,
            &[uav, zero, zero, status_f, res.t, res.bary_u, res.bary_v, mask_f],
        );
        s.m.terminate(done_bb, Term::Ret);

        let dxbc = s.finish();
        let dir = std::env::temp_dir().join(format!("boxon-rq-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let in_dxil = dir.join("rq.dxil");
        let out_spv = dir.join("rq.spv");
        std::fs::write(&in_dxil, &dxbc).unwrap();

        let out = std::process::Command::new(&probe)
            .arg(&in_dxil)
            .arg(&out_spv)
            .output()
            .expect("run dxil-probe");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "dxil-probe failed: stdout={stdout} stderr={stderr}");
        assert!(stdout.contains("\"status\":\"ok\""), "dxil-probe convert failed: {stdout}");
        assert!(stdout.contains("\"srv:rtas:heap\":1"), "expected RTAS heap binding in {stdout}");

        if let Ok(dis) = std::process::Command::new("spirv-dis").arg("--no-header").arg(&out_spv).output() {
            if dis.status.success() {
                let spv_txt = String::from_utf8_lossy(&dis.stdout);
                assert!(spv_txt.contains("OpRayQueryInitializeKHR"), "missing OpRayQueryInitializeKHR in SPIR-V");
                assert!(spv_txt.contains("OpRayQueryProceedKHR"), "missing OpRayQueryProceedKHR in SPIR-V");
                assert!(spv_txt.contains("Binding 7"), "missing Binding 7 (AS_BINDING) in SPIR-V");
            }
        }
        if let Ok(val) = std::process::Command::new("spirv-val").arg(&out_spv).output() {
            assert!(
                val.status.success(),
                "spirv-val failed: {}",
                String::from_utf8_lossy(&val.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hw_rt_lift_switch_recognizes_disable_values() {
        // Default without BOXON_HW_RT_LIFT set in test env is enabled unless explicitly disabled.
        let prev = crate::env_var_os("BOXON_HW_RT_LIFT");
        if let Some(v) = &prev {
            let s = v.to_string_lossy();
            let disabled = s.is_empty()
                || s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off");
            assert_eq!(hw_rt_lift_enabled(), !disabled);
        } else {
            assert!(hw_rt_lift_enabled());
        }
    }

    #[test]
    #[ignore = "offline validation of lifted BVH shaders in BOXON_BVH_CORPUS_DIR"]
    fn verify_lifted_bvh_corpus() {
        let Ok(dir) = std::env::var("BOXON_BVH_CORPUS_DIR") else {
            return;
        };
        let home = std::env::var("HOME").unwrap_or_default();
        let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
        assert!(probe.is_file(), "dxil-probe missing at {}", probe.display());

        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"))
            .collect();
        entries.sort_by_key(|p| std::fs::metadata(p).map_or(u64::MAX, |m| m.len()));

        let tmp = std::env::temp_dir().join(format!("boxon-rq-corpus-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();

        let (mut bvh_shaders, mut lifted_shaders, mut lifted_loops_total) = (0usize, 0usize, 0usize);
        let (mut probe_ok, mut spirv_val_ok) = (0usize, 0usize);
        for (idx, path) in entries.iter().enumerate() {
            let Ok(bytes) = std::fs::read(path) else { continue };
            let Ok(c) = crate::Container::parse(&bytes) else { continue };
            let Some(dxil) = c.part(crate::FourCC::DXIL).or_else(|| c.part(crate::FourCC::ACCC)) else { continue };
            let Ok(nps) = crate::native_programs(dxil.data) else { continue };
            let Some(native) = nps.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
            let Ok(p) = crate::spill::build(&native) else { continue };
            let Ok(res) = crate::resource::track(&p, &native.layout, native.stage, None) else { continue };
            if res.bvh.is_empty() {
                continue;
            }
            bvh_shaders += 1;
            let st = crate::structure::structure(&p).expect("structure");
            let lifted = find_liftable_bvh_loops(&p, &native, &res, &st);
            let lifted_cnt = lifted.len();
            if lifted_cnt > 0 {
                lifted_shaders += 1;
                lifted_loops_total += lifted_cnt;
            }

            let host = crate::emit::translate(&bytes).unwrap_or_else(|e| {
                panic!("translate failed on bvh shader #{idx} (lifted={lifted_cnt}): {e:?}")
            });
            let in_dxil = tmp.join(format!("s{idx}.dxil"));
            let out_spv = tmp.join(format!("s{idx}.spv"));
            std::fs::write(&in_dxil, &host.dxil).unwrap();

            let dwords = host
                .user_data
                .iter()
                .map(|u| u.index + 1)
                .max()
                .unwrap_or(0)
                .div_ceil(4)
                * 4;
            let mut roots = Vec::new();
            for &s in &host.root_cbvs {
                roots.push(format!("c:{s}"));
            }
            for &s in &host.root_srvs {
                roots.push(format!("s:{s}"));
            }
            for &s in &host.root_uavs {
                roots.push(format!("u:{s}"));
            }
            let mut cmd = std::process::Command::new(&probe);
            cmd.arg(&in_dxil)
                .arg(&out_spv)
                .arg("--push-base")
                .arg("0")
                .arg("--user-dwords")
                .arg(dwords.to_string());
            if !roots.is_empty() {
                cmd.arg("--root").arg(roots.join(","));
            }
            let out = cmd.output().expect("run dxil-probe");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && stdout.contains("\"status\":\"ok\""),
                "dxil-probe failed on bvh shader #{idx} (lifted={lifted_cnt}): stdout={stdout} stderr={stderr}"
            );
            probe_ok += 1;

            if lifted_cnt > 0 {
                assert!(
                    stdout.contains("\"srv:rtas:heap\":"),
                    "missing RTAS heap binding on lifted shader #{idx}: {stdout}"
                );
                if let Ok(dis) = std::process::Command::new("spirv-dis")
                    .arg("--no-header")
                    .arg(&out_spv)
                    .output()
                {
                    if dis.status.success() {
                        let spv_txt = String::from_utf8_lossy(&dis.stdout);
                        assert!(
                            spv_txt.contains("OpRayQueryInitializeKHR"),
                            "missing OpRayQueryInitializeKHR on lifted shader #{idx}"
                        );
                        assert!(
                            spv_txt.contains("Binding 7"),
                            "missing Binding 7 (AS_BINDING) on lifted shader #{idx}"
                        );
                    }
                }
            }
            if let Ok(val) = std::process::Command::new("spirv-val").arg(&out_spv).output() {
                if val.status.success() {
                    spirv_val_ok += 1;
                } else {
                    let v_err = String::from_utf8_lossy(&val.stderr);
                    panic!("spirv-val failed on bvh shader #{idx} (lifted={lifted_cnt}): {v_err}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&tmp);
        eprintln!(
            "verify_lifted_bvh_corpus: bvh_shaders={bvh_shaders} lifted_shaders={lifted_shaders} lifted_loops={lifted_loops_total} probe_ok={probe_ok} spirv_val_ok={spirv_val_ok}"
        );
        assert!(bvh_shaders > 0);
        assert!(lifted_shaders > 0 && lifted_loops_total > 0);
        assert_eq!(probe_ok, bvh_shaders);
        assert_eq!(spirv_val_ok, bvh_shaders);
    }

    #[test]
    #[ignore = "diagnostic histogram over BOXON_BVH_CORPUS_DIR"]
    fn bvh_corpus_rejection_histogram() {
        let Ok(dir) = std::env::var("BOXON_BVH_CORPUS_DIR") else {
            return;
        };
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin"))
            .collect();
        entries.sort();

        let (mut total_bins, mut bvh_shaders, mut lifted_shaders, mut lifted_loops) =
            (0usize, 0usize, 0usize, 0usize);
        let mut stage_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut impure_ops: BTreeMap<String, usize> = BTreeMap::new();
        let mut unclassified_patterns: BTreeMap<String, usize> = BTreeMap::new();
        let mut non_cs_bvh = 0usize;

        for path in &entries {
            total_bins += 1;
            let Ok(bytes) = std::fs::read(path) else { continue };
            let Ok(c) = crate::Container::parse(&bytes) else { continue };
            let Some(dxil) = c.part(crate::FourCC::DXIL).or_else(|| c.part(crate::FourCC::ACCC)) else { continue };
            let Ok(nps) = crate::native_programs(dxil.data) else { continue };
            let Some(native) = nps.into_iter().find(|p| p.stage == HwStage::Cs) else {
                non_cs_bvh += 1;
                continue;
            };
            let Ok(p) = crate::spill::build(&native) else { continue };
            let Ok(res) = crate::resource::track(&p, &native.layout, native.stage, None) else { continue };
            if res.bvh.is_empty() {
                continue;
            }
            bvh_shaders += 1;
            let st = crate::structure::structure(&p).expect("structure");
            let lifted_actual = find_liftable_bvh_loops(&p, &native, &res, &st);
            if !lifted_actual.is_empty() {
                lifted_shaders += 1;
                lifted_loops += lifted_actual.len();
            }

            let nb = p.blocks.len();
            let (reach, dom) = reach_and_dom(&p);
            let mut loops_by_hdr: BTreeMap<usize, HashSet<usize>> = BTreeMap::new();
            for l in 0..nb {
                if !reach[l] {
                    continue;
                }
                for h in p.blocks[l].exit.successors() {
                    if h < nb && reach[h] && dom_contains(&dom, h, l) {
                        let body = loops_by_hdr.entry(h).or_default();
                        body.insert(h);
                        if body.insert(l) {
                            let mut wl = vec![l];
                            while let Some(cur) = wl.pop() {
                                for &pr in &p.blocks[cur].preds {
                                    if reach[pr] && body.insert(pr) {
                                        wl.push(pr);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut bvh_loops: Vec<(usize, HashSet<usize>)> = loops_by_hdr
                .into_iter()
                .filter(|(_, body)| res.bvh.iter().any(|(s, _)| body.contains(&s.0)))
                .collect();
            let all_bodies: Vec<HashSet<usize>> = bvh_loops.iter().map(|(_, b)| b.clone()).collect();
            bvh_loops.retain(|(h, body)| !all_bodies.iter().any(|ob| ob.len() > body.len() && ob.contains(h)));

            let mut def_block: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
            for (b, blk) in p.blocks.iter().enumerate() {
                for phi in &blk.phis {
                    def_block.insert(phi.value, (b, None));
                }
                for (ii, inst) in blk.insts.iter().enumerate() {
                    for &(_, w) in &inst.writes {
                        def_block.insert(w, (b, Some(ii)));
                    }
                }
            }
            let scalar_map: HashMap<Site, Address> = res.scalar.iter().copied().collect();

            if bvh_loops.is_empty() {
                *stage_counts.entry("no_outer_bvh_loop").or_default() += 1;
                continue;
            }

            for (header, body) in bvh_loops {
                let mut reason: Option<&'static str> = None;
                let mut first_impure: Option<&'static str> = None;
                for &b in &body {
                    for inst in &p.blocks[b].insts {
                        let n = inst.name();
                        if n.starts_with("image_") && !n.starts_with("image_bvh") {
                            reason = Some("impure_image");
                            first_impure = Some(n);
                            break;
                        } else if n.starts_with("buffer_") {
                            reason = Some("impure_buffer");
                            first_impure = Some(n);
                            break;
                        } else if n.starts_with("global_store") || n.starts_with("flat_store") {
                            reason = Some("impure_store");
                            first_impure = Some(n);
                            break;
                        }
                    }
                    if reason.is_some() {
                        break;
                    }
                }
                if let Some(r) = reason {
                    *stage_counts.entry(r).or_default() += 1;
                    if let Some(op) = first_impure {
                        *impure_ops.entry(op.to_string()).or_default() += 1;
                    }
                    continue;
                }

                let entries_in: Vec<usize> = p.blocks[header]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&pr| reach[pr] && !body.contains(&pr))
                    .collect();
                if entries_in.len() != 1 {
                    *stage_counts.entry("multi_entry").or_default() += 1;
                    continue;
                }
                let preheader = entries_in[0];
                let Some((exit_pred, _next_ir, _rep_check, skipped_trampolines)) =
                    find_loop_exit(&p, &reach, &body)
                else {
                    *stage_counts.entry("no_loop_exit").or_default() += 1;
                    continue;
                };
                let Some(&(outer_site, _)) = res
                    .bvh
                    .iter()
                    .filter(|(s, _)| body.contains(&s.0))
                    .min_by_key(|(s, _)| (s.0 != header, s.0, s.1))
                else {
                    *stage_counts.entry("no_outer_site").or_default() += 1;
                    continue;
                };
                if find_tlas_load_site(&p, &native, &scalar_map, &def_block, &dom, header, &body, outer_site).is_none() {
                    *stage_counts.entry("no_tlas_site").or_default() += 1;
                    continue;
                }
                let outer_inst = &p.blocks[outer_site.0].insts[outer_site.1];
                let skip = if outer_inst.name() == "image_bvh64_intersect_ray" { 2 } else { 1 };
                let mut ray_v = Vec::with_capacity(7);
                for &(_, v) in outer_inst.reads.iter().skip(skip).take(7) {
                    let Some(ext_v) = trace_preloop_ray_value(&p, &def_block, &reach, header, preheader, &body, v) else {
                        ray_v.clear();
                        break;
                    };
                    ray_v.push(ext_v);
                }
                if ray_v.len() != 7 {
                    *stage_counts.entry("no_preloop_ray").or_default() += 1;
                    continue;
                }
                if lifted_actual.contains_key(&header) {
                    *stage_counts.entry("lifted").or_default() += 1;
                    continue;
                }

                // Recompute live-outs for single-loop diagnosis (approximate without multi-loop fixed point).
                let mut all_skipped = skipped_trampolines;
                for &b in &body {
                    if b != header {
                        all_skipped.insert(b);
                    }
                }
                let all_headers = HashSet::from([header]);
                if uses_body_in_masks(&p, &st, &def_block, &reach, &all_skipped, &all_headers, &body) {
                    *stage_counts.entry("uses_body_in_masks").or_default() += 1;
                    continue;
                }
                let t_max = ray_v[0];
                let mut def_in_body = HashSet::new();
                for &b in &body {
                    for phi in &p.blocks[b].phis { def_in_body.insert(phi.value); }
                    for inst in &p.blocks[b].insts {
                        for &(_, w) in &inst.writes { def_in_body.insert(w); }
                    }
                }
                let mut passthrough = HashSet::new();
                let mut fwd_ext = HashMap::new();
                for phi in &p.blocks[header].phis {
                    let ext_vs: Vec<Value> = p.blocks[header].preds.iter().zip(&phi.args)
                        .filter_map(|(&pr, &v)| (reach[pr] && !body.contains(&pr)).then_some(v)).collect();
                    if ext_vs.len() == 1 { fwd_ext.insert(phi.value, ext_vs[0]); }
                }
                let mut val_alias = fwd_ext.clone();
                loop {
                    let mut ch = false;
                    for &b in &body {
                        if b == header {
                            for phi in &p.blocks[b].phis {
                                let Some(&ext_v) = fwd_ext.get(&phi.value) else { continue };
                                let all_same = p.blocks[b].preds.iter().zip(&phi.args).all(|(&pr, &av)| {
                                    !reach[pr] || !body.contains(&pr) || av == ext_v
                                        || val_alias.get(&av) == Some(&phi.value) || val_alias.get(&av) == Some(&ext_v)
                                });
                                if all_same && passthrough.insert(phi.value) { ch = true; }
                            }
                            continue;
                        }
                        for phi in &p.blocks[b].phis {
                            let mut targets = phi.args.iter().filter_map(|av| val_alias.get(av).copied().or_else(|| (!def_in_body.contains(av)).then_some(*av)));
                            if let Some(first) = targets.next() && !phi.args.is_empty()
                                && targets.clone().count() + 1 == phi.args.len()
                                && targets.all(|t| t == first)
                                && val_alias.insert(phi.value, first).is_none()
                            { ch = true; }
                        }
                    }
                    if !ch { break; }
                }
                let non_skipped_post: Vec<usize> = (0..nb)
                    .filter(|&b| reach[b] && !all_skipped.contains(&b) && !all_headers.contains(&b))
                    .collect();
                let mut ext_phi_roots: HashMap<Value, BTreeSet<Value>> = HashMap::new();
                for _ in 0..8 {
                    let mut grow = false;
                    for &b in &non_skipped_post {
                        if body.contains(&b) { continue; }
                        for phi in &p.blocks[b].phis {
                            if is_exec_reg(phi.reg) { continue; }
                            let mut set = ext_phi_roots.get(&phi.value).cloned().unwrap_or_default();
                            for (&pr, &av) in p.blocks[b].preds.iter().zip(&phi.args) {
                                if !reach[pr] || all_skipped.contains(&pr) && pr != exit_pred { continue; }
                                if def_in_body.contains(&av) { if set.insert(av) { grow = true; } }
                                else if let Some(s) = ext_phi_roots.get(&av) {
                                    let before = set.len();
                                    set.extend(s.iter().copied());
                                    if set.len() != before { grow = true; }
                                }
                            }
                            if !set.is_empty() { ext_phi_roots.insert(phi.value, set); }
                        }
                    }
                    if !grow { break; }
                }
                let mut real_uses: BTreeMap<Value, Vec<(usize, usize)>> = BTreeMap::new();
                for &b in &non_skipped_post {
                    if body.contains(&b) { continue; }
                    for (ii, inst) in p.blocks[b].insts.iter().enumerate() {
                        for &(r, v) in &inst.reads {
                            if is_exec_reg(r) || !is_real_read(inst, r) { continue; }
                            if def_in_body.contains(&v) {
                                real_uses.entry(v).or_default().push((b, ii));
                            } else if let Some(roots) = ext_phi_roots.get(&v) {
                                for &rv in roots { real_uses.entry(rv).or_default().push((b, ii)); }
                            }
                        }
                    }
                }
                let mut saw_unclassified = false;
                for (&rv, users) in &real_uses {
                    if classify_live_out(&p, &def_block, &body, &passthrough, &val_alias, t_max, rv, users).is_none() {
                        saw_unclassified = true;
                        let mut uops: BTreeSet<&str> = BTreeSet::new();
                        for &(ub, ui) in users {
                            uops.insert(p.blocks[ub].insts[ui].name());
                        }
                        let (sops, _) = trace_body_slice_ops(&p, &def_block, &body, rv);
                        let mut sops_set: BTreeSet<&str> = BTreeSet::new();
                        for op in sops { sops_set.insert(op); }
                        let key = format!(
                            "users=[{}] slice=[{}]",
                            uops.into_iter().collect::<Vec<_>>().join(","),
                            sops_set.into_iter().take(6).collect::<Vec<_>>().join(",")
                        );
                        *unclassified_patterns.entry(key).or_default() += 1;
                    }
                }
                if saw_unclassified {
                    *stage_counts.entry("unclassified_live_out").or_default() += 1;
                } else {
                    *stage_counts.entry("rejected_inter_loop").or_default() += 1;
                }
            }
        }

        eprintln!("=== BVH Corpus Rejection Histogram ===");
        eprintln!("bins={total_bins} non_cs={non_cs_bvh} bvh_shaders={bvh_shaders} lifted_shaders={lifted_shaders} lifted_loops={lifted_loops}");
        for (k, v) in &stage_counts {
            eprintln!("  stage {k}: {v}");
        }
        eprintln!("Impure ops:");
        for (k, v) in &impure_ops {
            eprintln!("  {k}: {v}");
        }
        let mut pat_vec: Vec<_> = unclassified_patterns.into_iter().collect();
        pat_vec.sort_by(|a, b| b.1.cmp(&a.1));
        eprintln!("Top unclassified live-out patterns:");
        for (k, v) in pat_vec.into_iter().take(20) {
            eprintln!("  {v}x {k}");
        }
    }
}


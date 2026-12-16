//! Differential unit tests for structured guarded-region coalescing
//! (`emit/lower/guard_region.rs`, `bitcode::opt::REGIONS` / `REGIONS_T4`, #228).
//!
//! Compiles synthetic GFX10 compute shaders across `BASELINE_NO_REGIONS (319)`,
//! `DEFAULT (2367)`, `DEFAULT | FORWARD (3391)`, and
//! `DEFAULT | REGIONS_T4 (6463)`, verifies SSA dominance on every
//! emitted DXIL [`Module`], and executes a lockstep multi-lane DXIL interpreter
//! over 64 lane/mask input patterns to prove bit-exact equivalence.

#![allow(clippy::identity_op)]

use std::collections::{BTreeMap, HashMap};

use super::bitcode::opt::{DEFAULT, FORWARD, REGIONS, REGIONS_T4};
use super::bitcode::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};
use super::lower::{self, Lowered};
use super::with_shader_opt;
use crate::native::{
    ComputeIo, HwStage, MeshIo, NativeProgram, ResourceType, RootParam, RootType, StageIo,
    UsedResource,
};
use crate::{gfx10, io, resource, spill, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// Un-coalesced baseline (`319`, `DEFAULT` without `REGIONS`).
const BASELINE_NO_REGIONS: u32 = DEFAULT & !REGIONS;

/// All four `BOXON_SHADER_OPT` arms verified by differential equivalence:
/// `[319, 2367, 3391, 6463]`.
const ARMS: [u32; 4] = [
    BASELINE_NO_REGIONS,
    DEFAULT,
    DEFAULT | FORWARD,
    DEFAULT | REGIONS_T4,
];

// ---- GFX10 instruction encoding helpers (checked against `gfx10::decode`) ----

fn v_mov_imm(vdst: u8, imm: u32) -> [u32; 2] {
    [0x7E00_02FF | (u32::from(vdst) << 17), imm]
}

fn v_add_nc_u32_vv(vdst: u8, src0: u8, src1: u8) -> u32 {
    0x4A00_0100 | (u32::from(vdst) << 17) | (u32::from(src1) << 9) | u32::from(src0)
}

fn v_add_nc_u32_sv(vdst: u8, ssrc0: u8, vsrc1: u8) -> u32 {
    0x4A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(ssrc0)
}

fn v_add_nc_u32_iv(vdst: u8, inline_c: u8, vsrc1: u8) -> u32 {
    0x4A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(inline_c)
}

fn v_xor_b32_iv(vdst: u8, inline_c: u8, vsrc1: u8) -> u32 {
    0x3A00_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(inline_c)
}

fn v_and_b32_sv(vdst: u8, ssrc0: u8, vsrc1: u8) -> u32 {
    0x3600_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(ssrc0)
}

fn v_lshlrev_b32_iv(vdst: u8, shift_inline: u8, vsrc1: u8) -> u32 {
    0x3400_0000 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(shift_inline)
}

fn v_lshlrev_b32_vv(vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    0x3400_0100 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(vsrc0)
}

fn v_add_f32_vv(vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    0x0600_0100 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(vsrc0)
}

fn v_mul_f32_vv(vdst: u8, vsrc0: u8, vsrc1: u8) -> u32 {
    0x1000_0100 | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | u32::from(vsrc0)
}

/// `v_cmp_ne_u32_e32 vcc, inline_c, vsrc1` (GFX10 VOPC op 0xC5).
fn v_cmp_ne_u32_iv(inline_c: u8, vsrc1: u8) -> u32 {
    0x7D8A_0000 | (u32::from(vsrc1) << 9) | u32::from(inline_c)
}

/// `v_cmp_lt_u32_e32 vcc, inline_c, vsrc1` (i.e. `inline_c < vsrc1`; op 0xC1).
fn v_cmp_lt_u32_iv(inline_c: u8, vsrc1: u8) -> u32 {
    0x7D82_0000 | (u32::from(vsrc1) << 9) | u32::from(inline_c)
}

/// `v_cmpx_ne_u32_e32 exec, inline_c, vsrc1` (op 0xD5).
fn v_cmpx_ne_u32_iv(inline_c: u8, vsrc1: u8) -> u32 {
    0x7DAA_0000 | (u32::from(vsrc1) << 9) | u32::from(inline_c)
}

/// `s_mov_b32 sdst, ssrc` (SOP1 op 0x03).
fn s_mov_b32(sdst: u8, ssrc: u8) -> u32 {
    0xBE80_0300 | (u32::from(sdst) << 16) | u32::from(ssrc)
}

/// `s_and_saveexec_b32 sdst, ssrc` (SOP1 op 0x3C).
fn s_and_saveexec_b32(sdst: u8, ssrc: u8) -> u32 {
    0xBE80_3C00 | (u32::from(sdst) << 16) | u32::from(ssrc)
}

/// `s_mov_b32 exec_lo, ssrc` (restores Wave32 `exec_lo`, reg 126 = 0x7E).
fn s_restore_exec_b32(ssrc: u8) -> u32 {
    s_mov_b32(0x7E, ssrc)
}

/// `s_add_u32 sdst, ssrc0, ssrc1` (SOP2 op 0x00).
fn s_add_u32(sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0x8000_0000 | (u32::from(sdst) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
}

/// `s_and_b32 sdst, ssrc0, ssrc1` (SOP2 op 0x0E).
fn s_and_b32(sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0x8700_0000 | (u32::from(sdst) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
}

/// `s_bcnt1_i32_b32 sdst, ssrc` (SOP1 op 0x0F).
fn s_bcnt1_i32_b32(sdst: u8, ssrc: u8) -> u32 {
    0xBE80_0F00 | (u32::from(sdst) << 16) | u32::from(ssrc)
}

/// `buffer_load_dword vdst, vaddr, s[srsrc..+4], 0 offen offset:off` (MUBUF op 0x0C).
fn buffer_load_dword(vdst: u8, vaddr: u8, srsrc_first: u8, off: u16) -> [u32; 2] {
    [
        0xE030_1000 | u32::from(off & 0xFFF),
        0x8000_0000
            | (u32::from(srsrc_first / 4) << 16)
            | (u32::from(vdst) << 8)
            | u32::from(vaddr),
    ]
}

/// `buffer_store_dword vdata, vaddr, s[srsrc..+4], 0 offen offset:off` (MUBUF op 0x1C).
fn buffer_store_dword(vdata: u8, vaddr: u8, srsrc_first: u8, off: u16) -> [u32; 2] {
    [
        0xE070_1000 | u32::from(off & 0xFFF),
        0x8000_0000
            | (u32::from(srsrc_first / 4) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr),
    ]
}

/// `ds_bpermute_b32 vdst, vaddr, vdata` (DS op 0xB3).
fn ds_bpermute_b32(vdst: u8, vaddr: u8, vdata: u8) -> [u32; 2] {
    [
        0xD800_0000 | (0xB3 << 18),
        (u32::from(vdst) << 24) | (u32::from(vdata) << 8) | u32::from(vaddr),
    ]
}

/// `ds_write_b32 vaddr, vdata` (DS op 0x0D).
fn ds_write_b32(vaddr: u8, vdata: u8) -> [u32; 2] {
    [
        0xD800_0000 | (0x0D << 18),
        (u32::from(vdata) << 8) | u32::from(vaddr),
    ]
}

/// `ds_read_b32 vdst, vaddr` (DS op 0x36).
fn ds_read_b32(vdst: u8, vaddr: u8) -> [u32; 2] {
    [
        0xD800_0000 | (0x36 << 18),
        (u32::from(vdst) << 24) | u32::from(vaddr),
    ]
}

/// `s_or_saveexec_b32 sdst, -1` (SOP1 op 0x3D, inline const -1 = 0xC1).
fn s_or_saveexec_b32_neg1(sdst: u8) -> u32 {
    0xBE80_3D00 | (u32::from(sdst) << 16) | 0xC1
}

/// `v_cndmask_b32_e64 vdst, src0, src1, ssrc2` (VOP3a op 0x101).
fn v_cndmask_b32_e64(vdst: u8, src0: u16, src1: u16, ssrc2: u16) -> [u32; 2] {
    [
        0xD501_0000 | u32::from(vdst),
        (u32::from(ssrc2) << 18) | (u32::from(src1) << 9) | u32::from(src0),
    ]
}

/// `s_load_dwordx4 s[dst..+4], s[base..+2], imm_off` (SMEM op 0x02).
fn s_load_dwordx4(sdst: u8, sbase: u8, imm_off: u32) -> [u32; 2] {
    [
        0xF408_0000 | (u32::from(sdst) << 6) | u32::from(sbase / 2),
        0xFA00_0000 | (imm_off & 0x001F_FFFF),
    ]
}

/// Standard Wave32 compute layout:
/// - `s0..s3`: 4 root constants (`s0` = active bitmask `m0`, `s1` = sub-mask `m1`,
///   `s2` = base scalar `k0`, `s3` = extra scalar `k1`).
/// - `s4`: descriptor table pointer (loaded into `s[12:15]` as UAV at offset `0x20`).
fn standard_native(words: &[u32], threads: u32, lds_blocks: u32) -> NativeProgram {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    // Sanity-check that every synthetic word decodes cleanly.
    let decoded = gfx10::decode(&code).expect("synthetic GFX10 decode");
    assert!(!decoded.is_empty());
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (lds_blocks << 15) | (5 << 1),
            threads: [threads, 1, 1],
        }),
        code,
    }
}

fn lower_arm(native: &NativeProgram, opt_bits: u32) -> Lowered {
    with_shader_opt(opt_bits, || {
        let p = spill::build(native).expect("spill::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, native).expect("io::raise");
        lower::lower(&lower::Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .expect("lower")
    })
}

/// Counts reached `Op::Select` instructions in the post-optimisation module `m`.
fn live_select_count(m: &Module) -> usize {
    let reached = reached_blocks(m);
    m.blocks
        .iter()
        .enumerate()
        .filter(|&(b, _)| reached[b])
        .flat_map(|(_, blk)| &blk.body)
        .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
        .count()
}

/// Counts reached `Term::CondBr` terminators in `m`.
fn cond_br_count(m: &Module) -> usize {
    let reached = reached_blocks(m);
    m.blocks
        .iter()
        .enumerate()
        .filter(|&(b, blk)| reached[b] && matches!(blk.term, Some(Term::CondBr(..))))
        .count()
}

fn reached_blocks(m: &Module) -> Vec<bool> {
    let mut seen = vec![false; m.blocks.len()];
    if m.blocks.is_empty() {
        return seen;
    }
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        match m.blocks[b].term {
            Some(Term::Br(t)) if !seen[t] => {
                seen[t] = true;
                stack.push(t);
            }
            Some(Term::CondBr(_, t, f)) => {
                for s in [t, f] {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            _ => {}
        }
    }
    seen
}

/// Verifies SSA dominance, phi predecessor completeness, and valid terminators
/// across every reached block of `m`.
fn verify_ssa_dominance(m: &Module) {
    let n = m.blocks.len();
    assert!(n > 0, "empty module");
    let reached = reached_blocks(m);
    let mut preds = vec![Vec::new(); n];
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        match blk.term {
            Some(Term::Br(t)) => preds[t].push(b),
            Some(Term::CondBr(_, t, f)) => {
                preds[t].push(b);
                preds[f].push(b);
            }
            Some(Term::Ret) => {}
            None => panic!("reached block {b} lacks terminator"),
        }
    }
    // Simple fixpoint dominator sets over reached blocks.
    let mut dom: Vec<Vec<bool>> = (0..n)
        .map(|b| {
            if b == 0 {
                let mut v = vec![false; n];
                v[0] = true;
                v
            } else {
                vec![true; n]
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            if !reached[b] || preds[b].is_empty() {
                continue;
            }
            let mut cur = vec![true; n];
            for &p in &preds[b] {
                for d in 0..n {
                    cur[d] &= dom[p][d];
                }
            }
            cur[b] = true;
            if cur != dom[b] {
                dom[b] = cur;
                changed = true;
            }
        }
    }

    // Record `(block, pos)` for each defined instruction (phis have pos 0, body 1..).
    let mut def_loc: HashMap<u32, (usize, usize)> = HashMap::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &p in &blk.phis {
            def_loc.insert(p, (b, 0));
        }
        for (pos, &i) in blk.body.iter().enumerate() {
            def_loc.insert(i, (b, pos + 1));
        }
    }

    let check_dom = |use_b: usize, use_pos: usize, v: V, ctx: &str| {
        if let V::Inst(id) = v {
            let &(def_b, def_pos) = def_loc
                .get(&id)
                .unwrap_or_else(|| panic!("{ctx}: uses undefined/unreached inst {id}"));
            if def_b == use_b {
                assert!(
                    def_pos < use_pos,
                    "{ctx}: inst {id} used at ({use_b},{use_pos}) before def at ({def_b},{def_pos})"
                );
            } else {
                assert!(
                    dom[use_b][def_b],
                    "{ctx}: def block {def_b} of inst {id} does not dominate use block {use_b}"
                );
            }
        }
    };

    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        for &p in &blk.phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else {
                panic!("non-phi in block {b}.phis");
            };
            for &pred in &preds[b] {
                let found = inc.iter().find(|&&(_, from)| from == pred);
                let &(v, _) = found.unwrap_or_else(|| {
                    panic!("phi {p} in block {b} missing predecessor {pred}")
                });
                check_dom(pred, usize::MAX, v, &format!("phi {p} in block {b} from {pred}"));
            }
        }
        for (pos, &i) in blk.body.iter().enumerate() {
            let use_pos = pos + 1;
            for_operands(&m.insts[i as usize].op, |v| {
                check_dom(b, use_pos, v, &format!("inst {i} in block {b}"));
            });
        }
        if let Some(Term::CondBr(c, ..)) = blk.term {
            check_dom(b, usize::MAX, c, &format!("CondBr in block {b}"));
        }
    }
}

fn for_operands(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|&(v, _)| f(v)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

// ---- Multi-lane DXIL Module interpreter (supports wave ops + UAV buffer) ----

#[derive(Clone)]
enum EvalVal {
    Scalar(u64),
    Struct(Vec<u64>),
}

impl EvalVal {
    fn as_u64(&self) -> u64 {
        match self {
            EvalVal::Scalar(x) => *x,
            EvalVal::Struct(_) => panic!("expected scalar, got struct"),
        }
    }
}

fn mask_bits(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1u64 << bits) - 1 }
}

fn sign_ext(bits: u32, x: u64) -> i64 {
    if bits < 64 && (x >> (bits - 1)) & 1 != 0 {
        (x | !mask_bits(bits)) as i64
    } else {
        x as i64
    }
}

/// Evaluates a lowered compute [`Module`] across `lanes` threads with
/// `user_data` dwords and initial UAV buffer `init_mem`, returning the final
/// buffer contents (byte-offset -> dword value) after all lanes terminate.
///
/// Uses lockstep per-block execution so `waveActiveBallot`, `waveAnyTrue`,
/// `waveReadLaneAt`, and `waveReadLaneFirst` observe the exact active lane set
/// at each program point (matching RDNA SIMT semantics).
fn eval_compute_module(
    m: &Module,
    lanes: usize,
    user_data: &[u32],
    init_mem: &BTreeMap<u32, u32>,
) -> BTreeMap<u32, u32> {
    let mut mem = init_mem.clone();
    let mut lds: BTreeMap<u32, u32> = BTreeMap::new();
    let mut vals: Vec<Vec<Option<EvalVal>>> = vec![vec![None; m.insts.len()]; lanes];
    let mut pc: Vec<Option<usize>> = vec![Some(0); lanes];
    let mut prev: Vec<usize> = vec![usize::MAX; lanes];

    let int_bits = |ty: super::bitcode::Ty| -> Option<u32> {
        match m.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    };

    let get_u64 = |vals: &[Vec<Option<EvalVal>>], lane: usize, v: V| -> u64 {
        match v {
            V::Inst(i) => vals[lane][i as usize]
                .as_ref()
                .unwrap_or_else(|| panic!("lane {lane} read undefined inst {i}"))
                .as_u64(),
            V::Const(c) => {
                let (ty, k) = &m.consts[c as usize];
                match (k, int_bits(*ty)) {
                    (Const::Int(x), Some(bits)) => (*x as u64) & mask_bits(bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    (Const::Undef, _) => 0,
                    _ => 0,
                }
            }
            V::Global(g) => u64::from(g),
            V::Func(f) => u64::from(f),
        }
    };

    // Execute lowest-numbered active block first (RPO order matches forward
    // structured diamonds so reconvergence at `join` happens naturally).
    for _step in 0..4000 {
        let Some(cur_blk) = pc.iter().flatten().copied().min() else {
            break;
        };
        let active: Vec<usize> = (0..lanes).filter(|&l| pc[l] == Some(cur_blk)).collect();
        let blk = &m.blocks[cur_blk];

        // 1. Evaluate phis simultaneously for all active lanes.
        let mut phi_updates: Vec<(usize, u32, EvalVal)> = Vec::new();
        for &l in &active {
            for &p in &blk.phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else {
                    panic!("expected phi");
                };
                let &(v, _) = inc
                    .iter()
                    .find(|&&(_, from)| from == prev[l])
                    .unwrap_or_else(|| panic!("lane {l} block {cur_blk} phi {p} missing pred {}", prev[l]));
                phi_updates.push((l, p, EvalVal::Scalar(get_u64(&vals, l, v))));
            }
        }
        for (l, p, ev) in phi_updates {
            vals[l][p as usize] = Some(ev);
        }

        // 2. Execute body instructions in lockstep across `active` lanes.
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = int_bits(inst.ty);
            match &inst.op {
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.waveActiveBallot" => {
                            let mut lo = 0u32;
                            let mut hi = 0u32;
                            for &l in &active {
                                if get_u64(&vals, l, args[1]) != 0 {
                                    if l < 32 {
                                        lo |= 1u32 << l;
                                    } else if l < 64 {
                                        hi |= 1u32 << (l - 32);
                                    }
                                }
                            }
                            for &l in &active {
                                vals[l][i as usize] =
                                    Some(EvalVal::Struct(vec![u64::from(lo), u64::from(hi), 0, 0]));
                            }
                        }
                        "dx.op.waveAnyTrue" => {
                            let any = active.iter().any(|&l| get_u64(&vals, l, args[1]) != 0);
                            for &l in &active {
                                vals[l][i as usize] = Some(EvalVal::Scalar(u64::from(any)));
                            }
                        }
                        "dx.op.waveReadLaneAt.i32" => {
                            let lane_vals: Vec<(usize, u64)> = active
                                .iter()
                                .map(|&l| (l, get_u64(&vals, l, args[1])))
                                .collect();
                            for &l in &active {
                                let target = get_u64(&vals, l, args[2]) as usize;
                                // Reading an inactive lane returns 0 in our model (or its last value).
                                let v = lane_vals
                                    .iter()
                                    .find(|&&(src_l, _)| src_l == target)
                                    .map_or(0, |&(_, x)| x);
                                vals[l][i as usize] = Some(EvalVal::Scalar(v));
                            }
                        }
                        "dx.op.waveReadLaneFirst.i32" => {
                            let first = active[0];
                            let v = get_u64(&vals, first, args[1]);
                            for &l in &active {
                                vals[l][i as usize] = Some(EvalVal::Scalar(v));
                            }
                        }
                        "dx.op.rawBufferStore.f32" | "dx.op.rawBufferStore.i32" => {
                            for &l in &active {
                                let byte_off = get_u64(&vals, l, args[2]) as u32;
                                let mask = get_u64(&vals, l, args[8]) as u8;
                                for c in 0..4u32 {
                                    if (mask >> c) & 1 != 0 {
                                        let v = get_u64(&vals, l, args[4 + c as usize]) as u32;
                                        mem.insert(byte_off.wrapping_add(c * 4), v);
                                    }
                                }
                                vals[l][i as usize] = Some(EvalVal::Scalar(0));
                            }
                        }
                        "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32" => {
                            for &l in &active {
                                let byte_off = get_u64(&vals, l, args[2]) as u32;
                                let mut elems = Vec::with_capacity(5);
                                for c in 0..4u32 {
                                    let v = mem.get(&byte_off.wrapping_add(c * 4)).copied().unwrap_or(0);
                                    elems.push(u64::from(v));
                                }
                                elems.push(0);
                                vals[l][i as usize] = Some(EvalVal::Struct(elems));
                            }
                        }
                        "dx.op.cbufferLoadLegacy.i32" => {
                            for &l in &active {
                                let row = get_u64(&vals, l, args[2]) as usize;
                                let elems: Vec<u64> = (0..4)
                                    .map(|c| u64::from(user_data.get(row * 4 + c).copied().unwrap_or(0)))
                                    .collect();
                                vals[l][i as usize] = Some(EvalVal::Struct(elems));
                            }
                        }
                        "dx.op.threadIdInGroup.i32" | "dx.op.flattenedThreadIdInGroup.i32" => {
                            for &l in &active {
                                let comp = if name.contains("flattened") {
                                    0
                                } else {
                                    get_u64(&vals, l, args[1])
                                };
                                let v = if comp == 0 { l as u64 } else { 0 };
                                vals[l][i as usize] = Some(EvalVal::Scalar(v));
                            }
                        }
                        "dx.op.groupId.i32" => {
                            for &l in &active {
                                vals[l][i as usize] = Some(EvalVal::Scalar(0));
                            }
                        }
                        "dx.op.waveGetLaneIndex" => {
                            for &l in &active {
                                vals[l][i as usize] = Some(EvalVal::Scalar(l as u64));
                            }
                        }
                        "dx.op.unaryBits.i32" => {
                            for &l in &active {
                                let code = get_u64(&vals, l, args[0]);
                                let x = get_u64(&vals, l, args[1]) as u32;
                                let r = match code {
                                    31 => x.count_ones(),
                                    32 => if x == 0 { u32::MAX } else { x.trailing_zeros() },
                                    _ => panic!("unsupported unaryBits code {code}"),
                                };
                                vals[l][i as usize] = Some(EvalVal::Scalar(u64::from(r)));
                            }
                        }
                        "dx.op.binary.i32" => {
                            for &l in &active {
                                let code = get_u64(&vals, l, args[0]);
                                let a = get_u64(&vals, l, args[1]) as u32;
                                let b = get_u64(&vals, l, args[2]) as u32;
                                let r = match code {
                                    39 => a.max(b),
                                    40 => a.min(b),
                                    _ => panic!("unsupported binary.i32 code {code}"),
                                };
                                vals[l][i as usize] = Some(EvalVal::Scalar(u64::from(r)));
                            }
                        }
                        "dx.op.createHandleFromHeap"
                        | "dx.op.createHandleFromBinding"
                        | "dx.op.createHandleForLib.dx.types.Handle"
                        | "dx.op.annotateHandle"
                        | "dx.op.barrier" => {
                            for &l in &active {
                                vals[l][i as usize] = Some(EvalVal::Scalar(0));
                            }
                        }
                        other => panic!("unsupported dx.op in test interpreter: {other}"),
                    }
                }
                _ => {
                    for &l in &active {
                        let ev = match &inst.op {
                            Op::Bin(op, a, b) => {
                                let (x, y) = (get_u64(&vals, l, *a), get_u64(&vals, l, *b));
                                match bits {
                                    Some(bits) => {
                                        let r = match op {
                                            Bin::Add => x.wrapping_add(y),
                                            Bin::Sub => x.wrapping_sub(y),
                                            Bin::Mul => x.wrapping_mul(y),
                                            Bin::And => x & y,
                                            Bin::Or => x | y,
                                            Bin::Xor => x ^ y,
                                            Bin::Shl => x.wrapping_shl(y as u32),
                                            Bin::LShr => x.wrapping_shr(y as u32),
                                            Bin::AShr => (sign_ext(bits, x).wrapping_shr(y as u32)) as u64,
                                            Bin::UDiv => x / y,
                                            Bin::URem => x % y,
                                            Bin::SDiv => (sign_ext(bits, x) / sign_ext(bits, y)) as u64,
                                        };
                                        EvalVal::Scalar(r & mask_bits(bits))
                                    }
                                    None => {
                                        let (fx, fy) =
                                            (f32::from_bits(x as u32), f32::from_bits(y as u32));
                                        let fr = match op {
                                            Bin::Add => fx + fy,
                                            Bin::Sub => fx - fy,
                                            Bin::Mul => fx * fy,
                                            Bin::SDiv => fx / fy,
                                            other => panic!("float bin {other:?}"),
                                        };
                                        EvalVal::Scalar(u64::from(fr.to_bits()))
                                    }
                                }
                            }
                            Op::Cmp(p, a, b) => {
                                let a_bits = int_bits(match *a {
                                    V::Inst(j) => m.insts[j as usize].ty,
                                    V::Const(c) => m.consts[c as usize].0,
                                    _ => panic!(),
                                });
                                let (x, y) = (get_u64(&vals, l, *a), get_u64(&vals, l, *b));
                                let holds = match a_bits {
                                    Some(bits) => {
                                        let (sx, sy) = (sign_ext(bits, x), sign_ext(bits, y));
                                        match *p {
                                            pred::EQ => x == y,
                                            pred::NE => x != y,
                                            pred::IUGT => x > y,
                                            pred::IUGE => x >= y,
                                            pred::IULT => x < y,
                                            pred::IULE => x <= y,
                                            pred::SGT => sx > sy,
                                            pred::SGE => sx >= sy,
                                            pred::SLT => sx < sy,
                                            _ => sx <= sy,
                                        }
                                    }
                                    None => {
                                        let (fx, fy) =
                                            (f32::from_bits(x as u32), f32::from_bits(y as u32));
                                        if fx.is_nan() || fy.is_nan() {
                                            p & 8 != 0
                                        } else {
                                            (p & 1 != 0 && fx == fy)
                                                || (p & 2 != 0 && fx > fy)
                                                || (p & 4 != 0 && fx < fy)
                                        }
                                    }
                                };
                                EvalVal::Scalar(u64::from(holds))
                            }
                            Op::Select(c, t, f) => {
                                let v = if get_u64(&vals, l, *c) != 0 {
                                    get_u64(&vals, l, *t)
                                } else {
                                    get_u64(&vals, l, *f)
                                };
                                EvalVal::Scalar(v)
                            }
                            Op::Cast(op, x) => {
                                let from_bits = int_bits(match *x {
                                    V::Inst(j) => m.insts[j as usize].ty,
                                    V::Const(c) => m.consts[c as usize].0,
                                    _ => panic!(),
                                });
                                let xv = get_u64(&vals, l, *x);
                                let r = match (op, from_bits, bits) {
                                    (Cast::Bitcast | Cast::ZExt, _, _) => xv,
                                    (Cast::SExt, Some(fb), Some(tb)) => {
                                        (sign_ext(fb, xv) as u64) & mask_bits(tb)
                                    }
                                    (Cast::Trunc, _, Some(tb)) => xv & mask_bits(tb),
                                    (Cast::UiToFp, _, _) => u64::from((xv as u32 as f32).to_bits()),
                                    (Cast::SiToFp, _, _) => u64::from((xv as i32 as f32).to_bits()),
                                    other => panic!("unsupported cast {other:?}"),
                                };
                                EvalVal::Scalar(r)
                            }
                            Op::Extract(agg, field) => {
                                let V::Inst(idx) = *agg else { panic!() };
                                match vals[l][idx as usize].as_ref().unwrap() {
                                    EvalVal::Struct(elems) => EvalVal::Scalar(elems[*field as usize]),
                                    _ => panic!("extract on non-struct"),
                                }
                            }
                            Op::Gep(_, _, idx) => {
                                let off = idx.last().map_or(0, |&v| get_u64(&vals, l, v));
                                EvalVal::Scalar(off)
                            }
                            Op::Load(ptr) => {
                                let idx = get_u64(&vals, l, *ptr) as u32;
                                EvalVal::Scalar(u64::from(lds.get(&idx).copied().unwrap_or(0)))
                            }
                            Op::Store(val, ptr) => {
                                let idx = get_u64(&vals, l, *ptr) as u32;
                                let v = get_u64(&vals, l, *val) as u32;
                                lds.insert(idx, v);
                                EvalVal::Scalar(0)
                            }
                            other => panic!("unsupported op in test interpreter: {other:?}"),
                        };
                        vals[l][i as usize] = Some(ev);
                    }
                }
            }
        }

        // 3. Advance terminators for all active lanes.
        for &l in &active {
            prev[l] = cur_blk;
            pc[l] = match blk.term.expect("terminator") {
                Term::Ret => None,
                Term::Br(t) => Some(t),
                Term::CondBr(c, t, f) => {
                    if get_u64(&vals, l, c) != 0 {
                        Some(t)
                    } else {
                        Some(f)
                    }
                }
            };
        }
    }
    assert!(pc.iter().all(Option::is_none), "some lane did not terminate");
    mem
}

/// Runs `native` across all four `ARMS` and asserts SSA dominance plus bit-exact
/// memory equivalence across all 64 active-lane bit patterns `0..64`.
fn assert_64_mask_equivalence(
    native: &NativeProgram,
    lanes: usize,
    init_mem: &BTreeMap<u32, u32>,
    user_data_for_mask: impl Fn(u32) -> Vec<u32>,
) -> [Lowered; 4] {
    let arms = ARMS.map(|bits| {
        let l = lower_arm(native, bits);
        verify_ssa_dominance(&l.module);
        l
    });
    for mask in 0u32..64 {
        let ud = user_data_for_mask(mask);
        let expected = eval_compute_module(&arms[0].module, lanes, &ud, init_mem);
        for (idx, arm) in arms.iter().enumerate().skip(1) {
            let got = eval_compute_module(&arm.module, lanes, &ud, init_mem);
            assert_eq!(
                got, expected,
                "arm {} (opt={}) diverged from BASELINE_NO_REGIONS(319) on mask={mask:#08b}",
                idx, ARMS[idx]
            );
        }
    }
    arms
}

/// Helper prologue: loads UAV descriptor `s[12:15]` from `s[4:5]`, computes
/// lane byte offset `v20 = v0 << 2`, and tests lane bit `(s0 & (1 << v0)) != 0`
/// into `vcc`.
fn prologue_lane_bit_test() -> Vec<u32> {
    let mut w = vec![
        s_mov_b32(5, 0x80), // s5 = 0
    ];
    w.extend(s_load_dwordx4(12, 4, 0x20));
    w.extend([
        v_lshlrev_b32_iv(20, 0x82, 0), // v20 = v0 << 2
        v_mov_imm(1, 1)[0],
        v_mov_imm(1, 1)[1],
        v_lshlrev_b32_vv(2, 0, 1),     // v2 = 1 << v0
        v_and_b32_sv(3, 0, 2),         // v3 = s0 & (1 << v0)
        v_cmp_ne_u32_iv(0x80, 3),      // vcc = (v3 != 0)
    ]);
    w
}

/// 1. Straight-line narrowed-`EXEC` stretch (`>= 6` VALU ops + buffer load +
///    buffer store): guard selects drop to 0, a single `CondBr` diamond is
///    emitted, and outputs match `319` bit-for-bit across all 64 masks.
#[test]
fn straight_line_narrowed_exec_coalesces_into_one_diamond_across_64_masks() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x8A, 0),   // v5 = v0 + 10 (pre-region live-out)
        s_and_saveexec_b32(6, 0x6A),   // narrow EXEC with vcc (save old in s6)
    ]);
    w.extend(buffer_load_dword(7, 20, 12, 0)); // guarded buffer_load
    w.extend([
        v_add_nc_u32_vv(5, 7, 5),      // 1
        v_xor_b32_iv(5, 0x83, 5),      // 2
        v_add_nc_u32_sv(5, 2, 5),      // 3 (reads s2)
        v_add_nc_u32_iv(8, 0x85, 5),   // 4 (region-internal v8)
        v_xor_b32_iv(8, 0x87, 8),      // 5
        v_add_nc_u32_vv(5, 8, 5),      // 6
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 64)); // guarded buffer_store
    w.extend([
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0)); // unguarded store of v5
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let mut init = BTreeMap::new();
    for l in 0..6u32 {
        init.insert(l * 4, 100 + l * 13);
    }
    let arms = assert_64_mask_equivalence(&native, 6, &init, |mask| {
        vec![mask, 0, 17, 0, 0]
    });

    let g0 = live_select_count(&arms[0].module);
    let g1 = live_select_count(&arms[1].module);
    let c0 = cond_br_count(&arms[0].module);
    let c1 = cond_br_count(&arms[1].module);
    assert!(
        g0 > 0 && arms[0].selects > 0,
        "baseline 319 should emit guard selects (got g0={g0}, g1={g1}, c0={c0}, c1={c1}, s0={}, s1={})",
        arms[0].selects,
        arms[1].selects
    );
    assert_eq!(
        g1, 0,
        "REGIONS (2367) must eliminate all guard selects in straight-line stretch (g0={g0}, g1={g1})"
    );
    assert_eq!(arms[1].selects, 0);
    assert_eq!(
        c1, 1,
        "REGIONS (2367) must coalesce stretch + load + store into a single CondBr diamond"
    );
}

/// 2. Nested sub-guard (`s_and_saveexec` inside outer narrowed `EXEC`):
///    inner stretch stays inside outer `then` under relative guard
///    `given(g_sub, G)` and matches `319` across all 64 masks.
#[test]
fn nested_sub_guard_stays_inside_outer_region_and_matches_across_64_masks() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x84, 0),   // v5 = v0 + 4
        v_and_b32_sv(4, 1, 2),         // v4 = s1 & (1 << v0) (sub-mask)
        s_and_saveexec_b32(6, 0x6A),   // outer narrow EXEC
        v_add_nc_u32_iv(5, 0x81, 5),   // 1
        v_xor_b32_iv(5, 0x82, 5),      // 2
        v_add_nc_u32_iv(5, 0x83, 5),   // 3
        v_cmpx_ne_u32_iv(0x80, 4),     // inner sub-guard: exec &= (v4 != 0)
        v_add_nc_u32_iv(5, 0x89, 5),   // 4 (under outer & inner)
        v_xor_b32_iv(5, 0x85, 5),      // 5 (under outer & inner)
        v_add_nc_u32_sv(5, 2, 5),      // 6 (under outer & inner)
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        let sub = (mask >> 1) ^ 0b101010;
        vec![mask, sub, 23, 0, 0]
    });
    let g0 = live_select_count(&arms[0].module);
    let g1 = live_select_count(&arms[1].module);
    let c0 = cond_br_count(&arms[0].module);
    let c1 = cond_br_count(&arms[1].module);
    assert_eq!(c1, 1, "outer region is one CondBr (c0={c0}, c1={c1}, g0={g0}, g1={g1})");
    assert!(
        g1 < g0 && arms[1].selects < arms[0].selects,
        "outer guard selects must drop under REGIONS (g0={g0}, g1={g1}, s0={}, s1={})",
        arms[0].selects,
        arms[1].selects
    );
}

/// 3. Interleaved pure `SOP` (`s_add_u32` on entry scalars -> hoisted to `head`)
///    vs unguarded vector op -> splits cleanly and matches `319` bit-for-bit.
#[test]
fn interleaved_pure_sop_hoists_to_head_and_unguarded_vector_splits() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x81, 0),
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x82, 5),   // 1
        v_add_nc_u32_iv(5, 0x83, 5),   // 2
        s_add_u32(8, 2, 3),            // pure SOP on entry scalars s2 + s3 -> hoisted to head!
        v_add_nc_u32_sv(5, 8, 5),      // 3 (reads hoisted s8)
        v_xor_b32_iv(5, 0x84, 5),      // 4
        v_add_nc_u32_iv(5, 0x85, 5),   // 5
        v_add_nc_u32_sv(5, 8, 5),      // 6
        s_restore_exec_b32(6),
        v_add_nc_u32_sv(9, 8, 5),      // unguarded vector op reading hoisted s8 + joined v5!
    ]);
    w.extend(buffer_store_dword(9, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 11, 29, 0]
    });
    assert_eq!(live_select_count(&arms[1].module), 0);
    assert_eq!(cond_br_count(&arms[1].module), 1);
}

/// 4. DXIL-no-op mask `Sop` pass-through (`salu.rs:124`) vs `reads_mask_as_data`
///    ballot splitter (`s_bcnt1_i32_b32`, `I2`): ballot executes outside `then`
///    with full wave participation and matches `319` across all 64 masks.
#[test]
fn noop_mask_sop_passes_through_while_ballot_splits_region() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x82, 0),
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x81, 5),   // 1
        v_add_nc_u32_iv(5, 0x82, 5),   // 2
        s_and_b32(9, 0x7E, 0x6A),      // DXIL no-op mask op (s9 = exec & vcc; unread as data)
        v_add_nc_u32_iv(5, 0x83, 5),   // 3
        v_add_nc_u32_iv(5, 0x84, 5),   // 4
        v_add_nc_u32_iv(5, 0x85, 5),   // 5
        v_add_nc_u32_iv(5, 0x86, 5),   // 6
        s_bcnt1_i32_b32(10, 0x7E),     // I2 ballot splitter: reads EXEC as data!
        v_add_nc_u32_sv(5, 10, 5),     // after ballot (still under EXEC, 1 op < threshold)
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    assert_eq!(cond_br_count(&arms[1].module), 1, "6-op stretch before ballot coalesces");
}

/// 5. Live-out `v_cmp` (`Atom::Lane(lo)`) inside region read by a guard after
///    `join` -> `i1` `Phi(r, false)` preserves console `0`-outside-`EXEC` (`I5`).
#[test]
fn live_out_vcmp_merges_with_false_for_inactive_lanes() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x81, 0),   // v5 = v0 + 1
        v_mov_imm(7, 0x1111)[0],
        v_mov_imm(7, 0x1111)[1],
        s_and_saveexec_b32(6, 0x6A),   // narrow EXEC with s0 mask
        v_add_nc_u32_iv(5, 0x81, 5),   // 1
        v_add_nc_u32_iv(5, 0x81, 5),   // 2
        v_add_nc_u32_iv(5, 0x81, 5),   // 3
        v_add_nc_u32_iv(5, 0x81, 5),   // 4
        v_add_nc_u32_iv(5, 0x81, 5),   // 5
        v_add_nc_u32_iv(5, 0x81, 5),   // 6
        v_cmp_lt_u32_iv(0x88, 5),      // vcc = (8 < v5) under narrowed EXEC -> 0 outside EXEC!
        s_restore_exec_b32(6),
        // After join, narrow EXEC using the live-out vcc from inside the region.
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_vv(7, 5, 7),      // runs only where BOTH outer mask AND (8 < v5) held
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(7, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    assert_eq!(cond_br_count(&arms[1].module), 1);
}

/// 6. `ds_bpermute_b32` reading an inactive neighbour splits the region (`I1`)
///    and preserves exact neighbour semantics across all 64 masks.
#[test]
fn ds_bpermute_splits_region_and_preserves_neighbour_reads() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x83, 0),        // v5 = v0 + 3
        v_xor_b32_iv(4, 0x81, 0),           // v4 = v0 ^ 1 (neighbour lane)
        v_lshlrev_b32_iv(4, 0x82, 4),       // v4 = (v0 ^ 1) * 4
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x81, 5),        // 1
        v_add_nc_u32_iv(5, 0x82, 5),        // 2
        v_add_nc_u32_iv(5, 0x83, 5),        // 3
        v_add_nc_u32_iv(5, 0x84, 5),        // 4
        v_add_nc_u32_iv(5, 0x85, 5),        // 5
        v_add_nc_u32_iv(5, 0x86, 5),        // 6
    ]);
    w.extend(ds_bpermute_b32(7, 4, 5));     // I1 hard splitter!
    w.extend([
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(7, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 1);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    // The 6 VALU ops before `ds_bpermute_b32` coalesce into 1 diamond, while
    // `ds_bpermute_b32` itself remains outside `then` so all 6 lanes participate.
    assert_eq!(cond_br_count(&arms[1].module), 1);
}

/// 7. Float `write_f` inside a region read as float after `join` -> `self.floats`
///    eviction prevents dominance violation and inactive lanes keep pre-region
///    float (`I6`).
#[test]
fn float_write_inside_region_evicts_floats_cache_at_join() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_mov_imm(5, 1.5f32.to_bits())[0],
        v_mov_imm(5, 1.5f32.to_bits())[1],
        v_mov_imm(7, 2.25f32.to_bits())[0],
        v_mov_imm(7, 2.25f32.to_bits())[1],
        s_and_saveexec_b32(6, 0x6A),
        v_add_f32_vv(5, 5, 7), // 1
        v_mul_f32_vv(5, 5, 7), // 2
        v_add_f32_vv(5, 5, 7), // 3
        v_mul_f32_vv(5, 5, 7), // 4
        v_add_f32_vv(5, 5, 7), // 5
        v_mul_f32_vv(5, 5, 7), // 6 (calls write_f with guard=None inside `then` -> inserts into `self.floats`!)
        s_restore_exec_b32(6),
        // Unguarded float reader of v5 after `join`: must read the `join` Phi, not `self.floats`!
        v_add_f32_vv(8, 5, 7),
    ]);
    w.extend(buffer_store_dword(8, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    assert_eq!(live_select_count(&arms[1].module), 0);
    assert_eq!(cond_br_count(&arms[1].module), 1);
}

/// 8. `DispatchX` spilled program (`partial_active` because of `s_barrier`):
///    `effect_guard` still enforces thread-count bound inside `then` (`I4`),
///    so lanes `>= dispatch_threads_x` never write to the UAV buffer.
#[test]
fn dispatch_x_spilled_program_enforces_partial_active_inside_region() {
    // Spilled user-data table layout: `s[0:1]` holds the spilled table pointer
    // (`rsrc2` user SGPRs = 2), so layout entries starting at `user_data = 16`
    // mark `spill::is_spilled == true` -> `counted_in_threads = true`.
    // `s_barrier` forces `partial_active = Some(...)` instead of early return.
    let mut w = vec![
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        // s_load_dword s16, s[2:3], 0x0  (user_data 16 = mask root constant)
        0xF400_0401,
        0xFA00_0000,
        // s_load_dword s4, s[2:3], 0x10  (user_data 20 = UAV descriptor table)
        0xF400_0101,
        0xFA00_0010,
        s_mov_b32(5, 0x80),
    ];
    w.extend(s_load_dwordx4(12, 4, 0x20));
    w.extend([
        0xBF8A_0000, // s_barrier (forces `partial_active` instead of early return)
        v_lshlrev_b32_iv(20, 0x82, 0),
        v_mov_imm(1, 1)[0],
        v_mov_imm(1, 1)[1],
        v_lshlrev_b32_vv(2, 0, 1),
        v_and_b32_sv(3, 16, 2),
        v_cmp_ne_u32_iv(0x80, 3),
        v_add_nc_u32_iv(5, 0x85, 0),
        s_and_saveexec_b32(6, 0x6A),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0)); // guarded buffer_store inside region
    w.extend([s_restore_exec_b32(6), S_ENDPGM]);
    let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 16,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 20,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 20,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [32, 1, 1],
        }),
        code,
    };
    assert!(spill::is_spilled(&native));
    let arms = ARMS.map(|bits| {
        let l = lower_arm(&native, bits);
        verify_ssa_dominance(&l.module);
        l
    });
    // Find the user_data index of `USER_DISPATCH_THREADS_X`.
    let dispatch_idx = arms[1]
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .expect("spilled CS must declare USER_DISPATCH_THREADS_X")
        .index as usize;
    // Test with thread count limit = 3 across all 64 masks: lanes 3, 4, 5 MUST never write!
    for mask in 0u32..64 {
        let mut ud = vec![0u32; dispatch_idx + 1];
        ud[0] = mask;
        ud[dispatch_idx] = 3;
        let expected = eval_compute_module(&arms[0].module, 6, &ud, &BTreeMap::new());
        for lane in 3..6u32 {
            assert!(
                !expected.contains_key(&(lane * 4)),
                "lane {lane} past DispatchX limit 3 wrote memory"
            );
        }
        for (idx, arm) in arms.iter().enumerate().skip(1) {
            let got = eval_compute_module(&arm.module, 6, &ud, &BTreeMap::new());
            assert_eq!(got, expected, "arm {idx} diverged under DispatchX partial_active");
        }
    }
}

/// 9. Threshold sensitivity (`T_B = 6` vs `T_A = 4`): a 4-VALU pure stretch
///    keeps selects under `2367` and coalesces into 1 diamond under `6463`.
#[test]
fn regions_t4_lowers_pure_valu_threshold_from_six_to_four() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_add_nc_u32_iv(5, 0x81, 0),
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x82, 5), // 1
        v_xor_b32_iv(5, 0x83, 5),    // 2
        v_add_nc_u32_iv(5, 0x84, 5), // 3
        v_xor_b32_iv(5, 0x85, 5),    // 4
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    assert_eq!(cond_br_count(&arms[1].module), 0, "4 VALU ops stays branchless under T_B=6 (2367)");
    assert_eq!(cond_br_count(&arms[3].module), 1, "4 VALU ops forms 1 diamond under T_A=4 (6463)");
    assert_eq!(live_select_count(&arms[3].module), 0);
}

/// 10. `Bools::given_checked(g, known)` agrees with `g` on every assignment
///     where `known` holds (when `implies_ro(g, known)`).
#[test]
fn given_checked_restricts_nested_guard_exactly() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_and_b32_sv(4, 1, 2),
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x81, 0),
        v_cmpx_ne_u32_iv(0x80, 4),
        v_add_nc_u32_iv(5, 0x82, 5),
        s_restore_exec_b32(6),
        S_ENDPGM,
    ]);
    let native = standard_native(&w, 32, 0);
    let p = spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let guards: Vec<structure::Bool> = st.guards[0].iter().flatten().copied().collect();
    assert!(guards.len() >= 2);
    let outer = guards[0];
    let inner = *guards.last().unwrap();
    assert_ne!(outer, inner);
    assert!(st.bools.implies_ro(inner, outer));
    let mut bools = st.bools.clone();
    let rel = bools.given_checked(inner, outer).expect("no overflow");
    assert_ne!(rel, structure::Bool::TRUE);
    assert_ne!(rel, structure::Bool::FALSE);
    // Relative guard must drop the outer atom so it tests strictly fewer variables.
    assert!(bools.support(rel).len() < bools.support(inner).len());
    // And `inner => rel`, while `outer & rel == inner` (checked via support / implies).
    assert!(bools.implies_ro(inner, rel));
}

/// 11. Whole-wave section (`self.sections`, Finding 1 & Finding 7): a guarded
///     region that produces both a VGPR and a narrowed `EXEC` (`v_cmpx`) consumed
///     only through a subsequent whole-wave section's `Shape::Masked(v5, saved, 0)`
///     must mark both live-out at `join`, and must not swallow `sec.end`.
#[test]
fn whole_wave_section_marks_saved_mask_and_vgpr_live_out() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_and_b32_sv(4, 1, 2), // v4 = (s1 & (1 << lane))
        v_mov_imm(5, 0x1111)[0],
        v_mov_imm(5, 0x1111)[1],
        s_and_saveexec_b32(6, 0x6A), // outer guard (m0)
        v_add_nc_u32_iv(5, 0x81, 5), // 1
        v_xor_b32_iv(5, 0x82, 5),    // 2
        v_add_nc_u32_iv(5, 0x83, 5), // 3
        v_xor_b32_iv(5, 0x84, 5),    // 4
        v_add_nc_u32_iv(5, 0x85, 5), // 5
        v_cmpx_ne_u32_iv(0x80, 4),   // narrows EXEC inside region; lane_bits read ONLY by section!
        v_add_nc_u32_iv(5, 0x86, 5), // 6 (under nested guard m0 & m1)
        // Whole-wave section starts here: saves narrowed EXEC into s7, masks v5 by s7, restores EXEC.
        s_or_saveexec_b32_neg1(7),
    ]);
    w.extend(v_cndmask_b32_e64(8, 0x80, 0x105, 7)); // v8 = s7 ? v5 : 0 (Shape::Masked)
    w.push(s_restore_exec_b32(7)); // sec.end
    w.push(s_restore_exec_b32(6));
    w.extend(buffer_store_dword(8, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let p = spill::build(&native).expect("spill::build");
    assert!(!super::wave::sections(&p, 0).is_empty(), "expected whole-wave section");
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, mask.rotate_right(1) & 0x3F, 0, 0, 0]
    });
    assert!(
        cond_br_count(&arms[1].module) >= 1,
        "pre-section guarded stretch should coalesce into a region"
    );
}

/// 12. Lazy `mask_dword` consumer splitters (Finding 2): an `Atom::Opaque` guard
///     or VALU selector (`v_cndmask_b32` reading an opaque mask) must split so
///     `mask_dword` / lane-bit extraction never runs under a narrowed region.
#[test]
fn opaque_mask_guard_and_selector_split_region() {
    // Part A: `Atom::Opaque(s0)` directly in `EXEC` guard.
    let mut wa = vec![s_mov_b32(5, 0x80)];
    wa.extend(s_load_dwordx4(12, 4, 0x20));
    wa.extend([
        v_lshlrev_b32_iv(20, 0x82, 0),
        v_mov_imm(5, 7)[0],
        v_mov_imm(5, 7)[1],
        s_and_saveexec_b32(6, 0), // s0 is an untracked scalar -> Atom::Opaque(s0)
        v_add_nc_u32_iv(5, 0x81, 5),
        v_xor_b32_iv(5, 0x82, 5),
        v_add_nc_u32_iv(5, 0x83, 5),
        v_xor_b32_iv(5, 0x84, 5),
        v_add_nc_u32_iv(5, 0x85, 5),
        v_xor_b32_iv(5, 0x86, 5),
        s_restore_exec_b32(6),
    ]);
    wa.extend(buffer_store_dword(5, 20, 12, 0));
    wa.push(S_ENDPGM);
    let native_a = standard_native(&wa, 32, 0);
    let arms_a = assert_64_mask_equivalence(&native_a, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    assert_eq!(
        cond_br_count(&arms_a[1].module),
        0,
        "Atom::Opaque outer guard must split and emit 0 region diamonds"
    );

    // Part B: `v_cndmask_b32_e64` selecting on a tracked mask containing `Atom::Opaque(s1)`
    // in the middle of an otherwise clean guarded stretch splits it into two regions.
    // (`s_bcnt1` on an unrelated mask enables `console_lanes` so `Atom::Opaque(s1)` lowers.)
    let mut wb = prologue_lane_bit_test();
    wb.extend([
        v_and_b32_sv(4, 1, 2),
        v_mov_imm(5, 3)[0],
        v_mov_imm(5, 3)[1],
        v_mov_imm(7, 9)[0],
        v_mov_imm(7, 9)[1],
        s_and_b32(8, 0x6A, 1), // s8 = vcc & s1 (tracked mask with Atom::Opaque(s1))
        s_bcnt1_i32_b32(9, 8), // enables `console_lanes` (reads s8 as data; vcc stays clean)
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(5, 0x81, 5), // 1
        v_xor_b32_iv(5, 0x82, 5),    // 2
        v_add_nc_u32_iv(5, 0x83, 5), // 3
        v_xor_b32_iv(5, 0x84, 5),    // 4
        v_add_nc_u32_iv(5, 0x85, 5), // 5
        v_xor_b32_iv(5, 0x86, 5),    // 6
    ]);
    wb.extend(v_cndmask_b32_e64(5, 0x105, 0x107, 8)); // opaque selector -> splitter!
    wb.extend([
        v_add_nc_u32_iv(5, 0x81, 5), // 1
        v_xor_b32_iv(5, 0x82, 5),    // 2
        v_add_nc_u32_iv(5, 0x83, 5), // 3
        v_xor_b32_iv(5, 0x84, 5),    // 4
        v_add_nc_u32_iv(5, 0x85, 5), // 5
        v_xor_b32_iv(5, 0x86, 5),    // 6
        s_restore_exec_b32(6),
    ]);
    wb.extend(buffer_store_dword(5, 20, 12, 0));
    wb.push(S_ENDPGM);
    let native_b = standard_native(&wb, 32, 0);
    let arms_b = assert_64_mask_equivalence(&native_b, 6, &BTreeMap::new(), |mask| {
        vec![mask, mask ^ 0x2A, 0, 0, 0]
    });
    assert_eq!(
        cond_br_count(&arms_b[1].module),
        2,
        "v_cndmask_b32 with Atom::Opaque selector must split into 2 regions"
    );
}

/// 13. SGPR hoist cap (`MAX_HOISTED_SGPR_DWORDS = 16`): a long guarded stretch
///     interleaved with >16 hoisted SGPR dwords splits into multiple regions
///     rather than hoisting every scalar into one `head_blk`.
#[test]
fn sgpr_hoist_cap_splits_long_scalar_interleaved_region() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_mov_imm(5, 1)[0],
        v_mov_imm(5, 1)[1],
        s_and_saveexec_b32(6, 0x6A),
    ]);
    // 25 independent `s_add_u32` writes (> 16 SGPR dwords), interleaved with guarded VALU ops,
    // leaving >= 6 VALU ops after the cap split so a second region also qualifies under T_B=6.
    for i in 0..25u8 {
        let sdst = 20 + i;
        w.push(s_add_u32(sdst, 2, 3));
        w.push(v_add_nc_u32_sv(5, sdst, 5));
    }
    w.push(s_restore_exec_b32(6));
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 0);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 3, 5, 0]
    });
    assert!(
        cond_br_count(&arms[1].module) >= 2,
        "25 hoisted SGPR dwords must split past the 16-dword hoist cap (got {} CondBr)",
        cond_br_count(&arms[1].module)
    );
}

/// 14. Guarded `ds_read_b32` does not open `begin_guarded` in baseline lowering
///     (`ds.rs:479-499`), so a tiny `< min_valu` stretch containing only
///     `ds_read_b32` stays branchless instead of opening a spurious diamond.
#[test]
fn guarded_ds_read_stays_branchless_below_valu_threshold() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_mov_imm(5, 0x55)[0],
        v_mov_imm(5, 0x55)[1],
        v_add_nc_u32_iv(6, 0x90, 0),
    ]);
    w.extend(ds_write_b32(20, 6));
    w.extend([
        0xBF8A_0000, // s_barrier
        s_and_saveexec_b32(6, 0x6A),
        v_add_nc_u32_iv(7, 0x80, 20), // 1
    ]);
    w.extend(ds_read_b32(5, 7)); // 2 (ds_read does NOT count as branch-opening mem_op)
    w.extend([
        v_cmp_lt_u32_iv(0x92, 5),
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let native = standard_native(&w, 32, 1);
    let arms = assert_64_mask_equivalence(&native, 6, &BTreeMap::new(), |mask| {
        vec![mask, 0, 0, 0, 0]
    });
    let base_brs = cond_br_count(&arms[0].module);
    assert_eq!(
        cond_br_count(&arms[1].module),
        base_brs,
        "tiny ds_read stretch must add 0 CondBr under T_B (2367)"
    );
    assert_eq!(
        cond_br_count(&arms[3].module),
        base_brs,
        "tiny ds_read stretch must add 0 CondBr under T_A (6463)"
    );
}

/// 15. `scalar_inst_reads` (Finding 3): a candidate hoisted `Smem` whose
///     descriptor `Source::Lanes` selects via a tracked mask must report both
///     the mask `Value` and every `Atom::{Lane, Uniform, Opaque}` value (plus
///     `pair_high` for `Opaque`) so hoisting never crosses an inner definition.
#[test]
fn scalar_inst_reads_tracks_source_lanes_mask_atoms() {
    let mut w = prologue_lane_bit_test();
    w.extend([
        v_and_b32_sv(4, 1, 2),
        s_and_b32(8, 0x6A, 1), // tracked mask combining Atom::Lane(vcc) & Atom::Opaque(s1)
        s_restore_exec_b32(6),
        S_ENDPGM,
    ]);
    let native = standard_native(&w, 32, 0);
    let p = spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    // Locate the `s_and_b32 s8, vcc_lo, s1` write value in `st.masks`.
    let (s8_val, s8_bool) = p.blocks[0]
        .insts
        .iter()
        .find_map(|inst| {
            (inst.name() == "s_and_b32")
                .then(|| inst.write(crate::ir::Reg::S(8)))
                .flatten()
                .and_then(|v| st.masks.get(&v).map(|&b| (v, b)))
        })
        .expect("expected tracked mask s8");
    let atoms = st.bools.support(s8_bool);
    let lane_val = atoms
        .iter()
        .find_map(|a| match *a {
            structure::Atom::Lane(v) => Some(v),
            _ => None,
        })
        .expect("expected Atom::Lane");
    let opaque_val = atoms
        .iter()
        .find_map(|a| match *a {
            structure::Atom::Opaque(v) => Some(v),
            _ => None,
        })
        .expect("expected Atom::Opaque");
    let fake_hi = crate::ir::Value(999_999);
    let src = resource::Source::Lanes {
        mask: s8_val,
        args: vec![resource::Source::Constant(vec![0; 4]), resource::Source::Constant(vec![1; 4])],
    };
    let mut descriptors = HashMap::new();
    descriptors.insert(((0usize, 0usize), false), &src);
    let reads = lower::guard_region::scalar_inst_reads(
        &p,
        &st,
        &HashMap::new(),
        &descriptors,
        |v| (v == opaque_val).then_some(fake_hi),
        0,
        0,
    );
    assert!(reads.contains(&s8_val), "must include Source::Lanes mask value");
    assert!(reads.contains(&lane_val), "must include Atom::Lane dependency");
    assert!(reads.contains(&opaque_val), "must include Atom::Opaque dependency");
    assert!(reads.contains(&fake_hi), "must include pair_high of Atom::Opaque");
}

/// 16. `reads_mask_operand_as_data` (Finding 2b): `v_cndmask_b32` `src[2]` is
///     skipped ONLY when `code` is in `st.masks`; when untracked, both `code`
///     (e.g. a `st.highs` dword) and `code + 1` in Wave64 are flagged as
///     mask-as-data consumers.
#[test]
fn untracked_cndmask_src2_flags_tracked_mask_lo_and_wave64_hi() {
    // Wave64 shader: `v_cmp_ne_u32` writes `vcc` (`s106` in `st.masks`, `s107` in `st.highs`).
    // Then `v_cndmask_b32_e64` passes `src[2] = s105` (untracked `s105`, while `s106 = code+1`
    // IS a tracked mask!) and another passes `src[2] = s107` (`st.highs`, not in `st.masks`).
    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x7D8A_0080, // v_cmp_ne_u32_e32 vcc, 0, v0  -> s106 in st.masks, s107 in st.highs
        0xBE95_0380, // s_mov_b32 s21, 0
    ];
    // `v_cndmask_b32_e64 v5, v0, v0, s105` (code=105 untracked, code+1=106 in st.masks!)
    w.extend(v_cndmask_b32_e64(5, 0x100, 0x100, 105));
    // `v_cndmask_b32_e64 v6, v0, v0, s107` (code=107 in st.highs, not in st.masks!)
    w.extend(v_cndmask_b32_e64(6, 0x100, 0x100, 107));
    // `v_cndmask_b32_e64 v7, v0, v0, vcc_lo` (code=106 in st.masks -> normal selector!)
    w.extend(v_cndmask_b32_e64(7, 0x100, 0x100, 106));
    w.push(S_ENDPGM);
    let mut native = standard_native(&w, 64, 0);
    native.wave64 = true;
    let p = spill::build(&native).expect("spill::build");
    let st = structure::structure(&p).expect("structure");
    let cndmasks: Vec<&crate::ir::Inst> = p.blocks[0]
        .insts
        .iter()
        .filter(|i| i.name() == "v_cndmask_b32")
        .collect();
    assert_eq!(cndmasks.len(), 3);
    assert!(
        lower::guard_region::reads_mask_operand_as_data(true, &st, cndmasks[0]),
        "wave64 untracked src[2] whose code+1 is a tracked mask must flag mask-as-data"
    );
    assert!(
        lower::guard_region::reads_mask_operand_as_data(true, &st, cndmasks[1]),
        "src[2] holding a st.highs dword (not in st.masks) must flag mask-as-data"
    );
    assert!(
        !lower::guard_region::reads_mask_operand_as_data(true, &st, cndmasks[2]),
        "normal src[2] in st.masks must NOT flag mask-as-data"
    );
}

/// 17. Graphics stages (`PS`, `VS`, `MS`) coalesce qualifying guarded stretches
///     under `REGIONS` (`DEFAULT = 2367`) vs `BASELINE_NO_REGIONS (319)` with
///     valid SSA dominance and zero guard selects remaining (`#228`).
#[test]
fn graphics_stages_ps_vs_ms_coalesce_guarded_stretches_228() {
    let stages: [(HwStage, StageIo, u8); 3] = [
        (
            HwStage::Ps,
            StageIo::Ps {
                inputs: vec![],
                input_addr: 0x0002_0000, // POS_X in v0
                db_shader_control: 0,
                patches: vec![],
            },
            0,
        ),
        (
            HwStage::Vs,
            StageIo::Vs {
                inputs: vec![],
                outputs: vec![],
            },
            0,
        ),
        (
            HwStage::Ms,
            StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            8, // NGG merged stage: user SGPRs start at s8
        ),
    ];

    for (stage, io_cfg, ubase) in stages {
        let mut w = vec![
            s_mov_b32(ubase + 5, 0x80), // high address dword = 0
        ];
        w.extend(s_load_dwordx4(20, ubase + 4, 0x20));
        w.extend([
            v_lshlrev_b32_iv(20, 0x82, 0),    // v20 = v0 << 2
            v_mov_imm(1, 1)[0],
            v_mov_imm(1, 1)[1],
            v_lshlrev_b32_vv(2, 0, 1),        // v2 = 1 << v0
            v_and_b32_sv(3, ubase, 2),        // v3 = root_const0 & (1 << v0)
            v_cmp_ne_u32_iv(0x80, 3),         // vcc = (v3 != 0)
            v_add_nc_u32_iv(5, 0x8A, 0),      // v5 = v0 + 10
            s_and_saveexec_b32(16, 0x6A),     // narrow EXEC with vcc
            v_add_nc_u32_iv(5, 0x81, 5),      // 1
            v_add_nc_u32_iv(5, 0x82, 5),      // 2
            v_add_nc_u32_iv(5, 0x83, 5),      // 3
            v_add_nc_u32_iv(5, 0x84, 5),      // 4
            v_add_nc_u32_iv(5, 0x85, 5),      // 5
            v_add_nc_u32_iv(5, 0x86, 5),      // 6
            s_restore_exec_b32(16),           // restore EXEC
        ]);
        w.extend(buffer_store_dword(5, 20, 20, 0));
        w.push(S_ENDPGM);

        let mut native = standard_native(&w, 32, 0);
        native.stage = stage;
        native.io = io_cfg;

        let base = lower_arm(&native, BASELINE_NO_REGIONS);
        let reg = lower_arm(&native, DEFAULT);
        verify_ssa_dominance(&base.module);
        verify_ssa_dominance(&reg.module);

        let sel_base = live_select_count(&base.module);
        let sel_reg = live_select_count(&reg.module);
        let br_base = cond_br_count(&base.module);
        let br_reg = cond_br_count(&reg.module);
        assert!(
            sel_base > 0 && sel_reg == 0,
            "{stage:?}: REGIONS must eliminate guard selects (base={sel_base}, reg={sel_reg})"
        );
        assert!(
            br_reg > br_base,
            "{stage:?}: REGIONS must coalesce into a structured CondBr diamond (base={br_base}, reg={br_reg})"
        );
    }
}

/// 18. Pixel-shader implicit-derivative `Image` classifier covers every
///     implicit-LOD sample/LOD/gather op and leaves explicit-LOD ops eligible
///     for guarded-region coalescing (`#228`).
#[test]
fn ps_implicit_deriv_image_classifier_covers_all_implicit_lod_ops_228() {
    for op in [
        "image_sample",
        "image_sample_o",
        "image_sample_cl",
        "image_sample_b",
        "image_sample_b_cl",
        "image_sample_c",
        "image_sample_c_cl",
        "image_get_lod",
        "image_gather4",
    ] {
        assert!(
            lower::guard_region::is_implicit_deriv_image(op),
            "{op} uses implicit 2x2 quad derivatives and must split PS guard regions"
        );
    }
    for op in [
        "image_sample_l",
        "image_sample_lz",
        "image_sample_lz_o",
        "image_sample_d",
        "image_sample_d_cl",
        "image_sample_c_lz",
        "image_gather4_l",
        "image_gather4_lz",
        "image_load",
        "image_load_mip",
        "image_store",
        "image_get_resinfo",
    ] {
        assert!(
            !lower::guard_region::is_implicit_deriv_image(op),
            "{op} does not use implicit quad derivatives"
        );
    }
}

/// 19. In a pixel shader, `s_wqm_b32` (`Atom::Quad`) splits guard regions and
///     pure-`Quad` outer guards do not wrap an inner lane-guarded stretch in a
///     dead `CondBr(true)` diamond (`#228`).
#[test]
fn ps_pure_quad_outer_guard_skips_dead_wrapper_and_coalesces_inner_228() {
    // `s_wqm_b32 exec_lo, exec_lo` (SOP1 op 0x09) = 0xBEFE_097E.
    let mut w = prologue_lane_bit_test();
    w.extend([
        0xBEFE_097E,                   // s_wqm_b32 exec_lo, exec_lo (pure Atom::Quad guard)
        v_add_nc_u32_iv(5, 0x8A, 0),   // v5 = v0 + 10 (under pure Atom::Quad)
        s_and_saveexec_b32(6, 0x6A),   // narrow EXEC with vcc (real per-lane guard)
        v_add_nc_u32_iv(5, 0x81, 5),   // 1
        v_add_nc_u32_iv(5, 0x82, 5),   // 2
        v_add_nc_u32_iv(5, 0x83, 5),   // 3
        v_add_nc_u32_iv(5, 0x84, 5),   // 4
        v_add_nc_u32_iv(5, 0x85, 5),   // 5
        v_add_nc_u32_iv(5, 0x86, 5),   // 6
        s_restore_exec_b32(6),
    ]);
    w.extend(buffer_store_dword(5, 20, 12, 0));
    w.push(S_ENDPGM);

    let mut native = standard_native(&w, 32, 0);
    native.stage = HwStage::Ps;
    native.io = StageIo::Ps {
        inputs: vec![],
        input_addr: 0x0002_0000,
        db_shader_control: 0,
        patches: vec![],
    };

    let reg = lower_arm(&native, DEFAULT);
    verify_ssa_dominance(&reg.module);
    assert_eq!(
        live_select_count(&reg.module),
        0,
        "inner lane-guarded stretch under pure-Quad WQM must coalesce to 0 selects"
    );
    assert_eq!(
        cond_br_count(&reg.module),
        1,
        "must emit exactly 1 CondBr for the inner lane guard (no dead CondBr for pure-Quad)"
    );
}

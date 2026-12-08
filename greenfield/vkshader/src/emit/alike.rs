//! Wave-uniformity greatest fixed-point analysis (`alike`): identifies VGPR
//! values (including loop-carried uniform PHIs) that hold identical bits in
//! every console lane so wave64-on-wave32 first-lane reads can use the host
//! wave's own value without LDS barriers.

use std::collections::HashSet;

use super::made::Made;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Program, Reg, Value};
use crate::structure::{Atom, LaneExit, Structured};

/// Finds all VGPR (and uniform-mask) `Value`s guaranteed identical across every
/// console lane in `p`.
pub(crate) fn find(
    p: &Program,
    st: &Structured,
    all: &[bool],
    made: &Made,
) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let order = crate::ir::reverse_postorder(&p.blocks);

    // Precompute which predecessor edges come from uniform branches (scalar or
    // widened wave-wide) within whole-wave blocks.
    let mut uniform_branch = vec![false; p.blocks.len()];
    for (b, e) in st.exits.iter().enumerate() {
        uniform_branch[b] = match *e {
            LaneExit::Jump(_) | LaneExit::End => true,
            LaneExit::Branch { when, .. } => {
                (st.wide.contains(&b) && !st.host_wide.contains(&b))
                    || st
                        .bools
                        .support(when)
                        .iter()
                        .all(|a| matches!(a, Atom::Uniform(_)))
            }
            LaneExit::Indirect => false,
        };
    }

    // Greatest fixed point: optimistically seed scalar-made values and all
    // reachable candidate PHIs / unguarded pure VALU / whole-wave non-d16
    // `ds_read` results, then iterate until convergence.
    let mut same: HashSet<Value> = made.uniform.clone();
    for &b in &order {
        let block = &p.blocks[b];
        let whole_preds = block
            .preds
            .iter()
            .all(|&q| all.get(q).copied().unwrap_or(false) && uniform_branch[q]);
        if whole_preds {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_)) {
                    same.insert(phi.value);
                }
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if st.guards[b][i].is_some() {
                continue;
            }
            if candidate_inst_alike(inst) {
                for &(r, w) in &inst.writes {
                    if r != Reg::Scc {
                        same.insert(w);
                    }
                }
            }
        }
    }

    loop {
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !same.contains(&phi.value) {
                    continue;
                }
                if !phi.args.iter().all(|a| same.contains(a)) {
                    same.remove(&phi.value);
                    changed = true;
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if st.guards[b][i].is_some() {
                    continue;
                }
                if !candidate_inst_alike(inst) {
                    continue;
                }
                if !inst_args_alike(inst, &same, &is_mask) {
                    for &(r, w) in &inst.writes {
                        if r != Reg::Scc && same.remove(&w) {
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    same
}

fn candidate_inst_alike(inst: &crate::ir::Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_none()
                && v.sdwa.is_none()
                && !name.starts_with("v_mbcnt")
                && !name.starts_with("v_cmpx")
                && !name.contains("lane")
        }
        Fields::Ds {
            addr: Some(Operand::Vector { .. }),
            gds: false,
            ..
        } => name.starts_with("ds_read") && !name.contains("_d16"),
        _ => false,
    }
}

fn inst_args_alike(
    inst: &crate::ir::Inst,
    same: &HashSet<Value>,
    is_mask: &impl Fn(Value) -> bool,
) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            // Implicit VGPR / VCC reads (e.g. v_fmac/v_mac/v_swap/v_dot/v_div_fmas)
            // must also be wave-uniform, and special consts (VCCZ/EXECZ/SCC/LDS_DIRECT)
            // or interpolated attributes are never assumed uniform here.
            let operands_ok = v.src.iter().all(|op| match *op {
                Operand::Vector { reg, dwords } => {
                    let whole = name.starts_with("v_movrel") || name.starts_with("v_swap");
                    let end = reg.saturating_add(dwords);
                    let read: Vec<Value> = inst
                        .reads
                        .iter()
                        .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && (whole || x < end)))
                        .map(|r| r.1)
                        .collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                Operand::Scalar { code, dwords } if code != NULL => {
                    (code..code.saturating_add(dwords)).all(|c| {
                        inst.read(Reg::S(c))
                            .is_none_or(|x| !is_mask(x) || same.contains(&x))
                    })
                }
                Operand::Const(251..=254) | Operand::Attr { .. } => false,
                _ => true,
            });
            let implicit_dst_read = name.starts_with("v_fmac")
                || name.starts_with("v_mac")
                || name.starts_with("v_swap")
                || name.starts_with("v_dot")
                || name.starts_with("v_div_fmas");
            operands_ok
                && (!implicit_dst_read
                    || inst.reads.iter().all(|&(r, val)| match r {
                        Reg::V(_) => same.contains(&val),
                        Reg::S(106 | 107) => !is_mask(val) || same.contains(&val),
                        _ => true,
                    }))
        }
        Fields::Ds {
            addr: Some(Operand::Vector { reg, .. }),
            ..
        } => inst.read(Reg::V(*reg)).is_some_and(|x| same.contains(&x)),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::made;
    use super::*;
    use crate::{ir, structure};

    #[test]
    fn loop_carried_uniform_vgpr_phi_stays_alike_while_divergent_fails() {
        // Build a synthetic wave64 loop in machine instructions:
        // s4 = 0, v4 = s4 (uniform init), loop head compares s4 < s0:
        // inside loop: v4 = v4 + 1 (loop-carried VGPR!) and v5 = v0 + 1 (divergent!).
        let words: Vec<u32> = vec![
            0xBE84_0380, // s_mov_b32 s4, 0
            0x7E08_0204, // v_mov_b32 v4, s4
            0x7E0A_0281, // v_mov_b32 v5, 1
            // loop head (pc = 3):
            0x4A08_0881, // v_add_nc_u32 v4, 1, v4
            0x4A0A_0100, // v_add_nc_u32 v5, v0, v5
            0x8104_8104, // s_add_i32 s4, s4, 1
            0xBF0B_0004, // s_cmp_lt_i32 s4, s0
            0xBF85_FFFB, // s_cbranch_scc1 -> loop head
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let all = vec![true; p.blocks.len()];
        let m = made::find(&p, &st);
        let alike = find(&p, &st, &all, &m);

        // `v4` in the loop block's write should be proven wave-uniform (`alike`)
        // via greatest fixed point, whereas `v5` (which reads `v0`) is not.
        let v4_vals: Vec<Value> = p
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| i.write(Reg::V(4)))
            .collect();
        let v5_vals: Vec<Value> = p
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| i.write(Reg::V(5)))
            .collect();
        assert!(!v4_vals.is_empty());
        assert!(v4_vals.iter().all(|v| alike.contains(v)), "uniform loop VGPR must be alike");
        assert!(v5_vals.iter().any(|v| !alike.contains(v)), "thread-id dependent VGPR must not be alike");
    }
}

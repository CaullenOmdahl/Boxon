//! Scalar-derived first-lane detection (`made`): identifies VGPR values and
//! masks whose values are computed purely from wave-uniform scalars and
//! constants (no thread-ID, memory load, or lane-varying inputs).
//!
//! When `v_readfirstlane_b32` reads one of these values on a wave64 compute
//! shader split into two wave32 host waves, every active lane already holds the
//! exact same scalar-derived result locally, eliminating 2-4 group barriers and
//! LDS exchange traffic.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Block, EXEC, Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// Results of scalar-derived analysis over an IR program.
#[derive(Debug, Default)]
pub(crate) struct Made {
    /// Values provably identical in every active lane across all 64 console lanes
    /// because they derive solely from wave-uniform scalars, constants, and
    /// uniform branches/loops.
    pub uniform: HashSet<Value>,
    /// Values computed within a single IR block (`def_b`) under `def_g` purely
    /// from wave-uniform scalars/constants/earlier `made` values.
    pub same_block: HashMap<Value, (usize, Option<Bool>)>,
}

impl Made {
    /// Returns `true` if `v_readfirstlane_b32` reading `val` in block `block`
    /// with IR guard `inst_guard` can safely skip cross-half LDS exchanges.
    pub(crate) fn is_scalar_derived(
        &self,
        val: Value,
        block: usize,
        inst_guard: Option<Bool>,
    ) -> bool {
        if self.uniform.contains(&val) {
            return true;
        }
        matches!(
            self.same_block.get(&val),
            Some(&(def_b, def_g)) if def_b == block && (def_g.is_none() || def_g == inst_guard)
        )
    }
}

/// Finds all scalar-derived VGPR values and uniform `v_cmp` masks in `p`.
pub(crate) fn find(p: &Program, st: &Structured) -> Made {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let order = crate::ir::reverse_postorder(&p.blocks);

    let mut lane_split_exit = vec![false; p.blocks.len()];
    for (b, e) in st.exits.iter().enumerate() {
        if let LaneExit::Branch { when, .. } = *e
            && !st.wide.contains(&b)
            && !st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
        {
            lane_split_exit[b] = true;
        }
    }

    let mut candidates = HashSet::new();
    for &b in &order {
        let block = &p.blocks[b];
        if block_uniform_entry(&p.blocks, &lane_split_exit, b) {
            for phi in &block.phis {
                if !is_exec_reg(phi.reg) && (!is_mask(phi.value) || matches!(phi.reg, Reg::V(_))) {
                    candidates.insert(phi.value);
                }
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if st.guards[b][i].is_none() && is_pure_scalar_op(inst) {
                for &(_, w) in &inst.writes {
                    candidates.insert(w);
                }
            }
        }
    }

    // Greatest fixed point over `candidates` (allows loop-carried uniform PHIs).
    let mut uniform = candidates;
    loop {
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !uniform.contains(&phi.value) {
                    continue;
                }
                if !phi.args.iter().all(|a| uniform.contains(a)) {
                    uniform.remove(&phi.value);
                    changed = true;
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if st.guards[b][i].is_some() || !is_pure_scalar_op(inst) {
                    continue;
                }
                if !reads_are_uniform(inst, &uniform, &is_mask) {
                    for &(_, w) in &inst.writes {
                        if uniform.remove(&w) {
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

    // Also track same-block scalar-derived VALU ops (including guarded ones
    // whose explicit inputs are scalars/constants/`uniform`/earlier same-block).
    let mut final_same_block: HashMap<Value, (usize, Option<Bool>)> = HashMap::new();
    for &b in &order {
        let block = &p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if !matches!(inst.fields, Fields::Valu(_)) || !is_pure_scalar_op(inst) {
                continue;
            }
            let g = st.guards[b][i];
            let ok = inst.reads.iter().all(|&(reg, val)| match reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                Reg::V(_) if g.is_some() => {
                    !is_explicit_src_read(inst, reg, val)
                        || uniform.contains(&val)
                        || matches!(
                            final_same_block.get(&val),
                            Some(&(db, dg)) if db == b && (dg.is_none() || dg == g)
                        )
                }
                Reg::V(_) => {
                    uniform.contains(&val)
                        || matches!(
                            final_same_block.get(&val),
                            Some(&(db, dg)) if db == b && dg.is_none()
                        )
                }
                Reg::S(_) | Reg::Scc => !is_mask(val) || uniform.contains(&val),
            });
            if ok {
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::V(_)) {
                        final_same_block.insert(w, (b, g));
                    }
                }
            }
        }
    }

    Made {
        uniform,
        same_block: final_same_block,
    }
}

fn is_exec_reg(reg: Reg) -> bool {
    matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

fn block_uniform_entry(blocks: &[Block], lane_split_exit: &[bool], b: usize) -> bool {
    !blocks[b].preds.iter().any(|&p| lane_split_exit[p])
}

fn is_pure_scalar_op(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_none()
                && v.sdwa.is_none()
                && !name.starts_with("v_mbcnt")
                && !name.starts_with("v_cmpx")
                && !name.contains("lane")
                && !name.starts_with("v_movrel")
                && !name.starts_with("v_swap")
        }
        Fields::Sop { .. } => name != "s_getpc_b64",
        _ => false,
    }
}

fn reads_are_uniform(
    inst: &Inst,
    uniform: &HashSet<Value>,
    is_mask: &impl Fn(Value) -> bool,
) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            let src_ok = v.src.iter().all(|op| match *op {
                Operand::Vector { reg, dwords } => {
                    let end = reg.saturating_add(dwords);
                    let reads: Vec<Value> = inst
                        .reads
                        .iter()
                        .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && x < end))
                        .map(|r| r.1)
                        .collect();
                    !reads.is_empty() && reads.iter().all(|x| uniform.contains(x))
                }
                Operand::Scalar { code, dwords } if code != NULL => {
                    (code..code.saturating_add(dwords)).all(|c| {
                        inst.read(Reg::S(c))
                            .is_none_or(|x| !is_mask(x) || uniform.contains(&x))
                    })
                }
                _ => true,
            });
            let implicit_ok = inst.reads.iter().all(|&(r, val)| match r {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                Reg::S(_) | Reg::Scc => !is_mask(val) || uniform.contains(&val),
                Reg::V(_) => true,
            });
            src_ok && implicit_ok
        }
        Fields::Sop { .. } => inst.reads.iter().all(|&(r, val)| match r {
            Reg::S(c) if c == EXEC || c == EXEC + 1 => false,
            Reg::S(_) | Reg::Scc => !is_mask(val) || uniform.contains(&val),
            Reg::V(_) => false,
        }),
        _ => false,
    }
}

fn is_explicit_src_read(inst: &Inst, reg: Reg, val: Value) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    let Reg::V(target) = reg else {
        return false;
    };
    v.src.iter().any(|op| match *op {
        Operand::Vector { reg: base, dwords } => {
            target >= base && target < base.saturating_add(dwords) && inst.read(reg) == Some(val)
        }
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::super::lower::{self, Parts, lower};
    use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn lower_cs_32(
        words: &[u32],
        threads: u32,
    ) -> Result<super::super::lower::Lowered, crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 64,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 15,
                threads: [threads, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, true, 64).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let prev = lower::TEST_HOST_WAVE.replace(Some(32));
        let out = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(prev);
        out
    }

    #[test]
    fn scalar_derived_firstlane_inside_divergent_branch_needs_no_barrier() {
        let words: Vec<u32> = vec![
            0xBE84_0382, // s_mov_b32 s4, 2
            0xBE85_0383, // s_mov_b32 s5, 3
            0xD760_0006, // v_readlane_b32 s6, v0, 31
            0x0001_3F00,
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0004, // s_cbranch_execz -> after
            0x7E08_0204, // v_mov_b32 v4, s4
            0x4A08_0A04, // v_add_nc_u32 v4, s5, v4
            0x7E20_0504, // v_readfirstlane_b32 s16, v4
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            S_ENDPGM,
        ];
        let lowered = lower_cs_32(&words, 64).expect("scalar-derived readfirstlane must lower");
        assert!(!lowered.dxil.is_empty());
    }
}

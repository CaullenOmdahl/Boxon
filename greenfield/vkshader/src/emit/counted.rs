//! Literal-counted scalar loop detection to omit synthetic `LOOP_LIMIT` checks on statically
//! bounded loops (#141).

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::resource::inline;
use std::collections::{HashMap, HashSet};

const MAX_STATIC_TRIPS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpKind {
    EqI,
    LgI,
    GtI,
    GeI,
    LtI,
    LeI,
    EqU,
    LgU,
    GtU,
    GeU,
    LtU,
    LeU,
}

impl CmpKind {
    fn from_op(op: &str) -> Option<Self> {
        Some(match op {
            "eq_i32" => Self::EqI,
            "lg_i32" | "ne_i32" => Self::LgI,
            "gt_i32" => Self::GtI,
            "ge_i32" => Self::GeI,
            "lt_i32" => Self::LtI,
            "le_i32" => Self::LeI,
            "eq_u32" => Self::EqU,
            "lg_u32" | "ne_u32" => Self::LgU,
            "gt_u32" => Self::GtU,
            "ge_u32" => Self::GeU,
            "lt_u32" => Self::LtU,
            "le_u32" => Self::LeU,
            _ => return None,
        })
    }

    fn flip_operands(self) -> Self {
        match self {
            Self::GtI => Self::LtI,
            Self::LtI => Self::GtI,
            Self::GeI => Self::LeI,
            Self::LeI => Self::GeI,
            Self::GtU => Self::LtU,
            Self::LtU => Self::GtU,
            Self::GeU => Self::LeU,
            Self::LeU => Self::GeU,
            same => same,
        }
    }

    fn invert(self) -> Self {
        match self {
            Self::EqI => Self::LgI,
            Self::LgI => Self::EqI,
            Self::GtI => Self::LeI,
            Self::LeI => Self::GtI,
            Self::GeI => Self::LtI,
            Self::LtI => Self::GeI,
            Self::EqU => Self::LgU,
            Self::LgU => Self::EqU,
            Self::GtU => Self::LeU,
            Self::LeU => Self::GtU,
            Self::GeU => Self::LtU,
            Self::LtU => Self::GeU,
        }
    }

    fn eval(self, lhs: u32, rhs: u32) -> bool {
        match self {
            Self::EqI | Self::EqU => lhs == rhs,
            Self::LgI | Self::LgU => lhs != rhs,
            Self::GtI => (lhs as i32) > (rhs as i32),
            Self::GeI => (lhs as i32) >= (rhs as i32),
            Self::LtI => (lhs as i32) < (rhs as i32),
            Self::LeI => (lhs as i32) <= (rhs as i32),
            Self::GtU => lhs > rhs,
            Self::GeU => lhs >= rhs,
            Self::LtU => lhs < rhs,
            Self::LeU => lhs <= rhs,
        }
    }
}

fn operand_const(op: &Operand, sext_imm: bool, imm: Option<u16>) -> Option<u32> {
    if let Some(v) = imm {
        return Some(if sext_imm { (v as i16 as i32) as u32 } else { u32::from(v) });
    }
    match *op {
        Operand::Literal(l) => Some(l),
        Operand::Const(k) => inline(k),
        _ => None,
    }
}

fn operand_value(inst: &Inst, op: &Operand) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

/// Resolves an SSA `Value` to a constant `u32` across scalar `s_mov_b32` / single-step constant
/// instructions outside/entering the loop.
fn resolve_const(
    p: &Program,
    def: &HashMap<Value, (usize, Option<usize>)>,
    v: Value,
    depth: usize,
) -> Option<u32> {
    if depth > 16 {
        return None;
    }
    let &(b, ii) = def.get(&v)?;
    let ii = ii?;
    let inst = &p.blocks[b].insts[ii];
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    match inst.name() {
        "s_mov_b32" | "s_movk_i32" => {
            if let Some(c) = operand_const(
                src.first().unwrap_or(&Operand::Literal(0)),
                inst.name() == "s_movk_i32",
                if inst.name() == "s_movk_i32" { *imm } else { None },
            ) {
                return Some(c);
            }
            let sv = operand_value(inst, src.first()?)?;
            resolve_const(p, def, sv, depth + 1)
        }
        _ => None,
    }
}

/// Walks an SSA scalar chain inside `body` from `start` back to a header `Phi` of block `header`,
/// accumulating the net constant `i64` offset `(cur - phi)`.
fn trace_to_header_phi(
    p: &Program,
    def: &HashMap<Value, (usize, Option<usize>)>,
    body: &HashSet<usize>,
    header: usize,
    start: Value,
) -> Option<(usize, i64)> {
    let mut cur = start;
    let mut delta: i64 = 0;
    for _ in 0..32 {
        let &(b, ii) = def.get(&cur)?;
        if b == header && ii.is_none() {
            let phi_idx = p.blocks[header].phis.iter().position(|ph| ph.value == cur)?;
            return Some((phi_idx, delta));
        }
        if !body.contains(&b) {
            return None;
        }
        let ii = ii?;
        let inst = &p.blocks[b].insts[ii];
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            return None;
        };
        match inst.name() {
            "s_mov_b32" => {
                cur = operand_value(inst, src.first()?)?;
            }
            "s_addk_i32" => {
                let d_op = dst.as_ref()?;
                let prev = operand_value(inst, d_op)?;
                let imm_val = (*imm)? as i16 as i64;
                delta = delta.checked_add(imm_val)?;
                cur = prev;
            }
            "s_add_u32" | "s_add_i32" => {
                let (o0, o1) = (src.first()?, src.get(1)?);
                if let Some(c) = operand_const(o1, false, None) {
                    let prev = operand_value(inst, o0)?;
                    let k = if inst.name() == "s_add_i32" { i64::from(c as i32) } else { i64::from(c) };
                    delta = delta.checked_add(k)?;
                    cur = prev;
                } else if let Some(c) = operand_const(o0, false, None) {
                    let prev = operand_value(inst, o1)?;
                    let k = if inst.name() == "s_add_i32" { i64::from(c as i32) } else { i64::from(c) };
                    delta = delta.checked_add(k)?;
                    cur = prev;
                } else {
                    return None;
                }
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (o0, o1) = (src.first()?, src.get(1)?);
                let c = operand_const(o1, false, None)?;
                let prev = operand_value(inst, o0)?;
                let k = if inst.name() == "s_sub_i32" { i64::from(c as i32) } else { i64::from(c) };
                delta = delta.checked_sub(k)?;
                cur = prev;
            }
            _ => return None,
        }
    }
    None
}

fn loop_body(p: &Program, header: usize, latch: usize) -> HashSet<usize> {
    let mut body = HashSet::from([header, latch]);
    let mut wl = vec![latch];
    while let Some(b) = wl.pop() {
        if b == header {
            continue;
        }
        for &pr in &p.blocks[b].preds {
            if body.insert(pr) {
                wl.push(pr);
            }
        }
    }
    body
}

/// Identifies loop header block indices whose scalar counter comparison and back-edge induction
/// prove finite termination within [`MAX_STATIC_TRIPS`] without `LOOP_LIMIT`.
pub(super) fn counted_loops(p: &Program, rpo: &[usize]) -> HashSet<usize> {
    let mut def: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for ph in &blk.phis {
            def.insert(ph.value, (b, None));
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, Some(ii)));
            }
        }
    }

    let mut backedges_by_hdr: HashMap<usize, Vec<usize>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        for s in blk.exit.successors() {
            if s < p.blocks.len() && rpo[s] <= rpo[b] {
                backedges_by_hdr.entry(s).or_default().push(b);
            }
        }
    }

    let mut result = HashSet::new();
    for (header, latches) in backedges_by_hdr {
        if latches.len() != 1 {
            continue;
        }
        let latch = latches[0];
        let body = loop_body(p, header, latch);
        let Exit::Branch { taken, not_taken } = p.blocks[latch].exit else {
            continue;
        };
        let taken_is_back = taken == header && !body.contains(&not_taken);
        let fall_is_back = not_taken == header && !body.contains(&taken);
        if !taken_is_back && !fall_is_back {
            continue;
        }
        let Some(br_inst) = p.blocks[latch].insts.last() else {
            continue;
        };
        let br_on_scc1 = match br_inst.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => continue,
        };
        let continue_on_scc1 = taken_is_back == br_on_scc1;

        let Some(cmp_inst) = p.blocks[latch]
            .insts
            .iter()
            .rev()
            .find(|i| i.writes.iter().any(|&(r, _)| r == Reg::Scc))
        else {
            continue;
        };
        let cname = cmp_inst.name();
        let Some(op_str) = cname.strip_prefix("s_cmp_").or_else(|| cname.strip_prefix("s_cmpk_")) else {
            continue;
        };
        let Some(mut cmp) = CmpKind::from_op(op_str) else {
            continue;
        };
        let Fields::Sop { src, imm, .. } = &cmp_inst.fields else {
            continue;
        };
        let (cnt_val, bound) = if cname.starts_with("s_cmpk_") {
            let Some(v) = src.first().and_then(|o| operand_value(cmp_inst, o)) else {
                continue;
            };
            let Some(b) = operand_const(&Operand::Literal(0), op_str.ends_with("_i32"), *imm) else {
                continue;
            };
            (v, b)
        } else {
            let (Some(o0), Some(o1)) = (src.first(), src.get(1)) else {
                continue;
            };
            if let (Some(v), Some(b)) = (operand_value(cmp_inst, o0), operand_const(o1, false, None)) {
                (v, b)
            } else if let (Some(b), Some(v)) = (operand_const(o0, false, None), operand_value(cmp_inst, o1)) {
                cmp = cmp.flip_operands();
                (v, b)
            } else {
                continue;
            }
        };
        if !continue_on_scc1 {
            cmp = cmp.invert();
        }

        let Some((phi_idx, cmp_delta)) = trace_to_header_phi(p, &def, &body, header, cnt_val) else {
            continue;
        };
        let phi = &p.blocks[header].phis[phi_idx];
        let Some(latch_arg) = p.blocks[header]
            .preds
            .iter()
            .zip(&phi.args)
            .find_map(|(&pr, &av)| (pr == latch).then_some(av))
        else {
            continue;
        };
        let Some((back_phi_idx, latch_step)) = trace_to_header_phi(p, &def, &body, header, latch_arg) else {
            continue;
        };
        if back_phi_idx != phi_idx || latch_step == 0 {
            continue;
        }
        let Ok(step_u32) = i32::try_from(latch_step).map(|s| s as u32) else {
            continue;
        };
        let Ok(cmp_delta_u32) = i32::try_from(cmp_delta).map(|d| d as u32) else {
            continue;
        };

        let mut inits = Vec::new();
        let mut all_const = true;
        for (&pr, &av) in p.blocks[header].preds.iter().zip(&phi.args) {
            if rpo[pr] >= rpo[header] {
                continue;
            }
            if let Some(c) = resolve_const(p, &def, av, 0) {
                inits.push(c);
            } else {
                all_const = false;
                break;
            }
        }
        if !all_const || inits.is_empty() {
            continue;
        }
        let finite = inits.into_iter().all(|init| {
            let mut cur = init;
            for _ in 0..=MAX_STATIC_TRIPS {
                let tested = cur.wrapping_add(cmp_delta_u32);
                if !cmp.eval(tested, bound) {
                    return true;
                }
                cur = cur.wrapping_add(step_u32);
            }
            false
        });
        if finite {
            result.insert(header);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build_rpo(p: &Program) -> Vec<usize> {
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (n, b) in ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
            rpo[b] = n;
        }
        rpo
    }

    #[test]
    fn single_step_counted_loop_is_detected() {
        // s4 = 0; loop: s4 += 1; if s4 < 256 branch loop
        let words = [
            0xBE84_0380, // s_mov_b32 s4, 0
            // loop (header block):
            0xB784_0001, // s_addk_i32 s4, 1
            0xBF04_FF04, // s_cmp_lt_i32 s4, literal
            256,
            0xBF85_FFFC, // s_cbranch_scc1 -4 (back to s_addk_i32)
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).unwrap();
        let counted = counted_loops(&p, &build_rpo(&p));
        assert_eq!(counted.len(), 1);
    }

    #[test]
    fn multistep_unrolled_counted_loop_is_detected() {
        // s4 = 0; loop: s4 += 2; s4 += 2; if s4 < 1024 branch loop
        let words = [
            0xBE84_0380, // s_mov_b32 s4, 0
            // loop:
            0xB784_0002, // s_addk_i32 s4, 2
            0xB784_0002, // s_addk_i32 s4, 2
            0xBF04_FF04, // s_cmp_lt_i32 s4, literal
            1024,
            0xBF85_FFFB, // s_cbranch_scc1 -5
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).unwrap();
        let counted = counted_loops(&p, &build_rpo(&p));
        assert_eq!(counted.len(), 1);
    }

    #[test]
    fn nested_counted_loops_both_omit_loop_limit() {
        let words = [
            0xBE84_0380, // 0: s_mov_b32 s4, 0 (outer)
            // 1 outer header:
            0xBE85_0380, // 1: s_mov_b32 s5, 0 (inner init)
            // 2 inner header:
            0xB785_0001, // 2: s_addk_i32 s5, 1
            0xBF04_FF05, // 3: s_cmp_lt_i32 s5, 8
            8,
            0xBF85_FFFC, // 5: s_cbranch_scc1 inner(2): rel = 2 - 6 = -4 (0xFFFC)
            // outer latch:
            0xB784_0001, // 6: s_addk_i32 s4, 1
            0xBF04_FF04, // 7: s_cmp_lt_i32 s4, 4
            4,
            0xBF85_FFF7, // 9: s_cbranch_scc1 outer(1): rel = 1 - 10 = -9 (0xFFF7)
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).unwrap();
        let counted = counted_loops(&p, &build_rpo(&p));
        assert_eq!(counted.len(), 2);
    }

    #[test]
    fn non_constant_bound_or_step_keeps_loop_limit() {
        // s4 = 0; loop: s4 += 1; if s4 < s0 branch loop (s0 = dynamic bound)
        let words_dyn_bound = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0xB784_0001, // s_addk_i32 s4, 1
            0xBF04_0004, // s_cmp_lt_i32 s4, s0
            0xBF85_FFFD, // s_cbranch_scc1 -3
            S_ENDPGM,
        ];
        let code1: Vec<u8> = words_dyn_bound.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p1 = ir::build(&code1, false, 8).unwrap();
        assert!(counted_loops(&p1, &build_rpo(&p1)).is_empty());

        // s4 = 0; loop: s4 += s1; if s4 < 64 branch loop (s1 = dynamic step)
        let words_dyn_step = [
            0xBE84_0380, // s_mov_b32 s4, 0
            0x8004_0104, // s_add_u32 s4, s4, s1
            0xBF04_FF04, // s_cmp_lt_i32 s4, 64
            64,
            0xBF85_FFFC, // s_cbranch_scc1 -4
            S_ENDPGM,
        ];
        let code2: Vec<u8> = words_dyn_step.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p2 = ir::build(&code2, false, 8).unwrap();
        assert!(counted_loops(&p2, &build_rpo(&p2)).is_empty());
    }
}

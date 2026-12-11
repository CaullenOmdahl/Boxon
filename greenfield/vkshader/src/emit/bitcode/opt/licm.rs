//! [`LICM`](super::LICM): arithmetic whose operands a loop does not change
//! moves in front of the loop. Single-threaded over the `&mut Module`.
//!
//! Only arithmetic: no load, constant-buffer read, resource handle, wave,
//! quad or derivative operation ever moves. The audit of `#259` found
//! descriptor and constant-buffer values to be about half the scalar
//! registers still spilled; keeping one of those live over a loop costs more
//! than reading it again.

use super::super::{Attr, Bin, Module, Op, Term, TypeDef, V, for_each_operand};
use super::cfg::{Doms, loops};

/// Instructions moved out of one loop: each may be a register live over the
/// whole of it.
const MOST: usize = 16;

impl Module {
    /// Whether `i` may run where it did not (it cannot fault or be undefined
    /// behaviour for any operands) and is worth a register.
    fn speculable(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        // A condition kept over a loop is a lane mask: not worth it.
        if matches!(self.types[inst.ty.0 as usize], TypeDef::Int(1)) {
            return false;
        }
        match &inst.op {
            Op::Bin(op @ (Bin::UDiv | Bin::SDiv | Bin::URem), _, by) => {
                // The same codes are float division and remainder.
                matches!(
                    self.types[inst.ty.0 as usize],
                    TypeDef::Float | TypeDef::Double
                ) && *op == Bin::SDiv
                    || self.int_k(*by).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(..) | Op::Cast(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let f = &self.funcs[*f as usize];
                let math = [
                    "dx.op.unary",
                    "dx.op.binary",
                    "dx.op.tertiary",
                    "dx.op.legacyF",
                ]
                .iter()
                .any(|p| f.name.starts_with(p));
                // Opcodes 83 to 86 are the derivatives, `unary` by class.
                let derivative = args
                    .first()
                    .and_then(|&v| self.int_k(v))
                    .is_some_and(|(_, op)| (83..=86).contains(&op));
                f.attr == Some(Attr::ReadNone) && math && !derivative
            }
            _ => false,
        }
    }

    /// The block in front of `header` that alone enters the loop, made if the
    /// one edge into it comes from a branch.
    fn preheader(&mut self, outside: &[usize], header: usize) -> Option<usize> {
        let [p] = outside[..] else {
            return None;
        };
        if matches!(self.blocks[p].term, Some(Term::Br(_))) {
            return Some(p);
        }
        let new = self.new_block();
        self.terminate(new, Term::Br(header));
        self.blocks[p].term = match self.blocks[p].term {
            Some(Term::CondBr(c, t, f)) => {
                let pick = |x: usize| if x == header { new } else { x };
                Some(Term::CondBr(c, pick(t), pick(f)))
            }
            other => other,
        };
        for k in 0..self.blocks[header].phis.len() {
            let phi = self.blocks[header].phis[k];
            if let Op::Phi(inc) = &mut self.insts[phi as usize].op {
                for x in inc.iter_mut().filter(|x| x.1 == p) {
                    x.1 = new;
                }
            }
        }
        Some(new)
    }

    /// Moves invariant arithmetic out of every loop, innermost first, from
    /// the blocks every iteration runs, up to [`MOST`] instructions a loop.
    // INVARIANT (#261): arithmetic only, capped; a load, handle, wave or
    // derivative operation stays in its loop.
    pub(super) fn hoist_invariants(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        // A preheader is a new block: the analysis is made again after each
        // loop, by header.
        let tree = self.dominator_tree();
        let headers: Vec<usize> = loops(&tree, &Doms::new(&tree))
            .iter()
            .map(|l| l.header)
            .collect();
        for header in headers {
            let tree = self.dominator_tree();
            let doms = Doms::new(&tree);
            let Some(l) = loops(&tree, &doms).into_iter().find(|l| l.header == header) else {
                continue;
            };
            let mut inside = vec![false; self.insts.len()];
            for &b in tree.order.iter().filter(|&&b| l.body[b]) {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    inside[i as usize] = true;
                }
            }
            let mut moved: Vec<(usize, u32)> = Vec::new();
            let every = tree
                .order
                .iter()
                .copied()
                .filter(|&b| l.body[b] && l.latches.iter().all(|&c| doms.dominates(b, c)));
            for b in every {
                for &i in &self.blocks[b].body {
                    if moved.len() == MOST || !self.speculable(i) {
                        continue;
                    }
                    let mut invariant = true;
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(d) = v {
                            invariant &= !inside[d as usize];
                        }
                    });
                    if invariant {
                        inside[i as usize] = false;
                        moved.push((b, i));
                    }
                }
            }
            if moved.is_empty() {
                continue;
            }
            let outside: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !l.body[p])
                .collect();
            let Some(front) = self.preheader(&outside, header) else {
                continue;
            };
            for (b, i) in moved {
                self.blocks[b].body.retain(|&x| x != i);
                self.blocks[front].body.push(i);
            }
            changed = true;
        }
        changed
    }
}

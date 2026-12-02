//! LDS accumulators' starting values, stored by every thread at the start of a compute
//! program ([`lds_init_hoists`]).

use std::collections::BTreeMap;

use super::Lower;
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::StageIo;

/// The value an LDS dword must start with for the atomic `name` to accumulate into it (`min`
/// of everything with u32::MAX, `max` with 0, ...): `None` for an operation that is not such
/// an accumulation.
fn accumulator_identity(name: &str) -> Option<u32> {
    Some(match name.replace("_rtn", "").as_str() {
        "ds_min_u32" | "ds_and_b32" => u32::MAX,
        "ds_max_u32" | "ds_add_u32" | "ds_or_b32" | "ds_xor_b32" => 0,
        "ds_min_i32" => 0x7FFF_FFFF,
        "ds_max_i32" => 0x8000_0000,
        _ => return None,
    })
}

/// The LDS dwords (below `dwords`, the program's own) that the program initialises for
/// accumulation, with their starting value: a dword every write to which is a `ds_write_b32`
/// or `ds_write2_b32` of one constant at a constant address, and every atomic on which
/// accumulates with that constant as identity (at least one). The title's tile programs have
/// one thread of the group store the starting minimum and maximum (`if (all(tid == 0))`)
/// after the per-pixel early returns, and every thread then `ds_min_u32`/`ds_max_u32`s its
/// key in, with no barrier between (one console wave per group). When that thread has
/// returned early, the atomics combine with whatever LDS held before (on the console another
/// group's values, on the host anything) and the tile comes out wrong: the water's
/// flickering dark patches (5dc3b25986622949 and 6f225b641c5b0708, stores at 0x230 and 0x244).
///
/// Stored by every thread at the program's start as well (then a group barrier), before any
/// LDS access, the dwords hold their starting value whether or not that thread gets there.
/// That is exact: where the program's own store runs it stores the same value again before the
/// dword's first use in that order, and a read that would see the early store instead of a
/// later write of this group would have read memory this group never wrote (undefined).
/// Empty when any LDS write or atomic of the program has an address or (for a write) data that
/// is not a constant of its own block: the dwords it could touch are not known.
pub(in super::super) fn lds_init_hoists(p: &Program, dwords: u32) -> Vec<(u32, u32)> {
    // `x` at instruction `i` of `insts`: a constant set by a plain `v_mov_b32` before it in the
    // block, with EXEC unchanged since (so in every lane that runs `i`)
    let constant = |insts: &[Inst], i: usize, x: Value| -> Option<u32> {
        let d = insts[..i].iter().rposition(|j| j.writes.iter().any(|w| w.1 == x))?;
        let Fields::Valu(f) = &insts[d].fields else {
            return None;
        };
        let plain = insts[d].name() == "v_mov_b32"
            && f.abs == 0
            && f.neg == 0
            && !f.clamp
            && f.omod == 0
            && f.opsel == 0
            && f.sdwa.is_none()
            && f.dpp.is_none()
            && insts[d + 1..i]
                .iter()
                .all(|j| j.write(Reg::S(EXEC)).is_none() && j.write(Reg::S(EXEC + 1)).is_none());
        if !plain {
            return None;
        }
        match f.src.first()? {
            Operand::Const(c) => crate::resource::inline(*c),
            Operand::Literal(k) => Some(*k),
            _ => None,
        }
    };
    let operand = |insts: &[Inst], i: usize, o: Option<&Operand>| -> Option<u32> {
        let &Operand::Vector { reg, .. } = o? else {
            return None;
        };
        constant(insts, i, insts[i].read(Reg::V(reg))?)
    };
    // per dword: the values stored, the identities of the atomics
    let mut stores: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut atomics: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for block in &p.blocks {
        let insts = &block.insts;
        for (i, inst) in insts.iter().enumerate() {
            let Fields::Ds {
                addr,
                data,
                offset0,
                offset1,
                gds,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let name = inst.name();
            // `ds_swizzle` and `ds_(b)permute` move lanes' values and touch no LDS
            let lane_move = name.starts_with("ds_swizzle") || name.contains("permute");
            if *gds || lane_move || name.starts_with("ds_read") {
                continue;
            }
            let Some(base) = operand(insts, i, addr.as_ref()) else {
                return Vec::new();
            };
            let single = u32::from(*offset0) | u32::from(*offset1) << 8;
            let dword = |bytes: u32| base.wrapping_add(bytes) / 4;
            match name {
                "ds_write_b32" | "ds_write2_b32" => {
                    let at: &[u32] = if name == "ds_write_b32" {
                        &[single]
                    } else {
                        &[u32::from(*offset0) * 4, u32::from(*offset1) * 4]
                    };
                    for (n, &bytes) in at.iter().enumerate() {
                        let Some(k) = operand(insts, i, data.get(n)) else {
                            return Vec::new();
                        };
                        stores.entry(dword(bytes)).or_default().push(k);
                    }
                }
                _ => {
                    let Some(identity) = accumulator_identity(name) else {
                        return Vec::new();
                    };
                    atomics.entry(dword(single)).or_default().push(identity);
                }
            }
        }
    }
    stores
        .into_iter()
        .filter_map(|(dword, values)| {
            let k = values[0];
            let ids = atomics.get(&dword)?;
            (dword < dwords && values.iter().all(|&v| v == k) && ids.iter().all(|&v| v == k))
                .then_some((dword, k))
        })
        .collect()
}

impl<'a> Lower<'a> {
    /// The LDS dwords a compute program initialises for accumulation ([`lds_init_hoists`]),
    /// stored with their starting values by every thread first thing, then a group barrier:
    /// every thread of the group is still here, before any other LDS access.
    pub(super) fn hoist_lds_inits(&mut self) {
        // Compute programs only, as upstream: a mesh program's LDS also holds what the console
        // passes between its phases, and none of the title's 460 world mesh programs has the
        // pattern (port agent, 2026-11-27).
        let StageIo::Cs(cs) = self.x.native.io else {
            return;
        };
        let inits = lds_init_hoists(self.x.p, cs.lds_bytes() / 4);
        if inits.is_empty() {
            return;
        }
        let e = self.s.entry;
        let lds = self.s.lds();
        for (dword, value) in inits {
            let (at, k) = (self.s.m.i32(dword), self.s.m.i32(value));
            let ptr = self.s.m.element(e, lds, at);
            self.s.m.store(e, ptr, k);
        }
        self.group_sync(e);
    }
}

//! Loads of title memory by address that share one view over the title window.
//!
//! [`Lower::memory`] picks a view over the title window by an address's 2 GiB slice (a heap handle
//! with each lane's own index; [`Lower::memory_read`], which reads go through, first asks the host wave
//! for one slice under `BOXON_SHADER_OPT` bit 512, `opt::SLICE`, #228, and reads through one uniform
//! handle where every lane that runs agrees). Console code reads a node's fields with a run of
//! `global_load_dword* v, v[a:a+1], off offset:N` from one register pair; one handle per load gave
//! each its own waterfall loop on RADV (f22a76fc, the frame's costliest ray walker: 376 loops,
//! gpu-time.md "Title memory by address"). Here a run anchors one view at its minimum-offset load
//! (`min(off)`) and reads every load at that byte plus its non-negative offset difference `(off -
//! base_off)`. Because every title-memory slice view in `vkback/src/flatviews.rs` extends
//! `FLAT_VIEW_TAIL` (64 KiB) past its 2 GiB boundary (`FLAT_VIEW_BYTES = (1 << FLAT_SLICE_BITS) +
//! 64 KiB`), any load whose `[off - base_off, off - base_off + dwords * 4]` range fits inside
//! `FLAT_VIEW_TAIL` is guaranteed in-bounds of the anchor view and needs no cross-slice fixup
//! branch or extra `memory()` lookup. Any outlier past `FLAT_VIEW_TAIL` falls back to its own
//! guarded view load after all loads of the run, keeping the result identical per lane.

use super::{Attr, Bin, Lower, V, Why, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::NativeProgram;
use crate::resource::MEMORY;
use super::super::shader::{FLAT_SLICE_BITS, FLAT_VIEW_BYTES};

/// Overhang past each 2 GiB title-memory slice covered by its view (`64 KiB`).
// INVARIANT (#196): `vkback/src/flatviews.rs` maps every slice view with length
// `FLAT_VIEW_BYTES = (1 << FLAT_SLICE_BITS) + FLAT_VIEW_TAIL` (locked by `vkback/tests/policy.rs`),
// so any non-negative offset delta whose load ends within `FLAT_VIEW_TAIL` is guaranteed in-bounds
// of the anchor slice's view without a cross-slice fixup lookup.
const FLAT_VIEW_TAIL: u64 = FLAT_VIEW_BYTES - (1u64 << FLAT_SLICE_BITS);

/// Returns `true` when a load of `dwords` dwords at `off_delta` bytes from the run's anchor
/// (`min(off)`) fits completely inside the anchor view's `FLAT_VIEW_TAIL` (`64 KiB`) overhang.
fn fits_in_flat_view_tail(off_delta: i64, dwords: u8) -> bool {
    if off_delta < 0 {
        return false;
    }
    let end = (off_delta as u64).saturating_add(u64::from(dwords) * 4);
    end <= FLAT_VIEW_TAIL
}

/// Whether loads by address in `p` may go through the read-only binding of the views over title
/// memory (vkback writes both bindings of every view): the program never stores by address (no `global_store_*` or `global_atomic_*`; a program with a spilled user-data table,
/// the structure builder, also stores through its root views by address).
/// shortcut: a store through a descriptor (a UAV over title memory) followed by a load by address
/// of the same bytes in the same thread could be reordered by the host compiler; the 14 programs
/// that read by address only store results through typed UAVs and counters (gpu-3 census,
/// `<scratch>/gpu3/sh/native`). A census of every by-address program's UAV ranges against what it
/// walks would prove it.
pub(super) fn memory_reads_read_only(native: &NativeProgram, p: &Program) -> bool {
    !crate::spill::is_spilled(native)
        && !p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            let n = i.name();
            n.starts_with("global_store_") || n.starts_with("global_atomic_")
        })
}

/// Dwords of a `global_load_dword*`.
fn dwords(name: &str) -> Option<u8> {
    match name.strip_prefix("global_load_")? {
        "dword" => Some(1),
        "dwordx2" => Some(2),
        "dwordx3" => Some(3),
        "dwordx4" => Some(4),
        _ => None,
    }
}

/// A load by address in the shape a run takes: (address VGPR, offset, dwords, first result VGPR).
fn plain_load(inst: &Inst) -> Option<(u8, i32, u8, u8)> {
    let Fields::Flat {
        dst: Some(Operand::Vector { reg: dst, .. }),
        addr: Some(Operand::Vector { reg: addr, .. }),
        saddr,
        offset,
        lds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
        return None;
    }
    Some((*addr, i32::from(*offset), dwords(inst.name())?, *dst))
}

impl<'a> Lower<'a> {
    /// The loads by address that share the view of the one at `(b, i)`: it and the
    /// `global_load_*` right after it (only `s_nop` and waits between) that read the same values
    /// of the same kind of address register pair, under the same guard, outside whole-wave
    /// sections. Loads move up to the first one; nothing between them reads or writes memory.
    pub(super) fn flat_load_run(&self, b: usize, i: usize) -> Vec<usize> {
        let insts = &self.x.p.blocks[b].insts;
        let address = |inst: &Inst| {
            let (reg, ..) = plain_load(inst)?;
            Some((inst.read(Reg::V(reg))?, inst.read(Reg::V(reg + 1))?))
        };
        let Some(first) = address(&insts[i]) else {
            return vec![i];
        };
        let guard = self.x.st.guards[b][i];
        let sections = self.sections.get(&b);
        let mut run = vec![i];
        for (j, inst) in insts.iter().enumerate().skip(i + 1) {
            let name = inst.name();
            if name == "s_nop" || name.starts_with("s_waitcnt") {
                continue;
            }
            let member = address(inst) == Some(first)
                && self.scalar.get(&(b, j)).is_some_and(|a| a.param == MEMORY)
                && self.x.st.guards[b][j] == guard
                && sections.is_none_or(|s| !s.contains_key(&j));
            if !member {
                break;
            }
            run.push(j);
        }
        run
    }

    /// Lowers the run of loads `run` (in block `b`, [`Self::flat_load_run`]) at its first load:
    /// one view ([`Self::memory_loads`]), then each load's results written in order.
    pub(super) fn memory_load_run(&mut self, b: usize, run: &[usize]) -> Result<(), Why> {
        let insts: &'a [Inst] = &self.x.p.blocks[b].insts;
        let first = &insts[run[0]];
        let (areg, ..) = plain_load(first).ok_or("a global load")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = first.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let guard = self.effect_guard(b, run[0])?;
        let parts: Vec<(i32, u8)> = run
            .iter()
            .map(|&j| plain_load(&insts[j]).map(|(_, off, n, _)| (off, n)).ok_or("a global load"))
            .collect::<Result<_, _>>()?;
        for &j in &run[1..] {
            self.flat_done.insert((b, j));
        }
        let words = self.memory_loads(lo, hi, &parts, guard);
        for (&j, words) in run.iter().zip(words) {
            let inst = &insts[j];
            let (.., dst) = plain_load(inst).ok_or("a global load")?;
            for (k, x) in words.into_iter().enumerate() {
                self.write(inst, Reg::V(dst + k as u8), x, guard);
            }
        }
        Ok(())
    }

    /// Loads of `n` dwords each at title address `lo`, `hi` plus `off`, for each `(off, n)` of
    /// `parts`, through one view anchored at the minimum-offset part's address: every part reads at
    /// that byte plus `(off - base_off)`, all in one block; only parts whose offset range exceeds
    /// `FLAT_VIEW_TAIL` (64 KiB) emit a cross-slice fixup through their own view after all loads of
    /// the run. `guard`: the lanes that run, for the past-the-window count. Goes on in another
    /// block when any part requires a fixup.
    pub(super) fn memory_loads(&mut self, lo: V, hi: V, parts: &[(i32, u8)], guard: Option<V>) -> Vec<Vec<V>> {
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        let load = |l: &mut Self, h: V, byte: V, n: u8| -> Vec<V> {
            let c = l.cur;
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[h, byte, iu, mask, align]);
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, u32::from(k));
                    l.as_int(x)
                })
                .collect()
        };
        let base_off = parts.iter().map(|&(off, _)| off).min().unwrap_or(0);
        let (lo0, hi0) = self.address_plus(lo, hi, base_off);
        self.memory_shared += parts.len() as u32 - 1;
        // Every part of the run through the anchor's view, in each arm of the read.
        // INVARIANT (#228): the loads are made inside `memory_read`'s arms, not after it from a
        // handle it returns (dxil-spirv aborts on a phi of handles), and `load` takes `l.cur`.
        let flat = self.memory_read(lo0, hi0, guard, &mut |l, h, byte| {
            let mut dwords = Vec::new();
            for &(off, n) in parts {
                let delta = i64::from(off) - i64::from(base_off);
                let byte = if delta == 0 {
                    byte
                } else {
                    let d = l.s.m.i32(delta as u32);
                    l.s.m.bin(l.cur, Bin::Add, byte, d)
                };
                dwords.extend(load(l, h, byte, n));
            }
            dwords
        });
        let mut at = 0;
        let mut words = Vec::with_capacity(parts.len());
        let mut need_fixup = Vec::new();
        for (k, &(off, n)) in parts.iter().enumerate() {
            let delta = i64::from(off) - i64::from(base_off);
            words.push(flat[at..at + usize::from(n)].to_vec());
            at += usize::from(n);
            if !fits_in_flat_view_tail(delta, n) {
                need_fixup.push((k, off, n));
            }
        }
        if need_fixup.is_empty() {
            return words;
        }
        let mask = self.s.m.i32((1 << FLAT_SLICE_BITS) - 1);
        let within = self.s.m.bin(self.cur, Bin::And, lo0, mask);
        for (k, off, n) in need_fixup {
            let delta = i64::from(off) - i64::from(base_off);
            if delta >= (1i64 << FLAT_SLICE_BITS) {
                let (lo_k, hi_k) = self.address_plus(lo, hi, off);
                words[k] = self.memory_read(lo_k, hi_k, guard, &mut |l, h, byte| load(l, h, byte, n));
                continue;
            }
            // Off the anchor part's slice: within + delta is 2 GiB or more.
            let c = self.cur;
            let kd = self.s.m.i32(delta as u32);
            let at = self.s.m.bin(c, Bin::Add, within, kd);
            let slice = self.s.m.i32(1 << FLAT_SLICE_BITS);
            let off_page = self.s.m.cmp(c, pred::IUGE, at, slice);
            let fix = self.begin_guarded(Some(off_page));
            let (lo_k, hi_k) = self.address_plus(lo, hi, off);
            let own = self.memory_read(lo_k, hi_k, guard, &mut |l, h, byte| load(l, h, byte, n));
            let pairs: Vec<(V, V)> = own.into_iter().zip(words[k].iter().copied()).collect();
            words[k] = self.end_guarded(fix, &pairs);
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::fits_in_flat_view_tail;

    #[test]
    fn fits_in_flat_view_tail_checks_64k_overhang_bounds() {
        assert!(fits_in_flat_view_tail(0, 4));
        assert!(fits_in_flat_view_tail(65_532, 1));
        assert!(!fits_in_flat_view_tail(65_536, 1));
        assert!(fits_in_flat_view_tail(65_520, 4));
        assert!(!fits_in_flat_view_tail(65_524, 4));
        assert!(!fits_in_flat_view_tail(-4, 1));
    }
}

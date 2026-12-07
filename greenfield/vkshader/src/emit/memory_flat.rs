//! Loads of title memory by address that share one view over the title window.
//!
//! [`Lower::memory`] picks a view over the title window by an address's 2 GiB slice (a heap handle
//! with each lane's own index). Console code reads a node's fields with a run of
//! `global_load_dword* v, v[a:a+1], off offset:N` from one register pair; one handle per load gave
//! each its own waterfall loop on RADV (f22a76fc, the frame's costliest ray walker: 376 loops,
//! gpu-time.md "Title memory by address"). Here a run takes one view at its first load's address
//! and reads every load at that byte plus its offset's difference. A lane whose load lies in
//! another slice than the first's takes that load again through its own view, exactly as before,
//! after all loads of the run: fix-ups between the loads would split them into one waterfall each
//! again (probe `<scratch>/gpu3/probe/ba` modes 10 and 11). Every lane reads the same bytes as with
//! one view per load: in the first load's slice, `(lo + off) & MASK` is `(lo + off0) & MASK + (off -
//! off0)`. (Since flatimpl a view reaches 64 KiB past its slice, so the fix-up is all but never
//! taken; it keeps the run exact at a slice's end.)

use super::{Attr, Bin, Lower, V, Why, pred};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg};
use crate::native::NativeProgram;
use crate::resource::MEMORY;
use super::super::shader::FLAT_SLICE_BITS;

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
    /// `parts`, through one view at the first part's address: every part at that byte plus its
    /// offset's difference, all in one block; then, for each later part, the lanes whose address
    /// lies in another slice than the first part's load it again through their own view (as
    /// [`Self::memory`] per part does). `guard`: the lanes that run, for the past-the-window count.
    /// Goes on in another block.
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
        let off0 = parts[0].0;
        let (lo0, hi0) = self.address_plus(lo, hi, off0);
        let (h, byte) = self.memory(lo0, hi0, guard, false);
        self.memory_shared += parts.len() as u32 - 1;
        let mut words = Vec::with_capacity(parts.len());
        for &(off, n) in parts {
            let byte = match off - off0 {
                0 => byte,
                d => {
                    let k = self.s.m.i32(d as u32);
                    self.s.m.bin(self.cur, Bin::Add, byte, k)
                }
            };
            words.push(load(self, h, byte, n));
        }
        let mask = self.s.m.i32((1 << FLAT_SLICE_BITS) - 1);
        let within = self.s.m.bin(self.cur, Bin::And, lo0, mask);
        let min_d = parts.iter().skip(1).map(|&(off, _)| off - off0).min().unwrap_or(0);
        let max_d = parts.iter().skip(1).map(|&(off, _)| off - off0).max().unwrap_or(0);
        if parts.len() > 2 && min_d >= 0 && max_d > 0 && (max_d as u64) < (1u64 << FLAT_SLICE_BITS) {
            // Single shared range check for wide SMEM (`s_load_dwordx8`/`x16`) and multi-part
            // flat runs: if the furthest part stays within the 2 GiB slice (+64 KiB view tail),
            // none of the parts cross, collapsing N separate fixup branches into one cold block.
            let c = self.cur;
            let limit = self.s.m.i32((1u32 << FLAT_SLICE_BITS) - max_d as u32);
            let crosses = self.s.m.cmp(c, pred::IUGE, within, limit);
            let fix = self.begin_guarded(Some(crosses));
            let mut pairs = Vec::new();
            let mut patched = Vec::new();
            for (k, &(off, n)) in parts.iter().enumerate().skip(1) {
                if off == off0 {
                    continue;
                }
                let (lo_k, hi_k) = self.address_plus(lo, hi, off);
                let (h_k, byte_k) = self.memory(lo_k, hi_k, guard, false);
                let own = load(self, h_k, byte_k, n);
                pairs.extend(own.into_iter().zip(words[k].iter().copied()));
                patched.push((k, usize::from(n)));
            }
            let merged = self.end_guarded(fix, &pairs);
            let mut it = merged.into_iter();
            for (k, count) in patched {
                words[k] = it.by_ref().take(count).collect();
            }
        } else {
            for (k, &(off, n)) in parts.iter().enumerate().skip(1) {
                let d = off - off0;
                if d == 0 {
                    continue;
                }
                // Off the first part's slice: the byte in it is below 0 (wraps) or 2 GiB and up.
                let c = self.cur;
                let kd = self.s.m.i32(d as u32);
                let at = self.s.m.bin(c, Bin::Add, within, kd);
                let slice = self.s.m.i32(1 << FLAT_SLICE_BITS);
                let off_page = self.s.m.cmp(c, pred::IUGE, at, slice);
                let fix = self.begin_guarded(Some(off_page));
                let (lo_k, hi_k) = self.address_plus(lo, hi, off);
                let (h_k, byte_k) = self.memory(lo_k, hi_k, guard, false);
                let own = load(self, h_k, byte_k, n);
                let pairs: Vec<(V, V)> = own.into_iter().zip(words[k].iter().copied()).collect();
                words[k] = self.end_guarded(fix, &pairs);
            }
        }
        words
    }
}

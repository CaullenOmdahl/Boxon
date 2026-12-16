//! Batched `ExecuteIndirect` argument clamps (obligation `O42`).
//!
//! Owner: the three clamp recorders (`live/execworker.rs`, `sync.rs`' `close_clamps` and
//! `close_epoch`). Threading: pure functions over a caller's own tape and scratch slice, no shared
//! state. Dataflow: every `ExecuteIndirect` queues one 32-byte clamp record (`clamp.comp`'s push
//! constants: source address, destination address, kind, tag, count address); the records of one
//! hazard window are staged as a table in `scratch` and run by **one**
//! `vkCmdDispatch(ceil(n / 64), 1, 1)` of `clamp.comp`'s table mode (`kind` bit 32, `tag` = `n`),
//! one invocation a record.
//!
//! What this module adds over the table dispatch that `close_clamps` already emitted: the clamp
//! *site*. A site is the clamp dispatch recorded **inside the command buffer that holds the
//! indirect ops** (bind, push, dispatch, one compute-to-indirect barrier) instead of a prologue
//! command buffer of its own plus a new body command buffer. The first record of a window is
//! written into the site as a single-record dispatch (`n == 1` needs no patching: the usual case,
//! `~1.1` clamps a prologue in a playtest log); a later record of the same window turns the site
//! into a table dispatch by patching its push constants and group count when the window closes
//! ([`close_site`]). So a window costs no command-buffer split and one dispatch, however many
//! clamps it holds.
//!
//! INVARIANT (O42): a window is exactly what a prologue was: it closes at every epoch barrier, at
//! a WAR barrier, at the end of the list and when a prior shader write of the epoch overlaps an
//! indirect op's argument or count range (the caller flushes, orders the write before the next
//! clamp with a `SHADER_WRITE -> COMPUTE_SHADER` barrier, and opens a new site). Batching never
//! moves a clamp across any of these points, because D3D12 makes the arguments final at the epoch
//! barrier and not before. A site written by [`open_site`] is complete as it stands (its first
//! record is in its push constants), so a window that is never closed still runs a valid clamp.
//!
//! INVARIANT (O42): the table lives in `scratch` at `(SCRATCH_SLOTS + head) * 32`, slots
//! `[head, head + n)` of the list's reserved `clamp_head` range (`execpar.rs` reserves one slot per
//! `ExecuteIndirect` of the list, so a table never overlaps another list's), and a window never
//! holds more than [`MAX_BATCH`] records.

use crate::tape::{Op, TapeData};
use ash::vk;

/// `clamp.comp`'s `local_size_x`: records a workgroup of the table dispatch covers.
pub(crate) const GROUP: usize = 64;
/// `clamp.comp`'s table mode flag in the push constants' `kind` word.
pub(crate) const TABLE_KIND: u32 = 32;
/// Records a window may queue before it must close: one table fits `scratch`'s clamp-job ring.
pub(crate) const MAX_BATCH: usize = crate::SCRATCH_SLOTS as usize;
/// Bytes of a clamp record and of the push constants that carry it (`clamp.comp`'s `P`).
pub(crate) const REC: usize = 32;

/// `VKB_BATCH_CLAMP=0` records the clamp of every window in a prologue command buffer of its own
/// again (the layout before O42); anything else, the default, records it in the body.
///
/// Owner: O42. Reason: A/B for the command-buffer split and the table dispatch that replaced it.
/// Removal: once the live A/B on a series-x scene has decided it (then the prologue-CB path of
/// `execworker.rs` `open_prologue_cb` and its tests go).
pub(crate) fn enabled() -> bool {
    !matches!(crate::envc!("VKB_BATCH_CLAMP"), Ok("0"))
}

/// Workgroups of the table dispatch for `n` records.
#[inline]
pub(crate) fn groups(n: usize) -> u32 {
    n.div_ceil(GROUP) as u32
}

/// Push constants of a table dispatch: the table's address and its record count in `tag`.
pub(crate) fn table_push(table_addr: u64, n: u32) -> [u8; REC] {
    let mut pc = [0u8; REC];
    pc[..8].copy_from_slice(&table_addr.to_le_bytes());
    pc[16..20].copy_from_slice(&TABLE_KIND.to_le_bytes());
    pc[20..24].copy_from_slice(&n.to_le_bytes());
    pc
}

/// How a window's records run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// One record, as its own push constants: `Dispatch(1, 1, 1)`.
    One([u8; REC]),
    /// A table of `n` records at the push constants' address: `Dispatch(ceil(n / 64), 1, 1)`.
    Table { push: [u8; REC], n: u32 },
    /// No table to stage into: one single-record dispatch each (the fallback of the serial recorder).
    Each(usize),
}

impl Plan {
    /// Dispatches the plan costs.
    pub(crate) fn dispatches(&self) -> usize {
        match self {
            Plan::One(_) | Plan::Table { .. } => 1,
            Plan::Each(n) => *n,
        }
    }
}

/// Where a window's table goes: `scratch`'s mapping, its device address and the next free slot of
/// the list's `clamp_head` range.
#[derive(Clone, Copy)]
pub(crate) struct TableDst {
    pub ptr: *mut u8,
    pub addr: u64,
    pub head: u64,
}

/// Stages `records` for one dispatch: a single record runs as it is, two or more are copied to a
/// table at `dst` (the caller then advances its head by `n`). `None` when `records` is empty.
///
/// # Safety
/// `dst.ptr` must map `scratch` (`2 * SCRATCH_SLOTS * 32` bytes) and `dst.head + records.len()`
/// must not pass `SCRATCH_SLOTS`.
pub(crate) unsafe fn stage(records: &[[u8; REC]], dst: Option<TableDst>) -> Option<Plan> {
    match records.len() {
        0 => None,
        1 => Some(Plan::One(records[0])),
        n => {
            let Some(d) = dst.filter(|d| n <= MAX_BATCH && d.head + n as u64 <= crate::SCRATCH_SLOTS) else {
                return Some(Plan::Each(n));
            };
            let off = (crate::SCRATCH_SLOTS + d.head) * REC as u64;
            unsafe { std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), d.ptr.add(off as usize), n * REC) };
            Some(Plan::Table { push: table_push(d.addr + off, n as u32), n: n as u32 })
        }
    }
}

/// A clamp site recorded in a tape: where [`close_site`] patches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Site {
    /// Index of the tape (`ListOut::cbs`) the site is in.
    pub cb: usize,
    /// Index of the site's `Op::Push` and the offset of its bytes in `TapeData::bytes`.
    pub push_op: usize,
    pub push_at: u32,
    /// Index of the site's `Op::Dispatch`.
    pub dispatch_op: usize,
}

/// The compute-to-indirect barrier that makes a clamp's writes visible to the indirect reads of the
/// ops after it. When `dgc` is true (`#468`), also orders `clamp.comp` writes into DGC token-stream
/// slots against `COMMAND_PREPROCESS_BIT_EXT / COMMAND_PREPROCESS_READ_BIT_EXT` outside the render pass.
pub(crate) fn clamp_barrier_for(dgc: bool) -> vk::MemoryBarrier2<'static> {
    let mut dst_stage = vk::PipelineStageFlags2::DRAW_INDIRECT;
    let mut dst_access = vk::AccessFlags2::INDIRECT_COMMAND_READ;
    if dgc {
        dst_stage |= vk::PipelineStageFlags2::from_raw(crate::dgc::STAGE_2_COMMAND_PREPROCESS_EXT);
        dst_access |= vk::AccessFlags2::from_raw(crate::dgc::ACCESS_2_COMMAND_PREPROCESS_READ_EXT);
    }
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
}

/// Default compute-to-indirect barrier (`dgc = false`).
#[allow(dead_code)]
pub(crate) fn clamp_barrier() -> vk::MemoryBarrier2<'static> {
    clamp_barrier_for(false)
}

/// Records a clamp site at the end of `t` holding `first`: bind the clamp pipeline, push the
/// record, `Dispatch(1, 1, 1)`, the clamp barrier (inside a label when `labels`). The caller has
/// ended the open render pass and forgets the bound pipeline and descriptors (the site rebinds a
/// compute pipeline of another layout).
pub(crate) fn open_site_for(
    t: &mut TapeData,
    cb: usize,
    pipe: vk::Pipeline,
    layout: vk::PipelineLayout,
    labels: bool,
    dgc: bool,
    first: &[u8; REC],
) -> Site {
    if labels {
        t.push_bytes(c"sync: clamp_prologue".to_bytes_with_nul(), |at, len| Op::BeginLabel { at, len, color: [0.95, 0.55, 0.15, 1.0] });
    }
    t.push(Op::BindPipeline(vk::PipelineBindPoint::COMPUTE, pipe));
    let push_at = t.bytes.len() as u32;
    let push_op = t.ops.len();
    t.push_bytes(first, |at, len| Op::Push { layout, stages: vk::ShaderStageFlags::COMPUTE, offset: 0, at, len });
    let dispatch_op = t.ops.len();
    t.push(Op::Dispatch(1, 1, 1));
    t.mem_barrier2(clamp_barrier_for(dgc));
    if labels {
        t.push(Op::EndLabel);
    }
    Site { cb, push_op, push_at, dispatch_op }
}

/// Convenience wrapper for [`open_site_for`] with `dgc = false`.
#[cfg(test)]
pub(crate) fn open_site(t: &mut TapeData, cb: usize, pipe: vk::Pipeline, layout: vk::PipelineLayout, labels: bool, first: &[u8; REC]) -> Site {
    open_site_for(t, cb, pipe, layout, labels, false, first)
}

/// Closes a window: a table plan turns the site into the table dispatch (the group count and the
/// push constants are patched in place; a one-record window needs nothing).
///
/// Panics (debug) if `plan` is [`Plan::Each`]: a site cannot grow more dispatches.
pub(crate) fn close_site(t: &mut TapeData, s: &Site, plan: &Plan) {
    match plan {
        Plan::One(_) => {}
        Plan::Table { push, n } => {
            debug_assert!(matches!(t.ops[s.dispatch_op], Op::Dispatch(1, 1, 1)) && matches!(t.ops[s.push_op], Op::Push { len, .. } if len as usize == REC));
            t.bytes[s.push_at as usize..s.push_at as usize + REC].copy_from_slice(push);
            t.ops[s.dispatch_op] = Op::Dispatch(groups(*n as usize), 1, 1);
        }
        Plan::Each(_) => debug_assert!(false, "a site cannot run its records one by one"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table mode of `clamp.comp` as the CPU reads it (`clamp.comp` `main`, `(raw_kind & 32u) != 0`):
    /// the record invocation `idx` of a table dispatch runs, or `None` for an invocation past `n`.
    /// Words 0-1 source, 2-3 destination, 4 kind, 5 tag, 6-7 count address.
    fn table_record(table: &[u32], idx: u32, n: u32) -> Option<[u64; 3]> {
        if idx >= n {
            return None;
        }
        let o = idx as usize * 8;
        let a = |lo: usize| u64::from(table[o + lo]) | u64::from(table[o + lo + 1]) << 32;
        Some([a(0), a(2), u64::from(table[o + 4]) | u64::from(table[o + 5]) << 32])
    }

    fn rec(src: u64, dst: u64, kind: u32, tag: u32, cnt: u64) -> [u8; REC] {
        let mut pc = [0u8; REC];
        pc[..8].copy_from_slice(&src.to_le_bytes());
        pc[8..16].copy_from_slice(&dst.to_le_bytes());
        pc[16..20].copy_from_slice(&kind.to_le_bytes());
        pc[20..24].copy_from_slice(&tag.to_le_bytes());
        pc[24..32].copy_from_slice(&cnt.to_le_bytes());
        pc
    }

    fn scratch() -> Vec<u8> {
        vec![0u8; 2 * crate::SCRATCH_SLOTS as usize * REC]
    }

    #[test]
    fn groups_round_up_to_sixty_four_records() {
        for (n, g) in [(1, 1), (2, 1), (63, 1), (64, 1), (65, 2), (128, 2), (129, 3), (4259, 67), (MAX_BATCH, 1024)] {
            assert_eq!(groups(n), g, "{n} records");
        }
    }

    #[test]
    fn many_clamps_are_one_dispatch_of_n_over_64_groups() {
        let mut mem = scratch();
        let ptr = mem.as_mut_ptr();
        for n in [2usize, 3, 63, 64, 65, 1000, 4259] {
            let recs: Vec<[u8; REC]> = (0..n).map(|i| rec(0x1000 + i as u64 * 32, 0x9000 + i as u64 * 32, (i % 4) as u32, i as u32 + 1, 0)).collect();
            let plan = unsafe { stage(&recs, Some(TableDst { ptr, addr: 0xAA00_0000, head: 7 })) }.unwrap();
            assert_eq!(plan.dispatches(), 1, "{n} clamps must be one dispatch");
            let Plan::Table { push, n: pn } = plan else { panic!("{n} records are a table") };
            assert_eq!(pn as usize, n);
            // The push constants name the table and carry the count in `tag` with the table flag in `kind`.
            assert_eq!(u64::from_le_bytes(push[..8].try_into().unwrap()), 0xAA00_0000 + (crate::SCRATCH_SLOTS + 7) * 32);
            assert_eq!(u32::from_le_bytes(push[16..20].try_into().unwrap()), TABLE_KIND);
            assert_eq!(u32::from_le_bytes(push[20..24].try_into().unwrap()), n as u32);
        }
    }

    #[test]
    fn a_table_dispatch_visits_every_record_once_with_the_single_record_bytes() {
        // Byte-for-byte: what each invocation decodes from the table is what the record's own
        // single dispatch would have read from its push constants (the shader reads both with the
        // same fields), for every kind, with and without a count buffer.
        let mut mem = scratch();
        let ptr = mem.as_mut_ptr();
        let recs: Vec<[u8; REC]> = (0..200u32)
            .map(|i| rec(0x10_0000_0000 + u64::from(i) * 20, 0x20_0000_0000 + u64::from(i) * 32, i % 4, i + 1, if i.is_multiple_of(3) { 0x30_0000_0000 + u64::from(i) * 4 } else { 0 }))
            .collect();
        let Some(Plan::Table { n, push }) = (unsafe { stage(&recs, Some(TableDst { ptr, addr: 0x4000, head: 0 })) }) else { panic!("a table") };
        let off = (crate::SCRATCH_SLOTS * 32) as usize;
        let words: Vec<u32> = mem[off..off + 200 * 32].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        assert_eq!(u64::from_le_bytes(push[..8].try_into().unwrap()), 0x4000 + off as u64);
        let mut seen = vec![0u32; recs.len()];
        for idx in 0..groups(n as usize) * GROUP as u32 {
            let Some([src, dst, kind_tag]) = table_record(&words, idx, n) else {
                assert!(idx >= n, "an invocation under n must run");
                continue;
            };
            let r = &recs[idx as usize];
            assert_eq!(src, u64::from_le_bytes(r[..8].try_into().unwrap()));
            assert_eq!(dst, u64::from_le_bytes(r[8..16].try_into().unwrap()));
            assert_eq!(kind_tag, u64::from_le_bytes(r[16..24].try_into().unwrap()));
            let w = &words[idx as usize * 8..idx as usize * 8 + 8];
            assert_eq!(u64::from(w[6]) | u64::from(w[7]) << 32, u64::from_le_bytes(r[24..32].try_into().unwrap()), "count address {idx}");
            seen[idx as usize] += 1;
        }
        assert!(seen.iter().all(|&s| s == 1), "every record runs exactly once");
    }

    #[test]
    fn a_single_record_is_not_staged() {
        let r = rec(1, 2, 2, 3, 4);
        assert_eq!(unsafe { stage(&[r], None) }, Some(Plan::One(r)));
        assert_eq!(unsafe { stage(&[], None) }, None);
    }

    #[test]
    fn without_a_table_or_past_the_ring_records_run_one_by_one() {
        let recs = vec![rec(1, 2, 0, 1, 0); 5];
        assert_eq!(unsafe { stage(&recs, None) }, Some(Plan::Each(5)));
        let mut mem = scratch();
        let d = TableDst { ptr: mem.as_mut_ptr(), addr: 0, head: crate::SCRATCH_SLOTS - 4 };
        assert_eq!(unsafe { stage(&recs, Some(d)) }, Some(Plan::Each(5)), "no room left in the ring");
    }

    #[test]
    fn the_shader_still_reads_the_table_the_way_this_module_writes_it() {
        // The contract between the CPU and `clamp.comp`: if the shader's table decode moves, this
        // module's layout (and `table_record`) must move with it.
        let src = include_str!("../shaders/clamp.comp");
        for needle in [
            "layout(local_size_x = 64) in;",
            "if ((raw_kind & 32u) != 0u) {",
            "if (idx >= tag) return;",
            "uint o = idx * 8u;",
            "src = Words(packUint2x32(uvec2(p.src.w[o], p.src.w[o + 1u])));",
            "dst = Words(packUint2x32(uvec2(p.src.w[o + 2u], p.src.w[o + 3u])));",
            "raw_kind = p.src.w[o + 4u];",
            "tag = p.src.w[o + 5u];",
            "cnt = Words(packUint2x32(uvec2(p.src.w[o + 6u], p.src.w[o + 7u])));",
            "layout(push_constant) uniform P { Words src; Words dst; uint kind; uint tag; Words cnt; } p;",
        ] {
            assert!(src.contains(needle), "clamp.comp no longer has `{needle}`");
        }
        assert_eq!(GROUP, 64);
        assert_eq!(TABLE_KIND, 32);
    }

    fn site_tape(first: &[u8; REC]) -> (TapeData, Site) {
        let mut t = TapeData { ops: vec![Op::EndRendering], bytes: vec![0xEE; 5] };
        let s = open_site(&mut t, 3, vk::Pipeline::null(), vk::PipelineLayout::null(), false, first);
        (t, s)
    }

    #[test]
    fn an_open_site_is_a_complete_single_clamp_in_the_same_tape() {
        let first = rec(0x11, 0x22, 2, 9, 0x33);
        let (t, s) = site_tape(&first);
        assert_eq!(s.cb, 3);
        assert!(matches!(t.ops[0], Op::EndRendering));
        assert!(matches!(t.ops[1], Op::BindPipeline(vk::PipelineBindPoint::COMPUTE, _)));
        assert!(matches!(t.ops[s.push_op], Op::Push { stages, offset: 0, len, .. } if stages == vk::ShaderStageFlags::COMPUTE && len as usize == REC));
        assert!(matches!(t.ops[s.dispatch_op], Op::Dispatch(1, 1, 1)));
        let Op::MemBarrier2(b) = t.ops[s.dispatch_op + 1] else { panic!("the clamp barrier follows the dispatch") };
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.dst_stage_mask, vk::PipelineStageFlags2::DRAW_INDIRECT);
        assert_eq!(b.dst_access_mask, vk::AccessFlags2::INDIRECT_COMMAND_READ);
        assert_eq!(&t.bytes[s.push_at as usize..][..REC], &first);
        assert_eq!(s.push_at, 5, "bytes already in the tape are left alone");
    }

    #[test]
    fn closing_a_window_of_many_patches_one_dispatch_and_its_push() {
        let first = rec(0x11, 0x22, 2, 1, 0);
        let (mut t, s) = site_tape(&first);
        let ops_before = t.ops.len();
        let tbl = Plan::Table { push: table_push(0xBEEF_0000, 130), n: 130 };
        close_site(&mut t, &s, &tbl);
        assert_eq!(t.ops.len(), ops_before, "patching adds no op");
        assert!(matches!(t.ops[s.dispatch_op], Op::Dispatch(3, 1, 1)), "ceil(130 / 64)");
        assert_eq!(&t.bytes[s.push_at as usize..][..REC], &table_push(0xBEEF_0000, 130));
        assert_eq!(t.ops.iter().filter(|o| matches!(o, Op::Dispatch(..))).count(), 1);
        assert_eq!(&t.bytes[..5], &[0xEE; 5]);
    }

    #[test]
    fn closing_a_window_of_one_leaves_the_site_as_opened() {
        let first = rec(0x11, 0x22, 2, 1, 0);
        let (mut t, s) = site_tape(&first);
        let before = (t.ops.len(), t.bytes.clone());
        close_site(&mut t, &s, &Plan::One(first));
        assert_eq!((t.ops.len(), t.bytes.clone()), before);
        assert!(matches!(t.ops[s.dispatch_op], Op::Dispatch(1, 1, 1)));
    }

    #[test]
    fn labels_wrap_the_site_and_do_not_move_the_patch_points() {
        let mut t = TapeData::default();
        let s = open_site(&mut t, 0, vk::Pipeline::null(), vk::PipelineLayout::null(), true, &[0; REC]);
        assert!(matches!(t.ops.first(), Some(Op::BeginLabel { .. })));
        assert!(matches!(t.ops.last(), Some(Op::EndLabel)));
        close_site(&mut t, &s, &Plan::Table { push: table_push(1, 65), n: 65 });
        assert!(matches!(t.ops[s.dispatch_op], Op::Dispatch(2, 1, 1)));
    }
}

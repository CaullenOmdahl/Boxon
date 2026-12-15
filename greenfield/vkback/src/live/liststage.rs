//! The list stage of a batch: what of the title's event stream only builds list recordings, split
//! from the renderer so it can run on a thread of its own (vkback-unix `decoder`).
//!
//! The title records its lists on its own threads; their calls and the slot and target records
//! they read arrive interleaved with everything else. Sorting them into per-list recordings
//! (`Rec`s: a copy of each call's arguments and slot reads) touches no backend state, yet it was
//! ~6.5 ms of the renderer's ~48 ms on CPU a present in the settled cell (cpu-perf-1 prof1:
//! `event_inner` without `call_inner`, most of it copies and the allocator). `Decoder` does that
//! part: it keeps the pending slot and target records and the open and closed lists, and hands the
//! renderer a `Decoded` batch: the events it still has to act on, in stream order, each Execute
//! with the slots read before it and its lists' recordings as closed at that point of the stream.
//! The renderer therefore sees exactly the order it saw before; only who builds the recordings
//! changed. A handled batch goes back to the decoder (`reuse`), which frees or reuses its buffers:
//! what one thread allocates the same thread frees.
//!
//! Reference (rule 9): boxon-gpu-vk has no such stage, its lists are recorded into host lists on
//! the title's threads (host.rs `HostList`); vkd3d-proton likewise records on the caller's thread.
//! vkback replays the calls at Execute, so the recording is ours to build, and the title's
//! threads already deliver it in parallel.

use super::*;
use std::ops::Range;

#[derive(Clone, Copy, Default)]
struct SlotDedupeEntry {
    epoch: u32,
    addr: u64,
    words: [u32; 3],
}

/// Epoch-stamped open-addressing hash table for O(1) clearing of `(addr, words)` per list.
pub(super) struct SlotDedupeTable {
    entries: Vec<SlotDedupeEntry>,
    epoch: u32,
    len: usize,
}

impl Default for SlotDedupeTable {
    fn default() -> Self {
        Self::with_capacity(4096)
    }
}

impl SlotDedupeTable {
    fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(16).next_power_of_two();
        Self { entries: vec![SlotDedupeEntry::default(); cap], epoch: 1, len: 0 }
    }

    #[inline(always)]
    fn hash(addr: u64, words: [u32; 3]) -> usize {
        let mut h = addr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= u64::from(words[0]).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= (u64::from(words[1]) | (u64::from(words[2]) << 32)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 30;
        h as usize
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for e in &mut self.entries {
                e.epoch = 0;
            }
            self.epoch = 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = self.entries.len() * 2;
        let mask = new_cap - 1;
        let mut new_entries = vec![SlotDedupeEntry::default(); new_cap];
        let epoch = self.epoch;
        for e in &self.entries {
            if e.epoch == epoch {
                let mut i = Self::hash(e.addr, e.words) & mask;
                while new_entries[i].epoch == epoch {
                    i = (i + 1) & mask;
                }
                new_entries[i] = *e;
            }
        }
        self.entries = new_entries;
    }

    #[inline]
    pub(super) fn insert(&mut self, addr: u64, words: [u32; 3]) -> bool {
        if (self.len + 1) * 2 > self.entries.len() {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let epoch = self.epoch;
        let mut i = Self::hash(addr, words) & mask;
        loop {
            let e = &mut self.entries[i];
            if e.epoch != epoch {
                *e = SlotDedupeEntry { epoch, addr, words };
                self.len += 1;
                return true;
            }
            if e.addr == addr && e.words == words {
                return false;
            }
            i = (i + 1) & mask;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SyncStep {
    Draw,
    Dispatch,
    Clear,
    Copy,
    BarrierAlways,
    BarrierRrOnly,
    Indirect { sig: u64 },
    /// Indirect `DispatchMeshX` (`indirect != 0`): clamp (`INDIRECT_CLASS`) + mesh draw (`"op: draw"`).
    IndirectMesh,
    CondResolve { call_idx: u32 },
}

/// Closed list recording plus Stage 1 / wait / label metadata precomputed incrementally.
#[derive(Default)]
pub(super) struct ClosedList {
    pub(super) list_id: u64,
    pub(super) calls: Vec<Rec>,
    pub(super) args_buf: Vec<u8>,
    pub(super) slots_buf: Vec<SlotRead>,
    pub(super) targets_buf: Vec<(u64, [u8; TargetRecord::SIZE])>,
    pub(super) has_waits: bool,
    pub(super) wait_write_idxs: Vec<u32>,
    pub(super) label_writes: Vec<(u64, u64)>,
    pub(super) par_fb: u8,
    pub(super) max_seq: u64,
    pub(super) total_slots: u64,
    pub(super) n_indirects: u32,
    pub(super) has_deduped_slot: bool,
    pub(super) last_op_idx: Option<u32>,
    pub(super) slot_calls: Vec<u32>,
    pub(super) dedup_slots: Vec<SlotRead>,
    pub(super) pipes: Vec<(u64, u64, u8)>,
    pub(super) objs: Vec<(u64, u64)>,
    pub(super) ind_sigs: Vec<(u64, u64, bool)>,
    pub(super) special_calls: Vec<u32>,
    pub(super) sync_steps: Vec<SyncStep>,
    pub(super) root_tables: Vec<u64>,
}

impl std::ops::Deref for ClosedList {
    type Target = Vec<Rec>;
    #[inline]
    fn deref(&self) -> &Vec<Rec> {
        &self.calls
    }
}

#[inline]
fn add_pipe(pipes: &mut Vec<(u64, u64, u8)>, p: u64, seq: u64, flags: u8) {
    if p == 0 {
        return;
    }
    if let Some(last) = pipes.last_mut().filter(|x| x.0 == p) {
        last.1 = last.1.max(seq);
        last.2 |= flags;
        return;
    }
    if let Some(last) = pipes.iter_mut().find(|x| x.0 == p) {
        last.1 = last.1.max(seq);
        last.2 |= flags;
    } else {
        pipes.push((p, seq, flags));
    }
}

#[inline]
fn add_obj(objs: &mut Vec<(u64, u64)>, id: u64, seq: u64) {
    if id == 0 {
        return;
    }
    if let Some(prev) = objs.iter_mut().rev().take(8).find(|x| x.0 == id) {
        prev.1 = prev.1.max(seq);
    } else {
        objs.push((id, seq));
    }
}

#[inline]
fn push_sync(steps: &mut Vec<SyncStep>, s: SyncStep) {
    match (steps.last(), s) {
        (Some(SyncStep::Draw), SyncStep::Draw)
        | (Some(SyncStep::Dispatch), SyncStep::Dispatch)
        | (Some(SyncStep::BarrierAlways), SyncStep::BarrierAlways)
        | (Some(SyncStep::BarrierAlways), SyncStep::BarrierRrOnly)
        | (Some(SyncStep::BarrierRrOnly), SyncStep::BarrierRrOnly) => {}
        (Some(SyncStep::Indirect { sig: a }), SyncStep::Indirect { sig: b }) if *a == b => {}
        (Some(SyncStep::IndirectMesh), SyncStep::IndirectMesh) => {}
        (Some(SyncStep::BarrierRrOnly), SyncStep::BarrierAlways) => {
            *steps.last_mut().unwrap() = SyncStep::BarrierAlways;
        }
        _ => steps.push(s),
    }
}

struct OpenList {
    cl: ClosedList,
    cur_pipe: u64,
    cur_topo: u32,
}

impl ClosedList {
    #[inline(always)]
    pub(super) fn args(&self, c: &Rec) -> &[u8] {
        args_of(&self.args_buf, c)
    }

    #[inline(always)]
    pub(super) fn slots(&self, c: &Rec) -> &[SlotRead] {
        let start = c.slots_off as usize;
        &self.slots_buf[start..start + c.slots_len as usize]
    }

    #[inline(always)]
    pub(super) fn targets(&self, c: &Rec) -> &[(u64, [u8; TargetRecord::SIZE])] {
        let start = c.targets_off as usize;
        &self.targets_buf[start..start + c.targets_len as usize]
    }

    #[inline(always)]
    fn push_args(&mut self, args: &[u8]) -> (u32, u32) {
        if args.is_empty() {
            return (0, 0);
        }
        let off = self.args_buf.len() as u32;
        self.args_buf.extend_from_slice(args);
        (off, args.len() as u32)
    }

    #[inline(always)]
    fn push_slots(&mut self, slots: &[SlotRead]) -> (u32, u32) {
        if slots.is_empty() {
            return (0, 0);
        }
        let off = self.slots_buf.len() as u32;
        self.slots_buf.extend_from_slice(slots);
        (off, slots.len() as u32)
    }

    #[inline(always)]
    fn push_targets(&mut self, targets: &[(u64, [u8; TargetRecord::SIZE])]) -> (u32, u16) {
        if targets.is_empty() {
            return (0, 0);
        }
        let off = self.targets_buf.len() as u32;
        self.targets_buf.extend_from_slice(targets);
        (off, targets.len() as u16)
    }

    fn clear_for_reuse(&mut self) {
        self.list_id = 0;
        self.calls.clear();
        self.args_buf.clear();
        self.slots_buf.clear();
        self.targets_buf.clear();
        self.has_waits = false;
        self.wait_write_idxs.clear();
        self.label_writes.clear();
        self.par_fb = 0;
        self.max_seq = 0;
        self.total_slots = 0;
        self.n_indirects = 0;
        self.has_deduped_slot = false;
        self.last_op_idx = None;
        self.slot_calls.clear();
        self.dedup_slots.clear();
        self.pipes.clear();
        self.objs.clear();
        self.ind_sigs.clear();
        self.special_calls.clear();
        self.sync_steps.clear();
        self.root_tables.clear();
    }
}

impl OpenList {
    fn new(mut cl: ClosedList) -> Self {
        cl.clear_for_reuse();
        Self { cl, cur_pipe: 0, cur_topo: 0 }
    }

    #[inline]
    fn push_call(&mut self, e: Entry, cidx: u32, seq: u64, args: &[u8], slots_len: usize) {
        let cl = &mut self.cl;
        if seq > cl.max_seq {
            cl.max_seq = seq;
        }
        if slots_len > 0 {
            cl.total_slots += slots_len as u64;
            cl.slot_calls.push(cidx);
        }
        match e {
            Entry::Write32 => {
                cl.wait_write_idxs.push(cidx);
                let mut a = frame::rd::Rd::new(args);
                let (address, value) = (a.u64(), a.u32());
                if address != 0 {
                    cl.label_writes.push((address, u64::from(value)));
                }
            }
            Entry::Write64 => {
                cl.wait_write_idxs.push(cidx);
                let mut a = frame::rd::Rd::new(args);
                let (address, value, _a, b) = (a.u64(), a.u64(), a.u32(), a.u32());
                if b == 0 && address != 0 {
                    cl.label_writes.push((address, value));
                }
            }
            Entry::WaitValue | Entry::WaitValue64 => {
                cl.has_waits = true;
                cl.wait_write_idxs.push(cidx);
            }
            _ => {}
        }
        if cl.par_fb != 0 {
            return;
        }
        if cidx == 0 {
            let mut a0 = frame::rd::Rd::new(args);
            let _ = a0.u64();
            self.cur_pipe = a0.u64();
            add_pipe(&mut cl.pipes, self.cur_pipe, seq, 0);
            return;
        }
        match e {
            Entry::GraphicsTable | Entry::ComputeTable => {
                if args.len() >= 12 && cl.root_tables.len() < 256 {
                    let h = u64::from_le_bytes(args[4..12].try_into().unwrap());
                    if h != 0 && !cl.root_tables.iter().rev().take(8).any(|&x| x == h) {
                        cl.root_tables.push(h);
                    }
                }
            }
            Entry::GraphicsConstant
            | Entry::ComputeConstant | Entry::GraphicsView | Entry::ComputeView
            | Entry::StencilRef | Entry::DepthBounds | Entry::BlendFactor | Entry::IndexBuffer | Entry::SetShadingRate
            | Entry::SetQuadSampleMask
            | Entry::VertexBuffers | Entry::Viewports | Entry::Scissors | Entry::ListResetX
            | Entry::CopyResourceX | Entry::CopyTextureRegionX
            | Entry::WaitValue | Entry::WaitValue64
            | Entry::QueryMark | Entry::AllocateUpload => {}
            // INVARIANT (#214): `RSSetShadingRate` is list state with no resolution (a no-op here; the worker
            // sets `rec.shading_rate`), and `RSSetShadingRateImage` is a special call: Stage 1 resolves its
            // `R8_UINT` view (workers cannot create views). Neither may set `par_fb` (rule 7): the
            // parallel path records VRS exactly as the serial one, with zero new serial fallbacks.
            Entry::SetShadingRateImage => {
                let resource = frame::rd::Rd::new(args).u64();
                if resource != 0 {
                    add_obj(&mut cl.objs, resource, seq);
                }
                cl.special_calls.push(cidx);
            }
            Entry::Draw | Entry::DrawIndexed => {
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else {
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1 | if self.cur_topo == 17 { 2 } else { 0 });
                    push_sync(&mut cl.sync_steps, SyncStep::Draw);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::Dispatch => {
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else {
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1);
                    push_sync(&mut cl.sync_steps, SyncStep::Dispatch);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::DispatchMesh => {
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else {
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1);
                    push_sync(&mut cl.sync_steps, SyncStep::Draw);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::DispatchMeshX => {
                let mut a = frame::rd::Rd::new(args);
                let (_groups, _flags, indirect, _payload) = (a.u32(), a.u64(), a.u64(), a.u64());
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else if indirect != 0 {
                    // INVARIANT (#278): Stage 2 (`execworker::record_mesh_indirect`) consumes one
                    // clamp scratch slot and issues an indirect mesh draw (`INDIRECT_CLASS` +
                    // `"op: draw"`). Stage 1 must account for the pipeline, scratch slot, sync
                    // step, and op index so `execpar` never under-allocates `scratch_base` for
                    // subsequent lists or drops the indirect sync carry.
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1);
                    cl.n_indirects += 1;
                    push_sync(&mut cl.sync_steps, SyncStep::IndirectMesh);
                    cl.last_op_idx = Some(cidx);
                } else {
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1);
                    push_sync(&mut cl.sync_steps, SyncStep::Draw);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::DispatchX => {
                let Some((_x, _y, _z, flags)) = super::cmdstream::parse_dispatch_x_wire(args) else {
                    cl.par_fb = 4;
                    return;
                };
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else {
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1 | if flags & 0x20 != 0 { 4 } else { 0 });
                    push_sync(&mut cl.sync_steps, SyncStep::Dispatch);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::SetPipeline => {
                let mut a = frame::rd::Rd::new(args);
                self.cur_pipe = a.u64();
                add_pipe(&mut cl.pipes, self.cur_pipe, seq, 0);
            }
            Entry::Topology => {
                let mut a = frame::rd::Rd::new(args);
                self.cur_topo = a.u32();
            }
            Entry::GraphicsConstants | Entry::ComputeConstants => {
                let mut a = frame::rd::Rd::new(args);
                let (_slot, count) = (a.u32(), a.u32());
                let values = a.bytes().unwrap_or(&[]);
                if (count as usize).min(values.len() / 4) > 128 {
                    cl.par_fb = 1;
                }
            }
            Entry::Heaps => {
                let mut a = frame::rd::Rd::new(args);
                let _ = a.u32();
                let hb = a.bytes().unwrap_or(&[]);
                if hb.len() / 8 > 4 {
                    cl.par_fb = 1;
                } else {
                    for chunk in hb.as_chunks::<8>().0.iter() {
                        add_obj(&mut cl.objs, u64::from_le_bytes(*chunk), seq);
                    }
                }
            }
            Entry::Barrier => {
                let mut a = frame::rd::Rd::new(args);
                let _ = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                let (mut non_rr, mut rr_any) = (false, false);
                for chunk in b.as_chunks::<{ ResBarrier::SIZE }>().0.iter() {
                    let x = ResBarrier::parse_one(chunk);
                    match x {
                        ResBarrier::Transition { resource, .. } => {
                            add_obj(&mut cl.objs, resource, seq);
                            rr_any = true;
                            if crate::sync::res_barrier_needed(x, true) {
                                non_rr = true;
                            }
                        }
                        ResBarrier::Uav { resource } => {
                            add_obj(&mut cl.objs, resource, seq);
                            non_rr = true;
                        }
                        ResBarrier::Aliasing { before, after } => {
                            add_obj(&mut cl.objs, before, seq);
                            add_obj(&mut cl.objs, after, seq);
                            non_rr = true;
                        }
                        ResBarrier::Other(_) => non_rr = true,
                    }
                }
                if non_rr {
                    push_sync(&mut cl.sync_steps, SyncStep::BarrierAlways);
                } else if rr_any {
                    push_sync(&mut cl.sync_steps, SyncStep::BarrierRrOnly);
                }
            }
            Entry::BarrierGroups => push_sync(&mut cl.sync_steps, SyncStep::BarrierAlways),
            Entry::BarrierGroupsFull => {
                let mut has_31 = false;
                let (n, need) = crate::sync::scan_ebarrier_groups_raw(args, |id, is_present| {
                    add_obj(&mut cl.objs, id, seq);
                    if is_present {
                        has_31 = true;
                    }
                });
                if has_31 {
                    cl.special_calls.push(cidx);
                }
                // INVARIANT (#227): Only `EBarrierNeed::Memory` starts a full epoch barrier when
                // `skip_rr` is active (`None` and `WarOnly` preserve Stage 1 `since`/`pending` to
                // match `execworker.rs`), while `VKB_SYNC=title-all` treats `BarrierRrOnly` as full.
                match need {
                    crate::sync::EBarrierNeed::Memory => push_sync(&mut cl.sync_steps, SyncStep::BarrierAlways),
                    crate::sync::EBarrierNeed::None | crate::sync::EBarrierNeed::WarOnly { .. } => {
                        if n > 0 {
                            push_sync(&mut cl.sync_steps, SyncStep::BarrierRrOnly);
                        }
                    }
                }
            }
            Entry::Sync => push_sync(&mut cl.sync_steps, SyncStep::BarrierAlways),
            Entry::Targets => {
                let wt = super::cmdstream::parse_targets_wire(args);
                if wt.n > 8 || wt.hn > 8 {
                    cl.par_fb = 1;
                } else {
                    cl.special_calls.push(cidx);
                }
            }
            Entry::ClearRtv | Entry::ClearDsv => {
                let mut a = frame::rd::Rd::new(args);
                let _ = a.u64();
                if e == Entry::ClearRtv && a.bytes().unwrap_or(&[]).len() < 16 {
                    cl.par_fb = 1;
                } else {
                    cl.special_calls.push(cidx);
                    push_sync(&mut cl.sync_steps, SyncStep::Clear);
                    cl.last_op_idx = Some(cidx);
                }
            }
            // INVARIANT (#213): UAV clears run on the parallel path (Stage 1 resolves the view,
            // the worker tapes the clear) as a copy-class op: zero new serial fallbacks.
            Entry::ClearUavUint | Entry::ClearUavFloat => {
                if super::cmdstream::parse_clear_uav_wire(args).is_none() {
                    cl.par_fb = 1;
                } else {
                    cl.special_calls.push(cidx);
                    push_sync(&mut cl.sync_steps, SyncStep::Copy);
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::CopyBufferRegion | Entry::CopyResource | Entry::CopyMemory | Entry::Write32 | Entry::Write64 => {
                cl.special_calls.push(cidx);
                push_sync(&mut cl.sync_steps, SyncStep::Copy);
                cl.last_op_idx = Some(cidx);
            }
            Entry::ResolveQueries => {
                cl.special_calls.push(cidx);
                push_sync(&mut cl.sync_steps, SyncStep::CondResolve { call_idx: cidx });
                cl.last_op_idx = Some(cidx);
            }
            Entry::ExecuteIndirect => {
                if self.cur_pipe == 0 {
                    cl.par_fb = 4;
                } else {
                    let mut a = frame::rd::Rd::new(args);
                    let (sig, _max, args_addr, _off, cnt, _coff) = (a.u64(), a.u32(), a.u64(), a.u64(), a.u64(), a.u64());
                    add_pipe(&mut cl.pipes, self.cur_pipe, seq, 1);
                    add_obj(&mut cl.objs, sig, seq);
                    add_obj(&mut cl.objs, args_addr, seq);
                    add_obj(&mut cl.objs, cnt, seq);
                    let item = (sig, self.cur_pipe, self.cur_topo == 17);
                    if !cl.ind_sigs.contains(&item) {
                        cl.ind_sigs.push(item);
                    }
                    cl.n_indirects += 1;
                    push_sync(&mut cl.sync_steps, SyncStep::Indirect { sig });
                    cl.last_op_idx = Some(cidx);
                }
            }
            Entry::CopyTextureRegion | Entry::Resolve => {
                cl.special_calls.push(cidx);
                push_sync(&mut cl.sync_steps, SyncStep::Copy);
                cl.last_op_idx = Some(cidx);
            }
            _ => cl.par_fb = 1,
        }
    }

    #[inline]
    fn finish(mut self, seen_slots: &mut SlotDedupeTable) -> ClosedList {
        if !self.cl.slot_calls.is_empty() {
            self.cl.dedup_slots.reserve(self.cl.total_slots as usize);
            seen_slots.clear();
            for i in 0..self.cl.slot_calls.len() {
                let cidx = self.cl.slot_calls[i] as usize;
                let c = self.cl.calls[cidx];
                let start = c.slots_off as usize;
                let end = start + c.slots_len as usize;
                for r in &self.cl.slots_buf[start..end] {
                    if r.addr & DEDUPED != 0 {
                        self.cl.has_deduped_slot = true;
                    } else {
                        let cw = if r.words[0] == frame::views::VIEW_TAG { r.words } else { [1, 0, 0] };
                        if seen_slots.insert(r.addr, cw) {
                            self.cl.dedup_slots.push(*r);
                        }
                    }
                }
            }
        }
        self.cl
    }
}

/// Returns the serialized argument byte slice for `c` stored in `buf`.
#[inline(always)]
pub(super) fn args_of<'a>(buf: &'a [u8], c: &Rec) -> &'a [u8] {
    let start = c.args_off as usize;
    &buf[start..start + c.args_len as usize]
}

impl ClosedList {
    /// INVARIANT (#168, #190): Only skip a closed list when ALL side effects (GPU ops, fallback calls,
    /// waits, label writes, special calls, sync steps, and slot reads) are empty; label writes alone make it non-skippable.
    /// True when this closed list recorded zero GPU work, waits, label writes, barriers,
    /// special ops, fallback calls, or descriptor slot reads and can be skipped at `Execute`.
    #[inline]
    pub(super) fn is_skippable(&self) -> bool {
        self.last_op_idx.is_none()
            && self.par_fb == 0
            && !self.has_waits
            && self.label_writes.is_empty()
            && self.special_calls.is_empty()
            && self.sync_steps.is_empty()
            && self.total_slots == 0
    }
}

/// One event of a batch that the renderer acts on.
pub(super) enum Item {
    /// Handled from the batch's bytes: creations, releases, written title memory, calls that are
    /// not a list's (`at`: the payload).
    Event { kind: u8, seq: u64, at: Range<usize> },
    /// An Execute (`at`: its payload) with the slots read before it (boxon-gpu-vk's index slots)
    /// and, per list it names, the recording closed when the Execute came (None: not closed).
    Execute { seq: u64, at: Range<usize>, slots: Vec<SlotRead>, lists: Vec<Option<Arc<ClosedList>>> },
}

/// A batch after the list stage.
pub struct Decoded {
    pub(super) bytes: Vec<u8>,
    pub(super) items: Vec<Item>,
    /// Events, calls, slot-read events, list calls in the batch.
    pub(super) counts: [u64; 4],
    /// The decoder's time for it.
    pub(super) took: std::time::Duration,
}

impl Decoded {
    /// Sentinel empty wakeup batch pushed when an async remap completes while `drx` is idle (#210).
    pub fn empty() -> Self {
        Self {
            bytes: Vec::new(),
            items: Vec::new(),
            counts: [0; 4],
            took: std::time::Duration::ZERO,
        }
    }

    /// The batch's size as the title sent it.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Slot reads of one call above this many are handed over without a copy (`Decoder::take_slots`).
const BIG_SLOTS: usize = 512;

#[derive(Default)]
pub struct Decoder {
    pending: Vec<SlotRead>,
    pending_targets: Vec<(u64, [u8; TargetRecord::SIZE])>,
    active_open: Option<(u64, OpenList)>,
    open: HashMap<u64, OpenList>,
    /// Closed lists' recordings, shared with the Executes that name them (`Item::Execute`) and the
    /// parts of them a queue holds (`Held::Part`): a Reset records into another Vec while those
    /// still read the old one.
    closed: HashMap<u64, Arc<ClosedList>>,
    /// Emptied slot-read buffers of re-recorded lists, for the next calls' records: a fresh
    /// buffer per call and its free at the list's next recording were most of the renderer's
    /// allocator time (perf-2 p16). At most `SLOT_POOL` kept.
    slot_pool: Vec<Vec<SlotRead>>,
    /// Buffers of an Execute's index slots (tens of thousands of reads), for `pending` to fill
    /// again: taken whole, so those reads are not copied. Kept apart from `slot_pool`, whose
    /// buffers stay with a call's record for a frame or longer and must stay small.
    big_pool: Vec<Vec<SlotRead>>,
    /// Pooled `ClosedList` containers whose calls & metadata vectors retain heap capacity.
    closed_pool: Vec<ClosedList>,
    /// Emptied item lists of handled batches.
    item_pool: Vec<Vec<Item>>,
    seen_slots: SlotDedupeTable,
    pending_seen: crate::fx::HashSet<u64>,
}

impl Decoder {
    /// A batch's events (kind u8, seq u64, len u32, payload, as in `events.bin`) through the list
    /// stage.
    pub fn decode(&mut self, bytes: Vec<u8>) -> Decoded {
        let t0 = std::time::Instant::now();
        let mut items = self.item_pool.pop().unwrap_or_default();
        let mut counts = [0u64; 4];
        let mut at = 0;
        while bytes.len() - at >= 13 {
            let kind = bytes[at];
            let seq = u64::from_le_bytes(bytes[at + 1..at + 9].try_into().unwrap());
            let len = u32::from_le_bytes(bytes[at + 9..at + 13].try_into().unwrap()) as usize;
            if bytes.len() - at < 13 + len {
                break;
            }
            let range = at + 13..at + 13 + len;
            self.event(kind, seq, &bytes[range.clone()], range, &mut items, &mut counts);
            at += 13 + len;
        }
        Decoded { bytes, items, counts, took: t0.elapsed() }
    }

    fn event(&mut self, kind: u8, seq: u64, payload: &[u8], at: Range<usize>, items: &mut Vec<Item>, counts: &mut [u64; 4]) {
        counts[0] += 1;
        if kind == boxrec::event::SLOTS {
            let n = payload.len() / 20;
            self.pending.reserve(n);
            let mut prev = self.pending.last().and_then(|r| (r.addr & DEDUPED == 0).then_some(r.addr));
            for c in payload.as_chunks::<20>().0.iter() {
                let addr = u64::from_le_bytes(c[..8].try_into().unwrap());
                let words = [
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    u32::from_le_bytes(c[12..16].try_into().unwrap()),
                    u32::from_le_bytes(c[16..20].try_into().unwrap()),
                ];
                if addr & DEDUPED == 0 {
                    if prev == Some(addr)
                        && let Some(last) = self.pending.last_mut() {
                            last.words = words;
                            continue;
                        }
                    prev = Some(addr);
                } else {
                    prev = None;
                }
                self.pending.push(SlotRead { addr, words });
            }
            counts[2] += n as u64;
            return;
        }
        if kind == boxrec::event::WRITTEN {
            items.push(Item::Event { kind, seq, at });
            return;
        }
        if kind == boxrec::event::CALL && payload.len() >= 10 {
            let entry = u16::from_le_bytes([payload[0], payload[1]]);
            let this = u64::from_le_bytes(payload[2..10].try_into().unwrap());
            let args = &payload[10..];
            counts[1] += 1;
            if entry < 100 {
                self.list_call(seq, entry, this, args, counts);
                return;
            }
            self.pending_targets.clear();
            if entry == Entry::Execute as u16 {
                let lists = match decode::decode_call(entry, this, args) {
                    Ok(decode::CallRec { call: Call::Execute { lists }, .. }) => lists.iter().map(|l| self.closed.get(l).cloned()).collect(),
                    _ => Vec::new(),
                };
                let slots = self.take_execute_slots();
                items.push(Item::Execute { seq, at, slots, lists });
            } else {
                self.pending.clear();
                items.push(Item::Event { kind, seq, at });
            }
            return;
        }
        match (Event { kind, seq, payload }).parse() {
            Parsed::Gone(id) => {
                // (Its recordings go with it; the renderer does the rest.)
                if let Some(open) = self.remove_open(id) {
                    self.spare_closed(open.cl);
                }
                if let Some(v) = self.closed.remove(&id) {
                    self.spent(v);
                }
                items.push(Item::Event { kind, seq, at });
            }
            Parsed::Memory { addr, data } if data.len() == 12 => {
                counts[2] += 1;
                let w = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                self.push_pending(SlotRead { addr, words: [w(0), w(1), w(2)] });
            }
            // A target record as the list call after it read it (boxon-gpu-vk `record::target`).
            Parsed::Memory { addr, data } if data.len() == TargetRecord::SIZE => {
                self.pending_targets.push((addr, data.try_into().unwrap()));
            }
            Parsed::Call { entry, this, args } => {
                counts[1] += 1;
                if entry < 100 {
                    self.list_call(seq, entry, this, args, counts);
                    return;
                }
                // Not a list's call: the records read before it are not a list's either. Only an
                // Execute's are used (the slots boxon-gpu-vk brought its host heaps up to date with).
                self.pending_targets.clear();
                if entry == Entry::Execute as u16 {
                    let lists = match decode::decode_call(entry, this, args) {
                        Ok(decode::CallRec { call: Call::Execute { lists }, .. }) => lists.iter().map(|l| self.closed.get(l).cloned()).collect(),
                        _ => Vec::new(),
                    };
                    let slots = self.take_execute_slots();
                    items.push(Item::Execute { seq, at, slots, lists });
                } else {
                    self.pending.clear();
                    items.push(Item::Event { kind, seq, at });
                }
            }
            Parsed::Create { .. } => items.push(Item::Event { kind, seq, at }),
            _ => {}
        }
    }

    #[inline]
    fn flush_active_open(&mut self) {
        if let Some((lid, prev)) = self.active_open.take()
            && let Some(stale) = self.open.insert(lid, prev) {
                self.spare_closed(stale.cl);
            }
    }

    #[inline]
    fn remove_open(&mut self, id: u64) -> Option<OpenList> {
        if self.active_open.as_ref().is_some_and(|(lid, _)| *lid == id) {
            return self.active_open.take().map(|(_, o)| o);
        }
        self.open.remove(&id)
    }

    #[inline]
    fn ensure_active_open(&mut self, id: u64) -> bool {
        if self.active_open.as_ref().is_some_and(|(lid, _)| *lid == id) {
            return true;
        }
        let Some(next) = self.open.remove(&id) else {
            return false;
        };
        self.flush_active_open();
        self.active_open = Some((id, next));
        true
    }

    /// A list's call: into its open recording, with the slot and target records read before it.
    fn list_call(&mut self, seq: u64, entry: u16, this: u64, args: &[u8], counts: &mut [u64; 4]) {
        let Some(e) = Entry::from_u16(entry) else {
            self.pending.clear();
            self.pending_targets.clear();
            return;
        };
        match e {
            // (Their work comes as the plain call they make, recorded after them. Not so DispatchX,
            // which boxon-gpu-vk runs itself, with its flags.)
            Entry::ListResetX | Entry::CopyResourceX | Entry::CopyTextureRegionX => {
                self.pending.clear();
                self.pending_targets.clear();
            }
            Entry::ListReset => {
                // The list's previous recording is gone with the reset (D3D12: a list is
                // executed only closed, and Reset begins a new recording), so its buffers
                // are reused rather than freed once the new one closes. One an Execute or a
                // held part still reads comes back later (`reuse`); a spare one is taken then.
                if let Some(stale) = self.remove_open(this) {
                    self.spare_closed(stale.cl);
                }
                self.flush_active_open();
                let mut cl = self
                    .closed
                    .remove(&this)
                    .and_then(|old| Arc::try_unwrap(old).ok())
                    .map(|old| self.recycle_closed(old))
                    .or_else(|| self.closed_pool.pop())
                    .unwrap_or_default();
                cl.clear_for_reuse();
                cl.list_id = this;
                let (args_off, args_len) = cl.push_args(args);
                let (slots_off, slots_len) = cl.push_slots(&self.pending);
                self.pending.clear();
                let (targets_off, targets_len) = cl.push_targets(&self.pending_targets);
                self.pending_targets.clear();
                let rec = Rec { seq, args_off, args_len, slots_off, slots_len, targets_off, entry, targets_len };
                let mut open = OpenList::new(cl);
                open.push_call(e, 0, seq, args, slots_len as usize);
                open.cl.calls.push(rec);
                self.active_open = Some((this, open));
            }
            Entry::ListClose => {
                let open_opt = self.remove_open(this);
                let built = if let Some(mut open) = open_opt {
                    let cidx = open.cl.calls.len() as u32;
                    if seq > open.cl.max_seq {
                        open.cl.max_seq = seq;
                    }
                    let (slots_off, slots_len) = open.cl.push_slots(&self.pending);
                    self.pending.clear();
                    if slots_len > 0 {
                        open.cl.total_slots += u64::from(slots_len);
                        open.cl.slot_calls.push(cidx);
                    }
                    let (targets_off, targets_len) = open.cl.push_targets(&self.pending_targets);
                    self.pending_targets.clear();
                    let (args_off, args_len) = open.cl.push_args(args);
                    open.cl.calls.push(Rec { seq, args_off, args_len, slots_off, slots_len, targets_off, entry, targets_len });
                    Arc::new(open.finish(&mut self.seen_slots))
                } else {
                    let cl = self.closed_pool.pop().unwrap_or_default();
                    let mut open = OpenList::new(cl);
                    open.cl.list_id = this;
                    open.cl.par_fb = 255;
                    open.cl.max_seq = seq;
                    let (slots_off, slots_len) = open.cl.push_slots(&self.pending);
                    self.pending.clear();
                    if slots_len > 0 {
                        open.cl.total_slots = u64::from(slots_len);
                        open.cl.slot_calls.push(0);
                    }
                    let (targets_off, targets_len) = open.cl.push_targets(&self.pending_targets);
                    self.pending_targets.clear();
                    let (args_off, args_len) = open.cl.push_args(args);
                    open.cl.calls.push(Rec { seq, args_off, args_len, slots_off, slots_len, targets_off, entry, targets_len });
                    Arc::new(open.finish(&mut self.seen_slots))
                };
                self.closed.insert(this, built);
            }
            _ => {
                if !self.ensure_active_open(this) {
                    self.pending.clear();
                    self.pending_targets.clear();
                } else {
                    let (_, open) = self.active_open.as_mut().unwrap();
                    let cidx = open.cl.calls.len() as u32;
                    let (slots_off, slots_len) = open.cl.push_slots(&self.pending);
                    self.pending.clear();
                    let (targets_off, targets_len) = open.cl.push_targets(&self.pending_targets);
                    self.pending_targets.clear();
                    let (args_off, args_len) = open.cl.push_args(args);
                    let rec = Rec { seq, args_off, args_len, slots_off, slots_len, targets_off, entry, targets_len };
                    open.push_call(e, cidx, seq, args, slots_len as usize);
                    open.cl.calls.push(rec);
                }
            }
        }
        counts[3] += 1;
    }

    #[inline]
    fn push_pending(&mut self, r: SlotRead) {
        if r.addr & DEDUPED == 0
            && let Some(last) = self.pending.last_mut()
                && last.addr == r.addr {
                    last.words = r.words;
                    return;
                }
        self.pending.push(r);
    }

    /// Coalesces duplicate `addr`s in `self.pending` before an `Execute`, keeping only the final
    /// `SlotRead` for each `addr` while preserving order and any `DEDUPED` check entries.
    fn coalesce_pending_slots(&mut self) {
        let len = self.pending.len();
        if len <= 1 {
            return;
        }
        // Fast path: live `pack_loose` emits strictly increasing unique addresses.
        if self.pending.windows(2).all(|w| w[0].addr < w[1].addr && (w[0].addr & DEDUPED) == 0 && (w[1].addr & DEDUPED) == 0) {
            return;
        }
        self.pending_seen.clear();
        let mut write = len;
        for i in (0..len).rev() {
            let r = self.pending[i];
            if r.addr & DEDUPED != 0 || self.pending_seen.insert(r.addr) {
                write -= 1;
                self.pending[write] = r;
            }
        }
        if write > 0 {
            let kept = len - write;
            self.pending.copy_within(write..len, 0);
            self.pending.truncate(kept);
        }
        self.pending_seen.clear();
        if self.pending_seen.capacity() > 131_072 {
            self.pending_seen.shrink_to(16_384);
        }
    }

    fn take_execute_slots(&mut self) -> Vec<SlotRead> {
        self.coalesce_pending_slots();
        self.take_slots()
    }

    /// The slot reads pending, for the call that read them. A few are copied into a recycled
    /// buffer (`slot_pool`), so `pending` keeps its capacity; many (an Execute's index slots) are
    /// handed over as they are and `pending` goes on in a buffer of that size (`big_pool`).
    fn take_slots(&mut self) -> Vec<SlotRead> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        if self.pending.len() > BIG_SLOTS {
            let next = self.big_pool.pop().unwrap_or_default();
            return std::mem::replace(&mut self.pending, next);
        }
        let mut v = self.slot_pool.pop().unwrap_or_default();
        v.extend_from_slice(&self.pending);
        self.pending.clear();
        v
    }

    /// A slot-read buffer no record needs any more.
    fn keep_slots(&mut self, mut v: Vec<SlotRead>) {
        const SLOT_POOL: usize = 1 << 16;
        const BIG_POOL: usize = 64;
        v.clear();
        if v.capacity() > BIG_SLOTS {
            if self.big_pool.len() < BIG_POOL {
                self.big_pool.push(v);
            }
        } else if v.capacity() > 0 && self.slot_pool.len() < SLOT_POOL {
            self.slot_pool.push(v);
        }
    }

    /// Empties a `ClosedList` in O(1) while retaining heap capacities (`!needs_drop::<Rec>()`).
    #[inline]
    fn recycle_closed(&mut self, mut cl: ClosedList) -> ClosedList {
        cl.clear_for_reuse();
        cl
    }

    /// A `ClosedList` nothing reads any more: emptied and kept for a later list.
    fn spare_closed(&mut self, cl: ClosedList) {
        const LIST_POOL: usize = 1024;
        let cl = self.recycle_closed(cl);
        if (cl.calls.capacity() > 0 || cl.sync_steps.capacity() > 0) && self.closed_pool.len() < LIST_POOL {
            self.closed_pool.push(cl);
        }
    }

    /// A closed recording one holder is done with: reused if that was the last.
    fn spent(&mut self, v: Arc<ClosedList>) {
        if let Ok(cl) = Arc::try_unwrap(v) {
            self.spare_closed(cl);
        }
    }

    /// Takes a batch the renderer has handled: its buffers are reused or freed here, on the thread
    /// that made them.
    pub fn reuse(&mut self, d: Decoded) {
        const ITEM_POOL: usize = 64;
        let mut items = d.items;
        for i in items.drain(..) {
            if let Item::Execute { slots, lists, .. } = i {
                self.keep_slots(slots);
                for l in lists.into_iter().flatten() {
                    self.spent(l);
                }
            }
        }
        if self.item_pool.len() < ITEM_POOL {
            self.item_pool.push(items);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(out: &mut Vec<u8>, kind: u8, seq: u64, payload: &[u8]) {
        out.push(kind);
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }

    fn call(out: &mut Vec<u8>, seq: u64, entry: u16, this: u64, args: &[u8]) {
        let mut p = entry.to_le_bytes().to_vec();
        p.extend_from_slice(&this.to_le_bytes());
        p.extend_from_slice(args);
        ev(out, boxrec::event::CALL, seq, &p);
    }

    fn slots(out: &mut Vec<u8>, seq: u64, n: u64) {
        let mut p = vec![];
        for i in 0..n {
            p.extend_from_slice(&(0x1000 + 32 * i).to_le_bytes());
            for w in [i as u32, 7, 9] {
                p.extend_from_slice(&w.to_le_bytes());
            }
        }
        ev(out, boxrec::event::SLOTS, seq, &p);
    }

    fn execute(out: &mut Vec<u8>, seq: u64, queue: u64, lists: &[u64]) {
        let mut a = (lists.len() as u32).to_le_bytes().to_vec();
        a.extend_from_slice(&(8 * lists.len() as u32).to_le_bytes());
        for l in lists {
            a.extend_from_slice(&l.to_le_bytes());
        }
        call(out, seq, Entry::Execute as u16, queue, &a);
    }

    /// Two lists recorded interleaved (as the title's threads deliver them), then an Execute of
    /// both and of one never closed: the renderer gets the Execute with each list's calls in the
    /// list's own order, each call with the slot reads that came before it, and the slots read
    /// before the Execute itself; a list call makes no item.
    #[test]
    fn an_execute_brings_its_lists_as_closed_and_its_own_slots() {
        let (a, b, never) = (0xA0u64, 0xB0u64, 0xC0u64);
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::ListReset as u16, b, &[0; 16]);
        slots(&mut s, 3, 2);
        call(&mut s, 4, Entry::Draw as u16, a, &[1; 16]);
        call(&mut s, 5, Entry::Draw as u16, b, &[2; 16]);
        slots(&mut s, 6, 3);
        call(&mut s, 7, Entry::Draw as u16, b, &[3; 16]);
        call(&mut s, 8, Entry::ListClose as u16, b, &[]);
        call(&mut s, 9, Entry::ListClose as u16, a, &[]);
        slots(&mut s, 10, 5);
        execute(&mut s, 11, 0x900, &[a, never, b]);
        call(&mut s, 12, Entry::Signal as u16, 0x900, &[0; 16]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        assert_eq!(d.items.len(), 2);
        let Item::Execute { seq, slots, lists, at } = &d.items[0] else { panic!("the first item is the Execute") };
        assert_eq!((*seq, slots.len()), (11, 5));
        assert!(matches!(decode::decode_call(Entry::Execute as u16, 0x900, &d.bytes[at.clone()][10..]).unwrap().call, Call::Execute { lists } if lists == [a, never, b]));
        let seqs = |i: usize| lists[i].as_ref().map(|l| l.iter().map(|r| (r.seq, l.slots(r).len())).collect::<Vec<_>>());
        assert_eq!(seqs(0), Some(vec![(1, 0), (4, 2), (9, 0)]));
        assert_eq!(seqs(1), None);
        assert_eq!(seqs(2), Some(vec![(2, 0), (5, 0), (7, 3), (8, 0)]));
        assert!(matches!(&d.items[1], Item::Event { seq: 12, .. }));
        // Events, calls, slot reads, list calls.
        assert_eq!(d.counts, [12, 9, 10, 7]);
    }

    /// A list reset while an Execute still holds its last recording records into another buffer:
    /// the Execute's copy is not changed under the renderer, and a list executed twice without a
    /// new recording comes with the same one. A released list is no longer executable.
    #[test]
    fn a_reset_leaves_the_recording_an_execute_holds() {
        let a = 0xA0u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::Draw as u16, a, &[1; 16]);
        call(&mut s, 3, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 4, 0x900, &[a]);
        execute(&mut s, 5, 0x900, &[a]);
        call(&mut s, 6, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 7, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 8, 0x900, &[a]);
        ev(&mut s, boxrec::event::GONE, 9, &a.to_le_bytes());
        execute(&mut s, 10, 0x900, &[a]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let lens: Vec<Option<usize>> = d.items.iter().filter_map(|i| match i {
            Item::Execute { lists, .. } => Some(lists[0].as_ref().map(|l| l.len())),
            _ => None,
        }).collect();
        assert_eq!(lens, vec![Some(3), Some(3), Some(2), None]);
        let (Item::Execute { lists: l0, .. }, Item::Execute { lists: l1, .. }) = (&d.items[0], &d.items[1]) else { panic!() };
        assert!(Arc::ptr_eq(l0[0].as_ref().unwrap(), l1[0].as_ref().unwrap()));
        // The handled batch's buffers come back and are used again.
        dec.reuse(d);
        assert_eq!(dec.closed_pool.len(), 2);
        assert_eq!(dec.item_pool.len(), 1);
    }

    /// INVARIANT (#214): a list with `RSSetShadingRate` and `RSSetShadingRateImage` stays on the parallel
    /// path (`par_fb == 0`, no serial fallback, rule 7): the rate is plain list state and the image is
    /// a special call the renderer thread resolves (workers cannot create views).
    #[test]
    fn shading_rate_entries_do_not_force_the_serial_fallback() {
        let a = 0xA0u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 11, Entry::SetPipeline as u16, a, &5u64.to_le_bytes());
        call(&mut s, 2, Entry::SetShadingRate as u16, a, &[0; 12]);
        call(&mut s, 3, Entry::SetShadingRateImage as u16, a, &0x55u64.to_le_bytes());
        call(&mut s, 4, Entry::Draw as u16, a, &[1; 16]);
        call(&mut s, 5, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 6, 0x900, &[a]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("an Execute") };
        let l = lists[0].as_ref().unwrap();
        assert_eq!(l.par_fb, 0, "VRS entries are not a serial fallback");
        let idx = l.iter().position(|r| r.entry == Entry::SetShadingRateImage as u16).unwrap() as u32;
        assert!(l.special_calls.contains(&idx), "the image call is resolved on the renderer thread");
        assert!(!l.special_calls.iter().any(|&i| l.get(i as usize).is_some_and(|r| r.entry == Entry::SetShadingRate as u16)));
    }

    /// Many slot reads before an Execute are handed over, not copied; a few are copied and
    /// `pending` keeps its buffer. Slots read before a call that is no list's and no Execute are
    /// not the next call's.
    #[test]
    fn slot_reads_go_to_the_call_after_them() {
        let mut s = vec![];
        slots(&mut s, 1, BIG_SLOTS as u64 + 1);
        execute(&mut s, 2, 0x900, &[]);
        slots(&mut s, 3, 4);
        call(&mut s, 4, Entry::Signal as u16, 0x900, &[0; 16]);
        execute(&mut s, 5, 0x900, &[]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let n: Vec<usize> = d.items.iter().filter_map(|i| match i {
            Item::Execute { slots, .. } => Some(slots.len()),
            _ => None,
        }).collect();
        assert_eq!(n, vec![BIG_SLOTS + 1, 0]);
        dec.reuse(d);
        assert_eq!(dec.big_pool.len(), 1);
    }

    #[test]
    fn execute_slots_coalesce_duplicates_preserving_final_value_and_list_boundaries() {
        let a = 0xA0u64;
        let (s1, s2, s3) = (0x1000u64, 0x1020u64, 0x1040u64);
        let push_slot = |out: &mut Vec<u8>, seq: u64, pairs: &[(u64, [u32; 3])]| {
            let mut p = Vec::with_capacity(pairs.len() * 20);
            for &(addr, words) in pairs {
                p.extend_from_slice(&addr.to_le_bytes());
                for w in words {
                    p.extend_from_slice(&w.to_le_bytes());
                }
            }
            ev(out, boxrec::event::SLOTS, seq, &p);
        };
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        // Intervening list call reads s1=[1,0,0], must not be merged into Execute's SLOTS.
        push_slot(&mut s, 2, &[(s1, [1, 0, 0])]);
        call(&mut s, 3, Entry::Draw as u16, a, &[1; 16]);
        call(&mut s, 4, Entry::ListClose as u16, a, &[]);
        // Multiple SLOTS batches before Execute overwriting s1 and s2 consecutively and non-consecutively.
        push_slot(&mut s, 5, &[(s1, [2, 0, 0]), (s1, [3, 0, 0]), (s2, [4, 0, 0])]);
        push_slot(&mut s, 6, &[(s3, [5, 0, 0]), (s1, [6, 0, 0]), (s2, [7, 0, 0])]);
        execute(&mut s, 7, 0x900, &[a]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { slots, lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl0 = lists[0].as_ref().unwrap();
        let list_pairs: Vec<(u64, [u32; 3])> = cl0.slots(&cl0.calls[1]).iter().map(|r| (r.addr, r.words)).collect();
        assert_eq!(list_pairs, vec![(s1, [1, 0, 0])]);
        let exec_pairs: Vec<(u64, [u32; 3])> = slots.iter().map(|r| (r.addr, r.words)).collect();
        assert_eq!(
            exec_pairs,
            vec![(s3, [5, 0, 0]), (s1, [6, 0, 0]), (s2, [7, 0, 0])]
        );
    }

    #[test]
    fn slot_dedupe_table_clears_across_generations_wraps_and_grows() {
        let mut t = super::SlotDedupeTable::with_capacity(16);
        assert!(t.insert(0x1000, [1, 2, 3]));
        assert!(!t.insert(0x1000, [1, 2, 3]));
        assert!(t.insert(0x1000, [1, 2, 4]));

        t.clear();
        assert!(t.insert(0x1000, [1, 2, 3]));

        // Grow past initial capacity.
        for i in 0..40u64 {
            assert!(t.insert(0x2000 + i * 32, [i as u32, 0, 0]));
        }
        for i in 0..40u64 {
            assert!(!t.insert(0x2000 + i * 32, [i as u32, 0, 0]));
        }

        // Test u32::MAX -> 0 generation wraparound resets table cleanly.
        t.epoch = u32::MAX;
        t.clear();
        assert_eq!(t.epoch, 1);
        assert!(t.insert(0x2000, [0, 0, 0]));
    }

    #[test]
    fn copy_texture_region_stays_eligible_for_parallel_stage1() {
        let a = 0xB0u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::CopyTextureRegion as u16, a, &[0; 32]);
        call(&mut s, 3, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 4, 0x900, &[a]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl = lists[0].as_ref().unwrap();
        assert_eq!(cl.par_fb, 0);
        assert_eq!(cl.special_calls, vec![1]);
        assert_eq!(cl.last_op_idx, Some(1));
        assert!(matches!(cl.sync_steps.as_slice(), [SyncStep::Copy]));
        assert!(!cl.is_skippable());
    }

    /// #213: UAV clears (any rectangle count) are copy-class ops on the parallel path (Stage 1
    /// resolves, the worker tapes): no serial fallback, a `SyncStep::Copy` each, in stream order.
    /// A value block shorter than four words is the one serial case (as a short `ClearRtv` colour).
    #[test]
    fn uav_clears_stay_parallel_eligible_as_copy_ops() {
        let wire = |values: &[u8], rects: usize| {
            let mut a = 0x7000u64.to_le_bytes().to_vec();
            a.extend_from_slice(&12u32.to_le_bytes());
            a.extend_from_slice(&[0; 12]);
            a.extend_from_slice(&0x55u64.to_le_bytes());
            a.extend_from_slice(&(values.len() as u32).to_le_bytes());
            a.extend_from_slice(values);
            a.extend_from_slice(&(rects as u32).to_le_bytes());
            if rects == 0 {
                a.extend_from_slice(&u32::MAX.to_le_bytes());
            } else {
                a.extend_from_slice(&((rects * 16) as u32).to_le_bytes());
                a.extend(std::iter::repeat_n(0u8, rects * 16));
            }
            a
        };
        let a = 0xB1u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::ClearUavUint as u16, a, &wire(&[0; 16], 0));
        call(&mut s, 3, Entry::ClearUavFloat as u16, a, &wire(&[0; 16], 17));
        call(&mut s, 4, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 5, 0x900, &[a]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl = lists[0].as_ref().unwrap();
        assert_eq!(cl.par_fb, 0);
        assert_eq!(cl.special_calls, vec![1, 2]);
        assert_eq!(cl.last_op_idx, Some(2));
        assert!(matches!(cl.sync_steps.as_slice(), [SyncStep::Copy, SyncStep::Copy]));
        assert!(!cl.is_skippable());

        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::ClearUavUint as u16, a, &wire(&[0; 8], 0));
        call(&mut s, 3, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 4, 0x900, &[a]);
        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        assert_eq!(lists[0].as_ref().unwrap().par_fb, 1);
    }

    #[test]
    fn empty_state_only_list_is_skippable() {
        let a = 0xC0u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::SetPipeline as u16, a, &0x100u64.to_le_bytes());
        call(&mut s, 3, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 4, 0x900, &[a]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl = lists[0].as_ref().unwrap();
        assert!(cl.is_skippable());
    }

    #[test]
    fn resolve_barrier_groups_and_indirect_dispatch_mesh_x_stay_parallel_eligible() {
        let a = 0xD0u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::SetPipeline as u16, a, &0x55u64.to_le_bytes());
        call(&mut s, 3, Entry::BarrierGroups as u16, a, &[0; 8]);
        let mut dmx = Vec::new();
        dmx.extend_from_slice(&0u32.to_le_bytes()); // groups
        dmx.extend_from_slice(&0u64.to_le_bytes()); // flags
        dmx.extend_from_slice(&0x1234_0000u64.to_le_bytes()); // indirect != 0
        dmx.extend_from_slice(&0u64.to_le_bytes()); // payload
        call(&mut s, 4, Entry::DispatchMeshX as u16, a, &dmx);
        let mut res = Vec::new();
        res.extend_from_slice(&1u64.to_le_bytes()); // dst
        res.extend_from_slice(&0u32.to_le_bytes()); // dst_sub
        res.extend_from_slice(&2u64.to_le_bytes()); // src
        res.extend_from_slice(&0u32.to_le_bytes()); // src_sub
        res.extend_from_slice(&28u32.to_le_bytes()); // format
        call(&mut s, 5, Entry::Resolve as u16, a, &res);
        call(&mut s, 6, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 7, 0x900, &[a]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl = lists[0].as_ref().unwrap();
        assert_eq!(cl.par_fb, 0, "BarrierGroups, indirect DispatchMeshX, and Resolve must not force serial fallback");
        assert_eq!(cl.n_indirects, 1, "indirect DispatchMeshX must reserve one clamp scratch slot");
        assert_eq!(cl.pipes, vec![(0x55, 4, 1)]);
        assert_eq!(cl.special_calls, vec![4]);
        assert_eq!(cl.last_op_idx, Some(4));
        assert!(matches!(
            cl.sync_steps.as_slice(),
            [SyncStep::BarrierAlways, SyncStep::IndirectMesh, SyncStep::Copy]
        ));
    }

    #[test]
    fn indirect_dispatch_mesh_x_without_pipeline_falls_back_and_coalesces_sync_278() {
        let mut dmx = Vec::new();
        dmx.extend_from_slice(&0u32.to_le_bytes());
        dmx.extend_from_slice(&0u64.to_le_bytes());
        dmx.extend_from_slice(&0x1234_0000u64.to_le_bytes());
        dmx.extend_from_slice(&0u64.to_le_bytes());

        // Without a bound pipeline, indirect DispatchMeshX must mark `par_fb = 4`.
        let a = 0xD1u64;
        let b = 0xD2u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::DispatchMeshX as u16, a, &dmx);
        call(&mut s, 3, Entry::ListClose as u16, a, &[]);
        // Two back-to-back indirect mesh dispatches reserve 2 scratch slots and coalesce sync steps.
        call(&mut s, 4, Entry::ListReset as u16, b, &[0; 16]);
        call(&mut s, 5, Entry::SetPipeline as u16, b, &0x77u64.to_le_bytes());
        call(&mut s, 6, Entry::DispatchMeshX as u16, b, &dmx);
        call(&mut s, 7, Entry::DispatchMeshX as u16, b, &dmx);
        call(&mut s, 8, Entry::ListClose as u16, b, &[]);
        execute(&mut s, 9, 0x900, &[a, b]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl_a = lists[0].as_ref().unwrap();
        assert_eq!(cl_a.par_fb, 4);
        assert_eq!(cl_a.n_indirects, 0);

        let cl_b = lists[1].as_ref().unwrap();
        assert_eq!(cl_b.par_fb, 0);
        assert_eq!(cl_b.n_indirects, 2);
        assert_eq!(cl_b.pipes, vec![(0x77, 7, 1)]);
        assert_eq!(cl_b.last_op_idx, Some(3));
        assert!(matches!(cl_b.sync_steps.as_slice(), [SyncStep::IndirectMesh]));
    }

    #[test]
    fn active_open_cache_switches_cleanly_across_interleaved_lists_and_gone() {
        let a = 0xE1u64;
        let b = 0xE2u64;
        let mut s = vec![];
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::SetPipeline as u16, a, &0x100u64.to_le_bytes());
        call(&mut s, 3, Entry::ListReset as u16, b, &[0; 16]);
        call(&mut s, 4, Entry::SetPipeline as u16, b, &0x200u64.to_le_bytes());
        call(&mut s, 5, Entry::Draw as u16, a, &[]); // switch back to `a` from `open` map
        call(&mut s, 6, Entry::Draw as u16, b, &[]); // switch back to `b`
        call(&mut s, 7, Entry::ListClose as u16, a, &[]);
        call(&mut s, 8, Entry::ListClose as u16, b, &[]);
        execute(&mut s, 9, 0x900, &[a, b]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        assert_eq!(lists[0].as_ref().unwrap().calls.len(), 4);
        assert_eq!(lists[1].as_ref().unwrap().calls.len(), 4);
        assert_eq!(lists[0].as_ref().unwrap().last_op_idx, Some(2));
        assert_eq!(lists[1].as_ref().unwrap().last_op_idx, Some(2));
    }

    #[test]
    fn closed_list_is_skippable_requires_zero_gpu_or_slot_state() {
        let mut c = ClosedList::default();
        assert!(c.is_skippable());
        c.label_writes.push((0x1000, 1));
        assert!(!c.is_skippable());
        c.label_writes.clear();
        c.total_slots = 1;
        assert!(!c.is_skippable());
        c.total_slots = 0;
        c.has_waits = true;
        assert!(!c.is_skippable());
    }

    #[test]
    fn raw_dispatch_x_stays_parallel_eligible_and_short_falls_back() {
        let mut s = vec![];
        let a = 0xF1u64;
        call(&mut s, 1, Entry::ListReset as u16, a, &[0; 16]);
        call(&mut s, 2, Entry::SetPipeline as u16, a, &0x100u64.to_le_bytes());
        let mut dx = Vec::new();
        dx.extend_from_slice(&64u32.to_le_bytes());
        dx.extend_from_slice(&1u32.to_le_bytes());
        dx.extend_from_slice(&1u32.to_le_bytes());
        dx.extend_from_slice(&0x20u32.to_le_bytes()); // THREAD_DIMENSIONS
        call(&mut s, 3, Entry::DispatchX as u16, a, &dx);
        call(&mut s, 4, Entry::ListClose as u16, a, &[]);
        execute(&mut s, 5, 0x900, &[a]);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        let Item::Execute { lists, .. } = &d.items[0] else { panic!("expected Execute") };
        let cl = lists[0].as_ref().unwrap();
        assert_eq!(cl.par_fb, 0);
        assert_eq!(cl.pipes, vec![(0x100, 3, 1 | 4)]);
        assert!(matches!(cl.sync_steps.as_slice(), [SyncStep::Dispatch]));

        // Short (< 16 bytes) DispatchX must fall back with par_fb == 4.
        let mut s2 = vec![];
        let b = 0xF2u64;
        call(&mut s2, 1, Entry::ListReset as u16, b, &[0; 16]);
        call(&mut s2, 2, Entry::SetPipeline as u16, b, &0x100u64.to_le_bytes());
        call(&mut s2, 3, Entry::DispatchX as u16, b, &[1, 2, 3, 4, 5, 6, 7, 8]);
        call(&mut s2, 4, Entry::ListClose as u16, b, &[]);
        execute(&mut s2, 5, 0x900, &[b]);

        let d2 = dec.decode(s2);
        let Item::Execute { lists: lists2, .. } = &d2.items[0] else { panic!("expected Execute") };
        assert_eq!(lists2[0].as_ref().unwrap().par_fb, 4);
    }

    #[test]
    fn set_name_entry_routes_as_event_not_list_call_484() {
        let mut s = vec![];
        let utf16: Vec<u8> = "GBufferDepth"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut args = (utf16.len() as u32).to_le_bytes().to_vec();
        args.extend_from_slice(&utf16);
        call(&mut s, 1, Entry::SetName as u16, 0x5555, &args);

        let mut dec = Decoder::default();
        let d = dec.decode(s);
        assert_eq!(d.items.len(), 1);
        assert!(matches!(d.items[0], Item::Event { .. }), "Entry::SetName (>= 100) must stay Item::Event");
    }
}

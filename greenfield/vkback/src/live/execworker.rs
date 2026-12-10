//! Per-list `TapeData` translator for `live/execpar.rs`.

use super::*;

#[path = "execworker_copy.rs"]
mod copy;
#[path = "execworker/draw.rs"]
mod draw;
pub(super) use copy::{prepare_resolve_call, resolve_dry_ok};

struct WorkerCtx<'a, 'b> {
    snap: &'a BackendSnap<'a>,
    rec: &'b mut ListRec,
    out: &'b mut ListOut,
    cur_cb_idx: usize,
    local_cb: vk::CommandBuffer,
    next_local_id: u64,
    bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    desc_bound: [bool; 2],
    pass_open: Option<([TargetRef; 8], u8, Option<TargetRef>, vk::Extent2D)>,
    cur_rt_views: [Option<ResolvedAtt>; 8],
    cur_rt_fmts: [vk::Format; 8],
    cur_depth_att: Option<ResolvedAtt>,
    cur_depth_fmt: vk::Format,
    cur_view_heap_origin: Option<u64>,
    cached_pipe: (u64, Option<&'a crate::Pipe>, Option<&'a frame::gfx::GraphicsState>),
    va_cache: [(u64, u64, u64); 4],
    va_hand: u8,
    span_cache: [(u64, u64, vk::Buffer, u64, u64); 2],
    span_hand: u8,
    cached_sig: (u64, Option<IndirectKind>),
    cached_buf: [(u64, Option<(u64, u64)>); 2],
    att_written: &'b mut HashSet<u64>,
    need_barrier: bool,
    war_barrier: Option<(vk::PipelineStageFlags2, vk::PipelineStageFlags2)>,
    carry: SyncCarry,
    clamp_pro_idx: Option<usize>,
    ws: &'b mut WorkerScratch,
    scratch_cur: u64,
    clamp_head_cur: u64,
    threads_x: u32,
    target_cursor: usize,
    clear_cursor: usize,
    tex_copy_cursor: usize,
    exact_cursor: usize,
    clear_att: Option<u64>,
}

impl<'a, 'b> WorkerCtx<'a, 'b> {
    fn open_local_cb_cap(&mut self, ops_cap: usize, bytes_cap: usize) -> (usize, vk::CommandBuffer) {
        let id = self.next_local_id;
        self.next_local_id += 1;
        let idx = self.out.cbs.len();
        self.out.cbs.push(TapeData {
            ops: Vec::with_capacity(ops_cap),
            bytes: Vec::with_capacity(bytes_cap),
        });
        (idx, crate::tape::Store::local_virt(id))
    }

    fn open_local_cb(&mut self) -> (usize, vk::CommandBuffer) {
        self.open_local_cb_cap(0, 0)
    }

    #[inline]
    fn cur_tape(&mut self) -> &mut TapeData {
        &mut self.out.cbs[self.cur_cb_idx]
    }

    #[inline]
    fn note(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
        if let Some(e) = self.out.note_agg.iter_mut().find(|e| e.0 == what) {
            e.1 += 1;
        } else {
            self.out.note_agg.push((what, 1, detail()));
        }
    }

    #[inline]
    fn fail(&mut self, what: &'static str, detail: String) {
        self.out.fails.push((what, detail));
    }

    fn end_pass(&mut self) {
        if self.pass_open.take().is_some() {
            self.cur_tape().push(Op::EndRendering);
            if self.snap.debug_labels {
                self.cur_tape().push(Op::EndLabel);
            }
        }
    }

    fn emit_narrow_barrier(&mut self, b: vk::MemoryBarrier2<'_>) {
        self.cur_tape().mem_barrier2(b);
        self.out.sync.barriers += 1;
        self.out.sync.narrow_barriers += 1;
    }

    fn barrier_since(&mut self) {
        let (b, is_narrow) = self.carry.pending.step_all(&mut self.carry.since);
        if is_narrow {
            self.out.sync.narrow_barriers += 1;
        }
        self.cur_tape().mem_barrier2(b);
        self.out.sync.barriers += 1;
    }

    fn close_clamps(&mut self) {
        self.ws.pro_root_uavs.clear();
        let Some(pro_idx) = self.clamp_pro_idx.take() else { return };
        let n = self.ws.epoch_clamps.len();
        let clamp = self.snap.clamp;
        if n == 1 {
            let pc = self.ws.epoch_clamps[0];
            let pro = &mut self.out.cbs[pro_idx];
            pro.push_bytes(&pc, |at, len| Op::Push {
                layout: clamp.1,
                stages: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                at,
                len,
            });
            pro.push(Op::Dispatch(1, 1, 1));
        } else if n > 1 {
            if n as u64 <= SCRATCH_SLOTS && self.snap.scratch.is_some() {
                let (_, sptr, saddr) = self.snap.scratch.unwrap();
                let byte_off = (SCRATCH_SLOTS + self.clamp_head_cur) * 32;
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ws.epoch_clamps.as_ptr().cast::<u8>(), sptr.add(byte_off as usize), n * 32);
                }
                self.clamp_head_cur += n as u64;
                let mut pc = [0u8; 32];
                pc[..8].copy_from_slice(&(saddr + byte_off).to_le_bytes());
                pc[16..20].copy_from_slice(&32u32.to_le_bytes());
                pc[20..24].copy_from_slice(&(n as u32).to_le_bytes());
                let pro = &mut self.out.cbs[pro_idx];
                pro.push_bytes(&pc, |at, len| Op::Push {
                    layout: clamp.1,
                    stages: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    at,
                    len,
                });
                pro.push(Op::Dispatch((n as u32).div_ceil(64), 1, 1));
            } else {
                let pro = &mut self.out.cbs[pro_idx];
                for pc in &self.ws.epoch_clamps {
                    pro.push_bytes(pc, |at, len| Op::Push {
                        layout: clamp.1,
                        stages: vk::ShaderStageFlags::COMPUTE,
                        offset: 0,
                        at,
                        len,
                    });
                    pro.push(Op::Dispatch(1, 1, 1));
                }
            }
        }
        self.ws.epoch_clamps.clear();
        let b = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ);
        self.out.cbs[pro_idx].mem_barrier2(b);
        self.out.sync.barriers += 1;
        if self.snap.debug_labels {
            self.out.cbs[pro_idx].push(Op::EndLabel);
        }
    }

    fn inline_epoch(&mut self, class: &str) {
        self.close_clamps();
        self.out.sync.epochs += 1;
        match class {
            "op: dispatch" | INDIRECT_CLASS => {
                if let Some(b) = self.carry.pending.step_to_cs(&mut self.carry.since) {
                    self.emit_narrow_barrier(b);
                }
            }
            "op: draw" => {
                if let Some(b) = self.carry.pending.step_to_gfx(&mut self.carry.since) {
                    self.emit_narrow_barrier(b);
                }
            }
            _ if !self.carry.since.0.is_empty() || self.carry.pending.any() => {
                self.barrier_since();
            }
            _ => {}
        }
        self.att_written.clear();
        self.need_barrier = false;
    }

    fn same_pass(&self) -> bool {
        self.pass_open
            .as_ref()
            .is_some_and(|(t, n, d, _)| &t[..*n as usize] == self.rec.targets.as_slice() && *d == self.rec.depth_target)
    }

    fn pre_op(&mut self, class: &'static str) {
        let keeps = class == "op: draw" || class == INDIRECT_CLASS;
        if self.pass_open.is_some() && (!keeps || !self.same_pass()) {
            self.end_pass();
        }
        self.out.sync.ops += 1;
        let is_copy = class == "op: copy";
        if is_copy && !self.need_barrier && !self.carry.after_barrier {
            self.out.sync.copy_barriers += 1;
        }
        if is_copy || std::mem::take(&mut self.carry.after_barrier) {
            self.need_barrier = true;
        }
        if self.need_barrier {
            // INVARIANT (#227): Full epoch barrier subsumes any pending WAR-only execution barrier.
            self.war_barrier = None;
            self.end_pass();
            self.inline_epoch(class);
        } else if let Some((src, dst)) = self.war_barrier.take() {
            // INVARIANT (#227): Close open indirect clamps before a WAR execution barrier so later
            // indirect argument clamps cannot hoist ahead of earlier reads.
            self.close_clamps();
            self.end_pass();
            self.emit_narrow_barrier(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(dst)
                    .dst_access_mask(vk::AccessFlags2::NONE),
            );
            self.out.sync.war_barriers += 1;
        }
        let mut pending_b = None;
        match class {
            "op: dispatch" | INDIRECT_CLASS if !self.carry.pending.to_cs.0.is_empty() => {
                pending_b = self.carry.pending.step_to_cs(&mut self.carry.since);
            }
            "op: draw" if !self.carry.pending.to_gfx.0.is_empty() => {
                pending_b = self.carry.pending.step_to_gfx(&mut self.carry.since);
            }
            "op: dispatch" | "op: draw" | INDIRECT_CLASS => {}
            _ if self.carry.pending.any() => {
                self.end_pass();
                self.barrier_since();
            }
            _ => {}
        }
        if let Some(b) = pending_b {
            self.end_pass();
            self.emit_narrow_barrier(b);
        }
        let mut atts = [0u64; 9];
        let mut n_atts = 0usize;
        match class {
            "op: draw" => {
                for t in self.rec.targets.iter().chain(self.rec.depth_target.iter()) {
                    if n_atts < atts.len() {
                        atts[n_atts] = t.resource;
                        n_atts += 1;
                    }
                }
            }
            "op: clear" => {
                if let Some(a) = self.clear_att.take() {
                    atts[0] = a;
                    n_atts = 1;
                }
            }
            _ => {}
        }
        let atts = &atts[..n_atts];
        let continuing = class == "op: draw" && self.same_pass();
        if continuing {
            self.out.sync.merged_draws += 1;
        } else if atts.iter().any(|a| self.att_written.contains(a)) {
            self.out.sync.attachment_barriers += 1;
            self.att_written.clear();
            self.end_pass();
            let st = vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_TRANSFER;
            let b = vk::MemoryBarrier2::default()
                .src_stage_mask(st)
                .src_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::TRANSFER_WRITE
                        | vk::AccessFlags2::SHADER_WRITE,
                )
                .dst_stage_mask(st)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
            self.cur_tape().mem_barrier2(b);
            self.out.sync.barriers += 1;
        }
        self.att_written.extend(atts.iter().copied());
        let (st, acc) = class_scope(class);
        self.carry.since.0 |= st;
        self.carry.since.1 |= acc;
        if is_copy {
            self.carry.after_barrier = true;
        }
        if !self.ws.exact_due.is_empty() {
            self.exact_copy_due();
        }
    }

    fn barrier_all(&mut self) {
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        self.cur_tape().push(Op::Barrier(
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            vec![b],
            vec![],
            vec![],
        ));
    }

    fn queue_exact_until(&mut self, exact_reads: &[(u32, crate::exact::Key, u64)], call_idx: u32) {
        while self.exact_cursor < exact_reads.len() && exact_reads[self.exact_cursor].0 <= call_idx {
            let (_, key, off) = exact_reads[self.exact_cursor];
            self.exact_cursor += 1;
            if !self.ws.exact_due.iter().any(|&(k, _)| k == key) {
                self.ws.exact_due.push((key, off));
            }
        }
    }

    fn exact_copy_due(&mut self) {
        let epoch = self.out.sync.epochs;
        let mut todo: Vec<(crate::exact::Key, u64)> = Vec::new();
        for (key, off) in self.ws.exact_due.drain(..) {
            match self.ws.exact_copied.iter_mut().find(|(k, _)| *k == key) {
                Some((_, ep)) if *ep == epoch => {}
                Some((_, ep)) => {
                    *ep = epoch;
                    todo.push((key, off));
                }
                None => {
                    self.ws.exact_copied.push((key, epoch));
                    todo.push((key, off));
                }
            }
        }
        if todo.is_empty() {
            return;
        }
        let Some(dst) = self.snap.exact_buf else { return };
        self.end_pass();
        self.barrier_all();
        for (key, off) in todo {
            let spans = self.snap.tm.map(|t| crate::exact::exact_copy_spans(t, key.addr, key.len)).unwrap_or_default();
            if spans.is_empty() {
                let tl = umem::timeline::hole("buffer view not on 4 bytes: title memory gone before its copy", key.addr);
                self.fail("buffer view not on 4 bytes: title memory gone before its copy (stale copy read)", format!("{:#x} {tl}", key.addr));
                continue;
            }
            let plan_spans: Vec<(u64, u64)> = spans.iter().map(|s| (s.len, s.rel_off)).collect();
            if let Some((from, has_hole)) = crate::exact::exact_copy_plan(&plan_spans, key.len, key.bytes()) {
                if has_hole {
                    self.note("buffer view not on 4 bytes past its title memory (tail reads 0)", || crate::exact::exact_hole_detail(key, &spans));
                }
                self.cur_tape().push(Op::FillBuffer(dst, off + from, key.bytes() - from, 0));
                self.barrier_all();
            }
            for s in &spans {
                self.cur_tape().push(Op::CopyBuffer(
                    s.buffer,
                    dst,
                    vec![vk::BufferCopy { src_offset: s.offset, dst_offset: off + s.rel_off, size: s.len }],
                ));
            }
            self.out.exact_copies += 1;
        }
        self.barrier_all();
    }

    #[inline]
    fn pin_va(&mut self, addr: u64, len: u64) {
        if addr != 0 && len != 0 && self.out.pinned.last().copied() != Some((addr, len)) {
            self.out.pinned.push((addr, len));
        }
    }

    #[inline]
    fn device_addr_cached(&mut self, addr: u64) -> Option<u64> {
        self.pin_va(addr, 65536);
        for &(s, e, base_va) in &self.va_cache {
            if addr >= s && addr < e {
                return Some(base_va + (addr - s));
            }
        }
        let loc = self.snap.tm?.locate(addr)?;
        let slot = (self.va_hand as usize) & 3;
        self.va_hand = self.va_hand.wrapping_add(1);
        self.va_cache[slot] = (addr, addr.saturating_add(loc.remaining.max(1)), loc.device_address);
        Some(loc.device_address)
    }

    fn span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        self.pin_va(addr, len);
        let end = addr.saturating_add(len);
        for &(s, e, buf, off, va) in &self.span_cache {
            if addr >= s && end <= e && s < e {
                crate::maporder::check(addr, len);
                let delta = addr - s;
                return Some(umem::GpuLocation {
                    buffer: buf,
                    offset: off + delta,
                    device_address: va + delta,
                    remaining: e - addr,
                });
            }
        }
        let l = self.snap.tm?.locate_span(addr, len)?;
        if l.remaining < len {
            let rem = l.remaining;
            self.note(what, || format!("{addr:#x}+{len:#x} run {rem:#x}"));
        } else if l.remaining > 0 {
            let slot = (self.span_hand as usize) & 1;
            self.span_hand = self.span_hand.wrapping_add(1);
            self.span_cache[slot] = (addr, addr.saturating_add(l.remaining), l.buffer, l.offset, l.device_address);
        }
        Some(l)
    }

    #[inline]
    fn buf_range(&mut self, slot: usize, id: u64) -> Option<(u64, u64)> {
        if self.cached_buf[slot].0 != id {
            self.cached_buf[slot] = (id, self.snap.buffers.get(&id).copied());
        }
        self.cached_buf[slot].1
    }

    fn execute_indirect(&mut self, sig: u64, max: u32, args: u64, args_offset: u64, count: u64, count_offset: u64) {
        self.pre_op(INDIRECT_CLASS);
        if self.cached_sig.0 != sig {
            self.cached_sig = (sig, self.snap.signatures.get(&sig).copied());
        }
        let Some(kind) = self.cached_sig.1 else {
            self.fail("ExecuteIndirect with an unknown signature", format!("{sig:#x}"));
            return;
        };
        if max != 1 {
            self.fail("ExecuteIndirect with max != 1 (first record only)", format!("max {max}"));
        }
        let count_range = (count != 0).then(|| self.buf_range(1, count)).flatten();
        let count_address = if count != 0 {
            match count_range.and_then(|(b, _)| self.device_addr_cached(b + count_offset)) {
                Some(va) => va,
                None => {
                    self.fail(
                        "ExecuteIndirect count buffer over memory that is not committed (record runs as written)",
                        format!("{count:#x}+{count_offset:#x}"),
                    );
                    0
                }
            }
        } else {
            0
        };
        let Some((base, arg_size)) = self.buf_range(0, args) else {
            self.fail("indirect arguments in an unknown buffer", format!("{args:#x}"));
            return;
        };
        let need = match kind {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        };
        let Some(loc) = self.span(base + args_offset, need, "indirect arguments past their buffer object run") else {
            self.fail("indirect arguments over memory that is not committed", format!("{:#x}", base + args_offset));
            return;
        };
        if loc.remaining < need {
            return;
        }
        let code = match kind {
            IndirectKind::Draw => 0u32,
            IndirectKind::DrawIndexed => 1,
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => 2,
            IndirectKind::DispatchMesh => 3,
            IndirectKind::Other(t) => {
                self.fail("indirect argument type not supported", format!("{t}"));
                return;
            }
        };
        let (sbuf, _, saddr) = self.snap.scratch.unwrap();
        let off = (self.scratch_cur % SCRATCH_SLOTS) * 32;
        self.scratch_cur += 1;
        let tag_n = self.scratch_cur;
        self.out.clamp_tags.push((tag_n, self.rec.cur_pipeline));
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&code.to_le_bytes());
        pc[20..24].copy_from_slice(&(tag_n as u32).to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        let overlaps_uav = !self.ws.pro_root_uavs.is_empty()
            && self.ws.pro_root_uavs.iter().any(|&u| {
                (u >= base && u < base.saturating_add(arg_size)) || count_range.is_some_and(|(cb, csz)| u >= cb && u < cb.saturating_add(csz))
            });
        if self.clamp_pro_idx.is_some() && overlaps_uav {
            self.close_clamps();
            self.end_pass();
            let b = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
            self.cur_tape().mem_barrier2(b);
            self.out.sync.barriers += 1;
        }
        if self.clamp_pro_idx.is_none() {
            self.end_pass();
            let (pro_idx, _) = self.open_local_cb();
            if self.snap.debug_labels {
                self.out.cbs[pro_idx].push_bytes(c"sync: clamp_prologue".to_bytes_with_nul(), |at, len| Op::BeginLabel {
                    at,
                    len,
                    color: [0.95, 0.55, 0.15, 1.0],
                });
            }
            let clamp_pipe = self.snap.clamp.0;
            self.out.cbs[pro_idx].push(Op::BindPipeline(vk::PipelineBindPoint::COMPUTE, clamp_pipe));
            let (body_idx, body_cb) = self.open_local_cb();
            self.cur_cb_idx = body_idx;
            self.local_cb = body_cb;
            self.bound.0 = vk::CommandBuffer::null();
            self.clamp_pro_idx = Some(pro_idx);
            self.ws.pro_root_uavs.clear();
            self.out.sync.clamp_prologues += 1;
        }
        self.ws.epoch_clamps.push(pc);
        self.out.sync.clamps += 1;
        self.out.dirty = true;
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: sbuf, offset: off }),
        }
        self.out.indirects += 1;
    }

    fn write_label(&mut self, address: u64, value: u64, bits: u8) {
        let n: u64 = if bits == 64 { 8 } else { 4 };
        let bytes = value.to_le_bytes();
        let Some(d) = self.snap.tm.and_then(|t| t.locate_span(address, n)) else {
            let tl = umem::timeline::hole("label write into no title memory", address);
            self.fail("label write into memory umem does not back (dropped)", format!("{address:#x} = {value:#x} {tl}"));
            return;
        };
        if d.remaining < n || d.offset % 4 != 0 {
            self.fail("label write unaligned or past its buffer object run", format!("{address:#x}"));
            return;
        }
        self.pin_va(address, n);
        self.pre_op("op: copy");
        self.cur_tape().push_bytes(&bytes[..n as usize], |at, len| Op::UpdateBuffer {
            buf: d.buffer,
            offset: d.offset,
            at,
            len,
        });
        self.out.dirty = true;
    }

    fn resolve_query_data(&mut self, kind: u32, count: u32, buffer: u64, offset: u64) {
        let Some(&(base, size)) = self.snap.buffers.get(&buffer) else { return };
        let (first_word, bytes) = match kind {
            0 => (1u64 << 20, 8u64),
            1 => (1, 8),
            2 => (gpu_clock(), 8),
            3 => (0, 88),
            _ => (0, 16),
        };
        let total = u64::from(count) * bytes;
        if count == 0 || offset + total > size {
            return;
        }
        let address = base + offset;
        let Some(d) = self.snap.tm.and_then(|t| t.locate_span(address, total)) else { return };
        if d.remaining < total || d.offset % 4 != 0 || total % 4 != 0 {
            return;
        }
        self.pin_va(address, total);
        self.pre_op("op: copy");
        let mut stack = [0u8; 512];
        if (total as usize) <= stack.len() {
            let data = &mut stack[..total as usize];
            for i in 0..count as usize {
                data[i * bytes as usize..i * bytes as usize + 8].copy_from_slice(&first_word.to_le_bytes());
            }
            self.cur_tape().push_bytes(data, |at, len| Op::UpdateBuffer { buf: d.buffer, offset: d.offset, at, len });
        } else {
            let mut data = vec![0u8; total as usize];
            for i in 0..count as usize {
                data[i * bytes as usize..i * bytes as usize + 8].copy_from_slice(&first_word.to_le_bytes());
            }
            for (k, chunk) in data.chunks(65536).enumerate() {
                let off = d.offset + k as u64 * 65536;
                self.cur_tape().push_bytes(chunk, |at, len| Op::UpdateBuffer { buf: d.buffer, offset: off, at, len });
            }
        }
        self.out.dirty = true;
    }
}

pub(super) fn record_one_list(
    snap: &BackendSnap<'_>,
    spec: &TaskSpec<'_>,
    rec: &mut ListRec,
    att_written: &mut HashSet<u64>,
    ws: &mut WorkerScratch,
    out: &mut ListOut,
) {
    out.clear_for_reuse();
    att_written.clear();
    ws.pro_root_uavs.clear();
    ws.epoch_clamps.clear();
    ws.exact_due.clear();
    ws.exact_copied.clear();
    let targets = &snap.slab_targets[spec.targets.clone()];
    let clears = &snap.slab_clears[spec.clears.clone()];
    let tex_copies = &snap.slab_tex_copies[spec.tex_copies.clone()];
    let exact_reads = &snap.slab_exact_reads[spec.exact_reads.clone()];
    let mut a0 = frame::rd::Rd::new(super::liststage::args_of(spec.args_buf, &spec.calls[0]));
    let _alloc = a0.u64();
    let init_pipe = a0.u64();
    rec.reset(init_pipe);

    let mut w = WorkerCtx {
        snap,
        rec,
        out,
        cur_cb_idx: 0,
        local_cb: vk::CommandBuffer::null(),
        next_local_id: 1,
        bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
        desc_bound: [false; 2],
        pass_open: None,
        cur_rt_views: [None; 8],
        cur_rt_fmts: [vk::Format::UNDEFINED; 8],
        cur_depth_att: None,
        cur_depth_fmt: vk::Format::UNDEFINED,
        cur_view_heap_origin: None,
        cached_pipe: (u64::MAX, None, None),
        va_cache: [(0, 0, 0); 4],
        va_hand: 0,
        span_cache: [(0, 0, vk::Buffer::null(), 0, 0); 2],
        span_hand: 0,
        cached_sig: (u64::MAX, None),
        cached_buf: [(u64::MAX, None); 2],
        att_written,
        need_barrier: true,
        war_barrier: None,
        carry: spec.entry_sync,
        clamp_pro_idx: None,
        ws,
        scratch_cur: spec.scratch_base,
        clamp_head_cur: spec.clamp_head_base,
        threads_x: 0,
        target_cursor: 0,
        clear_cursor: 0,
        tex_copy_cursor: 0,
        exact_cursor: 0,
        clear_att: None,
    };
    let ops_cap = spec.calls.len().min(512);
    let (cb_idx, cb_handle) = w.open_local_cb_cap(ops_cap, ops_cap * 16);
    w.cur_cb_idx = cb_idx;
    w.local_cb = cb_handle;
    w.out.ev_calls += 1; // ListReset
    if !exact_reads.is_empty() {
        w.queue_exact_until(exact_reads, 0);
    }

    let end = spec.calls.len() - 1;
    for (idx, c) in spec.calls[1..end].iter().enumerate() {
        let call_idx = (idx + 1) as u32;
        if w.exact_cursor < exact_reads.len() {
            w.queue_exact_until(exact_reads, call_idx);
        }
        w.out.ev_calls += 1;
        let e = Entry::from_u16(c.entry).expect("validated in Stage 1");
        let mut a = frame::rd::Rd::new(super::liststage::args_of(spec.args_buf, c));
        match e {
            Entry::Draw => w.draw_call(DrawCall::Draw {
                vertex_count: a.u32(),
                instance_count: a.u32(),
                start_vertex: a.u32(),
                start_instance: a.u32(),
            }),
            Entry::DrawIndexed => w.draw_call(DrawCall::Indexed {
                index_count: a.u32(),
                instance_count: a.u32(),
                start_index: a.u32(),
                base_vertex: a.i32(),
                start_instance: a.u32(),
            }),
            Entry::Dispatch => {
                let (x, y, z) = (a.u32(), a.u32(), a.u32());
                w.dispatch_call(Some((x, y, z)), None);
            }
            Entry::DispatchX => {
                let raw = a.bytes().unwrap_or(&[]);
                let word = |i: usize| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
                let (x, y, z, flags) = (word(0), word(1), word(2), word(3));
                if flags & 0x20 != 0 {
                    w.rec.counted_threads = Some([x, y, z]);
                }
                w.dispatch_call(Some((x, y, z)), None);
                w.rec.counted_threads = None;
            }
            Entry::DispatchMesh => {
                let (x, y, z) = (a.u32(), a.u32(), a.u32());
                if y != 1 || z != 1 {
                    w.fail("mesh dispatch with y or z groups not 1 (run as x, 1, 1)", format!("{x} {y} {z}"));
                }
                w.draw_call(DrawCall::Mesh { x, y: 1, z: 1 });
            }
            Entry::DispatchMeshX => {
                let (groups, _flags, indirect, _payload) = (a.u32(), a.u64(), a.u64(), a.u64());
                if indirect != 0 {
                    w.fail("indirect DispatchMeshX dropped (as on the D3D12 path)", format!("{indirect:#x}"));
                } else {
                    w.draw_call(DrawCall::Mesh { x: groups, y: 1, z: 1 });
                }
            }
            Entry::ExecuteIndirect => {
                let (sig, max, args, off, cnt, coff) = (a.u64(), a.u32(), a.u64(), a.u64(), a.u64(), a.u64());
                w.execute_indirect(sig, max, args, off, cnt, coff);
            }
            Entry::SetPipeline => {
                w.rec.cur_pipeline = a.u64();
            }
            Entry::GraphicsTable => w.rec.set_root_table(Stage::Graphics, a.u32(), a.u64()),
            Entry::ComputeTable => w.rec.set_root_table(Stage::Compute, a.u32(), a.u64()),
            Entry::GraphicsConstant => {
                let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
                w.rec.set_root_constants(Stage::Graphics, slot, offset, &[value]);
            }
            Entry::ComputeConstant => {
                let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
                w.rec.set_root_constants(Stage::Compute, slot, offset, &[value]);
            }
            Entry::GraphicsConstants | Entry::ComputeConstants => {
                let stage = if e == Entry::ComputeConstants { Stage::Compute } else { Stage::Graphics };
                let (slot, count) = (a.u32(), a.u32());
                let values = a.bytes().unwrap_or(&[]);
                let offset = a.u32();
                let n = (count as usize).min(values.len() / 4);
                let mut buf = [0u32; 128];
                for (dst, chunk) in buf[..n].iter_mut().zip(values.chunks_exact(4)) {
                    *dst = u32::from_le_bytes(chunk.try_into().unwrap());
                }
                w.rec.set_root_constants(stage, slot, offset, &buf[..n]);
            }
            Entry::GraphicsView => w.rec.set_root_view(Stage::Graphics, a.u32(), a.u64()),
            Entry::ComputeView => w.rec.set_root_view(Stage::Compute, a.u32(), a.u64()),
            Entry::Topology => {
                w.rec.topology = a.u32();
            }
            Entry::StencilRef => {
                w.rec.list_state.stencil_ref = a.u32();
            }
            Entry::DepthBounds => {
                let (min, max) = (a.f32(), a.f32());
                w.out.pstate.set_bounds(min, max);
                w.rec.list_state.depth_bounds = [min, max];
            }
            Entry::BlendFactor => {
                let f = a.bytes().filter(|b| b.len() >= 16).map(|b| [
                    frame::rd::f32_at(b, 0),
                    frame::rd::f32_at(b, 4),
                    frame::rd::f32_at(b, 8),
                    frame::rd::f32_at(b, 12),
                ]);
                w.rec.list_state.blend_constants = f.unwrap_or([1.0; 4]);
            }
            Entry::IndexBuffer => {
                w.rec.index_view = a.bytes().and_then(IndexView::parse);
            }
            Entry::VertexBuffers => {
                let (start, _count) = (a.u32(), a.u32());
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / VertexView::SIZE;
                for (i, chunk) in b.chunks_exact(VertexView::SIZE).take(n).enumerate() {
                    if let Some(s) = w.rec.vertex_views.get_mut(start as usize + i) {
                        *s = Some(VertexView::parse_one(chunk));
                    }
                }
            }
            Entry::Viewports => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                w.rec.viewports.clear();
                for chunk in b.chunks_exact(Viewport::SIZE) {
                    w.rec.viewports.push(Viewport::parse_one(chunk));
                }
            }
            Entry::Scissors => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                w.rec.scissors.clear();
                for chunk in b.chunks_exact(Rect::SIZE) {
                    w.rec.scissors.push(Rect::parse_one(chunk));
                }
            }
            Entry::Heaps => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                w.rec.bound_heaps.clear();
                for chunk in b.chunks_exact(8) {
                    w.rec.bound_heaps.push(u64::from_le_bytes(chunk.try_into().unwrap()));
                }
                w.cur_view_heap_origin = w
                    .rec
                    .bound_heaps
                    .iter()
                    .filter_map(|i| snap.heaps.get(i))
                    .find(|x| x.kind == 0)
                    .map(|x| x.view_origin());
            }
            Entry::Targets => {
                let pt = &targets[w.target_cursor];
                debug_assert_eq!(pt.call_idx, call_idx);
                w.target_cursor += 1;
                let n = pt.n_rts as usize;
                w.rec.targets.clear();
                w.rec.targets.extend_from_slice(&pt.rts[..n]);
                w.cur_rt_views = pt.rt_views;
                w.cur_rt_fmts = pt.rt_fmts;
                let depth = pt.depth.map(|(d, _)| d);
                let ro = depth.as_ref().and_then(|d| d.desc).map_or((false, false), |dw| viewdesc::dsv_read_only(&dw));
                w.rec.list_state.dsv_read_only = ro;
                w.rec.depth_target = depth;
                w.cur_depth_att = pt.depth.map(|(_, att)| att);
                w.cur_depth_fmt = pt.depth_fmt;
            }
            Entry::Barrier => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                w.out.sync.title_barriers += 1;
                if b.chunks_exact(ResBarrier::SIZE).any(|chunk| barrier_needed_one(ResBarrier::parse_one(chunk), snap.skip_rr)) {
                    w.need_barrier = true;
                    w.war_barrier = None;
                } else {
                    w.out.sync.title_barriers_skipped += 1;
                }
            }
            Entry::BarrierGroups => {
                w.need_barrier = true;
                w.war_barrier = None;
                w.out.sync.title_barriers += 1;
            }
            Entry::BarrierGroupsFull => {
                // INVARIANT (#227): Classify raw wire groups with zero heap allocation identically
                // to `cmdstream.rs::Entry::BarrierGroupsFull` + `liststage.rs`.
                w.out.sync.title_barriers += 1;
                if !snap.skip_rr {
                    w.need_barrier = true;
                    w.war_barrier = None;
                } else {
                    match crate::sync::classify_ebarrier_groups_raw(super::liststage::args_of(spec.args_buf, c)) {
                        crate::sync::EBarrierNeed::None => {
                            w.out.sync.title_barriers_skipped += 1;
                        }
                        crate::sync::EBarrierNeed::WarOnly { src, dst } => {
                            if !w.need_barrier {
                                crate::sync::merge_war(&mut w.war_barrier, src, dst);
                            }
                        }
                        crate::sync::EBarrierNeed::Memory => {
                            w.need_barrier = true;
                            w.war_barrier = None;
                        }
                    }
                }
            }
            Entry::Sync => {
                w.need_barrier = true;
                w.war_barrier = None;
                w.out.sync.title_syncs += 1;
            }
            Entry::ClearRtv => {
                let pc = &clears[w.clear_cursor];
                debug_assert_eq!(pc.call_idx, call_idx);
                w.clear_cursor += 1;
                let _handle = a.u64();
                let cb = a.bytes().unwrap_or(&[]);
                let color = [
                    frame::rd::f32_at(cb, 0),
                    frame::rd::f32_at(cb, 4),
                    frame::rd::f32_at(cb, 8),
                    frame::rd::f32_at(cb, 12),
                ];
                let _n = a.u32();
                let rb = a.bytes().unwrap_or(&[]);
                let mut rects_buf = [Rect { left: 0, top: 0, right: 0, bottom: 0 }; 16];
                let rn = (rb.len() / Rect::SIZE).min(rects_buf.len());
                if rb.len() / Rect::SIZE <= rects_buf.len() {
                    for (dst, chunk) in rects_buf[..rn].iter_mut().zip(rb.chunks_exact(Rect::SIZE)) {
                        *dst = Rect::parse_one(chunk);
                    }
                    w.clear_color(pc, color, &rects_buf[..rn]);
                } else {
                    let rects_vec: Vec<Rect> = rb.chunks_exact(Rect::SIZE).map(Rect::parse_one).collect();
                    w.clear_color(pc, color, &rects_vec);
                }
            }
            Entry::ClearDsv => {
                let pc = &clears[w.clear_cursor];
                debug_assert_eq!(pc.call_idx, call_idx);
                w.clear_cursor += 1;
                let (_handle, flags, depth, stencil, _n) = (a.u64(), a.u32(), a.f32(), a.u8(), a.u32());
                let rb = a.bytes().unwrap_or(&[]);
                let mut rects_buf = [Rect { left: 0, top: 0, right: 0, bottom: 0 }; 16];
                let rn = (rb.len() / Rect::SIZE).min(rects_buf.len());
                if rb.len() / Rect::SIZE <= rects_buf.len() {
                    for (dst, chunk) in rects_buf[..rn].iter_mut().zip(rb.chunks_exact(Rect::SIZE)) {
                        *dst = Rect::parse_one(chunk);
                    }
                    w.clear_depth(pc, flags, depth, stencil, &rects_buf[..rn]);
                } else {
                    let rects_vec: Vec<Rect> = rb.chunks_exact(Rect::SIZE).map(Rect::parse_one).collect();
                    w.clear_depth(pc, flags, depth, stencil, &rects_vec);
                }
            }
            Entry::CopyBufferRegion => {
                let (dst, dst_off, src, src_off, len) = (a.u64(), a.u64(), a.u64(), a.u64(), a.u64());
                let (db, sb) = (snap.buffers[&dst].0, snap.buffers[&src].0);
                w.copy_memory_range(db + dst_off, sb + src_off, len);
            }
            Entry::CopyResource => {
                let (dst, src) = (a.u64(), a.u64());
                w.copy_resource(dst, src);
            }
            Entry::CopyTextureRegion | Entry::Resolve => {
                let pc = &tex_copies[w.tex_copy_cursor];
                debug_assert_eq!(pc.call_idx(), call_idx);
                w.tex_copy_cursor += 1;
                w.copy_texture_region(pc);
            }
            Entry::ResolveQueries => {
                let (_heap, kind, _first, count, buffer, offset) = (a.u64(), a.u32(), a.u32(), a.u32(), a.u64(), a.u64());
                w.resolve_query_data(kind, count, buffer, offset);
            }
            Entry::CopyMemory => {
                let (dst, src, len, _flags) = (a.u64(), a.u64(), a.u64(), a.u32());
                w.copy_memory_range(dst, src, len);
            }
            Entry::Write32 => {
                let (address, value, _a, _b) = (a.u64(), a.u32(), a.u32(), a.u32());
                w.write_label(address, u64::from(value), 32);
            }
            Entry::Write64 => {
                let (address, value, _a, flags) = (a.u64(), a.u64(), a.u32(), a.u32());
                let v = match flags {
                    1 => gpu_clock(),
                    2 => system_clock(),
                    _ => value,
                };
                w.write_label(address, v, 64);
            }
            Entry::ListResetX
            | Entry::CopyResourceX
            | Entry::CopyTextureRegionX
            | Entry::WaitValue
            | Entry::WaitValue64
            | Entry::QueryMark
            | Entry::AllocateUpload => {}
            _ => unreachable!("filtered in Stage 1"),
        }
    }

    // ListClose
    w.out.ev_calls += 1;
    w.close_clamps();
    w.end_pass();
    w.out.exit_sync = w.carry;
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_sync_matches_worker_sync_transitions() {
        let sequences: &[&[Option<&'static str>]] = &[
            // Empty list (barriers only / no ops) preserves carry!
            &[None],
            // Compute-only list -> compute-only list uses narrow CS->CS barrier (`pending_cs = true`)
            &[Some("op: dispatch"), None, Some("op: dispatch")],
            // Compute `pending_cs` followed by Graphics draw flushes `barrier_since` (`pending_cs = false`)
            &[Some("op: dispatch")],
            &[Some("op: draw"), Some("op: draw")],
            // ExecuteIndirect (`INDIRECT_CLASS` + `op: dispatch` / `op: draw`)
            &[Some(INDIRECT_CLASS), Some("op: dispatch"), None, Some(INDIRECT_CLASS), Some("op: draw")],
            // Clears and copies (`after_barrier` + `TRANSFER_WRITE` carry across lists)
            &[Some("op: clear"), Some("op: draw"), Some("op: copy")],
            &[Some("op: dispatch"), Some("op: copy")],
            &[Some("op: draw")],
            // Symmetric draw/dispatch narrowing + `to_other` tracking across mid-epoch and explicit barriers
            &[Some("op: draw"), None, Some("op: draw"), Some("op: dispatch"), Some("op: copy")],
            &[Some("op: dispatch"), None, Some("op: dispatch"), Some("op: draw"), Some("op: clear")],
        ];

        let mut sim_carry = SyncCarry::default();
        let mut worker_carry = SyncCarry::default();

        for list_ops in sequences {
            // Simulate Stage 1 `sim_op`
            let mut s_need = true;
            for &op in *list_ops {
                match op {
                    None => s_need = true,
                    Some(class) => sim_op(&mut sim_carry, &mut s_need, class),
                }
            }

            // Simulate Stage 2 `WorkerCtx::pre_op`
            let mut rec = ListRec::new();
            let mut out = ListOut::default();
            let built_empty = (
                HashMap::default(),
                HashMap::default(),
                HashMap::default(),
                HashMap::default(),
                HashMap::default(),
                HashMap::default(),
            );
            let va = crate::slotcache::Paged::default();
            let snap = BackendSnap {
                built: &built_empty.0,
                pipelines: &built_empty.1,
                heaps: &built_empty.2,
                signatures: &built_empty.3,
                buffers: &built_empty.4,
                images: &built_empty.5,
                tm: None,
                view_addr: &va,
                strides_addr: None,
                zero_buf: None,
                scratch: None,
                exact_buf: None,
                clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
                dbuf_addrs: [0, 0],
                mem_base: 0,
                has_m5: true,
                skip_rr: true,
                debug_labels: false,
                slab_targets: &[],
                slab_clears: &[],
                slab_tex_copies: &[],
                slab_exact_reads: &[],
            };
            let mut att_set = HashSet::default();
            let mut ws = WorkerScratch::default();
            let mut w = WorkerCtx {
                snap: &snap,
                rec: &mut rec,
                out: &mut out,
                cur_cb_idx: 0,
                local_cb: vk::CommandBuffer::null(),
                next_local_id: 1,
                bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
                desc_bound: [false; 2],
                pass_open: None,
                cur_rt_views: [None; 8],
                cur_rt_fmts: [vk::Format::UNDEFINED; 8],
                cur_depth_att: None,
                cur_depth_fmt: vk::Format::UNDEFINED,
                cur_view_heap_origin: None,
                cached_pipe: (u64::MAX, None, None),
                va_cache: [(0, 0, 0); 4],
                va_hand: 0,
                span_cache: [(0, 0, vk::Buffer::null(), 0, 0); 2],
                span_hand: 0,
                cached_sig: (u64::MAX, None),
                cached_buf: [(u64::MAX, None); 2],
                att_written: &mut att_set,
                need_barrier: true,
                war_barrier: None,
                carry: worker_carry,
                clamp_pro_idx: None,
                ws: &mut ws,
                scratch_cur: 0,
                clamp_head_cur: 0,
                threads_x: 0,
                target_cursor: 0,
                clear_cursor: 0,
                tex_copy_cursor: 0,
                exact_cursor: 0,
                clear_att: None,
            };
            let (idx, cb) = w.open_local_cb();
            w.cur_cb_idx = idx;
            w.local_cb = cb;
            for &op in *list_ops {
                match op {
                    None => w.need_barrier = true,
                    Some(class) => w.pre_op(class),
                }
            }
            worker_carry = w.carry;
            assert_eq!(sim_carry, worker_carry);
        }
    }

    #[test]
    fn indirect_split_after_dispatch_preserves_carry_and_splits_prologue() {
        let built_empty = (
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
        );
        let va = crate::slotcache::Paged::default();
        let snap = BackendSnap {
            built: &built_empty.0,
            pipelines: &built_empty.1,
            heaps: &built_empty.2,
            signatures: &built_empty.3,
            buffers: &built_empty.4,
            images: &built_empty.5,
            tm: None,
            view_addr: &va,
            strides_addr: None,
            zero_buf: None,
            scratch: None,
            exact_buf: None,
            clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
            dbuf_addrs: [0, 0],
            mem_base: 0,
            has_m5: true,
            skip_rr: true,
            debug_labels: false,
            slab_targets: &[],
            slab_clears: &[],
            slab_tex_copies: &[],
            slab_exact_reads: &[],
        };
        let mut rec = ListRec::new();
        let mut out = ListOut::default();
        let mut att_set = HashSet::default();
        let mut ws = WorkerScratch::default();
        let mut sim_carry = SyncCarry::default();
        let mut s_need = true;
        for class in ["op: draw", "op: dispatch", "op: draw"] {
            sim_op(&mut sim_carry, &mut s_need, class);
        }

        let mut w = WorkerCtx {
            snap: &snap,
            rec: &mut rec,
            out: &mut out,
            cur_cb_idx: 0,
            local_cb: vk::CommandBuffer::null(),
            next_local_id: 1,
            bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
            desc_bound: [false; 2],
            pass_open: None,
            cur_rt_views: [None; 8],
            cur_rt_fmts: [vk::Format::UNDEFINED; 8],
            cur_depth_att: None,
            cur_depth_fmt: vk::Format::UNDEFINED,
            cur_view_heap_origin: None,
            cached_pipe: (u64::MAX, None, None),
            va_cache: [(0, 0, 0); 4],
            va_hand: 0,
            span_cache: [(0, 0, vk::Buffer::null(), 0, 0); 2],
            span_hand: 0,
            cached_sig: (u64::MAX, None),
            cached_buf: [(u64::MAX, None); 2],
            att_written: &mut att_set,
            need_barrier: true,
            war_barrier: None,
            carry: SyncCarry::default(),
            clamp_pro_idx: None,
            ws: &mut ws,
            scratch_cur: 0,
            clamp_head_cur: 0,
            threads_x: 0,
            target_cursor: 0,
            clear_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
        };
        let (idx, cb) = w.open_local_cb();
        w.cur_cb_idx = idx;
        w.local_cb = cb;

        // Helper closure mirroring clamp_prologue open + selective overlap split check on indirect op.
        let open_or_split = |w: &mut WorkerCtx<'_, '_>, base: u64, arg_size: u64| {
            let overlaps_uav = !w.ws.pro_root_uavs.is_empty()
                && w.ws.pro_root_uavs.iter().any(|&u| u >= base && u < base.saturating_add(arg_size));
            if w.clamp_pro_idx.is_some() && overlaps_uav {
                w.close_clamps();
                w.end_pass();
                let b = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
                w.cur_tape().mem_barrier2(b);
                w.out.sync.barriers += 1;
            }
            if w.clamp_pro_idx.is_none() {
                w.end_pass();
                let (pro_idx, _) = w.open_local_cb();
                let (body_idx, body_cb) = w.open_local_cb();
                w.cur_cb_idx = body_idx;
                w.local_cb = body_cb;
                w.clamp_pro_idx = Some(pro_idx);
                w.ws.pro_root_uavs.clear();
                w.out.sync.clamp_prologues += 1;
            }
            w.ws.epoch_clamps.push([0u8; 32]);
        };

        // 1) Attachment-only indirect draw #1 + #2 share one prologue.
        w.pre_op(INDIRECT_CLASS);
        open_or_split(&mut w, 0x1000, 0x100);
        w.pre_op("op: draw");
        w.pre_op(INDIRECT_CLASS);
        open_or_split(&mut w, 0x1000, 0x100);
        assert_eq!(w.out.sync.clamp_prologues, 1);

        // 2) Dispatch writing an unrelated root UAV does NOT split the prologue (avoids empty-split spikes).
        w.pre_op("op: dispatch");
        w.ws.pro_root_uavs.push(0x9000_0000);
        w.pre_op(INDIRECT_CLASS);
        open_or_split(&mut w, 0x1000, 0x100);
        assert_eq!(w.out.sync.clamp_prologues, 1);
        assert_eq!(w.ws.pro_root_uavs, vec![0x9000_0000]);

        // 3) Dispatch writing the indirect op's argument buffer splits cleanly to a 2nd prologue.
        w.pre_op("op: dispatch");
        w.ws.pro_root_uavs.push(0x1040);
        w.pre_op(INDIRECT_CLASS);
        open_or_split(&mut w, 0x1000, 0x100);
        w.pre_op("op: draw");
        w.close_clamps();

        assert_eq!(w.out.sync.clamp_prologues, 2);
        assert_eq!(w.carry, sim_carry);
        assert!(w.out.note_agg.is_empty());
    }

    #[test]
    fn indirect_ops_use_narrow_cs_barriers_and_preserve_merged_pass() {
        let built_empty = (
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
            HashMap::default(),
        );
        let va = crate::slotcache::Paged::default();
        let snap = BackendSnap {
            built: &built_empty.0,
            pipelines: &built_empty.1,
            heaps: &built_empty.2,
            signatures: &built_empty.3,
            buffers: &built_empty.4,
            images: &built_empty.5,
            tm: None,
            view_addr: &va,
            strides_addr: None,
            zero_buf: None,
            scratch: None,
            exact_buf: None,
            clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
            dbuf_addrs: [0, 0],
            mem_base: 0,
            has_m5: true,
            skip_rr: true,
            debug_labels: false,
            slab_targets: &[],
            slab_clears: &[],
            slab_tex_copies: &[],
            slab_exact_reads: &[],
        };
        let mut rec = ListRec::new();
        let mut out = ListOut::default();
        let mut att_set = HashSet::default();
        let mut ws = WorkerScratch::default();
        let mut w = WorkerCtx {
            snap: &snap,
            rec: &mut rec,
            out: &mut out,
            cur_cb_idx: 0,
            local_cb: vk::CommandBuffer::null(),
            next_local_id: 1,
            bound: (vk::CommandBuffer::null(), [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]),
            desc_bound: [false; 2],
            pass_open: None,
            cur_rt_views: [None; 8],
            cur_rt_fmts: [vk::Format::UNDEFINED; 8],
            cur_depth_att: None,
            cur_depth_fmt: vk::Format::UNDEFINED,
            cur_view_heap_origin: None,
            cached_pipe: (u64::MAX, None, None),
            va_cache: [(0, 0, 0); 4],
            va_hand: 0,
            span_cache: [(0, 0, vk::Buffer::null(), 0, 0); 2],
            span_hand: 0,
            cached_sig: (u64::MAX, None),
            cached_buf: [(u64::MAX, None); 2],
            att_written: &mut att_set,
            need_barrier: true,
            war_barrier: None,
            carry: SyncCarry::default(),
            clamp_pro_idx: None,
            ws: &mut ws,
            scratch_cur: 0,
            clamp_head_cur: 0,
            threads_x: 0,
            target_cursor: 0,
            clear_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
        };
        let (idx, cb) = w.open_local_cb();
        w.cur_cb_idx = idx;
        w.local_cb = cb;

        // Dispatch -> barrier -> indirect draw #1 -> indirect draw #2
        w.pre_op("op: dispatch");
        w.need_barrier = true;
        w.pre_op(INDIRECT_CLASS);
        w.pre_op("op: draw");
        // Simulate open render pass from draw #1; consecutive indirect draw #2 must NOT flush ALL_COMMANDS.
        w.pass_open = Some(([TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8], 0, None, vk::Extent2D::default()));
        w.pre_op(INDIRECT_CLASS);
        assert!(w.pass_open.is_some(), "consecutive indirect draw must preserve open pass");
        w.pre_op("op: draw");
        assert_eq!(w.out.sync.barriers, 2);
        assert_eq!(w.out.sync.narrow_barriers, 2);
    }
}

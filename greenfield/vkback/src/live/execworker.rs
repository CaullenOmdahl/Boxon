//! Per-list `TapeData` translator for `live/execpar.rs`.

use super::*;

#[path = "execworker_copy.rs"]
mod copy;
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
        }
    }

    fn emit_narrow_barrier(&mut self, b: vk::MemoryBarrier2<'_>) {
        self.cur_tape().mem_barrier2(b);
        self.out.sync.barriers += 1;
        self.out.sync.narrow_barriers += 1;
    }

    fn barrier_since(&mut self) {
        let (b, is_narrow) = self.carry.pending.step_all(&mut self.carry.since, true);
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
            self.end_pass();
            self.inline_epoch(class);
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
        let continuing = class == "op: draw" && self.snap.merge_pass && self.same_pass();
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

    fn bind_cached(&mut self, bp: vk::PipelineBindPoint, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let i = usize::from(bp == vk::PipelineBindPoint::COMPUTE);
        let cb = self.local_cb;
        if self.bound.0 != cb {
            self.bound = (cb, [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]);
            self.desc_bound = [false; 2];
            self.rec.list_state.set.cb = vk::CommandBuffer::null();
        }
        if self.bound.1[i] != pipeline {
            self.cur_tape().push(Op::BindPipeline(bp, pipeline));
            self.bound.1[i] = pipeline;
        }
        if self.bound.2[i] != layout || !self.desc_bound[i] {
            let addrs = self.snap.dbuf_addrs;
            self.cur_tape().push(Op::BindDescriptors(bp, layout, addrs));
            self.bound.2[i] = layout;
            self.desc_bound[i] = true;
        }
    }

    #[inline]
    fn device_addr_cached(&mut self, addr: u64) -> Option<u64> {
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

    fn push_block(&mut self, stage: Stage, trs: &[crate::shader::Translated]) -> ([u32; 64], usize) {
        let mut w = [0u32; 64];
        let mut len = 0;
        for tr in trs {
            self.push_one(stage, tr, &mut w);
            len = len.max(tr.push_base as usize + 2 * tr.roots.len() + tr.user_dwords as usize);
        }
        if len > 64 {
            self.note("push block does not fit 256 bytes", || format!("{len} words"));
        }
        (w, len.min(64))
    }

    fn push_one(&mut self, stage: Stage, tr: &crate::shader::Translated, w: &mut [u32]) {
        for (i, (c, slot)) in tr.roots.iter().enumerate() {
            let va = match (*c, *slot) {
                ('s', 255) => self.snap.strides_addr,
                _ => match self.rec.root_view(stage, *slot) {
                    Some(a) => match self.device_addr_cached(a) {
                        Some(d) => Some(d),
                        None => {
                            self.fail("root view over memory that is not committed", format!("{c}{slot} = {a:#x}"));
                            None
                        }
                    },
                    None => {
                        self.fail("root view not set", format!("{c}{slot}"));
                        None
                    }
                },
            };
            let va = va.or_else(|| self.snap.zero_buf.map(|z| z.1)).unwrap_or(0);
            if va == 0 {
                let pipe = self.rec.cur_pipeline;
                self.fail("address 0 handed to the GPU: root view (no zero buffer)", format!("pipeline {pipe:#x} {c}{slot}"));
            }
            let at = tr.push_base as usize + 2 * i;
            if at + 1 < w.len() {
                w[at] = va as u32;
                w[at + 1] = (va >> 32) as u32;
            }
        }
        let base = tr.push_base as usize + 2 * tr.roots.len();
        let origin = self.cur_view_heap_origin;
        for u in &tr.user_words {
            let v = match u.root {
                0 => self.rec.root_const(stage, u.slot, u.dword),
                2 => match (self.rec.root_table(stage, u.slot), origin) {
                    (Some(t), Some(o)) => t.wrapping_sub(o) as u32,
                    (Some(t), None) => t as u32,
                    (None, Some(_)) => (crate::RAW_TWIN - 1) << 5,
                    (None, None) => 0,
                },
                r if r >= 6 => match r - 6 {
                    0x100 => {
                        if self.snap.mem_base == 0 {
                            let pipe = self.rec.cur_pipeline;
                            self.fail("address 0 handed to the GPU: memory base (user word 0x100)", format!("pipeline {pipe:#x}"));
                        }
                        self.snap.mem_base
                    }
                    k @ (0x101 | 0x102) => {
                        let t = self.rec.root_table(stage, u.slot).unwrap_or(0);
                        let (a, rt_nulled) = crate::VulkanBackend::decode_user_view_addr(
                            self.snap.view_addr.get_shared(t + u64::from(u.dword) * 4),
                        );
                        if a == 0 && k == 0x101 {
                            let pipe = self.rec.cur_pipeline;
                            let dword = u.dword;
                            if rt_nulled {
                                self.note(
                                    "view address 0 from nulled structure view (BOXON_RT=0)",
                                    || format!("pipeline {pipe:#x} table {t:#x} dword {dword}"),
                                );
                            } else {
                                self.fail(
                                    "address 0 handed to the GPU: view address (user word 0x101)",
                                    format!("pipeline {pipe:#x} table {t:#x} dword {dword}"),
                                );
                            }
                        }
                        if k == 0x101 { a as u32 } else { (a >> 32) as u32 }
                    }
                    0x103 => 0,
                    0x106 => self.threads_x,
                    k @ (0x104 | 0x105) => {
                        let set = self.rec.root_view(stage, u.slot);
                        let a = set.unwrap_or(0);
                        if a == 0 && k == 0x104 {
                            let pipe = self.rec.cur_pipeline;
                            if set.is_some() {
                                let slot = u.slot;
                                self.note(
                                    "root view address 0 bound by the title (user word 0x104)",
                                    || format!("pipeline {pipe:#x} slot {slot}"),
                                );
                            } else {
                                self.fail(
                                    "address 0 handed to the GPU: root address never set (user word 0x104)",
                                    format!("pipeline {pipe:#x} slot {}", u.slot),
                                );
                            }
                        }
                        if k == 0x104 { a as u32 } else { (a >> 32) as u32 }
                    }
                    k => {
                        self.fail("host user word unknown", format!("{k:#x}"));
                        0
                    }
                },
                r => {
                    self.fail("user word kind not filled", format!("root code {r}"));
                    0
                }
            };
            if base + (u.index as usize) < w.len() {
                w[base + u.index as usize] = v;
            }
        }
    }

    #[inline]
    fn lookup_pipe(&mut self, id: u64) -> (Option<&'a crate::Pipe>, Option<&'a frame::gfx::GraphicsState>) {
        if self.cached_pipe.0 != id {
            let b = self.snap.built.get(&id);
            let g = self.snap.pipelines.get(&id).and_then(|p| p.graphics.as_deref());
            self.cached_pipe = (id, b, g);
        }
        (self.cached_pipe.1, self.cached_pipe.2)
    }

    fn census_draw(&mut self, pipe: u64, g: Option<&frame::gfx::GraphicsState>) {
        let Some(g) = g else { return };
        let n = (g.rt_count as usize).min(8).min(self.rec.targets.len());
        let vkf = |f: u32, depth: bool| fmt::dxgi(f, depth).map_or(vk::Format::UNDEFINED, |f| f.0);
        for i in 0..n {
            let have = self.cur_rt_fmts[i];
            if have == vk::Format::UNDEFINED {
                continue;
            }
            let (made, host) = (vkf(g.rt_formats[i], false), vkf(g.host_rt_formats[i], false));
            if have != made {
                let rtf = g.rt_formats[i];
                self.note(
                    "census: target view format differs from the pipeline's",
                    || format!("pipeline {pipe:#x} rt {i}: pipeline {rtf} {made:?}, view {have:?}"),
                );
            }
            if have != host {
                let (rtf, hrtf) = (g.rt_formats[i], g.host_rt_formats[i]);
                self.note(
                    "census: target view the PE side's stand-in format would have mismatched",
                    || format!("pipeline {pipe:#x} rt {i}: title {rtf} host {hrtf} {host:?}, view {have:?}"),
                );
            }
        }
        if self.rec.depth_target.is_some() {
            let have = self.cur_depth_fmt;
            let (made, host) = (vkf(g.depth_format, true), vkf(g.host_depth_format, true));
            if have != vk::Format::UNDEFINED && have != made {
                let df = g.depth_format;
                self.note(
                    "census: depth view format differs from the pipeline's",
                    || format!("pipeline {pipe:#x}: pipeline {df} {made:?}, view {have:?}"),
                );
            }
            if have != vk::Format::UNDEFINED && host != have {
                let (df, hdf) = (g.depth_format, g.host_depth_format);
                self.note(
                    "census: depth view the PE side's stand-in format would have mismatched",
                    || format!("pipeline {pipe:#x}: title {df} host {hdf} {host:?}, view {have:?}"),
                );
            }
        }
    }

    fn draw_call(&mut self, call: DrawCall) {
        let call_kind_mesh = matches!(call, DrawCall::Mesh { .. } | DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. });
        let id = self.rec.cur_pipeline;
        let (built_opt, g) = self.lookup_pipe(id);
        let Some(built) = built_opt else {
            self.fail("graphics pipeline unavailable", format!("{id:#x}"));
            return;
        };
        self.census_draw(id, g);
        let (trs, pipeline, layout, vb_slots, has_root_uav) = (&built.trs, built.pipeline, built.layout, &built.vb_slots, built.has_root_uav);
        self.pre_op("op: draw");
        let (words_buf, words_len) = self.push_block(Stage::Graphics, trs);
        let words = &words_buf[..words_len];
        let keep = self.snap.merge_pass;
        let can_reuse = keep && self.same_pass();
        let mut ext = vk::Extent2D { width: 0, height: 0 };
        if can_reuse {
            ext = self.pass_open.as_ref().unwrap().3;
        } else {
            let n_colors = self.rec.targets.len();
            let mut colors = [vk::RenderingAttachmentInfo::default(); 8];
            let mut att_layers = u32::MAX;
            for i in 0..n_colors {
                let Some(att) = self.cur_rt_views[i] else {
                    self.fail("color target unavailable", format!("{:#x}", self.rec.targets[i].resource));
                    return;
                };
                ext = att.ext;
                att_layers = att_layers.min(att.layers);
                colors[i] = vk::RenderingAttachmentInfo::default()
                    .image_view(att.view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
            }
            let mut depth_att = None;
            let mut has_stencil = false;
            if self.rec.depth_target.is_some() {
                let Some(att) = self.cur_depth_att else {
                    self.fail("depth target unavailable", String::new());
                    return;
                };
                ext = att.ext;
                att_layers = att_layers.min(att.layers);
                has_stencil = att.has_stencil;
                depth_att = Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(att.view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE),
                );
            }
            let mut ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext })
                .layer_count(if att_layers == u32::MAX { 1 } else { att_layers })
                .color_attachments(&colors[..n_colors]);
            if let Some(d) = depth_att.as_ref() {
                ri = ri.depth_attachment(d);
                if has_stencil {
                    ri = ri.stencil_attachment(d);
                }
            }
            self.cur_tape().begin_rendering(&ri);
            if keep {
                let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
                let n = self.rec.targets.len().min(8);
                rts[..n].copy_from_slice(&self.rec.targets[..n]);
                self.pass_open = Some((rts, n as u8, self.rec.depth_target, ext));
            }
        }
        let (vp_buf, sc_buf, n_vp) = viewport::rects(&self.rec.viewports, &self.rec.scissors, ext);
        let (vp, sc) = (&vp_buf[..n_vp], &sc_buf[..n_vp]);
        let topo = pipestate::topology(self.rec.topology);
        self.bind_cached(vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        self.cur_tape().push_bytes(bytes, |at, len| Op::Push {
            layout,
            stages: vk::ShaderStageFlags::ALL,
            offset: 0,
            at,
            len,
        });
        self.out.pstate.pipeline = id;
        let cb = self.local_cb;
        unsafe {
            self.rec.list_state.record(
                &mut self.out.cbs[self.cur_cb_idx],
                cb,
                g,
                topo,
                call_kind_mesh,
                vp,
                sc,
                &mut self.out.pstate,
            );
        }
        self.rec.list_state.set.pipeline(!call_kind_mesh && pipejob::strides_dynamic(vb_slots.len()));
        if !call_kind_mesh {
            for &s in &**vb_slots {
                let vv = self.rec.vertex_views[s as usize];
                let (buf, off, size, stride) = match vv.and_then(|v| self.span(v.address, u64::from(v.size), "vertex buffer past its buffer object run").map(|l| (l, v))) {
                    Some((l, v)) => (l.buffer, l.offset, u64::from(v.size).min(l.remaining), u64::from(v.stride)),
                    None => {
                        let (a, tl) = (vv.map(|v| v.address), vv.map_or(String::new(), |v| umem::timeline::hole("vertex buffer over no title memory", v.address)));
                        self.fail("vertex buffer over memory that is not committed", format!("slot {s} {a:x?} {tl}"));
                        match self.snap.zero_buf {
                            Some((zb, _, zsz)) => (zb, 0, zsz, 0),
                            None => continue,
                        }
                    }
                };
                if self.rec.list_state.set.vertex_changed(s, buf, off, size, stride) {
                    self.cur_tape().push(Op::BindVertexBuffer {
                        first: s,
                        buf,
                        offset: off,
                        size: Some(size),
                        stride: Some(stride),
                    });
                }
            }
        }
        if matches!(call, DrawCall::Indexed { .. } | DrawCall::Indirect { kind: IndirectKind::DrawIndexed, .. }) {
            let iv = self
                .rec
                .index_view
                .and_then(|v| self.span(v.address, u64::from(v.size), "index buffer past its buffer object run").map(|l| (l, v)));
            match iv {
                Some((l, v)) => {
                    let (ty, isz) = if v.format == 57 { (vk::IndexType::UINT16, 2) } else { (vk::IndexType::UINT32, 4) };
                    let size = u64::from(v.size).min(l.remaining) / isz * isz;
                    match (self.snap.has_m5, self.snap.zero_buf.map(|z| z.0)) {
                        (true, _) if size > 0 => {
                            if self.rec.list_state.set.index_changed(l.buffer, l.offset, size, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer2(l.buffer, l.offset, size, ty));
                            }
                        }
                        (true, Some(z)) => {
                            self.fail("index buffer of size 0 (zero indices)", format!("{:#x}", v.address));
                            if self.rec.list_state.set.index_changed(z, 0, isz, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer2(z, 0, isz, ty));
                            }
                        }
                        _ => {
                            let (va, vs) = (v.address, v.size);
                            self.note("index buffer bound without a size (no maintenance5)", || format!("{va:#x}+{vs:#x}"));
                            if self.rec.list_state.set.index_changed(l.buffer, l.offset, u64::MAX, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer(l.buffer, l.offset, ty));
                            }
                        }
                    }
                }
                None => {
                    let a = self.rec.index_view.map(|v| v.address);
                    let tl = a.map_or(String::new(), |a| umem::timeline::hole("index buffer over no title memory", a));
                    self.fail("index buffer over memory that is not committed", format!("{a:x?} {tl}"));
                    if keep {
                        self.end_pass();
                    } else {
                        self.cur_tape().push(Op::EndRendering);
                    }
                    return;
                }
            }
        }
        let op = match call {
            DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                Op::DrawIndexed(index_count, instance_count, start_index, base_vertex, start_instance)
            }
            DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                Op::Draw(vertex_count, instance_count, start_vertex, start_instance)
            }
            DrawCall::Mesh { x, y, z } => Op::DrawMesh(x, y, z),
            DrawCall::Indirect { kind: IndirectKind::Draw, buffer, offset } => Op::DrawIndirect(buffer, offset, 1, 16),
            DrawCall::Indirect { kind: IndirectKind::DrawIndexed, buffer, offset } => Op::DrawIndexedIndirect(buffer, offset, 1, 20),
            DrawCall::Indirect { buffer, offset, .. } => Op::DrawMeshIndirect(buffer, offset, 1, 12),
        };
        self.cur_tape().push(op);
        if !keep {
            self.cur_tape().push(Op::EndRendering);
        }
        self.out.dirty = true;
        if has_root_uav {
            self.record_pro_root_uavs(Stage::Graphics, trs);
        }
        self.out.draws += 1;
        self.out.prev_pipe = id;
    }

    fn dispatch_call(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        let id = self.rec.cur_pipeline;
        let Some(built) = self.lookup_pipe(id).0 else {
            self.fail("compute pipeline unavailable", format!("{id:#x}"));
            return;
        };
        let (tr, pipeline, layout) = (&built.trs, built.pipeline, built.layout);
        let mut direct = direct;
        if let Some(threads) = self.rec.counted_threads.take() {
            let Some(size) = tr.first().and_then(|t| t.threads) else {
                self.fail("dispatch counted in threads without the program's group size (dropped)", format!("{id:#x}"));
                return;
            };
            direct = Some((
                threads[0].div_ceil(size[0].max(1)),
                threads[1].div_ceil(size[1].max(1)),
                threads[2].div_ceil(size[2].max(1)),
            ));
            self.threads_x = threads[0];
        }
        self.pre_op("op: dispatch");
        let (words_buf, words_len) = self.push_block(Stage::Compute, tr);
        let words = &words_buf[..words_len];
        self.threads_x = 0;
        self.bind_cached(vk::PipelineBindPoint::COMPUTE, pipeline, layout);
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        self.cur_tape().push_bytes(bytes, |at, len| Op::Push {
            layout,
            stages: vk::ShaderStageFlags::ALL,
            offset: 0,
            at,
            len,
        });
        match (direct, indirect) {
            (Some((x, y, z)), _) => self.cur_tape().push(Op::Dispatch(x, y, z)),
            (_, Some((b, o))) => self.cur_tape().push(Op::DispatchIndirect(b, o)),
            _ => {}
        }
        self.out.dirty = true;
        self.record_pro_root_uavs(Stage::Compute, tr);
        self.out.dispatches += 1;
        self.out.prev_pipe = id;
    }

    fn record_pro_root_uavs(&mut self, stage: Stage, trs: &[crate::shader::Translated]) {
        if self.clamp_pro_idx.is_none() {
            return;
        }
        for tr in trs {
            for (c, slot) in &tr.roots {
                if *c == 'u' {
                    if let Some(a) = self.rec.root_view(stage, *slot).filter(|&a| a != 0) {
                        if self.ws.pro_root_uavs.last() != Some(&a) {
                            self.ws.pro_root_uavs.push(a);
                        }
                    }
                }
            }
        }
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

    fn clear_rects_pass(&mut self, res: u64, att: ResolvedAtt, aspect: vk::ImageAspectFlags, value: vk::ClearValue, rects: &[vk::Rect2D], stencil_too: bool) {
        if rects.is_empty() {
            self.fail("clear rects: all outside the subresource (nothing cleared)", format!("{res:#x}"));
            return;
        }
        self.note(
            "clear rects: part of a target cleared (vkCmdClearAttachments)",
            || format!("{res:#x} {} rects, first {:?}, extent {}x{}", rects.len(), rects[0], att.ext.width, att.ext.height),
        );
        let layers = if att.layers == u32::MAX { 1 } else { att.layers.max(1) };
        self.end_pass();
        let a_info = vk::RenderingAttachmentInfo::default()
            .image_view(att.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colors = [a_info];
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: att.ext })
            .layer_count(layers);
        if aspect.contains(vk::ImageAspectFlags::COLOR) {
            ri = ri.color_attachments(&colors);
        } else {
            ri = ri.depth_attachment(&colors[0]);
            if stencil_too {
                ri = ri.stencil_attachment(&colors[0]);
            }
        }
        let clear = vec![vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: value }];
        let cr: Vec<vk::ClearRect> = rects.iter().map(|&rect| vk::ClearRect { rect, base_array_layer: 0, layer_count: layers }).collect();
        let tape = self.cur_tape();
        tape.begin_rendering(&ri);
        tape.push(Op::ClearAttachments(clear, cr));
        tape.push(Op::EndRendering);
        self.out.dirty = true;
    }

    fn clear_color(&mut self, pc: &PreClearCall, color: [f32; 4], rects: &[Rect]) {
        let t = pc.target;
        self.clear_att = Some(t.resource);
        self.pre_op("op: clear");
        let Some(img) = self.snap.images.get(&t.resource) else {
            self.fail("clear of a target without image", format!("{:#x}", t.resource));
            return;
        };
        let (image, dim) = (img.image, img.desc.dimension);
        let sub = snap_target_sub(self.snap.images, &t);
        let (mip, layer, layers) = match sub {
            Some((_, _, m, l, n, ..)) if dim != 4 => (m, l, n),
            Some((_, _, m, ..)) => (m, 0, 1),
            None => (0, 0, 1),
        };
        let view_fmt = sub.map_or(vk::Format::UNDEFINED, |s| s.1);
        let c = if self.snap.clear_convert {
            crate::clear::color_value(view_fmt, color)
        } else {
            vk::ClearColorValue { float32: color }
        };
        if let (Some(s), Some(att)) = (sub, pc.att) {
            if let Some(r) = crate::clear::clip(rects, s.5) {
                self.clear_rects_pass(t.resource, att, vk::ImageAspectFlags::COLOR, vk::ClearValue { color: c }, &r, false);
                return;
            }
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(layers);
        self.cur_tape().push(Op::ClearColor(image, vk::ImageLayout::GENERAL, c, vec![range]));
        self.out.dirty = true;
    }

    fn clear_depth(&mut self, pc: &PreClearCall, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) {
        let t = pc.target;
        self.clear_att = Some(t.resource);
        self.pre_op("op: clear");
        let Some(img) = self.snap.images.get(&t.resource) else {
            self.fail("clear of a target without image", format!("{:#x}", t.resource));
            return;
        };
        let (image, stencil_fmt) = (img.image, fmt::has_stencil(img.fmt));
        let mut aspect = vk::ImageAspectFlags::empty();
        if flags & 1 != 0 {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if flags & 2 != 0 && stencil_fmt {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let sub = snap_target_sub(self.snap.images, &t);
        let (mip, layer, layers) = sub.map_or((0, 0, 1), |(_, _, m, l, n, ..)| (m, l, n));
        let c = vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) };
        if let (Some(s), Some(att)) = (sub, pc.att) {
            if let Some(r) = crate::clear::clip(rects, s.5) {
                self.clear_rects_pass(t.resource, att, aspect, vk::ClearValue { depth_stencil: c }, &r, stencil_fmt);
                return;
            }
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(layers);
        self.cur_tape().push(Op::ClearDepth(image, vk::ImageLayout::GENERAL, c, vec![range]));
        self.out.dirty = true;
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
                } else {
                    w.out.sync.title_barriers_skipped += 1;
                }
            }
            Entry::BarrierGroups | Entry::BarrierGroupsFull => {
                w.need_barrier = true;
                w.out.sync.title_barriers += 1;
            }
            Entry::Sync => {
                w.need_barrier = true;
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
                merge_pass: true,
                clear_convert: true,
                skip_rr: true,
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
            merge_pass: true,
            clear_convert: true,
            skip_rr: true,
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
            merge_pass: true,
            clear_convert: true,
            skip_rr: true,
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

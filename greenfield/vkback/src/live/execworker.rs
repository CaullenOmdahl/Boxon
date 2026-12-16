//! Per-list `TapeData` translator for `live/execpar.rs`.
//!
//! `ExecuteIndirect` argument clamps (`queue_clamp`, `close_clamps`, `clampbatch.rs`, O42): the clamp
//! records of an epoch's window run as one `clamp.comp` dispatch recorded in the body tape at the
//! window's first clamp (a *site*: no prologue/body command-buffer split; `VKB_BATCH_CLAMP=0` keeps the
//! prologue-CB layout). The window closes at each epoch barrier, WAR barrier, argument hazard and the
//! list's end; the table of a window of two or more takes slots of the list's `clamp_head` range that
//! Stage 1 reserved, so workers never share a slot.

use super::*;
use crate::clampbatch;

#[path = "execworker_copy.rs"]
mod copy;
#[path = "execworker/dgc.rs"]
pub(super) mod dgc;
#[path = "execworker/draw.rs"]
mod draw;
pub(super) use copy::{prepare_resolve_call, resolve_dry_ok};

/// The open dynamic-rendering pass: its targets, their count, the depth target, its render extent,
/// its shading-rate attachment (#214), and any `opt_layout` color targets to return to
/// `SHADER_READ_ONLY_OPTIMAL` on `end_pass` (#313).
type OpenPass = ([TargetRef; 8], u8, Option<TargetRef>, vk::Extent2D, crate::dev::vrs::PassVrs, crate::optlayout::PassOptImgs);

struct WorkerCtx<'a, 'b> {
    snap: &'a BackendSnap<'a>,
    rec: &'b mut ListRec,
    out: &'b mut ListOut,
    cur_cb_idx: usize,
    local_cb: vk::CommandBuffer,
    next_local_id: u64,
    bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    desc_bound: [bool; 2],
    last_quad: Option<u64>,
    pass_open: Option<OpenPass>,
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
    vrs_cursor: usize,
    tex_copy_cursor: usize,
    exact_cursor: usize,
    clear_att: Option<u64>,
    dgc: dgc::DgcRun,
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
        // INVARIANT (#468): Every `Op::ExecuteDgc` must land inside the open dynamic render pass
        // before `Op::EndRendering`.
        self.flush_dgc_run();
        if let Some((_, _, _, _, _, opt_imgs)) = self.pass_open.take() {
            self.cur_tape().push(Op::EndRendering);
            if self.snap.debug_labels {
                self.cur_tape().push(Op::EndLabel);
            }
            // INVARIANT (#313): Parallel worker returns opt_layout color targets to canonical
            // SHADER_READ_ONLY_OPTIMAL at end_pass so every list/worker boundary is layout-clean.
            if !opt_imgs.is_empty() {
                let (bars, n) = opt_imgs.end_barriers();
                self.cur_tape().img_barriers2(&bars[..n]);
            }
        }
    }

    fn emit_narrow_barrier(&mut self, b: vk::MemoryBarrier2<'_>) {
        self.flush_dgc_run();
        self.cur_tape().mem_barrier2(b);
        self.out.sync.barriers += 1;
        self.out.sync.narrow_barriers += 1;
    }

    /// Records one `mode == 3` stateless layout transition on the current tape (`#313`).
    ///
    /// INVARIANT (#313): the open dynamic render pass is ended first so its `end_pass` barriers
    /// return every bound `opt_layout` target to `SHADER_READ_ONLY_OPTIMAL`, which is exactly the
    /// `old_layout` a UAV entry expects. `img_barriers2` is the same tape op the serial path
    /// records, so both replays emit identical `VkImageMemoryBarrier2`s.
    fn emit_opt_transition(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        transition: crate::optlayout::UavTransition,
    ) {
        self.end_pass();
        let bar = crate::optlayout::transition_barrier(image, range, transition);
        self.cur_tape().img_barriers2(std::slice::from_ref(&bar));
        use std::sync::atomic::Ordering::Relaxed;
        match transition {
            crate::optlayout::UavTransition::Enter { .. } => {
                crate::optlayout::OPT_UAV_ENTER.fetch_add(1, Relaxed);
            }
            crate::optlayout::UavTransition::Exit => {
                crate::optlayout::OPT_UAV_EXIT.fetch_add(1, Relaxed);
            }
            crate::optlayout::UavTransition::Discard => {}
        }
        self.out.dirty = true;
    }

    /// `mode == 3` (`#313`): stateless transitions for a decoded legacy `ResBarrier` batch.
    fn opt_legacy_transitions(&mut self, barriers: &[ResBarrier]) {
        let opt_images = self.snap.opt_images;
        if opt_images.is_empty() {
            return;
        }
        for &b in barriers {
            let ResBarrier::Transition { resource, subresource, before, after, flags } = b else { continue };
            // BEGIN_ONLY carries no state change of its own; END_ONLY does.
            if flags & 1 != 0 {
                continue;
            }
            let Some(opt) = opt_images.get(&resource).copied() else { continue };
            let Some(transition) = crate::optlayout::legacy_uav_transition(before, after) else { continue };
            let range = crate::optlayout::d3d_subresource_range(&[subresource, 0, 0, 0, 0, 0], opt.mips, opt.layers);
            self.emit_opt_transition(opt.image, range, transition);
        }
    }

    /// `mode == 3` (`#313`): stateless transitions parsed from a raw `BarrierGroupsFull` payload.
    ///
    /// Parsed with the same zero-allocation wire reader `sync::classify_ebarrier_groups_raw` uses
    /// (`optlayout::for_each_raw_texture_barrier`), so the worker never decodes a `Vec<BarrierGroup>`.
    fn opt_raw_transitions(&mut self, args: &[u8]) {
        if self.snap.opt_images.is_empty() {
            return;
        }
        let opt_images = self.snap.opt_images;
        crate::optlayout::for_each_raw_texture_barrier(args, |resource, before, after, sub| {
            let Some(opt) = opt_images.get(&resource).copied() else { return };
            let Some(transition) = crate::optlayout::uav_transition(before, after) else { return };
            let range = crate::optlayout::d3d_subresource_range(sub, opt.mips, opt.layers);
            self.emit_opt_transition(opt.image, range, transition);
        });
    }

    fn barrier_since(&mut self) {
        let (b, is_narrow) = self.carry.pending.step_all(&mut self.carry.since);
        if is_narrow {
            self.out.sync.narrow_barriers += 1;
        }
        self.cur_tape().mem_barrier2(b);
        self.out.sync.barriers += 1;
    }

    /// Closes the open clamp window: its `n` queued records become one dispatch (`clampbatch.rs`).
    ///
    /// In the body-recorded layout (`ws.clamp_site`, `VKB_BATCH_CLAMP` on) the window's site is
    /// already in the body tape with its first record, so a window of one costs nothing here and a
    /// longer one stages its table and patches the site's push constants and group count. In the
    /// prologue-CB layout (`VKB_BATCH_CLAMP=0`) the dispatch and the barrier are recorded now into
    /// the prologue's tape.
    ///
    /// INVARIANT (O42): called at every epoch barrier (`inline_epoch`), WAR barrier, argument
    /// hazard and list end, never later: the records of a window all read arguments that are final
    /// at the window's first one (D3D12 makes them final at the epoch barrier).
    fn close_clamps(&mut self) {
        // INVARIANT (#468): Flush any open DGC run before closing/patching the clamp window.
        self.flush_dgc_run();
        self.ws.pro_root_uavs.clear();
        let Some(pro_idx) = self.clamp_pro_idx.take() else { return };
        let site = self.ws.clamp_site.take();
        let clamp = self.snap.clamp;
        let dst = self.snap.scratch.map(|(_, ptr, addr)| clampbatch::TableDst { ptr, addr, head: self.clamp_head_cur });
        // SAFETY: `scratch` is the clamp ring (`2 * SCRATCH_SLOTS` records) and `queue_clamp` closes a
        // window before it holds more records than the list's reserved head range has room for.
        let plan = unsafe { clampbatch::stage(&self.ws.epoch_clamps, dst) };
        if let Some(clampbatch::Plan::Table { n, .. }) = &plan {
            self.clamp_head_cur += u64::from(*n);
        }
        if let Some(s) = site {
            if let Some(plan) = &plan {
                clampbatch::close_site(&mut self.out.cbs[s.cb], &s, plan);
                self.out.sync.clamp_dispatches += plan.dispatches() as u64;
            }
            self.ws.epoch_clamps.clear();
            return;
        }
        let pro = &mut self.out.cbs[pro_idx];
        let push = |pro: &mut TapeData, pc: &[u8; 32]| {
            pro.push_bytes(pc, |at, len| Op::Push { layout: clamp.1, stages: vk::ShaderStageFlags::COMPUTE, offset: 0, at, len });
        };
        match &plan {
            Some(clampbatch::Plan::One(pc)) => {
                push(pro, pc);
                pro.push(Op::Dispatch(1, 1, 1));
            }
            Some(clampbatch::Plan::Table { push: pc, n }) => {
                push(pro, pc);
                pro.push(Op::Dispatch(clampbatch::groups(*n as usize), 1, 1));
            }
            Some(clampbatch::Plan::Each(_)) => {
                for pc in &self.ws.epoch_clamps {
                    push(pro, pc);
                    pro.push(Op::Dispatch(1, 1, 1));
                }
            }
            None => {}
        }
        self.out.sync.clamp_dispatches += plan.as_ref().map_or(0, |p| p.dispatches() as u64);
        self.ws.epoch_clamps.clear();
        let dgc_on = self.dgc_active();
        self.out.cbs[pro_idx].mem_barrier2(clampbatch::clamp_barrier_for(dgc_on));
        self.out.sync.barriers += 1;
        if self.snap.debug_labels {
            self.out.cbs[pro_idx].push(Op::EndLabel);
        }
    }

    /// Queues the clamp record `pc` of an `ExecuteIndirect` (or indirect mesh dispatch) into the open
    /// window, opening one first, and closing the open one first when it must not take it:
    /// - `overlaps_uav`: a shader write of this epoch overlaps the record's argument or count range,
    ///   so the window closes, the write is ordered before the next clamp read
    ///   (`SHADER_WRITE -> COMPUTE_SHADER`) and a new window opens;
    /// - the window is as long as the list's table room (`clamp_head`) or the ring allows.
    ///
    /// INVARIANT (O42): both the `ExecuteIndirect` and the indirect-mesh recorders come through
    /// here, so a hazard is split the same way for each.
    fn queue_clamp(&mut self, pc: [u8; 32], overlaps_uav: bool) {
        if self.clamp_pro_idx.is_some() && overlaps_uav {
            self.flush_dgc_run();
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
        let room = (SCRATCH_SLOTS.saturating_sub(self.clamp_head_cur) as usize).clamp(1, clampbatch::MAX_BATCH);
        if self.clamp_pro_idx.is_some() && self.ws.epoch_clamps.len() >= room {
            self.flush_dgc_run();
            self.close_clamps();
        }
        if self.clamp_pro_idx.is_none() {
            self.flush_dgc_run();
            self.end_pass();
            if clampbatch::enabled() {
                self.open_clamp_site(&pc);
            } else {
                self.open_prologue_cb();
            }
            self.ws.pro_root_uavs.clear();
            self.out.sync.clamp_prologues += 1;
        }
        self.ws.epoch_clamps.push(pc);
        self.out.sync.clamps += 1;
        self.out.dirty = true;
    }

    /// The body-recorded layout: the window's clamp dispatch goes into the tape the indirect ops are
    /// in (no command-buffer split), holding `first`; the bound pipeline and descriptors are forgotten
    /// because the site binds a compute pipeline of another layout.
    fn open_clamp_site(&mut self, first: &[u8; 32]) {
        let idx = self.cur_cb_idx;
        let (pipe, layout) = self.snap.clamp;
        let dgc_on = self.dgc_active();
        let site = clampbatch::open_site_for(&mut self.out.cbs[idx], idx, pipe, layout, self.snap.debug_labels, dgc_on, first);
        self.ws.clamp_site = Some(site);
        self.clamp_pro_idx = Some(idx);
        self.bound.0 = vk::CommandBuffer::null();
        self.out.sync.barriers += 1;
    }

    /// The prologue-CB layout (`VKB_BATCH_CLAMP=0`): a command buffer of its own for the window's
    /// clamps, between the body so far and a new body.
    fn open_prologue_cb(&mut self) {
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

    /// Whether the open pass is the one the next draw needs: the same targets and the same
    /// shading-rate attachment, exactly as the serial `VulkanBackend::same_pass` (#214).
    fn same_pass(&self) -> bool {
        let want = crate::dev::vrs::want_attachment(self.rec.vrs_att, &self.snap.vrs, crate::config_overlay::vrs_mode());
        self.pass_open.as_ref().is_some_and(|(t, n, d, _, v, _)| {
            &t[..*n as usize] == self.rec.targets.as_slice() && *d == self.rec.depth_target && crate::dev::vrs::same_attachment(want, v)
        })
    }

    fn pre_op(&mut self, class: &'static str) {
        // INVARIANT (#468): Never emit a barrier, pass end, or exact copy while a DGC run is open.
        if self.dgc_is_open() && !self.dgc_pre_op_is_clean(class) {
            self.flush_dgc_run();
        }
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
        self.flush_dgc_run();
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        self.cur_tape().push(Op::MemBarrier(
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            b,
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
        let overlaps_uav = !self.ws.pro_root_uavs.is_empty()
            && self.ws.pro_root_uavs.iter().any(|&u| {
                (u >= base && u < base.saturating_add(arg_size)) || count_range.is_some_and(|(cb, csz)| u >= cb && u < cb.saturating_add(csz))
            });
        let room = (SCRATCH_SLOTS.saturating_sub(self.clamp_head_cur) as usize).clamp(1, clampbatch::MAX_BATCH);
        let will_split_clamp = self.clamp_pro_idx.is_none() || overlaps_uav || self.ws.epoch_clamps.len() >= room;
        let (dst_va, clamp_code, draw_buf, draw_off) = match self.dgc_prepare_indirect_slot(kind, will_split_clamp) {
            Some((dgc_buf, slot_off, slot_va)) => (
                slot_va + u64::from(crate::dgc::PUSH_BLOCK_BYTES),
                code | crate::dgc::CLAMP_DGC_DST_BIT,
                dgc_buf,
                slot_off + u64::from(crate::dgc::PUSH_BLOCK_BYTES),
            ),
            None => (saddr + off, code, sbuf, off),
        };
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&dst_va.to_le_bytes());
        pc[16..20].copy_from_slice(&clamp_code.to_le_bytes());
        pc[20..24].copy_from_slice(&(tag_n as u32).to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        self.queue_clamp(pc, overlaps_uav);
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: draw_buf, offset: draw_off }),
        }
        self.out.indirects += 1;
    }

    /// Clamps an indirect `DispatchMeshX` record in the existing clamp prologue and draws the
    /// clamped copy from scratch (`#170`). The title's record is never read on the CPU.
    fn record_mesh_indirect(&mut self, loc: umem::GpuLocation, at: u64) {
        let Some((sbuf, _, saddr)) = self.snap.scratch else {
            self.fail("indirect DispatchMeshX without a clamp scratch buffer (dropped)", format!("{at:#x}"));
            return;
        };
        let off = (self.scratch_cur % SCRATCH_SLOTS) * 32;
        self.scratch_cur += 1;
        let tag_n = self.scratch_cur;
        self.out.clamp_tags.push((tag_n, self.rec.cur_pipeline));
        let overlaps_uav = self.ws.pro_root_uavs.iter().any(|&u| u >= at && u < at.saturating_add(12));
        let room = (SCRATCH_SLOTS.saturating_sub(self.clamp_head_cur) as usize).clamp(1, clampbatch::MAX_BATCH);
        let will_split_clamp = self.clamp_pro_idx.is_none() || overlaps_uav || self.ws.epoch_clamps.len() >= room;
        let (dst_va, clamp_code, draw_buf, draw_off) = match self.dgc_prepare_indirect_slot(IndirectKind::DispatchMesh, will_split_clamp) {
            Some((dgc_buf, slot_off, slot_va)) => (
                slot_va + u64::from(crate::dgc::PUSH_BLOCK_BYTES),
                3u32 | crate::dgc::CLAMP_DGC_DST_BIT,
                dgc_buf,
                slot_off + u64::from(crate::dgc::PUSH_BLOCK_BYTES),
            ),
            None => (saddr + off, 3u32, sbuf, off),
        };
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&dst_va.to_le_bytes());
        pc[16..20].copy_from_slice(&clamp_code.to_le_bytes());
        pc[20..24].copy_from_slice(&(tag_n as u32).to_le_bytes());
        self.queue_clamp(pc, overlaps_uav);
        self.draw_call(crate::mesh_x_indirect(umem::GpuLocation {
            buffer: draw_buf,
            offset: draw_off,
            device_address: 0,
            remaining: 12,
        }));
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
        if let Some(sh) = self.snap.srv_shadow {
            sh.gpu_written(address, n);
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
        self.pin_va(address, total);
        if let Some(sh) = self.snap.srv_shadow {
            sh.gpu_written(address, total);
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

struct WorkerVisitor<'a, 'b, 'c> {
    w: &'c mut WorkerCtx<'a, 'b>,
    targets: &'c [PreTargetCall],
    clears: &'c [PreClearCall],
    vrs_imgs: &'c [PreVrsImage],
    tex_copies: &'c [PreparedTexCopy],
    call_idx: u32,
}

impl super::super::cmdstream::FastCmdVisitor for WorkerVisitor<'_, '_, '_> {
    const ROOT_CONST_CAP: usize = 128;
    const ALLOW_OVERSIZED_SLICES: bool = true;

    fn list_reset(&mut self, _allocator: u64, _pipeline: u64) {
        unreachable!("filtered in Stage 1");
    }
    fn list_close(&mut self) {
        unreachable!("filtered in Stage 1");
    }
    #[inline]
    fn draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        self.w.draw_call(DrawCall::Draw {
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        });
    }
    #[inline]
    fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        self.w.draw_call(DrawCall::Indexed {
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        });
    }
    #[inline]
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.w.dispatch_call(Some((x, y, z)), None);
    }
    #[inline]
    fn dispatch_x(&mut self, x: u32, y: u32, z: u32, flags: u32) {
        if flags & 0x20 != 0 {
            self.w.rec.counted_threads = Some([x, y, z]);
        }
        self.w.dispatch_call(Some((x, y, z)), None);
        self.w.rec.counted_threads = None;
    }
    fn dispatch_x_short(&mut self, _len: usize) {
        unreachable!("filtered in Stage 1");
    }
    #[inline]
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        if y != 1 || z != 1 {
            self.w.fail("mesh dispatch with y or z groups not 1 (run as x, 1, 1)", format!("{x} {y} {z}"));
        }
        self.w.draw_call(DrawCall::Mesh { x, y: 1, z: 1 });
    }
    #[inline]
    fn dispatch_mesh_x(&mut self, groups: u32, _flags: u64, indirect: u64, _payload: u64) {
        if indirect == 0 {
            self.w.draw_call(DrawCall::Mesh { x: groups, y: 1, z: 1 });
            return;
        }
        // INVARIANT (#170): the group count is in title memory; resolve the
        // record as one GPU range (never a CPU read) and draw it indirectly.
        let Some(loc) = self
            .w
            .span(indirect, 12, "indirect DispatchMeshX arguments past their buffer object run")
        else {
            self.w.fail(
                "indirect DispatchMeshX over memory that is not committed",
                format!("{indirect:#x}"),
            );
            return;
        };
        if loc.remaining < 12 {
            return;
        }
        self.w.record_mesh_indirect(loc, indirect);
    }
    #[inline]
    fn set_shading_rate(&mut self, rate: u32, comb0: u32, comb1: u32) {
        self.w.rec.shading_rate = (rate, comb0, comb1);
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
        crate::dev::vrs::note_rate(self.w.rec.shading_rate);
    }
    #[inline]
    fn set_shading_rate_image(&mut self, resource: u64) {
        // Resolved by Stage 1 (`PreVrsImage`), in call order like the targets (#214).
        let pv = &self.vrs_imgs[self.w.vrs_cursor];
        debug_assert_eq!(pv.call_idx, self.call_idx);
        self.w.vrs_cursor += 1;
        crate::dev::vrs::bump(&crate::dev::vrs::STATS.image_calls);
        self.w.rec.shading_rate_image = resource;
        self.w.rec.vrs_att = pv.att;
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_quad_sample_mask(&mut self, mask: u64) {
        self.w.rec.quad_sample_mask = mask;
    }
    #[inline]
    fn execute_indirect(&mut self, sig: u64, max: u32, args: u64, off: u64, cnt: u64, coff: u64) {
        self.w.execute_indirect(sig, max, args, off, cnt, coff);
    }
    #[inline]
    fn set_pipeline(&mut self, p: u64) {
        if self.w.rec.cur_pipeline != p {
            self.w.rec.cur_pipeline = p;
            self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
        }
    }
    #[inline]
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        // INVARIANT (#468): In Boxon's bindless descriptor-buffer backend, root tables only write
        // 32-bit offsets / view addresses into the 256-byte push-constant block (`draw::build_push_block`),
        // never altering bound VkDescriptorBuffers or pipeline state, so they do not bump `dgc_state_gen`.
        self.w.rec.set_root_table(stage, slot, handle);
    }
    #[inline]
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        self.w.rec.set_root_constants(stage, slot, offset, values);
    }
    #[inline]
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        // INVARIANT (#468): Root views only write 64-bit VAs into the 256-byte push-constant block
        // (`draw::build_push_block`) and `pro_root_uavs` (tracked per absorbed draw in `dgc_try_continue_draw`).
        self.w.rec.set_root_view(stage, slot, address);
    }
    #[inline]
    fn set_topology(&mut self, topology: u32) {
        self.w.rec.topology = topology;
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_stencil_ref(&mut self, value: u32) {
        self.w.rec.list_state.stencil_ref = value;
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.w.out.pstate.set_bounds(min, max);
        self.w.rec.list_state.depth_bounds = [min, max];
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        self.w.rec.list_state.blend_constants = factor.unwrap_or([1.0; 4]);
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_index_buffer(&mut self, view: Option<IndexView>) {
        self.w.rec.index_view = view;
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, &v) in views.iter().enumerate() {
            if let Some(s) = self.w.rec.vertex_views.get_mut(start as usize + i) {
                *s = Some(v);
            }
        }
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_viewports(&mut self, viewports: &[Viewport]) {
        self.w.rec.viewports.clear();
        self.w.rec.viewports.extend_from_slice(viewports);
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_scissors(&mut self, scissors: &[Rect]) {
        self.w.rec.scissors.clear();
        self.w.rec.scissors.extend_from_slice(scissors);
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_heaps(&mut self, heaps: &[u64]) {
        self.w.rec.bound_heaps.clear();
        self.w.rec.bound_heaps.extend_from_slice(heaps);
        self.w.cur_view_heap_origin = self
            .w
            .rec
            .bound_heaps
            .iter()
            .filter_map(|i| self.w.snap.heaps.get(i))
            .find(|x| x.kind == 0)
            .map(|x| x.view_origin());
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn set_targets(&mut self, _wt: super::super::cmdstream::WireTargets<'_>) {
        let pt = &self.targets[self.w.target_cursor];
        debug_assert_eq!(pt.call_idx, self.call_idx);
        self.w.target_cursor += 1;
        let n = pt.n_rts as usize;
        self.w.rec.targets.clear();
        self.w.rec.targets.extend_from_slice(&pt.rts[..n]);
        self.w.cur_rt_views = pt.rt_views;
        self.w.cur_rt_fmts = pt.rt_fmts;
        let depth = pt.depth.map(|(d, _)| d);
        let ro = depth.as_ref().and_then(|d| d.desc).map_or((false, false), |dw| viewdesc::dsv_read_only(&dw));
        self.w.rec.list_state.dsv_read_only = ro;
        self.w.rec.depth_target = depth;
        self.w.cur_depth_att = pt.depth.map(|(_, att)| att);
        self.w.cur_depth_fmt = pt.depth_fmt;
        self.w.rec.dgc_state_gen = self.w.rec.dgc_state_gen.wrapping_add(1);
    }
    #[inline]
    fn barrier(&mut self, barriers: &[ResBarrier]) {
        self.w.out.sync.title_barriers += 1;
        // INVARIANT (#313): mode 3 has no permanent demotion; the tape must carry the same
        // `SHADER_READ_ONLY_OPTIMAL <-> GENERAL` transitions the serial replay would emit.
        if crate::optlayout::mode() == 3 {
            self.w.opt_legacy_transitions(barriers);
        }
        if barriers.iter().any(|&x| crate::sync::res_barrier_needed(x, self.w.snap.skip_rr)) {
            self.w.need_barrier = true;
            self.w.war_barrier = None;
        } else {
            self.w.out.sync.title_barriers_skipped += 1;
        }
    }
    #[inline]
    fn barrier_groups_ptr(&mut self, _count: u32) -> bool {
        self.w.need_barrier = true;
        self.w.war_barrier = None;
        self.w.out.sync.title_barriers += 1;
        true
    }
    #[inline]
    fn barrier_groups_full(&mut self, args: &[u8]) {
        // INVARIANT (#227): Classify raw wire groups with zero heap allocation identically
        // to `cmdstream.rs::barrier_groups_full` + `liststage.rs`.
        self.w.out.sync.title_barriers += 1;
        // INVARIANT (#313): mode 3's stateless UAV transitions, parsed from the same raw payload.
        if crate::optlayout::mode() == 3 {
            self.w.opt_raw_transitions(args);
        }
        if !self.w.snap.skip_rr {
            self.w.need_barrier = true;
            self.w.war_barrier = None;
        } else {
            match crate::sync::classify_ebarrier_groups_raw(args) {
                crate::sync::EBarrierNeed::None => {
                    self.w.out.sync.title_barriers_skipped += 1;
                }
                crate::sync::EBarrierNeed::WarOnly { src, dst } => {
                    if !self.w.need_barrier {
                        crate::sync::merge_war(&mut self.w.war_barrier, src, dst);
                    }
                }
                crate::sync::EBarrierNeed::Memory => {
                    self.w.need_barrier = true;
                    self.w.war_barrier = None;
                }
            }
        }
    }
    #[inline]
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {
        self.w.need_barrier = true;
        self.w.war_barrier = None;
        self.w.out.sync.title_syncs += 1;
    }
    #[inline]
    fn clear_rtv(&mut self, _handle: u64, color: [f32; 4], rects: &[Rect]) {
        let pc = &self.clears[self.w.clear_cursor];
        debug_assert_eq!(pc.call_idx, self.call_idx);
        self.w.clear_cursor += 1;
        self.w.clear_color(pc, color, rects);
    }
    #[inline]
    fn clear_dsv(&mut self, _handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) {
        let pc = &self.clears[self.w.clear_cursor];
        debug_assert_eq!(pc.call_idx, self.call_idx);
        self.w.clear_cursor += 1;
        self.w.clear_depth(pc, flags, depth, stencil, rects);
    }
    #[inline]
    fn clear_uav(&mut self, _float: bool, _handle: u64, _words: Option<[u32; 3]>, _resource: u64, _values: [u32; 4], _rects: &[Rect]) {
        let pc = &self.clears[self.w.clear_cursor];
        debug_assert_eq!(pc.call_idx, self.call_idx);
        self.w.clear_cursor += 1;
        self.w.clear_uav(pc);
    }
    #[inline]
    fn copy_buffer_region(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64) {
        let (db, sb) = (self.w.snap.buffers[&dst].0, self.w.snap.buffers[&src].0);
        self.w.copy_memory_range(db + dst_offset, sb + src_offset, len);
    }
    #[inline]
    fn copy_resource(&mut self, dst: u64, src: u64) {
        self.w.copy_resource(dst, src);
    }
    #[inline]
    fn copy_texture_region(&mut self, _args: &[u8]) -> bool {
        let pc = &self.tex_copies[self.w.tex_copy_cursor];
        debug_assert_eq!(pc.call_idx(), self.call_idx);
        self.w.tex_copy_cursor += 1;
        self.w.copy_texture_region(pc);
        true
    }
    #[inline]
    fn resolve(&mut self, _dst: u64, _dst_sub: u32, _src: u64, _src_sub: u32, _format: u32) {
        let pc = &self.tex_copies[self.w.tex_copy_cursor];
        debug_assert_eq!(pc.call_idx(), self.call_idx);
        self.w.tex_copy_cursor += 1;
        self.w.copy_texture_region(pc);
    }
    #[inline]
    fn resolve_queries(&mut self, _heap: u64, kind: u32, _first: u32, count: u32, buffer: u64, offset: u64) {
        self.w.resolve_query_data(kind, count, buffer, offset);
    }
    #[inline]
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _flags: u32) {
        self.w.copy_memory_range(dst, src, len);
    }
    #[inline]
    fn write32(&mut self, address: u64, value: u32, _a: u32, _b: u32) {
        self.w.write_label(address, u64::from(value), 32);
    }
    #[inline]
    fn write64(&mut self, address: u64, value: u64, _a: u32, flags: u32) {
        self.w.write_label(address, super::super::cmdstream::write64_value(value, flags), 64);
    }
    #[inline]
    fn wait_value(&mut self, _address: u64, _op: u32, _value: u64, _bits: u8) {}
    #[inline]
    fn query_mark(&mut self, _heap: u64, _a: u32, _b: u32) {}
    #[inline]
    fn allocate_upload(&mut self, _size: u64, _alignment: u64, _address: u64) {}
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
    ws.clamp_site = None;
    ws.exact_due.clear();
    ws.exact_copied.clear();
    ws.dgc_seqs.clear();
    let targets = &snap.slab_targets[spec.targets.clone()];
    let clears = &snap.slab_clears[spec.clears.clone()];
    let vrs_imgs = &snap.slab_vrs[spec.vrs_imgs.clone()];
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
        last_quad: None,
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
        vrs_cursor: 0,
        tex_copy_cursor: 0,
        exact_cursor: 0,
        clear_att: None,
        dgc: dgc::DgcRun::default(),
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
    let mut visitor = WorkerVisitor {
        w: &mut w,
        targets,
        clears,
        vrs_imgs,
        tex_copies,
        call_idx: 0,
    };
    for (idx, c) in spec.calls[1..end].iter().enumerate() {
        let call_idx = (idx + 1) as u32;
        if visitor.w.exact_cursor < exact_reads.len() {
            visitor.w.queue_exact_until(exact_reads, call_idx);
        }
        visitor.w.out.ev_calls += 1;
        visitor.call_idx = call_idx;
        let e = Entry::from_u16(c.entry).expect("validated in Stage 1");
        let args = super::liststage::args_of(spec.args_buf, c);
        let handled = super::super::cmdstream::dispatch_wire_entry(&mut visitor, e, args);
        debug_assert!(handled, "filtered in Stage 1: {e:?}");
    }

    // ListClose
    w.out.ev_calls += 1;
    w.flush_dgc_run();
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
                opt_images: &built_empty.6,
                tm: None,
                srv_shadow: None,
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
                slab_vrs: &[],
                vrs: Default::default(),
                slab_tex_copies: &[],
                slab_exact_reads: &[],
                dgc: None,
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
                last_quad: None,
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
                vrs_cursor: 0,
                tex_copy_cursor: 0,
                exact_cursor: 0,
                clear_att: None,
                dgc: dgc::DgcRun::default(),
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

    /// Runs `f` on a bare worker (no backend state), its first command buffer open.
    fn with_worker<R>(f: impl FnOnce(&mut WorkerCtx<'_, '_>) -> R) -> R {
        with_worker_cfg(None, false, f)
    }

    /// `with_worker` with a clamp `scratch` (the ring's mapping and device address) and debug labels.
    fn with_worker_cfg<R>(scratch: Option<(vk::Buffer, *mut u8, u64)>, labels: bool, f: impl FnOnce(&mut WorkerCtx<'_, '_>) -> R) -> R {
        let built_empty = (
            HashMap::default(),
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
            opt_images: &built_empty.6,
            tm: None,
            srv_shadow: None,
            view_addr: &va,
            strides_addr: None,
            zero_buf: None,
            scratch,
            exact_buf: None,
            clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
            dbuf_addrs: [0, 0],
            mem_base: 0,
            has_m5: true,
            skip_rr: true,
            debug_labels: labels,
            slab_targets: &[],
            slab_clears: &[],
            slab_vrs: &[],
            vrs: Default::default(),
            slab_tex_copies: &[],
            slab_exact_reads: &[],
            dgc: None,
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
            last_quad: None,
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
            vrs_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
            dgc: dgc::DgcRun::default(),
        };
        let (idx, cb) = w.open_local_cb();
        w.cur_cb_idx = idx;
        w.local_cb = cb;
        f(&mut w)
    }

    /// #213: a UAV clear is one `op: copy` for the worker whatever Stage 1 resolved (what
    /// `SyncStep::Copy` simulates), and an image plan tapes `vkCmdClearColorImage` in GENERAL layout.
    #[test]
    fn uav_clear_is_one_copy_op_and_tapes_the_clear() {
        use crate::uavclear::{BufferClear, ImageClear, UavPlan};
        let mut sim = SyncCarry::default();
        let mut need = true;
        sim_op(&mut sim, &mut need, "op: copy");
        let call = |plan| PreClearCall {
            call_idx: 0,
            target: TargetRef { handle: 0, resource: 0, desc: None, depth: false },
            att: None,
            uav: Some(plan),
        };
        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let image = ImageClear { id: 1, image: vk::Image::null(), range, value: vk::ClearColorValue { uint32: [0; 4] }, part: None };
        with_worker(|w| {
            w.clear_uav(&call(UavPlan::Image(image)));
            assert_eq!(w.carry, sim);
            let ops = &w.out.cbs.iter().flat_map(|c| c.ops.iter()).collect::<Vec<_>>();
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::ClearColor(_, vk::ImageLayout::GENERAL, _, r) if r.len() == 1)).count(), 1);
            assert!(w.out.dirty);
        });
        for plan in [UavPlan::Nothing, UavPlan::Skip("test")] {
            with_worker(|w| {
                w.clear_uav(&call(plan));
                assert_eq!(w.carry, sim);
                assert!(w.out.cbs.iter().all(|c| !c.ops.iter().any(|o| matches!(o, Op::ClearColor(..) | Op::FillBuffer(..)))));
            });
        }
        // Buffer memory the snapshot cannot locate: still the one copy op, no fill, a failure noted.
        with_worker(|w| {
            w.clear_uav(&call(UavPlan::Buffer(BufferClear { runs: vec![(0x1000, 16)], pattern: 0 })));
            assert_eq!(w.carry, sim);
            assert!(w.out.cbs.iter().all(|c| !c.ops.iter().any(|o| matches!(o, Op::FillBuffer(..)))));
        });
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
            HashMap::default(),
        );
        let mut ring = vec![0u8; 2 * SCRATCH_SLOTS as usize * 32];
        let va = crate::slotcache::Paged::default();
        let snap = BackendSnap {
            built: &built_empty.0,
            pipelines: &built_empty.1,
            heaps: &built_empty.2,
            signatures: &built_empty.3,
            buffers: &built_empty.4,
            images: &built_empty.5,
            opt_images: &built_empty.6,
            tm: None,
            srv_shadow: None,
            view_addr: &va,
            strides_addr: None,
            zero_buf: None,
            scratch: Some((vk::Buffer::null(), ring.as_mut_ptr(), 0x1000_0000)),
            exact_buf: None,
            clamp: (vk::Pipeline::null(), vk::PipelineLayout::null()),
            dbuf_addrs: [0, 0],
            mem_base: 0,
            has_m5: true,
            skip_rr: true,
            debug_labels: false,
            slab_targets: &[],
            slab_clears: &[],
            slab_vrs: &[],
            vrs: Default::default(),
            slab_tex_copies: &[],
            slab_exact_reads: &[],
            dgc: None,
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
            last_quad: None,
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
            vrs_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
            dgc: dgc::DgcRun::default(),
        };
        let (idx, cb) = w.open_local_cb();
        w.cur_cb_idx = idx;
        w.local_cb = cb;

        // The recorder's own clamp queue, with the overlap test the two indirect recorders run.
        let open_or_split = |w: &mut WorkerCtx<'_, '_>, base: u64, arg_size: u64| {
            let overlaps_uav = !w.ws.pro_root_uavs.is_empty() && w.ws.pro_root_uavs.iter().any(|&u| u >= base && u < base.saturating_add(arg_size));
            w.queue_clamp([0u8; 32], overlaps_uav);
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
            opt_images: &built_empty.6,
            tm: None,
            srv_shadow: None,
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
            slab_vrs: &[],
            vrs: Default::default(),
            slab_tex_copies: &[],
            slab_exact_reads: &[],
            dgc: None,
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
            last_quad: None,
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
            vrs_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
            dgc: dgc::DgcRun::default(),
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
        w.pass_open = Some(([TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8], 0, None, vk::Extent2D::default(), crate::dev::vrs::PassVrs::default(), crate::optlayout::PassOptImgs::default()));
        w.pre_op(INDIRECT_CLASS);
        assert!(w.pass_open.is_some(), "consecutive indirect draw must preserve open pass");
        w.pre_op("op: draw");
        assert_eq!(w.out.sync.barriers, 2);
        assert_eq!(w.out.sync.narrow_barriers, 2);
    }

    // ---- Batched ExecuteIndirect clamps (O42) ----

    fn ring() -> Vec<u8> {
        vec![0u8; 2 * SCRATCH_SLOTS as usize * 32]
    }

    fn clamp_rec(i: u32) -> [u8; 32] {
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&(0x10_0000_0000u64 + u64::from(i) * 20).to_le_bytes());
        pc[8..16].copy_from_slice(&(0x20_0000_0000u64 + u64::from(i) * 32).to_le_bytes());
        pc[16..20].copy_from_slice(&(i % 4).to_le_bytes());
        pc[20..24].copy_from_slice(&(i + 1).to_le_bytes());
        pc[24..32].copy_from_slice(&(if i.is_multiple_of(3) { 0x30_0000_0000u64 + u64::from(i) * 4 } else { 0 }).to_le_bytes());
        pc
    }

    /// Every `Dispatch` of every tape of the list: (tape, x, y, z).
    fn dispatches(w: &WorkerCtx<'_, '_>) -> Vec<(usize, u32, u32, u32)> {
        w.out.cbs.iter().enumerate().flat_map(|(i, t)| t.ops.iter().filter_map(move |o| if let Op::Dispatch(x, y, z) = o { Some((i, *x, *y, *z)) } else { None })).collect()
    }

    /// The push constants of the `n`th clamp-pipeline `Push` of tape `cb`.
    fn pushes(w: &WorkerCtx<'_, '_>, cb: usize) -> Vec<[u8; 32]> {
        let t = &w.out.cbs[cb];
        t.ops.iter().filter_map(|o| if let Op::Push { at, len: 32, .. } = o { Some(t.bytes[*at as usize..*at as usize + 32].try_into().unwrap()) } else { None }).collect()
    }

    /// The table a `Plan::Table` push names, read back from `mem` (the ring) as records.
    fn table_of(mem: &[u8], base: u64, push: &[u8; 32]) -> Vec<[u8; 32]> {
        let addr = u64::from_le_bytes(push[..8].try_into().unwrap());
        let n = u32::from_le_bytes(push[20..24].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(push[16..20].try_into().unwrap()), clampbatch::TABLE_KIND);
        let off = (addr - base) as usize;
        mem[off..off + n * 32].as_chunks::<32>().0.to_vec()
    }

    #[test]
    fn many_clamps_of_an_epoch_are_one_table_dispatch_in_the_body_tape() {
        for n in [2u32, 63, 64, 65, 130, 4259] {
            let mut mem = ring();
            let (ptr, base) = (mem.as_mut_ptr(), 0x4000_0000u64);
            with_worker_cfg(Some((vk::Buffer::null(), ptr, base)), false, |w| {
                for i in 0..n {
                    w.queue_clamp(clamp_rec(i), false);
                }
                w.close_clamps();
                assert_eq!(w.out.cbs.len(), 1, "{n} clamps: no prologue or body command buffer is split off");
                assert_eq!(dispatches(w), vec![(0, n.div_ceil(64), 1, 1)], "{n} clamps are one dispatch of ceil(n / 64) groups");
                assert_eq!((w.out.sync.clamps, w.out.sync.clamp_prologues, w.out.sync.clamp_dispatches), (u64::from(n), 1, 1));
                assert_eq!(w.clamp_head_cur, u64::from(n), "the table takes n slots of the list's head range");
                let table = table_of(&mem, base, &pushes(w, 0)[0]);
                let want: Vec<[u8; 32]> = (0..n).map(clamp_rec).collect();
                assert_eq!(table, want, "byte for byte the records the single dispatches would have pushed");
                assert!(w.clamp_pro_idx.is_none() && w.ws.clamp_site.is_none() && w.ws.epoch_clamps.is_empty());
            });
        }
    }

    #[test]
    fn one_clamp_is_a_single_record_dispatch_with_no_table_and_forgets_the_bound_pipeline() {
        let mut mem = ring();
        with_worker_cfg(Some((vk::Buffer::null(), mem.as_mut_ptr(), 0x4000_0000)), false, |w| {
            w.bound.0 = ash::vk::Handle::from_raw(77);
            w.queue_clamp(clamp_rec(5), false);
            assert!(w.bound.0 == vk::CommandBuffer::null(), "the compute pipeline of another layout was bound: rebind everything");
            w.close_clamps();
            assert_eq!(dispatches(w), vec![(0, 1, 1, 1)]);
            assert_eq!(pushes(w, 0), vec![clamp_rec(5)]);
            assert_eq!(w.clamp_head_cur, 0, "a single record needs no table slot");
        });
    }

    #[test]
    fn a_site_is_in_order_bind_push_dispatch_then_the_clamp_barrier_before_the_indirect_op() {
        let mut mem = ring();
        with_worker_cfg(Some((vk::Buffer::null(), mem.as_mut_ptr(), 0x4000_0000)), true, |w| {
            w.cur_tape().push(Op::EndRendering); // a draw's pass the site must come after
            w.queue_clamp(clamp_rec(0), false);
            w.cur_tape().push(Op::DrawIndirect(vk::Buffer::null(), 0, 1, 0));
            w.close_clamps();
            let k: Vec<&str> = w
                .out
                .cbs[0]
                .ops
                .iter()
                .map(|o| match o {
                    Op::EndRendering => "end",
                    Op::BeginLabel { .. } => "label",
                    Op::BindPipeline(..) => "bind",
                    Op::Push { .. } => "push",
                    Op::Dispatch(..) => "dispatch",
                    Op::MemBarrier2(_) => "barrier",
                    Op::EndLabel => "endlabel",
                    Op::DrawIndirect(..) => "indirect",
                    _ => "other",
                })
                .collect();
            assert_eq!(k, ["end", "label", "bind", "push", "dispatch", "barrier", "endlabel", "indirect"]);
        });
    }

    #[test]
    fn a_shader_write_to_the_arguments_flushes_the_window_with_a_barrier_and_opens_another() {
        let mut mem = ring();
        let (ptr, base) = (mem.as_mut_ptr(), 0x4000_0000u64);
        with_worker_cfg(Some((vk::Buffer::null(), ptr, base)), false, |w| {
            for i in 0..3 {
                w.queue_clamp(clamp_rec(i), false);
            }
            // A dispatch of the epoch wrote the next record's arguments: its clamp must read them after it.
            w.queue_clamp(clamp_rec(3), true);
            w.queue_clamp(clamp_rec(4), false);
            w.close_clamps();
            assert_eq!(w.out.cbs.len(), 1, "a flush is no command-buffer split either");
            assert_eq!(dispatches(w), vec![(0, 1, 1, 1), (0, 1, 1, 1)]);
            assert_eq!((w.out.sync.clamp_prologues, w.out.sync.clamp_dispatches), (2, 2));
            let ops = &w.out.cbs[0].ops;
            let first = ops.iter().position(|o| matches!(o, Op::Dispatch(..))).unwrap();
            let second = ops.iter().rposition(|o| matches!(o, Op::Dispatch(..))).unwrap();
            let hazard = ops[first..second]
                .iter()
                .filter(|o| matches!(o, Op::MemBarrier2(b) if b.src_access_mask == vk::AccessFlags2::SHADER_WRITE && b.dst_stage_mask == vk::PipelineStageFlags2::COMPUTE_SHADER))
                .count();
            assert_eq!(hazard, 1, "SHADER_WRITE -> COMPUTE_SHADER between the two windows");
            let p = pushes(w, 0);
            assert_eq!(table_of(&mem, base, &p[0]), (0..3).map(clamp_rec).collect::<Vec<_>>(), "window one is the first three records");
            assert_eq!(table_of(&mem, base, &p[1]), vec![clamp_rec(3), clamp_rec(4)], "window two starts at the flushed record");
        });
    }

    #[test]
    fn an_epoch_barrier_closes_the_window_so_no_clamp_crosses_it() {
        let mut mem = ring();
        let (ptr, base) = (mem.as_mut_ptr(), 0x4000_0000u64);
        with_worker_cfg(Some((vk::Buffer::null(), ptr, base)), false, |w| {
            w.queue_clamp(clamp_rec(0), false);
            w.queue_clamp(clamp_rec(1), false);
            w.inline_epoch("op: draw");
            assert!(w.clamp_pro_idx.is_none(), "the epoch barrier closed the window");
            w.queue_clamp(clamp_rec(2), false);
            w.queue_clamp(clamp_rec(3), false);
            w.close_clamps();
            assert_eq!(dispatches(w), vec![(0, 1, 1, 1), (0, 1, 1, 1)], "one table dispatch an epoch");
            assert_eq!(w.out.sync.clamp_prologues, 2);
            let p = pushes(w, 0);
            let (t0, t1) = (table_of(&mem, base, &p[0]), table_of(&mem, base, &p[1]));
            assert_eq!((t0, t1), (vec![clamp_rec(0), clamp_rec(1)], vec![clamp_rec(2), clamp_rec(3)]));
            assert_eq!(w.clamp_head_cur, 4, "the two tables take disjoint slots");
        });
    }

    #[test]
    fn a_window_never_outgrows_the_list_s_table_room() {
        let mut mem = ring();
        let (ptr, base) = (mem.as_mut_ptr(), 0x4000_0000u64);
        with_worker_cfg(Some((vk::Buffer::null(), ptr, base)), false, |w| {
            w.clamp_head_cur = SCRATCH_SLOTS - 3;
            for i in 0..5 {
                w.queue_clamp(clamp_rec(i), false);
            }
            w.close_clamps();
            assert!(w.clamp_head_cur <= SCRATCH_SLOTS, "no table written past the ring");
            assert_eq!(dispatches(w).len(), 3, "a table of the 3 slots left, then a single record twice");
            assert!(matches!(w.out.cbs[0].ops.iter().find(|o| matches!(o, Op::Dispatch(..))), Some(Op::Dispatch(1, 1, 1))));
            assert_eq!(w.out.sync.clamps, 5);
        });
    }

    #[test]
    fn the_prologue_cb_layout_stays_for_the_ab_and_runs_the_same_table() {
        let mut mem = ring();
        let (ptr, base) = (mem.as_mut_ptr(), 0x4000_0000u64);
        with_worker_cfg(Some((vk::Buffer::null(), ptr, base)), true, |w| {
            // VKB_BATCH_CLAMP=0: a prologue command buffer between the body so far and a new body.
            w.open_prologue_cb();
            w.ws.epoch_clamps.extend((0..70).map(clamp_rec));
            assert_eq!((w.out.cbs.len(), w.cur_cb_idx), (3, 2));
            w.close_clamps();
            assert_eq!(dispatches(w), vec![(1, 2, 1, 1)], "ceil(70 / 64) groups, in the prologue's tape only");
            assert!(w.out.cbs[0].ops.is_empty() && !w.out.cbs[2].ops.iter().any(|o| matches!(o, Op::Dispatch(..))));
            assert!(matches!(w.out.cbs[1].ops.last(), Some(Op::EndLabel)));
            let want: Vec<[u8; 32]> = (0..70).map(clamp_rec).collect();
            assert_eq!(table_of(&mem, base, &pushes(w, 1)[0]), want);
            assert_eq!(w.out.sync.clamp_dispatches, 1);
        });
    }

    #[test]
    fn bind_cached_splits_full_descriptor_bind_from_embedded_sampler_layout_switch() {
        with_worker(|w| {
            let p1 = ash::vk::Handle::from_raw(101);
            let p2 = ash::vk::Handle::from_raw(102);
            let p3 = ash::vk::Handle::from_raw(103);
            let l1 = ash::vk::Handle::from_raw(201);
            let l2 = ash::vk::Handle::from_raw(202);
            let gfx = vk::PipelineBindPoint::GRAPHICS;

            w.bind_cached(gfx, p1, l1);
            w.bind_cached(gfx, p2, l1); // same layout -> pipeline bind only, no descriptor or sampler bind
            w.bind_cached(gfx, p3, l2); // different layout -> set-2 embedded samplers only, no full BindDescriptors
            w.bind_cached(gfx, p3, l2); // identical -> no ops

            let ops: Vec<&str> = w.out.cbs[0].ops.iter().map(|o| match o {
                Op::BindPipeline(_, _) => "pipe",
                Op::BindDescriptors(_, _, _) => "desc",
                Op::BindEmbeddedSamplers(_, _) => "samp",
                _ => "other",
            }).collect();
            assert_eq!(ops, vec!["pipe", "desc", "pipe", "pipe", "samp"]);

            // After a foreign-layout reset (`bound.0 = null`), full BindDescriptors runs again and last_quad clears.
            w.last_quad = Some(u64::MAX);
            w.bound.0 = vk::CommandBuffer::null();
            w.bind_cached(gfx, p1, l1);
            assert_eq!(w.last_quad, None);
            assert!(matches!(w.out.cbs[0].ops.last(), Some(Op::BindDescriptors(..))));
        });
    }
}

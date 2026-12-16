//! Per-worker `VK_EXT_device_generated_commands` (DGC) run coalescing for `live/execworker.rs` (`#468`).
//!
//! # Ownership & Threading
//! - [`DgcRun`] lives inside `WorkerCtx` for the duration of one command list.
//! - [`WorkerStreamChunk`] and the reusable `Vec<PendingSeq>` live in [`super::WorkerScratch`] on
//!   each `vkback-list*` worker thread's TLS, so parallel workers hold strictly disjoint contiguous
//!   token-stream chunks without locking or per-run heap allocations.
//!
//! # Invariants (`#468`)
//! - **Descriptor & state continuity:** A run continues ONLY when `pipe_id`, `ListRec::dgc_state_gen`
//!   (which bumps on every setter other than `set_root_constants` and `set_quad_sample_mask`),
//!   `DgcAction`, direct/indirect mode, open pass (`same_pass`), and no-barrier state are unchanged.
//! - **Pass & op ordering:** While `DgcRun::open` is true, the render pass is open and no other op
//!   may be pushed to `cur_tape()` until [`WorkerCtx::flush_dgc_run`] emits either one
//!   `Op::ExecuteDgc` (invalidating `last_quad = None`) or the buffered normal `Op::Push` +
//!   `Op::Draw*` sequence in exact original order.
//! - **Clamp-window ordering:** For indirect runs (`clamp.comp` bit 64), `flush_dgc_run` runs
//!   before any clamp window closes or splits so `Op::ExecuteDgc` always follows the site's
//!   `COMPUTE_SHADER -> COMMAND_PREPROCESS | DRAW_INDIRECT` barrier.

use super::*;
use crate::dgc::{DGC_MAX_SEQ, DgcAction, DgcOp, WORKER_STREAM_CHUNK, pack_push_block};
use std::sync::atomic::Ordering;

/// Per-worker contiguous sub-allocation carved lock-free from the active generation's stream arena.
#[derive(Clone, Copy)]
pub(in crate::live) struct WorkerStreamChunk {
    pub(in crate::live) buf: vk::Buffer,
    pub(in crate::live) ptr: *mut u8,
    pub(in crate::live) base_addr: u64,
    pub(in crate::live) base_off: u64,
    pub(in crate::live) cur: u64,
    pub(in crate::live) end: u64,
}

impl Default for WorkerStreamChunk {
    fn default() -> Self {
        Self {
            buf: vk::Buffer::null(),
            ptr: std::ptr::null_mut(),
            base_addr: 0,
            base_off: 0,
            cur: 0,
            end: 0,
        }
    }
}

// SAFETY: Each `WorkerStreamChunk` lives in thread-local `WorkerScratch` and owns a disjoint slice
// claimed from `ArenaGen::alloc_stream_chunk`.
unsafe impl Send for WorkerStreamChunk {}

/// Buffered draw action for fallback normal emission (and direct DGC payload writing).
#[derive(Clone, Copy)]
pub(in crate::live) enum PendingDraw {
    Draw {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    Indexed {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    Mesh {
        x: u32,
        y: u32,
        z: u32,
    },
    Indirect {
        kind: IndirectKind,
        buffer: vk::Buffer,
        offset: u64,
    },
}

impl PendingDraw {
    #[inline]
    fn to_op(self) -> Op {
        match self {
            Self::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                Op::Draw(vertex_count, instance_count, start_vertex, start_instance)
            }
            Self::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                Op::DrawIndexed(index_count, instance_count, start_index, base_vertex, start_instance)
            }
            Self::Mesh { x, y, z } => Op::DrawMesh(x, y, z),
            Self::Indirect { kind: IndirectKind::Draw, buffer, offset } => Op::DrawIndirect(buffer, offset, 1, 16),
            Self::Indirect { kind: IndirectKind::DrawIndexed, buffer, offset } => {
                Op::DrawIndexedIndirect(buffer, offset, 1, 20)
            }
            Self::Indirect { buffer, offset, .. } => Op::DrawMeshIndirect(buffer, offset, 1, 12),
        }
    }

    /// Writes the direct action record at `dst` (`12 / 16 / 20 B`).
    ///
    /// # Safety
    /// `dst` must be valid for `action.action_bytes()` writable bytes.
    #[inline]
    unsafe fn write_direct_action(self, dst: *mut u8) {
        match self {
            Self::Mesh { x, y, z } => {
                let words = [x, y, z];
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, 12) };
            }
            Self::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                let words = [vertex_count, instance_count, start_vertex, start_instance];
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, 16) };
            }
            Self::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                let words = [index_count, instance_count, start_index, base_vertex as u32, start_instance];
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, 20) };
            }
            Self::Indirect { .. } => {}
        }
    }
}

/// One buffered sequence inside an open [`DgcRun`].
#[derive(Clone, Copy)]
pub(in crate::live) struct PendingSeq {
    pub(in crate::live) words: [u32; 64],
    pub(in crate::live) words_len: u8,
    pub(in crate::live) quad: [u8; 8],
    pub(in crate::live) quad_val: u64,
    pub(in crate::live) call: PendingDraw,
}

/// Reserved contiguous indirect stream slot handed from `execute_indirect`/`record_mesh_indirect`
/// to the immediately following `draw_call`.
#[derive(Clone, Copy)]
struct PendingIndirectSlot {
    off: u64,
    va: u64,
    ptr: *mut u8,
    action: DgcAction,
    continuing: bool,
}

/// Open DGC coalescing run state owned by [`WorkerCtx`].
pub(super) struct DgcRun {
    open: bool,
    pipe_id: u64,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    action: DgcAction,
    indirect: bool,
    state_gen: u64,
    stream_off: u64,
    stream_va: u64,
    stream_ptr: *mut u8,
    cap: u32,
    pending_indirect: Option<PendingIndirectSlot>,
}

impl Default for DgcRun {
    fn default() -> Self {
        Self {
            open: false,
            pipe_id: 0,
            pipeline: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            action: DgcAction::Mesh,
            indirect: false,
            state_gen: 0,
            stream_off: 0,
            stream_va: 0,
            stream_ptr: std::ptr::null_mut(),
            cap: 0,
            pending_indirect: None,
        }
    }
}

#[inline]
pub(super) fn action_of_call(call: &DrawCall) -> Option<(DgcAction, bool)> {
    match call {
        DrawCall::Mesh { .. } => Some((DgcAction::Mesh, false)),
        DrawCall::Draw { .. } => Some((DgcAction::Draw, false)),
        DrawCall::Indexed { .. } => Some((DgcAction::Indexed, false)),
        DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. } => Some((DgcAction::Mesh, true)),
        DrawCall::Indirect { kind: IndirectKind::Draw, .. } => Some((DgcAction::Draw, true)),
        DrawCall::Indirect { kind: IndirectKind::DrawIndexed, .. } => Some((DgcAction::Indexed, true)),
        DrawCall::Indirect { .. } => None,
    }
}

#[inline]
pub(super) fn action_of_indirect_kind(kind: IndirectKind) -> Option<DgcAction> {
    match kind {
        IndirectKind::DispatchMesh => Some(DgcAction::Mesh),
        IndirectKind::Draw => Some(DgcAction::Draw),
        IndirectKind::DrawIndexed => Some(DgcAction::Indexed),
        _ => None,
    }
}

#[inline]
fn to_pending_draw(call: &DrawCall) -> PendingDraw {
    match *call {
        DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
            PendingDraw::Draw { vertex_count, instance_count, start_vertex, start_instance }
        }
        DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
            PendingDraw::Indexed { index_count, instance_count, start_index, base_vertex, start_instance }
        }
        DrawCall::Mesh { x, y, z } => PendingDraw::Mesh { x, y, z },
        DrawCall::Indirect { kind, buffer, offset } => PendingDraw::Indirect { kind, buffer, offset },
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + (align - 1)) & !(align - 1)
}

impl<'a, 'b> WorkerCtx<'a, 'b> {
    /// Returns `true` when DGC is enabled, has an active arena generation, and `PIPE_DGC` is on.
    #[inline]
    pub(super) fn dgc_active(&self) -> bool {
        self.snap.dgc.as_ref().is_some_and(|d| d.active.is_some())
            && crate::pipejob::PIPE_DGC.load(Ordering::Relaxed)
    }

    /// Returns `true` when an open DGC run exists on this worker.
    #[inline]
    pub(super) fn dgc_is_open(&self) -> bool {
        self.dgc.open
    }

    /// Returns `true` when `pre_op(class)` will NOT emit a barrier, end the pass, or copy exact views.
    #[inline]
    pub(super) fn dgc_pre_op_is_clean(&self, class: &'static str) -> bool {
        let keeps = class == "op: draw" || class == INDIRECT_CLASS;
        if !keeps || self.pass_open.is_none() || !self.same_pass() {
            return false;
        }
        if self.need_barrier || self.war_barrier.is_some() || self.carry.after_barrier {
            return false;
        }
        if !self.ws.exact_due.is_empty() {
            return false;
        }
        match class {
            "op: draw" => self.carry.pending.to_gfx.0.is_empty(),
            INDIRECT_CLASS => self.carry.pending.to_cs.0.is_empty(),
            _ => false,
        }
    }

    /// Ensures the worker's thread-local stream chunk belongs to the active arena generation and
    /// has at least `min_bytes` available.
    fn dgc_ensure_chunk(&mut self, min_bytes: u64) -> Option<()> {
        let snap_dgc = self.snap.dgc.as_ref()?;
        let active = snap_dgc.active?;
        let chunk = &mut self.ws.dgc_chunk;
        if chunk.buf == active.stream.buf && chunk.end.saturating_sub(chunk.cur) >= min_bytes {
            return Some(());
        }
        let grab = WORKER_STREAM_CHUNK.max(min_bytes);
        let Some((off, ptr, va)) = active.alloc_stream_chunk(grab) else {
            snap_dgc.stats.arena_full.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        *chunk = WorkerStreamChunk {
            buf: active.stream.buf,
            ptr,
            base_addr: va,
            base_off: off,
            cur: off,
            end: off + grab,
        };
        Some(())
    }

    /// Reserves a contiguous DGC token-stream slot for an indirect draw (`clamp.comp` bit 64).
    /// Returns `Some((stream_buf, slot_off, slot_va))` so `clamp.comp` writes to `slot_va + 256`
    /// and `draw_call` sees the matching slot.
    pub(super) fn dgc_prepare_indirect_slot(
        &mut self,
        kind: IndirectKind,
        will_split_clamp: bool,
    ) -> Option<(vk::Buffer, u64, u64)> {
        if !self.dgc_active() {
            return None;
        }
        let action = action_of_indirect_kind(kind)?;
        if self.rec.topology == 17 {
            return None;
        }
        let pipe_id = self.rec.cur_pipeline;
        let built = self.lookup_pipe(pipe_id).0?;
        if built.rect_gs {
            return None;
        }
        let snap_dgc = self.snap.dgc.as_ref()?;
        if !matches!(snap_dgc.reqs.get(&(pipe_id, action)), Some(Some(_))) {
            return None;
        }
        let stride = u64::from(action.stride());

        // Check whether this indirect draw continues the currently open indirect run.
        let can_continue = !will_split_clamp
            && self.dgc.open
            && self.dgc.indirect
            && self.dgc.pipe_id == pipe_id
            && self.dgc.action == action
            && self.dgc.state_gen == self.rec.dgc_state_gen
            && (self.ws.dgc_seqs.len() as u32) < self.dgc.cap
            && self.dgc_pre_op_is_clean("op: draw");

        if can_continue {
            let seq_idx = self.ws.dgc_seqs.len() as u64;
            let off = self.dgc.stream_off + seq_idx * stride;
            let va = self.dgc.stream_va + seq_idx * stride;
            // SAFETY: `seq_idx < self.dgc.cap` guarantees `[off, off + stride)` lies inside the
            // worker's reserved chunk.
            let ptr = unsafe { self.dgc.stream_ptr.add((seq_idx * stride) as usize) };
            let chunk = &mut self.ws.dgc_chunk;
            debug_assert!(off + stride <= chunk.end);
            chunk.cur = off + stride;
            self.dgc.pending_indirect = Some(PendingIndirectSlot {
                off,
                va,
                ptr,
                action,
                continuing: true,
            });
            return Some((chunk.buf, off, va));
        }

        // Not continuing (or cap reached / clamp will split): flush any open run first.
        if self.dgc.open {
            if self.dgc.indirect
                && self.dgc.pipe_id == pipe_id
                && self.dgc.action == action
                && self.dgc.state_gen == self.rec.dgc_state_gen
                && (self.ws.dgc_seqs.len() as u32) >= self.dgc.cap
            {
                snap_dgc.stats.split_cap.fetch_add(1, Ordering::Relaxed);
            } else if self.dgc.pipe_id == pipe_id && self.dgc.state_gen != self.rec.dgc_state_gen {
                snap_dgc.stats.skipped_state.fetch_add(1, Ordering::Relaxed);
            }
            self.flush_dgc_run();
        }

        // Prefer a fresh chunk if fewer than 16 slots remain so new runs are not prematurely capped.
        let want = (stride * 16).min(WORKER_STREAM_CHUNK);
        if self.dgc_ensure_chunk(want).is_none() && self.dgc_ensure_chunk(stride).is_none() {
            return None;
        }
        let chunk = &mut self.ws.dgc_chunk;
        let off = align_up_u64(chunk.cur, 4);
        if off + stride > chunk.end {
            return None;
        }
        let rel = off - chunk.base_off;
        let va = chunk.base_addr + rel;
        // SAFETY: `off + stride <= chunk.end` lies within the mapped stream chunk.
        let ptr = unsafe { chunk.ptr.add(rel as usize) };
        chunk.cur = off + stride;
        let buf = chunk.buf;
        self.dgc.pending_indirect = Some(PendingIndirectSlot {
            off,
            va,
            ptr,
            action,
            continuing: false,
        });
        Some((buf, off, va))
    }

    /// Attempts to absorb a draw into an open DGC run (fast path: skips pass/pipeline/dyn/VB/IB setup!).
    /// Returns `true` if absorbed (caller must return immediately).
    pub(super) fn dgc_try_continue_draw(
        &mut self,
        pipe_id: u64,
        trs: &[crate::shader::Translated],
        has_root_uav: bool,
        call: &DrawCall,
    ) -> bool {
        if !self.dgc.open {
            return false;
        }
        let Some((action, is_indirect)) = action_of_call(call) else {
            self.flush_dgc_run();
            return false;
        };
        let pending_ind = self.dgc.pending_indirect;
        let ind_ok = if is_indirect {
            pending_ind.is_some_and(|s| s.continuing && s.action == action)
        } else {
            true
        };
        let same_run = ind_ok
            && self.dgc.pipe_id == pipe_id
            && self.dgc.action == action
            && self.dgc.indirect == is_indirect
            && self.dgc.state_gen == self.rec.dgc_state_gen
            && (self.ws.dgc_seqs.len() as u32) < self.dgc.cap
            && self.dgc_pre_op_is_clean("op: draw");

        if !same_run {
            if let Some(snap_dgc) = self.snap.dgc.as_ref() {
                if self.dgc.pipe_id == pipe_id
                    && self.dgc.action == action
                    && self.dgc.indirect == is_indirect
                    && self.dgc.state_gen == self.rec.dgc_state_gen
                    && (self.ws.dgc_seqs.len() as u32) >= self.dgc.cap
                {
                    snap_dgc.stats.split_cap.fetch_add(1, Ordering::Relaxed);
                } else if self.dgc.pipe_id == pipe_id && self.dgc.state_gen != self.rec.dgc_state_gen {
                    snap_dgc.stats.skipped_state.fetch_add(1, Ordering::Relaxed);
                }
            }
            self.flush_dgc_run();
            return false;
        }

        // Consume pending indirect slot (if indirect) and run clean `pre_op("op: draw")` so sync
        // counters (`ops`, `merged_draws`, `att_written`, `carry.since`) match 1:1.
        let slot = self.dgc.pending_indirect.take();
        self.pre_op("op: draw");
        let (words_buf, words_len) = crate::draw::build_push_block(self, Stage::Graphics, trs);
        let quad_on = crate::config_overlay::quad_sample_fades();
        let quad_val = crate::spv_pass::quadmask::push_value(self.rec.quad_sample_mask, quad_on);
        let quad = crate::spv_pass::quadmask::push_bytes(self.rec.quad_sample_mask, quad_on);
        if let Some(s) = slot {
            let block = pack_push_block(&words_buf[..words_len], quad);
            // SAFETY: `s.ptr` points to the 256-byte push prefix of the worker's reserved slot.
            unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), s.ptr, 256) };
        }
        self.ws.dgc_seqs.push(PendingSeq {
            words: words_buf,
            words_len: words_len as u8,
            quad,
            quad_val,
            call: to_pending_draw(call),
        });
        self.out.dirty = true;
        if has_root_uav {
            self.record_pro_root_uavs(Stage::Graphics, trs);
        }
        self.out.draws += 1;
        self.out.prev_pipe = pipe_id;
        true
    }

    /// Starts a new DGC run for the first draw AFTER state setup (pass/bind/dynamic/VB/IB) has
    /// already been emitted. Returns `true` if the draw was buffered into the new run (caller must
    /// skip emitting `Op::Push` + `Op::Draw*`), or `false` if ineligible (caller emits normally).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dgc_try_open_draw(
        &mut self,
        pipe_id: u64,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        rect_gs: bool,
        words_buf: [u32; 64],
        words_len: usize,
        quad: [u8; 8],
        quad_val: u64,
        call: &DrawCall,
    ) -> bool {
        let slot = self.dgc.pending_indirect.take();
        if !self.dgc_active() || rect_gs || self.rec.topology == 17 || self.pass_open.is_none() {
            return false;
        }
        let Some((action, is_indirect)) = action_of_call(call) else {
            return false;
        };
        let Some(snap_dgc) = self.snap.dgc.as_ref() else {
            return false;
        };
        if !matches!(snap_dgc.reqs.get(&(pipe_id, action)), Some(Some(_))) {
            return false;
        }

        let (stream_off, stream_va, stream_ptr, cap) = if is_indirect {
            let Some(s) = slot.filter(|s| s.action == action && !s.continuing) else {
                return false;
            };
            let stride = u64::from(action.stride());
            let avail_after_first = self.ws.dgc_chunk.end.saturating_sub(s.off);
            let max_in_chunk = (avail_after_first / stride) as u32;
            let cap = max_in_chunk.min(DGC_MAX_SEQ);
            if cap < snap_dgc.min_run {
                return false;
            }
            let block = pack_push_block(&words_buf[..words_len], quad);
            // SAFETY: `s.ptr` points to the 256-byte push prefix of the worker's reserved slot.
            unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), s.ptr, 256) };
            (s.off, s.va, s.ptr, cap)
        } else {
            (0, 0, std::ptr::null_mut(), DGC_MAX_SEQ)
        };

        self.ws.dgc_seqs.clear();
        self.ws.dgc_seqs.push(PendingSeq {
            words: words_buf,
            words_len: words_len as u8,
            quad,
            quad_val,
            call: to_pending_draw(call),
        });
        self.dgc = DgcRun {
            open: true,
            pipe_id,
            pipeline,
            layout,
            action,
            indirect: is_indirect,
            state_gen: self.rec.dgc_state_gen,
            stream_off,
            stream_va,
            stream_ptr,
            cap,
            pending_indirect: None,
        };
        true
    }

    /// Flushes any open DGC run into either one `Op::ExecuteDgc` or the original normal
    /// `Op::Push` + `Op::Draw*` op sequence. Must run before any state/barrier/pass-end op!
    pub(super) fn flush_dgc_run(&mut self) {
        if !self.dgc.open {
            return;
        }
        self.dgc.open = false;
        let n = self.ws.dgc_seqs.len() as u32;
        if n == 0 {
            return;
        }
        let action = self.dgc.action;
        let stride = u64::from(action.stride());
        let pipe_id = self.dgc.pipe_id;
        let pipeline = self.dgc.pipeline;
        let layout = self.dgc.layout;
        let indirect = self.dgc.indirect;

        // Try emitting `Op::ExecuteDgc` when the run meets `min_run` and arenas have room.
        if let Some(snap_dgc) = self.snap.dgc.as_ref()
            && let Some(active) = snap_dgc.active
            && n >= snap_dgc.min_run
            && let Some(Some(pipe_reqs)) = snap_dgc.reqs.get(&(pipe_id, action))
        {
            let total_stream = u64::from(n) * stride;
            let (pre_size, pre_align) = pipe_reqs.for_count(n);
            let stream_va = if indirect {
                Some(self.dgc.stream_va)
            } else {
                // Direct run: reserve stream slice lazily only once `n >= min_run`.
                self.dgc_ensure_chunk(total_stream + 4).and_then(|_| {
                    let chunk = &mut self.ws.dgc_chunk;
                    let off = align_up_u64(chunk.cur, 4);
                    if off + total_stream > chunk.end {
                        return None;
                    }
                    let rel = off - chunk.base_off;
                    let va = chunk.base_addr + rel;
                    let base_ptr = unsafe { chunk.ptr.add(rel as usize) };
                    chunk.cur = off + total_stream;
                    for (i, seq) in self.ws.dgc_seqs.iter().enumerate() {
                        let dst = unsafe { base_ptr.add(i * stride as usize) };
                        let block = pack_push_block(&seq.words[..seq.words_len as usize], seq.quad);
                        unsafe {
                            std::ptr::copy_nonoverlapping(block.as_ptr(), dst, 256);
                            seq.call.write_direct_action(dst.add(256));
                        }
                    }
                    Some(va)
                })
            };
            if let Some(indirect_address) = stream_va {
                if let Some((preprocess_address, preprocess_size)) = active.alloc_preprocess(pre_size, pre_align) {
                    let dgc_op = DgcOp {
                        pipeline,
                        shader_stages: action.shader_stages(),
                        layout: snap_dgc.layouts[action.index()],
                        indirect_address,
                        indirect_address_size: total_stream,
                        preprocess_address,
                        preprocess_size,
                        max_sequence_count: n,
                    };
                    self.cur_tape().push(Op::ExecuteDgc(Box::new(dgc_op)));
                    // INVARIANT (#468): DGC push-constant tokens leave push-constant state undefined
                    // after execution, so force the next normal draw to push its quad mask fresh.
                    self.last_quad = None;
                    snap_dgc.stats.runs.fetch_add(1, Ordering::Relaxed);
                    snap_dgc.stats.sequences.fetch_add(u64::from(n), Ordering::Relaxed);
                    if indirect {
                        snap_dgc.stats.indirect_sequences.fetch_add(u64::from(n), Ordering::Relaxed);
                    } else {
                        snap_dgc.stats.direct_sequences.fetch_add(u64::from(n), Ordering::Relaxed);
                    }
                    snap_dgc.stats.record_max_run(u64::from(n));
                    snap_dgc.stats.stream_bytes.fetch_add(total_stream, Ordering::Relaxed);
                    snap_dgc.stats.preprocess_bytes.fetch_add(preprocess_size, Ordering::Relaxed);
                    self.ws.dgc_seqs.clear();
                    return;
                } else {
                    snap_dgc.stats.arena_full.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else if let Some(snap_dgc) = self.snap.dgc.as_ref()
            && n < snap_dgc.min_run
        {
            snap_dgc.stats.skipped_min_run.fetch_add(1, Ordering::Relaxed);
        }

        // Fallback: replay buffered sequences in exact original order as normal `Op::Push` + `Op::Draw*`.
        for i in 0..self.ws.dgc_seqs.len() {
            let seq = self.ws.dgc_seqs[i];
            let n_bytes = (seq.words_len as usize) * 4;
            let bytes = unsafe { std::slice::from_raw_parts(seq.words.as_ptr().cast::<u8>(), n_bytes) };
            self.cur_tape().push_bytes(bytes, |at, len| Op::Push {
                layout,
                stages: vk::ShaderStageFlags::ALL,
                offset: 0,
                at,
                len,
            });
            if n_bytes > crate::spv_pass::quadmask::PUSH_OFFSET as usize {
                self.last_quad = None;
            }
            if self.last_quad != Some(seq.quad_val) {
                self.cur_tape().push_bytes(&seq.quad, |at, len| Op::Push {
                    layout,
                    stages: vk::ShaderStageFlags::ALL,
                    offset: crate::spv_pass::quadmask::PUSH_OFFSET,
                    at,
                    len,
                });
                self.last_quad = Some(seq.quad_val);
            }
            self.cur_tape().push(seq.call.to_op());
        }
        self.ws.dgc_seqs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dgc::{ArenaGen, DgcPipeReqs, DgcSnap, DgcStats};
    use crate::dev::Buf;
    use ash::vk::Handle;
    use std::sync::atomic::AtomicU64;

    struct FakeDgcHarness {
        built: HashMap<u64, crate::Pipe>,
        pipes: HashMap<u64, frame::objects::PipelineInfo>,
        heaps: HashMap<u64, crate::Heap>,
        sigs: HashMap<u64, IndirectKind>,
        bufs: HashMap<u64, (u64, u64)>,
        imgs: HashMap<u64, crate::Img>,
        opt_imgs: HashMap<u64, crate::optlayout::OptImg>,
        va: crate::slotcache::Paged<u64>,
        reqs: HashMap<(u64, DgcAction), Option<DgcPipeReqs>>,
        stats: DgcStats,
        stream_mem: Vec<u8>,
    }

    impl FakeDgcHarness {
        fn new() -> Self {
            let mut built = HashMap::new();
            built.insert(
                0x100,
                crate::Pipe {
                    pipeline: vk::Pipeline::from_raw(0xaaaa),
                    vb_slots: std::sync::Arc::from([]),
                    vb_floats: 0,
                    rect_gs: false,
                    has_root_uav: false,
                    trs: std::sync::Arc::new(vec![]),
                    layout: vk::PipelineLayout::from_raw(0xbbbb),
                },
            );
            let mut reqs = HashMap::new();
            reqs.insert(
                (0x100, DgcAction::Mesh),
                Some(DgcPipeReqs {
                    sizes: [4096, 8192, 16384, 32768, 65536, 131072],
                    alignment: 256,
                }),
            );
            Self {
                built,
                pipes: HashMap::new(),
                heaps: HashMap::new(),
                sigs: HashMap::new(),
                bufs: HashMap::new(),
                imgs: HashMap::new(),
                opt_imgs: HashMap::new(),
                va: Default::default(),
                reqs,
                stats: DgcStats::default(),
                stream_mem: vec![0u8; 256 * 1024],
            }
        }

        fn make_gen(&mut self) -> ArenaGen {
            ArenaGen {
                stream: Buf {
                    buf: vk::Buffer::from_raw(0x7001),
                    mem: vk::DeviceMemory::null(),
                    ptr: self.stream_mem.as_mut_ptr(),
                    size: self.stream_mem.len() as u64,
                    addr: 0x1000_0000,
                },
                stream_cur: AtomicU64::new(0),
                pre: Some(Buf {
                    buf: vk::Buffer::from_raw(0x7002),
                    mem: vk::DeviceMemory::null(),
                    ptr: std::ptr::null_mut(),
                    size: 1 << 20,
                    addr: 0x2000_0000,
                }),
                pre_cur: AtomicU64::new(0),
                last_serial: 0,
            }
        }
    }

    fn make_worker<'a, 'b>(
        snap: &'a BackendSnap<'a>,
        rec: &'b mut ListRec,
        out: &'b mut ListOut,
        att_written: &'b mut HashSet<u64>,
        ws: &'b mut WorkerScratch,
    ) -> WorkerCtx<'a, 'b> {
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
            need_barrier: false,
            war_barrier: None,
            carry: SyncCarry::default(),
            clamp_pro_idx: None,
            ws,
            scratch_cur: 0,
            clamp_head_cur: 0,
            threads_x: 0,
            target_cursor: 0,
            clear_cursor: 0,
            vrs_cursor: 0,
            tex_copy_cursor: 0,
            exact_cursor: 0,
            clear_att: None,
            dgc: DgcRun::default(),
        };
        let (idx, cb) = w.open_local_cb();
        w.cur_cb_idx = idx;
        w.local_cb = cb;
        w.cur_rt_views[0] = Some(ResolvedAtt {
            view: vk::ImageView::from_raw(0x9001),
            image: vk::Image::from_raw(0x9002),
            opt_layout: false,
            ext: vk::Extent2D { width: 1280, height: 720 },
            layers: 1,
            has_stencil: false,
        });
        w.rec.targets.push(TargetRef { handle: 1, resource: 10, desc: None, depth: false });
        w.rec.cur_pipeline = 0x100;
        w
    }

    #[test]
    fn dgc_coalesces_direct_push_only_run_and_falls_back_under_min_run_468() {
        let prev_pipe_dgc = crate::pipejob::PIPE_DGC.swap(true, Ordering::Relaxed);
        let mut h = FakeDgcHarness::new();
        let arena_gen = h.make_gen();
        let snap = BackendSnap {
            built: &h.built,
            pipelines: &h.pipes,
            heaps: &h.heaps,
            signatures: &h.sigs,
            buffers: &h.bufs,
            images: &h.imgs,
            opt_images: &h.opt_imgs,
            tm: None,
            srv_shadow: None,
            view_addr: &h.va,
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
            dgc: Some(DgcSnap {
                layouts: [0x5001, 0x5002, 0x5003],
                reqs: &h.reqs,
                active: Some(&arena_gen),
                stats: &h.stats,
                min_run: 4,
            }),
        };
        let mut rec = ListRec::new();
        let mut out = ListOut::default();
        let mut att = HashSet::default();
        let mut ws = WorkerScratch::default();
        let mut w = make_worker(&snap, &mut rec, &mut out, &mut att, &mut ws);

        // 1. Coalesce 5 push-only direct mesh draws (varying quad_sample_mask) -> 1 Op::ExecuteDgc.
        for i in 0..5u32 {
            w.rec.quad_sample_mask = if i == 2 { 0x0000_ffff_0000_ffff } else { u64::MAX };
            w.draw_call(DrawCall::Mesh { x: 10 + i, y: 1, z: 1 });
        }
        // State change must flush the open run before the next draw.
        w.rec.dgc_state_gen += 1;
        // 2. Short run of 2 draws (< min_run = 4) -> normal fallback Op::DrawMesh x2.
        w.draw_call(DrawCall::Mesh { x: 99, y: 1, z: 1 });
        w.draw_call(DrawCall::Mesh { x: 100, y: 1, z: 1 });
        w.end_pass();

        let ops = &w.out.cbs[0].ops;
        let begin_pos = ops.iter().position(|o| matches!(o, Op::BeginRendering(..))).expect("begin pass");
        let end_pos = ops.iter().position(|o| matches!(o, Op::EndRendering)).expect("end pass");
        let dgc_positions: Vec<usize> = ops
            .iter()
            .enumerate()
            .filter_map(|(i, o)| matches!(o, Op::ExecuteDgc(_)).then_some(i))
            .collect();
        assert_eq!(dgc_positions.len(), 1, "expected exactly 1 Op::ExecuteDgc");
        assert!(dgc_positions[0] > begin_pos && dgc_positions[0] < end_pos);
        if let Op::ExecuteDgc(op) = &ops[dgc_positions[0]] {
            assert_eq!(op.max_sequence_count, 5);
            assert_eq!(op.layout, 0x5001);
            assert_eq!(op.indirect_address_size, 5 * 268);
            assert_eq!(op.preprocess_address % 256, 0);
            assert!(op.preprocess_size >= 4096);
        }
        // Verify fallback emitted both normal DrawMesh ops in original order after Op::ExecuteDgc.
        let normal_meshes: Vec<u32> = ops
            .iter()
            .filter_map(|o| match *o {
                Op::DrawMesh(x, _, _) => Some(x),
                _ => None,
            })
            .collect();
        assert_eq!(normal_meshes, vec![99, 100]);
        assert_eq!(w.out.draws, 7);
        assert_eq!(h.stats.runs.load(Ordering::Relaxed), 1);
        assert_eq!(h.stats.sequences.load(Ordering::Relaxed), 5);
        assert_eq!(h.stats.skipped_min_run.load(Ordering::Relaxed), 1);
        assert_eq!(h.stats.skipped_state.load(Ordering::Relaxed), 1);

        // Verify exact stream buffer payload for sequence 2 (partial quad mask + mesh [12, 1, 1]).
        let base = 2 * 268;
        let expected_quad = crate::spv_pass::quadmask::push_bytes(0x0000_ffff_0000_ffff, crate::config_overlay::quad_sample_fades());
        assert_eq!(&h.stream_mem[base + 248..base + 256], &expected_quad);
        assert_eq!(u32::from_le_bytes(h.stream_mem[base + 256..base + 260].try_into().unwrap()), 12);
        assert_eq!(u32::from_le_bytes(h.stream_mem[base + 260..base + 264].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(h.stream_mem[base + 264..base + 268].try_into().unwrap()), 1);

        crate::pipejob::PIPE_DGC.store(prev_pipe_dgc, Ordering::Relaxed);
    }

    #[test]
    fn dgc_barrier_flushes_open_run_before_emitting_barrier_468() {
        let prev_pipe_dgc = crate::pipejob::PIPE_DGC.swap(true, Ordering::Relaxed);
        let mut h = FakeDgcHarness::new();
        let arena_gen = h.make_gen();
        let snap = BackendSnap {
            built: &h.built,
            pipelines: &h.pipes,
            heaps: &h.heaps,
            signatures: &h.sigs,
            buffers: &h.bufs,
            images: &h.imgs,
            opt_images: &h.opt_imgs,
            tm: None,
            srv_shadow: None,
            view_addr: &h.va,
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
            dgc: Some(DgcSnap {
                layouts: [0x5001, 0x5002, 0x5003],
                reqs: &h.reqs,
                active: Some(&arena_gen),
                stats: &h.stats,
                min_run: 2,
            }),
        };
        let mut rec = ListRec::new();
        let mut out = ListOut::default();
        let mut att = HashSet::default();
        let mut ws = WorkerScratch::default();
        let mut w = make_worker(&snap, &mut rec, &mut out, &mut att, &mut ws);

        w.draw_call(DrawCall::Mesh { x: 1, y: 1, z: 1 });
        w.draw_call(DrawCall::Mesh { x: 2, y: 1, z: 1 });
        assert!(w.dgc_is_open());
        w.need_barrier = true;
        w.draw_call(DrawCall::Mesh { x: 3, y: 1, z: 1 });
        w.end_pass();

        let ops = &w.out.cbs[0].ops;
        let dgc_pos = ops.iter().position(|o| matches!(o, Op::ExecuteDgc(_))).expect("dgc execute");
        let first_end = ops.iter().position(|o| matches!(o, Op::EndRendering)).expect("first end_pass");
        let bar_pos = ops.iter().position(|o| matches!(o, Op::MemBarrier2(_))).expect("barrier");
        assert!(dgc_pos < first_end && first_end < bar_pos, "ExecuteDgc must land before EndRendering and barrier");

        crate::pipejob::PIPE_DGC.store(prev_pipe_dgc, Ordering::Relaxed);
    }

    #[test]
    fn dgc_indirect_clamp_barrier_covers_command_preprocess_468() {
        let b_off = crate::clampbatch::clamp_barrier_for(false);
        let b_on = crate::clampbatch::clamp_barrier_for(true);
        assert_eq!(b_off.dst_stage_mask.as_raw() & crate::dgc::STAGE_2_COMMAND_PREPROCESS_EXT, 0);
        assert_ne!(b_on.dst_stage_mask.as_raw() & crate::dgc::STAGE_2_COMMAND_PREPROCESS_EXT, 0);
        assert_ne!(b_on.dst_access_mask.as_raw() & crate::dgc::ACCESS_2_COMMAND_PREPROCESS_READ_EXT, 0);
    }
}

//! Submissions to the queue: the setup job (image init, uploads, texture fills) and the batches
//! `submit` holds back, through the submission thread (`start_submitter`) or, without one, here.
//! Moved out of lib.rs (2026-11-27, streaming agent; rule 4).

use crate::dev::{self, Buf};
use crate::{lat, VulkanBackend, LAT_QUERIES};
use ash::vk;

/// What the submission thread is handed, in queue order.
pub(crate) enum Job {
    /// Graphics command buffers, signalling `timeline` at the serial (merged with adjacent batches).
    /// The ticket, when present, is the descriptor helper round these lists read (`descjob`).
    /// Taped command buffers come with the batches that record them (`tape::resolve`).
    /// `async_wait`: non-zero value on `Dev::async_timeline`; `comp_wait`: non-zero value on
    /// `VulkanBackend::compute_timeline` (`#264`).
    Batch(Vec<vk::CommandBuffer>, u64, Option<crate::descjob::Ticket>, Vec<std::sync::Arc<crate::tape::Batch>>, u64, u64),
    /// Title `kind == 2` async compute command buffers submitted to `Dev::title_compute_queue`,
    /// signalling `compute_timeline` at the serial and optionally waiting on `(timeline, gfx_wait)` (`#264`).
    ComputeBatch(Vec<vk::CommandBuffer>, u64, Option<crate::descjob::Ticket>, Vec<std::sync::Arc<crate::tape::Batch>>, u64),
    /// Queue work of its own, run in order with the batches: the present's blit and
    /// vkQueuePresent (vkd3d-proton's `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, `queue_call`).
    Call(Box<dyn FnOnce() + Send>),
}

/// The submission thread's handle (`VulkanBackend::start_submitter`).
pub(crate) struct Submitter {
    pub(crate) tx: std::sync::mpsc::Sender<Job>,
    pub(crate) state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)>,
}

#[derive(Default)]
pub(crate) struct SubState {
    /// Handed over and not submitted yet.
    pending: usize,
    submits: u64,
    pub(crate) failed: bool,
    /// Calls run and their time on the submission thread (the profile line reads and resets them).
    pub(crate) calls: u64,
    pub(crate) call_time: std::time::Duration,
    /// The thread's own time since the profile line last asked: in `dev::submit_on` (umem's bind
    /// flush and vkQueueSubmit; count: submissions) and waiting for the taped lists' replay
    /// (`tape::resolve`; count: batches). Its wait for the descriptor bytes made aside has its own
    /// label (descjob.rs). What delays a submission after the renderer handed it over (cpu-perf-1:
    /// each of the ~18 a present reaches the GPU 1.5-4 ms after its Execute ended, and the title
    /// waits for some).
    pub(crate) own: [(u64, std::time::Duration); 2],
}

/// Maximum texture fills recorded into a single taped setup command buffer so large
/// setup flushes shard across parallel tape replay workers instead of serializing on one CB.
pub(crate) const SETUP_FILL_CHUNK: usize = 32;

/// Splits setup fills into ordered slices of at most [`SETUP_FILL_CHUNK`] entries so each
/// taped fill chunk can replay on its own worker while preserving queue submission order.
pub(crate) fn setup_fill_chunks<T>(fills: &[T]) -> std::slice::Chunks<'_, T> {
    fills.chunks(SETUP_FILL_CHUNK)
}

impl VulkanBackend {
    /// Ends the setup command buffer for a submission: (command buffers in submission order, their temporary
    /// buffers). The fills go into the setup buffer, or into a taped command buffer after it, which the
    /// recording threads replay while the renderer goes on. A setup job's texture fills (a detile dispatch and
    /// a buffer-to-image copy each, up to 256) recorded into Vulkan on the renderer at the job's flush cost
    /// 3.2 ms a flush, ~360 ms per 45 s of stream-in and up to 40 ms in one Execute (image-create
    /// r1/r2, `take_setup`), most of it RADV's copy emission; taped, the recording threads replay them as the
    /// lists' commands (VKB_REC_THREADS), the same commands in the same order. It was the A/B switch
    /// `VKB_FILL_TAPE`, removed in the merge (rule 28; image-create ABBA: take_setup 15-16 against 423-460 ms).
    pub(crate) fn take_setup(&mut self) -> Option<(Vec<vk::CommandBuffer>, Vec<Buf>)> {
        self.flush_blas_prop_writes();
        self.flush_pending_img_barriers().ok()?;
        if self.sync.setup.is_none() && self.sync.setup_fills.is_empty() {
            return None;
        }
        let fills = std::mem::take(&mut self.sync.setup_fills);
        if self.prof_tags.unread.armed() {
            self.unread_fills(&fills);
        }
        self.sync.setup_bytes = 0;
        let taped = self.sync.submitter.is_some() && self.sync.batch && self.vk.taping(true);
        let mut out = vec![];
        if !fills.is_empty() && !taped && self.sync.setup.is_none() {
            self.open_setup().ok()?;
        }
        if let Some(cb) = self.sync.setup.take() {
            if !fills.is_empty() && !taped {
                self.setup_span(cb, crate::gpuprof::SETUP_FILLS);
                let q = self.fill_clock_start(cb);
                self.record_fill_phases(cb, &fills);
                if let Some(q) = q {
                    self.fill_clock_end(cb, q, fills.len() as u32);
                }
            }
            self.barrier_all(cb);
            // INVARIANT (#258): closes the setup buffer's last span (`gpuprof/setupsplit.rs`).
            self.mark_gen(cb, "end", self.sync.setup_gen);
            unsafe { self.d.dev.end_command_buffer(cb) }.ok()?;
            self.rtas.live.on_setup_flushed();
            out.push(cb);
        }
        if !fills.is_empty() && taped {
            // INVARIANT (#199): Each chunk CB is self-contained: `record_fill_phases` emits
            // `record_detile` (detile dispatches + byte copies and their detile-to-copy barriers)
            // followed by `cmd_copy_buffer_to_image` for that chunk's fills, and the trailing
            // `cmd_pipeline_barrier2` publishes `TRANSFER_WRITE` to `ALL_COMMANDS` before any
            // subsequent chunk CB or list executes, while allowing tape workers to replay chunks
            // in parallel in submission order.
            for chunk in setup_fill_chunks(&fills) {
                let fcb = self.vk.store.open();
                // INVARIANT (#258): a taped fill chunk is a command buffer of its own: its own span.
                self.sync.setup_gen = crate::gpuprof::next_setup_gen(self.sync.setup_gen);
                self.mark_gen(fcb, crate::gpuprof::SETUP_FILLS, self.sync.setup_gen);
                let q = self.fill_clock_start(fcb);
                self.record_fill_phases(fcb, chunk);
                if let Some(q) = q {
                    self.fill_clock_end(fcb, q, chunk.len() as u32);
                }
                let b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                unsafe { self.vk.cmd_pipeline_barrier2(fcb, &vk::DependencyInfo::default().memory_barriers(&b)) };
                self.mark_gen(fcb, "end", self.sync.setup_gen);
                self.vk.end(fcb);
                out.push(fcb);
            }
            self.pf_count("rec:  setup flush: fills taped (count only)");
        }
        Some((out, std::mem::take(&mut self.sync.setup_temps)))
    }

    /// The next timeline serial, for the batch about to be submitted. What is recorded from now on
    /// goes with the serial after it at the latest (`retire_image` and the temps rely on the same),
    /// so umem keeps the memory of a chunk that dies from now on until the timeline passes that
    /// value (`umem::Memory::reader_reserve`): recorded work that reaches a chunk's own memory
    /// (linear textures in place, the t255 copies) may still sit on the submission thread when the
    /// chunk's unbinding flush runs (umem binds.rs, devlost-3).
    /// Compute timeline serial required before retiring resources that may be read by in-flight
    /// title `kind == 2` compute submissions (`#264`). Returns `0` when `VKB_COMPUTE_QUEUE=0` or
    /// no compute work has been recorded/submitted so retirement never blocks on an idle queue.
    #[inline]
    pub(crate) fn compute_retire_serial(&self) -> u64 {
        if self.sync.compute_recording {
            self.sync.compute_serial + 1
        } else {
            self.sync.compute_serial
        }
    }

    /// Dual-timeline `(gfx, comp)` retirement epoch for resources detached during recording (`#264`).
    #[inline]
    pub(crate) fn retire_epoch(&self) -> crate::state::TimelineEpoch {
        crate::state::TimelineEpoch::new(self.sync.serial + 1, self.compute_retire_serial())
    }

    /// Advances the title compute-queue timeline serial and notifies `SrvShadowCache` + `umem` (`#264`).
    pub(crate) fn bump_compute_serial(&mut self) {
        self.sync.compute_serial += 1;
        if let Some(sh) = &self.srvshadow {
            sh.set_compute_serial(self.sync.compute_serial);
        }
        if let Some(m) = &self.d.keep {
            m.compute_reader_reserve(self.sync.compute_serial + 1);
        }
    }

    /// Last serial submitted on the title compute timeline (`#264`).
    #[inline]
    pub fn compute_submitted_serial(&self) -> u64 {
        self.sync.compute_serial
    }

    /// Last completed serial observed on the title compute timeline (`#264`).
    #[inline]
    pub fn compute_completed_serial(&self) -> u64 {
        self.sync.compute_done_serial
    }

    /// Schedules a cross-queue wait on `(compute_timeline, comp_serial)` ahead of the next graphics
    /// submission (`#264`).
    #[inline]
    pub fn queue_compute_wait_on_gfx(&self, comp_serial: u64) {
        if comp_serial > 0 {
            let cur = self.sync.comp_wait_pending.get();
            self.sync.comp_wait_pending.set(cur.max(comp_serial));
        }
    }

    /// Swaps `SyncState` barrier carry with `compute_sync_carry` and marks `compute_recording = true`
    /// before recording a `kind == 2` title compute batch (`#264`).
    pub fn begin_compute_recording(&mut self) {
        self.swap_compute_sync_carry();
        self.sync.compute_recording = true;
    }

    /// Restores graphics `SyncState` barrier carry after recording a `kind == 2` title compute batch (`#264`).
    pub fn end_compute_recording(&mut self) {
        self.swap_compute_sync_carry();
    }

    fn swap_compute_sync_carry(&mut self) {
        let c = &mut self.sync.compute_sync_carry;
        std::mem::swap(&mut self.sync.since, &mut c.since);
        std::mem::swap(&mut self.sync.sync_stats.pending, &mut c.pending);
        std::mem::swap(&mut self.sync.need_barrier, &mut c.need_barrier);
        std::mem::swap(&mut self.sync.war_barrier, &mut c.war_barrier);
        std::mem::swap(&mut self.sync.after_barrier, &mut c.after_barrier);
    }

    /// Submits recorded command buffers for `queue`, routing to `Dev::title_compute_queue` when
    /// `prefer_compute` is set, `VKB_COMPUTE_QUEUE=1` is active, and every recorded op is
    /// compute-family-safe (`Tape::all_compute_safe`). Returns the actual [`crate::tape::QueueFamilyKind`]
    /// used so callers record the right timeline and serial (`#264`).
    pub fn submit_queue(
        &mut self,
        queue: frame::backend::Id,
        lists: &[frame::backend::Id],
        prefer_compute: bool,
        gfx_wait_for_comp: u64,
        comp_wait_for_gfx: u64,
    ) -> crate::tape::QueueFamilyKind {
        use frame::backend::Backend;
        if self.sync.ended.is_empty() || self.lost {
            self.sync.compute_recording = false;
            return crate::tape::QueueFamilyKind::Graphics;
        }
        let can_compute = prefer_compute
            && self.d.title_compute_active()
            && self.sync.submitter.is_some()
            && self.sync.batch
            && self.vk.all_compute_safe(&self.sync.ended);
        if !can_compute {
            if prefer_compute {
                // Falling back a `kind == 2` batch to graphics: conservatively force a barrier so
                // prior graphics writes are visible before this batch runs.
                self.sync.need_barrier = true;
            }
            self.sync.compute_recording = false;
            self.queue_compute_wait_on_gfx(comp_wait_for_gfx);
            self.submit(queue, lists);
            return crate::tape::QueueFamilyKind::Graphics;
        }
        // Flush any pending graphics setup work (image init, fills, uploads) onto graphics first
        // so `compute_setup_wait()` captures its serial for the compute submission.
        if self.sync.setup.is_some() || !self.sync.setup_fills.is_empty() {
            self.flush_setup();
        }
        let mut gfx_wait = gfx_wait_for_comp;
        if let Some((_, setup_serial)) = self.compute_setup_wait() {
            gfx_wait = gfx_wait.max(setup_serial);
            self.mark_compute_synced_setup(setup_serial);
        }
        let cbs = std::mem::take(&mut self.sync.ended);
        self.bump_compute_serial();
        self.sync.compute_recording = false;
        let comp_serial = self.sync.compute_serial;
        let tapes: Vec<_> = self
            .vk
            .take_for(
                &cbs,
                comp_serial,
                self.compute_timeline,
                crate::tape::QueueFamilyKind::Compute,
            )
            .into_iter()
            .collect();
        let ticket = self.aside_send();
        if let Some(sub) = &self.sync.submitter {
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            if sub
                .tx
                .send(Job::ComputeBatch(cbs.clone(), comp_serial, ticket, tapes, gfx_wait))
                .is_err()
            {
                self.sync.held_failed.set(true);
            }
        }
        self.vk.compute_ledger.submitted(&cbs, comp_serial);
        self.sync.compute_inflight.push((comp_serial, cbs));
        self.submits += 1;
        self.retire();
        crate::tape::QueueFamilyKind::Compute
    }

    /// Records that graphics serial `gfx_serial` carries `take_setup()` work (image transitions,
    /// fills, uploads, GPU-ordered descriptors) that subsequent title compute submissions must
    /// wait on before reading (`#264`, `O5`).
    #[inline]
    pub(crate) fn record_setup_gfx_serial(&mut self, gfx_serial: u64) {
        self.sync.last_setup_gfx_serial = self.sync.last_setup_gfx_serial.max(gfx_serial);
    }

    /// Returns `(self.timeline, gfx_serial)` if graphics setup work has been submitted since the
    /// last compute submission synchronized with it (`#264`).
    pub(crate) fn compute_setup_wait(&self) -> Option<(vk::Semaphore, u64)> {
        (self.sync.last_setup_gfx_serial > self.sync.compute_synced_setup_gfx)
            .then_some((self.timeline, self.sync.last_setup_gfx_serial))
    }

    /// Marks graphics setup work up through `gfx_serial` as synchronized on the compute queue (`#264`).
    pub(crate) fn mark_compute_synced_setup(&mut self, gfx_serial: u64) {
        self.sync.compute_synced_setup_gfx = self.sync.compute_synced_setup_gfx.max(gfx_serial);
    }

    // INVARIANT (#264): primary graphics timeline advances in order; title compute submissions use
    // `bump_compute_serial` on `self.compute_timeline`, and shared retirement uses `TimelineEpoch`.
    pub(crate) fn bump_serial(&mut self) {
        self.sync.serial += 1;
        self.res.arena.set_serial(self.sync.serial);
        if let Some(sh) = &self.srvshadow {
            sh.set_serial(self.sync.serial);
        }
        if let Some(m) = &self.d.keep {
            m.reader_reserve(self.sync.serial + 1);
        }
    }

    /// Live: submits the setup work now (no wait), ordered on the timeline like a batch. With the
    /// submission thread it goes there, behind what it holds, as `submit`'s batches do (vkd3d-proton
    /// sends every submission through its queue's worker, `d3d12_command_queue_submission_worker_main`):
    /// a setup job on the renderer first waited for that thread to drain and then spent ~2.5 ms in
    /// vkQueueSubmit, ~90 times per 5 s while textures stream in (streaming.md, b1).
    pub fn flush_setup(&mut self) {
        let t0 = crate::tick::Tick::now();
        let taken = self.take_setup();
        self.pf("rec:  setup flush: take_setup (fill phases recorded, ended)", t0);
        let Some((cbs, temps)) = taken else { return };
        if self.sync.submitter.is_some() && self.sync.batch {
            self.bump_serial();
            // A taped fill buffer goes to the recording threads now (as `submit`'s lists).
            let tapes = self.vk.take(&cbs, self.sync.serial, self.timeline);
            self.vk.pending.borrow_mut().extend(tapes);
            {
                let mut h = self.sync.held.borrow_mut();
                h.0.extend_from_slice(&cbs);
                h.1 = self.sync.serial;
            }
            let t0 = crate::tick::Tick::now();
            self.flush_held();
            self.pf("rec:  setup flush: flush_held (to the submission thread)", t0);
            self.vk.ledger.submitted(&cbs, self.sync.serial);
            self.sync.inflight.push((self.sync.serial, cbs));
            self.sync.inflight_temps.push((crate::state::TimelineEpoch::gfx_only(self.sync.serial), temps));
            // INVARIANT (#264): setup work runs on the graphics queue; record its serial so any
            // subsequent title compute submission waits on `(self.timeline, last_setup_gfx_serial)`.
            self.record_setup_gfx_serial(self.sync.serial);
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.flush_held();
        self.drain_submits();
        self.pf("wait: setup flush drains the submission thread", t0);
        self.bump_serial();
        // (Never taped here: `take_setup` tapes only with the submission thread.)
        let t0 = crate::tick::Tick::now();
        let r = self.d.submit(&cbs, Some((self.timeline, self.sync.serial)), vk::Fence::null());
        self.pf("rec: vkQueueSubmit (setup)", t0);
        if let Err(e) = r {
            self.note("setup submit failed (device lost?)", || e.to_string());
            self.lost = true;
            // As in `submit`: no serial the timeline never reaches.
            self.sync.serial -= 1;
            return;
        }
        self.vk.ledger.submitted(&cbs, self.sync.serial);
        self.sync.inflight.push((self.sync.serial, cbs));
        self.sync.inflight_temps.push((crate::state::TimelineEpoch::gfx_only(self.sync.serial), temps));
        self.record_setup_gfx_serial(self.sync.serial);
    }

    /// Notes what the command-buffer ledger refused or found out of order (`cbpool.rs`, rule 5).
    pub(crate) fn cb_notes(&mut self) {
        for (kind, detail) in self.vk.ledger.take_bad() {
            self.note(kind, || detail);
        }
        for (kind, detail) in self.vk.compute_ledger.take_bad() {
            self.note(kind, || detail);
        }
        for (kind, n, first) in crate::desccheck::take_notes() {
            self.note(kind, || format!("{first} ({n} so far)"));
        }
    }

    /// Submits what `submit` held back (one submission for all of it).
    pub fn flush_held(&self) {
        // The descriptor bytes made aside go first (`descjob`, boxon-gpu-vk `SyncedHeaps::drop`):
        // the submission thread waits for them; without it, the renderer. Writes made after
        // this are collected behind them, whether or not an Execute is under way (a setup flush
        // comes in the middle of one: descjob's order rule).
        let ticket = if self.sync.submitter.is_some() { self.aside_send() } else {
            self.aside_join();
            None
        };
        let (cbs, serial) = {
            let mut h = self.sync.held.borrow_mut();
            if h.0.is_empty() {
                return;
            }
            (std::mem::take(&mut h.0), h.1)
        };
        let mut cbs = cbs;
        let tapes = std::mem::take(&mut *self.vk.pending.borrow_mut());
        let n = cbs.len() as u64;
        if self.lat_pool != vk::QueryPool::null() {
            // GPU start and end of this submission (timestamps in two small command buffers
            // around it), read in `retire`.
            let q = (self.lat_next.get() % (LAT_QUERIES / 2)) * 2;
            self.lat_next.set(self.lat_next.get() + 1);
            unsafe {
                let ta = crate::tick::Tick::now();
                let two = [self.vk.alloc_real().unwrap(), self.vk.alloc_real().unwrap()];
                self.pf("rec:  latency pair allocated and begun", ta);
                self.vk.cmd_reset_query_pool(two[0], self.lat_pool, q, 2);
                self.vk.cmd_write_timestamp2(two[0], vk::PipelineStageFlags2::TOP_OF_PIPE, self.lat_pool, q);
                self.d.dev.end_command_buffer(two[0]).unwrap();
                self.vk.cmd_write_timestamp2(two[1], vk::PipelineStageFlags2::ALL_COMMANDS, self.lat_pool, q + 1);
                self.d.dev.end_command_buffer(two[1]).unwrap();
                self.vk.ledger.submitted(&two, serial);
                cbs.insert(0, two[0]);
                cbs.push(two[1]);
                self.lat_pending.borrow_mut().push((serial, q, [two[0], two[1]]));
            }
        }
        let async_wait = self.sync.async_wait_pending.replace(0);
        let comp_wait = self.sync.comp_wait_pending.replace(0);
        if let Some(sub) = &self.sync.submitter {
            // The submission thread takes it (merging what queues up meanwhile).
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            if sub.tx.send(Job::Batch(cbs, serial, ticket, tapes, async_wait, comp_wait)).is_err() {
                self.sync.held_failed.set(true);
            }
            return;
        }
        let t0 = crate::tick::Tick::now();
        crate::tape::resolve(&mut cbs, &tapes);
        let mut waits = Vec::new();
        if async_wait > 0 && self.d.async_timeline != vk::Semaphore::null() {
            waits.push((self.d.async_timeline, async_wait, vk::PipelineStageFlags::ALL_COMMANDS));
        }
        if comp_wait > 0 && self.compute_timeline != vk::Semaphore::null() {
            waits.push((self.compute_timeline, comp_wait, vk::PipelineStageFlags::ALL_COMMANDS));
        }
        let r = dev::submit_on_waits(&self.d.dev, self.d.queue, self.d.keep.as_deref(), &cbs, &waits, Some((self.timeline, serial)), vk::Fence::null());
        self.pf("rec: vkQueueSubmit", t0);
        lat::ev("submit", serial, n);
        umem::bindlog_line(format_args!("submitted {serial}"));
        if r.is_err() {
            self.sync.held_failed.set(true);
        }
    }

    /// Live: submissions go to a thread of their own, as vkd3d-proton's queues have one
    /// (`d3d12_command_queue_submission_worker_main`): a vkQueueSubmit costs about 1.5 ms here,
    /// mostly in the kernel, and off the renderer every Execute's work reaches the GPU at once.
    /// The thread merges what queues up while it is in a submission. Measured against merging on
    /// the renderer and against one submit per Execute: learnings vkback-live-cpu.md (p17, p24,
    /// p25).
    pub fn start_submitter(&mut self) {
        if self.sync.submitter.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)> = Default::default();
        let (dev, queue, timeline, async_timeline, compute_timeline, title_compute_queue, title_compute_dedicated, st, mem) = (
            self.d.dev.clone(),
            self.d.queue,
            self.timeline,
            self.d.async_timeline,
            self.compute_timeline,
            self.d.title_compute_queue.map(|(q, _)| q),
            self.d.title_compute_dedicated,
            state.clone(),
            self.d.keep.clone(),
        );
        let spawned = std::thread::Builder::new().name("vkback-submit".into()).spawn(move || {
            ccd::pin(ccd::Group::Renderer);
            boost_thread_priority();
            while let Ok(first) = rx.recv() {
                let mut jobs = vec![first];
                while let Ok(j) = rx.try_recv() {
                    jobs.push(j);
                }
                let n = jobs.len();
                let (mut cbs, mut serial, mut async_wait, mut comp_wait) = (Vec::<vk::CommandBuffer>::new(), 0u64, 0u64, 0u64);
                let failed = std::cell::Cell::new(false);
                let submits = std::cell::Cell::new(0u64);
                let (mut calls, mut call_time) = (0u64, std::time::Duration::ZERO);
                let own = std::cell::Cell::new([(0u64, std::time::Duration::ZERO); 2]);
                let add = |i: usize, t0: std::time::Instant| {
                    let mut o = own.get();
                    o[i] = (o[i].0 + 1, o[i].1 + t0.elapsed());
                    own.set(o);
                };
                // Lists and setup jobs alike: after umem's queued binds, publishing the serial (`dev::submit_on`).
                let mut ticket: Option<crate::descjob::Ticket> = None;
                type PendingBatch = (Vec<vk::CommandBuffer>, Vec<std::sync::Arc<crate::tape::Batch>>);
                let mut pending_batches: Vec<PendingBatch> = Vec::new();
                let submit = |cbs: &mut Vec<vk::CommandBuffer>, pending: &mut Vec<PendingBatch>, serial: u64, async_wait: &mut u64, comp_wait: &mut u64, ticket: &mut Option<crate::descjob::Ticket>| {
                    if pending.is_empty() && cbs.is_empty() {
                        return;
                    }
                    for (mut c, tapes) in pending.drain(..) {
                        if !tapes.is_empty() {
                            let t0 = std::time::Instant::now();
                            crate::tape::resolve(&mut c, &tapes);
                            add(1, t0);
                        }
                        cbs.extend(c);
                    }
                    // INVARIANT (#199): `tape::resolve` only waits for worker CB replay, which
                    // binds the fixed descriptor buffer addresses (`[dbuf0.addr, dbuf1.addr]`) and
                    // never reads descriptor payload bytes; waiting on `descjob::Ticket` here
                    // overlaps descriptor copies with tape replay while still completing before
                    // `cbs.is_empty()` (never dropping a `Ticket` unawaited) and `vkQueueSubmit`.
                    if let Some(t) = ticket.take() {
                        t.wait();
                    }
                    if cbs.is_empty() {
                        return;
                    }
                    let aw = std::mem::take(async_wait);
                    let cw = std::mem::take(comp_wait);
                    let mut waits = Vec::new();
                    if aw > 0 && async_timeline != vk::Semaphore::null() {
                        waits.push((async_timeline, aw, vk::PipelineStageFlags::ALL_COMMANDS));
                    }
                    if cw > 0 && compute_timeline != vk::Semaphore::null() {
                        waits.push((compute_timeline, cw, vk::PipelineStageFlags::ALL_COMMANDS));
                    }
                    let t0 = std::time::Instant::now();
                    let r = dev::submit_on_waits(&dev, queue, mem.as_deref(), cbs, &waits, Some((timeline, serial)), vk::Fence::null());
                    add(0, t0);
                    lat::ev("submit", serial, cbs.len() as u64);
                    umem::bindlog_line(format_args!("submitted {serial}"));
                    if r.is_err() {
                        failed.set(true);
                    }
                    submits.set(submits.get() + 1);
                    cbs.clear();
                };
                for j in jobs {
                    match j {
                        Job::Batch(c, s, t, tapes, aw, cw) => {
                            if (aw > 0 || cw > 0) && !pending_batches.is_empty() {
                                submit(&mut cbs, &mut pending_batches, serial, &mut async_wait, &mut comp_wait, &mut ticket);
                            }
                            pending_batches.push((c, tapes));
                            serial = serial.max(s);
                            async_wait = async_wait.max(aw);
                            comp_wait = comp_wait.max(cw);
                            if t.is_some() {
                                ticket = t;
                            }
                        }
                        // Title `kind == 2` async compute batch (`#264`): flush any preceding
                        // graphics batches first so graphics starts on-GPU immediately (maximizing
                        // overlap) and any `gfx_wait` producer is already submitted before wait.
                        Job::ComputeBatch(mut ccbs, cs, ct, ctapes, gw) => {
                            submit(&mut cbs, &mut pending_batches, serial, &mut async_wait, &mut comp_wait, &mut ticket);
                            if !ctapes.is_empty() {
                                let t0 = std::time::Instant::now();
                                crate::tape::resolve(&mut ccbs, &ctapes);
                                add(1, t0);
                            }
                            if let Some(t) = ct {
                                t.wait();
                            }
                            if !ccbs.is_empty() {
                                let wait = (gw > 0 && timeline != vk::Semaphore::null())
                                    .then_some((timeline, gw, vk::PipelineStageFlags::ALL_COMMANDS));
                                let t0 = std::time::Instant::now();
                                let r = if let Some(cq) = title_compute_queue {
                                    dev::submit_title_compute_on_wait(
                                        &dev,
                                        cq,
                                        title_compute_dedicated,
                                        compute_timeline,
                                        mem.as_deref(),
                                        &ccbs,
                                        wait,
                                        cs,
                                    )
                                } else {
                                    Err(vk::Result::ERROR_FEATURE_NOT_PRESENT)
                                };
                                add(0, t0);
                                lat::ev("submit_comp", cs, ccbs.len() as u64);
                                if r.is_err() {
                                    failed.set(true);
                                }
                                submits.set(submits.get() + 1);
                            }
                        }
                        // What came before it goes first (one submission), then the call.
                        Job::Call(f) => {
                            submit(&mut cbs, &mut pending_batches, serial, &mut async_wait, &mut comp_wait, &mut ticket);
                            let t0 = std::time::Instant::now();
                            f();
                            calls += 1;
                            call_time += t0.elapsed();
                        }
                    }
                }
                submit(&mut cbs, &mut pending_batches, serial, &mut async_wait, &mut comp_wait, &mut ticket);
                let mut g = umem::lockwait::lock(&st.0).unwrap_or_else(|p| p.into_inner());
                g.pending -= n;
                g.submits += submits.get();
                g.calls += calls;
                g.call_time += call_time;
                for (a, b) in g.own.iter_mut().zip(own.get()) {
                    *a = (a.0 + b.0, a.1 + b.1);
                }
                if failed.get() {
                    g.failed = true;
                }
                st.1.notify_all();
            }
        });
        match spawned {
            Ok(_) => self.sync.submitter = Some(Submitter { tx, state }),
            // Deliberate fallback: submissions stay on the renderer (one per Execute), slower
            // but correct.
            Err(e) => self.note("no submission thread (submits stay on the renderer)", || e.to_string()),
        }
    }

    /// Runs `f` on the queue after everything submitted so far: on the submission thread when there
    /// is one (in order with the batches, without waiting for it), here otherwise. The port of
    /// vkd3d-proton's present (swapchain.c `dxgi_vk_swap_chain_Present` hands
    /// `dxgi_vk_swap_chain_present_callback` to the queue's submission worker with
    /// `d3d12_command_queue_enqueue_callback`, command.c:26432; the worker runs it at
    /// `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, command.c:26653): the renderer no longer waits for
    /// the submission thread at every present, nor submits and presents under the queue lock.
    pub fn queue_call(&self, f: Box<dyn FnOnce() + Send>) {
        self.flush_held();
        if let Some(sub) = &self.sync.submitter {
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            match sub.tx.send(Job::Call(f)) {
                Ok(()) => return,
                Err(std::sync::mpsc::SendError(job)) => {
                    // The thread is gone (it never is while the backend lives): run it here.
                    umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending -= 1;
                    if let Job::Call(f) = job {
                        f();
                    }
                    return;
                }
            }
        }
        f();
    }

    /// The submission thread's time since the last ask, as profile entries (label, (seconds,
    /// count)); not the renderer's time: the presents' blit submit and vkQueuePresent
    /// (`queue_call`), and its own by kind (`SubState::own`).
    pub(crate) fn submit_thread_prof(&self, v: &mut Vec<(&'static str, (f64, u64))>) {
        let Some(sub) = &self.sync.submitter else { return };
        let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
        let calls = (std::mem::take(&mut g.calls), std::mem::take(&mut g.call_time));
        let [submits, tapes] = std::mem::take(&mut g.own);
        drop(g);
        let labels = ["submit thread: present calls (blit submit, vkQueuePresent)", "submit thread: vkQueueSubmit (with umem's bind flush)", "submit thread: wait for the taped lists' replay"];
        for (k, (n, t)) in labels.into_iter().zip([calls, submits, tapes]) {
            if n > 0 {
                v.push((k, (t.as_secs_f64(), n)));
            }
        }
    }

    /// Waits until the submission thread has submitted everything handed to it (before any
    /// other submission to the queue, which must come after it).
    pub fn drain_submits(&self) {
        if let Some(sub) = &self.sync.submitter {
            let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
            while g.pending > 0 {
                g = sub.state.1.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            if g.failed {
                self.sync.held_failed.set(true);
            }
        }
    }

    /// Waits for every submitted batch across graphics, title-compute, and async-fill timelines (`#264`).
    pub(crate) fn wait_gpu(&mut self) {
        if self.sync.serial == 0 && self.sync.compute_serial == 0 && self.sync.async_serial == 0 {
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.wait_gpu_inner();
        self.pf("wait: wait_gpu (timeline)", t0);
    }

    fn wait_gpu_inner(&mut self) {
        self.flush_held();
        self.drain_submits();
        if self.sync.serial > 0 {
            let (sems, vals) = ([self.timeline], [self.sync.serial]);
            let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
            if unsafe { self.d.dev.wait_semaphores(&info, u64::MAX) }.is_err() {
                self.lost = true;
            }
        }
        if self.sync.compute_serial > 0 {
            let (sems, vals) = ([self.compute_timeline], [self.sync.compute_serial]);
            let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
            if unsafe { self.d.dev.wait_semaphores(&info, u64::MAX) }.is_err() {
                self.lost = true;
            }
        }
        if self.d.async_pool.is_some() && self.sync.async_serial > 0 {
            let (s, v) = ([self.d.async_timeline], [self.sync.async_serial]);
            unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), u64::MAX) }.ok();
        }
        self.retire();
    }
}

/// Best-effort priority boost for time-critical submit/renderer worker threads (`MMCSS "Pro Audio"`
/// on Windows when `avrt.dll` is available, `setpriority(-5)` on Unix).
pub(crate) fn boost_thread_priority() {
    let _ = enable_pro_audio_mmcss();
    #[cfg(unix)]
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -5);
    }
}

/// Registers the calling thread with Windows MMCSS `"Pro Audio"` (`avrt.dll`), returning `true` on
/// success. Safe no-op (`false`) on non-Windows platforms or when `avrt.dll` is unavailable.
pub(crate) fn enable_pro_audio_mmcss() -> bool {
    #[cfg(windows)]
    {
        type Handle = *mut core::ffi::c_void;
        type AvSetFn = unsafe extern "system" fn(*const core::ffi::c_char, *mut u32) -> Handle;

        unsafe extern "system" {
            fn LoadLibraryA(name: *const core::ffi::c_char) -> Handle;
            fn GetProcAddress(module: Handle, proc_name: *const core::ffi::c_char) -> *const core::ffi::c_void;
        }

        unsafe {
            let avrt = LoadLibraryA(c"avrt.dll".as_ptr());
            if avrt.is_null() {
                return false;
            }
            let sym = GetProcAddress(avrt, c"AvSetMmThreadCharacteristicsA".as_ptr());
            if sym.is_null() {
                return false;
            }
            let f: AvSetFn = core::mem::transmute(sym);
            let mut task_idx = 0u32;
            !f(c"Pro Audio".as_ptr(), &mut task_idx).is_null()
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::{setup_fill_chunks, SETUP_FILL_CHUNK};

    #[test]
    fn setup_fill_chunks_preserves_order_and_bounds() {
        assert_eq!(SETUP_FILL_CHUNK, 32);
        let empty: Vec<u32> = Vec::new();
        assert_eq!(setup_fill_chunks(&empty).count(), 0);

        for n in [1usize, 17, 32, 33, 64, 65, 100] {
            let fills: Vec<usize> = (0..n).collect();
            let chunks: Vec<&[usize]> = setup_fill_chunks(&fills).collect();
            let expected_chunks = n.div_ceil(SETUP_FILL_CHUNK);
            assert_eq!(chunks.len(), expected_chunks, "n={n}");
            for (idx, chunk) in chunks.iter().enumerate() {
                if idx + 1 < chunks.len() {
                    assert_eq!(chunk.len(), SETUP_FILL_CHUNK);
                } else {
                    assert!(!chunk.is_empty() && chunk.len() <= SETUP_FILL_CHUNK);
                }
            }
            let flattened: Vec<usize> = chunks.into_iter().flatten().copied().collect();
            assert_eq!(flattened, fills);
        }
    }

    #[test]
    fn timeline_epoch_requires_both_gfx_and_compute_completion_264() {
        use crate::state::TimelineEpoch;
        // Graphics-only epoch (VKB_COMPUTE_QUEUE=0 / idle compute) reduces to gfx <= done.gfx.
        let gfx_only = TimelineEpoch::gfx_only(5);
        assert!(!gfx_only.is_reached(TimelineEpoch::new(4, 0)));
        assert!(gfx_only.is_reached(TimelineEpoch::new(5, 0)));
        // Dual-timeline epoch stays live until both graphics and compute reach their serials.
        let dual = TimelineEpoch::new(5, 3);
        assert!(!dual.is_reached(TimelineEpoch::new(5, 2)));
        assert!(!dual.is_reached(TimelineEpoch::new(4, 3)));
        assert!(dual.is_reached(TimelineEpoch::new(5, 3)));
        assert!(dual.is_reached(TimelineEpoch::new(8, 4)));
    }
}

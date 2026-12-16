//! Stage 2 parallel worker dispatch and Stage 3 submission-order tape merge (`flush_parallel_chunk`,
//! `run_whole_lists`) for [`super::Live`].
//!
//! Ownership & Threading: Dispatches immutable `&BackendSnap` + `&[TaskSpec]` jobs from `vkback-live`
//! onto `vkback-list*` workers under `PoolWait` synchronization, then merges `ListOut` deltas and
//! virtual `TapeData` handles back into `&mut Live` in deterministic D3D12 submission order.
//!
//! Profile labels (`vk.log` `profile since the last line`, `#269`): `execpar: stage2+3 record+merge`
//! is split into `caller drain` (the renderer records lists itself), `helper wait` (it then blocks
//! for `vkback-list*` still recording) and `stage3 merge`; `stage1 precheck` and `stage1 slots
//! checked` are the slot precheck's time and deduplicated slot reads inside `stage1 prepare`.

use super::*;

impl Live {
    pub(super) fn flush_parallel_chunk(&mut self, specs: &mut Vec<TaskSpec<'_>>, slabs: &mut Stage1Slabs) {
        if specs.is_empty() {
            slabs.clear();
            return;
        }
        let t_s23 = crate::tick::Tick::now();
        let n = specs.len();
        thread_local! {
            static CHUNK_POOL: std::cell::RefCell<(Vec<ListOut>, Vec<u32>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let (mut outs, mut order) = CHUNK_POOL.with(|p| std::mem::take(&mut *p.borrow_mut()));
        for out in outs.iter_mut().take(n) {
            out.clear_for_reuse();
        }
        if outs.len() < n {
            outs.resize_with(n, ListOut::default);
        }
        if self.be.dgc.as_ref().is_some_and(|d| d.active_gen.is_none()) {
            let done = self.be.completed_serial();
            if let Some(dgc) = self.be.dgc.as_mut() {
                dgc.try_acquire_free(done);
            }
        }
        let want_total = (LIST_THREADS.get() as usize).clamp(1, MAX_LIST_THREADS).min(n);
        let snap = BackendSnap {
            built: &self.be.pipes.built,
            pipelines: &self.be.pipes.pipelines,
            heaps: &self.be.desc.heaps,
            signatures: &self.be.pipes.signatures,
            buffers: &self.be.res.buffers,
            images: &self.be.res.images,
            opt_images: &self.be.res.opt_images,
            tm: self.be.tm.as_ref(),
            srv_shadow: self.be.srvshadow.as_deref(),
            view_addr: &self.be.desc.view_addr,
            strides_addr: self.be.desc.strides.as_ref().map(|b| b.addr),
            zero_buf: self.be.desc.zero_buf.as_ref().map(|b| (b.buf, b.addr, b.size)),
            scratch: self.be.pipes.scratch.as_ref().map(|b| (b.buf, b.ptr, b.addr)),
            exact_buf: self.be.desc.exact_buf.as_ref().map(|b| b.buf),
            clamp: self.be.pipes.clamp,
            dbuf_addrs: [self.be.desc.dbuf0.addr, self.be.desc.dbuf1.addr],
            mem_base: self.be.desc.mem_base,
            has_m5: self.be.d.m5.is_some(),
            skip_rr: skip_rr_setting(),
            debug_labels: self.be.d.has_debug_labels(),
            slab_targets: &slabs.targets,
            slab_clears: &slabs.clears,
            slab_vrs: &slabs.vrs_imgs,
            vrs: self.be.d.vrs,
            slab_tex_copies: &slabs.tex_copies,
            slab_exact_reads: &slabs.exact_reads,
            dgc: self.be.dgc.as_ref().map(|d| d.snap()),
        };

        thread_local! {
            static CALLER_TLS: std::cell::RefCell<(ListRec, HashSet<u64>, WorkerScratch)> =
                std::cell::RefCell::new((ListRec::new(), HashSet::default(), WorkerScratch::default()));
        }
        let total_calls: usize = specs.iter().map(|s| s.calls.len()).sum();
        let max_helpers = want_total.saturating_sub(1);
        let want_helpers = if total_calls < 128 { 0 } else { (total_calls / 128).min(n.saturating_sub(1)).min(max_helpers) };
        let pool = list_pool();
        let helpers = if want_helpers == 0 { 0 } else { ensure_workers(pool, want_helpers) };
        // #269: stage 2+3 is split into `caller drain` (the renderer records lists itself), `helper
        // wait` (it then blocks for the `vkback-list*` workers still recording) and `stage3 merge`.
        let t_drain = crate::tick::Tick::now();
        if helpers == 0 {
            CALLER_TLS.with(|cell| {
                let (rec, att, ws) = &mut *cell.borrow_mut();
                for (spec, out) in specs.iter().zip(outs.iter_mut().take(n)) {
                    record_one_list(&snap, spec, rec, att, ws, out);
                }
            });
            self.be.pf("execpar: caller drain", t_drain);
        } else {
            order.clear();
            order.extend(0..n as u32);
            order.sort_unstable_by(|&a, &b| specs[b as usize].calls.len().cmp(&specs[a as usize].calls.len()));
            let job = Arc::new(ParJob {
                kind: 0,
                snap_ptr: &snap as *const BackendSnap<'_> as usize,
                specs_ptr: specs.as_ptr() as usize,
                outs_ptr: outs.as_mut_ptr() as usize,
                order_ptr: order.as_ptr() as usize,
                len: n,
                next: AtomicUsize::new(0),
            });
            let _wait = PoolWait(pool);
            {
                let mut g = umem::lockwait::lock(&pool.mu).unwrap_or_else(|e| e.into_inner());
                g.job = Some(job.clone());
                g.active_workers = helpers;
                g.claimed = 0;
                g.running = 0;
                g.round += 1;
                pool.running_atom.store(0, Ordering::Release);
                pool.round_atom.store(g.round, Ordering::Release);
                if g.parked > 0 {
                    if helpers == 1 {
                        pool.work_cv.notify_one();
                    } else {
                        pool.work_cv.notify_all();
                    }
                }
            }
            CALLER_TLS.with(|cell| {
                let (rec, att, ws) = &mut *cell.borrow_mut();
                drain_job(&job, rec, att, ws);
            });
            self.be.pf("execpar: caller drain", t_drain);
            let t_wait = crate::tick::Tick::now();
            drop(_wait);
            self.be.pf("execpar: helper wait", t_wait);
        }

        // Stage 3: deterministic submission-order merge.
        let t_merge = crate::tick::Tick::now();
        let present_no = self.be.present_no;
        for (spec, out) in specs.drain(..).zip(outs.iter_mut().take(n)) {
            self.be.status.push(crate::ListStatus {
                list: spec.list_id,
                dispatches: out.dispatches,
                draws: out.draws,
                indirects: out.indirects,
                issues: Default::default(),
            });
            for td in out.cbs.drain(..) {
                let vcb = self.be.vk.store.adopt(td);
                self.be.sync.cb_gen += 1;
                self.be.sync.ended.push(vcb);
            }
            if !spec.texback_ids.is_empty() {
                self.be.flush_texback_ids(&slabs.texback_ids[spec.texback_ids.clone()]);
            }
            self.be.draws += out.draws; self.be.dispatches += out.dispatches;
            self.be.indirects += out.indirects; self.be.desc.exact_copies += out.exact_copies;
            self.ev_counts[5] += out.ev_calls;
            if out.prev_pipe != 0 { self.be.pipes.prev_pipe = out.prev_pipe; }
            self.be.sync.dirty |= out.dirty;
            self.be.sync.since = out.exit_sync.since; self.be.sync.sync_stats.pending = out.exit_sync.pending;
            self.be.sync.after_barrier = out.exit_sync.after_barrier; self.be.sync.need_barrier = false;
            self.be.sync.att_written.clear(); self.be.sync.bound.0 = vk::CommandBuffer::null();

            let s = &mut self.be.sync.sync_stats;
            s.epochs += out.sync.epochs; s.barriers += out.sync.barriers;
            s.title_barriers += out.sync.title_barriers; s.title_barriers_skipped += out.sync.title_barriers_skipped;
            s.war_barriers += out.sync.war_barriers;
            s.title_syncs += out.sync.title_syncs; s.copy_barriers += out.sync.copy_barriers;
            s.merged_draws += out.sync.merged_draws; s.attachment_barriers += out.sync.attachment_barriers;
            s.narrow_barriers += out.sync.narrow_barriers; s.ops += out.sync.ops;
            s.clamp_prologues += out.sync.clamp_prologues; s.clamps += out.sync.clamps; s.clamp_dispatches += out.sync.clamp_dispatches;
            self.be.hot_counts.add_pre_op(out.sync.ops);

            self.be.pipes.pstate.merge(&mut out.pstate);
            for &(tag_n, pipe) in &out.clamp_tags {
                self.be.pipes.clamp_tags.tag(tag_n, pipe, present_no);
            }
            for (what, count, example) in out.note_agg.drain(..) {
                if let Some(iss) = self.be.issues.get_mut(what) {
                    iss.add(count, example);
                } else {
                    self.be.issues.entry(what.to_owned()).or_default().add(count, example);
                }
            }
            for (what, detail) in out.fails.drain(..) {
                self.be.fail(what, move || detail);
            }
            for (va, sz) in out.pinned.drain(..) {
                self.be.res.pins.pin_transient(va, sz);
            }
        }
        CHUNK_POOL.with(|p| *p.borrow_mut() = (outs, order));
        slabs.clear();
        self.be.pf("execpar: stage3 merge", t_merge);
        self.be.pf("execpar: stage2+3 record+merge", t_s23);
    }

    /// Runs a batch of whole command lists (`(list_id, &Arc<ClosedList>)`), translating eligible
    /// sub-batches in parallel across `vkback-list*` workers and falling back serially for any
    /// copy/clear/hooked list at its exact submission index.
    pub(in crate::live) fn run_whole_lists<'a>(&mut self, items: &[(u64, &'a Arc<ClosedList>)]) {
        let singleton_ok = items.len() == 1 && items[0].1.len() >= 64 && items[0].1.par_fb == 0;
        if !self.can_parallel_lists(items.len(), singleton_ok) {
            if items.len() == 1 {
                self.be.pf_count("execpar: fallback: singleton (count only)");
            }
            for &(l, v) in items {
                if let Some(dgc) = self.be.dgc.as_ref() {
                    dgc.stats.serial_fallback.fetch_add(1, Ordering::Relaxed);
                }
                self.run_list(l, v, (0..v.len()).map(|i| (i, true)));
                self.stats.lists_run += 1;
            }
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.sync_fast_view_heaps();
        thread_local! {
            static SLAB_POOL: std::cell::RefCell<Stage1Slabs> = std::cell::RefCell::new(Stage1Slabs::default());
        }
        let mut slabs = SLAB_POOL.with(|p| std::mem::take(&mut *p.borrow_mut()));
        slabs.clear();
        let mut specs: Vec<TaskSpec<'a>> = Vec::with_capacity(items.len());
        let mut carry = SyncCarry {
            since: self.be.sync.since,
            pending: self.be.sync.sync_stats.pending,
            after_barrier: self.be.sync.after_barrier,
        };

        let mut t_s1 = crate::tick::Tick::now();
        let mut s1_n = 0u64;
        for &(l, v) in items {
            let mark = slabs.marks();
            // INVARIANT (#313): Stage 1 plans before any tape exists; a Phase 2 optimal-layout
            // demotion requested here is deferred to a serial replay (`opt_demote_deferred`).
            self.be.sync.stage1_preparing = true;
            let prep = self.prepare_list_spec(l, v, &mut carry, &mut slabs);
            self.be.sync.stage1_preparing = false;
            s1_n += 1;
            if let Some(spec) = prep {
                specs.push(spec);
                self.stats.lists_run += 1;
            } else {
                slabs.rollback(mark);
                self.be.pf_batch("execpar: stage1 prepare", t_s1, s1_n);
                s1_n = 0;
                self.flush_parallel_chunk(&mut specs, &mut slabs);
                if let Some(dgc) = self.be.dgc.as_ref() {
                    dgc.stats.serial_fallback.fetch_add(1, Ordering::Relaxed);
                }
                self.run_list_inner(l, v, (0..v.len()).map(|i| (i, true)));
                // INVARIANT (#313): a serial replay applies (and consumes) any demotion this list
                // deferred while it was being planned; never carry the flag into the next list.
                self.be.sync.opt_demote_deferred = false;
                self.sync_fast_view_heaps();
                self.stats.lists_run += 1;
                carry = SyncCarry {
                    since: self.be.sync.since,
                    pending: self.be.sync.sync_stats.pending,
                    after_barrier: self.be.sync.after_barrier,
                };
                t_s1 = crate::tick::Tick::now();
            }
        }
        self.be.pf_batch("execpar: stage1 prepare", t_s1, s1_n);
        self.flush_parallel_chunk(&mut specs, &mut slabs);
        // #269: Stage 1's slot precheck, and the deduplicated slot reads it checked (U20).
        self.be.pf_add("execpar: stage1 precheck", std::mem::take(&mut slabs.precheck));
        self.be.pf_count_n("execpar: stage1 slots checked (count only)", std::mem::take(&mut slabs.slots_checked));
        SLAB_POOL.with(|p| *p.borrow_mut() = slabs);
        self.be.pf("live: run_list (total)", t0);
    }
}

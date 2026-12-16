//! `VulkanBackend` profiling, latency/GPU timestamping, live diagnostics, direct-descriptor
//! transition, and `Drop` teardown.
//!
//! Extracted from `lib.rs` to keep profiling, diagnostic inspection, lifecycle trimming, and
//! resource cleanup separate from initialization and `Backend` trait dispatch.

use crate::*;

impl VulkanBackend {
    pub fn pf(&self, k: &'static str, t0: impl crate::tick::Stamp) {
        let (d, end) = t0.span();
        self.pf_span_n(k, d, Some(end), 1);
    }

    pub fn pf_batch(&self, k: &'static str, t0: impl crate::tick::Stamp, count: u64) {
        if count > 0 {
            let (d, end) = t0.span();
            self.pf_span_n(k, d, Some(end), count);
        }
    }

    /// A profile count without time.
    pub fn pf_count(&self, k: &'static str) {
        self.pf_span_n(k, std::time::Duration::ZERO, None, 1);
    }

    /// Adds `count` to a profile counter without recording wall time.
    pub fn pf_count_n(&self, k: &'static str, count: u64) {
        if count > 0 {
            self.pf_span_n(k, std::time::Duration::ZERO, None, count);
        }
    }

    /// Time from elsewhere (other threads, the GPU, a sum of pieces) under a label: counted in its total,
    /// no own time (it is not one span of this thread, so it cannot hold or be held by other labels).
    pub(crate) fn pf_add(&self, k: &'static str, d: std::time::Duration) {
        self.pf_span_n(k, d, None, 1);
    }

    /// `d` under label `k`; `end` (profile clock, `tick::Tick::ns`) when it is one span of this thread
    /// that just ended; its own time is `lat::own_time`.
    fn pf_span_n(&self, k: &'static str, d: std::time::Duration, end: Option<u64>, count: u64) {
        let own = end.map_or(std::time::Duration::ZERO, |end| crate::lat::own_time(&mut self.prof_open.borrow_mut(), end, d));
        let mut p = self.prof.borrow_mut();
        // Few labels (about 80): a linear scan by address beats hashing the text; a hit moves one
        // place forward, so the per-op labels end up first.
        match p.iter().position(|e| std::ptr::eq(e.k, k)) {
            Some(i) => {
                let e = &mut p[i];
                e.t += d;
                e.n += count;
                e.own += own;
                if i > 0 {
                    p.swap(i, i - 1);
                }
            }
            None => p.push(crate::lat::Label { k, t: d, n: count, own }),
        }
    }

    /// GPU timestamp at a command buffer's start or end (pairs: start, end).
    pub(crate) fn ts(&mut self, cb: vk::CommandBuffer) {
        if self.ts_n < TS_CAP {
            unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.ts_pool, self.ts_n) };
            self.ts_n += 1;
        }
    }

    /// Op-class timeline mark: the GPU time until the next mark in the same command buffer counts
    /// for `label`. In [`gpuprof::GpuProfMode::Pass`], consecutive identical draw/dispatch ops
    /// collapse into a single `BOTTOM_OF_PIPE` pass span while retaining per-pass op counts.
    pub(crate) fn mark(&mut self, cb: vk::CommandBuffer, label: &'static str) {
        self.mark_gen(cb, label, self.sync.cb_gen);
    }

    /// Variant of [`Self::mark`] tagging a timestamp with an explicit `cb_gen` (e.g. an open
    /// `clamp_pro` command buffer whose `cb_gen` differs from the active body CB).
    pub(crate) fn mark_gen(&mut self, cb: vk::CommandBuffer, label: &'static str, cb_gen: u64) {
        if !self.marks_on {
            return;
        }
        let Some((list, pass, stage)) = self.prof_tags.prepare_mark(cb_gen, label, self.rec.cur_pipeline) else {
            return;
        };
        let n = self.marks.len() as u32;
        if n < MK_CAP {
            self.mark_tags.push((self.rec.cur_pipeline, list, pass));
            unsafe { self.vk.cmd_write_timestamp2(cb, stage, self.mk_pool, n) };
            self.marks.push((n, label, cb_gen));
        }
    }

    /// Sum of the GPU time between each start/end timestamp pair, in seconds (after `finish`).
    pub fn gpu_seconds(&self) -> Option<f64> {
        let n = self.ts_n as usize & !1;
        if n == 0 {
            return None;
        }
        let mut r = vec![0u64; n];
        unsafe { self.d.dev.get_query_pool_results(self.ts_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) }.ok()?;
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        Some(r.as_chunks::<2>().0.iter().map(|p| p[1].saturating_sub(p[0]) as f64).sum::<f64>() * period * 1e-9)
    }

    /// Reads a texture's mip 0 (all layers/slices), tightly packed.
    /// Standalone check: dispatch one compute shader (by `ShaderIdx`) with every descriptor null/dummy and zero push data.
    pub fn test_dispatch(&mut self, shader: u32, groups: (u32, u32, u32)) -> Result<f64, String> {
        let info = PipelineInfo { shaders: vec![("compute".to_owned(), shader)], graphics: None, graphics_bad: false };
        self.pipes.pipelines.insert(1, info);
        self.rec.cur_pipeline = 1;
        self.sync.batch = true;
        unsafe {
            let cb = self.d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.d.pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            self.d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            self.sync.cb = Some(cb);
            self.dispatch_call(Some(groups), None);
            self.sync.cb = None;
            self.d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let t = crate::tick::Tick::now();
            let cbs = [cb];
            self.d.submit(&cbs, None, vk::Fence::null()).map_err(|e| e.to_string())?;
            self.d.dev.queue_wait_idle(self.d.queue).map_err(|e| e.to_string())?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        }
    }

    /// Waits for all submitted work.
    pub fn finish(&mut self) {
        self.wait_gpu();
    }

    /// Pages of the VKB_DIFFBUF region that changed since the first list began.
    pub fn diff_report(&self) {
        let Some((a, v)) = &self.snap else { return };
        let mut ranges: Vec<(u64, u64)> = vec![];
        for i in 0..v.len() / 4096 {
            let mut cur = [0u8; 4096];
            unsafe { std::ptr::copy_nonoverlapping((*a as usize + i * 4096) as *const u8, cur.as_mut_ptr(), 4096) };
            if cur[..] != v[i * 4096..(i + 1) * 4096] {
                let p = a + i as u64 * 4096;
                match ranges.last_mut() {
                    Some(l) if l.1 == p => l.1 = p + 4096,
                    _ => ranges.push((p, p + 4096)),
                }
            }
        }
        let total: u64 = ranges.iter().map(|r| r.1 - r.0).sum();
        println!("diff of {:#x}+{:#x}: {} KiB changed in {} ranges", a, v.len(), total >> 10, ranges.len());
        for r in ranges.iter().take(400) {
            println!("  changed {:#x}..{:#x} (+{:#x})", r.0, r.1, r.0 - a);
        }
    }

    pub fn applied_bytes(&self) -> u64 {
        self.tm.as_ref().map_or(0, |t| t.applied_bytes)
    }

    // ---- descriptors ----------------------------------------------------------------

    /// The image behind a texture resource (live present): image, width, height, format.
    pub fn image_of(&self, id: u64) -> Option<(vk::Image, u32, u32, vk::Format)> {
        self.res.images.get(&id).map(|i| (i.image, i.desc.width as u32, i.desc.height, i.fmt))
    }

    pub fn pipelines_built(&self) -> usize {
        self.pipes.built.len()
    }

    /// Live standalone: the timeline serial of the last submit (what a queue signal waits for).
    pub fn submitted_serial(&self) -> u64 {
        self.sync.serial
    }

    /// Latency trace: the timestamp query pool (`VKB_LAT`).
    pub fn lat_init(&mut self) {
        if !lat::on() || self.lat_pool != vk::QueryPool::null() {
            return;
        }
        unsafe {
            if let Ok(p) = self.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(LAT_QUERIES), None) {
                self.lat_pool = p;
            }
            let props = self.d.instance.get_physical_device_properties(self.d.phys);
            self.queue_idle.period_ns = f64::from(props.limits.timestamp_period);
            lat::ev("period_ps", (props.limits.timestamp_period * 1000.0) as u64, 0);
        }
    }

    /// Latency trace: GPU start/end of the merged submissions the timeline has passed.
    pub(crate) fn lat_collect(&mut self, done: u64) {
        if self.lat_pool == vk::QueryPool::null() {
            return;
        }
        let mut pend = self.lat_pending.borrow_mut();
        let mut free = vec![];
        // INVARIANT (#258): `lat_pending` is in submission order and `retain` visits it in that
        // order, which `QueueIdle::add` relies on to tell a gap from an overlap.
        pend.retain(|&(serial, q, two)| {
            if serial > done {
                return true;
            }
            let mut r = [0u64; 2];
            if unsafe { self.d.dev.get_query_pool_results(self.lat_pool, q, &mut r, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                lat::ev("gpu", serial, r[0]);
                lat::ev("gpuend", serial, r[1]);
                self.queue_idle.add(r[0], r[1]);
            }
            free.extend(two);
            false
        });
        drop(pend);
        if !free.is_empty() {
            self.vk.ledger.free(&self.d.dev, self.d.pool, &free, done);
        }
    }

    /// Whether a held submission failed (the device is lost); taken.
    pub fn held_failed(&mut self) -> bool {
        if self.sync.submitter.as_ref().is_some_and(|sub| umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).failed) {
            self.sync.held_failed.set(true);
        }
        if self.sync.held_failed.take() {
            self.note("submit failed (device lost?)", || "merged submission".into());
            self.lost = true;
        }
        self.lost
    }

    /// Live: moves the descriptor buffers and the stride table to host-visible VRAM and writes
    /// them from the CPU from now on (`direct`). Their contents so far are copied over. Off with
    /// Not when precise sync is off (the staged path then serves) or BAR memory is not there.
    /// Why direct writes are safe: learnings vkback-live-cpu.md (vkd3d-proton's heaps, D3D12's
    /// rule that descriptors in use stay unchanged).
    pub fn use_direct_descriptors(&mut self) {
        if !self.sync.precise || self.sync.direct {
            return;
        }
        let made = (|| -> Result<(Buf, Buf, Buf), String> {
            let u0 = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST;
            let u1 = vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST;
            let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
            let st = self.desc.strides.as_ref().ok_or("no stride table")?;
            Ok((self.d.buffer_bar(self.desc.dbuf0.size, u0)?, self.d.buffer_bar(self.desc.dbuf1.size, u1)?, self.d.buffer_bar(st.size, us)?))
        })();
        let (b0, b1, bs) = match made {
            Ok(x) => x,
            Err(e) => {
                self.note("direct descriptors unavailable (staged writes stay)", || e);
                return;
            }
        };
        self.wait_gpu();
        let st = self.desc.strides.as_ref().unwrap().buf;
        let pairs = [(self.desc.dbuf0.buf, b0.buf, self.desc.dbuf0.size), (self.desc.dbuf1.buf, b1.buf, self.desc.dbuf1.size), (st, bs.buf, bs.size)];
        let r = self.d.one_shot(|cb| unsafe {
            for (src, dst, size) in pairs {
                self.vk.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size }]);
            }
        });
        if let Err(e) = r {
            self.note("direct descriptors unavailable (staged writes stay)", || e);
            for b in [b0, b1, bs] {
                self.d.free_buf(b);
            }
            return;
        }
        let old0 = std::mem::replace(&mut self.desc.dbuf0, b0);
        let old1 = std::mem::replace(&mut self.desc.dbuf1, b1);
        let olds = self.desc.strides.replace(bs).unwrap();
        desccheck::set_bases(self.desc.dbuf0.addr, self.desc.dbuf1.addr);
        // Staged writes not flushed yet name the old buffers, which go now: they land in the new
        // ones (host-visible), in queue order. Without this they were copied into freed buffers at
        // the next op (a RADV segfault in vkCmdCopyBuffer, flatimpl 2026-11-29: the views over title
        // memory are written at setup, before this switch) and were missing from the new heap.
        for w in std::mem::take(&mut self.desc.pending) {
            let ptr = if w.buf == old0.buf {
                self.desc.dbuf0.ptr
            } else if w.buf == old1.buf {
                self.desc.dbuf1.ptr
            } else if w.buf == olds.buf {
                self.desc.strides.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr)
            } else {
                std::ptr::null_mut()
            };
            if ptr.is_null() {
                self.fail("staged descriptor write to a buffer the direct switch does not know (dropped)", || format!("+{:#x} len {}", w.off, w.len));
                continue;
            }
            // SAFETY: the new buffers are host-mapped and as large as the old ones; the GPU is idle
            // (`wait_gpu` above) and no command names them yet.
            unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), ptr.add(w.off as usize), w.len as usize) };
        }
        for b in [old0, old1, olds] {
            self.d.free_buf(b);
        }
        self.sync.direct = true;
        self.desc_ctx_reset();
    }

    /// The CPU time profile (`pf`) so far by label: (seconds, count).
    /// The CPU time profile as it stands (a copy of the label list, no merging: `lat::prof_delta` compares two).
    pub fn prof_snap(&self) -> crate::lat::Snap {
        self.hot_counts.flush_into(&mut self.prof.borrow_mut());
        self.prof.borrow().clone()
    }

    pub fn prof_map(&self) -> BTreeMap<&'static str, (f64, u64)> {
        self.hot_counts.flush_into(&mut self.prof.borrow_mut());
        let mut m: BTreeMap<&'static str, (f64, u64)> = BTreeMap::new();
        for l in self.prof.borrow().iter() {
            let e = m.entry(l.k).or_insert((0.0, 0));
            e.0 += l.t.as_secs_f64();
            e.1 += l.n;
        }
        m
    }

    /// The CPU time profile (`pf`) so far, largest first, and resets it.
    pub fn prof_report(&self) -> String {
        let mut v: Vec<(&'static str, (f64, u64))> = self.prof_map().into_iter().collect();
        self.submit_thread_prof(&mut v);
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        self.prof.borrow_mut().clear();
        // The 24 costliest timed labels, every timed `execpar:` label below them (#269: the stage 1/2/3
        // split is read from this line), then every count-only one (`pf_count`: no time to sort by).
        let timed = v.iter().filter(|(_, (t, _))| *t > 0.0);
        let head = timed.clone().take(24);
        let execpar = timed.skip(24).filter(|(k, _)| k.starts_with("execpar:"));
        head.chain(execpar).chain(v.iter().filter(|(_, (t, _))| *t == 0.0)).map(|(k, (t, n))| format!("{k} {:.0} ms/{n}", t * 1e3)).collect::<Vec<_>>().join("; ")
    }

    /// Live debugging: every op submitted and waited for alone, with pipeline statistics per draw
    /// (needs VKB_STATS at start for the query pool).
    ///
    /// When `on` is `true`, joins any pending aside descriptor work and clears `Aside::collecting`
    /// so subsequent per-op writes update descriptors and `strides` synchronously before inspection.
    pub fn debug_ops(&mut self, on: bool) {
        if on {
            // INVARIANT (#207): Flush any deferred `Job::Buf` SLOT_STRIDES writes before per-op
            // inspection (`watch_dump` / `<shot>.trace`), because `Aside::collecting` stays true
            // after batched `Execute` and would otherwise leave host `strides` stale/zeroed.
            self.aside_join();
        }
        self.sync.batch = !on;
        self.qstats = on && self.qpool != vk::QueryPool::null();
    }

    /// A pipeline's graphics state and shaders, for the live trace.
    pub fn pipeline_desc(&self, id: u64) -> String {
        match self.pipes.pipelines.get(&id) {
            Some(p) => {
                let shaders: Vec<String> = p.shaders.iter().map(|(s, i)| format!("{s}:{}", self.cfg.shaders.get(*i as usize).map_or("?", |x| x.1.as_str()))).collect();
                let g = p.graphics.as_deref().map(|g| format!("inputs {:?} cull {} ccw {} depth {} rt {:?} blend0 {:?} clip {}", g.inputs, g.cull_mode, g.front_ccw, g.depth_enable, &g.rt_formats[..g.rt_count as usize], g.blend[0], g.depth_clip));
                format!("{shaders:?} {g:?}")
            }
            None => "unknown".into(),
        }
    }

    /// The resource a target handle resolved to, its image size and format (live trace).
    /// Diagnostics (live trace frame): every render target, depth or UAV texture (2D, one sample,
    /// not depth), mip 0 layer 0 read back after the GPU is idle: id, size, format, the share of
    /// sampled texels that are non-zero, and for 16-bit float formats the largest finite value and
    /// the NaN/Inf count. Finds the first stage of a frame whose outputs are empty.
    pub fn target_census(&mut self) -> Vec<String> {
        self.wait_gpu();
        let ids: Vec<u64> = self.res.images.iter().filter(|(_, i)| i.desc.flags & 7 != 0 && i.desc.dimension == 3 && i.desc.samples <= 1 && !i.depth).map(|(&id, _)| id).collect();
        let mut out = vec![];
        for id in ids {
            let Some(i) = self.res.images.get(&id) else { continue };
            let (img, w, h, fmt, bpp, opt_layout) = (i.image, i.desc.width as u32, i.desc.height.max(1), i.fmt, i.bpp.max(1), i.opt_layout);
            let bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
            if bytes == 0 || bytes > (256 << 20) {
                continue;
            }
            let Ok(buf) = self.d.buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, true) else { continue };
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            let r = self.d.one_shot(|cb| unsafe {
                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
                if opt_layout {
                    let to_src = crate::optlayout::to_transfer_src(img);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
                }
                self.vk.cmd_copy_image_to_buffer(cb, img, crate::optlayout::transfer_src_layout(opt_layout), buf.buf, &[region]);
                if opt_layout {
                    let to_rest = crate::optlayout::from_transfer_src(img);
                    self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                }
            });
            if r.is_ok() {
                let data = unsafe { std::slice::from_raw_parts(buf.ptr, bytes as usize) };
                let texels = (bytes / u64::from(bpp)) as usize;
                let step = (texels / 20000).max(1);
                let (mut nz, mut n, mut maxf, mut bad) = (0usize, 0usize, 0f32, 0usize);
                let half = matches!(fmt, vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT);
                let single = matches!(fmt, vk::Format::R32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32B32A32_SFLOAT);
                let (mut minf, mut maxs) = (f32::INFINITY, f32::NEG_INFINITY);
                for t in (0..texels).step_by(step) {
                    let px = &data[t * bpp as usize..(t + 1) * bpp as usize];
                    n += 1;
                    if px.iter().any(|&b| b != 0) {
                        nz += 1;
                    }
                    if single {
                        for c in px.as_chunks::<4>().0.iter() {
                            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if v.is_finite() { minf = minf.min(v); maxs = maxs.max(v); } else { bad += 1; }
                        }
                    }
                    if half {
                        for c in px.as_chunks::<2>().0.iter() {
                            let v = half_to_f32(u16::from_le_bytes([c[0], c[1]]));
                            if v.is_finite() { maxf = maxf.max(v.abs()); } else { bad += 1; }
                        }
                    }
                }
                let flags = i.desc.flags & 7;
                out.push(format!("{id:#x} {w}x{h} {fmt:?} flags {flags} non-zero {:.1}%{}", 100.0 * nz as f64 / n.max(1) as f64, if half { format!(" max {maxf:.3} nan/inf {bad}") } else if single { format!(" min {minf} max {maxs} nan/inf {bad}") } else { String::new() }));
            }
            self.d.free_buf(buf);
        }
        out.sort();
        out
    }

    pub fn image_info(&self, id: u64) -> Option<(u32, u32, vk::Format)> {
        self.res.images.get(&id).map(|i| (i.desc.width as u32, i.desc.height, i.fmt))
    }

    /// Live standalone: the timeline semaphore the submits signal.
    pub fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    /// Live standalone: the timeline semaphore title `kind == 2` compute submits signal (`#264`).
    pub fn compute_timeline(&self) -> vk::Semaphore {
        self.compute_timeline
    }

    /// Live: boxon-gpu-vk's decisions for pipeline `id` (`Call::PipelineBuilder`).
    pub fn set_builder(&mut self, id: u64, builder: bool) {
        if builder {
            self.pipes.builders.insert(id);
        } else {
            self.pipes.builders.remove(&id);
        }
    }

    /// Diagnostics: zeroes `[addr, addr + len)` of title memory on the GPU, ahead of everything
    /// recorded after (`VKB_WATCH_ZERO`, at the start of a traced frame).
    pub fn zero_range(&mut self, addr: u64, len: u64) {
        let Some(loc) = self.tm.as_ref().and_then(|t| t.locate(addr)) else { return };
        let n = len.min(loc.remaining) & !3;
        let _ = self.d.one_shot(|cb| unsafe { self.vk.cmd_fill_buffer(cb, loc.buffer, loc.offset, n, 0) });
    }

    /// After a lost device: frees what recording holds (ended and in-flight command buffers,
    /// setup work and its buffers); nothing runs on this device any more.
    pub fn release_after_loss(&mut self) {
        self.res.img_pool.shutdown_precreator(&self.d.dev);
        // An open clamp prologue is in `ended` already.
        self.sync.clamp_pro = None;
        self.sync.pro_root_uavs.clear();
        let (dev, pool) = (&self.d.dev, self.d.pool);
        self.vk.ledger.free_lost(dev, pool, &std::mem::take(&mut self.sync.ended));
        if let Some(cb) = self.sync.cb.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        self.vk.store.clear();
        self.vk.pending.borrow_mut().clear();
        if let Some(cb) = self.sync.setup.take() {
            self.vk.ledger.free_lost(dev, pool, &[cb]);
        }
        for (_, cbs) in std::mem::take(&mut self.sync.inflight) {
            self.vk.ledger.free_lost(dev, pool, &cbs);
        }
        for b in std::mem::take(&mut self.sync.setup_temps) {
            self.d.free_buf(b);
        }
        for (_, bufs) in std::mem::take(&mut self.sync.inflight_temps) {
            for b in bufs {
                self.d.free_buf(b);
            }
        }
    }

    /// Live: the last serial the GPU has completed (the timeline's value).
    pub fn completed_serial(&self) -> u64 {
        unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0)
    }

    /// Live: forget per-list bookkeeping that would grow without end.
    pub fn trim(&mut self) {
        self.status.clear();
        self.touched.clear();
    }

    /// Live: whether `id` is a texture filled from title memory that only slots keep alive (not a
    /// render target, depth or UAV texture, nothing the GPU wrote, not bound in place).
    pub(crate) fn evictable(&self, id: u64) -> bool {
        self.live && self.tex_filled(id) && self.res.images.get(&id).is_some_and(|i| i.desc.flags & 7 == 0)
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        if let Some(mut w) = self.pipes.workers.take() {
            w.join();
        }
        if let Some(path) = self.pipes.pcache_path.as_ref().filter(|_| self.pipes.pcache_off.is_none()) {
            let _ = pipejob::save_cache(&self.d.dev, self.pipes.pcache, path);
        }
        // The helper writes the descriptor buffers freed below.
        self.aside_join();
        unsafe {
            let _ = self.d.dev.device_wait_idle();
            // #312: the ReBAR shadow slabs are ours; free them before the device goes.
            if let Some(sh) = &self.srvshadow {
                sh.shutdown(&self.d);
            }
            self.vk.shutdown();
            if let Some(mut dgc) = self.dgc.take() {
                dgc.destroy(&self.d);
            }
            for (_, p) in self.pipes.built.drain() {
                self.d.dev.destroy_pipeline(p.pipeline, None);
            }
            if let Some(g) = &self.pipes.gpl {
                g.destroy(&self.d.dev);
            }
            for (_, (layout, set2_layout, samplers)) in self.pipes.layouts.drain() {
                self.d.dev.destroy_pipeline_layout(layout, None);
                self.d.dev.destroy_descriptor_set_layout(set2_layout, None);
                for s in samplers {
                    self.d.dev.destroy_sampler(s, None);
                }
            }
            for v in self.desc.buffer_views.drain(..) {
                self.d.dev.destroy_buffer_view(v, None);
            }
            self.res.attach_of.clear();
            for (_, v) in self.res.attach_cache.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, views, img) in self.res.retired.drain(..) {
                for v in views {
                    self.d.dev.destroy_image_view(v, None);
                }
                if let Some(i) = img {
                    self.res.pins.unpin_linear_image(i.image);
                    self.d.dev.destroy_image(i.image, None);
                    self.d.dev.free_memory(i.mem, None);
                }
            }
            self.res.views_of.clear();
            for (_, v) in self.res.views.drain() {
                self.d.dev.destroy_image_view(v, None);
            }
            for (_, i) in self.res.images.drain() {
                self.res.pins.unpin_linear_image(i.image);
                self.d.dev.destroy_image(i.image, None);
                self.d.dev.free_memory(i.mem, None);
            }
            for (_, (i, _)) in self.res.nulls.drain() {
                self.d.dev.destroy_image(i.image, None);
                self.d.dev.free_memory(i.mem, None);
            }
            for b in [self.desc.strides.take(), self.desc.zero_buf.take(), self.res.fill_zeros.take(), self.desc.twin_buf.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.res.img_pool.shutdown_precreator(&self.d.dev);
            for (image, piece) in self.res.img_pool.drain_all() {
                self.d.dev.destroy_image(image, None);
                self.res.arena.free(piece);
            }
            self.res.arena_of.clear();
            self.res.arena.destroy(&self.d.dev);
            for (b, _) in [self.res.fill_ring.take(), self.res.run_ring.take(), self.res.upload_ring.take()].into_iter().flatten() {
                self.d.free_buf(b);
            }
            self.tm = None;
            self.wait_gpu();
            if let Some(accel_fn) = &self.accel_fn {
                self.rtas.destroy_all(&self.d.dev, accel_fn);
            }
            for b in std::mem::take(&mut self.sync.setup_temps) {
                self.d.free_buf(b);
            }
            self.d.free_buf(std::mem::replace(&mut self.desc.dbuf0, Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: 0, addr: 0 }));
            if let Some(m) = &self.d.keep {
                m.set_reader_timeline(vk::Semaphore::null());
                m.set_async_reader_timeline(vk::Semaphore::null());
                m.set_compute_reader_timeline(vk::Semaphore::null());
            }
            self.d.dev.destroy_semaphore(self.timeline, None);
            self.d.dev.destroy_semaphore(self.compute_timeline, None);
            self.d.dev.destroy_pipeline(self.pipes.clamp.0, None);
            self.d.dev.destroy_pipeline_layout(self.pipes.clamp.1, None);
            for p in [self.res.runs.rows_pipe, self.res.runs.rows_multi_pipe] {
                if p != vk::Pipeline::null() {
                    self.d.dev.destroy_pipeline(p, None);
                }
            }
            if let Some(b) = self.pipes.clamp_rep.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.pipes.flat_past.take() {
                self.d.free_buf(b);
            }
            if let Some(b) = self.pipes.flat_bda.take() {
                self.d.free_buf(b);
            }
            if let Some(buf) = self.pipes.flat_bda_null.take() {
                self.d.dev.destroy_buffer(buf, None);
            }
            if let Some(b) = self.pipes.scratch.take() {
                self.d.free_buf(b);
            }
            self.d.dev.destroy_pipeline_layout(self.desc.pipe_layout, None);
            for l in self.desc.set_layouts {
                self.d.dev.destroy_descriptor_set_layout(l, None);
            }
            for s in self.desc.heap_samplers.drain(..) {
                self.d.dev.destroy_sampler(s, None);
            }
            for s in &self.desc.samplers {
                self.d.dev.destroy_sampler(*s, None);
            }
        }
    }
}

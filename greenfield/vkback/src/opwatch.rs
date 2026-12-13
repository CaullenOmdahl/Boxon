//! Per-op synchronization/fault debugging (`VKB_SYNC_OPS`, `VKB_WATCH*`, `VKB_GPUCMP`) and memory range copy.

use crate::rtcheck;
use crate::watch;
use ash::vk;

impl crate::VulkanBackend {
    /// Debug: with VKB_SYNC_OPS every dispatch/draw is submitted and waited for alone, so a GPU fault names its op.
    pub(crate) fn sync_op(&mut self, what: impl FnOnce() -> String) {
        self.exact_write_back();
        if self.lost || self.sync.batch {
            return;
        }
        let Some(cb) = self.sync.cb else { return };
        let label = what();
        let t0 = crate::tick::Tick::now();
        let tq = t0;
        self.mark(cb, "end");
        self.ts(cb);
        unsafe {
            self.d.dev.end_command_buffer(cb).unwrap();
            let cbs = [cb];
            let r = self.d.submit(&cbs, None, vk::Fence::null()).and_then(|_| self.d.dev.queue_wait_idle(self.d.queue));
            match r {
                Ok(()) => {
                    // An empty submit: does the queue still answer?
                    let probe = self.d.dev.queue_submit(self.d.queue, &[], vk::Fence::null()).and_then(|_| self.d.dev.queue_wait_idle(self.d.queue));
                    if let Err(e) = probe {
                        eprintln!("[op LATE FAULT] {label}: {e}");
                        eprintln!("[culprit] pipeline {:#x}", self.pipes.prev_pipe);
                        self.lost = true;
                        self.sync.cb = None;
                        return;
                    }
                    eprintln!("[op ok] {label} ({:.1} ms)", t0.elapsed().as_secs_f64() * 1e3);
                    // VKB_WATCH (per-op mode): which op changes these bytes; VKB_RTCHECK: or a structure's header.
                    watch::after_op(&label, self.rec.cur_pipeline);
                    self.rt_after_op(&label);
                    self.probe_after_op(&label);
                    // VKB_WATCHMEM=<addr hex>[,...]: the op after which 16 bytes there change.
                    // Owner, reason and removal as `VKB_WATCH` (watch.rs).
                    if let Ok(list) = crate::envc!("VKB_WATCHMEM") {
                        for a in list.split(',') {
                            let Ok(a) = u64::from_str_radix(a.trim_start_matches("0x"), 16) else { continue };
                            if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 16)) {
                                continue;
                            }
                            let w: Vec<u32> = (0..4).map(|i| std::ptr::read_volatile((a as *const u32).add(i))).collect();
                            if self.mem_watch.get(&a) != Some(&w) {
                                eprintln!("[mem change] {a:#x}: {:x?} -> {w:x?} after {label}", self.mem_watch.get(&a));
                                self.mem_watch.insert(a, w);
                            }
                        }
                    }
                    self.d.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
                    self.d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                    self.sync.bound.0 = vk::CommandBuffer::null();
                    self.ts(cb);
                    self.sync.cb_gen += 1;
                    self.mark(cb, "other (list start, non-op commands)");
                    self.pf("wait: per-op submit+idle (VKB_SYNC_OPS)", tq);
                }
                Err(e) => {
                    eprintln!("[op FAILED] {label}: {e} after {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                    eprintln!("[culprit] pipeline {:#x}", self.pipes.prev_pipe);
                    self.lost = true;
                    self.sync.cb = None;
                }
            }
        }
    }

    /// Copies title memory to title memory (split at the umem mappings' ends).
    pub(crate) fn copy_memory_range(&mut self, cb: vk::CommandBuffer, mut dst: u64, mut src: u64, mut len: u64) {
        let (dst0, src0, len0) = (dst, src, len);
        self.res.pins.pin_transient(dst0, len0);
        self.res.pins.pin_transient(src0, len0);
        rtcheck::copy(dst, src, len);
        crate::maporder::check(src, len);
        crate::maporder::check(dst, len);
        let cb = self.pre_op(cb, "op: copy");
        while len > 0 {
            let (Some(d), Some(s)) = (self.tm.as_ref().and_then(|t| t.locate(dst)), self.tm.as_ref().and_then(|t| t.locate(src))) else {
                self.fail("memory copy over memory that is not committed", || format!("{dst:#x} <- {src:#x}"));
                return;
            };
            let n = len.min(d.remaining).min(s.remaining);
            unsafe { self.vk.cmd_copy_buffer(cb, s.buffer, d.buffer, &[vk::BufferCopy { src_offset: s.offset, dst_offset: d.offset, size: n }]) };
            // INVARIANT (#312): refresh an overlapping mirror from the same source bytes in this
            // command buffer; `sync.dirty` below inserts the transfer->shader barrier.
            if let Some(sh) = &self.srvshadow {
                for o in sh.gpu_copy(dst, n) {
                    unsafe { self.vk.cmd_copy_buffer(cb, s.buffer, o.buf, &[vk::BufferCopy { src_offset: s.offset + o.sub_off, dst_offset: o.shadow_off, size: o.len }]) };
                }
            }
            dst += n;
            src += n;
            len -= n;
        }
        self.sync.dirty = true;
        self.sync_op(|| format!("memory copy {dst0:#x} <- {src0:#x} len {len0:#x}"));
    }

    /// Whether an op of pipeline `id` dumps its bindings ([`Self::watch_dump`]): `VKB_WATCH_PIPELINE`,
    /// or `VKB_WATCH_SHADER=<hash prefix>[,...]` matching one of its shaders, in per-op mode only
    /// (the live trace frame). Owner, reason and removal as `VKB_WATCH` (watch.rs).
    pub(crate) fn watched(&self, id: u64) -> bool {
        if self.watch == Some(id) {
            return true;
        }
        let Ok(list) = crate::envc!("VKB_WATCH_SHADER") else { return false };
        if self.sync.batch {
            return false;
        }
        let desc = self.pipeline_desc(id);
        list.split(',').any(|h| !h.is_empty() && desc.contains(h))
    }

    pub(crate) fn watch_dump(&mut self, id: u64, words: &[u32]) {
        eprintln!("[watch] pipeline {id:#x} push words {words:x?}");
        let origin = self.rec.bound_heaps.iter().filter_map(|i| self.desc.heaps.get(i)).find(|x| x.kind == 0).map_or(0, |x| x.view_origin());
        for (k, t) in self.rec.iter_root_tables() {
            let base = (t.wrapping_sub(origin) / 32) as u32;
            eprintln!("[watch] table {k:?} handle {t:#x} slot {base}");
            for j in 0..10u32 {
                let i = base + j;
                let sd = self.desc.strides.as_ref().map(|b| unsafe { std::ptr::read_volatile((b.ptr as *const u32).add(i as usize)) }).unwrap_or(0);
                eprintln!("[watch]   slot {i}: stride {sd:#x} view {}", self.desc.slot_dbg.get(&i).cloned().unwrap_or_else(|| "(none)".into()));
                // The first dwords at the view's start, for buffer views (in-memory start
                // address: Placed desc[10] low | desc[11] << 32 as vkback reads it; Constant's
                // address): compared against the D3D12 path's listing.
                // All of a view up to 1 KiB (the culling's 288/456-byte constants), as words and floats.
                if let Some(a) = self.desc.slot_dbg.get(&i).and_then(|d| watch_view_address(d)) {
                    let n = self.desc.slot_dbg.get(&i).and_then(|d| watch_view_len(d)).unwrap_or(32).clamp(32, 1024) as usize;
                    let mut b = vec![0u8; n.next_multiple_of(4)];
                    if crate::live::peek_small(a, &mut b) {
                        let w: Vec<u32> = b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                        eprintln!("[watch]     at {a:#x}: {w:x?}");
                        if n > 32 {
                            let f: Vec<String> = w.iter().map(|x| format!("{:.5}", f32::from_bits(*x))).collect();
                            eprintln!("[watch]     as floats: {}", f.join(" "));
                        }
                    } else {
                        eprintln!("[watch]     at {a:#x}: unreadable");
                    }
                }
            }
        }
        eprintln!("[watch] consts {:?}", self.rec.iter_root_consts());
        // Root constants a shader may use as heap indices (bindless): the slot each names,
        // read as an index and as a byte offset (the D3D12 listing shows both readings).
        for w in words.iter().copied().filter(|&w| w != 0 && w < (1 << 26)) {
            for i in [w, w / 32] {
                if let Some(v) = self.desc.slot_dbg.get(&i) {
                    eprintln!("[watch] word {w:#x} -> slot {i}: {v}");
                    // A table named by a byte offset: its next entries too.
                    if i == w / 32 && i != w {
                        for k in i + 1..i + 6 {
                            if let Some(v) = self.desc.slot_dbg.get(&k) {
                                eprintln!("[watch]   then slot {k}: {v}");
                            }
                        }
                    }
                }
            }
        }
        eprintln!("[watch] root views {:x?}; zero_buf {:x?}", self.rec.iter_root_views(), self.desc.zero_buf.as_ref().map(|z| z.addr));
        let (mut zero, mut nonzero, mut shown) = (0, 0, 0);
        let mut keys: Vec<_> = self.desc.slot_dbg.keys().copied().collect();
        keys.sort();
        for k in keys {
            let d = &self.desc.slot_dbg[&k];
            let Some(rest) = d.strip_prefix("Constant { address: ") else { continue };
            let Some((a, sz)) = rest.split_once(", size: ") else { continue };
            let (Ok(a), Ok(sz)) = (a.parse::<u64>(), sz.trim_end_matches(" }").parse::<u64>()) else { continue };
            if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 64)) || a == 0 {
                continue;
            }
            let w: Vec<u32> = (0..16).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) }).collect();
            if w.iter().all(|x| *x == 0) { zero += 1 } else { nonzero += 1 }
            if shown < 6 && sz >= 128 {
                shown += 1;
                eprintln!("[watch] cbv slot {k} addr {a:#x} size {sz}: {:x?}", &w[..8]);
            }
        }
        eprintln!("[watch] cbv views seen: {zero} all-zero, {nonzero} non-zero (first 64 bytes)");
        self.gpu_compare();
        self.watch_save(words);
    }

    /// `VKB_GPUCMP=<slot>:<offset hex>:<len hex>[,...]` (with `VKB_WATCH_SHADER`, per-op mode): the bytes of
    /// slot `<slot>`'s buffer view at `<offset>` as the GPU reads them (a copy through the same
    /// buffer and offset the view is bound with, `locate_span`) against the CPU's view of the same
    /// title memory. In-place memory: they must match; a mismatch means the view is bound over the wrong
    /// pages. Owner: greenfield/geometry; reason: culling inputs (geometry.md, heap 17); removal: once
    /// the world's buildings draw and the question is answered.
    fn gpu_compare(&mut self) {
        let Ok(list) = crate::envc!("VKB_GPUCMP") else { return };
        for spec in list.split(',') {
            let p: Vec<&str> = spec.split(':').collect();
            let (Some(slot), Some(off), Some(len)) = (
                p.first().and_then(|s| s.parse::<u32>().ok()),
                p.get(1).and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()),
                p.get(2).and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok()),
            ) else {
                continue;
            };
            let Some(d) = self.desc.slot_dbg.get(&slot).cloned() else {
                eprintln!("[gpucmp] slot {slot}: no view");
                continue;
            };
            // The decoded buffer view's start (`write_buffer_view` appends it), else the description's own.
            let decoded = d.split("=> buffer 0x").nth(1).and_then(|r| u64::from_str_radix(r.split('+').next()?, 16).ok());
            let Some(base) = decoded.or_else(|| watch_view_address(&d)) else {
                eprintln!("[gpucmp] slot {slot}: no buffer address in {d}");
                continue;
            };
            let a = base + off;
            let Some(loc) = self.tm.as_ref().and_then(|t| t.locate_span(a, len)) else {
                eprintln!("[gpucmp] slot {slot} {a:#x}: not located");
                continue;
            };
            let n = len.min(loc.remaining) & !3;
            let committed = self.tm.as_ref().is_some_and(|t| t.is_committed(a, n));
            let Ok(hb) = self.d.buffer(n, vk::BufferUsageFlags::TRANSFER_DST, true) else { continue };
            let r = self.d.one_shot(|cb| unsafe { self.vk.cmd_copy_buffer(cb, loc.buffer, hb.buf, &[vk::BufferCopy { src_offset: loc.offset, dst_offset: 0, size: n }]) });
            let gpu = unsafe { std::slice::from_raw_parts(hb.ptr as *const u32, (n / 4) as usize) }.to_vec();
            self.d.free_buf(hb);
            let cpu: Vec<u32> = if committed { (0..n / 4).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i as usize)) }).collect() } else { vec![] };
            let diff: Vec<usize> = (0..gpu.len()).filter(|&i| cpu.get(i) != Some(&gpu[i])).collect();
            let nz = gpu.iter().filter(|w| **w != 0).count();
            eprintln!("[gpucmp] slot {slot} view {base:#x} +{off:#x} = {a:#x} len {n:#x} (asked {len:#x}, located remaining {:#x}, cpu committed {committed}, copy {r:?}): {} of {} words differ, {nz} non-zero on the GPU", loc.remaining, diff.len(), gpu.len());
            for &i in diff.iter().take(6) {
                eprintln!("[gpucmp]   word {i:#x}: cpu {:x?} gpu {:#x}", cpu.get(i), gpu[i]);
            }
            for row in gpu.chunks(12).take(8) {
                let f: Vec<String> = row.iter().map(|x| format!("{:.4}", f32::from_bits(*x))).collect();
                eprintln!("[gpucmp]   {row:x?} = {}", f.join(" "));
            }
        }
    }
}

/// The bytes of a `watch_view_address` view: a constant view's size, a placed buffer's size (resource word 4).
fn watch_view_len(d: &str) -> Option<u64> {
    if let Some(rest) = d.strip_prefix("Constant { address: ") {
        return rest.split("size: ").nth(1)?.trim_end_matches(['}', ' ']).parse().ok();
    }
    let res = d.split("resource: [").nth(1)?;
    res.split(", ").nth(4)?.parse().ok()
}

/// The title address a slot view's debug text names, for [`crate::VulkanBackend::watch_dump`]: a
/// Constant's `address`, a Placed buffer view's desc words 10/11 (dimension 1 only).
fn watch_view_address(d: &str) -> Option<u64> {
    if let Some(rest) = d.strip_prefix("Constant { address: ") {
        return rest.split(',').next()?.trim().parse().ok();
    }
    let rest = d.strip_prefix("Placed { unordered: ")?;
    let desc = rest.split("desc: [").nth(1)?;
    let w: Vec<u64> = desc.trim_end_matches([']', '}', ' ']).split(", ").filter_map(|x| x.parse().ok()).collect();
    let res = rest.split("resource: [").nth(1)?;
    let dim: u64 = res.split(", ").next()?.parse().ok()?;
    (dim == 1 && w.len() > 11).then(|| w[10] | w[11] << 32 & 0xff_0000_0000)
}

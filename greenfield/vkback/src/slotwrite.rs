//! Writing one descriptor slot (`Backend::write_view`): what the slot shows (its image, twin,
//! copy of an unaligned view, stride table entries) and its descriptors, made on the renderer or
//! as jobs (`descjob`). Shared read-only view/slot helpers live in [`crate::slotplan`].

use crate::*;

/// Resources destroyed lately, by id: when and in which frame (`destroyed`). A view of an id the
/// backend does not know says whether that id was destroyed before (a stale descriptor) or never
/// seen (its creation not decoded yet), in the rule-32 line (memtimeline 2026-11-29: one hit each
/// of "buffer view of an unknown buffer" and "view of a resource without an image" per gate run).
/// Renderer thread only; cleared when full.
static GONE: std::sync::Mutex<Option<std::collections::HashMap<u64, (std::time::Instant, u64)>>> = std::sync::Mutex::new(None);
const GONE_MAX: usize = 1 << 16;

/// `destroy_object` let go of `id` in frame `frame`.
pub(crate) fn destroyed(id: u64, frame: u64) {
    let mut g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= GONE_MAX {
        m.clear();
    }
    m.insert(id, (std::time::Instant::now(), frame));
}

/// What is known of an id the backend does not hold, for a rule-32 line.
pub(crate) fn gone_text(id: u64, frame: u64) -> String {
    let g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref().and_then(|m| m.get(&id)) {
        Some((t, f)) => format!("(destroyed {:.1} ms ago, frame {f}, now {frame})", t.elapsed().as_secs_f64() * 1e3),
        None => format!("(not destroyed lately: creation not seen yet, frame {frame})"),
    }
}

/// Whether `destroy_object` already released `id` (`GONE`). A descriptor still naming `id` in
/// the title's 1M-slot heap is a stale leftover of a released resource, not a missing creation.
pub(crate) fn was_destroyed(id: u64) -> bool {
    let g = GONE.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|m| m.contains_key(&id))
}

/// How a slot write ended (`write_slot`). Every exit names one, so none leaves live's slot cache
/// holding the words for a view the slot does not show without a reason (AGENTS.md rule 24): the
/// cache skips every later read of the same words, so a slot nulled on a failure and left cached
/// was never written again (audit A2: twelve such exits after the `hold_new` fix 2d4f44a9).
/// `tests::every_exit_of_write_slot_is_named` walks the exits in this file's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exit {
    /// The slot shows what its words name (a buffer view: made or nulled by `write_buffer` from
    /// the words' address).
    Written,
    /// Null or untouched, and these words can give nothing else: the reason. The words stay
    /// cached; only other words change the slot.
    Final(&'static str),
    /// Null for a cause that can pass (a resource or image that is not there yet, a creation
    /// that failed): written again from title memory after 1, 2, 4 ... 64 presents (`backoff`,
    /// `take_retry_slots`), uncached then so that the retry really writes. Until it is due the
    /// words stay cached: uncached at once, every read of the slot (each draw's table) would be
    /// a failed write again (tex-r25: 3 million refusals).
    Retry,
    /// Not written; the words leave the cache now, so the next read of the slot writes.
    Uncached,
    /// Null, and another mechanism named here uncaches and writes it again.
    Own(&'static str),
}

/// What an exit asks for (`VulkanBackend::slot_exit`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum After {
    /// The words stay cached; a retry owed from an earlier failure is over.
    Keep,
    /// A retry is scheduled (and uncaches when due).
    Retry,
    /// The words leave the cache now.
    Uncache,
    /// Left to the mechanism the exit names.
    Other,
}

impl Exit {
    pub(crate) fn after(self) -> After {
        match self {
            Exit::Written | Exit::Final(_) => After::Keep,
            Exit::Retry => After::Retry,
            Exit::Uncached => After::Uncache,
            Exit::Own(_) => After::Other,
        }
    }
}

impl crate::Heap {
    /// Virtual heap start shifted by `self.base * 32` so `table_handle.wrapping_sub(origin)`
    /// yields the byte offset into `dbuf0`'s partitioned slot space (`(base + local_slot) * 32`).
    #[inline(always)]
    pub(crate) fn view_origin(&self) -> u64 {
        self.start.wrapping_sub(u64::from(self.base) << 5)
    }
}

impl VulkanBackend {
    /// Total addressable view-heap slot capacity below `mem_base` (`flatviews` + null clamp slot).
    #[inline(always)]
    pub(crate) fn slot_cap(&self) -> u32 {
        self.desc.mem_base
    }

    pub(crate) fn register_descriptor_heap(
        &mut self,
        id: u64,
        kind: u32,
        count: u32,
        start: Option<u64>,
        flags: u32,
        addresses: &[u64],
    ) {
        // Only shader-visible heaps own slots of the descriptor buffers (all of them share its
        // index space). A CPU-only heap's slots, written there, landed on the bound heap's slots
        // of the same index: heapsync/hs3-hs4, once every heap was made at its creation (dozens
        // of the title's staging heaps), culled the world's near geometry.
        if flags & 1 == 0 {
            return;
        }
        // Placed in title memory (`start`, only when boxon-gpu-vk's test says so:
        // `objects::placed_heap_start`), else boxon-gpu-vk's own memory, whose address it notes.
        let Some(s) = start.or(addresses.first().copied()) else {
            return;
        };
        let bytes = |k: u32, n: u32| u64::from(n) * if k == 0 { 32 } else { 16 };
        let end = s + bytes(kind, count);
        if let Some(o) = self.desc.heaps.values().find(|h| h.start < end && s < h.start + bytes(h.kind, h.count)) {
            let ex = format!("new kind {kind} {s:#x}+{:#x}, live kind {} {:#x}+{:#x}", end - s, o.kind, o.start, bytes(o.kind, o.count));
            self.note("shader-visible descriptor heap made over a live one", || ex);
        }
        let base = if kind == 0 {
            self.desc.view_addr.clear_range(s, end);
            self.desc.unmapped_view_heaps.push((s, end));
            let cap = self.slot_cap();
            let (b, overflow) = crate::slotcache::alloc_view_heap_base(
                self.desc.heaps.values().filter(|h| h.kind == 0).map(|h| (h.base, h.count)),
                count,
                start.is_some(),
                self.cfg.heap_slots,
                cap,
            );
            if overflow {
                self.note("shader-visible view heap exceeds slot partition capacity", || {
                    format!("start {s:#x} count {count} base {b} cap {cap}")
                });
            }
            b
        } else {
            0
        };
        self.desc.heaps.insert(id, crate::Heap { kind, start: s, count, base });
        if kind == 0 {
            self.rebuild_view_heaps();
        }
    }

    pub(crate) fn unregister_descriptor_heap(&mut self, id: u64) {
        // A shader-visible heap the title released no longer resolves slot addresses: a heap made
        // later over the same memory with another start or slot base must not find stale state.
        if let Some(h) = self.desc.heaps.remove(&id) {
            if h.kind == 0 {
                let end = h.start + u64::from(h.count) * 32;
                self.desc.view_addr.clear_range(h.start, end);
                self.desc.unmapped_view_heaps.push((h.start, end));
                self.rebuild_view_heaps();
            }
            self.note("shader-visible descriptor heap released (its slots resolve no more)", || {
                format!("kind {} start {:#x} count {} base {}", h.kind, h.start, h.count, h.base)
            });
        }
    }

    /// Looks up the descriptor heap slot index for `addr`, caching the most recent heap span.
    #[inline(always)]
    pub(crate) fn slot_index(&self, addr: u64) -> Option<u32> {
        let (s, e, base) = self.hot_counts.view_heap_cached();
        if addr >= s && addr < e {
            return Some(base + (((addr - s) >> 5) as u32));
        }
        let &(s, e, base) = self.desc.view_heaps.iter().find(|&&(s, e, _)| addr >= s && addr < e)?;
        self.hot_counts.set_view_heap((s, e, base));
        Some(base + (((addr - s) >> 5) as u32))
    }

    pub(crate) fn rebuild_view_heaps(&mut self) {
        self.desc.view_heaps = self
            .desc
            .heaps
            .values()
            .filter(|h| h.kind == 0)
            .map(|h| (h.start, h.start + u64::from(h.count) * 32, h.base))
            .collect();
        self.hot_counts.clear_view_heap();
        self.desc.view_addr.set_fast_heaps(&self.desc.view_heaps);
    }

    /// Shared hook dispatch when a live in-list op actually reads slot `index` (`!index_slots`).
    #[inline(always)]
    pub(crate) fn slot_read_hooks(&mut self, addr: u64, index: u32) {
        if self.desc.index_slots {
            return;
        }
        if self.sync.precise && !self.sync.direct {
            self.sync.cur_reads.insert(addr);
        }
        if !self.desc.read_hooks.contains(index) {
            return;
        }
        if !self.desc.twins.is_empty() {
            self.twin_read(index);
        }
        if !self.desc.exact.is_empty() {
            self.desc.exact.read(index);
        }
        self.texback_read(index);
    }

    /// Index-direct `slot_read_at` when caller already resolved the flat view-heap slot index.
    #[inline(always)]
    pub fn slot_read_at_index(&mut self, addr: u64, index: u32) {
        self.slot_read_hooks(addr, index);
    }

    pub(crate) fn flush_hot_notes(&mut self) {
        let extra = self.hot_counts.take_not_a_view_extra();
        if extra > 0
            && let Some(e) = self.issues.get_mut("slot is not a view") {
                e.n += extra;
            }
        let zextra = self.hot_counts.take_addr_zero_extra();
        if zextra > 0
            && let Some(e) = self.issues.get_mut("buffer view of address 0 (null)") {
                e.n += zextra;
            }
    }

    /// A slot read whose words are unchanged (live's cache hit): only precise sync's read set.
    #[inline(always)]
    pub fn slot_read_at(&mut self, addr: u64) {
        if self.desc.index_slots {
            return;
        }
        if self.sync.precise && !self.sync.direct {
            self.sync.cur_reads.insert(addr);
        }
        if self.desc.twins.is_empty() && self.desc.exact.is_empty() && self.texback.slots_empty() {
            return;
        }
        let Some(index) = self.slot_index(addr) else { return };
        // Most slots read show neither a twin nor an unaligned copy: one bit, not two lookups.
        if !self.desc.read_hooks.contains(index) {
            return;
        }
        if !self.desc.twins.is_empty() {
            self.twin_read(index);
        }
        if !self.desc.exact.is_empty() {
            self.desc.exact.read(index);
        }
        self.texback_read(index);
    }

    /// `Backend::write_view`: slot `v.addr` shows the view its words resolved to.
    pub(crate) fn write_slot(&mut self, v: &SlotView) {
        if self.sync.precise && !self.sync.direct {
            if self.sync.epoch_reads.contains(&v.addr) {
                self.sync.conflict = true;
            }
            if !self.desc.index_slots {
                self.sync.cur_reads.insert(v.addr);
            }
        }
        let mut body = || -> Exit {
        let Resolved::View(view) = &v.resolved else {
            self.desc.view_addr.remove(v.addr);
            let what = if matches!(v.resolved, Resolved::NotAView(_)) {
                "slot is not a view"
            } else {
                "slot view record is stale or corrupt (null)"
            };
            self.note(what, || format!("{:#x} {:x?}", v.addr, v.words));
            // As D3D12: a slot that names no view (any more) reads as null, not as the view it
            // held before (#202: null BeyondTable/BadShape corrupt records too, not just NotAView/Stale).
            if matches!(v.resolved, Resolved::NotAView(_) | Resolved::Stale | Resolved::BeyondTable | Resolved::BadShape)
                && let Some(index) = self.slot_index(v.addr) {
                    // What a view write resets first (below), so the slot is null in every part:
                    // as boxon-gpu-vk's `HostHeap::make_at` with no view kept (`null_for`, then
                    // `twin_made(index, false)`, `keep(index, None)`). Until 2026-11-27 this path
                    // left the slot's twin and stride entries, so a nulled slot that had shown a
                    // depth texture's twin still marked the twin written at every read.
                    self.slot_reset(index);
                    if self.rtas.clear_structure_view(index) {
                        self.write_as_slot(index, 0);
                    }
                    self.write_null_slot(index);
                }
            return Exit::Final("the words resolve to no view; live caches only resolved words (live/slots.rs), so the next read resolves them again");
        };
        // Classify once via shared `slotplan::classify_owned_view` (#185).
        let plan = crate::slotplan::classify_owned_view(view);
        if let crate::slotplan::ResolvedPlan::Sampler { words: w } = plan {
            self.desc.view_addr.remove(v.addr);
            let Some(h) = self.desc.heaps.values().find(|h| h.kind == 1 && v.addr >= h.start && v.addr < h.start + u64::from(h.count) * 16) else {
                self.fail("sampler slot outside the sampler heap", || format!("{:#x}", v.addr));
                return Exit::Uncached;
            };
            let idx = ((v.addr - h.start) / 16) as u32;
            if idx >= 2048 {
                self.fail("sampler slot past the 2048 of the backend's sampler heap (not written)", || format!("{:#x} slot {idx}", v.addr));
                return Exit::Uncached;
            }
            let epoch = crate::config_overlay::sampler_epoch();
            if self.desc.sampler_epoch != epoch {
                self.desc.sampler_cache.clear();
                self.desc.sampler_epoch = epoch;
            }
            let q = viewdesc::sampler(&w);
            let made = match self.desc.sampler_cache.get(&w) {
                Some(&(_, blob)) => Ok(blob),
                None => {
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_sampler(Some(&q), false);
                    self.pf("be:  of which vkCreateSampler (write_view)", t1);
                    made.map(|s| {
                        let blob = self.sampler_blob(s);
                        self.desc.sampler_cache.insert(w, (s, blob));
                        self.desc.heap_samplers.push(s);
                        blob
                    })
                }
            };
            match made {
                Ok(blob) => {
                    let buf = self.desc.dbuf1.buf;
                    let off = u64::from(idx) * self.desc.sampler_size;
                    self.queue_write(buf, off, &blob);
                    return Exit::Written;
                }
                Err(e) => {
                    self.note("sampler creation failed", || e);
                    return Exit::Retry;
                }
            }
        }
        let Some(index) = self.slot_index(v.addr) else {
            self.fail("view slot outside the CBV/SRV/UAV heap", || format!("{:#x}", v.addr));
            // Not written: the live side must not take these words for written (`slot_cache`).
            return Exit::Uncached;
        };
        let is_tex_srv = matches!(
            plan,
            crate::slotplan::ResolvedPlan::ResourceTex { srv: true, .. }
                | crate::slotplan::ResolvedPlan::PlacedTex { srv: true, .. }
        );
        let is_tex = matches!(
            plan,
            crate::slotplan::ResolvedPlan::ResourceTex { .. }
                | crate::slotplan::ResolvedPlan::PlacedTex { .. }
        );
        let is_srv_struct = matches!(
            plan,
            crate::slotplan::ResolvedPlan::ResourceStruct { srv: true, .. }
                | crate::slotplan::ResolvedPlan::PlacedStruct { srv: true, .. }
        );
        let prev_srv = self.pin_prev_srv(index, is_tex_srv);
        self.desc.view_addr.remove(v.addr);
        let prev_img_binding = self.desc.image_slots.contains(index).then(|| self.desc.uav_image_slots.contains(index));
        // What the slot showed before this write (`supersede_placed`, the idle sweep, twins). A view
        // that cannot be made below reads as null, not as the slot's previous view, as boxon-gpu-vk's
        // `HostHeap::make_at` (descriptor/host.rs: `if kept.is_none() { null_for(view, ..) }`).
        self.slot_reset(index);
        if self.rtas.clear_structure_view(index) && !is_srv_struct {
            self.write_as_slot(index, 0);
        }
        let mut slot_inner = || -> Exit {
        self.clear_structure_view_slot(index);
        self.slot_writes.0 += 1;
        // Replay statistics only: a set of every slot ever written was a cache miss per write live.
        if !self.live && !self.written.insert(index) {
            self.slot_writes.1 += 1;
        }
        if self.watch.is_some() || crate::envc!("VKB_WATCH_SHADER").is_ok() {
            self.desc.slot_dbg.insert(index, format!("{:?}", view).chars().take(400).collect());
        }
        if index >= self.slot_cap() {
            self.fail("slot beyond the descriptor array", || format!("{index}"));
            return Exit::Final("the slot's index is past the backend's descriptor array (slot_cap), whatever its words");
        }
        if !is_tex && let Some(was_uav) = prev_img_binding {
            let nb = self.desc.null_blobs[usize::from(was_uav)];
            self.queue_desc(u32::from(was_uav), index, &nb);
        }
        let (srv, resource, desc) = match plan {
            crate::slotplan::ResolvedPlan::Constant { address, size } => {
                let _ = self.write_buffer(index, v.addr, 0, address, u64::from(size), 0, true, false, None, false);
                return Exit::Written;
            }
            crate::slotplan::ResolvedPlan::AddrZero { len } => {
                let _ = self.write_buffer(index, v.addr, 0, 0, len, 0, true, false, None, false);
                return Exit::Written;
            }
            crate::slotplan::ResolvedPlan::ResourceBuf { srv, resource, desc } => {
                let (first, num, stride, raw) = viewdesc::buffer(srv, desc);
                let Some(&(base, rsize)) = self.res.buffers.get(&resource) else {
                    self.write_null_slot(index);
                    if resource == 0 {
                        return Exit::Final("the words name no buffer (resource 0)");
                    }
                    let f = self.res.frame_no;
                    if was_destroyed(resource) {
                        self.note("buffer view of a destroyed resource (null, stale descriptor)", || format!("{resource:#x} {}", gone_text(resource, f)));
                        return Exit::Final("the resource was destroyed; only new words at this slot can show a live view");
                    }
                    self.fail("buffer view of an unknown buffer", || format!("{resource:#x} {}", gone_text(resource, f)));
                    return Exit::Retry;
                };
                self.write_buffer_view(index, v.addr, srv, base, rsize, desc[0], first, num, stride, raw);
                return Exit::Written;
            }
            // A ray-tracing structure's view has no resource and names its structure by address.
            crate::slotplan::ResolvedPlan::ResourceStruct { srv: true, desc, at }
            | crate::slotplan::ResolvedPlan::PlacedStruct { srv: true, desc, at } => {
                self.write_structure_view(index, v.addr, at, desc);
                return Exit::Written;
            }
            crate::slotplan::ResolvedPlan::ResourceStruct { srv: false, .. }
            | crate::slotplan::ResolvedPlan::PlacedStruct { srv: false, .. } => {
                self.fail("view dimension not supported", || format!("{}", viewdesc::SRV_STRUCTURE));
                self.write_null_slot(index);
                return Exit::Final("the view's dimension is its words'");
            }
            crate::slotplan::ResolvedPlan::PlacedBuf { srv, base, rsize, desc } => {
                let (first, num, stride, raw) = viewdesc::buffer(srv, desc);
                let raw = raw || desc[0] == 39;
                if first != 0 {
                    self.note("placed buffer view with a first element", || format!("slot {index} first {first} num {num} stride {stride} fmt {}", desc[0]));
                }
                self.write_buffer_view(index, v.addr, srv, base, rsize, desc[0], first, num, stride, raw);
                return Exit::Written;
            }
            crate::slotplan::ResolvedPlan::ResourceTex { srv, resource, desc } => (srv, resource, desc),
            crate::slotplan::ResolvedPlan::PlacedTex { srv, address, resource, desc } => {
                let key_words = crate::slotplan::normalize_placed_key(resource);
                let next = 0x8000_0000_0000_0000u64 | self.res.placed_next;
                let id = *self.res.placed_ids.entry((address, key_words)).or_insert(next);
                if id == next {
                    self.res.placed_next += 1;
                }
                // A view placed over a texture the GPU writes shows that texture through an alias when present.
                let lat = crate::lat::on();
                let ta = lat.then(crate::tick::Tick::now);
                let rd = if self.res.targets_at.contains_key(&address) {
                    crate::slotplan::parse_placed_desc(&key_words)
                } else {
                    None
                };
                let alias = rd.as_ref().and_then(|rd| self.alias_at(address, rd)).filter(|&aid| {
                    srv || self.res.images.get(&aid).is_some_and(|t| t.desc.flags & 4 != 0)
                });
                if let Some(ta) = ta {
                    self.pf("be:   placed: key, alias_at", ta);
                }
                if address == 0 {
                    self.res.at_zero.0 += 1;
                    if alias.is_some() {
                        self.res.at_zero.1 += 1;
                    }
                }
                let id = alias.unwrap_or(id);
                let first = crate::slotplan::placed_first_mip(srv, desc);
                if alias.is_none() {
                    let filled = key_words[12] & 7 == 0;
                    let ta = lat.then(crate::tick::Tick::now);
                    self.hold_lower(id, first, filled, index, v.addr);
                    if let Some(ta) = ta {
                        self.pf("be:   placed: hold_lower", ta);
                    }
                }
                if alias.is_none() && !self.res.images.contains_key(&id) {
                    let Some(mut rd) = rd.or_else(|| crate::slotplan::parse_placed_desc(&key_words)) else {
                        self.fail("placed view with a bad resource description", || format!("{key_words:x?}"));
                        self.write_null_slot(index);
                        return Exit::Final("the resource description is part of the slot's words");
                    };
                    if !srv {
                        rd.flags |= 4;
                    }
                    // A copy let go because its source went (srclife.rs), whose memory is not back: null, tried again.
                    if self.lazy_source_gone(id) {
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                    // Past the card's line or speculative `index_slots` placed-image budget:
                    // keep `prev_srv` when available, or bind a `<= 64 KiB` packed tail-mip fallback (#210).
                    let tp = crate::tick::Tick::now();
                    let no_room = rd.flags & 7 == 0 && address != 0 && self.desc.index_slots && self.texture_place() == crate::srclife::Place::None;
                    let over_budget = address != 0 && self.desc.index_slots && self.live && self.index_placed_defers(&rd, v.addr);
                    self.pf("be:   placed: texture_place (VRAM/GTT lines, budget queries)", tp);
                    let has_valid_prev = srv && prev_srv.is_some_and(|p| !self.res.arena.is_fresh(p));
                    let tail_fb = (!no_room && over_budget && srv)
                        .then(|| crate::placed::tail_fallback_first(&rd, first, has_valid_prev, self.res.texw.can_make_tail_fallback(self.res.frame_no)))
                        .flatten();
                    let paced = over_budget && tail_fb.is_none();
                    let refused = no_room || paced;
                    if refused {
                        if !paced {
                            self.res.let_go.1 += 1;
                        }
                        self.res.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address, desc: key_words }));
                        self.note(if paced { "texture paced (index_slots frame budget)" } else { "texture refused (VRAM budget)" }, || format!("placed {address:#x} {}x{}", rd.width, rd.height));
                        // INVARIANT (#210): Keep previous valid SRV bound across pacing/refusal.
                        self.keep_prev_srv_or_null(v.addr, index, srv, prev_srv);
                        if paced {
                            self.index_placed_pace(v.addr, id, &rd, has_valid_prev);
                        } else {
                            self.desc.refused_slots.insert(v.addr);
                        }
                        return Exit::Own("refused_slots: uncached and written again when there is room (room_for_textures)");
                    }
                    self.res.lazy.remove(&id);
                    if let Some(tf) = tail_fb {
                        // INVARIANT (#210): Bind a `<= 128x128` (`<= 64 KiB` packed tail) fallback
                        // SRV immediately for brand-new paced placed textures and keep `v.addr`
                        // queued in `paced_buckets` for full-mip upgrade.
                        self.res.held_from.insert(id, tf);
                        self.bump_tex_epoch();
                        // The tail-mip fallback shows while the slot waits for its full upgrade (#283).
                        self.index_placed_pace(v.addr, id, &rd, true);
                        self.res.texw.record_tail_fallback(self.res.frame_no);
                    }
                    let t1 = crate::tick::Tick::now();
                    let made = self.make_image(&rd, id, Some(frame::texture::TexKey::Placed { address, desc: key_words }));
                    self.pf("be:  of which placed image creation (write_view)", t1);
                    if self.desc.index_slots && self.live && tail_fb.is_none() && made.is_ok() {
                        self.index_placed_record(&rd, t1.elapsed().as_micros() as u64);
                    }
                    match made {
                        Ok(i) => {
                            if tail_fb.is_none() {
                                self.res.texw.paced_set.remove(&v.addr);
                            }
                            self.res.images.insert(id, i);
                            self.bump_tex_epoch();
                            self.res.unnamed.insert(id, (std::time::Instant::now(), self.res.frame_no));
                            let ta = crate::tick::Tick::now();
                            self.supersede_placed(id, address, key_words);
                            self.pf("be:   placed: supersede_placed", ta);
                            if rd.flags & 7 != 0 {
                                if address == 0 {
                                    self.res.at_zero.2 += 1;
                                }
                                self.target_at(address, id);
                            }
                        }
                        Err(e) => {
                            self.note("placed image creation failed", || e);
                            self.write_null_slot(index);
                            return Exit::Retry;
                        }
                    }
                }
                (srv, id, desc)
            }
            crate::slotplan::ResolvedPlan::NoDesc => {
                self.fail("view without description", || format!("{:#x}", v.addr));
                self.write_null_slot(index);
                return Exit::Final("the words name a view record without a description");
            }
            crate::slotplan::ResolvedPlan::NotAView
            | crate::slotplan::ResolvedPlan::BeyondTable
            | crate::slotplan::ResolvedPlan::BadShape
            | crate::slotplan::ResolvedPlan::Stale
            | crate::slotplan::ResolvedPlan::Sampler { .. } => unreachable!(),
        };
        let binding = if srv { 0 } else { 1 };
        if resource != 0 && !self.res.images.contains_key(&resource) && self.res.lazy.contains_key(&resource) {
            match self.ensure_image_or(resource, !self.desc.index_slots) {
                residency::Ensured::Made => {}
                residency::Ensured::NoRoom => {
                    // INVARIANT (#210): Keep previous valid SRV bound across VRAM refusal.
                    self.keep_prev_srv_or_null(v.addr, index, srv, prev_srv);
                    self.desc.refused_slots.insert(v.addr);
                    return Exit::Own("refused_slots: uncached and written again when there is room (room_for_textures)");
                }
                // Not for want of room: `refused_slots` waits for room to come back, which it
                // may never have lacked (noted in `ensure_image_or`).
                residency::Ensured::Failed => {
                    self.write_null_slot(index);
                    return Exit::Retry;
                }
            }
        }
        let mut clamped_transient_below_base = false;
        let r = if resource == 0 {
            self.null_view(desc[1], !srv)
        } else {
            let Some(img) = self.res.images.get(&resource) else {
                let (f, lazy) = (self.res.frame_no, self.res.lazy.contains_key(&resource));
                if was_destroyed(resource) {
                    self.note("view of a destroyed resource (null, stale descriptor)", || format!("{resource:#x} {} lazy {lazy}", gone_text(resource, f)));
                    self.write_null_slot(index);
                    return Exit::Final("the resource was destroyed; only new words at this slot can show a live view");
                }
                self.fail("view of a resource without an image", || format!("{resource:#x} {} lazy {lazy}", gone_text(resource, f)));
                self.write_null_slot(index);
                return Exit::Retry;
            };
            let held = self.res.held_from.get(&resource).copied().unwrap_or(0);
            let key_plan = crate::slotplan::resolve_tex_view_key(
                img,
                srv,
                desc,
                held,
                &self.res.life.partial_min_lod,
                self.d.min_lod,
                true,
            );
            let key = match key_plan {
                crate::slotplan::TexKeyPlan::Ready { key, clamped_lod, transient_below_base, .. } => {
                    clamped_transient_below_base = transient_below_base;
                    if clamped_lod {
                        self.res.min_lod_views += 1;
                    }
                    key
                }
                crate::slotplan::TexKeyPlan::BadDimension => {
                    let dim = desc[1];
                    self.fail("view dimension not supported", || format!("{dim}"));
                    self.write_null_slot(index);
                    return Exit::Final("the view's dimension is its words'");
                }
                crate::slotplan::TexKeyPlan::BelowBase { base, first } => {
                    self.note("view starts below its image's first level (null until the image has that level)", || format!("{resource:#x} view from {first}, image from {base}"));
                    self.write_null_slot(index);
                    return Exit::Retry;
                }
                crate::slotplan::TexKeyPlan::ClampedPastLast { clamp_bits, mip, mips, words_past } => {
                    let clamp = f32::from_bits(clamp_bits);
                    self.note("texture view clamped past its last level (null, as vkd3d-proton)", || format!("{resource:#x} clamp {clamp} levels {mip}+{mips}"));
                    self.write_null_slot(index);
                    if words_past {
                        return Exit::Final("the clamp is the words' and past the view's last level (an image replaced by one with more levels has its slots written again, hold_lower)");
                    }
                    return Exit::Retry;
                }
            };
            if let Some(d) = self.desc.slot_dbg.get_mut(&index) {
                d.push_str(&format!(" => {:?} {:?} mips {}+{} layers {}+{} of {}x{} ({} mips)", key.ty, key.fmt, key.mip, key.mips, key.layer, key.layers, img.desc.width, img.desc.height, img.mips));
            }
            let depth = img.depth;
            if depth && !srv {
                // Unordered access to a depth texture: a view of the colour twin of the plane it
                // names (`depth_twin`, boxon-gpu-vk `twin_uav`).
                let plane = if viewdesc::uav_stencil(desc) { PLANE_STENCIL } else { PLANE_DEPTH };
                match self.twin_view(resource, plane, key) {
                    Some(r) => {
                        self.desc.twin_slots.insert(index, (resource, plane));
                        self.desc.read_hooks.insert(index);
                        r
                    }
                    None => {
                        self.fail("unordered view of a depth texture without a twin", || format!("{resource:#x} {:?} plane {plane}", key.fmt));
                        self.write_null_slot(index);
                        return Exit::Retry;
                    }
                }
            } else {
                let key = if srv { Some(key) } else { self.uav_key(key, img.fmt, &{ img.desc }) };
                let Some(key) = key else {
                    self.write_null_slot(index);
                    return Exit::Final("the device cannot store to the view's format, or the image was made without storage usage (noted in uav_key)");
                };
                self.view_for(key, depth, srv)
            }
        };
        match r {
            Ok(view) => {
                let im = match self.desc.twin_slots.get(&index) {
                    Some(&k) if k.0 == resource => self.desc.twins.get(&k).map(|t| t.image),
                    _ => self.res.images.get(&resource).map(|i| i.image),
                };
                // An image made while earlier batches may still run shows only once they ran
                // (devlost-3, `hold_new`; boxon-gpu-vk show_new_later): keep prior SRV or null until then,
                // or write via GPU-ordered setup copy when binding a fresh stateful target/UAV.
                let gpu_ordered = match self.hold_new_keep_prev(v.addr, index, im, prev_srv, srv, resource) {
                    crate::arena::HoldAction::Held => {
                        self.pf_count("be:   hold_new held a new image's slot (count only)");
                        return Exit::Own("hold_new: uncached there, written again once the GPU passed the batches sent before the image (arena.later)");
                    }
                    crate::arena::HoldAction::GpuOrdered => true,
                    crate::arena::HoldAction::Immediate => false,
                };
                self.texback_slot(index, (!srv).then_some(resource));
                if let Some(was_uav) = prev_img_binding {
                    let vacated = usize::from(was_uav);
                    if (srv && was_uav) || (!srv && !was_uav) {
                        let nb = self.desc.null_blobs[vacated];
                        if gpu_ordered {
                            self.queue_desc_gpu_ordered(vacated as u32, index, &nb);
                        } else {
                            self.queue_desc(vacated as u32, index, &nb);
                        }
                    }
                }
                if !srv {
                    self.desc.uav_image_slots.insert(index);
                    // INVARIANT (#313): a real image UAV bind demotes a Phase 2 optimal-layout
                    // target one-way to GENERAL before its storage descriptor is written.
                    self.demote_opt_layout_on_uav(resource);
                }
                let blob = self.img_blob(binding, view);
                if srv && crate::optlayout::mode() == 2 && im.is_some_and(|i| self.res.opt_layout_images.contains(&i)) {
                    self.desc.slot_view.insert(index, vk::Handle::as_raw(view));
                }
                if gpu_ordered {
                    self.queue_desc_gpu_ordered(binding, index, &blob);
                } else {
                    self.queue_desc(binding, index, &blob);
                }
                self.show_image(index, im);
                if self.res.placed_keys.contains_key(&resource) || self.evictable(resource) || self.res.images.get(&resource).is_some_and(|i| i.depth) {
                    self.slot_set(index, Some(resource));
                }
                self.slot_read_hooks(v.addr, index);
                if clamped_transient_below_base {
                    if self.res.texw.paced_set.contains_key(&v.addr) {
                        return Exit::Own("paced_buckets: showing clamped lower-mip SRV until drain_paced_slots upgrades");
                    }
                    return Exit::Retry;
                }
                Exit::Written
            }
            Err(e) => {
                self.note("view creation failed", || e);
                self.write_null_slot(index);
                Exit::Retry
            }
        }
        };
        let inner_exit = slot_inner();
        self.unpin_prev_srv(prev_srv);
        inner_exit
    };
        let exit = body();
        self.slot_exit(v.addr, exit);
        self.stride_zeros_owed();
        // Counted, not timed (two clock reads per write were a measurable cost; the time is in
        // live's slot_reads).
        self.hot_counts.inc_write_view();
    }

    /// Shared setup for fast-path slot writes (`write_constant_slot`, `write_placed_buffer_slot`):
    /// runs `slot_read_at` hooks, conflict detection, and resets only image/read-hook state
    /// (avoiding `buffer_slots.remove` + `stride_owed` churn since `write_buffer` overwrites the
    /// slot's stride/buffer state immediately). Returns `None` when watch logging is enabled or
    /// the slot is out of heap bounds.
    #[inline]
    fn begin_fast_slot_with_reset(&mut self, addr: u64, fast_idx: Option<u32>, reset_img: bool) -> Option<u32> {
        static WATCH_SH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.watch.is_some() || *WATCH_SH.get_or_init(|| crate::envc!("VKB_WATCH_SHADER").is_ok()) {
            return None;
        }
        let index = match fast_idx {
            Some(i) => i,
            None => self.slot_index(addr)?,
        };
        if index >= self.slot_cap() {
            return None;
        }
        if self.sync.precise && !self.sync.direct {
            if !self.desc.index_slots {
                self.sync.cur_reads.insert(addr);
            }
            if self.sync.epoch_reads.contains(&addr) {
                self.sync.conflict = true;
            }
        }
        if reset_img && self.desc.image_slots.remove(index) {
            self.null_cleared_image_binding(index);
            self.slot_set(index, None);
            self.show_image(index, None);
        }
        if self.desc.read_hooks.remove(index) {
            self.desc.twin_slots.remove(&index);
            self.texback_slot(index, None);
            let ep = self.retire_epoch();
            self.desc.exact.detach(index, ep);
        }
        if self.desc.stride_owed.is_some() {
            self.stride_zeros_owed();
        }
        self.clear_structure_view_slot(index);
        self.slot_writes.0 += 1;
        if !self.live && !self.written.insert(index) {
            self.slot_writes.1 += 1;
        }
        Some(index)
    }

    #[inline]
    fn begin_fast_slot(&mut self, addr: u64, fast_idx: Option<u32>) -> Option<u32> {
        self.begin_fast_slot_with_reset(addr, fast_idx, true)
    }

    /// Shared teardown for fast-path slot writes (retry cleanup, counter).
    #[inline]
    pub(crate) fn end_fast_slot(&mut self, addr: u64) {
        if !self.desc.slot_retry.is_empty()
            && let Some(tries) = self.desc.slot_retry.done(addr) {
                self.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
            }
        self.hot_counts.inc_write_view();
    }

    #[inline]
    fn write_nullish_fast_body(&mut self, addr: u64, index: Option<u32>) {
        self.desc.view_addr.remove(addr);
        if self.sync.precise && !self.sync.direct {
            if !self.desc.index_slots {
                self.sync.cur_reads.insert(addr);
            }
            if self.sync.epoch_reads.contains(&addr) {
                self.sync.conflict = true;
            }
        }
        if let Some(index) = index {
            self.clear_structure_view_slot(index);
            if !self.desc.image_slots.contains(index)
                && !self.desc.uav_image_slots.contains(index)
                && !self.desc.read_hooks.contains(index)
                && self.desc.stride_owed.is_none()
            {
                let had_buf = self.desc.buffer_slots.remove(index);
                let had_nn = u64::from(index) >= SLOT_STRIDES_COUNT || self.desc.non_null_slots.remove(index);
                if had_nn {
                    self.desc_job(descjob::Job::Null {
                        index,
                        zero_stride: had_buf && self.desc.strides.is_some(),
                        clear_img: false,
                    });
                } else if had_buf
                    && let Some(st) = self.desc.strides.as_ref().map(|b| b.buf) {
                        self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
                        self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
                    }
            } else {
                self.slot_reset(index);
                if self.rtas.clear_structure_view(index) {
                    self.write_as_slot(index, 0);
                }
                self.write_null_slot(index);
                self.stride_zeros_owed();
            }
        }
        self.end_fast_slot(addr);
    }

    /// Fast path for `ResolvedRef::NotAView` / `Stale` (`live/slots.rs`): avoids building `SlotView`,
    /// closure overhead in `write_slot`, and redundant `Job::Null` writes when the slot is already null.
    #[inline]
    pub(crate) fn write_not_a_view_slot(&mut self, addr: u64, fast_idx: Option<u32>, words: [u32; 3]) -> bool {
        if self.watch.is_some() {
            return false;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr));
        if self.hot_counts.record_not_a_view() {
            self.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
        }
        self.write_nullish_fast_body(addr, index);
        true
    }

    /// Fast path for address-0 buffer/CBV views (`live/slots.rs`), avoiding serial fallback bailouts
    /// and eliding redundant `Job::Null` writes when the slot is already null.
    #[inline]
    pub(crate) fn write_addr_zero_slot(&mut self, addr: u64, fast_idx: Option<u32>, len: u64) -> bool {
        if self.watch.is_some() {
            return false;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr));
        if self.hot_counts.record_addr_zero() {
            self.note("buffer view of address 0 (null)", || format!("slot {index:?} len {len}"));
        }
        self.write_nullish_fast_body(addr, index);
        true
    }

    /// True when the renderer is collecting `descjob` batches in live direct mode with no debug
    /// watches active, allowing aligned non-zero buffer/CBV slot writes to push `BufJob` directly.
    #[inline]
    pub(crate) fn can_fast_aside_buf(&self) -> bool {
        static DEBUG_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dbg = *DEBUG_ENV.get_or_init(|| {
            crate::envc!("VKB_WATCH_SHADER").is_ok()
                || crate::envc!("VKB_COVER").is_ok()
                || crate::envc!("VKB_WATCH_BIND").is_ok()
        });
        !dbg
            && self.live
            && self.sync.direct
            && self.watch.is_none()
            && self.desc.slot_dbg.is_empty()
            && self.desc.strides.is_some()
            && self.desc.aside.borrow().is_collecting()
    }

    /// Ultra-fast inline path for aligned non-zero untyped buffer / CBV slot writes while
    /// `can_fast_aside_buf()` holds.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_aligned_buf_aside(
        &mut self,
        slot_addr: u64,
        index: u32,
        kind: u32,
        cbv: bool,
        twin: bool,
        addr: u64,
        len: u64,
        entry: u32,
    ) -> bool {
        if index >= self.slot_cap()
            || u64::from(index) >= SLOT_STRIDES_COUNT
            || self.desc.image_slots.contains(index)
            || self.desc.read_hooks.contains(index)
            || self.desc.stride_owed.is_some()
        {
            return false;
        }
        // INVARIANT (#312, #349): a UAV buffer view can be written by the GPU, so its
        // pages must be marked `gpu_written` on the serial fast path just as in
        // `bufview.rs::write_buffer_at` so `SrvShadowCache` never serves stale mirrors.
        if !cbv && kind == 1 && len > 0 {
            self.shadow_gpu_written(addr, len);
        }
        self.clear_structure_view_slot(index);
        self.desc.view_addr.insert_at(slot_addr, Some(index), addr);
        let entry_opt = if cbv {
            self.desc.buffer_slots.remove(index).then_some(0)
        } else {
            self.desc.buffer_slots.insert(index);
            Some(entry)
        };
        self.desc.non_null_slots.insert(index);
        self.desc.aside.get_mut().push_buf(descjob::BufJob {
            index,
            kind: kind as u8,
            cbv,
            twin,
            addr,
            len,
            texel: None,
            entry: entry_opt,
            clear_img: false,
        });
        self.slot_writes.0 += 1;
        self.end_fast_slot(slot_addr);
        true
    }

    /// Fast path for inline `View::Shader` / `View::Unordered` buffer writes (`d[1] == 1`).
    pub(crate) fn write_resource_buffer_slot(&mut self, addr: u64, fast_idx: Option<u32>, srv: bool, resource: u64, desc: &[u32; 10]) -> bool {
        let Some(&(base, rsize)) = self.res.buffers.get(&resource) else {
            return false;
        };
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let (first, num, stride, raw) = viewdesc::buffer(srv, desc);
        self.write_buffer_view_at(index, addr, fast_idx, srv, base, rsize, desc[0], first, num, stride, raw);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for inline `View::Constant` writes (`live/slots.rs`): avoids `SlotView`
    /// resolution and duplicate `slot_index` lookups. Returns `false` when the slot needs
    /// full `write_slot` handling.
    pub(crate) fn write_constant_slot(&mut self, addr: u64, fast_idx: Option<u32>, address: u64, size: u32) -> bool {
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let _ = self.write_buffer_at(index, addr, fast_idx, 0, address, u64::from(size), 0, true, false, None, false);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for inline `View::Placed` buffer writes (`resource[0] == 1`): avoids building a
    /// full 128-byte `View::Placed` + `SlotView` copy.
    pub(crate) fn write_placed_buffer_slot(&mut self, addr: u64, fast_idx: Option<u32>, unordered: bool, base: u64, rsize: u64, desc: &[u32; 10]) -> bool {
        let Some(index) = self.begin_fast_slot(addr, fast_idx) else {
            return false;
        };
        let (first, num, stride, raw) = viewdesc::buffer(!unordered, desc);
        let raw = raw || desc[0] == 39;
        if first != 0 {
            self.note("placed buffer view with a first element", || format!("slot {index} first {first} num {num} stride {stride} fmt {}", desc[0]));
        }
        self.write_buffer_view_at(index, addr, fast_idx, !unordered, base, rsize, desc[0], first, num, stride, raw);
        self.end_fast_slot(addr);
        true
    }

    /// Fast path for existing texture SRV/UAV writes (`Some(true)` = written & cacheable,
    /// `Some(false)` = held by `hold_new` & uncached, `None` = fall back to `write_slot`).
    pub(crate) fn write_existing_texture_slot(
        &mut self,
        addr: u64,
        fast_idx: Option<u32>,
        srv: bool,
        resource: u64,
        desc: &[u32; 10],
        known_placed: bool,
    ) -> Option<bool> {
        if resource == 0 || !watch_sh_tex_off(self.watch.is_some()) {
            return None;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr))?;
        if index >= self.slot_cap() {
            return None;
        }
        let (image, view, clamped) = if srv {
            let (image, depth, key, clamped) = resolve_srv_key(
                &self.res.images,
                &self.res.life.partial_min_lod,
                &self.res.held_from,
                self.d.min_lod,
                resource,
                desc,
            )?;
            let view = self.view_for(key, depth, true).ok()?;
            (image, view, clamped)
        } else {
            let &img = self.res.images.get(&resource)?;
            let held = self.res.held_from.get(&resource).copied().unwrap_or(0);
            let key = crate::slotplan::uav_base_key(&img, desc, held)?;
            let key = self.uav_key(key, img.fmt, &img.desc)?;
            let view = self.view_for(key, img.depth, false).ok()?;
            (img.image, view, false)
        };
        self.commit_resolved_texture_slot(addr, index, srv, resource, image, view, clamped, known_placed)
    }
}

#[path = "slotwrite_ext.rs"]
mod slotwrite_ext;

pub(crate) use crate::slotplan::{resolve_srv_key, slot_addr_of_heaps, watch_sh_tex_off};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slotplan::view_range_or_clamped;

    /// Rule 24 for each kind of exit: the words stay in live's cache only where the slot shows
    /// what they name or can show nothing else.
    #[test]
    fn an_exit_that_did_not_write_uncaches_or_says_why_it_is_final() {
        assert_eq!(Exit::Written.after(), After::Keep);
        assert_eq!(Exit::Final("the words name no buffer").after(), After::Keep);
        assert_eq!(Exit::Retry.after(), After::Retry);
        assert_eq!(Exit::Uncached.after(), After::Uncache);
        assert_eq!(Exit::Own("refused_slots").after(), After::Other);
    }

    /// The body of `write_slot`'s closure, from this file's own text.
    fn write_slot_body() -> &'static str {
        let text = include_str!("slotwrite.rs");
        let from = text.find("let mut body = || -> Exit {").expect("write_slot's body");
        let to = from + text[from..].find("let exit = body();").expect("the body's end");
        &text[from..to]
    }

    /// Walks the exits of `write_slot` (audit proposal P1): every `return` names an [`Exit`], every
    /// slot nulled is followed by its exit within a few lines, a final exit gives a reason, an exit
    /// left to another mechanism names it, and nothing uncaches behind the exits' back.
    #[test]
    fn every_exit_of_write_slot_is_named() {
        let body = write_slot_body();
        let lines: Vec<&str> = body.lines().collect();
        let mut returns = 0;
        for (i, l) in lines.iter().enumerate() {
            let code = l.split("//").next().unwrap_or("");
            if code.contains("return") {
                returns += 1;
                assert!(code.contains("return Exit::"), "write_slot line {}: a return without an Exit: {l}", i + 1);
            }
            if code.contains("self.write_null_slot(index)") {
                let exit_follows = lines[i + 1..(i + 8).min(lines.len())].iter().any(|n| n.contains("Exit::"));
                assert!(exit_follows, "write_slot line {}: a slot nulled without an exit named after it", i + 1);
            }
            assert!(!code.contains("uncache.push"), "write_slot line {}: uncache through Exit::Uncached, not by hand", i + 1);
            for kind in ["Exit::Final(\"", "Exit::Own(\""] {
                if let Some(at) = code.find(kind) {
                    let reason = code[at + kind.len()..].split('"').next().unwrap_or("");
                    assert!(reason.len() >= 20, "write_slot line {}: {kind} needs its reason: {l}", i + 1);
                }
            }
        }
        // The exits known on 2026-11-28; a new one is added here on purpose. 31 with the two
        // structure-view exits (shader and placed shader view of dimension 11): `Exit::Written`, the
        // slot shows all such a view has to show (a null descriptor; its address is in the tables).
        // 32 with vram-3's: a copy let go because its source went, whose memory is not back (`Exit::Retry`).
        // 35 with the three destroyed-resource stale-descriptor exits (`was_destroyed`: `Exit::Final`).
        // 36 with distinguishing partial_min_lod transient clamping (`Exit::Retry`) from words' clamp (`Exit::Final`).
        // 38 with #210 transient BelowBase SRV clamping (`Exit::Own` when paced, `Exit::Retry` when top mips unmapped).
        // 35 with #185 collapsing duplicate SRV/UAV buffer and shader/placed structure arms onto `slotplan::ResolvedPlan`.
        assert_eq!(returns, 34, "write_slot's returns changed: name the new exit and update this count");
        assert_eq!(body.matches("Exit::Retry").count(), 11, "the exits tried again");
    }

    fn test_img(base: u32, mips: u32) -> Img {
        Img {
            image: vk::Image::null(),
            mem: vk::DeviceMemory::null(),
            desc: ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array: 1,
                mips: (mips + base) as u16,
                format: 28,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 0,
            },
            fmt: vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips,
            depth: false,
            base,
            host_transfer: false,
            opt_layout: false,
        }
    }

    #[test]
    fn view_range_or_clamped_clamps_preset_mip_drop_below_base() {
        // Texture2D SRV: dim=4, most_detailed=0 (word 4), levels=u32::MAX (word 5).
        let img = test_img(2, 6);
        let desc = [28, 4, 0, 0, 0, u32::MAX, 0, 0, 0, 0];
        assert_eq!(view_range_or_clamped(true, &desc, &img, 0), Some((vk::ImageViewType::TYPE_2D, 0, 6, 0, 1)));
    }

    #[test]
    fn view_range_or_clamped_rejects_transient_held_below_base() {
        // Streaming hold_lower: held=2, view wants first=0 (< held), so fast path must bail out to retry.
        let img = test_img(2, 6);
        let desc = [28, 4, 0, 0, 0, u32::MAX, 0, 0, 0, 0];
        assert_eq!(view_range_or_clamped(true, &desc, &img, 2), None);
    }

    #[test]
    fn view_range_or_clamped_preserves_normal_in_range_view() {
        let img = test_img(2, 6);
        let desc = [28, 4, 0, 0, 3, 2, 0, 0, 0, 0];
        assert_eq!(view_range_or_clamped(true, &desc, &img, 0), Some((vk::ImageViewType::TYPE_2D, 1, 2, 0, 1)));
    }
}

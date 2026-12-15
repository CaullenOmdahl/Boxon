//! Serial descriptor-slot classification, `ViewBlobCache` fast-commit, and miss resolution
//! (`slot_reads_fast_serial`, `slot_read_one`, `slot_read_miss`, `try_write_serial_classified`)
//! for [`super::Live`].
//!
//! Ownership & Threading: Runs exclusively on the single-threaded `vkback-live` frontend thread
//! with `&mut Live` access; enqueues descriptor writes onto `VulkanBackend::aside` / `descjob`
//! without cross-thread sharing of `SlotCache` or `stale_words`.

use super::*;

impl Live {
    /// Attempts Stage C `ViewBlobCache` commit and Stage D `classify_view` fast commit on serial
    /// paths (`allow_aside_samplers == true` in `slot_reads_fast_serial`, `false` in `slot_read_miss`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_write_serial_classified(
        &mut self,
        r: &SlotRead,
        fidx: Option<u32>,
        seq: u64,
        fast_aside: bool,
        index_slots: bool,
        view_align: u64,
        texel_align: u64,
        sampler_epoch: u64,
        counts: [u32; 7],
        watch_sh_tex_off: bool,
        stale_empty: &mut bool,
        allow_aside_samplers: bool,
    ) -> bool {
        if allow_aside_samplers && fast_aside {
            let slot_idx = fidx.or_else(|| self.be.slot_index(r.addr));
            let cinput = crate::slotplan::CachedPlanInput {
                view_cache: &self.be.desc.view_cache,
                tex_epoch: self.be.desc.tex_epoch,
                sampler_epoch,
                gone_ids: &self.be.res.gone_ids,
                images: &self.be.res.images,
                read_hooks: &self.be.desc.read_hooks,
                uav_image_slots: &self.be.desc.uav_image_slots,
                structure_views: self.be.rtas.structure_views_map(),
                fresh_images: self.be.res.arena.fresh_images(),
                paced_set: &self.be.res.texw.paced_set,
                retry_bloom: self.be.desc.slot_retry.bloom_snapshot(),
                heap_slots: self.be.slot_cap(),
                strides_cap: self.be.desc.non_null_slots.bit_cap(),
                desc_cnt: [counts[0], counts[1]],
                fast_aside,
                watch_sh_tex_off,
                sampler_size: self.be.desc.sampler_size,
            };
            if let Some(cached) = crate::slotplan::try_cached_blob(&cinput, r.addr, slot_idx, r.words).cloned() {
                match cached {
                    crate::viewcache::CachedKind::Tex { srv, resource, image, blob, known_placed } => {
                        let idx = slot_idx.expect("try_cached_blob requires Some(idx) for Tex");
                        if !known_placed && resource != 0 {
                            self.obj(resource, seq);
                        }
                        self.be.clear_structure_view_slot(idx);
                        self.be.desc.view_addr.remove(r.addr);
                        if self.be.desc.buffer_slots.remove(idx) && self.be.desc.strides.is_some() {
                            self.be.desc.stride_owed = Some(idx);
                            self.be.stride_zeros_owed();
                        }
                        let had_img = self.be.desc.image_slots.contains(idx);
                        self.be.update_img_binding_bits(idx, srv, had_img);
                        self.be.queue_desc(u32::from(!srv), idx, &blob);
                        self.be.show_image(idx, Some(image));
                        if resource != 0 && (known_placed || self.be.res.placed_keys.contains_key(&resource) || self.be.evictable(resource) || self.be.res.images.get(&resource).is_some_and(|i| i.depth)) {
                            self.be.slot_set(idx, Some(resource));
                        } else if self.be.res.slot_img.get(idx as usize).copied().unwrap_or(0) != 0 {
                            self.be.slot_set(idx, None);
                        }
                        if !index_slots {
                            self.be.slot_read_at_index(r.addr, idx);
                        }
                        if !self.be.desc.slot_retry.is_empty()
                            && let Some(tries) = self.be.desc.slot_retry.done(r.addr)
                        {
                            self.be.note("slot written at a retry (what it lacked is there now)", || format!("{:#x} after {tries} tries", r.addr));
                        }
                        self.be.slot_writes.0 += 1;
                        self.be.hot_counts.inc_write_view();
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        return true;
                    }
                    crate::viewcache::CachedKind::Sampler { blob } => {
                        if let Some(h) = self.be.desc.heaps.values().find(|h| h.kind == 1 && r.addr >= h.start && r.addr < h.start + u64::from(h.count) * 16) {
                            let sidx = ((r.addr - h.start) / 16) as u32;
                            if sidx < 2048 {
                                self.be.desc.view_addr.remove(r.addr);
                                let off = u64::from(sidx) * self.be.desc.sampler_size;
                                self.be.queue_write(self.be.desc.dbuf1.buf, off, &blob);
                                if !self.be.desc.slot_retry.is_empty() {
                                    let _ = self.be.desc.slot_retry.done(r.addr);
                                }
                                if !self.be.res.texw.paced_set.is_empty() {
                                    self.be.res.texw.paced_set.remove(&r.addr);
                                }
                                self.be.slot_writes.0 += 1;
                                self.be.hot_counts.inc_write_view();
                                self.slot_cache.insert(r.addr, r.words);
                                return true;
                            }
                        }
                    }
                }
            }
        }

        enum SerialPlan {
            AddrZero(u64),
            Const(u64, u32),
            PlacedBuf(bool, u64, u64, [u32; 10]),
            PlacedTex(bool, u64, [u32; 14], [u32; 10]),
            ResBuf(bool, u64, [u32; 10]),
            ResTex(bool, u64, [u32; 10]),
            Sampler([u32; 13]),
            Stale,
            Slow,
        }
        let plan = match crate::slotplan::classify_view(&self.table, r.words) {
            crate::slotplan::ResolvedPlan::AddrZero { len } => SerialPlan::AddrZero(len),
            crate::slotplan::ResolvedPlan::Constant { address, size } => SerialPlan::Const(address, size),
            crate::slotplan::ResolvedPlan::PlacedBuf { srv, base, rsize, desc } => SerialPlan::PlacedBuf(!srv, base, rsize, *desc),
            crate::slotplan::ResolvedPlan::PlacedTex { srv, address, resource, desc } => SerialPlan::PlacedTex(!srv, address, *resource, *desc),
            crate::slotplan::ResolvedPlan::ResourceBuf { srv, resource, desc } => SerialPlan::ResBuf(srv, resource, *desc),
            crate::slotplan::ResolvedPlan::ResourceTex { srv, resource, desc } => SerialPlan::ResTex(srv, resource, *desc),
            crate::slotplan::ResolvedPlan::Sampler { words } => SerialPlan::Sampler(words),
            crate::slotplan::ResolvedPlan::Stale => SerialPlan::Stale,
            _ => SerialPlan::Slow,
        };
        match plan {
            SerialPlan::AddrZero(len) => {
                if self.be.write_addr_zero_slot(r.addr, fidx, len) {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
            }
            SerialPlan::PlacedBuf(unordered, address, rsize, desc) => {
                if allow_aside_samplers && fast_aside && address != 0
                    && let Some(idx) = fidx
                    && let Some((at, len, entry, None, false)) = slotprep::decode_buf_view(!unordered, &desc, address, rsize, view_align, texel_align)
                {
                    let kind = u32::from(unordered);
                    if self.be.write_aligned_buf_aside(r.addr, idx, kind, false, true, at, len, entry) {
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        return true;
                    }
                }
                if self.be.write_placed_buffer_slot(r.addr, fidx, unordered, address, rsize, &desc) {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
            }
            SerialPlan::PlacedTex(unordered, address, resource, desc) => {
                let mut rest = [0u32; 14];
                rest[..10].copy_from_slice(&desc);
                let key = (!unordered && self.be.desc.index_slots && address != 0)
                    .then(|| (address, crate::slotplan::normalize_placed_key(&resource)));
                if let Some(k) = key
                    && let Some(crate::state::PacedPlacedAnswer {
                        id: Some(pid),
                        outcome: crate::state::PacedOutcome::PacedMissing,
                    }) = self.be.desc.paced_placed.get(&k).copied()
                {
                    let first = crate::slotplan::placed_first_mip(true, &desc);
                    if let Some(cache) = self.be.write_paced_missing_slot(r.addr, fidx, pid, first) {
                        if cache {
                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                        } else {
                            self.forget_slots();
                            *stale_empty = self.stale_words.is_empty();
                        }
                        self.be.pf_count("slots: paced batch dedup (count only)");
                        return true;
                    }
                }
                if let Some(cache) = self.be.write_placed_texture_slot(r.addr, fidx, unordered, &resource, &rest, address) {
                    if cache {
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        self.cache_committed_placed_tex(r.words, !unordered, address, &resource, &desc);
                    } else {
                        self.forget_slots();
                        *stale_empty = self.stale_words.is_empty();
                    }
                    if let Some(k) = key {
                        self.record_paced_placed_outcome(k);
                    }
                    return true;
                }
            }
            SerialPlan::Const(address, size) => {
                if allow_aside_samplers && fast_aside && address != 0 && address % view_align == 0
                    && let Some(idx) = fidx
                    && self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0)
                {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
                if self.be.write_constant_slot(r.addr, fidx, address, size) {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
            }
            SerialPlan::ResBuf(srv, resource, desc) => {
                if resource != 0 {
                    self.obj(resource, seq);
                }
                if allow_aside_samplers && (resource == 0 || self.be.res.gone_ids.contains(&resource)) {
                    if fast_aside
                        && let Some(idx) = fidx
                        && idx < self.be.slot_cap()
                        && u64::from(idx) < crate::SLOT_STRIDES_COUNT
                        && !self.be.desc.image_slots.contains(idx)
                        && !self.be.desc.uav_image_slots.contains(idx)
                        && !self.be.desc.read_hooks.contains(idx)
                        && self.be.desc.stride_owed.is_none()
                    {
                        self.be.clear_structure_view_slot(idx);
                        self.be.desc.view_addr.remove(r.addr);
                        if !self.be.desc.slot_retry.is_empty() {
                            let _ = self.be.desc.slot_retry.done(r.addr);
                        }
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&r.addr);
                        }
                        let had_buf = self.be.desc.buffer_slots.remove(idx);
                        if self.be.desc.non_null_slots.remove(idx) {
                            self.be.desc.aside.get_mut().push_null_sharded(idx, had_buf && self.be.desc.strides.is_some(), false);
                        } else if had_buf
                            && let Some(st) = self.be.desc.strides.as_ref().map(|b| b.buf)
                        {
                            self.be.queue_write(st, u64::from(idx) * 4, &0u32.to_le_bytes());
                            self.be.queue_write(st, crate::VIEW_ADDRESSES + u64::from(idx) * 8, &0u64.to_le_bytes());
                        }
                        self.be.hot_counts.add_write_view(1);
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        return true;
                    }
                } else if allow_aside_samplers && fast_aside
                    && let Some(idx) = fidx
                    && let Some(&(base, rsize)) = self.be.res.buffers.get(&resource)
                    && let Some((at, len, entry, None, false)) = slotprep::decode_buf_view(srv, &desc, base, rsize, view_align, texel_align)
                    && at != 0
                    && self.be.write_aligned_buf_aside(r.addr, idx, u32::from(!srv), false, true, at, len, entry)
                {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
                if self.be.write_resource_buffer_slot(r.addr, fidx, srv, resource, &desc) {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
            }
            SerialPlan::ResTex(srv, resource, desc) => {
                if resource != 0 {
                    self.obj(resource, seq);
                }
                if allow_aside_samplers
                    && (resource == 0 || self.be.res.gone_ids.contains(&resource))
                    && let Some(idx) = fidx
                    && idx < self.be.slot_cap()
                    && !self.be.desc.read_hooks.contains(idx)
                    && let Some(&(null_img, null_view)) = self.be.res.nulls.get(&(desc[1], !srv))
                    && let Some(cache) = self.be.commit_resolved_texture_slot(r.addr, idx, srv, 0, null_img.image, null_view, false, false)
                {
                    if cache {
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        if let Some(&blob) = self.be.desc.img_blobs.get(&(u32::from(!srv), ash::vk::Handle::as_raw(null_view))) {
                            self.be.desc.view_cache.insert_tex(r.words, self.be.desc.tex_epoch, srv, 0, null_img.image, blob, false);
                        }
                    } else {
                        self.forget_slots();
                        *stale_empty = self.stale_words.is_empty();
                    }
                    return true;
                }
                if let Some(cache) = self.be.write_existing_texture_slot(r.addr, fidx, srv, resource, &desc, false) {
                    if cache {
                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                        self.cache_committed_tex(r.words, srv, resource, &desc, false);
                    } else {
                        self.forget_slots();
                        *stale_empty = self.stale_words.is_empty();
                    }
                    return true;
                }
            }
            SerialPlan::Sampler(w) if allow_aside_samplers && fast_aside => {
                if self.be.desc.sampler_epoch == sampler_epoch
                    && self.be.desc.sampler_size > 0
                    && let Some(&(_s, blob)) = self.be.desc.sampler_cache.get(&w)
                    && let Some(h) = self.be.desc.heaps.values().find(|h| h.kind == 1 && r.addr >= h.start && r.addr < h.start + u64::from(h.count) * 16)
                {
                    let sidx = ((r.addr - h.start) / 16) as u32;
                    if sidx < 2048 {
                        self.be.desc.view_addr.remove(r.addr);
                        let off = u64::from(sidx) * self.be.desc.sampler_size;
                        self.be.queue_write(self.be.desc.dbuf1.buf, off, &blob);
                        if !self.be.desc.slot_retry.is_empty() {
                            let _ = self.be.desc.slot_retry.done(r.addr);
                        }
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&r.addr);
                        }
                        self.be.slot_writes.0 += 1;
                        self.be.hot_counts.inc_write_view();
                        self.slot_cache.insert(r.addr, r.words);
                        self.be.desc.view_cache.insert_sampler(r.words, sampler_epoch, blob);
                        return true;
                    }
                }
            }
            SerialPlan::Sampler(_) => {}
            SerialPlan::Stale => {
                if self.be.write_not_a_view_slot(r.addr, fidx, r.words) {
                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                    return true;
                }
            }
            SerialPlan::Slow => {}
        }
        false
    }

    pub(super) fn slot_reads_fast_serial(&mut self, slots: &[SlotRead], seq: u64) {
        let index_slots = self.be.desc.index_slots;
        let view_align = self.be.view_align();
        let texel_align = self.be.texel_align();
        let sampler_epoch = crate::config_overlay::sampler_epoch();
        let watch_sh_tex_off = crate::slotplan::watch_sh_tex_off(self.be.watch.is_some());
        let counts = crate::desc_counts(self.be.cfg.heap_slots);
        let mut stale_empty = self.stale_words.is_empty();
        let mut fast_aside = self.be.can_fast_aside_buf();
        let n = slots.len();
        let mut hits = 0u64;
        for i in 0..n {
            if i + 12 < n {
                let next_addr = unsafe { slots.get_unchecked(i + 12).addr };
                self.slot_cache.prefetch(next_addr);
                if index_slots {
                    self.be.desc.view_addr.prefetch(next_addr);
                }
            }
            let r = unsafe { slots.get_unchecked(i) };
            if r.addr & DEDUPED == 0 {
                let cw = cache_words_for(r.words);
                let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cw);
                if hit {
                    hits += 1;
                    match fidx {
                        Some(idx) if self.be.desc.read_hooks.contains(idx) => self.be.slot_read_at_index(r.addr, idx),
                        Some(_) => {}
                        None => self.be.slot_read_at(r.addr),
                    }
                    continue;
                }
                if stale_empty {
                    let handled = if r.words[0] != frame::views::VIEW_TAG {
                        self.be.write_not_a_view_slot(r.addr, fidx, r.words).then(|| self.slot_cache.insert_at(r.addr, fidx, NON_VIEW_WORDS)).is_some()
                    } else if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
                        if address == 0 && self.be.write_addr_zero_slot(r.addr, fidx, u64::from(size)) {
                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                            true
                        } else if fast_aside && address != 0 && address % view_align == 0
                            && let Some(idx) = fidx
                            && self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0)
                        {
                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                            true
                        } else if self.be.write_constant_slot(r.addr, fidx, address, size) {
                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                            true
                        } else {
                            false
                        }
                    } else {
                        self.try_write_serial_classified(r, fidx, seq, fast_aside, index_slots, view_align, texel_align, sampler_epoch, counts, watch_sh_tex_off, &mut stale_empty, true)
                    };
                    if handled {
                        continue;
                    }
                }
                self.slot_read_miss(r, fidx, seq);
                stale_empty = self.stale_words.is_empty();
                fast_aside = self.be.can_fast_aside_buf();
                continue;
            }
            self.slot_read_one(r, seq);
            stale_empty = self.stale_words.is_empty();
            fast_aside = self.be.can_fast_aside_buf();
        }
        self.ev_counts[6] += hits;
    }

    #[inline]
    pub(in crate::live) fn slot_read_one(&mut self, r: &SlotRead, seq: u64) {
        if r.addr & DEDUPED != 0 {
            let a = r.addr & !DEDUPED;
            self.dedupe_check[0] += 1;
            if !self.slot_cache.holds(a, cache_words_for(r.words)) {
                self.dedupe_check[1] += 1;
            }
            if self.be.twin_relevant(a) {
                self.dedupe_check[2] += 1;
            }
            return;
        }
        let mut fast_idx = None;
        if self.trace.is_none() {
            let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
            fast_idx = fidx;
            if hit {
                self.ev_counts[6] += 1;
                match fidx {
                    Some(idx) => {
                        if !self.be.sync.direct || self.be.desc.read_hooks.contains(idx) {
                            self.be.slot_read_at_index(r.addr, idx);
                        }
                    }
                    None => self.be.slot_read_at(r.addr),
                }
                return;
            }
        }
        self.slot_read_miss(r, fast_idx, seq);
    }

    #[inline(never)]
    pub(super) fn slot_read_miss(&mut self, r: &SlotRead, fast_idx: Option<u32>, seq: u64) {
        if !self.stale_words.is_empty() {
            if self.be.desc.index_slots && self.stale_words.get(&r.addr) == Some(&r.words) {
                self.be.retry_dropped(r.addr, "slot of a superseded placed texture read with its old words at the index slots (null until a list reads it)");
                return;
            }
            if self.stale_words.remove(&r.addr) == Some(r.words) {
                self.be.note("slot of a superseded placed texture read by a list with its old words (written again)", || format!("{:#x}", r.addr));
            }
        }
        if self.trace.is_none() {
            if r.words[0] != frame::views::VIEW_TAG {
                if self.be.write_not_a_view_slot(r.addr, fast_idx, r.words) {
                    self.slot_cache.insert_at(r.addr, fast_idx, NON_VIEW_WORDS);
                    return;
                }
            } else if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
                if self.be.write_constant_slot(r.addr, fast_idx, address, size) {
                    self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                    return;
                }
            } else {
                let mut dummy_stale = false;
                if self.try_write_serial_classified(r, fast_idx, seq, false, false, 0, 0, 0, [0; 7], false, &mut dummy_stale, false) {
                    return;
                }
            }
        }
        let resolved = self.resolve(r.words);
        let sv = SlotView { addr: r.addr, words: r.words, resolved };
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            let mut line = format!("    slot {:#x} {:x?} -> {:?}", r.addr, r.words, sv.resolved);
            line.truncate(400);
            let _ = writeln!(t, "{line}");
        }
        if self.trace.is_some() && self.slot_cache.holds(r.addr, r.words) {
            self.be.slot_read(&sv);
            return;
        }
        if should_cache_resolved(&sv.resolved) {
            self.slot_cache.insert_at(r.addr, fast_idx, cache_words_for(r.words));
        } else {
            (self.ev_counts[7], self.ev_counts[8]) = (self.ev_counts[7] + 1, self.ev_counts[8] + u64::from(self.be.desc.index_slots));
            self.slot_cache.remove(r.addr);
        }
        if let Resolved::View(v) = &sv.resolved {
            for res in v.resource_pair() {
                if res != 0 {
                    self.obj(res, seq);
                }
            }
        }
        self.be.write_view(&sv);
        self.forget_slots();
        if self.be.desc.index_slots
            && let crate::slotplan::ResolvedPlan::PlacedTex { srv: true, address, resource, .. } =
                crate::slotplan::classify_view(&self.table, r.words)
            && address != 0
        {
            self.record_paced_placed_outcome((address, crate::slotplan::normalize_placed_key(resource)));
        }
        if self.trace.is_none() && self.slot_cache.holds(r.addr, cache_words_for(r.words)) {
            self.cache_committed_view(r.addr, fast_idx, r.words);
        }
    }

    /// Records the post-commit placed-texture outcome for `key` in the current Execute's
    /// `paced_placed` dedup map (#233). No-op outside an `index_slots` window.
    #[inline]
    pub(super) fn record_paced_placed_outcome(&mut self, key: (u64, [u32; 14])) {
        if !self.be.desc.index_slots {
            return;
        }
        let pid = self.be.res.placed_ids.get(&key).copied();
        let outcome = match pid {
            Some(id) if self.be.res.images.contains_key(&id) => crate::state::PacedOutcome::ResolvedImage,
            Some(id) if self.be.res.lazy.contains_key(&id) => crate::state::PacedOutcome::PacedMissing,
            _ => crate::state::PacedOutcome::FullFallback,
        };
        self.be.desc.paced_placed.insert(key, crate::state::PacedPlacedAnswer { id: pid, outcome });
    }

    /// Renderer-thread commit handler for [`slotprep::ChunkItem::PlacedDeferred`] (#233).
    ///
    /// Shares [`VulkanBackend::write_paced_missing_slot`] and
    /// [`VulkanBackend::write_placed_texture_slot`] with serial `try_write_serial_classified` and
    /// deduplicates repeated `(address, ResourceDesc)` pacing decisions within one Execute
    /// `index_slots` window. Returns `true` when answered on the fast/repeat path, or `false` when
    /// it fell through to full `slot_read_one` (counting one `fb_tex_miss` for the unique key).
    pub(super) fn commit_placed_deferred(
        &mut self,
        slot: &SlotRead,
        fidx: u32,
        key: (u64, [u32; 14]),
        id_hint: Option<u64>,
        first: u32,
        seq: u64,
    ) -> bool {
        let fast_idx = Some(fidx);
        let cached = self.be.desc.paced_placed.get(&key).copied();
        match cached {
            Some(crate::state::PacedPlacedAnswer {
                id: Some(pid),
                outcome: crate::state::PacedOutcome::PacedMissing,
            }) => {
                if let Some(cache) = self.be.write_paced_missing_slot(slot.addr, fast_idx, pid, first) {
                    if cache {
                        self.slot_cache.insert_at(slot.addr, fast_idx, slot.words);
                    } else {
                        self.forget_slots();
                    }
                    self.be.pf_count("slots: paced batch dedup (count only)");
                    return true;
                }
            }
            Some(crate::state::PacedPlacedAnswer {
                id: Some(_),
                outcome: crate::state::PacedOutcome::ResolvedImage,
            }) => {
                let classified = match crate::slotplan::classify_view(&self.table, slot.words) {
                    crate::slotplan::ResolvedPlan::PlacedTex { srv: true, address, resource, desc } => {
                        Some((address, *resource, *desc))
                    }
                    _ => None,
                };
                if let Some((address, resource, desc)) = classified {
                    let mut rest = [0u32; 14];
                    rest[..10].copy_from_slice(&desc);
                    if let Some(cache) = self.be.write_placed_texture_slot(slot.addr, fast_idx, false, &resource, &rest, address) {
                        if cache {
                            self.slot_cache.insert_at(slot.addr, fast_idx, slot.words);
                            self.cache_committed_placed_tex(slot.words, true, address, &resource, &desc);
                        } else {
                            self.forget_slots();
                        }
                        return true;
                    }
                }
            }
            Some(crate::state::PacedPlacedAnswer { outcome: crate::state::PacedOutcome::FullFallback, .. })
            | Some(crate::state::PacedPlacedAnswer { id: None, .. }) => {}
            None => {
                let pid = id_hint.or_else(|| self.be.res.placed_ids.get(&key).copied());
                if let Some(pid) = pid
                    && !self.be.res.targets_at.contains_key(&key.0)
                    && !self.be.res.images.contains_key(&pid)
                    && let Some(cache) = self.be.write_paced_missing_slot(slot.addr, fast_idx, pid, first)
                {
                    if cache {
                        self.slot_cache.insert_at(slot.addr, fast_idx, slot.words);
                    } else {
                        self.forget_slots();
                    }
                    self.be.desc.paced_placed.insert(
                        key,
                        crate::state::PacedPlacedAnswer {
                            id: Some(pid),
                            outcome: crate::state::PacedOutcome::PacedMissing,
                        },
                    );
                    return true;
                }
                if pid.is_some() {
                    let classified = match crate::slotplan::classify_view(&self.table, slot.words) {
                        crate::slotplan::ResolvedPlan::PlacedTex { srv: true, address, resource, desc } => {
                            Some((address, *resource, *desc))
                        }
                        _ => None,
                    };
                    if let Some((address, resource, desc)) = classified {
                        let mut rest = [0u32; 14];
                        rest[..10].copy_from_slice(&desc);
                        if let Some(cache) = self.be.write_placed_texture_slot(slot.addr, fast_idx, false, &resource, &rest, address) {
                            if cache {
                                self.slot_cache.insert_at(slot.addr, fast_idx, slot.words);
                                self.cache_committed_placed_tex(slot.words, true, address, &resource, &desc);
                            } else {
                                self.forget_slots();
                            }
                            self.record_paced_placed_outcome(key);
                            return true;
                        }
                    }
                }
            }
        }
        self.slot_read_one(slot, seq);
        self.record_paced_placed_outcome(key);
        false
    }
}

pub(super) fn should_cache_resolved(resolved: &Resolved) -> bool {
    matches!(resolved, Resolved::View(_) | Resolved::NotAView(_) | Resolved::Stale)
}

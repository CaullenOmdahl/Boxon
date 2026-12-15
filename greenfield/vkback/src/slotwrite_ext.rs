//! Resolved texture descriptor-slot commit, previous-SRV pinning across transient holds/refusals,
//! slot reset, stride zeroing, and null-descriptor binding helpers for [`crate::VulkanBackend`].
//!
//! Ownership & Threading: Mutates single-threaded renderer descriptor-slot tracking (`image_slots`,
//! `uav_image_slots`, `buffer_slots`, `slot_img`, `shown`, `slot_retry`) on `&mut VulkanBackend`.

use super::*;

impl VulkanBackend {
    /// Commits a pre-resolved `(image, view)` to descriptor slot `index` (`write_existing_texture_slot`
    /// and `live/slots.rs::ChunkItem::Tex`).
    // reason: one descriptor-slot commit; the arguments are the independent slot fields.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_resolved_texture_slot(
        &mut self,
        addr: u64,
        index: u32,
        srv: bool,
        resource: u64,
        image: vk::Image,
        view: vk::ImageView,
        clamped: bool,
        known_placed: bool,
    ) -> Option<bool> {
        // INVARIANT (#313): a real image UAV descriptor bind demotes a Phase 2 optimal-layout
        // target one-way to GENERAL before its storage descriptor is written.
        if !srv {
            self.demote_opt_layout_on_uav(resource);
        }
        let prev_had_img = self.desc.image_slots.contains(index);
        if !self.res.arena.is_fresh(image) {
            let index = self.begin_fast_slot_with_reset(addr, Some(index), false)?;
            self.desc.view_addr.remove(addr);
            if self.desc.buffer_slots.remove(index) {
                self.desc.stride_owed = Some(index);
                self.stride_zeros_owed();
            }
            if clamped {
                self.res.min_lod_views += 1;
            }
            self.finish_resolved_tex_write(addr, index, srv, prev_had_img, resource, image, view, known_placed, false);
            return Some(true);
        }
        let prev_srv = self.pin_prev_srv(index, srv);
        let Some(index) = self.begin_fast_slot_with_reset(addr, Some(index), false) else {
            self.unpin_prev_srv(prev_srv);
            return None;
        };
        self.desc.view_addr.remove(addr);
        if self.desc.buffer_slots.remove(index) {
            self.desc.stride_owed = Some(index);
            self.stride_zeros_owed();
        }
        if clamped {
            self.res.min_lod_views += 1;
        }
        let gpu_ordered = match self.hold_new_keep_prev(addr, index, Some(image), prev_srv, srv, resource) {
            crate::arena::HoldAction::Held => {
                self.unpin_prev_srv(prev_srv);
                if prev_srv.is_none() && prev_had_img && self.desc.image_slots.remove(index) {
                    self.slot_set(index, None);
                }
                self.pf_count("be:   hold_new held a new image's slot (count only)");
                self.end_fast_slot(addr);
                return Some(false);
            }
            crate::arena::HoldAction::GpuOrdered => true,
            crate::arena::HoldAction::Immediate => false,
        };
        self.unpin_prev_srv(prev_srv);
        self.finish_resolved_tex_write(addr, index, srv, prev_had_img, resource, image, view, known_placed, gpu_ordered);
        Some(true)
    }

    /// Fast path for placed texture SRV/UAV writes whose placed image already exists, and for
    /// the `index_slots` SRV writes that only repeat a pacing decision (#233). `None`: nothing was
    /// written and the full path (`write_slot`) does it. `Some(cache)`: written; `cache` says
    /// whether live may cache the slot's words.
    pub(crate) fn write_placed_texture_slot(
        &mut self,
        addr: u64,
        fast_idx: Option<u32>,
        unordered: bool,
        resource: &[u32; 14],
        rest: &[u32; 14],
        address: u64,
    ) -> Option<bool> {
        if address == 0 {
            return None;
        }
        let key_words = crate::slotplan::normalize_placed_key(resource);
        let alias = if self.res.targets_at.contains_key(&address) {
            crate::slotplan::parse_placed_desc(&key_words).and_then(|rd| self.alias_at(address, &rd))
        } else {
            None
        };
        let id = match alias {
            Some(aid) => aid,
            None => {
                let &pid = self.res.placed_ids.get(&(address, key_words))?;
                let first = crate::slotplan::placed_first_mip(!unordered, rest[..10].try_into().unwrap());
                let repeat = !unordered && self.desc.index_slots && self.live && watch_sh_tex_off(self.watch.is_some());
                // INVARIANT (#233): when no resident image exists, `held_from > first` must not
                // bypass `write_paced_missing_slot` into `write_paced_clamped_slot` (which would
                // return `None` and re-enter full `write_slot`). Resident lower-mip images still
                // route through `write_paced_clamped_slot`.
                if !self.res.images.contains_key(&pid) {
                    return if repeat { self.write_paced_missing_slot(addr, fast_idx, pid, first) } else { None };
                }
                if self.res.held_from.get(&pid).is_some_and(|&h| first < h) {
                    return if repeat { self.write_paced_clamped_slot(addr, fast_idx, pid, rest[..10].try_into().unwrap()) } else { None };
                }
                pid
            }
        };
        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
        let res = self.write_existing_texture_slot(addr, fast_idx, !unordered, id, desc, alias.is_none());
        if res.is_some() && !self.res.texw.paced_set.is_empty() {
            self.res.texw.paced_set.remove(&addr);
        }
        res
    }

    /// A further SRV slot of a placed texture that has no image and that the budget still refuses:
    /// what `write_slot` does for a paced slot, without resolving the view, parsing the
    /// description or asking for VRAM room again. `lazy` holds what the first refusal parsed.
    // INVARIANT (#233): parallel slotprep commit and serial slot_reads share this repeat helper;
    // return None whenever the full path would make an image (budget headroom, a tail fallback
    // #210, a lower first level, a source that went, or an image that appeared), preserve prev
    // SRV/null, queue only the current slot address in paced_buckets, and keep the
    // `Some(!has_valid_prev)` cache rule unchanged.
    pub(crate) fn write_paced_missing_slot(&mut self, addr: u64, fast_idx: Option<u32>, id: u64, first: u32) -> Option<bool> {
        if !self.desc.index_slots || !self.live || !watch_sh_tex_off(self.watch.is_some()) || self.res.images.contains_key(&id) {
            return None;
        }
        let &(rd, _) = self.res.lazy.get(&id)?;
        if !self.index_placed_defers(&rd, addr) || self.lazy_source_gone(id) {
            return None;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr))?;
        if index >= self.slot_cap() {
            return None;
        }
        let prev = self.pin_prev_srv(index, true);
        let has_valid_prev = prev.is_some_and(|p| !self.res.arena.is_fresh(p));
        let can_tail = self.res.texw.can_make_tail_fallback(self.res.frame_no);
        if crate::placed::tail_fallback_first(&rd, first, has_valid_prev, can_tail).is_some() {
            self.unpin_prev_srv(prev);
            return None;
        }
        if self.sync.precise && !self.sync.direct && self.sync.epoch_reads.contains(&addr) {
            self.sync.conflict = true;
        }
        self.desc.view_addr.remove(addr);
        self.slot_reset(index);
        if self.rtas.clear_structure_view(index) {
            self.write_as_slot(index, 0);
        }
        self.clear_structure_view_slot(index);
        self.slot_writes.0 += 1;
        self.note("texture paced (index_slots frame budget)", || format!("slot {addr:#x} {}x{}", rd.width, rd.height));
        self.keep_prev_srv_or_null(addr, index, true, prev);
        self.index_placed_pace(addr, id, &rd, has_valid_prev);
        self.unpin_prev_srv(prev);
        self.slot_exit(addr, Exit::Own("paced_buckets: written again by drain_paced_slots"));
        self.stride_zeros_owed();
        self.hot_counts.inc_write_view();
        self.pf_count("slots: paced repeat, no image (count only)");
        Some(!has_valid_prev)
    }

    /// A further SRV slot of a placed texture whose resident image lacks the levels the view starts
    /// at, while the budget refuses the upgrade: the clamped lower-mip view, as `hold_lower` and
    /// `write_slot` leave it, without resolving the view record again.
    // INVARIANT (#233, #210): the slot is queued in `paced_buckets` and its words leave live's cache,
    // so it upgrades when the budget allows; `held_from` and the resident image stay.
    fn write_paced_clamped_slot(&mut self, addr: u64, fast_idx: Option<u32>, id: u64, desc: &[u32; 10]) -> Option<bool> {
        let img = *self.res.images.get(&id)?;
        if !self.index_placed_over_budget_rd(&img.desc, addr) {
            return None;
        }
        let index = fast_idx.or_else(|| self.slot_index(addr))?;
        if index >= self.slot_cap() {
            return None;
        }
        let held = self.res.held_from.get(&id).copied().unwrap_or(0);
        let crate::slotplan::TexKeyPlan::Ready { image, depth, key, clamped_lod, transient_below_base: true } =
            crate::slotplan::resolve_tex_view_key(&img, true, desc, held, &self.res.life.partial_min_lod, self.d.min_lod, true)
        else {
            return None;
        };
        let view = self.view_for(key, depth, true).ok()?;
        self.commit_resolved_texture_slot(addr, index, true, id, image, view, clamped_lod, true)?;
        // The clamped lower-mip view is bound: the slot shows something while it waits (#283).
        self.index_placed_pace(addr, id, &img.desc, true);
        self.desc.uncache.push(addr);
        self.pf_count("slots: paced repeat, lower mips (count only)");
        Some(false)
    }

    /// What a slot write's exit asks for (`Exit::after`): the retry of a failure that can pass, the
    /// words out of live's cache, or nothing.
    pub(super) fn slot_exit(&mut self, addr: u64, exit: Exit) {
        match exit.after() {
            After::Retry => {
                self.desc.slot_retry.clock(self.res.frame_no);
                let tries = self.desc.slot_retry.failed(addr);
                self.note("slot left null for a cause that can pass (written again later)", || format!("{addr:#x} (try {tries})"));
                return;
            }
            After::Uncache => self.desc.uncache.push(addr),
            After::Keep | After::Other => {}
        }
        if !self.desc.slot_retry.is_empty()
            && let Some(tries) = self.desc.slot_retry.done(addr)
            && exit == Exit::Written
        {
            self.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
        }
        if !self.res.texw.paced_set.is_empty() && exit.after() == After::Keep {
            self.res.texw.paced_set.remove(&addr);
        }
    }

    /// A slot due to be written again (`take_retry_slots`) is not written after all: its words
    /// are no longer readable title memory, or Live leaves it null (`Live::stale_words`). Its
    /// retry is over; the title's next write of the slot is an ordinary one.
    pub fn retry_dropped(&mut self, addr: u64, why: &str) {
        self.desc.slot_retry.done(addr);
        self.note(why, || format!("{addr:#x}"));
    }

    /// Temporarily pins the previously shown SRV image at `index` across `slot_reset` so `hold_new`
    /// can keep it alive instead of flashing null when a replacement image isn't ready yet.
    #[inline]
    pub(super) fn pin_prev_srv(&mut self, index: u32, srv: bool) -> Option<vk::Image> {
        if !srv || !self.desc.image_slots.contains(index) || self.desc.uav_image_slots.contains(index) {
            return None;
        }
        let raw = self.res.shown.0.get(index as usize).copied().unwrap_or(0);
        if raw == 0 {
            return None;
        }
        *self.res.shown.1.entry(raw).or_insert(0) += 1;
        Some(<vk::Image as vk::Handle>::from_raw(raw))
    }

    /// Releases the temporary reference added by [`Self::pin_prev_srv`], retiring any
    /// superseded image once its final active slot pin drops to zero.
    #[inline]
    pub(super) fn unpin_prev_srv(&mut self, prev: Option<vk::Image>) {
        let Some(img) = prev else { return };
        let raw = vk::Handle::as_raw(img);
        if let Some(n) = self.res.shown.1.get_mut(&raw) {
            *n -= 1;
            if *n == 0 {
                self.res.shown.1.remove(&raw);
                if let Some((views, kept_img)) = self.res.kept_shown.remove(&raw) {
                    let ep = self.retire_epoch(); self.res.retired.push((ep, views, Some(kept_img)));
                }
            }
        }
    }

    /// Keeps `prev_srv` bound on `index` and uncaches `addr` when a placed or lazy SRV write is
    /// paced or refused (`#210`), falling back to [`Self::write_null_slot`] only when no valid
    /// non-fresh `prev_srv` exists. Mirrors [`Self::hold_new_keep_prev`] (`arena.rs:948-950`).
    #[inline]
    pub(super) fn keep_prev_srv_or_null(&mut self, addr: u64, index: u32, srv: bool, prev_srv: Option<vk::Image>) {
        // INVARIANT (#210): Preserve the previous non-fresh SRV descriptor across pacing or VRAM
        // refusal instead of flashing a transient null descriptor.
        if srv && let Some(prev) = prev_srv.filter(|&p| !self.res.arena.is_fresh(p)) {
            self.show_image(index, Some(prev));
            self.desc.uncache.push(addr);
        } else {
            self.write_null_slot(index);
        }
    }

    /// Before a slot is written (`write_view`): what it showed goes (its image, twin, copy of an
    /// unaligned view, stride table entries).
    pub(crate) fn slot_reset(&mut self, index: u32) {
        if self.desc.image_slots.remove(index) {
            self.desc.uav_image_slots.remove(index);
            self.slot_set(index, None);
            self.show_image(index, None);
        }
        if self.desc.read_hooks.remove(index) {
            self.desc.twin_slots.remove(&index);
            self.texback_slot(index, None);
            let ep = self.retire_epoch(); self.desc.exact.detach(index, ep);
        }
        self.stride_zeros_owed();
        if self.desc.buffer_slots.remove(index) {
            self.desc.stride_owed = Some(index);
        }
    }

    /// The zero stride entries `slot_reset` owes, unless `write_buffer` wrote the slot's own.
    pub(crate) fn stride_zeros_owed(&mut self) {
        let Some(index) = self.desc.stride_owed.take() else { return };
        if let Some(st) = self.desc.strides.as_ref().map(|b| b.buf) {
            self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
        }
    }

    /// Slot `index` shows `new` now (None: no evictable image).
    pub(crate) fn slot_set(&mut self, index: u32, new: Option<u64>) {
        if let Some(id) = new
            && self.res.slot_img.get(index as usize).copied().unwrap_or(0) == id
        {
            self.desc.image_slots.insert(index);
            if !self.desc.twins.is_empty() && self.has_twin(id) {
                self.desc.read_hooks.insert(index);
            }
            if self.res.texw.wake_deferred(id) && !self.desc.index_slots {
                self.refresh_dirty();
            }
            self.res.hot_assets.record_activation(id, self.res.frame_no);
            return;
        }
        let old = self.res.slot_img.get_mut(index as usize).map_or(0, std::mem::take);
        if old != 0
            && let Some(n) = self.res.naming.get_mut(&old)
        {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.res.naming.remove(&old);
                self.res.unnamed.insert(old, (std::time::Instant::now(), self.res.frame_no));
            }
        }
        if let Some(id) = new {
            if self.res.slot_img.len() <= index as usize {
                self.res.slot_img.resize(index as usize + 1, 0);
            }
            self.res.slot_img[index as usize] = id;
            self.desc.image_slots.insert(index);
            if !self.desc.twins.is_empty() && self.has_twin(id) {
                self.desc.read_hooks.insert(index);
            }
            let n = self.res.naming.entry(id).or_insert(0);
            *n += 1;
            let naming = *n as usize;
            let slots = self.res.img_slots.entry(id).or_default();
            slots.push(index);
            if slots.len() > 2 * naming + 16 {
                let img = &self.res.slot_img;
                slots.retain(|&s| img.get(s as usize) == Some(&id));
                slots.sort_unstable();
                slots.dedup();
            }
            self.res.unnamed.remove(&id);
            self.res.hot_assets.record_activation(id, self.res.frame_no);
            if self.res.texw.wake_deferred(id) && !self.desc.index_slots {
                self.refresh_dirty();
            }
        }
    }

    /// Null descriptors at a shader-visible slot, in every binding it can be read through (and its
    /// raw twin).
    pub(crate) fn write_null_slot(&mut self, index: u32) {
        self.desc.uav_image_slots.remove(index);
        self.texback_slot(index, None);
        if self.desc.image_slots.contains(index) {
            self.show_image(index, None);
        }
        if self.desc.read_hooks.remove(index) {
            self.desc.twin_slots.remove(&index);
            if !self.desc.exact.is_empty() {
                let ep = self.retire_epoch(); self.desc.exact.detach(index, ep);
            }
        }
        let zero_stride = self.desc.stride_owed == Some(index) && self.desc.strides.is_some();
        if zero_stride {
            self.desc.stride_owed = None;
        }
        let need_null = u64::from(index) >= SLOT_STRIDES_COUNT || self.desc.non_null_slots.remove(index);
        if need_null {
            self.desc_job(descjob::Job::Null { index, zero_stride, clear_img: true });
        } else if zero_stride
            && let Some(st) = self.desc.strides.as_ref().map(|b| b.buf)
        {
            self.queue_write(st, u64::from(index) * 4, &0u32.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
        }
    }
}

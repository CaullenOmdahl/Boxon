//! Live: keeping the textures filled from title memory up to date. The write watch's upkeep
//! (`watch_texture`, `gpu_wrote`, `title_written`) and the refills: `refresh_dirty` for the
//! textures the watch marked (and those whose last refill was refused, `TexWatch::refused`), and
//! `used_now` for a single-ID forced refill before a copy reads it, both sharing
//! `refresh_one_id`. Moved out of lib.rs (AGENTS.md rule 4) with the fix of audit A1.

use crate::*;

impl VulkanBackend {
    /// Live: from now on, `id` is filled again when the PE side reports its memory written. Not
    /// render targets, depth or UAV textures: the GPU writes those, so their host image is what
    /// counts and a fill from title memory would undo it (trigger (c): GPU writes need no fill).
    pub(crate) fn watch_texture(&mut self, id: u64, img: &Img, info: &frame::texture::TextureInfo, pieces: Vec<(u64, u64)>) {
        const GPU_WRITTEN: u32 = 1 | 2 | 4;
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { return };
        if img.desc.flags & GPU_WRITTEN != 0 {
            return;
        }
        self.res.texw.add(id, (address, tiled_bytes), pieces);
        self.res.texw.publish();
    }

    /// Live: the GPU wrote `id` (a copy into it): its host image is the contents from now on.
    pub(crate) fn gpu_wrote(&mut self, id: u64) {
        if self.res.texw.watched(id) {
            self.res.texw.remove(id);
            self.res.texw.publish();
            self.res.tex_keys.remove(&id);
        }
    }

    /// Live: the PE side reports title memory written (`boxrec::event::WRITTEN`): the watched
    /// textures there are dirty and are filled again at the next [`Self::refresh_dirty`].
    pub fn title_written(&mut self, ranges: &[(u64, u64)]) {
        self.gap_reports(ranges);
        let tm = self.tm.as_ref();
        // By backing address, not `locate`'s device address: in sparse-window mode that is one per view, so a
        // DirectStorage write through the pool window never matched the texture's own view (vk50: blocks of
        // streamed textures stayed as the recycled pages' old contents).
        let spent = std::cell::Cell::new(std::time::Duration::ZERO);
        // INVARIANT (#486): Any title write/remap hitting a watched placed texture invalidates its
        // per-id activation score so same-VA/same-desc overwrites start cold until fingerprinted.
        let hot = &mut self.res.hot_assets;
        let has_hot = !hot.is_empty();
        self.res.texw.written_notify(
            ranges,
            |a| {
                let t0 = crate::tick::Tick::now();
                let r = tm.and_then(|t| t.backing(a));
                spent.set(spent.get() + crate::tick::Stamp::since(&t0));
                r
            },
            |id| {
                if has_hot {
                    hot.invalidate_id(id);
                }
            },
        );
        self.pf_add("tex:  of which backing lookups (umem state lock)", spent.get());
        // INVARIANT (#312): a CPU/remap/DirectStorage write evicts every mirror over the written
        // pages (matched by title page and by backing page alike) and queues their slots so
        // `Live::forget_slots` + `Live::retry_slot_reads` rebind them before the next Execute.
        if let Some(sh) = &self.srvshadow {
            let n = sh.title_written(ranges, |a| tm.and_then(|t| t.backing(a)));
            if n > 0 {
                self.srv_shadow_retry_slots();
            }
        }
    }

    /// A GPU write to `[addr, addr + len)` (#312): `srvshadow` marks the pages and evicts the
    /// mirrors over them, queuing evicted slots immediately into `desc.uncache`/`desc.retry_slots`.
    pub(crate) fn shadow_gpu_written(&mut self, addr: u64, len: u64) {
        let evicted = self.srvshadow.as_ref().map_or(0, |sh| sh.gpu_written(addr, len));
        if evicted > 0 {
            self.srv_shadow_retry_slots();
        }
    }

    /// Moves the shadow cache's evicted slot indices into `desc.uncache`/`desc.retry_slots` as guest
    /// slot addresses (#312), deduplicated.
    pub(crate) fn srv_shadow_retry_slots(&mut self) {
        let Some(sh) = &self.srvshadow else { return };
        let slots = sh.take_retry_slots();
        if slots.is_empty() {
            return;
        }
        // INVARIANT (#231): Avoid O(N^2) Vec::contains when a streaming burst evicts many slots.
        let mut existing: Option<crate::fx::HashSet<u64>> = (slots.len() > 8 || self.desc.retry_slots.len() > 32)
            .then(|| self.desc.retry_slots.iter().copied().collect());
        for index in slots {
            let Some(addr) = srvshadow::SrvShadowCache::slot_addr(&self.desc.view_heaps, index) else { continue };
            let dup = match existing.as_mut() {
                Some(set) => !set.insert(addr),
                None => self.desc.retry_slots.contains(&addr),
            };
            if dup {
                continue;
            }
            self.desc.uncache.push(addr);
            self.desc.retry_slots.push(addr);
        }
    }

    /// A copy read `id`: idle from now on, not since its last slot went, and refills `id` alone
    /// as forced (`is_forced = true`) if it was deferred or dirty, without draining unrelated IDs
    /// from `texw.dirty`.
    pub(crate) fn used_now(&mut self, id: u64) {
        self.res.life.partial_copied += u64::from(self.res.texw.is_partial(id));
        if let Some(u) = self.res.unnamed.get_mut(&id) {
            *u = (std::time::Instant::now(), self.res.frame_no);
        }
        if self.res.tex.is_none() {
            if self.res.texw.wake_deferred(id) || self.res.texw.dirty.contains(&id) {
                self.res.texw.forced.insert(id);
            }
            return;
        }
        // INVARIANT (#199): Always run `dirty.remove(&id)` even when `wake_deferred(id)` is true
        // (because `wake_deferred` moves `id` from `deferred` into `dirty`); short-circuiting would
        // leave `id` queued for a redundant refill in the next `refresh_dirty`, while calling
        // `refresh_dirty` directly would drain unrelated `texw.dirty` IDs mid-pass.
        let woken = self.res.texw.wake_deferred(id);
        let was_dirty = self.res.texw.dirty.remove(&id);
        if woken || was_dirty {
            self.res.texw.forced.remove(&id);
            let (mut temps, mut work) = (vec![], vec![]);
            let prev_in_refresh = self.res.texw.in_refresh;
            self.res.texw.in_refresh = true;
            if !self.refresh_one_id(id, true, &mut temps, &mut work) {
                self.note("texture refills put off: the fill ring is full (the rest of the list at the next refresh)", || format!("{id:#x}, 0 more"));
            }
            self.res.texw.in_refresh = prev_in_refresh;
            if !work.is_empty() || !temps.is_empty() {
                let t1 = crate::tick::Tick::now();
                self.record_fills(&mut work, &mut temps);
                self.pf("tex:  of which record (setup work, its flushes)", t1);
            }
            self.res.texw.publish();
        }
    }

    /// Refills a single dirty texture `id` into `temps`/`work`. Returns `false` if the GPU fill
    /// ring was full (`fill::Prepared::Busy`), in which case `id` is re-queued into `texw.dirty`
    /// (and `texw.forced` when `is_forced`) for the next refresh.
    fn refresh_one_id(&mut self, id: u64, is_forced: bool, temps: &mut Vec<Buf>, work: &mut Vec<FillWork>) -> bool {
        let (Some(img), Some(&(k, old))) = (self.res.images.get(&id).copied(), self.res.tex_keys.get(&id)) else {
            self.res.texw.remove(id);
            return true;
        };
        if old == GPU_UNFILLED {
            // Its first fill was refused for now: the whole first fill again (`upload`: the
            // provider's description, the levels held, the watch). Refused again, it keeps
            // its place in the retries; anything else that leaves it without a key ends them.
            self.res.tex_keys.remove(&id);
            let r = self.upload(id, &img, Some(k));
            if let Err(e) = r {
                self.note("texture first fill failed at a retry (tried again later)", || format!("{id:#x}: {e}"));
                self.res.tex_keys.insert(id, (k, GPU_UNFILLED));
                self.res.texw.refused(id);
            } else if self.tex_filled(id) {
                self.res.refreshed.0 += 1;
                self.res.texw.refresh_bytes += crate::img_bytes(&img);
                self.note("texture filled at a retry of its first fill (its memory was not all there before)", || format!("{id:#x}"));
            } else if !self.res.tex_keys.contains_key(&id) {
                self.res.texw.remove(id);
            }
            return true;
        }
        // GPU-filled: the description is kept from the first fill (no provider call), shared, not
        // copied (a deep clone of its subresources per refresh before).
        let kept = if old == GPU_FILLED { self.res.fill_info.get(&id).cloned() } else { None };
        // A partly filled texture due by time alone: read again only if more of its memory is mapped now.
        let timer = self.res.texw.by_timer(id);
        if !is_forced && !timer && self.res.life.last_refreshed_frame.get(&id) == Some(&self.res.frame_no) {
            self.res.texw.next_frame_dirty.insert(id);
            return true;
        }
        if let (true, Some(info)) = (timer, kept.as_ref()) {
            let held = self.tm.as_ref().map_or(0, |t| t.backing_held(fill::address_of(info), fill::tiled_of(info)).iter().map(|r| r.1).sum());
            if self.res.texw.partial_unchanged(id, held) {
                return true;
            }
        }
        let got = match kept {
            Some(info) => Some((info, None)),
            None => {
                let t1 = crate::tick::Tick::now();
                let r = (self.res.tex.as_mut().unwrap())(&k);
                self.pf("tex:  of which provider (description, CPU detile)", t1);
                r.map(|(i, d)| (std::sync::Arc::new(i), d))
            }
        };
        let mut busy = false;
        match got {
            Some((info, None)) if old == GPU_FILLED => {
                let t1 = crate::tick::Tick::now();
                let prepared = self.gpu_fill_prepare(&img, &info, Some(id), temps, work, true, true);
                self.pf("tex:  of which fill prepare (runs, buffers)", t1);
                match prepared {
                    Ok(fill::Prepared::Yes) => {
                        self.res.life.last_refreshed_frame.insert(id, self.res.frame_no);
                        self.res.refreshed.0 += 1;
                        self.res.refreshed.1 += info.contents_bytes;
                        self.res.texw.refresh_bytes += info.contents_bytes;
                        let t1 = crate::tick::Tick::now();
                        let (held, partial) = match work.last() {
                            Some(w) => {
                                let held: u64 = w.pieces.iter().map(|r| r.1).sum();
                                self.res.texw.set_dev_slice(id, &w.pieces);
                                (held, w.partial)
                            }
                            None => {
                                self.res.texw.set_dev(id, Vec::new());
                                (0, false)
                            }
                        };
                        self.pf("tex:  of which watch upkeep (set_dev)", t1);
                        if partial {
                            let named = self.res.naming.contains_key(&id);
                            self.res.texw.partial(id, held, named);
                        } else {
                            self.res.texw.partial_complete(id, timer);
                            self.refill_recovered(id);
                        }
                    }
                    // Not now: it keeps the contents of its last fill and stays on the list
                    // (`TexWatch::refused`, tried again by `backoff`'s rule). The watch follows
                    // the mapping as it is now, so a write through the pool window finds the
                    // texture after a remapping (matched by backing address).
                    // The fill ring is full: this one and the rest of the list stay dirty for the next
                    // call (the GPU frees the ring meanwhile); they keep their last contents.
                    Ok(fill::Prepared::Busy) => {
                        self.res.texw.dirty.insert(id);
                        if is_forced {
                            self.res.texw.forced.insert(id);
                        }
                        busy = true;
                    }
                    Ok(fill::Prepared::NotNow(held)) => {
                        self.res.texw.set_dev(id, held);
                        self.res.texw.stale_mark(id, crate::texwatch::Stale::Old);
                        let what = "texture refill put off: none of its memory is mapped (streamed out; the last fill kept, tried again later)";
                        self.refill_refused(id, what);
                    }
                    // For good: a texture filled once whose shape the pass no longer takes cannot
                    // happen by reading (the shape is the kept description's); counted if it does.
                    Ok(fill::Prepared::Never) => self.note("texture refill refused for good (stale, no retry)", || format!("{id:#x}")),
                    Err(e) => {
                        self.note("texture refill failed: a buffer could not be made (tried again later)", || format!("{id:#x}: {e}"));
                        self.res.texw.refused(id);
                    }
                }
                if work.len() >= 64 || !temps.is_empty() {
                    let t1 = crate::tick::Tick::now();
                    self.record_fills(work, temps);
                    self.pf("tex:  of which record (setup work, its flushes)", t1);
                }
            }
            Some((info, Some(data))) => {
                // The key (the contents' hash) only once the upload is recorded: a failed
                // upload leaves the texture as it was, to be tried again. Mid-frame refreshes pass
                // `fresh_image = false` because the image may be in-flight on GPU queues (#224).
                match self.upload_info(&img, &info, &data, false) {
                    Ok(()) => {
                        self.res.tex_keys.insert(id, (k, hash_bytes(&data)));
                        self.res.refreshed.0 += 1;
                        self.res.refreshed.1 += data.len() as u64;
                        self.res.texw.refresh_bytes += data.len() as u64;
                        self.refill_recovered(id);
                    }
                    Err(e) => {
                        self.note("texture refresh upload failed (tried again later)", || format!("{id:#x}: {e}"));
                        self.res.texw.refused(id);
                    }
                }
            }
            // The provider has no contents for it now (its memory is not readable, or it gives
            // a description without bytes for a texture the CPU detiled before): stale, tried again.
            _ => self.refill_refused(id, "texture refresh without contents from the provider: stale (tried again later)"),
        }
        !busy
    }

    /// Live: fills the dirty textures again, all of them into the setup command buffer (which goes
    /// ahead of the next batch: no submission or wait of their own). Called before each Execute's
    /// lists and at presents.
    pub fn refresh_dirty(&mut self) {
        let (byte_limit, limit_us) = crate::texwatch::refresh_limits();
        self.res.texw.refresh_begin_frame(self.res.frame_no);
        // The refused refills whose next try is due (`backoff`) are dirty again.
        self.res.texw.tick(self.res.frame_no);
        if self.res.texw.dirty.is_empty() || self.res.tex.is_none() {
            return;
        }
        // Forced IDs (woken by `used_now` before a copy reads them) always go first and ignore
        // the remaining per-present budget so copy sources are never stale.
        // INVARIANT (#210): Among normal dirty textures, prioritize actively shown on-screen
        // textures (`self.shown.1`, smaller/tail textures first) ahead of `naming`-only off-screen
        // textures so camera-cut detile budget sharpens visible surfaces first.
        let (mut active, mut shown_small, mut shown_large, mut unshown) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for id in self.res.texw.take_dirty() {
            if self.res.texw.forced.remove(&id) {
                active.push((id, true));
            } else if self.res.naming.contains_key(&id) {
                let is_shown = self
                    .res
                    .images
                    .get(&id)
                    .is_some_and(|img| self.res.shown.1.contains_key(&vk::Handle::as_raw(img.image)));
                if is_shown {
                    let small = self
                        .res
                        .fill_info
                        .get(&id)
                        .is_some_and(|info| info.contents_bytes <= (256 << 10));
                    if small {
                        shown_small.push((id, false));
                    } else {
                        shown_large.push((id, false));
                    }
                } else {
                    unshown.push((id, false));
                }
            } else {
                self.res.texw.deferred.insert(id);
            }
        }
        active.extend(shown_small);
        active.extend(shown_large);
        active.extend(unshown);
        if active.is_empty() {
            return;
        }
        // Bounded per present (`VKB_REFRESH_MS`, default 4 ms of recording, and `VKB_REFRESH_MB`,
        // default 64 MiB): the renderer thread also answers the title's fences; what is left stays
        // dirty for the next present.
        let t0 = crate::tick::Tick::now();
        let (mut temps, mut work) = (vec![], vec![]);
        self.res.texw.in_refresh = true;
        let mut ids = active.into_iter();
        while let Some((id, is_forced)) = ids.next() {
            if !is_forced && self.res.texw.refresh_over_budget_with(self.res.frame_no, t0.elapsed().as_micros() as u64, byte_limit, limit_us) {
                self.res.texw.dirty.insert(id);
                self.res.texw.dirty.extend(ids.map(|(i, _)| i));
                break;
            }
            if !self.refresh_one_id(id, is_forced, &mut temps, &mut work) {
                self.note("texture refills put off: the fill ring is full (the rest of the list at the next refresh)", || format!("{id:#x}, {} more", ids.len()));
                for (rest_id, rest_forced) in ids.by_ref() {
                    self.res.texw.dirty.insert(rest_id);
                    if rest_forced {
                        self.res.texw.forced.insert(rest_id);
                    }
                }
                break;
            }
        }
        self.res.texw.in_refresh = false;
        if !work.is_empty() || !temps.is_empty() {
            let t1 = crate::tick::Tick::now();
            self.record_fills(&mut work, &mut temps);
            self.pf("tex:  of which record (setup work, its flushes)", t1);
        }
        self.res.texw.refresh_us = self.res.texw.refresh_us.saturating_add(t0.elapsed().as_micros() as u64);
        self.res.texw.publish();
        self.pf("tex: refresh dirty (recorded, no wait)", t0);
    }

    /// A refill of `id` was refused for a cause that can pass: counted under `what` with how often
    /// it has failed in a row, and tried again later (`TexWatch::refused`).
    fn refill_refused(&mut self, id: u64, what: &str) {
        let tries = self.res.texw.refused(id);
        self.note(what, || format!("{id:#x} (try {tries})"));
    }

    /// A refill of `id` worked: if earlier ones were refused, that is over (counted: the audit's
    /// question whether a refused refill ever succeeds later).
    fn refill_recovered(&mut self, id: u64) {
        if let Some(tries) = self.res.texw.filled(id) {
            self.note("texture refilled after refusals (its memory is all there again)", || format!("{id:#x} after {tries} refused"));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::texwatch::TexWatch;

    #[test]
    fn single_id_removal_leaves_unrelated_dirty_ids_queued_for_refresh_dirty() {
        let mut texw = TexWatch::default();
        texw.add(10, (0x10_0000, 0x1_0000), vec![]);
        texw.add(20, (0x20_0000, 0x1_0000), vec![]);
        texw.add(30, (0x30_0000, 0x1_0000), vec![]);
        texw.add(40, (0x40_0000, 0x1_0000), vec![]);
        texw.dirty.extend([10, 20, 30]);
        texw.deferred.insert(40);

        // Single-ID used_now path for a dirty target removes only `target` from `dirty`.
        let target = 20;
        let woken = texw.wake_deferred(target);
        let removed = texw.dirty.remove(&target);
        assert!(!woken);
        assert!(removed);
        assert!(!texw.dirty.contains(&target));
        assert_eq!(texw.dirty.iter().copied().collect::<Vec<_>>(), vec![10, 30]);

        // Single-ID used_now path for a deferred target must also remove it from `dirty` after
        // `wake_deferred` inserts it, leaving unrelated dirty IDs intact for `refresh_dirty`.
        let deferred_target = 40;
        let woken_def = texw.wake_deferred(deferred_target);
        let removed_def = texw.dirty.remove(&deferred_target);
        assert!(woken_def);
        assert!(removed_def);
        assert!(!texw.deferred.contains(&deferred_target));
        assert!(!texw.dirty.contains(&deferred_target));
        assert_eq!(texw.take_dirty(), vec![10, 30]);
    }
}

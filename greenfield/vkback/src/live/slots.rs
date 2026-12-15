//! Live's slot reads (`SlotRead`s an Execute or a list call brings): the slot cache, the resolve and
//! `write_view`. Moved out of live.rs (AGENTS.md
//! rule 4).

use super::*;

const PARALLEL_SLOTS_MIN: usize = 512;
const MAX_PREP_THREADS: usize = 8;
const MAX_PREP_WORKERS: usize = MAX_PREP_THREADS - 1;

/// Canonical sentinel stored in `SlotCache` for any non-view descriptor (`words[0] != VIEW_TAG`).
/// Must be non-zero (`!= [0; 3]`, which `Paged::pages` reserves for unset slots) and distinct from `VIEW_TAG`.
const NON_VIEW_WORDS: [u32; 3] = [1, 0, 0];
const _: () = assert!(frame::views::VIEW_TAG != 1);

#[inline(always)]
pub(super) fn cache_words_for(words: [u32; 3]) -> [u32; 3] {
    if words[0] == frame::views::VIEW_TAG { words } else { NON_VIEW_WORDS }
}

#[path = "slotprep.rs"]
mod slotprep;
use slotprep::*;
#[path = "slots_serial.rs"]
mod slots_serial;
#[cfg(test)]
use slots_serial::should_cache_resolved;

#[inline]
fn record_superseded_slots(
    slot_cache: &mut crate::slotcache::SlotCache,
    stale_words: &mut HashMap<u64, [u32; 3]>,
    stale_gen: &mut u64,
    superseded: &mut Vec<u64>,
    uncache: &mut Vec<u64>,
) {
    if superseded.is_empty() && uncache.is_empty() {
        return;
    }
    // (Those first: their words are read from the cache.)
    for a in superseded.drain(..) {
        let words = slot_cache.get(a);
        if words[0] == frame::views::VIEW_TAG {
            stale_words.insert(a, words);
            *stale_gen = stale_gen.wrapping_add(1);
            slot_cache.remove(a);
        }
    }
    for a in uncache.drain(..) {
        slot_cache.remove(a);
    }
}

#[inline]
fn commit_invalidated(stale_gen0: u64, stale_gen: u64, base_rep0: u64, base_replaced: u64) -> bool {
    stale_gen != stale_gen0 || base_replaced != base_rep0
}

impl Live {
    #[inline]
    fn drain_unmapped_view_heaps(&mut self) {
        if !self.be.desc.unmapped_view_heaps.is_empty() {
            for (s, e) in self.be.desc.unmapped_view_heaps.drain(..) {
                self.slot_cache.clear_range(s, e);
                if !self.stale_words.is_empty() {
                    self.stale_words.retain(|&a, _| a < s || a >= e);
                }
            }
        }
    }

    #[inline]
    pub(super) fn sync_fast_view_heaps(&mut self) {
        self.drain_unmapped_view_heaps();
        self.slot_cache.set_fast_heaps(&self.be.desc.view_heaps);
    }

    /// The slots the backend did not write as their words say leave the cache (`uncache`); those
    /// nulled by a supersede leave it too and their words are remembered (`stale_words`).
    #[inline]
    pub(super) fn forget_slots(&mut self) {
        self.drain_unmapped_view_heaps();
        record_superseded_slots(
            &mut self.slot_cache,
            &mut self.stale_words,
            &mut self.stale_gen,
            &mut self.be.desc.superseded,
            &mut self.be.desc.uncache,
        );
    }

    /// The slots to write again at this Execute, with the words title memory holds now: those
    /// refused for want of texture room now there is room, those held back for a new image, and
    /// those left null for a cause that can pass whose retry is due
    /// (`VulkanBackend::take_retry_slots`).
    pub(super) fn retry_slot_reads(&mut self) -> Vec<SlotRead> {
        let retry = self
            .be
            .take_retry_slots()
            .into_iter()
            .filter_map(|addr| {
                let mut b = [0u8; 12];
                if !peek_small(addr, &mut b) {
                    // Counted (rule 5; dropped without a word until 2026-11-28).
                    self.be.retry_dropped(addr, "slot to write again is no longer readable title memory (left as it is)");
                    return None;
                }
                let words: [u32; 3] = std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()));
                let gone_res = match self.table.resolve_ref(words) {
                    frame::views::ResolvedRef::Borrowed(
                        frame::views::View::Shader { resource, .. }
                        | frame::views::View::Unordered { resource, .. },
                    ) if *resource != 0 => Some(*resource),
                    _ => None,
                };
                if gone_res.is_some_and(|res| self.objects.latest(res).is_some_and(|o| o.gone.is_some())) {
                    self.be.retry_dropped(addr, "slot to write again names a destroyed resource (left as it is)");
                    return None;
                }
                Some(SlotRead { addr, words })
            })
            .collect();
        // (The retries that came due are uncached by `take_retry_slots`: out of the cache before
        // they are read, or the read is a cache hit and writes nothing.)
        self.forget_slots();
        retry
    }

    pub(super) fn slot_reads(&mut self, slots: &[SlotRead], seq: u64) {
        self.slot_reads_coalesced(slots, seq, false);
    }

    pub(super) fn slot_reads_coalesced(&mut self, slots: &[SlotRead], seq: u64, pre_coalesced: bool) {
        if slots.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        // Latency trace: the split of a slot read pass that made images (`imgbatch`, image-create).
        let before = (crate::lat::on() && self.be.desc.index_slots).then(|| (self.be.prof_snap(), crate::lat::thread_usage()));
        self.slot_reads_inner(slots, seq, pre_coalesced);
        if let Some((snap, use0)) = before {
            let wall = t0.elapsed();
            crate::lat::split_line("imgbatch", "be:  of which placed image creation (write_view)", 20, slots.len(), &snap, &self.be.prof_snap(), wall, use0);
        }
        // (Two labels: the slots an Execute brings, picked by index, are most of the writes.)
        self.be.pf(if self.be.desc.index_slots { "live: slot_reads at Execute (index slots)" } else { "live: slot_reads in lists (resolve, cache, write_view)" }, t0);
    }

    fn slot_reads_inner(&mut self, slots: &[SlotRead], seq: u64, pre_coalesced: bool) {
        thread_local! {
            static PREP_CHUNKS: std::cell::RefCell<Vec<slotprep::ChunkOut>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        self.ev_counts[4] += slots.len() as u64;
        if self.trace.is_none() && self.be.sync.direct {
            self.sync_fast_view_heaps();
            if slots.len() >= PARALLEL_SLOTS_MIN
                && self.be.live
                && self.be.watch.is_none()
                && self.be.desc.slot_dbg.is_empty()
            {
                thread_local! {
                    static COALESCED: std::cell::RefCell<Vec<SlotRead>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let mut use_coalesced = false;
                let mut active_slots = slots;
                static AVAIL_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let avail = *AVAIL_THREADS.get_or_init(|| {
                    // INVARIANT (#268): the placed domain's CPUs when `BOXON_CCD` is active (see slotprep.rs).
                    ccd::parallelism(ccd::Group::Renderer)
                        .unwrap_or(MAX_PREP_THREADS)
                        .clamp(2, MAX_PREP_THREADS)
                });
                let fast_aside = self.be.can_fast_aside_buf();
                self.be.stride_zeros_owed();
                let watch_sh_tex_off = crate::slotplan::watch_sh_tex_off(self.be.watch.is_some());
                let sampler_epoch = crate::config_overlay::sampler_epoch();
                let sampler_epoch_ok = self.be.desc.sampler_epoch == sampler_epoch;
                let counts = crate::desc_counts(self.be.cfg.heap_slots);
                let run_prep = |me: &Self, s: &[SlotRead], chunks: &mut Vec<slotprep::ChunkOut>| -> (usize, usize) {
                    let threads = (s.len() / 1024).clamp(2, avail);
                    let tp = crate::tick::Tick::now();
                    let snap = SlotPrepSnap {
                        slot_cache: me.slot_cache.snap(),
                        stale_words: &me.stale_words,
                        table: &me.table,
                        view_heaps: &me.be.desc.view_heaps,
                        buffers: &me.be.res.buffers,
                        gone_ids: &me.be.res.gone_ids,
                        known: &me.known,
                        placed_ids: &me.be.res.placed_ids,
                        placed_keys: &me.be.res.placed_keys,
                        tex_keys: &me.be.res.tex_keys,
                        targets_at: &me.be.res.targets_at,
                        held_from: &me.be.res.held_from,
                        images: &me.be.res.images,
                        views: &me.be.res.views,
                        nulls: &me.be.res.nulls,
                        partial_min_lod: &me.be.res.life.partial_min_lod,
                        read_hooks: &me.be.desc.read_hooks,
                        image_slots: &me.be.desc.image_slots,
                        uav_image_slots: &me.be.desc.uav_image_slots,
                        non_null_slots: &me.be.desc.non_null_slots,
                        buffer_slots: &me.be.desc.buffer_slots,
                        instance: Some(&me.be.d.instance),
                        phys: me.be.d.phys,
                        heap_slots: me.be.slot_cap(),
                        strides_cap: me.be.desc.non_null_slots.bit_cap(),
                        slot_cache_fast_len: me.slot_cache.fast_len(),
                        view_addr_fast_len: me.be.desc.view_addr.fast_len(),
                        bits_words_len: me.be.desc.buffer_slots.words_len().min(me.be.desc.non_null_slots.words_len()).min(me.be.desc.image_slots.words_len()).min(me.be.desc.uav_image_slots.words_len()),
                        retry_bloom: me.be.desc.slot_retry.bloom_snapshot(),
                        sample_nav: me.be.hot_counts.not_a_view_sampling(),
                        sample_az: me.be.hot_counts.addr_zero_sampling(),
                        stride_owed_none: me.be.desc.stride_owed.is_none(),
                        view_align: me.be.view_align(),
                        texel_align: me.be.texel_align(),
                        fast_aside,
                        has_strides: me.be.desc.strides.is_some(),
                        index_slots: me.be.desc.index_slots,
                        min_lod_supported: me.be.d.min_lod,
                        watch_sh_tex_off,
                        fresh_images: me.be.res.arena.fresh_images(),
                        img_blobs: &me.be.desc.img_blobs,
                        slot_img: &me.be.res.slot_img,
                        shown0: &me.be.res.shown.0,
                        desc_boff: [me.be.desc.boff.first().copied().unwrap_or(0), me.be.desc.boff.get(1).copied().unwrap_or(0)],
                        desc_dsz: [me.be.desc.dsz[0], me.be.desc.dsz[1]],
                        desc_cnt: [counts[0], counts[1]],
                        paced_set: &me.be.res.texw.paced_set,
                        structure_views: me.be.rtas.structure_views_map(),
                        sampler_cache: &me.be.desc.sampler_cache,
                        sampler_heaps: &me.be.desc.heaps,
                        sampler_size: me.be.desc.sampler_size,
                        view_cache: &me.be.desc.view_cache,
                        tex_epoch: me.be.desc.tex_epoch,
                        sampler_epoch,
                        sampler_epoch_ok,
                        pacing: Some(crate::slotplan::PacingSnap {
                            lazy: &me.be.res.lazy,
                            texw: &me.be.res.texw,
                            frame_no: me.be.res.frame_no,
                            index_slots: me.be.desc.index_slots,
                            watch_sh_tex_off,
                        }),
                    };
                    let n_chunks = prepare_slots_parallel_into(&snap, s, threads, chunks);
                    me.be.pf("slots: parallel prep", tp);
                    (n_chunks, threads)
                };
                let mut chunks = PREP_CHUNKS.with(|c| std::mem::take(&mut *c.borrow_mut()));
                let (mut n_chunks, mut threads) = run_prep(self, active_slots, &mut chunks);
                let mut all_sorted_unique = chunks[..n_chunks].iter().all(|c| c.sorted_unique);
                if all_sorted_unique {
                    for w in chunks[..n_chunks].windows(2) {
                        if w[0].last_addr >= w[1].first_addr {
                            all_sorted_unique = false;
                            break;
                        }
                    }
                }
                let no_deduped = chunks[..n_chunks].iter().all(|c| !c.has_deduped);
                let mut can_commit = (pre_coalesced && no_deduped) || all_sorted_unique || !has_duplicates_or_deduped(active_slots);
                let mut coalesced_buf = Vec::new();
                if !can_commit && self.be.desc.index_slots {
                    coalesced_buf = COALESCED.with(|c| std::mem::take(&mut *c.borrow_mut()));
                    if coalesce_unique_slots(active_slots, &mut coalesced_buf) && coalesced_buf.len() >= PARALLEL_SLOTS_MIN {
                        use_coalesced = true;
                        active_slots = &coalesced_buf;
                        (n_chunks, threads) = run_prep(self, active_slots, &mut chunks);
                        can_commit = true;
                    }
                }
                if can_commit {
                    // INVARIANT (#197): `active_slots` is already duplicate/dedup-free, so on
                    // mid-chunk `commit_invalidated` any remaining sub-slice `&rem[next..]` is
                    // safe to re-prepare in parallel with a refreshed `SlotPrepSnap`, bounded by
                    // `MAX_COMMIT_BAIL_RETRIES` before serial fallback.
                    let mut rem = active_slots;
                    let mut retries = 0usize;
                    loop {
                        let tc = crate::tick::Tick::now();
                        let bailed_at = self.commit_prepared_chunks(rem, &mut chunks[..n_chunks], threads, seq);
                        self.be.pf("slots: parallel commit", tc);
                        let Some(next) = bailed_at.filter(|&n| n < rem.len()) else {
                            break;
                        };
                        rem = &rem[next..];
                        match next_bail_action(rem.len(), retries) {
                            BailAction::ReParallel => {
                                retries += 1;
                                self.be.pf_count("slots: commit: bail_reparallel (count only)");
                                (n_chunks, threads) = run_prep(self, rem, &mut chunks);
                            }
                            BailAction::Serial => {
                                self.be.pf_count("slots: commit: bail_serial (count only)");
                                let ts = crate::tick::Tick::now();
                                let batch = rem.len() >= 16 && self.be.live;
                                if batch {
                                    self.be.begin_aside_batch();
                                }
                                self.slot_reads_fast_serial(rem, seq);
                                if batch {
                                    self.be.flush_aside_batch();
                                }
                                self.be.pf("slots: fast_serial", ts);
                                break;
                            }
                        }
                    }
                    PREP_CHUNKS.with(|c| {
                        let mut slot = c.borrow_mut();
                        if chunks.capacity() > slot.capacity() {
                            *slot = chunks;
                        }
                    });
                    if use_coalesced {
                        COALESCED.with(|c| {
                            let mut slot = c.borrow_mut();
                            if coalesced_buf.capacity() > slot.capacity() {
                                *slot = coalesced_buf;
                            }
                        });
                    }
                    return;
                }
                PREP_CHUNKS.with(|c| {
                    let mut slot = c.borrow_mut();
                    if chunks.capacity() > slot.capacity() {
                        *slot = chunks;
                    }
                });
                if !coalesced_buf.is_empty() {
                    COALESCED.with(|c| {
                        let mut slot = c.borrow_mut();
                        if coalesced_buf.capacity() > slot.capacity() {
                            *slot = coalesced_buf;
                        }
                    });
                }
                self.be.pf_count("slots: serial (had dups/deduped, count only)");
            }
            let ts = crate::tick::Tick::now();
            let batch = slots.len() >= 16 && self.be.live;
            if batch {
                self.be.begin_aside_batch();
            }
            self.slot_reads_fast_serial(slots, seq);
            if batch {
                self.be.flush_aside_batch();
            }
            self.be.pf("slots: fast_serial", ts);
            return;
        }
        for r in slots {
            self.slot_read_one(r, seq);
        }
    }

    // INVARIANT (audit-A2 / rule-24): On mid-chunk invalidation (`commit_invalidated`), completed
    // earlier chunks keep their committed `sharded` jobs + `fast_commits` + `tex_*_deltas`, while
    // only the bailing chunk discards `sharded` and un-caches preceding presharded items whose jobs
    // lived in `sharded` before serial replay from `chunk.base_idx`.
    fn bail_chunk_sharded(&mut self, chunk: &mut slotprep::ChunkOut, done_items: usize) {
        for s in &mut chunk.sharded {
            s.clear();
        }
        for item in &chunk.items[..done_items] {
            match *item {
                slotprep::ChunkItem::Buf { addr, .. } => {
                    self.slot_cache.remove(addr);
                    self.be.desc.view_addr.remove(addr);
                }
                slotprep::ChunkItem::TexPresharded { addr, .. }
                | slotprep::ChunkItem::SamplerPresharded { addr, .. } => {
                    self.slot_cache.remove(addr);
                }
                slotprep::ChunkItem::NullPresharded { addr, fidx, .. } => {
                    self.be.desc.non_null_slots.insert(fidx);
                    self.slot_cache.remove(addr);
                }
                _ => {}
            }
        }
    }

    /// Commits prepared chunks into backend descriptor tables and `aside` batches. Returns
    /// `Some(next_slot_idx)` if mid-chunk invalidation (`commit_invalidated`) interrupted commit so
    /// the caller can re-prepare `&slots[next..]` in parallel or finish serially.
    fn commit_prepared_chunks(&mut self, slots: &[SlotRead], chunks: &mut [ChunkOut], threads: usize, seq: u64) -> Option<usize> {
        self.be.begin_aside_batch();
        let fast_aside = self.be.can_fast_aside_buf();
        let total_bufs: usize = chunks.iter().map(|c| c.buf_count).sum();
        let total_tex: usize = chunks.iter().map(|c| c.tex_count).sum();
        let total_null: usize = chunks.iter().map(|c| c.null_count).sum();
        let total_null_already: usize = chunks.iter().map(|c| c.null_already_count).sum();
        let total_placed_deferred: usize = chunks.iter().map(|c| c.placed_deferred_count).sum();
        let total_fb: usize = chunks.iter().map(|c| c.fallback_count).sum();
        let total_fb_uav_depth: usize = chunks.iter().map(|c| c.fb_uav_depth).sum();
        let total_fb_uav_target: usize = chunks.iter().map(|c| c.fb_uav_target).sum();
        let total_fb_uav_no_view: usize = chunks.iter().map(|c| c.fb_uav_no_view).sum();
        let total_fb_uav_no_placed: usize = chunks.iter().map(|c| c.fb_uav_no_placed).sum();
        let total_fb_uav_other: usize = chunks.iter().map(|c| c.fb_uav_other).sum();
        let mut total_fb_tex_miss: usize = chunks.iter().map(|c| c.fb_tex_miss).sum();
        let total_fb_buf_no_idx: usize = chunks.iter().map(|c| c.fb_buf_no_idx).sum();
        let total_fb_buf_hook: usize = chunks.iter().map(|c| c.fb_buf_hook).sum();
        let total_fb_buf_no_res: usize = chunks.iter().map(|c| c.fb_buf_no_res).sum();
        let total_fb_buf_align: usize = chunks.iter().map(|c| c.fb_buf_align).sum();
        let total_fb_struct: usize = chunks.iter().map(|c| c.fb_struct).sum();
        let total_fb_sampler: usize = chunks.iter().map(|c| c.fb_sampler).sum();
        let total_fb_other: usize = chunks.iter().map(|c| c.fb_other).sum();
        self.be.pf_count_n("slots: items Buf (count only)", total_bufs as u64);
        self.be.pf_count_n("slots: items Tex (count only)", total_tex as u64);
        self.be.pf_count_n("slots: items Null (count only)", total_null as u64);
        self.be.pf_count_n("slots: items NullAlready (count only)", total_null_already as u64);
        self.be.pf_count_n("slots: items PlacedDeferred (count only)", total_placed_deferred as u64);
        self.be.pf_count_n("slots: items Fallback (count only)", total_fb as u64);
        self.be.pf_count_n("slots: fb_uav_depth (count only)", total_fb_uav_depth as u64);
        self.be.pf_count_n("slots: fb_uav_target (count only)", total_fb_uav_target as u64);
        self.be.pf_count_n("slots: fb_uav_no_view (count only)", total_fb_uav_no_view as u64);
        self.be.pf_count_n("slots: fb_uav_no_placed (count only)", total_fb_uav_no_placed as u64);
        self.be.pf_count_n("slots: fb_uav_other (count only)", total_fb_uav_other as u64);
        self.be.pf_count_n("slots: fb_buf_no_idx (count only)", total_fb_buf_no_idx as u64);
        self.be.pf_count_n("slots: fb_buf_hook (count only)", total_fb_buf_hook as u64);
        self.be.pf_count_n("slots: fb_buf_no_res (count only)", total_fb_buf_no_res as u64);
        self.be.pf_count_n("slots: fb_buf_align (count only)", total_fb_buf_align as u64);
        self.be.pf_count_n("slots: fb_struct (count only)", total_fb_struct as u64);
        self.be.pf_count_n("slots: fb_sampler (count only)", total_fb_sampler as u64);
        self.be.pf_count_n("slots: fb_other (count only)", total_fb_other as u64);
        let base_rep0 = self.be.res.base_replaced;
        let stale_gen0 = self.stale_gen;
        let mut hits = 0u64;
        let mut batched_bufs = 0u64;
        let mut batched_texs = 0u64;
        let mut batched_null_already = 0u64;
        let mut sample_nav = self.be.hot_counts.not_a_view_sampling();
        let mut sample_az = self.be.hot_counts.addr_zero_sampling();
        let mut batched_nav = 0u64;
        let mut batched_az = 0u64;
        let mut fb_dur = std::time::Duration::ZERO;
        let mut placed_def_dur = std::time::Duration::ZERO;
        let mut tex_dur = std::time::Duration::ZERO;
        let mut aside_dur = std::time::Duration::ZERO;
        let mut bailed_at: Option<usize> = None;
        let mut committed_chunks = chunks.len();
        let mut spares = self.be.take_aside_spares(chunks.len());

        'outer: for (ci, chunk) in chunks.iter_mut().enumerate() {
            let mut retry_empty = self.be.desc.slot_retry.is_empty();
            let items = &chunk.items;
            let m = items.len();
            for (ii, item) in items.iter().enumerate() {
                if ii + 24 < m {
                    let (na, is_buf) = match items[ii + 24] {
                        ChunkItem::Buf { addr, .. } => (addr, true),
                        ChunkItem::Tex { addr, .. }
                        | ChunkItem::TexPresharded { addr, .. }
                        | ChunkItem::SamplerPresharded { addr, .. }
                        | ChunkItem::StructView { addr, .. }
                        | ChunkItem::Null { addr, .. }
                        | ChunkItem::NullPresharded { addr, .. }
                        | ChunkItem::NullAlready { addr, .. }
                        | ChunkItem::AddrZero { addr, .. }
                        | ChunkItem::HitHook { addr, .. } => (addr, false),
                        ChunkItem::PlacedDeferred { slot_idx, .. }
                        | ChunkItem::Fallback { slot_idx, .. } => (slots[slot_idx as usize].addr, false),
                    };
                    self.slot_cache.prefetch(na);
                    if is_buf {
                        self.be.desc.view_addr.prefetch(na);
                    }
                }
                match *item {
                    ChunkItem::HitHook { addr, idx } => {
                        self.be.slot_read_at_index(addr, idx);
                    }
                    ChunkItem::Buf { addr, fidx, cache_fast, words, buf_addr, cbv, clear_img } => {
                        let cache_idx = cache_fast.then_some(fidx);
                        self.be.clear_structure_view_slot(fidx);
                        if clear_img && self.be.desc.image_slots.remove(fidx) {
                            self.be.null_cleared_image_binding(fidx);
                            self.be.slot_set(fidx, None);
                            self.be.show_image(fidx, None);
                        }
                        self.be.desc.view_addr.insert_at(addr, cache_idx, buf_addr);
                        if cbv {
                            self.be.desc.buffer_slots.remove(fidx);
                        } else {
                            self.be.desc.buffer_slots.insert(fidx);
                        }
                        self.be.desc.non_null_slots.insert(fidx);
                        batched_bufs += 1;
                        if !retry_empty
                            && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                retry_empty = self.be.desc.slot_retry.is_empty();
                            }
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&addr);
                        }
                        self.slot_cache.insert_at(addr, cache_idx, words);
                    }
                    ChunkItem::Tex { addr, fidx, cache_fast, words, resource, image, view, srv, known_placed, clamped } => {
                        let tt = crate::tick::Tick::now();
                        if !known_placed && resource != 0 {
                            self.obj(resource, seq);
                        }
                        if let Some(cache) = self.be.commit_resolved_texture_slot(
                            addr,
                            fidx,
                            srv,
                            resource,
                            image,
                            view,
                            clamped,
                            known_placed,
                        ) {
                            if !self.be.res.texw.paced_set.is_empty() {
                                self.be.res.texw.paced_set.remove(&addr);
                            }
                            if cache {
                                self.slot_cache.insert_at(addr, cache_fast.then_some(fidx), words);
                                if let Some(&blob) = self.be.desc.img_blobs.get(&(u32::from(!srv), ash::vk::Handle::as_raw(view))) {
                                    self.be.desc.view_cache.insert_tex(words, self.be.desc.tex_epoch, srv, resource, image, blob, known_placed);
                                }
                            } else {
                                self.forget_slots();
                            }
                        } else {
                            self.slot_read_one(&SlotRead { addr, words }, seq);
                            if self.be.desc.stride_owed.is_some() {
                                self.be.stride_zeros_owed();
                            }
                        }
                        retry_empty = self.be.desc.slot_retry.is_empty();
                        tex_dur += tt.elapsed();
                        if commit_invalidated(stale_gen0, self.stale_gen, base_rep0, self.be.res.base_replaced) {
                            self.bail_chunk_sharded(chunk, ii);
                            committed_chunks = ci;
                            bailed_at = Some(chunk.base_idx);
                            if self.be.res.base_replaced != base_rep0 {
                                self.sync_fast_view_heaps();
                            }
                            break 'outer;
                        }
                    }
                    ChunkItem::TexPresharded { addr, fidx, cache_fast, words, resource, image, srv, known_placed, clamped } => {
                        let tt = crate::tick::Tick::now();
                        self.be.clear_structure_view_slot(fidx);
                        self.be.desc.view_addr.remove(addr);
                        if !known_placed && resource != 0 {
                            self.obj(resource, seq);
                        }
                        if clamped {
                            self.be.res.min_lod_views += 1;
                        }
                        let had_img = self.be.desc.image_slots.contains(fidx);
                        self.be.update_img_binding_bits(fidx, srv, had_img);
                        self.be.desc.buffer_slots.remove(fidx);
                        self.be.desc.non_null_slots.insert(fidx);
                        self.be.show_image(fidx, Some(image));
                        if resource != 0 && (known_placed || self.be.res.placed_keys.contains_key(&resource) || self.be.evictable(resource) || self.be.res.images.get(&resource).is_some_and(|i| i.depth)) {
                            self.be.slot_set(fidx, Some(resource));
                        } else if self.be.res.slot_img.get(fidx as usize).copied().unwrap_or(0) != 0 {
                            self.be.slot_set(fidx, None);
                        }
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&addr);
                        }
                        if !self.be.desc.index_slots {
                            self.be.slot_read_at_index(addr, fidx);
                        }
                        if !retry_empty
                            && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                retry_empty = self.be.desc.slot_retry.is_empty();
                            }
                        batched_texs += 1;
                        self.slot_cache.insert_at(addr, cache_fast.then_some(fidx), words);
                        tex_dur += tt.elapsed();
                    }
                    ChunkItem::SamplerPresharded { addr, words, from_cache } => {
                        self.be.desc.view_addr.remove(addr);
                        if !retry_empty
                            && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                retry_empty = self.be.desc.slot_retry.is_empty();
                            }
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&addr);
                        }
                        batched_bufs += 1;
                        self.slot_cache.insert(addr, words);
                        if !from_cache
                            && let crate::slotplan::ResolvedPlan::Sampler { words: w } = crate::slotplan::classify_view(&self.table, words)
                            && let Some(&(_s, blob)) = self.be.desc.sampler_cache.get(&w)
                        {
                            self.be.desc.view_cache.insert_sampler(words, self.be.desc.sampler_epoch, blob);
                        }
                    }
                    ChunkItem::StructView { addr, fidx, cache_fast, words, at } => {
                        self.be.slot_reset(fidx);
                        self.be.write_structure_view(fidx, addr, at, &words);
                        if !retry_empty
                            && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                retry_empty = self.be.desc.slot_retry.is_empty();
                            }
                        batched_bufs += 1;
                        self.slot_cache.insert_at(addr, cache_fast.then_some(fidx), words);
                    }
                    ChunkItem::NullPresharded { addr, fidx, cache_fast, words, kind, clear_img } => {
                        self.be.clear_structure_view_slot(fidx);
                        match kind {
                            NullKind::NotAView => {
                                if !sample_nav {
                                    batched_nav += 1;
                                } else {
                                    if self.be.hot_counts.record_not_a_view() {
                                        self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                                    }
                                    sample_nav = self.be.hot_counts.not_a_view_sampling();
                                }
                            }
                            NullKind::AddrZero(len) => {
                                if !sample_az {
                                    batched_az += 1;
                                } else {
                                    if self.be.hot_counts.record_addr_zero() {
                                        self.be.note("buffer view of address 0 (null)", || format!("slot Some({fidx}) len {len}"));
                                    }
                                    sample_az = self.be.hot_counts.addr_zero_sampling();
                                }
                            }
                            NullKind::GoneBuf => {}
                        }
                        if !retry_empty
                            && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                retry_empty = self.be.desc.slot_retry.is_empty();
                            }
                        if clear_img && self.be.desc.image_slots.remove(fidx) {
                            self.be.null_cleared_image_binding(fidx);
                            self.be.slot_set(fidx, None);
                            self.be.show_image(fidx, None);
                        }
                        self.be.desc.buffer_slots.remove(fidx);
                        self.be.desc.non_null_slots.remove(fidx);
                        self.be.desc.view_addr.remove(addr);
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&addr);
                        }
                        batched_null_already += 1;
                        let cw = match kind {
                            NullKind::NotAView => NON_VIEW_WORDS,
                            NullKind::AddrZero(_) => words,
                            NullKind::GoneBuf => cache_words_for(words),
                        };
                        self.slot_cache.insert_at(addr, cache_fast.then_some(fidx), cw);
                    }
                    ChunkItem::Null { addr, fidx, words } => {
                        if fast_aside
                            && let Some(idx) = fidx
                            && idx < self.be.slot_cap()
                            && u64::from(idx) < crate::SLOT_STRIDES_COUNT
                            && !self.be.desc.image_slots.contains(idx)
                            && !self.be.desc.uav_image_slots.contains(idx)
                            && !self.be.desc.read_hooks.contains(idx)
                        {
                            if self.be.desc.stride_owed.is_some() {
                                self.be.stride_zeros_owed();
                            }
                            self.be.clear_structure_view_slot(idx);
                            self.be.desc.view_addr.remove(addr);
                            if !sample_nav {
                                batched_nav += 1;
                            } else {
                                if self.be.hot_counts.record_not_a_view() {
                                    self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                                }
                                sample_nav = self.be.hot_counts.not_a_view_sampling();
                            }
                            if !retry_empty
                                && let Some(tries) = self.be.desc.slot_retry.done(addr) {
                                    self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                    retry_empty = self.be.desc.slot_retry.is_empty();
                                }
                            if !self.be.res.texw.paced_set.is_empty() {
                                self.be.res.texw.paced_set.remove(&addr);
                            }
                            let had_buf = self.be.desc.buffer_slots.remove(idx);
                            if self.be.desc.non_null_slots.remove(idx) {
                                self.be.desc.aside.get_mut().push_null_sharded(idx, had_buf && self.be.desc.strides.is_some(), false);
                            } else if had_buf
                                && let Some(st) = self.be.desc.strides.as_ref().map(|b| b.buf) {
                                    self.be.queue_write(st, u64::from(idx) * 4, &0u32.to_le_bytes());
                                    self.be.queue_write(st, crate::VIEW_ADDRESSES + u64::from(idx) * 8, &0u64.to_le_bytes());
                                }
                            batched_null_already += 1;
                            self.slot_cache.insert_at(addr, Some(idx), cache_words_for(words));
                        } else {
                            if self.be.write_not_a_view_slot(addr, fidx, words) {
                                self.slot_cache.insert_at(addr, fidx, cache_words_for(words));
                            }
                            retry_empty = self.be.desc.slot_retry.is_empty();
                            sample_nav = self.be.hot_counts.not_a_view_sampling();
                        }
                    }
                    ChunkItem::NullAlready { addr, fidx, cache_fast, words, kind } => {
                        let cache_idx = cache_fast.then_some(fidx);
                        self.be.clear_structure_view_slot(fidx);
                        self.be.desc.view_addr.remove(addr);
                        if !self.be.res.texw.paced_set.is_empty() {
                            self.be.res.texw.paced_set.remove(&addr);
                        }
                        if !retry_empty {
                            let _ = self.be.desc.slot_retry.done(addr);
                            retry_empty = self.be.desc.slot_retry.is_empty();
                        }
                        let cw = match kind {
                            NullKind::NotAView => NON_VIEW_WORDS,
                            NullKind::AddrZero(_) => words,
                            NullKind::GoneBuf => cache_words_for(words),
                        };
                        if self.be.desc.stride_owed.is_none() {
                            match kind {
                                NullKind::NotAView => {
                                    if !sample_nav {
                                        batched_nav += 1;
                                    } else {
                                        if self.be.hot_counts.record_not_a_view() {
                                            self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                                        }
                                        sample_nav = self.be.hot_counts.not_a_view_sampling();
                                    }
                                }
                                NullKind::AddrZero(len) => {
                                    if !sample_az {
                                        batched_az += 1;
                                    } else {
                                        if self.be.hot_counts.record_addr_zero() {
                                            self.be.note("buffer view of address 0 (null)", || format!("slot Some({fidx}) len {len}"));
                                        }
                                        sample_az = self.be.hot_counts.addr_zero_sampling();
                                    }
                                }
                                NullKind::GoneBuf => {}
                            }
                            batched_null_already += 1;
                            self.slot_cache.insert_at(addr, cache_idx, cw);
                        } else {
                            let ok = match kind {
                                NullKind::NotAView => self.be.write_not_a_view_slot(addr, cache_idx, words),
                                NullKind::AddrZero(len) => self.be.write_addr_zero_slot(addr, cache_idx, len),
                                NullKind::GoneBuf => {
                                    self.slot_read_one(&SlotRead { addr, words }, seq);
                                    false
                                }
                            };
                            retry_empty = self.be.desc.slot_retry.is_empty();
                            sample_nav = self.be.hot_counts.not_a_view_sampling();
                            sample_az = self.be.hot_counts.addr_zero_sampling();
                            if ok {
                                self.slot_cache.insert_at(addr, cache_idx, cw);
                            }
                        }
                    }
                    ChunkItem::AddrZero { addr, fidx, words, len } => {
                        if self.be.write_addr_zero_slot(addr, fidx, len) {
                            self.slot_cache.insert_at(addr, fidx, words);
                        }
                        retry_empty = self.be.desc.slot_retry.is_empty();
                        sample_az = self.be.hot_counts.addr_zero_sampling();
                    }
                    ChunkItem::PlacedDeferred { slot_idx, hits_before, fidx, key_idx, id, first, .. } => {
                        let tp = crate::tick::Tick::now();
                        let key = chunk.placed_keys[key_idx as usize];
                        let fast = self.commit_placed_deferred(&slots[slot_idx as usize], fidx, key, id, first, seq);
                        retry_empty = self.be.desc.slot_retry.is_empty();
                        sample_nav = self.be.hot_counts.not_a_view_sampling();
                        sample_az = self.be.hot_counts.addr_zero_sampling();
                        if self.be.desc.stride_owed.is_some() {
                            self.be.stride_zeros_owed();
                        }
                        if fast {
                            placed_def_dur += tp.elapsed();
                        } else {
                            total_fb_tex_miss += 1;
                            fb_dur += tp.elapsed();
                        }
                        if commit_invalidated(stale_gen0, self.stale_gen, base_rep0, self.be.res.base_replaced) {
                            self.bail_chunk_sharded(chunk, ii);
                            hits += hits_before;
                            committed_chunks = ci;
                            bailed_at = Some(chunk.base_idx);
                            if self.be.res.base_replaced != base_rep0 {
                                self.sync_fast_view_heaps();
                            }
                            break 'outer;
                        }
                    }
                    ChunkItem::Fallback { slot_idx, hits_before } => {
                        let tf = crate::tick::Tick::now();
                        self.slot_read_one(&slots[slot_idx as usize], seq);
                        retry_empty = self.be.desc.slot_retry.is_empty();
                        sample_nav = self.be.hot_counts.not_a_view_sampling();
                        sample_az = self.be.hot_counts.addr_zero_sampling();
                        if self.be.desc.stride_owed.is_some() {
                            self.be.stride_zeros_owed();
                        }
                        fb_dur += tf.elapsed();
                        if commit_invalidated(stale_gen0, self.stale_gen, base_rep0, self.be.res.base_replaced) {
                            self.bail_chunk_sharded(chunk, ii);
                            hits += hits_before;
                            committed_chunks = ci;
                            bailed_at = Some(chunk.base_idx);
                            if self.be.res.base_replaced != base_rep0 {
                                self.sync_fast_view_heaps();
                            }
                            break 'outer;
                        }
                    }
                }
            }
            // INVARIANT (#312, #349): mark every parallel-prepared UAV buffer range
            // `gpu_written` before `aside` flushes so `SrvShadowCache` evicts any
            // overlapping mirrors and sets `perm_excl_bits` ahead of `descjob`.
            for &(uav_addr, uav_len) in &chunk.uav_bufs {
                self.be.shadow_gpu_written(uav_addr, uav_len);
            }
            let ta = crate::tick::Tick::now();
            self.be.desc.aside.get_mut().take_sharded_chunk(&mut chunk.sharded, spares.pop());
            aside_dur += ta.elapsed();
            hits += chunk.hits;
        }
        let mut fast_dur = std::time::Duration::ZERO;
        if committed_chunks > 0 {
            let committed = &chunks[..committed_chunks];
            let (mut fast_bufs, mut fast_texs, mut fast_nulls, mut fast_nav, mut fast_az) = (0usize, 0usize, 0usize, 0u64, 0u64);
            for c in committed {
                fast_bufs += c.fast_buf_count;
                fast_texs += c.fast_tex_count;
                fast_nulls += c.fast_null_count;
                fast_nav += c.fast_nav_count;
                fast_az += c.fast_az_count;
            }
            if fast_bufs + fast_nulls + fast_texs > 0 {
                let tfp = crate::tick::Tick::now();
                let (slot_cache_ptr, slot_cache_len) = self.slot_cache.fast_mut_ptr();
                let (view_addr_ptr, view_addr_len) = self.be.desc.view_addr.fast_mut_ptr();
                let (buf_words_ptr, buf_words_len, buf_summary_ptr) = self.be.desc.buffer_slots.raw_mut_parts();
                let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = self.be.desc.non_null_slots.raw_mut_parts();
                let (image_words_ptr, image_words_len, image_summary_ptr) = self.be.desc.image_slots.raw_mut_parts();
                let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = self.be.desc.uav_image_slots.raw_mut_parts();
                let shown0_ptr = self.be.res.shown.0.as_mut_ptr();
                let shown0_len = self.be.res.shown.0.len();
                let slot_img_ptr = self.be.res.slot_img.as_mut_ptr();
                let slot_img_len = self.be.res.slot_img.len();
                let ctx = slotprep::FastCommitCtx {
                    slot_cache_ptr,
                    slot_cache_len,
                    view_addr_ptr,
                    view_addr_len,
                    buf_words_ptr,
                    buf_words_len,
                    buf_summary_ptr,
                    non_null_words_ptr,
                    non_null_words_len,
                    non_null_summary_ptr,
                    image_words_ptr,
                    image_words_len,
                    image_summary_ptr,
                    uav_image_words_ptr,
                    uav_image_words_len,
                    uav_image_summary_ptr,
                    shown0_ptr,
                    shown0_len,
                    slot_img_ptr,
                    slot_img_len,
                };
                slotprep::commit_fast_parallel(&ctx, committed, threads);
                if !self.stale_words.is_empty() {
                    for &a in self.stale_words.keys() {
                        self.slot_cache.remove(a);
                    }
                }
                for c in committed {
                    if !c.tex_img_deltas.is_empty() || !c.tex_res_deltas.is_empty() {
                        self.be.apply_fast_tex_deltas(&c.tex_img_deltas, &c.tex_res_deltas);
                    }
                    // INVARIANT (#313): record which sampled view each optimal-layout SRV slot
                    // shows so a mid-frame UAV demotion can rewrite it in GENERAL immediately.
                    for &(idx, view) in &c.slot_views {
                        self.be.desc.slot_view.insert(idx, view);
                    }
                }
                fast_dur = tfp.elapsed();
            }
            batched_bufs += fast_bufs as u64;
            batched_texs += fast_texs as u64;
            batched_null_already += fast_nulls as u64;
            batched_nav += fast_nav;
            batched_az += fast_az;
        }
        self.be.slot_writes.0 += batched_bufs + batched_texs;
        self.be.hot_counts.add_write_view(batched_bufs + batched_texs + batched_null_already);
        if batched_nav > 0 {
            self.be.hot_counts.add_not_a_view_extra(batched_nav);
        }
        if batched_az > 0 {
            self.be.hot_counts.add_addr_zero_extra(batched_az);
        }
        let ta = crate::tick::Tick::now();
        self.be.flush_aside_batch();
        aside_dur += ta.elapsed();
        self.be.pf_count_n("slots: fb_tex_miss (count only)", total_fb_tex_miss as u64);
        if !fast_dur.is_zero() {
            self.be.pf_add("slots:  commit: fast_parallel", fast_dur);
        }
        if !placed_def_dur.is_zero() {
            self.be.pf_add("slots:  commit: placed_deferred", placed_def_dur);
        }
        if !fb_dur.is_zero() {
            self.be.pf_add("slots:  commit: fallback (slot_read_one)", fb_dur);
        }
        if !tex_dur.is_zero() {
            self.be.pf_add("slots:  commit: tex (commit_resolved)", tex_dur);
        }
        if !aside_dur.is_zero() {
            self.be.pf_add("slots:  commit: aside extend+flush", aside_dur);
        }
        self.ev_counts[6] += hits;
        bailed_at
    }

    /// Populates `self.be.view_cache` for a texture view resolved and committed on a cold miss.
    fn cache_committed_tex(&mut self, words: [u32; 3], srv: bool, resource: u64, desc: &[u32; 10], known_placed: bool) {
        if resource == 0 {
            if let Some(&(img, view)) = self.be.res.nulls.get(&(desc[1], !srv))
                && let Some(&blob) = self.be.desc.img_blobs.get(&(u32::from(!srv), ash::vk::Handle::as_raw(view)))
            {
                self.be.desc.view_cache.insert_tex(words, self.be.desc.tex_epoch, srv, 0, img.image, blob, false);
            }
            return;
        }
        if srv {
            if let Some((image, _depth, key, _)) = crate::slotplan::resolve_srv_key(
                &self.be.res.images,
                &self.be.res.life.partial_min_lod,
                &self.be.res.held_from,
                self.be.d.min_lod,
                resource,
                desc,
            ) && let Some(&view) = self.be.res.views.get(&key)
                && let Some(&blob) = self.be.desc.img_blobs.get(&(0, ash::vk::Handle::as_raw(view)))
            {
                self.be.desc.view_cache.insert_tex(words, self.be.desc.tex_epoch, true, resource, image, blob, known_placed);
            }
        } else if let Some(&img) = self.be.res.images.get(&resource)
            && !img.depth
        {
            let held = self.be.res.held_from.get(&resource).copied().unwrap_or(0);
            if let Some((ty, mip, mips, layer, layers)) = crate::slotplan::view_range_or_clamped(false, desc, &img, held) {
                let key = crate::ViewKey {
                    image: img.image,
                    ty,
                    fmt: img.fmt,
                    mip,
                    mips,
                    layer,
                    layers,
                    min_lod: 0,
                    comps: crate::viewdesc::components(false, desc, img.depth),
                };
                if let Some(key) = crate::VulkanBackend::uav_key_ro(&self.be.d.instance, self.be.d.phys, key, img.fmt, &img.desc)
                    && let Some(&view) = self.be.res.views.get(&key)
                    && let Some(&blob) = self.be.desc.img_blobs.get(&(1, ash::vk::Handle::as_raw(view)))
                {
                    self.be.desc.view_cache.insert_tex(words, self.be.desc.tex_epoch, false, resource, img.image, blob, known_placed);
                }
            }
        }
    }

    /// Populates `self.be.view_cache` for a placed texture view committed on a cold miss.
    fn cache_committed_placed_tex(&mut self, words: [u32; 3], srv: bool, address: u64, resource: &[u32; 14], desc: &[u32; 10]) {
        let (id, known_placed, _) = crate::slotplan::resolve_placed_tex_id(
            &self.be.res.targets_at,
            &self.be.res.images,
            &self.be.res.placed_ids,
            address,
            resource,
        );
        if let Some(pid) = id {
            self.cache_committed_tex(words, srv, pid, desc, known_placed);
        }
    }

    /// Populates `self.be.view_cache` after `write_view` + `forget_slots` succeeds for a texture or sampler slot.
    fn cache_committed_view(&mut self, addr: u64, fast_idx: Option<u32>, words: [u32; 3]) {
        enum CommittedKind {
            Sampler([u32; 13]),
            PlacedTex(bool, u64, [u32; 14], [u32; 10]),
            ResTex(bool, u64, [u32; 10]),
            Other,
        }
        let kind = match crate::slotplan::classify_view(&self.table, words) {
            crate::slotplan::ResolvedPlan::Sampler { words: w } => CommittedKind::Sampler(w),
            crate::slotplan::ResolvedPlan::PlacedTex { srv, address, resource, desc } => {
                CommittedKind::PlacedTex(srv, address, *resource, *desc)
            }
            crate::slotplan::ResolvedPlan::ResourceTex { srv, resource, desc } => {
                CommittedKind::ResTex(srv, resource, *desc)
            }
            _ => CommittedKind::Other,
        };
        match kind {
            CommittedKind::Sampler(w) => {
                if let Some(&(_s, blob)) = self.be.desc.sampler_cache.get(&w) {
                    self.be.desc.view_cache.insert_sampler(words, self.be.desc.sampler_epoch, blob);
                }
            }
            CommittedKind::PlacedTex(srv, address, resource, desc) => {
                if fast_idx.or_else(|| self.be.slot_index(addr)).is_some_and(|idx| self.be.desc.image_slots.contains(idx)) {
                    self.cache_committed_placed_tex(words, srv, address, &resource, &desc);
                }
            }
            CommittedKind::ResTex(srv, resource, desc) => {
                if fast_idx.or_else(|| self.be.slot_index(addr)).is_some_and(|idx| self.be.desc.image_slots.contains(idx)) {
                    self.cache_committed_tex(words, srv, resource, &desc, false);
                }
            }
            CommittedKind::Other => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::views::{VIEW_TAG, View};

    static EMPTY_GONE: std::sync::LazyLock<crate::fx::HashSet<u64>> = std::sync::LazyLock::new(crate::fx::HashSet::default);
    static EMPTY_PACED: std::sync::LazyLock<crate::fx::HashMap<u64, u8>> = std::sync::LazyLock::new(crate::fx::HashMap::default);
    static EMPTY_KNOWN: std::sync::LazyLock<crate::fx::HashSet<u64>> = std::sync::LazyLock::new(crate::fx::HashSet::default);
    static EMPTY_NULLS: std::sync::LazyLock<HashMap<(u32, bool), (crate::Img, ash::vk::ImageView)>> = std::sync::LazyLock::new(HashMap::default);
    static EMPTY_FRESH: std::sync::LazyLock<std::collections::HashMap<ash::vk::Image, u64>> = std::sync::LazyLock::new(std::collections::HashMap::default);
    static EMPTY_BLOBS: std::sync::LazyLock<HashMap<(u32, u64), crate::Blob>> = std::sync::LazyLock::new(HashMap::default);
    static EMPTY_STRUCT_VIEWS: std::sync::LazyLock<std::collections::HashMap<u32, crate::rtas::StructureViewBinding>> = std::sync::LazyLock::new(std::collections::HashMap::default);
    static EMPTY_SAMPLERS: std::sync::LazyLock<HashMap<[u32; 13], (ash::vk::Sampler, crate::Blob)>> = std::sync::LazyLock::new(HashMap::default);
    static EMPTY_HEAPS: std::sync::LazyLock<HashMap<u64, crate::Heap>> = std::sync::LazyLock::new(HashMap::default);
    static EMPTY_BITS: std::sync::LazyLock<crate::slotcache::SlotBits> = std::sync::LazyLock::new(|| crate::slotcache::SlotBits::new(0));
    static EMPTY_VIEW_CACHE: std::sync::LazyLock<crate::viewcache::ViewBlobCache> = std::sync::LazyLock::new(crate::viewcache::ViewBlobCache::new);
    static EMPTY_PLACED_KEYS: std::sync::LazyLock<HashMap<u64, (u64, [u32; 14])>> = std::sync::LazyLock::new(HashMap::default);
    static EMPTY_TEX_KEYS: std::sync::LazyLock<std::collections::BTreeMap<u64, (frame::texture::TexKey, u64)>> = std::sync::LazyLock::new(std::collections::BTreeMap::new);

    #[test]
    fn caches_views_notaview_and_stale_only() {
        let mut table = ViewTable::default();
        table.entries.push((View::Constant { address: 0x2000, size: 64 }, 3));

        // Permanent non-view tag (`0`) and stale entry generation (`2 != 3`) are safe to cache.
        assert!(should_cache_resolved(&table.resolve([0, 0, 0])));
        assert!(should_cache_resolved(&table.resolve([0x1234_5678, 0, 0])));
        assert!(should_cache_resolved(&table.resolve([VIEW_TAG, 0, 2])));

        // Live valid view is cached.
        assert!(should_cache_resolved(&table.resolve([VIEW_TAG, 0, 3])));

        // Stream-dependent misses (`BeyondTable`, `BadShape`) must remain uncached.
        assert!(!should_cache_resolved(&table.resolve([VIEW_TAG, 1, 0])));
        assert!(!should_cache_resolved(&table.resolve([VIEW_TAG, 0, 2 << 30])));
    }

    #[test]
    fn parallel_slots_preparation_matches_serial_exactly() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 4096u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;

        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let mut table = ViewTable::default();
        // Entry 0: constant CBV (aligned)
        table.entries.push((View::Constant { address: 0x4000_0000, size: 256 }, 1));
        // Entry 1: SRV buffer view (raw)
        let mut srv_desc = [0u32; 10];
        srv_desc[0] = 39; // R32_TYPELESS
        srv_desc[1] = 1; // dimension 1 = buffer
        srv_desc[4] = 0; // FirstElement lo
        srv_desc[5] = 0;
        srv_desc[6] = 64; // NumElements
        srv_desc[8] = 1; // raw flag
        table.entries.push((View::Shader { resource: 0xABCD, desc: Some(srv_desc) }, 2));
        // Entry 2: Texture SRV (fallback)
        let mut tex_desc = [0u32; 10];
        tex_desc[1] = 4; // 2D texture
        table.entries.push((View::Shader { resource: 0xDEAD, desc: Some(tex_desc) }, 3));

        // Shape 0: Placed buffer (raw)
        let mut res = [0u32; 14];
        res[0] = 1; // buffer
        res[4] = 4096; // size lo
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&srv_desc);
        table.shapes.push((false, res, rest));

        let mut buffers = HashMap::default();
        buffers.insert(0xABCDu64, (0x5000_0000u64, 4096u64));
        let mut known = crate::fx::HashSet::default();
        known.insert(0xABCDu64);

        let mut read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        read_hooks.insert(10);
        read_hooks.insert(11);
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        image_slots.insert(12);

        let const_words = |addr: u64, size: u32| -> [u32; 3] {
            let payload = (addr & ((1 << 47) - 1)) | (u64::from(size) << 47);
            [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)]
        };
        let placed_words = |addr: u64, shape: u64| -> [u32; 3] {
            let payload = (addr & ((1 << 40) - 1)) | (shape << 40);
            [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (2 << 30)]
        };

        let mut slots = Vec::with_capacity(2048);
        for i in 0..2048u32 {
            let addr = heap_start + u64::from(i) * 32;
            let words = match i % 10 {
                0 => {
                    let w = [VIEW_TAG, 0, 1];
                    cache.insert(addr, w);
                    w // cache hit (i == 10 triggers HitHook)
                }
                1 => [0, 0, 0], // NotAView -> Null
                2 => [VIEW_TAG, 0, 99], // Stale -> Null
                3 => const_words(0x6000_0000 + u64::from(i) * 256, 256), // inline CBV aligned -> Buf
                4 => const_words(0x6000_0001, 64), // inline CBV unaligned -> Fallback
                5 => placed_words(0x7000_0000 + u64::from(i) * 64, 0), // placed buf -> Buf (i == 12 falls back due to image_slots)
                6 => [VIEW_TAG, 1, 2], // ResBuf -> Buf
                7 => [VIEW_TAG, 2, 3], // ResTex -> Fallback
                8 => [VIEW_TAG, 999, 0], // BeyondTable -> Fallback
                _ => [VIEW_TAG, 0, 1], // Table CBV -> Buf
            };
            slots.push(SlotRead { addr, words });
        }

        let view_heaps = vec![(heap_start, heap_end, 0)];
        let mut stale_words = HashMap::default();
        stale_words.insert(slots[15].addr, slots[15].words);
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &image_slots,
            buffer_slots: &image_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: false,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let serial = prepare_slots_chunk(&snap, &slots, 0);
        let parallel = prepare_slots_parallel(&snap, &slots, 4);
        assert!(matches!(
            serial.items.iter().find(|it| matches!(it, ChunkItem::Fallback { slot_idx: 15, .. })),
            Some(ChunkItem::Fallback { slot_idx: 15, .. })
        ));

        assert_eq!(parallel.len(), 4);
        assert_eq!(parallel.iter().map(|c| c.hits).sum::<u64>(), serial.hits);
        assert_eq!(parallel.iter().map(|c| c.buf_count).sum::<usize>(), serial.buf_count);
        assert!(parallel.iter().all(|c| c.sorted_unique));

        let mut flat_items = Vec::new();
        let mut chunk_hits_acc = 0u64;
        for c in &parallel {
            for &it in &c.items {
                let normalized = match it {
                    ChunkItem::PlacedDeferred { slot_idx, hits_before, fidx, key_idx, id, first, paced_hint } => {
                        ChunkItem::PlacedDeferred {
                            slot_idx,
                            hits_before: chunk_hits_acc + hits_before,
                            fidx,
                            key_idx,
                            id,
                            first,
                            paced_hint,
                        }
                    }
                    ChunkItem::Fallback { slot_idx, hits_before } => {
                        ChunkItem::Fallback { slot_idx, hits_before: chunk_hits_acc + hits_before }
                    }
                    other => other,
                };
                flat_items.push(normalized);
            }
            chunk_hits_acc += c.hits;
        }
        assert_eq!(flat_items, serial.items);
    }

    #[test]
    fn non_view_words_canonicalize_in_slot_cache() {
        let heap_start = 0x1_0000_0000u64;
        let heap_end = heap_start + 4096 * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let a_fast = heap_start + 64;
        let a_paged = heap_start + 8192 * 32;
        cache.insert(a_fast, cache_words_for([0x1234_5678, 1, 2]));
        cache.insert(a_paged, cache_words_for([0xdead_beef, 3, 4]));
        // Sibling unset slot on same 4 KiB page must NOT match NON_VIEW_WORDS.
        assert!(!cache.fast_holds(a_paged + 32, NON_VIEW_WORDS).0);
        // Varying non-view words hit the canonical sentinel.
        assert!(cache.fast_holds(a_fast, cache_words_for([0x9999_0000, 9, 8])).0);
        assert!(cache.fast_holds(a_paged, cache_words_for([0, 0, 0])).0);
        // Any real VIEW_TAG misses canonical non-view entry and evicts cleanly.
        assert!(!cache.fast_holds(a_fast, cache_words_for([VIEW_TAG, 7, 1])).0);
    }

    #[test]
    fn address_zero_cbv_emits_addr_zero_instead_of_fallback() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let table = ViewTable::default();
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &image_slots,
            buffer_slots: &image_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let size = 64u32;
        let payload = u64::from(size) << 47;
        let zero_cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];
        let addr = heap_start + 32;
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr, words: zero_cbv_words }], 0);
        assert_eq!(
            out.items,
            vec![ChunkItem::NullAlready {
                addr,
                fidx: 1,
                cache_fast: true,
                words: zero_cbv_words,
                kind: NullKind::AddrZero(u64::from(size)),
            }]
        );
    }

    #[test]
    fn non_view_already_null_emits_null_already_fast_path() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let table = ViewTable::default();
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        non_null_slots.insert(2);
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let bad_words = [0x3fb3_3333, 1, 2];
        let addr_clean = heap_start + 32; // slot 1: already null -> NullAlready
        let addr_dirty = heap_start + 64; // slot 2: non_null -> NullPresharded
        let out = prepare_slots_chunk(
            &snap,
            &[SlotRead { addr: addr_clean, words: bad_words }, SlotRead { addr: addr_dirty, words: bad_words }],
            0,
        );
        assert_eq!(
            out.items,
            vec![
                ChunkItem::NullAlready { addr: addr_clean, fidx: 1, cache_fast: true, words: bad_words, kind: NullKind::NotAView },
                ChunkItem::NullPresharded { addr: addr_dirty, fidx: 2, cache_fast: true, words: bad_words, kind: NullKind::NotAView, clear_img: false },
            ]
        );
    }

    #[test]
    fn has_duplicates_or_deduped_reuses_scratch_and_detects_both() {
        let a = SlotRead { addr: 0x1000, words: [0; 3] };
        let b = SlotRead { addr: 0x1020, words: [0; 3] };
        assert!(!has_duplicates_or_deduped(&[a, b]));
        assert!(has_duplicates_or_deduped(&[a, b, a]));
        let ded = SlotRead { addr: 0x1040 | DEDUPED, words: [0; 3] };
        assert!(has_duplicates_or_deduped(&[a, ded]));
        assert!(!has_duplicates_or_deduped(&[b, a]));
    }

    #[test]
    fn existing_srv_texture_emits_tex_fast_path() {
        use ash::vk::Handle;
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let mut tex_desc = [0u32; 10];
        tex_desc[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        tex_desc[1] = 4; // Texture2D SRV
        tex_desc[2] = 0x0000_1688; // standard component mapping (0..3)
        tex_desc[4] = 0; // MostDetailedMip
        tex_desc[5] = 1; // MipLevels
        let mut table = ViewTable::default();
        let res_id = 0x5555u64;
        table.entries.push((View::Shader { resource: res_id, desc: Some(tex_desc) }, 3));

        let vk_img = ash::vk::Image::from_raw(0x7777);
        let vk_view = ash::vk::ImageView::from_raw(0x8888);
        let img = crate::Img {
            image: vk_img,
            mem: ash::vk::DeviceMemory::null(),
            desc: frame::d3d::ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 64,
                height: 64,
                depth_or_array: 1,
                mips: 1,
                format: 28,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 0,
            },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        };
        let mut images = HashMap::default();
        images.insert(res_id, img);
        let mut known = crate::fx::HashSet::default();
        known.insert(res_id);
        let mut views = HashMap::default();
        let vkey = crate::ViewKey {
            image: vk_img,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
            min_lod: 0,
            comps: crate::viewdesc::components(true, &tex_desc, false),
        };
        views.insert(vkey, vk_view);

        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &image_slots,
            buffer_slots: &image_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let addr = heap_start + 64;
        let tex_words = [VIEW_TAG, 0, 3];
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr, words: tex_words }], 0);
        assert_eq!(out.tex_count, 1);
        assert_eq!(out.fallback_count, 0);
        assert_eq!(
            out.items,
            vec![ChunkItem::Tex {
                addr,
                fidx: 2,
                cache_fast: true,
                words: tex_words,
                resource: res_id,
                image: vk_img,
                view: vk_view,
                srv: true,
                known_placed: false,
                clamped: false,
            }]
        );
    }

    #[test]
    fn buf_overwriting_image_slot_and_typed_offset_views_emit_buf() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let mut typed_desc = [0u32; 10];
        typed_desc[0] = 42; // DXGI_FORMAT_R32_UINT (4 bytes/elem)
        typed_desc[1] = 1; // Buffer
        typed_desc[4] = 4; // FirstElement = 4 -> off = 16
        typed_desc[6] = 8; // NumElements = 8 -> len = 32
        let mut placed_typed_res = [0u32; 14];
        placed_typed_res[0] = 1; // buffer
        placed_typed_res[4] = 256;
        let mut placed_typed_rest = [0u32; 14];
        placed_typed_rest[..10].copy_from_slice(&typed_desc);
        placed_typed_rest[4] = 0; // FirstElement = 0 for placed

        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: 0xBEEF, desc: Some(typed_desc) }, 1));
        table.shapes.push((false, placed_typed_res, placed_typed_rest));

        let mut buffers = HashMap::default();
        buffers.insert(0xBEEFu64, (0x5000_0000u64, 512u64));
        let mut known = crate::fx::HashSet::default();
        known.insert(0xBEEFu64);
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        image_slots.insert(1);
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];

        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &non_null_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        // Slot 1 holds image_slots bit: overwriting with inline CBV emits Buf { clear_img: true }.
        let payload = (0x6000_0000u64 & ((1 << 47) - 1)) | (128u64 << 47);
        let cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];
        let res_buf_words = [VIEW_TAG, 0, 1];
        let p_payload = 0x7000_0000u64 & ((1 << 40) - 1);
        let placed_typed_words = [VIEW_TAG, p_payload as u32, ((p_payload >> 32) as u32) | (2 << 30)];

        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: cbv_words },
                SlotRead { addr: heap_start + 64, words: res_buf_words },
                SlotRead { addr: heap_start + 96, words: placed_typed_words },
            ],
            0,
        );
        assert_eq!(out.buf_count, 3);
        assert_eq!(out.fallback_count, 0);
        assert!(matches!(out.items[0], ChunkItem::Buf { clear_img: true, cbv: true, .. }));
        assert!(matches!(
            out.items[1],
            ChunkItem::Buf { fidx: 2, clear_img: false, buf_addr: 0x5000_0010, .. }
        ));
        assert!(matches!(
            out.items[2],
            ChunkItem::Buf { fidx: 3, clear_img: false, buf_addr: 0x7000_0000, .. }
        ));
        assert!(matches!(
            out.sharded[2].as_slice(),
            [crate::descjob::Job::Buf(crate::descjob::BufJob { index: 2, len: 32, texel: Some((true, 42)), .. })]
        ));
        assert!(matches!(
            out.sharded[3].as_slice(),
            [crate::descjob::Job::Buf(crate::descjob::BufJob { index: 3, texel: Some((true, 42)), .. })]
        ));
        assert!(
            out.uav_bufs.is_empty(),
            "CBV and SRV buffer views must not be recorded as GPU-written UAVs"
        );
    }

    #[test]
    fn fast_parallel_uav_buf_records_gpu_written_range_349() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);
        let mut table = ViewTable::default();
        // View 0: resource UAV raw buffer (kind == 1, !cbv) at 0x5000_0000 + 16, len 64.
        // UAV union starts at word 2: FirstElement at [2..4], NumElements at [4], Flags at [8].
        let uav_desc = [39u32, 1, 4, 0, 16, 0, 0, 0, 1, 0];
        // View 1: resource SRV buffer (kind == 0, !cbv) at 0x5000_0000 + 16, len 64.
        // SRV union starts at word 4: FirstElement at [4..6], NumElements at [6].
        let srv_desc = [42u32, 1, 0, 0, 4, 0, 16, 0, 0, 0];
        table.entries.push((View::Unordered { resource: 100, counter: 0, desc: Some(uav_desc) }, 1));
        table.entries.push((View::Shader { resource: 100, desc: Some(srv_desc) }, 1));
        let mut buffers = HashMap::default();
        buffers.insert(100, (0x5000_0000, 4096));
        let stale_words = HashMap::default();
        let mut known = crate::fx::HashSet::default();
        known.insert(100);
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &non_null_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            sampler_epoch_ok: false,
            pacing: None,
        };
        let uav_words = [VIEW_TAG, 0, 1];
        let srv_words = [VIEW_TAG, 1, 1];
        let payload = (0x6000_0000u64 & ((1 << 47) - 1)) | (128u64 << 47);
        let cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];

        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: uav_words },
                SlotRead { addr: heap_start + 64, words: srv_words },
                SlotRead { addr: heap_start + 96, words: cbv_words },
            ],
            0,
        );
        assert_eq!(out.buf_count, 3);
        assert_eq!(out.fallback_count, 0);
        assert_eq!(
            out.uav_bufs,
            vec![(0x5000_0010, 64)],
            "only the UAV buffer view must be recorded for shadow_gpu_written (#349)"
        );
    }

    #[test]
    fn non_view_on_non_null_slot_preshards_job_null() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);
        let table = ViewTable::default();
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        non_null_slots.insert(5);
        let mut buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        buffer_slots.insert(5);
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: true,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let bad = [0x3f80_0000, 0, 0];
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr: heap_start + 5 * 32, words: bad }], 0);
        assert_eq!(
            out.items,
            vec![ChunkItem::NullPresharded { addr: heap_start + 5 * 32, fidx: 5, cache_fast: true, words: bad, kind: NullKind::NotAView, clear_img: false }]
        );
        assert!(matches!(
            out.sharded[5 & (crate::descjob::DESC_SHARDS - 1)].as_slice(),
            [crate::descjob::Job::Null { index: 5, zero_stride: true, clear_img: false }]
        ));
    }

    #[test]
    fn decode_buf_view_supports_placed_non_zero_first_element() {
        let mut desc = [0u32; 10];
        desc[0] = 42; // DXGI_FORMAT_R32_UINT (4 bytes/elem)
        desc[1] = 1; // Buffer
        desc[4] = 8; // FirstElement = 8 -> off = 32
        desc[6] = 100; // NumElements = 100 -> clamped to rsize - 32
        let (at, len, _entry, texel, zero) = decode_buf_view(true, &desc, 0x8000_0000, 128, 4, 4).unwrap();
        assert!(!zero);
        assert_eq!(at, 0x8000_0020);
        assert_eq!(len, 96);
        assert_eq!(texel, Some((true, 42)));
    }

    #[test]
    fn decode_buf_view_keeps_16bit_float_views_on_fast_path() {
        let mut desc = [0u32; 10];
        desc[1] = 1; // Buffer
        desc[6] = 16; // NumElements

        // DXGI_FORMAT_R16G16B16A16_FLOAT (10) and R16_FLOAT (54) stay on the parallel fast path
        // because immutable R16*_UINT companions live at `index + RAW_TWIN` (#143, #162).
        for fmt in [10u32, 54u32, 12u32] {
            desc[0] = fmt;
            let (_at, _len, _entry, texel, zero) =
                decode_buf_view(true, &desc, 0x8000_0000, 128, 4, 4).unwrap();
            assert!(!zero);
            assert_eq!(texel, Some((true, fmt)));
        }
    }

    #[test]
    fn secondary_heap_slot_idx_uses_cache_fast_false() {
        let prim_slots = 64u32;
        let sec_slots = 32u32;
        let slot_cap = prim_slots + sec_slots;
        let prim_start = 0x1_0000_0000u64;
        let prim_end = prim_start + u64::from(prim_slots) * 32;
        let sec_start = 0x2_0000_0000u64;
        let sec_end = sec_start + u64::from(sec_slots) * 32;
        let view_heaps = vec![(prim_start, prim_end, 0), (sec_start, sec_end, prim_slots)];
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_heaps(&view_heaps);
        let table = ViewTable::default();
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(slot_cap));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(slot_cap));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(slot_cap));
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(slot_cap));
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots: slot_cap,
            strides_cap: u64::from(slot_cap),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: prim_slots as usize,
            view_addr_fast_len: prim_slots as usize,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let payload = (0x5000_0000u64 & ((1 << 47) - 1)) | (64u64 << 47);
        let cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr: sec_start + 7 * 32, words: cbv_words }], 0);
        assert_eq!(out.fallback_count, 0);
        assert_eq!(out.buf_count, 1);
        assert!(matches!(
            out.items.as_slice(),
            [ChunkItem::Buf { fidx: 71, cache_fast: false, cbv: true, buf_addr: 0x5000_0000, .. }]
        ));
    }

    #[test]
    fn zero_and_gone_buffer_views_resolve_null_without_fallback() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);
        let mut desc = [0u32; 10];
        desc[1] = 1; // Buffer

        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: 0, desc: Some(desc) }, 1));
        table.entries.push((View::Unordered { resource: 0xDEAD, desc: Some(desc), counter: 0 }, 2));

        let buffers = HashMap::default();
        let mut gone_ids = crate::fx::HashSet::default();
        gone_ids.insert(0xDEADu64);
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        non_null_slots.insert(2);
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &gone_ids,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let w_srv = [VIEW_TAG, 0, 1];
        let w_uav = [VIEW_TAG, 1, 2];
        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: w_srv },
                SlotRead { addr: heap_start + 64, words: w_uav },
            ],
            0,
        );
        assert_eq!(out.fallback_count, 0);
        assert_eq!(out.fb_buf_no_res, 0);
        assert_eq!(
            out.items,
            vec![
                ChunkItem::NullAlready {
                    addr: heap_start + 32,
                    fidx: 1,
                    cache_fast: true,
                    words: w_srv,
                    kind: NullKind::GoneBuf,
                },
                ChunkItem::NullPresharded {
                    addr: heap_start + 64,
                    fidx: 2,
                    cache_fast: true,
                    words: w_uav,
                    kind: NullKind::GoneBuf,
                    clear_img: false,
                },
            ]
        );
        // `cache_words_for` preserves `VIEW_TAG` words for GoneBuf entries (never NON_VIEW_WORDS).
        assert_eq!(cache_words_for(w_srv), w_srv);
        assert_eq!(cache_words_for(w_uav), w_uav);
    }

    #[test]
    fn zero_and_gone_texture_uav_views_resolve_in_workers() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);
        let mut desc = [0u32; 10];
        desc[1] = 4; // Texture2D

        let mut table = ViewTable::default();
        table.entries.push((View::Unordered { resource: 0, desc: Some(desc), counter: 0 }, 1));
        table.entries.push((View::Unordered { resource: 0xBEEF, desc: Some(desc), counter: 0 }, 2));

        let buffers = HashMap::default();
        let mut gone_ids = crate::fx::HashSet::default();
        gone_ids.insert(0xBEEFu64);
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let null_vk_img: ash::vk::Image = ash::vk::Handle::from_raw(0x1111);
        let null_vk_view: ash::vk::ImageView = ash::vk::Handle::from_raw(0x2222);
        let null_img = crate::Img {
            image: null_vk_img,
            mem: ash::vk::DeviceMemory::null(),
            desc: ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 1,
                height: 1,
                depth_or_array: 1,
                mips: 1,
                format: 28,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 4,
            },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        };
        let mut nulls = HashMap::default();
        nulls.insert((4u32, true), (null_img, null_vk_view));

        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &gone_ids,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &nulls,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let w_zero = [VIEW_TAG, 0, 1];
        let w_gone = [VIEW_TAG, 1, 2];
        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: w_zero },
                SlotRead { addr: heap_start + 64, words: w_gone },
            ],
            0,
        );
        assert_eq!(out.fallback_count, 0);
        assert_eq!(out.tex_count, 1);
        assert_eq!(
            out.items,
            vec![
                ChunkItem::Tex {
                    addr: heap_start + 32,
                    fidx: 1,
                    cache_fast: true,
                    words: w_zero,
                    resource: 0,
                    image: null_vk_img,
                    view: null_vk_view,
                    srv: false,
                    known_placed: false,
                    clamped: false,
                },
                ChunkItem::NullAlready {
                    addr: heap_start + 64,
                    fidx: 2,
                    cache_fast: true,
                    words: w_gone,
                    kind: NullKind::GoneBuf,
                },
            ]
        );
    }

    #[test]
    fn parallel_slot_prep_into_reuses_chunk_buffers_without_stale_state() {
        let mut table = ViewTable::default();
        let heap_slots = 4096u32;
        let heap_start = 0x5000_0000u64;
        let view_heaps = vec![(heap_start, heap_start + u64::from(heap_slots) * 32, 0)];
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_heaps(&view_heaps);
        let stale_words = HashMap::default();
        let mut buffers = HashMap::default();
        buffers.insert(1u64, (0x1000_0000u64, 4096u64));
        table.entries.push((View::Constant { address: 0x2000_0000, size: 256 }, 1));
        table.entries.push((View::Constant { address: 0x3000_0000, size: 512 }, 1));
        let gone_ids = crate::fx::HashSet::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let nulls = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &gone_ids,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &nulls,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let mut reads1 = Vec::with_capacity(1024);
        for i in 0..1024u32 {
            reads1.push(SlotRead { addr: heap_start + u64::from(i) * 32, words: [VIEW_TAG, 0, 1] });
        }
        let mut chunks = Vec::new();
        let n1 = prepare_slots_parallel_into(&snap, &reads1, 4, &mut chunks);
        assert_eq!(n1, 4);
        let cap0 = chunks[0].items.capacity();
        let cap_ptr = chunks[0].items.as_ptr();

        // Second call with smaller count and a different view index must reset counters cleanly and keep allocation.
        let mut reads2 = Vec::with_capacity(600);
        for i in 0..600u32 {
            reads2.push(SlotRead { addr: heap_start + u64::from(i + 1500) * 32, words: [VIEW_TAG, 1, 1] });
        }
        let n2 = prepare_slots_parallel_into(&snap, &reads2, 4, &mut chunks);
        assert_eq!(n2, 3);
        assert_eq!(chunks[0].items.as_ptr(), cap_ptr);
        assert_eq!(chunks[0].items.capacity(), cap0);
        let total_bufs: usize = chunks[..n2].iter().map(|c| c.buf_count).sum();
        assert_eq!(total_bufs, 600);
        assert!(chunks[0].items.iter().all(|it| matches!(it, ChunkItem::Buf { buf_addr: 0x3000_0000, .. })));
    }

    #[test]
    fn parallel_sharded_fast_commit_matches_serial_state() {
        let mut table = ViewTable::default();
        let heap_slots = 65536u32;
        let heap_start = 0x6000_0000u64;
        let view_heaps = vec![(heap_start, heap_start + u64::from(heap_slots) * 32, 0)];
        let mut slot_cache_par = crate::slotcache::SlotCache::default();
        let mut slot_cache_ser = crate::slotcache::SlotCache::default();
        slot_cache_par.set_fast_heaps(&view_heaps);
        slot_cache_ser.set_fast_heaps(&view_heaps);
        let mut view_addr_par: crate::slotcache::Paged<u64> = crate::slotcache::Paged::default();
        let mut view_addr_ser: crate::slotcache::Paged<u64> = crate::slotcache::Paged::default();
        view_addr_par.set_fast_heaps(&view_heaps);
        view_addr_ser.set_fast_heaps(&view_heaps);

        let mut buf_desc = [0u32; 10];
        buf_desc[0] = 39; // R32_TYPELESS raw SRV
        buf_desc[1] = 1; // Buffer
        buf_desc[6] = 256; // NumElements (`SRV_UNION + 2`)
        table.entries.push((View::Constant { address: 0x2000_0000, size: 256 }, 1));
        table.entries.push((View::Shader { resource: 1, desc: Some(buf_desc) }, 1));

        let stale_words = HashMap::default();
        let mut buffers = HashMap::default();
        buffers.insert(1u64, (0x1000_0000u64, 4096u64));
        let mut known = crate::fx::HashSet::default();
        known.insert(1u64);
        let gone_ids = crate::fx::HashSet::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let nulls = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_par = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut buf_par = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_ser = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut buf_ser = crate::slotcache::SlotBits::new(u64::from(heap_slots));

        let mut reads = Vec::with_capacity(4096);
        let mut expected_entries = Vec::with_capacity(4096);
        for k in 0..4096u32 {
            // Stride across all 8 summary shards (`(fidx >> 12) & 7`) and test CBV, SRV, NullPresharded, NullAlready.
            let fidx = (k * 16).min(heap_slots - 1);
            let addr = heap_start + u64::from(fidx) * 32;
            match k % 4 {
                0 => {
                    // CBV
                    buf_par.insert(fidx);
                    buf_ser.insert(fidx);
                    let w = [VIEW_TAG, 0, 1];
                    reads.push(SlotRead { addr, words: w });
                    expected_entries.push((addr, fidx, w, Some(0x2000_0000u64), false, true));
                }
                1 => {
                    // SRV Buffer
                    let w = [VIEW_TAG, 1, 1];
                    reads.push(SlotRead { addr, words: w });
                    expected_entries.push((addr, fidx, w, Some(0x1000_0000u64), true, true));
                }
                2 => {
                    // NullPresharded (previously non-null & buffer)
                    non_null_par.insert(fidx);
                    non_null_ser.insert(fidx);
                    buf_par.insert(fidx);
                    buf_ser.insert(fidx);
                    let w = [0x3f80_0000, k, 0];
                    reads.push(SlotRead { addr, words: w });
                    expected_entries.push((addr, fidx, NON_VIEW_WORDS, None, false, false));
                }
                _ => {
                    // NullAlready (neither non-null nor buffer)
                    let w = [0x3f80_0000, k, 0];
                    reads.push(SlotRead { addr, words: w });
                    expected_entries.push((addr, fidx, NON_VIEW_WORDS, None, false, false));
                }
            }
        }

        let snap = SlotPrepSnap {
            slot_cache: slot_cache_par.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &gone_ids,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &nulls,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_par,
            buffer_slots: &buf_par,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: slot_cache_par.fast_len(),
            view_addr_fast_len: view_addr_par.fast_len(),
            bits_words_len: buf_par.words_len().min(non_null_par.words_len()),
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let mut chunks = Vec::new();
        let n_chunks = prepare_slots_parallel_into(&snap, &reads, 8, &mut chunks);
        assert_eq!(chunks[..n_chunks].iter().map(|c| c.items.len()).sum::<usize>(), 0);
        assert_eq!(chunks[..n_chunks].iter().map(|c| c.fast_buf_count + c.fast_null_count).sum::<usize>(), 4096);

        let (slot_cache_ptr, slot_cache_len) = slot_cache_par.fast_mut_ptr();
        let (view_addr_ptr, view_addr_len) = view_addr_par.fast_mut_ptr();
        let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buf_par.raw_mut_parts();
        let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = non_null_par.raw_mut_parts();
        let (image_words_ptr, image_words_len, image_summary_ptr) = image_slots.raw_mut_parts();
        let mut uav_img_par = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_img_par.raw_mut_parts();
        let ctx = FastCommitCtx {
            slot_cache_ptr,
            slot_cache_len,
            view_addr_ptr,
            view_addr_len,
            buf_words_ptr,
            buf_words_len,
            buf_summary_ptr,
            non_null_words_ptr,
            non_null_words_len,
            non_null_summary_ptr,
            image_words_ptr,
            image_words_len,
            image_summary_ptr,
            uav_image_words_ptr,
            uav_image_words_len,
            uav_image_summary_ptr,
            shown0_ptr: std::ptr::null_mut(),
            shown0_len: 0,
            slot_img_ptr: std::ptr::null_mut(),
            slot_img_len: 0,
        };
        commit_fast_parallel(&ctx, &chunks[..n_chunks], 8);

        for (addr, fidx, words, buf_addr, is_buf, is_nn) in expected_entries {
            if let Some(ba) = buf_addr {
                view_addr_ser.insert_at(addr, Some(fidx), ba);
                assert_eq!(view_addr_par.get_shared(addr), ba);
            }
            slot_cache_ser.insert_at(addr, Some(fidx), words);
            if is_buf { buf_ser.insert(fidx); } else { buf_ser.remove(fidx); }
            if is_nn { non_null_ser.insert(fidx); } else { non_null_ser.remove(fidx); }

            assert_eq!(slot_cache_par.get_shared(addr), slot_cache_ser.get_shared(addr));
            assert_eq!(buf_par.contains(fidx), buf_ser.contains(fidx));
            assert_eq!(non_null_par.contains(fidx), non_null_ser.contains(fidx));
        }
    }

    #[test]
    fn preshards_srv_blobs_and_image_slot_nulls_on_workers() {
        use ash::vk::Handle;
        use frame::views::{VIEW_TAG, View};

        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 16u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_range(heap_start, heap_end);

        let img_handle = ash::vk::Image::from_raw(0x1111);
        let view_handle = ash::vk::ImageView::from_raw(0x2222);
        let res_id = 0x9001u64;
        let img = crate::Img {
            image: img_handle,
            mem: ash::vk::DeviceMemory::null(),
            desc: ResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array: 1,
                mips: 1,
                format: 87,
                samples: 1,
                quality: 0,
                layout: 0,
                alignment: 0,
                flags: 0,
            },
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        };
        let mut images = HashMap::default();
        images.insert(res_id, img);
        let mut known = crate::fx::HashSet::default();
        known.insert(res_id);
        let mut desc = [0u32; 10];
        desc[1] = 4; // Texture2D
        let mut views = HashMap::default();
        let vk_key = crate::ViewKey {
            image: img_handle,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
            min_lod: 0,
            comps: crate::viewdesc::components(true, &desc, false),
        };
        views.insert(vk_key, view_handle);
        let mut img_blobs = HashMap::default();
        let mut blob = crate::Blob::new(32);
        blob.data[0] = 0xAB;
        img_blobs.insert((0u32, view_handle.as_raw()), blob);

        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: res_id, desc: Some(desc) }, 1));

        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        image_slots.insert(2);
        image_slots.insert(3);
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        non_null_slots.insert(2);
        non_null_slots.insert(3);
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let slot_img = vec![0u64, 0, res_id, res_id];
        let shown0 = vec![0u64, 0, img_handle.as_raw(), img_handle.as_raw()];

        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: heap_slots as usize,
            view_addr_fast_len: heap_slots as usize,
            bits_words_len: 1,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &img_blobs,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let w_srv = [VIEW_TAG, 0, 1];
        let w_bad = [0x3f80_0000, 0, 0];
        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: w_srv }, // slot 1: new slot -> FastCommit op=5
                SlotRead { addr: heap_start + 64, words: w_srv }, // slot 2: matching slot_img+shown0 -> FastCommit op=4
                SlotRead { addr: heap_start + 96, words: w_bad }, // slot 3: image_slots set -> FastCommit op=2 (resource=1)
            ],
            0,
        );
        assert_eq!(out.tex_count, 2);
        assert_eq!(out.fast_tex_count, 2);
        assert_eq!(out.fast_null_count, 1);
        assert!(out.items.is_empty());
        assert!(matches!(
            out.fast_commits[fast_commit_shard(2)].as_slice(),
            [
                FastCommit { fidx: 1, op: FastOp::TexTransition, resource: 0, .. },
                FastCommit { fidx: 2, op: FastOp::TexSame, .. },
                FastCommit { fidx: 3, op: FastOp::NullPresharded, resource: 1, .. }
            ]
        ));
        assert_eq!(out.tex_img_deltas, vec![(0, img_handle.as_raw()), (img_handle.as_raw(), 0)]);
        assert_eq!(out.tex_res_deltas, vec![(res_id, 0, 3)]);
    }

    #[test]
    fn active_structure_view_slot_bypasses_fast_commit_for_non_as_overwrite() {
        let heap_start = 0x1_0000u64;
        let heap_slots = 8u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_ranges(&[(heap_start, heap_end)]);
        let mut structure_views = std::collections::HashMap::default();
        structure_views.insert(1, crate::rtas::StructureViewBinding {
            slot: 1,
            guest_va: 0xda10_0000,
            last_seen_frame: 1,
            tlas_device_address: 0x9000,
        });

        let table = ViewTable::default();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let images = HashMap::default();
        let views = HashMap::default();

        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: heap_slots as usize,
            view_addr_fast_len: heap_slots as usize,
            bits_words_len: 1,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &structure_views,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let out = prepare_slots_chunk(
            &snap,
            &[SlotRead { addr: heap_start + 32, words: [0x3f80_0000, 0, 0] }],
            0,
        );
        assert!(out.fast_commits.iter().all(Vec::is_empty));
        assert!(matches!(out.items.as_slice(), [ChunkItem::NullAlready { fidx: 1, .. }]));
    }

    #[test]
    fn coalesce_unique_slots_keeps_last_write_per_addr_and_rejects_deduped() {
        let mut out = Vec::new();
        let batch = [
            SlotRead { addr: 0x100, words: [1, 2, 3] },
            SlotRead { addr: 0x200, words: [4, 5, 6] },
            SlotRead { addr: 0x100, words: [7, 8, 9] },
        ];
        assert!(coalesce_unique_slots(&batch, &mut out));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].addr, 0x200);
        assert_eq!(out[1].addr, 0x100);
        assert_eq!(out[1].words, [7, 8, 9]);

        let with_deduped = [SlotRead { addr: 0x100 | DEDUPED, words: [1, 2, 3] }];
        assert!(!coalesce_unique_slots(&with_deduped, &mut out));
    }

    #[test]
    fn slotprep_fastpaths_placed_target_transient_op5_sampler_and_struct_view() {
        use ash::vk::Handle;
        let heap_start = 0x1_0000u64;
        let heap_slots = 16u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let sampler_start = 0x5_0000u64;
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_ranges(&[(heap_start, heap_end)]);

        let res_id = 0x8000_0000_0000_0001u64;
        let img_handle = ash::vk::Image::from_raw(0x1111);
        let view_handle = ash::vk::ImageView::from_raw(0x2222);
        let desc_res = crate::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 1,
            format: 87,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        let img = crate::Img {
            image: img_handle,
            mem: ash::vk::DeviceMemory::null(),
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            bpp: 4,
            mips: 1,
            layers: 1,
            depth: false,
            desc: desc_res,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        };
        let mut images = HashMap::default();
        images.insert(res_id, img);
        let mut known = crate::fx::HashSet::default();
        known.insert(res_id);
        let mut desc = [0u32; 10];
        desc[1] = 4; // Texture2D
        let mut views = HashMap::default();
        let vk_key = crate::ViewKey {
            image: img_handle,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
            min_lod: 0,
            comps: crate::viewdesc::components(true, &desc, false),
        };
        views.insert(vk_key, view_handle);
        let mut img_blobs = HashMap::default();
        let mut blob = crate::Blob::new(32);
        blob.data[0] = 0xCD;
        img_blobs.insert((0u32, view_handle.as_raw()), blob);

        let mut placed_ids = HashMap::default();
        let mut res_words = [0u32; 14];
        res_words[0] = 3; // Texture2D
        res_words[4] = 64; // width
        res_words[6] = 64; // height
        res_words[7] = 1 | (1 << 16); // depth_or_array=1, mips=1
        res_words[8] = 87; // format
        res_words[9] = 1; // samples=1
        let placed_addr = 0x9000_0000u64;
        placed_ids.insert((placed_addr, res_words), res_id);

        let mut rest_tex = [0u32; 14];
        rest_tex[1] = 4;

        let mut struct_desc = [0u32; 10];
        struct_desc[1] = crate::viewdesc::SRV_STRUCTURE;
        struct_desc[4] = 0x1234_5600;
        struct_desc[5] = 0x0000_0001;

        let samp_words = [1u32; 13];
        let mut sampler_cache = HashMap::default();
        let mut sblob = crate::Blob::new(32);
        sblob.data[0] = 0x55;
        sampler_cache.insert(samp_words, (ash::vk::Sampler::from_raw(0x3333), sblob));
        let mut sampler_heaps = HashMap::default();
        sampler_heaps.insert(1, crate::Heap { kind: 1, start: sampler_start, count: 64, base: 0 });

        let mut table = ViewTable::default();
        table.shapes.push((false, res_words, rest_tex));
        table.entries.push((View::Shader { resource: 0, desc: Some(struct_desc) }, 1));
        table.entries.push((View::Sampler(samp_words), 2));
        let placed_payload = placed_addr & ((1 << 40) - 1);
        let placed_w = [VIEW_TAG, placed_payload as u32, ((placed_payload >> 32) as u32) | (2 << 30)];

        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let slot_img = vec![0u64; 16];
        let shown0 = vec![0u64; 16];

        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: heap_slots as usize,
            view_addr_fast_len: heap_slots as usize,
            bits_words_len: 1,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &img_blobs,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &sampler_cache,
            sampler_heaps: &sampler_heaps,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let out = prepare_slots_chunk(
            &snap,
            &[
                SlotRead { addr: heap_start + 32, words: placed_w },  // slot 1: transient placed tex -> FastCommit op=5
                SlotRead { addr: heap_start + 64, words: [VIEW_TAG, 0, 1] },  // slot 2: SRV_STRUCTURE -> StructView
                SlotRead { addr: sampler_start + 16, words: [VIEW_TAG, 1, 2] }, // sampler slot 1 -> SamplerPresharded
            ],
            0,
        );
        assert_eq!(out.fallback_count, 0, "none of transient placed tex, struct view, or cached sampler should fallback");
        assert_eq!(out.fast_tex_count, 1);
        assert!(matches!(
            out.fast_commits[fast_commit_shard(1)].as_slice(),
            [FastCommit { fidx: 1, op: FastOp::TexTransition, resource, .. }] if *resource == res_id
        ));
        assert_eq!(out.tex_img_deltas, vec![(0, img_handle.as_raw())]);
        assert_eq!(out.tex_res_deltas, vec![(0, res_id, 1)]);
        assert!(matches!(out.items[0], ChunkItem::StructView { fidx: 2, at: 0x1_1234_5600, .. }));
        assert!(matches!(out.items[1], ChunkItem::SamplerPresharded { .. }));
        let _ = &known;
    }

    #[test]
    fn non_known_resource_falls_back_in_slotprep_even_if_present_in_backend() {
        use ash::vk::Handle;
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_range(heap_start, heap_end);

        let mut buf_desc = [0u32; 10];
        buf_desc[0] = 39;
        buf_desc[1] = 1;
        buf_desc[6] = 64;
        let mut tex_desc = [0u32; 10];
        tex_desc[0] = 28;
        tex_desc[1] = 4;
        tex_desc[2] = 0x0000_1688;
        tex_desc[4] = 0;
        tex_desc[5] = 1;

        let buf_id = 0x1111u64;
        let tex_id = 0x2222u64;
        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: buf_id, desc: Some(buf_desc) }, 1));
        table.entries.push((View::Shader { resource: tex_id, desc: Some(tex_desc) }, 2));

        let mut buffers = HashMap::default();
        buffers.insert(buf_id, (0x5000_0000u64, 4096u64));
        let vk_img = ash::vk::Image::from_raw(0x7777);
        let vk_view = ash::vk::ImageView::from_raw(0x8888);
        let img = crate::Img {
            image: vk_img,
            mem: ash::vk::DeviceMemory::null(),
            desc: frame::d3d::ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 64,
                height: 64,
                depth_or_array: 1,
                mips: 1,
                format: 28,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 0,
            },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        };
        let mut images = HashMap::default();
        images.insert(tex_id, img);
        let mut views = HashMap::default();
        views.insert(
            crate::ViewKey {
                image: vk_img,
                ty: ash::vk::ImageViewType::TYPE_2D,
                fmt: ash::vk::Format::R8G8B8A8_UNORM,
                mip: 0,
                mips: 1,
                layer: 0,
                layers: 1,
                min_lod: 0,
                comps: crate::viewdesc::components(true, &tex_desc, false),
            },
            vk_view,
        );

        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let view_heaps = vec![(heap_start, heap_end, 0)];
        let known_empty = crate::fx::HashSet::default();
        let mut known_both = crate::fx::HashSet::default();
        known_both.insert(buf_id);
        known_both.insert(tex_id);

        let reads = [
            SlotRead { addr: heap_start + 32, words: [VIEW_TAG, 0, 1] },
            SlotRead { addr: heap_start + 64, words: [VIEW_TAG, 1, 2] },
        ];
        // Neither resource is in `known`: both must fall back so `slot_read_one` runs `self.obj`.
        let snap_unknown = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known_empty,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &image_slots,
            buffer_slots: &image_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            slot_cache_fast_len: 0,
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let out_unknown = prepare_slots_chunk(&snap_unknown, &reads, 0);
        assert_eq!(out_unknown.fallback_count, 2);
        assert_eq!(out_unknown.buf_count, 0);
        assert_eq!(out_unknown.tex_count, 0);

        // Once both are `known`, both take the fast path.
        let snap_known = SlotPrepSnap { known: &known_both, ..snap_unknown };
        let out_known = prepare_slots_chunk(&snap_known, &reads, 0);
        assert_eq!(out_known.fallback_count, 0);
        assert_eq!(out_known.buf_count, 1);
        assert_eq!(out_known.tex_count, 1);
    }

    #[test]
    fn preexisting_stale_words_do_not_trigger_commit_invalidation() {
        let mut slot_cache = crate::slotcache::SlotCache::default();
        let mut stale_words = HashMap::default();
        let mut stale_gen = 0u64;
        let mut superseded = Vec::new();
        let mut uncache = Vec::new();

        // Empty drain must not bump stale_gen.
        record_superseded_slots(&mut slot_cache, &mut stale_words, &mut stale_gen, &mut superseded, &mut uncache);
        assert_eq!(stale_gen, 0);

        // Pre-existing supersede before commit: stored in stale_words and bumps stale_gen once.
        let stale_addr = 0x1000_0020u64;
        let other_addr = 0x1000_0040u64;
        let words = [frame::views::VIEW_TAG, 1, 2];
        slot_cache.insert(stale_addr, words);
        slot_cache.insert(other_addr, [frame::views::VIEW_TAG, 3, 4]);
        superseded.push(stale_addr);
        record_superseded_slots(&mut slot_cache, &mut stale_words, &mut stale_gen, &mut superseded, &mut uncache);
        assert_eq!(stale_gen, 1);
        assert_eq!(stale_words.get(&stale_addr), Some(&words));

        // Entering commit with non-empty stale_words must NOT report mid-commit invalidation
        // when no new supersede or base replacement occurred.
        let stale_gen0 = stale_gen;
        let base_rep0 = 7u64;
        assert!(!commit_invalidated(stale_gen0, stale_gen, base_rep0, base_rep0));

        // Even an `uncache`-only drain leaves stale_gen unchanged.
        uncache.push(other_addr);
        record_superseded_slots(&mut slot_cache, &mut stale_words, &mut stale_gen, &mut superseded, &mut uncache);
        assert!(!commit_invalidated(stale_gen0, stale_gen, base_rep0, base_rep0));

        // A new mid-commit supersede or a base replacement must invalidate and bail.
        slot_cache.insert(other_addr, [frame::views::VIEW_TAG, 5, 6]);
        superseded.push(other_addr);
        record_superseded_slots(&mut slot_cache, &mut stale_words, &mut stale_gen, &mut superseded, &mut uncache);
        assert!(commit_invalidated(stale_gen0, stale_gen, base_rep0, base_rep0));
        assert!(commit_invalidated(stale_gen0, stale_gen0, base_rep0, base_rep0 + 1));
    }

    #[test]
    fn slotprep_buf_to_tex_and_per_slot_paced_set_use_op5_fast_commit() {
        use ash::vk::Handle;
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 16u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let res_id = 100u64;
        let img_handle = ash::vk::Image::from_raw(0x2222);
        let view_handle = ash::vk::ImageView::from_raw(0x3333);

        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_range(heap_start, heap_end);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_ranges(&[(heap_start, heap_end)]);

        let desc = [0u32; 10];
        let mut images = HashMap::default();
        let rdesc = crate::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 1,
            format: 87,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        images.insert(res_id, crate::Img {
            image: img_handle,
            mem: ash::vk::DeviceMemory::null(),
            desc: rdesc,
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        });
        let mut views = HashMap::default();
        views.insert(crate::ViewKey {
            image: img_handle,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::B8G8R8A8_UNORM,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
            min_lod: 0,
            comps: crate::viewdesc::components(true, &desc, false),
        }, view_handle);
        let mut img_blobs = HashMap::default();
        let mut blob = crate::Blob::new(32);
        blob.data[0] = 0xAB;
        img_blobs.insert((0u32, view_handle.as_raw()), blob);

        let mut res_words = [0u32; 14];
        res_words[0] = 3;
        res_words[4] = 64;
        res_words[6] = 64;
        res_words[7] = 1 | (1 << 16);
        res_words[8] = 87;
        res_words[9] = 1;
        let placed_addr = 0x9000_0000u64;
        let mut placed_ids = HashMap::default();
        placed_ids.insert((placed_addr, res_words), res_id);

        let mut rest_tex = [0u32; 14];
        rest_tex[1] = 4;
        let mut table = ViewTable::default();
        table.shapes.push((false, res_words, rest_tex));
        let placed_payload = placed_addr & ((1 << 40) - 1);
        let placed_w = [VIEW_TAG, placed_payload as u32, ((placed_payload >> 32) as u32) | (2 << 30)];

        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        buffer_slots.insert(1);
        non_null_slots.insert(1);
        let mut slot_img = vec![0u64; 16];
        let mut shown0 = vec![0u64; 16];
        // Test pre-existing paced address for a different slot: slot 1 must still take op=5,
        // and transition cleanly from buffer_slots to image_slots with stride zeroing jobs.
        let mut paced_other = crate::fx::HashMap::<u64, u8>::default();
        paced_other.insert(heap_start + 64, 2);

        let view_heaps = vec![(heap_start, heap_end, 0)];
        let buffers = HashMap::default();
        let stale_words = HashMap::default();
        let known = crate::fx::HashSet::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let desc_cnt = [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]];
        let out = {
            let snap = SlotPrepSnap {
                slot_cache: slot_cache.snap(),
                stale_words: &stale_words,
                table: &table,
                view_heaps: &view_heaps,
                buffers: &buffers,
                gone_ids: &EMPTY_GONE,
                known: &known,
                placed_ids: &placed_ids,
                targets_at: &targets_at,
                held_from: &held_from,
                images: &images,
                views: &views,
                nulls: &EMPTY_NULLS,
                partial_min_lod: &partial_min_lod,
                read_hooks: &read_hooks,
                image_slots: &image_slots,
                uav_image_slots: &EMPTY_BITS,
                non_null_slots: &non_null_slots,
                buffer_slots: &buffer_slots,
                instance: None,
                phys: ash::vk::PhysicalDevice::null(),
                heap_slots,
                strides_cap: u64::from(heap_slots),
                slot_cache_fast_len: heap_slots as usize,
                view_addr_fast_len: heap_slots as usize,
                bits_words_len: 1,
                retry_bloom: None,
                sample_nav: false,
                sample_az: false,
                stride_owed_none: true,
                view_align: 4,
                texel_align: 4,
                fast_aside: true,
                has_strides: true,
                index_slots: true,
                min_lod_supported: false,
                watch_sh_tex_off: true,
                fresh_images: &EMPTY_FRESH,
                img_blobs: &img_blobs,
                slot_img: &slot_img,
                shown0: &shown0,
                desc_boff: [0, 0],
                desc_dsz: [32, 32],
                desc_cnt,
                paced_set: &paced_other,
                structure_views: &EMPTY_STRUCT_VIEWS,
                sampler_cache: &EMPTY_SAMPLERS,
                sampler_heaps: &EMPTY_HEAPS,
                sampler_size: 32,
                view_cache: &EMPTY_VIEW_CACHE,
                tex_epoch: 0,
                sampler_epoch: 0,
                placed_keys: &EMPTY_PLACED_KEYS,
                tex_keys: &EMPTY_TEX_KEYS,
                sampler_epoch_ok: true,
            pacing: None,
            };
            prepare_slots_chunk(&snap, &[SlotRead { addr: heap_start + 32, words: placed_w }], 0)
        };
        assert!(out.items.is_empty(), "Buf -> Tex transition with paced_other should stay on FastCommit TexTransition");
        assert_eq!(out.fast_tex_count, 1);
        assert!(matches!(out.fast_commits[fast_commit_shard(1)].as_slice(), [FastCommit { fidx: 1, op: FastOp::TexTransition, resource, .. }] if *resource == res_id));
        let shard = 1usize & (crate::descjob::DESC_SHARDS - 1);
        assert_eq!(out.sharded[shard].len(), 2, "expect 1 ZeroStride job + 1 texture descriptor write (sel: 0)");
        assert!(matches!(out.sharded[shard][0], crate::descjob::Job::ZeroStride { index: 1 }));
        assert!(matches!(out.sharded[shard][1], crate::descjob::Job::Bytes { sel: 0, .. }));

        // Verify applying FastCommit op=5 clears buffer_slots and sets image_slots.
        let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
        let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
        let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buffer_slots.raw_mut_parts();
        let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = non_null_slots.raw_mut_parts();
        let (image_words_ptr, image_words_len, image_summary_ptr) = image_slots.raw_mut_parts();
        let mut uav_image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_image_slots.raw_mut_parts();
        let ctx = FastCommitCtx {
            slot_cache_ptr,
            slot_cache_len,
            view_addr_ptr,
            view_addr_len,
            buf_words_ptr,
            buf_words_len,
            buf_summary_ptr,
            non_null_words_ptr,
            non_null_words_len,
            non_null_summary_ptr,
            image_words_ptr,
            image_words_len,
            image_summary_ptr,
            uav_image_words_ptr,
            uav_image_words_len,
            uav_image_summary_ptr,
            shown0_ptr: shown0.as_mut_ptr(),
            shown0_len: shown0.len(),
            slot_img_ptr: slot_img.as_mut_ptr(),
            slot_img_len: slot_img.len(),
        };
        slotprep::commit_fast_parallel(&ctx, &[out], 1);
        assert!(!buffer_slots.contains(1));
        assert!(image_slots.contains(1));
        assert!(non_null_slots.contains(1));
        assert_eq!(slot_img[1], res_id);

        // When slot 1's own address IS in paced_set, it must fall back to ChunkItem::TexPresharded (so paced_set.remove runs).
        let mut paced_self = crate::fx::HashMap::<u64, u8>::default();
        paced_self.insert(heap_start + 32, 2);
        let mut fresh_cache = crate::slotcache::SlotCache::default();
        fresh_cache.set_fast_range(heap_start, heap_end);
        let snap_paced = SlotPrepSnap {
            slot_cache: fresh_cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: heap_slots as usize,
            view_addr_fast_len: heap_slots as usize,
            bits_words_len: 1,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: true,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &img_blobs,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt,
            paced_set: &paced_self,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };
        let out_paced = prepare_slots_chunk(&snap_paced, &[SlotRead { addr: heap_start + 32, words: placed_w }], 0);
        assert_eq!(out_paced.fast_tex_count, 0);
        assert!(matches!(out_paced.items.as_slice(), [ChunkItem::TexPresharded { fidx: 1, .. }]));
    }

    #[test]
    fn slotprep_tex_to_buf_and_tex_to_null_fast_commit_clears_image_state() {
        let heap_start = 0x1_0000_0000u64;
        let heap_slots = 16u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_range(heap_start, heap_end);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_ranges(&[(heap_start, heap_end)]);

        let mut typed_desc = [0u32; 10];
        typed_desc[0] = 42;
        typed_desc[1] = 1;
        typed_desc[4] = 4;
        typed_desc[6] = 8;
        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: 0xBEEF, desc: Some(typed_desc) }, 1));
        let mut buffers = HashMap::default();
        buffers.insert(0xBEEFu64, (0x5000_0000u64, 512u64));
        let mut known = crate::fx::HashSet::default();
        known.insert(0xBEEFu64);

        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        image_slots.insert(1);
        image_slots.insert(2);
        non_null_slots.insert(1);
        non_null_slots.insert(2);
        let mut slot_img = vec![0u64, 0xAAAA, 0xBBBB, 0];
        let mut shown0 = vec![0u64, 0x1111, 0x2222, 0];

        let view_heaps = vec![(heap_start, heap_end, 0)];
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let stale_words = HashMap::default();
        let placed_ids = HashMap::default();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let images = HashMap::default();
        let views = HashMap::default();
        let out = {
            let snap = SlotPrepSnap {
                slot_cache: slot_cache.snap(),
                stale_words: &stale_words,
                table: &table,
                view_heaps: &view_heaps,
                buffers: &buffers,
                gone_ids: &EMPTY_GONE,
                known: &known,
                placed_ids: &placed_ids,
                targets_at: &targets_at,
                held_from: &held_from,
                images: &images,
                views: &views,
                nulls: &EMPTY_NULLS,
                partial_min_lod: &partial_min_lod,
                read_hooks: &read_hooks,
                image_slots: &image_slots,
                uav_image_slots: &EMPTY_BITS,
                non_null_slots: &non_null_slots,
                buffer_slots: &buffer_slots,
                instance: None,
                phys: ash::vk::PhysicalDevice::null(),
                heap_slots,
                strides_cap: u64::from(heap_slots),
                slot_cache_fast_len: heap_slots as usize,
                view_addr_fast_len: heap_slots as usize,
                bits_words_len: 1,
                retry_bloom: None,
                sample_nav: false,
                sample_az: false,
                stride_owed_none: true,
                view_align: 4,
                texel_align: 4,
                fast_aside: true,
                has_strides: false,
                index_slots: true,
                min_lod_supported: false,
                watch_sh_tex_off: true,
                fresh_images: &EMPTY_FRESH,
                img_blobs: &EMPTY_BLOBS,
                slot_img: &slot_img,
                shown0: &shown0,
                desc_boff: [0, 0],
                desc_dsz: [32, 32],
                desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
                paced_set: &EMPTY_PACED,
                structure_views: &EMPTY_STRUCT_VIEWS,
                sampler_cache: &EMPTY_SAMPLERS,
                sampler_heaps: &EMPTY_HEAPS,
                sampler_size: 32,
                view_cache: &EMPTY_VIEW_CACHE,
                tex_epoch: 0,
                sampler_epoch: 0,
                placed_keys: &EMPTY_PLACED_KEYS,
                tex_keys: &EMPTY_TEX_KEYS,
                sampler_epoch_ok: true,
            pacing: None,
            };
            prepare_slots_chunk(
                &snap,
                &[
                    SlotRead { addr: heap_start + 32, words: [VIEW_TAG, 0, 1] }, // slot 1: Tex -> Buf
                    SlotRead { addr: heap_start + 64, words: [0x3f80_0000, 0, 0] }, // slot 2: Tex -> Null
                ],
                0,
            )
        };
        assert!(out.items.is_empty(), "Tex -> Buf and Tex -> Null should fold into FastCommit");
        assert_eq!(out.fast_buf_count, 1);
        assert_eq!(out.fast_null_count, 1);
        assert_eq!(out.tex_img_deltas, vec![(0x1111, 0), (0x2222, 0)]);
        assert_eq!(out.tex_res_deltas, vec![(0xAAAA, 0, 1), (0xBBBB, 0, 2)]);
        assert!(matches!(
            out.fast_commits[fast_commit_shard(1)].as_slice(),
            [
                FastCommit { fidx: 1, op: FastOp::StorageBuf, resource: 1, .. },
                FastCommit { fidx: 2, op: FastOp::NullPresharded, resource: 1, .. }
            ]
        ));

        let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
        let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
        let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buffer_slots.raw_mut_parts();
        let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = non_null_slots.raw_mut_parts();
        let (image_words_ptr, image_words_len, image_summary_ptr) = image_slots.raw_mut_parts();
        let mut uav_image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_image_slots.raw_mut_parts();
        let ctx = FastCommitCtx {
            slot_cache_ptr,
            slot_cache_len,
            view_addr_ptr,
            view_addr_len,
            buf_words_ptr,
            buf_words_len,
            buf_summary_ptr,
            non_null_words_ptr,
            non_null_words_len,
            non_null_summary_ptr,
            image_words_ptr,
            image_words_len,
            image_summary_ptr,
            uav_image_words_ptr,
            uav_image_words_len,
            uav_image_summary_ptr,
            shown0_ptr: shown0.as_mut_ptr(),
            shown0_len: shown0.len(),
            slot_img_ptr: slot_img.as_mut_ptr(),
            slot_img_len: slot_img.len(),
        };
        slotprep::commit_fast_parallel(&ctx, &[out], 1);
        assert!(!image_slots.contains(1) && !image_slots.contains(2));
        assert!(buffer_slots.contains(1) && !buffer_slots.contains(2));
        assert!(non_null_slots.contains(1) && !non_null_slots.contains(2));
        assert_eq!(shown0[1], 0);
        assert_eq!(shown0[2], 0);
        assert_eq!(slot_img[1], 0);
        assert_eq!(slot_img[2], 0);
    }

    #[test]
    fn multi_view_heaps_partition_slots_and_root_table_origins() {
        let sec_floor = 1_245_184u32;
        let cap = crate::RAW_TWIN - crate::flatviews::SLOTS - 1;

        // Even if a secondary non-placed heap is created before the primary placed heap, it lands
        // at `sec_floor` so `[0 .. sec_floor)` remains free for the primary heap (`base = 0`).
        let (sec1_base, ov1) = crate::slotcache::alloc_view_heap_base([], 128, false, sec_floor, cap);
        assert!(!ov1);
        assert_eq!(sec1_base, sec_floor);

        let (prim_base, ovp) = crate::slotcache::alloc_view_heap_base([(sec1_base, 128)], sec_floor, true, sec_floor, cap);
        assert!(!ovp);
        assert_eq!(prim_base, 0);

        let (sec2_base, ov2) = crate::slotcache::alloc_view_heap_base(
            [(prim_base, sec_floor), (sec1_base, 128)],
            2048,
            false,
            sec_floor,
            cap,
        );
        assert!(!ov2);
        assert_eq!(sec2_base, sec_floor + 128);

        // When only a `base != 0` secondary heap exists, `set_fast_heaps` must keep `fast` empty
        // (`fast_holds -> (_, None)`) so slot indices are never treated as 0-based.
        let sec_start = 0x76a4_9e80u64;
        let sec_end = sec_start + 2048 * 32;
        let mut cache = crate::slotcache::SlotCache::default();
        cache.set_fast_heaps(&[(sec_start, sec_end, sec2_base)]);
        assert_eq!(cache.fast_len(), 0);
        cache.insert(sec_start + 17 * 32, [VIEW_TAG, 11, 22]);
        assert_eq!(cache.fast_holds(sec_start + 17 * 32, [VIEW_TAG, 11, 22]), (true, None));

        // Adding the primary `base == 0` heap populates `fast` while preserving secondary entries,
        // and primary slot 17 (`fidx = Some(17)`) stays disjoint from secondary slot 17.
        let prim_start = 0x1dac_0000u64;
        let prim_end = prim_start + 64 * 32;
        cache.set_fast_heaps(&[(prim_start, prim_end, 0), (sec_start, sec_end, sec2_base)]);
        cache.insert(prim_start + 17 * 32, [VIEW_TAG, 33, 44]);
        assert_eq!(cache.fast_holds(prim_start + 17 * 32, [VIEW_TAG, 33, 44]), (true, Some(17)));
        assert_eq!(cache.fast_holds(sec_start + 17 * 32, [VIEW_TAG, 11, 22]), (true, None));

        // Root descriptor-table origin (`u.root == 2`) shifts secondary handles by `base * 32`
        // so shaders shifting right by 5 read `sec2_base + 17` instead of primary slot `17`.
        let sec_heap = crate::Heap { kind: 0, start: sec_start, count: 2048, base: sec2_base };
        let table_handle = sec_start + 17 * 32;
        let root_word = table_handle.wrapping_sub(sec_heap.view_origin()) as u32;
        assert_eq!(root_word >> 5, sec2_base + 17);
        assert_eq!(root_word & 31, 0);

        // Destroying a secondary heap purges its range from `Paged` while leaving primary intact.
        cache.clear_range(sec_start, sec_end);
        assert_eq!(cache.fast_holds(sec_start + 17 * 32, [VIEW_TAG, 11, 22]), (false, None));
        assert_eq!(cache.fast_holds(prim_start + 17 * 32, [VIEW_TAG, 33, 44]), (true, Some(17)));
    }

    #[test]
    fn slot_addr_of_heaps_resolves_primary_and_secondary_heaps() {
        let heaps = vec![(0x1000_0000u64, 0x1000_0000 + 64 * 32, 0u32), (0x7000_0000u64, 0x7000_0000 + 32 * 32, 1024u32)];
        assert_eq!(crate::slotwrite::slot_addr_of_heaps(&heaps, 5), Some(0x1000_0000 + 5 * 32));
        assert_eq!(crate::slotwrite::slot_addr_of_heaps(&heaps, 1029), Some(0x7000_0000 + 5 * 32));
        assert_eq!(crate::slotwrite::slot_addr_of_heaps(&heaps, 64), None);
        assert_eq!(crate::slotwrite::slot_addr_of_heaps(&heaps, 1056), None);
    }

    #[test]
    fn fast_commit_ops_2_to_5_clear_stale_view_addr() {
        let heap_start = 0x1000_0000u64;
        let heap_slots = 16usize;
        let heaps = vec![(heap_start, heap_start + (heap_slots as u64) * 32, 0u32)];
        let mut slot_cache = crate::slotcache::SlotCache::default();
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        slot_cache.set_fast_heaps(&heaps);
        view_addr.set_fast_heaps(&heaps);
        for slot in 1..=4u32 {
            view_addr.insert_at(heap_start + u64::from(slot) * 32, Some(slot), 0xDEAD_0000 + u64::from(slot));
        }
        let mut buf_slots = crate::slotcache::SlotBits::new(heap_slots as u64);
        let mut nn_slots = crate::slotcache::SlotBits::new(heap_slots as u64);
        let mut img_slots = crate::slotcache::SlotBits::new(heap_slots as u64);
        let mut shown0 = vec![0u64; heap_slots];
        let mut slot_img = vec![0u64; heap_slots];
        buf_slots.insert(1);
        nn_slots.insert(1);
        let mut chunk = ChunkOut::default();
        chunk.fast_commits[0].push(FastCommit { fidx: 1, op: FastOp::NullPresharded, words: NON_VIEW_WORDS, buf_addr: 0, resource: 0 });
        chunk.fast_commits[0].push(FastCommit { fidx: 2, op: FastOp::NullAlready, words: NON_VIEW_WORDS, buf_addr: 0, resource: 0 });
        chunk.fast_commits[0].push(FastCommit { fidx: 3, op: FastOp::TexSame, words: [VIEW_TAG, 1, 2], buf_addr: 0, resource: 0 });
        chunk.fast_commits[0].push(FastCommit { fidx: 4, op: FastOp::TexTransition, words: [VIEW_TAG, 3, 4], buf_addr: 0x999, resource: 0x888 });
        chunk.fast_null_count = 2;
        chunk.fast_tex_count = 2;

        let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
        let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
        let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buf_slots.raw_mut_parts();
        let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = nn_slots.raw_mut_parts();
        let (image_words_ptr, image_words_len, image_summary_ptr) = img_slots.raw_mut_parts();
        let mut uav_img_slots = crate::slotcache::SlotBits::new(heap_slots as u64);
        let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_img_slots.raw_mut_parts();
        let ctx = FastCommitCtx {
            slot_cache_ptr, slot_cache_len, view_addr_ptr, view_addr_len,
            buf_words_ptr, buf_words_len, buf_summary_ptr,
            non_null_words_ptr, non_null_words_len, non_null_summary_ptr,
            image_words_ptr, image_words_len, image_summary_ptr,
            uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr,
            shown0_ptr: shown0.as_mut_ptr(), shown0_len: shown0.len(),
            slot_img_ptr: slot_img.as_mut_ptr(), slot_img_len: slot_img.len(),
        };
        slotprep::commit_fast_parallel(&ctx, &[chunk], 1);
        for slot in 1..=4u32 {
            assert_eq!(view_addr.get_shared(heap_start + u64::from(slot) * 32), 0, "slot {slot} view_addr not cleared");
        }
        assert!(!buf_slots.contains(1) && !nn_slots.contains(1));
        assert!(nn_slots.contains(3) && img_slots.contains(4) && shown0[4] == 0x999 && slot_img[4] == 0x888);
    }

    #[test]
    fn cache_words_for_preserves_view_tag_over_non_view_words() {
        let stale = [VIEW_TAG, 0x1234, 0x5678];
        assert_eq!(cache_words_for(stale), stale);
        assert_eq!(cache_words_for([0, 0x1234, 0x5678]), NON_VIEW_WORDS);
    }

    #[test]
    fn decode_user_view_addr_distinguishes_rt_nulled_from_zero() {
        assert_eq!(crate::VulkanBackend::decode_user_view_addr(crate::VulkanBackend::RT_NULLED_VIEW_ADDR), (0, true));
        assert_eq!(crate::VulkanBackend::decode_user_view_addr(0), (0, false));
        assert_eq!(crate::VulkanBackend::decode_user_view_addr(0x1_0000_2000), (0x1_0000_2000, false));
    }

    #[test]
    fn uav_image_slot_routes_srv_to_texpresharded_and_fast_commit_clears_uav_bit() {
        use ash::vk::Handle;
        let heap_start = 0x2_0000_0000u64;
        let heap_slots = 16u32;
        let heaps = vec![(heap_start, heap_start + u64::from(heap_slots) * 32, 0u32)];

        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_heaps(&heaps);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_heaps(&heaps);
        let mut buf_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut nn_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut img_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut uav_img_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        img_slots.insert(1);
        nn_slots.insert(1);
        uav_img_slots.insert(1);
        img_slots.insert(2);
        nn_slots.insert(2);
        uav_img_slots.insert(2);

        let mut shown0 = vec![0u64; heap_slots as usize];
        let mut slot_img = vec![0u64; heap_slots as usize];
        let img2 = ash::vk::Image::from_raw(0x7002);
        let view2 = ash::vk::ImageView::from_raw(0x8002);
        let res2 = 0x9002u64;
        shown0[1] = 0x7001;
        slot_img[1] = 0x9001;
        shown0[2] = img2.as_raw();
        slot_img[2] = res2;

        let mut table = ViewTable::default();
        table.entries.push((View::Constant { address: 0x4000_0000, size: 64 }, 1));
        let mut tex_desc = [0u32; 10];
        tex_desc[1] = 4; // Texture2D
        tex_desc[4] = 0;
        tex_desc[5] = 1;
        table.entries.push((View::Shader { resource: res2, desc: Some(tex_desc) }, 2));

        let mut images = HashMap::default();
        images.insert(res2, crate::Img {
            image: img2,
            mem: ash::vk::DeviceMemory::null(),
            desc: ResourceDesc { dimension: 3, alignment: 0, width: 64, height: 64, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 0 },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        });
        let mut views = HashMap::default();
        views.insert(crate::ViewKey {
            image: img2,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
            min_lod: 0,
            comps: crate::viewdesc::components(true, &tex_desc, false),
        }, view2);
        let mut img_blobs = HashMap::default();
        img_blobs.insert((0u32, view2.as_raw()), crate::Blob::new(64));
        let mut known = crate::fx::HashSet::default();
        known.insert(res2);

        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &HashMap::default(),
            table: &table,
            view_heaps: &heaps,
            buffers: &HashMap::default(),
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &HashMap::default(),
            targets_at: &std::collections::BTreeMap::new(),
            held_from: &HashMap::default(),
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &std::collections::HashMap::default(),
            read_hooks: &read_hooks,
            image_slots: &img_slots,
            uav_image_slots: &uav_img_slots,
            non_null_slots: &nn_slots,
            buffer_slots: &buf_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: slot_cache.fast_len(),
            view_addr_fast_len: view_addr.fast_len(),
            bits_words_len: buf_slots.words_len().min(nn_slots.words_len()).min(img_slots.words_len()).min(uav_img_slots.words_len()),
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &img_blobs,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let reads = vec![
            SlotRead { addr: heap_start + 32, words: [VIEW_TAG, 0, 1] },
            SlotRead { addr: heap_start + 64, words: [VIEW_TAG, 1, 2] },
        ];
        let out = slotprep::prepare_slots_chunk(&snap, &reads, 0);
        assert_eq!(out.fb_buf_hook, 0, "buffer overwrite of non-hooked UAV image slot must stay parallel");
        assert!(!out.has_deduped);
        assert_eq!(out.fast_buf_count, 1);
        assert_eq!(out.fast_tex_count, 0, "SRV overwriting a UAV image slot must route through TexPresharded");
        assert!(matches!(out.items.as_slice(), [ChunkItem::TexPresharded { fidx: 2, srv: true, .. }]));

        let dedup_out = slotprep::prepare_slots_chunk(&snap, &[SlotRead { addr: heap_start | crate::live::DEDUPED, words: [0; 3] }], 0);
        assert!(dedup_out.has_deduped);

        let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
        let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
        let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buf_slots.raw_mut_parts();
        let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = nn_slots.raw_mut_parts();
        let (image_words_ptr, image_words_len, image_summary_ptr) = img_slots.raw_mut_parts();
        let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_img_slots.raw_mut_parts();
        let ctx = FastCommitCtx {
            slot_cache_ptr, slot_cache_len, view_addr_ptr, view_addr_len,
            buf_words_ptr, buf_words_len, buf_summary_ptr,
            non_null_words_ptr, non_null_words_len, non_null_summary_ptr,
            image_words_ptr, image_words_len, image_summary_ptr,
            uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr,
            shown0_ptr: shown0.as_mut_ptr(), shown0_len: shown0.len(),
            slot_img_ptr: slot_img.as_mut_ptr(), slot_img_len: slot_img.len(),
        };
        slotprep::commit_fast_parallel(&ctx, &[out], 1);
        assert!(!uav_img_slots.contains(1), "FastCommit clearing image must clear uav_image_slots");
        assert!(!img_slots.contains(1));
        assert!(nn_slots.contains(1));
        assert!(uav_img_slots.contains(2), "slot 2 awaits TexPresharded main-thread update_img_binding_bits");
    }

    #[test]
    fn fast_commit_shard_maps_shards_to_disjoint_summary_cache_lines() {
        let mut lines = [0usize; slotprep::COMMIT_SHARDS];
        // reason: `s` is the shard number checked against `fast_commit_shard`, not only an index into `lines`.
        #[allow(clippy::needless_range_loop)]
        for s in 0..slotprep::COMMIT_SHARDS {
            let idx = (s * 32_768) as u32;
            assert_eq!(slotprep::fast_commit_shard(idx), s);
            lines[s] = ((idx as usize) >> 12) / 8;
        }
        assert_ne!(slotprep::fast_commit_shard(0), slotprep::fast_commit_shard(32_768));
        let mut sorted = lines.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), slotprep::COMMIT_SHARDS);
    }

    #[test]
    fn stage_c_view_cache_hits_rotated_ring_buffer_slots() {
        use ash::vk::Handle;

        let heap_start = 0x3_0000_0000u64;
        let heap_slots = 16u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let sampler_start = 0x4_0000_0000u64;
        let heaps = vec![(heap_start, heap_end, 0u32)];

        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_heaps(&heaps);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_heaps(&heaps);
        let buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));

        let res_placed = 0x8000_0000_0000_0010u64;
        let res_table = 0x5555u64;
        let img_placed = ash::vk::Image::from_raw(0x6001);
        let img_table = ash::vk::Image::from_raw(0x6002);
        let mut images = HashMap::default();
        let rdesc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 1,
            format: 28,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        images.insert(res_placed, crate::Img {
            image: img_placed,
            mem: ash::vk::DeviceMemory::null(),
            desc: rdesc,
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        });
        images.insert(res_table, crate::Img {
            image: img_table,
            mem: ash::vk::DeviceMemory::null(),
            desc: rdesc,
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 1,
            depth: false,
            base: 0,
            host_transfer: false,
            opt_layout: false,
        });

        // Slot 1 already shows `res_placed` / `img_placed` -> Stage C hits FastCommit op=4.
        image_slots.insert(1);
        non_null_slots.insert(1);
        let mut slot_img = vec![0u64; heap_slots as usize];
        let mut shown0 = vec![0u64; heap_slots as usize];
        slot_img[1] = res_placed;
        shown0[1] = img_placed.as_raw();

        let mut sampler_heaps = HashMap::default();
        sampler_heaps.insert(1, crate::Heap { kind: 1, start: sampler_start, count: 64, base: 0 });

        // Populate `ViewTable` metadata for view-kind classification while leaving `views`,
        // `img_blobs`, `placed_ids`, and `sampler_cache` completely EMPTY so ONLY Stage C
        // (`ViewBlobCache`) can resolve these rotated ring-buffer addresses.
        let mut table = ViewTable::default();
        let mut placed_res_words = [0u32; 14];
        placed_res_words[0] = 3; // Texture2D (non-buffer)
        let mut placed_rest = [0u32; 14];
        placed_rest[1] = 4;
        table.shapes.push((false, placed_res_words, placed_rest));
        let mut tex_desc = [0u32; 10];
        tex_desc[1] = 4;
        table.entries.resize(6, (View::Constant { address: 0, size: 0 }, u32::MAX));
        table.entries[4] = (View::Shader { resource: res_table, desc: Some(tex_desc) }, 1);
        table.entries[5] = (View::Sampler([1u32; 13]), 1);
        let views = HashMap::default();
        let mut view_cache = crate::viewcache::ViewBlobCache::new();
        let tex_epoch = 7u64;
        let sampler_epoch = 11u64;

        let placed_payload = 0x9000_0000u64 & ((1 << 40) - 1);
        let placed_words = [VIEW_TAG, placed_payload as u32, ((placed_payload >> 32) as u32) | (2 << 30)];
        let table_tex_words = [VIEW_TAG, 4, 1];
        let samp_words = [VIEW_TAG, 5, 1];

        let mut blob_placed = crate::Blob::new(32);
        blob_placed.data[0] = 0xAA;
        let mut blob_table = crate::Blob::new(32);
        blob_table.data[0] = 0xBB;
        let mut blob_samp = crate::Blob::new(32);
        blob_samp.data[0] = 0xCC;

        view_cache.insert_tex(placed_words, tex_epoch, true, res_placed, img_placed, blob_placed, true);
        view_cache.insert_tex(table_tex_words, tex_epoch, true, res_table, img_table, blob_table, false);
        view_cache.insert_sampler(samp_words, sampler_epoch, blob_samp);

        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &HashMap::default(),
            table: &table,
            view_heaps: &heaps,
            buffers: &HashMap::default(),
            gone_ids: &EMPTY_GONE,
            known: &EMPTY_KNOWN,
            placed_ids: &HashMap::default(),
            targets_at: &std::collections::BTreeMap::new(),
            held_from: &HashMap::default(),
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &std::collections::HashMap::default(),
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: slot_cache.fast_len(),
            view_addr_fast_len: view_addr.fast_len(),
            bits_words_len: buffer_slots.words_len(),
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &sampler_heaps,
            sampler_size: 32,
            view_cache: &view_cache,
            tex_epoch,
            sampler_epoch,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &EMPTY_TEX_KEYS,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let reads = vec![
            SlotRead { addr: heap_start + 32, words: placed_words },        // slot 1: same image -> FastCommit op=4
            SlotRead { addr: heap_start + 64, words: placed_words },        // slot 2: empty -> FastCommit op=5
            SlotRead { addr: heap_start + 96, words: table_tex_words },     // slot 3: !known_placed -> TexPresharded
            SlotRead { addr: sampler_start + 16, words: samp_words },       // sampler slot 1 -> SamplerPresharded
            SlotRead { addr: sampler_start + 48, words: samp_words },       // sampler slot 3 (rotated) -> SamplerPresharded
        ];
        let out = prepare_slots_chunk(&snap, &reads, 0);
        assert_eq!(out.fallback_count, 0, "all rotated ring-buffer Stage C hits must bypass Stage D");
        assert_eq!(out.tex_count, 3);
        assert_eq!(out.fast_tex_count, 2);
        assert!(matches!(
            out.fast_commits[fast_commit_shard(1)].as_slice(),
            [
                FastCommit { fidx: 1, op: FastOp::TexSame, .. },
                FastCommit { fidx: 2, op: FastOp::TexTransition, resource, .. }
            ] if *resource == res_placed
        ));
        assert_eq!(out.tex_img_deltas, vec![(0, img_placed.as_raw())]);
        assert_eq!(out.tex_res_deltas, vec![(0, res_placed, 2)]);
        assert!(matches!(
            out.items.as_slice(),
            [
                ChunkItem::TexPresharded { fidx: 3, resource, known_placed: false, .. },
                ChunkItem::SamplerPresharded { addr: a1, .. },
                ChunkItem::SamplerPresharded { addr: a2, .. },
            ] if *resource == res_table && *a1 == sampler_start + 16 && *a2 == sampler_start + 48
        ));
        assert!(matches!(
            out.sharded[1].as_slice(),
            [
                crate::descjob::Job::Bytes { sel: 0, off: 32, data, .. },
                crate::descjob::Job::Bytes { sel: 1, off: 32, data: sdata, .. },
            ] if data[0] == 0xAA && sdata[0] == 0xCC
        ));
        assert!(matches!(
            out.sharded[2].as_slice(),
            [crate::descjob::Job::Bytes { sel: 0, off: 64, data, .. }] if data[0] == 0xAA
        ));
        assert!(matches!(
            out.sharded[3].as_slice(),
            [
                crate::descjob::Job::Bytes { sel: 0, off: 96, data, .. },
                crate::descjob::Job::Bytes { sel: 1, off: 96, data: sdata, .. },
            ] if data[0] == 0xBB && sdata[0] == 0xCC
        ));
    }

    #[test]
    fn known_resource_tex_srv_promotes_to_fast_commit_op5() {
        use ash::vk::Handle;
        let heap_slots = 16u32;
        let heap_start = 0x5000_0000u64;
        let heaps = vec![(heap_start, heap_start + u64::from(heap_slots) * 32, 0u32)];
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_heaps(&heaps);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_heaps(&heaps);
        let mut buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        buffer_slots.insert(2);
        let image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let read_hooks = crate::slotcache::SlotBits::new(u64::from(heap_slots));

        let res_id = 0x7777u64;
        let img = ash::vk::Image::from_raw(0x6100);
        let view = ash::vk::ImageView::from_raw(0x6200);
        let mut tex_desc = [0u32; 10];
        tex_desc[1] = 4; // Texture2D SRV
        let mut table = ViewTable::default();
        table.entries.push((View::Shader { resource: res_id, desc: Some(tex_desc) }, 1));

        let mut images = HashMap::default();
        images.insert(res_id, crate::Img {
            image: img,
            mem: ash::vk::DeviceMemory::null(),
            desc: ResourceDesc {
                dimension: 3, alignment: 0, width: 64, height: 64,
                depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 0,
            },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4, layers: 1, mips: 1, depth: false, base: 0, host_transfer: false, opt_layout: false,
        });
        let mut views = HashMap::default();
        views.insert(crate::ViewKey {
            image: img,
            ty: ash::vk::ImageViewType::TYPE_2D,
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            mip: 0, mips: 1, layer: 0, layers: 1, min_lod: 0,
            comps: crate::viewdesc::components(true, &tex_desc, false),
        }, view);
        let mut img_blobs = HashMap::default();
        let mut blob = crate::Blob::new(32);
        blob.data[0] = 0xEF;
        img_blobs.insert((0u32, view.as_raw()), blob);

        let mut known = crate::fx::HashSet::default();
        known.insert(res_id);
        let mut tex_keys = std::collections::BTreeMap::new();
        tex_keys.insert(res_id, (frame::texture::TexKey::Object(res_id), 0x1234));

        let slot_img = vec![0u64; heap_slots as usize];
        let shown0 = vec![0u64; heap_slots as usize];
        let snap = SlotPrepSnap {
            slot_cache: slot_cache.snap(),
            stale_words: &HashMap::default(),
            table: &table,
            view_heaps: &heaps,
            buffers: &HashMap::default(),
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &HashMap::default(),
            targets_at: &std::collections::BTreeMap::new(),
            held_from: &HashMap::default(),
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &std::collections::HashMap::default(),
            read_hooks: &read_hooks,
            image_slots: &image_slots,
            uav_image_slots: &EMPTY_BITS,
            non_null_slots: &non_null_slots,
            buffer_slots: &buffer_slots,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: slot_cache.fast_len(),
            view_addr_fast_len: view_addr.fast_len(),
            bits_words_len: buffer_slots.words_len(),
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 4,
            texel_align: 4,
            fast_aside: true,
            has_strides: false,
            index_slots: true,
            min_lod_supported: false,
            watch_sh_tex_off: true,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &img_blobs,
            slot_img: &slot_img,
            shown0: &shown0,
            desc_boff: [0, 0],
            desc_dsz: [32, 32],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            placed_keys: &EMPTY_PLACED_KEYS,
            tex_keys: &tex_keys,
            sampler_epoch_ok: true,
            pacing: None,
        };

        let out = prepare_slots_chunk(&snap, &[SlotRead { addr: heap_start + 64, words: [VIEW_TAG, 0, 1] }], 0);
        assert!(out.items.is_empty(), "known ResourceTex SRV must not fall through to serial TexPresharded");
        assert_eq!(out.fast_tex_count, 1);
        assert!(matches!(
            out.fast_commits[fast_commit_shard(2)].as_slice(),
            [FastCommit { fidx: 2, op: FastOp::TexTransition, buf_addr, resource, .. }]
                if *buf_addr == img.as_raw() && *resource == res_id
        ));
        assert_eq!(out.tex_img_deltas, vec![(0, img.as_raw())]);
        assert_eq!(out.tex_res_deltas, vec![(0, res_id, 2)]);
    }

    #[test]
    fn mid_chunk_bailout_reenters_parallel_until_tail_or_retry_cap() {
        assert_eq!(next_bail_action(PARALLEL_SLOTS_MIN, 0), BailAction::ReParallel);
        assert_eq!(next_bail_action(2048, MAX_COMMIT_BAIL_RETRIES - 1), BailAction::ReParallel);
        assert_eq!(next_bail_action(PARALLEL_SLOTS_MIN - 1, 0), BailAction::Serial);
        assert_eq!(next_bail_action(2048, MAX_COMMIT_BAIL_RETRIES), BailAction::Serial);
    }

    #[test]
    fn slot_prep_pool_alternating_prep_and_commit_across_thread_counts() {
        let heap_slots = 4096u32;
        let heap_start = 0x3_0000_0000u64;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let table = ViewTable::default();
        let mut slot_cache = crate::slotcache::SlotCache::default();
        slot_cache.set_fast_range(heap_start, heap_end);
        let mut view_addr = crate::slotcache::Paged::<u64>::default();
        view_addr.set_fast_range(heap_start, heap_end);
        let mut buffer_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut non_null_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let mut uav_image_slots = crate::slotcache::SlotBits::new(u64::from(heap_slots));
        let empty_stale = HashMap::default();
        let empty_bufs = HashMap::default();
        let empty_placed = HashMap::default();
        let empty_targets = std::collections::BTreeMap::new();
        let empty_held = HashMap::default();
        let empty_images = HashMap::default();
        let empty_views = HashMap::default();
        let empty_partial = std::collections::HashMap::new();
        let mut shown0 = vec![0u64; heap_slots as usize];
        let mut slot_img = vec![0u64; heap_slots as usize];
        let view_heaps = vec![(heap_start, heap_end, 0u32)];
        let slots: Vec<SlotRead> = (0..3072u32)
            .map(|i| SlotRead {
                addr: heap_start + u64::from(i) * 32,
                words: [0x1234_0000 + i, i, 0],
            })
            .collect();

        for round in 0..200usize {
            let threads = (round % MAX_PREP_THREADS) + 1;
            let snap = SlotPrepSnap {
                slot_cache: slot_cache.snap(),
                stale_words: &empty_stale,
                table: &table,
                view_heaps: &view_heaps,
                buffers: &empty_bufs,
                gone_ids: &EMPTY_GONE,
                known: &EMPTY_KNOWN,
                placed_ids: &empty_placed,
                placed_keys: &EMPTY_PLACED_KEYS,
                tex_keys: &EMPTY_TEX_KEYS,
                targets_at: &empty_targets,
                held_from: &empty_held,
                images: &empty_images,
                views: &empty_views,
                nulls: &EMPTY_NULLS,
                partial_min_lod: &empty_partial,
                read_hooks: &EMPTY_BITS,
                image_slots: &image_slots,
                uav_image_slots: &uav_image_slots,
                non_null_slots: &non_null_slots,
                buffer_slots: &buffer_slots,
                instance: None,
                phys: ash::vk::PhysicalDevice::null(),
                heap_slots,
                strides_cap: u64::from(heap_slots),
                slot_cache_fast_len: slot_cache.fast_len(),
                view_addr_fast_len: view_addr.fast_len(),
                bits_words_len: buffer_slots.words_len(),
                retry_bloom: None,
                sample_nav: false,
                sample_az: false,
                stride_owed_none: true,
                view_align: 4,
                texel_align: 4,
                fast_aside: true,
                has_strides: false,
                index_slots: true,
                min_lod_supported: false,
                watch_sh_tex_off: true,
                fresh_images: &EMPTY_FRESH,
                img_blobs: &EMPTY_BLOBS,
                slot_img: &slot_img,
                shown0: &shown0,
                desc_boff: [0, 0],
                desc_dsz: [32, 32],
                desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
                paced_set: &EMPTY_PACED,
                structure_views: &EMPTY_STRUCT_VIEWS,
                sampler_cache: &EMPTY_SAMPLERS,
                sampler_heaps: &EMPTY_HEAPS,
                sampler_size: 32,
                view_cache: &EMPTY_VIEW_CACHE,
                tex_epoch: 0,
                sampler_epoch: 0,
                sampler_epoch_ok: true,
            pacing: None,
            };
            let chunks = prepare_slots_parallel(&snap, &slots, threads);
            let total_fast_nulls: usize = chunks.iter().map(|c| c.fast_null_count).sum();
            let total_hits: u64 = chunks.iter().map(|c| c.hits).sum();
            if round == 0 {
                assert_eq!(total_fast_nulls, slots.len());
                let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
                let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
                let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buffer_slots.raw_mut_parts();
                let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = non_null_slots.raw_mut_parts();
                let (image_words_ptr, image_words_len, image_summary_ptr) = image_slots.raw_mut_parts();
                let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_image_slots.raw_mut_parts();
                let ctx = FastCommitCtx {
                    slot_cache_ptr,
                    slot_cache_len,
                    view_addr_ptr,
                    view_addr_len,
                    buf_words_ptr,
                    buf_words_len,
                    buf_summary_ptr,
                    non_null_words_ptr,
                    non_null_words_len,
                    non_null_summary_ptr,
                    image_words_ptr,
                    image_words_len,
                    image_summary_ptr,
                    uav_image_words_ptr,
                    uav_image_words_len,
                    uav_image_summary_ptr,
                    shown0_ptr: shown0.as_mut_ptr(),
                    shown0_len: shown0.len(),
                    slot_img_ptr: slot_img.as_mut_ptr(),
                    slot_img_len: slot_img.len(),
                };
                commit_fast_parallel(&ctx, &chunks, threads);
            } else {
                assert_eq!(total_hits, slots.len() as u64);
                // Exercise `commit_fast_parallel` even on odd rounds via a synthetic fast_commit chunk.
                let mut synth = ChunkOut::default();
                for i in 0..2560u32 {
                    synth.fast_commits[fast_commit_shard(i)].push(FastCommit {
                        fidx: i,
                        op: FastOp::NullAlready,
                        words: NON_VIEW_WORDS,
                        buf_addr: 0,
                        resource: 0,
                    });
                    synth.fast_null_count += 1;
                }
                let (slot_cache_ptr, slot_cache_len) = slot_cache.fast_mut_ptr();
                let (view_addr_ptr, view_addr_len) = view_addr.fast_mut_ptr();
                let (buf_words_ptr, buf_words_len, buf_summary_ptr) = buffer_slots.raw_mut_parts();
                let (non_null_words_ptr, non_null_words_len, non_null_summary_ptr) = non_null_slots.raw_mut_parts();
                let (image_words_ptr, image_words_len, image_summary_ptr) = image_slots.raw_mut_parts();
                let (uav_image_words_ptr, uav_image_words_len, uav_image_summary_ptr) = uav_image_slots.raw_mut_parts();
                let ctx = FastCommitCtx {
                    slot_cache_ptr,
                    slot_cache_len,
                    view_addr_ptr,
                    view_addr_len,
                    buf_words_ptr,
                    buf_words_len,
                    buf_summary_ptr,
                    non_null_words_ptr,
                    non_null_words_len,
                    non_null_summary_ptr,
                    image_words_ptr,
                    image_words_len,
                    image_summary_ptr,
                    uav_image_words_ptr,
                    uav_image_words_len,
                    uav_image_summary_ptr,
                    shown0_ptr: shown0.as_mut_ptr(),
                    shown0_len: shown0.len(),
                    slot_img_ptr: slot_img.as_mut_ptr(),
                    slot_img_len: slot_img.len(),
                };
                commit_fast_parallel(&ctx, &[synth], threads);
            }
        }
        assert!(slot_cache.holds(heap_start, NON_VIEW_WORDS));
        assert!(slot_cache.holds(heap_start + 3071 * 32, NON_VIEW_WORDS));
    }

    #[test]
    fn parallel_prep_dedups_same_batch_paced_placed_repeats_233() {
        let heap_start = 0x9000_0000u64;
        let heap_slots = 64u32;
        let heap_end = heap_start + u64::from(heap_slots) * 32;
        let view_heaps = vec![(heap_start, heap_end, 0u32)];

        let mut res_256 = [0u32; 14];
        res_256[0] = 3;
        res_256[4] = 256;
        res_256[6] = 256;
        res_256[7] = (1u32 << 16) | 1;
        res_256[8] = 28;
        let mut res_other = res_256;
        res_other[4] = 512;

        let srv_desc = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut rest = [0u32; 14];
        rest[..10].copy_from_slice(&srv_desc);
        let mut table = ViewTable::default();
        // shape 0: placed SRV for res_256
        table.shapes.push((false, res_256, rest));
        // shape 1: placed SRV at same address with different ResourceDesc
        table.shapes.push((false, res_other, rest));
        // shape 2: placed UAV for res_256
        table.shapes.push((true, res_256, rest));
        // entry 0: resource-texture SRV miss (resource 77)
        table.entries.push((frame::views::View::Shader { resource: 77, desc: Some(srv_desc) }, 1));

        let key_256 = crate::slotplan::normalize_placed_key(&res_256);
        let rd_256 = crate::ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 0 };
        let pid = 0x8000_0000_0000_0001u64;
        let mut placed_ids = HashMap::default();
        placed_ids.insert((0x4000, key_256), pid);
        let mut lazy = HashMap::default();
        lazy.insert(pid, (rd_256, frame::texture::TexKey::Placed { address: 0x4000, desc: key_256 }));

        let mut texw = crate::texwatch::TexWatch::default();
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            texw.index_placed_record(7, 0);
        }
        // Slot 5 is inside active-root headroom.
        texw.active_root_ranges.push((heap_start + 5 * 32, heap_start + 6 * 32));

        let placed_words = |shape_id: u64, addr: u64| -> [u32; 3] {
            let payload = (shape_id << 40) | (addr & ((1u64 << 40) - 1));
            let generation = (2u32 << 30) | ((payload >> 32) as u32 & ((1u32 << 30) - 1));
            [frame::views::VIEW_TAG, payload as u32, generation]
        };
        let mut cache = crate::slotcache::Paged::<[u32; 3]>::default();
        cache.set_fast_heaps(&view_heaps);
        let stale_words = HashMap::default();
        let buffers = HashMap::default();
        let mut known = crate::fx::HashSet::default();
        known.insert(77);
        let placed_keys = HashMap::default();
        let tex_keys = std::collections::BTreeMap::new();
        let targets_at = std::collections::BTreeMap::new();
        let held_from = HashMap::default();
        let images = HashMap::default();
        let views = HashMap::default();
        let partial_min_lod = std::collections::HashMap::new();
        let bits = crate::slotcache::SlotBits::new(u64::from(heap_slots));

        let make_snap = |index_slots: bool, watch_sh_tex_off: bool| SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            gone_ids: &EMPTY_GONE,
            known: &known,
            placed_ids: &placed_ids,
            placed_keys: &placed_keys,
            tex_keys: &tex_keys,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            nulls: &EMPTY_NULLS,
            partial_min_lod: &partial_min_lod,
            read_hooks: &bits,
            image_slots: &bits,
            uav_image_slots: &bits,
            non_null_slots: &bits,
            buffer_slots: &bits,
            instance: None,
            phys: ash::vk::PhysicalDevice::null(),
            heap_slots,
            strides_cap: u64::from(heap_slots),
            slot_cache_fast_len: cache.fast_len(),
            view_addr_fast_len: 0,
            bits_words_len: 0,
            retry_bloom: None,
            sample_nav: false,
            sample_az: false,
            stride_owed_none: true,
            view_align: 16,
            texel_align: 16,
            fast_aside: true,
            has_strides: false,
            index_slots,
            min_lod_supported: false,
            watch_sh_tex_off,
            fresh_images: &EMPTY_FRESH,
            img_blobs: &EMPTY_BLOBS,
            slot_img: &[],
            shown0: &[],
            desc_boff: [0, 0],
            desc_dsz: [64, 64],
            desc_cnt: [crate::desc_counts(1_245_184)[0], crate::desc_counts(1_245_184)[1]],
            paced_set: &EMPTY_PACED,
            structure_views: &EMPTY_STRUCT_VIEWS,
            sampler_cache: &EMPTY_SAMPLERS,
            sampler_heaps: &EMPTY_HEAPS,
            sampler_size: 32,
            view_cache: &EMPTY_VIEW_CACHE,
            tex_epoch: 0,
            sampler_epoch: 0,
            sampler_epoch_ok: true,
            pacing: Some(crate::slotplan::PacingSnap {
                lazy: &lazy,
                texw: &texw,
                frame_no: 7,
                index_slots,
                watch_sh_tex_off,
            }),
        };

        // 4 distinct slots naming the same paced placed SRV + 1 same-address/different-desc + 1 active-root + 1 UAV + 1 resource tex miss.
        let slots = vec![
            SlotRead { addr: heap_start, words: placed_words(0, 0x4000) },
            SlotRead { addr: heap_start + 32, words: placed_words(0, 0x4000) },
            SlotRead { addr: heap_start + 64, words: placed_words(0, 0x4000) },
            SlotRead { addr: heap_start + 96, words: placed_words(0, 0x4000) },
            SlotRead { addr: heap_start + 128, words: placed_words(1, 0x4000) }, // different desc
            SlotRead { addr: heap_start + 160, words: placed_words(0, 0x4000) }, // active-root headroom
            SlotRead { addr: heap_start + 192, words: placed_words(2, 0x4000) }, // UAV
            SlotRead { addr: heap_start + 224, words: [frame::views::VIEW_TAG, 0, 1] }, // resource tex miss
        ];
        let snap = make_snap(true, true);
        let out = prepare_slots_chunk(&snap, &slots, 0);
        assert_eq!(out.placed_deferred_count, 6);
        assert_eq!(out.fallback_count, 2, "only UAV + resource-tex miss emit worker Fallback");
        assert_eq!(out.fb_tex_miss, 1, "worker fb_tex_miss counts only the resource-tex miss, not paced placed repeats");
        // Slots 0..4 are paced_hint=true; slot 4 (different desc) and slot 5 (active root) are paced_hint=false.
        for i in 0..4 {
            assert!(matches!(out.items[i], ChunkItem::PlacedDeferred { paced_hint: true, id: Some(id), .. } if id == pid));
        }
        assert!(matches!(out.items[4], ChunkItem::PlacedDeferred { paced_hint: false, id: None, .. }));
        assert!(matches!(out.items[5], ChunkItem::PlacedDeferred { paced_hint: false, id: Some(id), .. } if id == pid));
        assert!(matches!(out.items[6], ChunkItem::Fallback { slot_idx: 6, .. }));
        assert!(matches!(out.items[7], ChunkItem::Fallback { slot_idx: 7, .. }));

        // Watch-on or !index_slots never emit PlacedDeferred.
        let out_watch = prepare_slots_chunk(&make_snap(true, false), &slots[..4], 0);
        assert_eq!(out_watch.placed_deferred_count, 0);
        assert_eq!(out_watch.fallback_count, 4);
        let out_no_idx = prepare_slots_chunk(&make_snap(false, true), &slots[..4], 0);
        assert_eq!(out_no_idx.placed_deferred_count, 0);
        assert_eq!(out_no_idx.fallback_count, 4);
    }

    /// Needs a Vulkan device. Rule 7 parity test: parallel `prepare_slots_chunk` +
    /// `commit_prepared_chunks` and serial `slot_reads_fast_serial` produce identical `paced_set`,
    /// `paced_buckets`, `shown`, `slot_img`, `slot_cache`, and `paced_placed` state with zero
    /// full `slot_read_one` fallback for repeated paced placed SRVs.
    #[test]
    fn parallel_and_serial_paced_repeats_have_identical_state_233() {
        let mk_live = |tag: &str| -> (Live, std::path::PathBuf, Vec<SlotRead>) {
            let tmp = std::env::temp_dir().join(format!("vkback-233-parity-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            std::fs::create_dir_all(&tmp).unwrap();
            let tools = crate::Tools::offline(
                crate::shader::Containers::Store(None),
                tmp.join("tr.sqlite"),
                tmp.join("translate-dir"),
                tmp.join("dxil-probe"),
            );
            let cfg = crate::Config { tools, capture: tmp.clone(), shaders: Vec::new(), skip_upload: Default::default(), heap_slots: 64, heap_addrs: Default::default() };
            let be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new");
            let mut live = Live::new(be, Box::new(|_| {}));
            let heap_start = 0x9000_0000u64;
            live.be.register_descriptor_heap(1, 0, 64, Some(heap_start), 1, &[]);
            live.sync_fast_view_heaps();
            live.be.res.frame_no = 7;
            live.be.index_slots_begin();

            let mut res_256 = [0u32; 14];
            res_256[0] = 3;
            res_256[4] = 256;
            res_256[6] = 256;
            res_256[7] = (1u32 << 16) | 1;
            res_256[8] = 28;
            let srv_desc = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
            let mut rest = [0u32; 14];
            rest[..10].copy_from_slice(&srv_desc);
            live.table.shapes.push((false, res_256, rest));

            let key = crate::slotplan::normalize_placed_key(&res_256);
            let rd = crate::ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: 1, mips: 1, format: 28, samples: 1, quality: 0, layout: 0, flags: 0 };
            let pid = 0x8000_0000_0000_0001u64;
            live.be.res.placed_ids.insert((0x4000, key), pid);
            live.be.res.lazy.insert(pid, (rd, frame::texture::TexKey::Placed { address: 0, desc: key }));
            for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
                live.be.index_placed_record(&rd, 0);
            }

            let words = [frame::views::VIEW_TAG, 0x4000, 2u32 << 30];
            let slots = (0..4u64)
                .map(|i| SlotRead { addr: heap_start + i * 32, words })
                .collect();
            (live, tmp, slots)
        };

        // Run serial first, snapshot its state, and drop its VulkanBackend before creating
        // the parallel backend so peak test VRAM stays bounded under parallel `cargo test`.
        let (s_queued, s_paced_set, s_shown0, s_slot_img, s_paced_placed, s_holds) = {
            let (mut serial_live, tmp_s, slots_s) = mk_live("serial");
            serial_live.slot_reads_fast_serial(&slots_s, 1);
            let s_queued: Vec<u64> = serial_live.be.res.texw.paced_buckets.iter().flatten().copied().collect();
            let s_paced_set = serial_live.be.res.texw.paced_set.clone();
            let s_shown0 = serial_live.be.res.shown.0.clone();
            let s_slot_img = serial_live.be.res.slot_img.clone();
            let s_paced_placed = serial_live.be.desc.paced_placed.clone();
            let s_holds: Vec<bool> = slots_s.iter().map(|s| serial_live.slot_cache.holds(s.addr, s.words)).collect();
            serial_live.be.index_slots_end();
            assert!(serial_live.be.desc.paced_placed.is_empty());
            drop(serial_live);
            let _ = std::fs::remove_dir_all(&tmp_s);
            (s_queued, s_paced_set, s_shown0, s_slot_img, s_paced_placed, s_holds)
        };

        let (mut par_live, tmp_p, slots_p) = mk_live("parallel");

        // Parallel prep + commit path.
        let counts = crate::desc_counts(par_live.be.slot_cap());
        let watch_sh_tex_off = crate::slotplan::watch_sh_tex_off(par_live.be.watch.is_some());
        let snap = SlotPrepSnap {
            slot_cache: par_live.slot_cache.snap(),
            stale_words: &par_live.stale_words,
            table: &par_live.table,
            view_heaps: &par_live.be.desc.view_heaps,
            buffers: &par_live.be.res.buffers,
            gone_ids: &par_live.be.res.gone_ids,
            known: &par_live.known,
            placed_ids: &par_live.be.res.placed_ids,
            placed_keys: &par_live.be.res.placed_keys,
            tex_keys: &par_live.be.res.tex_keys,
            targets_at: &par_live.be.res.targets_at,
            held_from: &par_live.be.res.held_from,
            images: &par_live.be.res.images,
            views: &par_live.be.res.views,
            nulls: &par_live.be.res.nulls,
            partial_min_lod: &par_live.be.res.life.partial_min_lod,
            read_hooks: &par_live.be.desc.read_hooks,
            image_slots: &par_live.be.desc.image_slots,
            uav_image_slots: &par_live.be.desc.uav_image_slots,
            non_null_slots: &par_live.be.desc.non_null_slots,
            buffer_slots: &par_live.be.desc.buffer_slots,
            instance: Some(&par_live.be.d.instance),
            phys: par_live.be.d.phys,
            heap_slots: par_live.be.slot_cap(),
            strides_cap: par_live.be.desc.non_null_slots.bit_cap(),
            slot_cache_fast_len: par_live.slot_cache.fast_len(),
            view_addr_fast_len: par_live.be.desc.view_addr.fast_len(),
            bits_words_len: 0,
            retry_bloom: par_live.be.desc.slot_retry.bloom_snapshot(),
            sample_nav: false,
            sample_az: false,
            stride_owed_none: par_live.be.desc.stride_owed.is_none(),
            view_align: par_live.be.view_align(),
            texel_align: par_live.be.texel_align(),
            fast_aside: par_live.be.can_fast_aside_buf(),
            has_strides: par_live.be.desc.strides.is_some(),
            index_slots: par_live.be.desc.index_slots,
            min_lod_supported: par_live.be.d.min_lod,
            watch_sh_tex_off,
            fresh_images: par_live.be.res.arena.fresh_images(),
            img_blobs: &par_live.be.desc.img_blobs,
            slot_img: &par_live.be.res.slot_img,
            shown0: &par_live.be.res.shown.0,
            desc_boff: [par_live.be.desc.boff.first().copied().unwrap_or(0), par_live.be.desc.boff.get(1).copied().unwrap_or(0)],
            desc_dsz: [par_live.be.desc.dsz[0], par_live.be.desc.dsz[1]],
            desc_cnt: [counts[0], counts[1]],
            paced_set: &par_live.be.res.texw.paced_set,
            structure_views: par_live.be.rtas.structure_views_map(),
            sampler_cache: &par_live.be.desc.sampler_cache,
            sampler_heaps: &par_live.be.desc.heaps,
            sampler_size: par_live.be.desc.sampler_size,
            view_cache: &par_live.be.desc.view_cache,
            tex_epoch: par_live.be.desc.tex_epoch,
            sampler_epoch: par_live.be.desc.sampler_epoch,
            sampler_epoch_ok: true,
            pacing: Some(crate::slotplan::PacingSnap {
                lazy: &par_live.be.res.lazy,
                texw: &par_live.be.res.texw,
                frame_no: par_live.be.res.frame_no,
                index_slots: par_live.be.desc.index_slots,
                watch_sh_tex_off,
            }),
        };
        let mut chunk = prepare_slots_chunk(&snap, &slots_p, 0);
        assert_eq!(chunk.placed_deferred_count, 4);
        assert_eq!(chunk.fallback_count, 0, "Rule 7: zero worker fallback for paced placed repeats");
        assert_eq!(chunk.fb_tex_miss, 0, "Rule 7: zero worker fb_tex_miss for paced placed repeats");
        let bailed = par_live.commit_prepared_chunks(&slots_p, std::slice::from_mut(&mut chunk), 1, 1);
        assert_eq!(bailed, None);

        // Rule 7 parity assertions: identical paced queues, shown/slot_img, cache, and dedup map.
        let p_queued: Vec<u64> = par_live.be.res.texw.paced_buckets.iter().flatten().copied().collect();
        assert_eq!(s_queued, p_queued);
        assert_eq!(p_queued.len(), 4);
        assert_eq!(s_paced_set, par_live.be.res.texw.paced_set);
        assert_eq!(s_shown0, par_live.be.res.shown.0);
        assert_eq!(s_slot_img, par_live.be.res.slot_img);
        assert_eq!(s_paced_placed, par_live.be.desc.paced_placed);
        assert!(par_live.be.res.images.is_empty());
        for (i, s) in slots_p.iter().enumerate() {
            assert_eq!(s_holds[i], par_live.slot_cache.holds(s.addr, s.words));
            assert!(par_live.slot_cache.holds(s.addr, s.words));
        }

        par_live.be.index_slots_end();
        assert!(par_live.be.desc.paced_placed.is_empty());
        drop(par_live);
        let _ = std::fs::remove_dir_all(&tmp_p);
    }
}

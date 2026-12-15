//! Parallel descriptor slot resolution workers (`SlotPrepPool`) for `live/slots.rs`.
//!
//! # Dataflow
//! Each [`prepare_slots_chunk_into`] worker scans a slice of [`SlotRead`]s in four stages:
//! - **Stage A (`slot_cache.fast_holds`)**: Exact `(addr, words)` cache hits skip work.
//! - **Stage C ([`crate::slotplan::try_cached_blob`])**: View-identity [`ViewBlobCache`] hits on
//!   rotated ring-buffer addresses emit `descjob::Job::Bytes` + `FastCommit` / `TexPresharded` /
//!   `SamplerPresharded` directly, bypassing `ViewTable`, `buffers`, `images`, and `img_blobs`.
//! - **Stage D ([`crate::slotplan::classify_view`])**: Cold misses classify via `ResolvedPlan`
//!   into buffer jobs, pre-sharded texture/sampler jobs, `StructView`, fast nulls, or serial
//!   `ChunkItem::Fallback`.

use super::*;

/// Maximum parallel re-prep attempts after mid-chunk `commit_invalidated` before falling back to
/// bounded serial replay (bounds worst-case live commit retries under pathological churn).
pub(super) const MAX_COMMIT_BAIL_RETRIES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BailAction {
    ReParallel,
    Serial,
}

#[inline]
pub(super) fn next_bail_action(rem_len: usize, retries: usize) -> BailAction {
    if rem_len >= PARALLEL_SLOTS_MIN && retries < MAX_COMMIT_BAIL_RETRIES {
        BailAction::ReParallel
    } else {
        BailAction::Serial
    }
}

pub(super) fn coalesce_unique_slots(slots: &[SlotRead], out: &mut Vec<SlotRead>) -> bool {
    thread_local! {
        static LAST_POS: std::cell::RefCell<crate::fx::FxMap<u64, usize>> =
            std::cell::RefCell::new(crate::fx::FxMap::with_capacity_and_hasher(2048, Default::default()));
    }
    LAST_POS.with(|cell| {
        let mut last = cell.borrow_mut();
        last.clear();
        for (i, r) in slots.iter().enumerate() {
            if r.addr & DEDUPED != 0 {
                return false;
            }
            last.insert(r.addr, i);
        }
        out.clear();
        out.reserve(last.len());
        for (i, r) in slots.iter().enumerate() {
            if last.get(&r.addr).copied() == Some(i) {
                out.push(*r);
            }
        }
        true
    })
}

pub(super) fn has_duplicates_or_deduped(slots: &[SlotRead]) -> bool {
    thread_local! {
        static SEEN: std::cell::RefCell<crate::fx::HashSet<u64>> =
            std::cell::RefCell::new(crate::fx::HashSet::with_capacity_and_hasher(2048, Default::default()));
    }
    SEEN.with(|cell| {
        let mut seen = cell.borrow_mut();
        seen.clear();
        for r in slots {
            if r.addr & DEDUPED != 0 || !seen.insert(r.addr) {
                return true;
            }
        }
        false
    })
}

pub(super) use crate::slotplan::{decode_buf_view, resolve_placed_tex_id};
use crate::slotplan::{
    classify_view, resolve_existing_srv_view, resolve_existing_uav_view, try_cached_blob,
    CachedPlanInput, ResolvedPlan,
};
use crate::viewcache::CachedKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NullKind {
    NotAView,
    AddrZero(u64),
    GoneBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkItem {
    HitHook { addr: u64, idx: u32 },
    Buf {
        addr: u64,
        fidx: u32,
        cache_fast: bool,
        words: [u32; 3],
        buf_addr: u64,
        cbv: bool,
        clear_img: bool,
    },
    Tex {
        addr: u64,
        fidx: u32,
        cache_fast: bool,
        words: [u32; 3],
        resource: u64,
        image: ash::vk::Image,
        view: ash::vk::ImageView,
        srv: bool,
        known_placed: bool,
        clamped: bool,
    },
    TexPresharded {
        addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3],
        resource: u64, image: ash::vk::Image, srv: bool, known_placed: bool, clamped: bool,
    },
    SamplerPresharded { addr: u64, words: [u32; 3], from_cache: bool },
    StructView { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], at: u64 },
    Null { addr: u64, fidx: Option<u32>, words: [u32; 3] },
    NullPresharded { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], kind: NullKind, clear_img: bool },
    NullAlready { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], kind: NullKind },
    AddrZero { addr: u64, fidx: Option<u32>, words: [u32; 3], len: u64 },
    /// Placed SRV lacking a ready view in `SlotPrepSnap` during an `index_slots` window (#233):
    /// deferred to the renderer-side placed/pacing dedup handler instead of counting `fb_tex_miss`
    /// and running serial `slot_read_one` per slot.
    PlacedDeferred {
        slot_idx: u32,
        hits_before: u64,
        fidx: u32,
        key_idx: u32,
        id: Option<u64>,
        first: u32,
        paced_hint: bool,
    },
    Fallback { slot_idx: u32, hits_before: u64 },
}

pub(super) const COMMIT_SHARDS: usize = 8;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FastOp {
    /// Constant buffer view (CBV): clears `buffer_slots`, sets `non_null_slots`, writes `view_addr`.
    CbvBuf = 0,
    /// SRV/UAV buffer view: sets `buffer_slots` + `non_null_slots`, writes `view_addr`.
    StorageBuf = 1,
    /// Pre-sharded null write: clears `view_addr`, `buffer_slots`, `non_null_slots`.
    NullPresharded = 2,
    /// Slot already null in descriptors: clears stale `view_addr`, updates `slot_cache`.
    NullAlready = 3,
    /// Pre-sharded texture write keeping the same image/resource: clears `view_addr`, sets `non_null_slots`.
    TexSame = 4,
    /// Pre-sharded texture write changing image/resource: clears `view_addr`/`buffer_slots`, updates `image_slots`/`shown0`/`slot_img`.
    TexTransition = 5,
}
const _: () = assert!(std::mem::size_of::<FastOp>() == 1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FastCommit {
    pub(super) fidx: u32,
    pub(super) op: FastOp,
    pub(super) words: [u32; 3],
    pub(super) buf_addr: u64,
    pub(super) resource: u64,
}

#[derive(Default)]
pub(super) struct ChunkOut {
    pub(super) items: Vec<ChunkItem>,
    pub(super) sharded: [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    pub(super) fast_commits: [Vec<FastCommit>; COMMIT_SHARDS],
    pub(super) tex_img_deltas: Vec<(u64, u64)>,
    pub(super) tex_res_deltas: Vec<(u64, u64, u32)>,
    /// `(slot, raw view)` for sampled descriptors of `opt_layout` images this chunk wrote, so
    /// `optdemote.rs` can rewrite the slot in `GENERAL` on a mid-frame demotion (`#313`).
    pub(super) slot_views: Vec<(u32, u64)>,
    /// `(buf_addr, len)` for non-CBV UAV buffer views (`!cbv && kind == 1 && len > 0`) emitted by
    /// this chunk, drained into `shadow_gpu_written` before `aside` flushes (`#312`, `#349`).
    pub(super) uav_bufs: Vec<(u64, u64)>,
    /// Side table of `(address, normalize_placed_key(resource))` keys indexed by
    /// [`ChunkItem::PlacedDeferred::key_idx`] so `ChunkItem` stays small and `Copy` (#233).
    pub(super) placed_keys: Vec<(u64, [u32; 14])>,
    pub(super) placed_deferred_count: usize,
    pub(super) base_idx: usize,
    pub(super) hits: u64,
    pub(super) buf_count: usize,
    pub(super) fast_buf_count: usize,
    pub(super) tex_count: usize,
    pub(super) fast_tex_count: usize,
    pub(super) null_count: usize,
    pub(super) fast_null_count: usize,
    pub(super) null_already_count: usize,
    pub(super) fast_nav_count: u64,
    pub(super) fast_az_count: u64,
    pub(super) fallback_count: usize,
    pub(super) fb_uav_depth: usize,
    pub(super) fb_uav_target: usize,
    pub(super) fb_uav_no_view: usize,
    pub(super) fb_uav_no_placed: usize,
    pub(super) fb_uav_other: usize,
    pub(super) fb_tex_miss: usize,
    pub(super) fb_buf_no_idx: usize,
    pub(super) fb_buf_hook: usize,
    pub(super) fb_buf_no_res: usize,
    pub(super) fb_buf_align: usize,
    pub(super) fb_struct: usize,
    pub(super) fb_sampler: usize,
    pub(super) fb_other: usize,
    pub(super) sorted_unique: bool,
    pub(super) has_deduped: bool,
    pub(super) first_addr: u64,
    pub(super) last_addr: u64,
}

impl ChunkOut {
    fn clear_for_reuse(&mut self) {
        let mut items = std::mem::take(&mut self.items);
        items.clear();
        let mut sharded = std::mem::take(&mut self.sharded);
        for s in &mut sharded {
            s.clear();
        }
        let mut fast_commits = std::mem::take(&mut self.fast_commits);
        for s in &mut fast_commits {
            s.clear();
        }
        let mut tex_img_deltas = std::mem::take(&mut self.tex_img_deltas);
        tex_img_deltas.clear();
        let mut tex_res_deltas = std::mem::take(&mut self.tex_res_deltas);
        tex_res_deltas.clear();
        let mut slot_views = std::mem::take(&mut self.slot_views);
        slot_views.clear();
        let mut uav_bufs = std::mem::take(&mut self.uav_bufs);
        uav_bufs.clear();
        let mut placed_keys = std::mem::take(&mut self.placed_keys);
        placed_keys.clear();
        *self = Self {
            items,
            sharded,
            fast_commits,
            tex_img_deltas,
            tex_res_deltas,
            slot_views,
            uav_bufs,
            placed_keys,
            sorted_unique: true,
            ..Default::default()
        };
    }
}

pub(super) struct SlotPrepSnap<'a> {
    pub(super) slot_cache: crate::slotcache::PagedSnap<'a, [u32; 3]>,
    pub(super) stale_words: &'a HashMap<u64, [u32; 3]>,
    pub(super) table: &'a ViewTable,
    pub(super) view_heaps: &'a [(u64, u64, u32)],
    pub(super) buffers: &'a HashMap<u64, (u64, u64)>,
    pub(super) gone_ids: &'a crate::fx::HashSet<u64>,
    pub(super) known: &'a crate::fx::HashSet<u64>,
    pub(super) placed_ids: &'a HashMap<(u64, [u32; 14]), u64>,
    pub(super) placed_keys: &'a HashMap<u64, (u64, [u32; 14])>,
    pub(super) tex_keys: &'a std::collections::BTreeMap<u64, (frame::texture::TexKey, u64)>,
    pub(super) targets_at: &'a std::collections::BTreeMap<u64, u64>,
    pub(super) held_from: &'a HashMap<u64, u32>,
    pub(super) images: &'a HashMap<u64, crate::Img>,
    pub(super) views: &'a HashMap<crate::ViewKey, ash::vk::ImageView>,
    pub(super) nulls: &'a HashMap<(u32, bool), (crate::Img, ash::vk::ImageView)>,
    pub(super) partial_min_lod: &'a std::collections::HashMap<ash::vk::Image, u32>,
    pub(super) read_hooks: &'a crate::slotcache::SlotBits,
    pub(super) image_slots: &'a crate::slotcache::SlotBits,
    pub(super) uav_image_slots: &'a crate::slotcache::SlotBits,
    pub(super) non_null_slots: &'a crate::slotcache::SlotBits,
    pub(super) buffer_slots: &'a crate::slotcache::SlotBits,
    pub(super) instance: Option<&'a ash::Instance>,
    pub(super) phys: ash::vk::PhysicalDevice,
    pub(super) heap_slots: u32,
    pub(super) strides_cap: u64,
    pub(super) slot_cache_fast_len: usize,
    pub(super) view_addr_fast_len: usize,
    pub(super) bits_words_len: usize,
    pub(super) retry_bloom: Option<[u64; 16]>,
    pub(super) sample_nav: bool,
    pub(super) sample_az: bool,
    pub(super) stride_owed_none: bool,
    pub(super) view_align: u64,
    pub(super) texel_align: u64,
    pub(super) fast_aside: bool,
    pub(super) has_strides: bool,
    pub(super) index_slots: bool,
    pub(super) min_lod_supported: bool,
    pub(super) watch_sh_tex_off: bool,
    pub(super) fresh_images: &'a std::collections::HashMap<ash::vk::Image, u64>,
    pub(super) img_blobs: &'a HashMap<(u32, u64), crate::Blob>,
    pub(super) slot_img: &'a [u64],
    pub(super) shown0: &'a [u64],
    pub(super) desc_boff: [u64; 2],
    pub(super) desc_dsz: [u64; 2],
    pub(super) desc_cnt: [u32; 2],
    pub(super) paced_set: &'a crate::fx::HashMap<u64, u8>,
    pub(super) structure_views: &'a std::collections::HashMap<u32, crate::rtas::StructureViewBinding>,
    pub(super) sampler_cache: &'a HashMap<[u32; 13], (ash::vk::Sampler, crate::Blob)>,
    pub(super) sampler_heaps: &'a HashMap<u64, crate::Heap>,
    pub(super) sampler_size: u64,
    pub(super) view_cache: &'a crate::viewcache::ViewBlobCache,
    pub(super) tex_epoch: u64,
    pub(super) sampler_epoch: u64,
    pub(super) sampler_epoch_ok: bool,
    pub(super) pacing: Option<crate::slotplan::PacingSnap<'a>>,
}

struct ChunkState<'a, 'b> {
    snap: &'a SlotPrepSnap<'a>,
    out: &'b mut ChunkOut,
    sharded: &'b mut [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    items: &'b mut Vec<ChunkItem>,
    last_heap: (u64, u64, u32),
}

impl<'a, 'b> ChunkState<'a, 'b> {
    #[inline(always)]
    fn slot_idx_for(&mut self, fidx: Option<u32>, addr: u64) -> Option<(u32, bool)> {
        match fidx {
            Some(idx) => Some((idx, true)),
            None => slot_index_in(self.snap.view_heaps, &mut self.last_heap, addr).map(|idx| (idx, false)),
        }
    }

    #[inline(always)]
    fn pure_fast_idx(&mut self, fidx: Option<u32>, addr: u64) -> Option<(u32, bool, bool)> {
        let (idx, cache_fast) = self.slot_idx_for(fidx, addr)?;
        if idx < self.snap.heap_slots && u64::from(idx) < self.snap.strides_cap && !self.snap.read_hooks.contains(idx) {
            Some((idx, cache_fast, self.snap.image_slots.contains(idx) || self.snap.uav_image_slots.contains(idx)))
        } else {
            None
        }
    }

    #[inline(always)]
    fn record_buf_fb(&mut self, fidx: Option<u32>, addr: u64, missing_res: bool) {
        match self.slot_idx_for(fidx, addr) {
            Some((idx, _)) if idx < self.snap.heap_slots && u64::from(idx) < self.snap.strides_cap => {
                if self.snap.read_hooks.contains(idx) {
                    self.out.fb_buf_hook += 1;
                } else if missing_res {
                    self.out.fb_buf_no_res += 1;
                } else {
                    self.out.fb_buf_align += 1;
                }
            }
            _ => self.out.fb_buf_no_idx += 1,
        }
    }

    #[inline(always)]
    fn push_fb(&mut self, fb_slot: u32, counter: impl FnOnce(&mut ChunkOut) -> &mut usize) {
        self.out.fallback_count += 1;
        *counter(self.out) += 1;
        self.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: self.out.hits });
    }

    #[inline(always)]
    fn push_null(&mut self, fidx: Option<u32>, addr: u64, words: [u32; 3], kind: NullKind) {
        if !self.try_push_null(fidx, addr, words, kind) {
            match kind {
                NullKind::AddrZero(len) => self.items.push(ChunkItem::AddrZero { addr, fidx, words, len }),
                NullKind::NotAView | NullKind::GoneBuf => {
                    self.out.null_count += 1;
                    self.items.push(ChunkItem::Null { addr, fidx, words });
                }
            }
        }
    }

    #[inline(always)]
    fn try_push_null(&mut self, fidx: Option<u32>, addr: u64, words: [u32; 3], kind: NullKind) -> bool {
        let Some((idx, cache_fast)) = self.slot_idx_for(fidx, addr) else { return false; };
        if idx >= self.snap.heap_slots || u64::from(idx) >= self.snap.strides_cap || self.snap.read_hooks.contains(idx) {
            return false;
        }
        let has_img = self.snap.image_slots.contains(idx) || self.snap.uav_image_slots.contains(idx);
        if !has_img && !self.snap.non_null_slots.contains(idx) && !self.snap.buffer_slots.contains(idx) {
            if self.snap.stride_owed_none && can_fast_commit(self.snap, addr, idx, cache_fast, false) {
                let (sample_ok, cw, add_nav, add_az) = match kind {
                    NullKind::NotAView => (!self.snap.sample_nav, NON_VIEW_WORDS, 1, 0),
                    NullKind::AddrZero(_) => (!self.snap.sample_az, words, 0, 1),
                    NullKind::GoneBuf => (true, cache_words_for(words), 0, 0),
                };
                if sample_ok {
                    self.out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: FastOp::NullAlready, words: cw, buf_addr: 0, resource: 0 });
                    self.out.fast_null_count += 1;
                    self.out.fast_nav_count += add_nav;
                    self.out.fast_az_count += add_az;
                    self.out.null_already_count += 1;
                    return true;
                }
            }
            self.out.null_already_count += 1;
            self.items.push(ChunkItem::NullAlready { addr, fidx: idx, cache_fast, words, kind });
            true
        } else if self.snap.fast_aside && (has_img || self.snap.non_null_slots.contains(idx)) {
            let zero_stride = self.snap.buffer_slots.contains(idx) && self.snap.has_strides;
            self.sharded[(idx as usize) & (crate::descjob::DESC_SHARDS - 1)]
                .push(crate::descjob::Job::Null { index: idx, zero_stride, clear_img: has_img });
            let img_bounds_ok = !has_img || ((idx as usize) < self.snap.shown0.len() && (idx as usize) < self.snap.slot_img.len());
            if img_bounds_ok && can_fast_commit(self.snap, addr, idx, cache_fast, false) {
                let (sample_ok, cw, add_nav, add_az) = match kind {
                    NullKind::NotAView => (!self.snap.sample_nav, NON_VIEW_WORDS, 1, 0),
                    NullKind::AddrZero(_) => (!self.snap.sample_az, words, 0, 1),
                    NullKind::GoneBuf => (true, cache_words_for(words), 0, 0),
                };
                if sample_ok {
                    if has_img {
                        record_clear_img_deltas(self.snap, self.out, idx);
                    }
                    self.out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: FastOp::NullPresharded, words: cw, buf_addr: 0, resource: u64::from(has_img) });
                    self.out.fast_null_count += 1;
                    self.out.fast_nav_count += add_nav;
                    self.out.fast_az_count += add_az;
                    self.out.null_count += 1;
                    return true;
                }
            }
            self.out.null_count += 1;
            self.items.push(ChunkItem::NullPresharded { addr, fidx: idx, cache_fast, words, kind, clear_img: has_img });
            true
        } else {
            false
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_buf(&mut self, fidx: Option<u32>, addr: u64, words: [u32; 3], srv: bool, desc: &[u32; 10], buf_range: Option<(u64, u64)>) -> Result<(), bool> {
        let mut zero_len = false;
        let mut missing_res = false;
        if self.snap.fast_aside
            && let Some((idx, cache_fast, clear_img)) = self.pure_fast_idx(fidx, addr)
        {
            if let Some((base, rsize)) = buf_range {
                match decode_buf_view(srv, desc, base, rsize, self.snap.view_align, self.snap.texel_align) {
                    Some((_, _, _, _, true)) => zero_len = true,
                    Some((at, len, entry, texel, false)) => {
                        self.push_buf(idx, cache_fast, u32::from(!srv), false, true, clear_img, at, len, entry, texel, addr, words);
                        return Ok(());
                    }
                    None => {}
                }
            } else {
                missing_res = true;
            }
        }
        if zero_len {
            self.push_null(fidx, addr, words, NullKind::AddrZero(0));
            return Ok(());
        }
        Err(missing_res)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_buf(&mut self, idx: u32, cache_fast: bool, kind: u32, cbv: bool, twin: bool, clear_img: bool, buf_addr: u64, len: u64, entry: u32, texel: Option<(bool, u32)>, addr: u64, words: [u32; 3]) {
        let entry_opt = if cbv { (!clear_img && self.snap.buffer_slots.contains(idx)).then_some(0) } else { Some(entry) };
        self.sharded[(idx as usize) & (crate::descjob::DESC_SHARDS - 1)].push(crate::descjob::Job::Buf(
            crate::descjob::BufJob { index: idx, kind: kind as u8, cbv, twin, addr: buf_addr, len, texel, entry: entry_opt, clear_img },
        ));
        // INVARIANT (#312, #349): record parallel-prepared UAV buffer ranges so
        // `commit_prepared_chunks` marks their pages `gpu_written` before `aside`
        // flushes and `SrvShadowCache` never mirrors (or serves stale mirrors for) them.
        if !cbv && kind == 1 && len > 0 {
            self.out.uav_bufs.push((buf_addr, len));
        }
        self.out.buf_count += 1;
        let img_bounds_ok = !clear_img || ((idx as usize) < self.snap.shown0.len() && (idx as usize) < self.snap.slot_img.len());
        if img_bounds_ok && can_fast_commit(self.snap, addr, idx, cache_fast, true) {
            if clear_img {
                record_clear_img_deltas(self.snap, self.out, idx);
            }
            self.out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: if cbv { FastOp::CbvBuf } else { FastOp::StorageBuf }, words, buf_addr, resource: u64::from(clear_img) });
            self.out.fast_buf_count += 1;
        } else {
            self.items.push(ChunkItem::Buf { addr, fidx: idx, cache_fast, words, buf_addr, cbv, clear_img });
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn emit_presharded_tex(&mut self, addr: u64, idx: u32, cache_fast: bool, words: [u32; 3], resource: u64, image: ash::vk::Image, blob: &[u8], srv: bool, known_placed: bool, clamped: bool) {
        let binding = usize::from(!srv);
        let had_buf = self.snap.buffer_slots.contains(idx);
        let shard = (idx as usize) & (crate::descjob::DESC_SHARDS - 1);
        if had_buf && self.snap.has_strides {
            self.sharded[shard].push(crate::descjob::Job::ZeroStride { index: idx });
        }
        let off = self.snap.desc_boff[binding] + u64::from(idx) * self.snap.desc_dsz[binding];
        crate::descjob::Job::push_bytes(&mut self.sharded[shard], 0, off, blob);
        let raw_img = ash::vk::Handle::as_raw(image);
        let fast_base = srv
            && !self.snap.uav_image_slots.contains(idx)
            && self.snap.index_slots
            && !clamped
            && (!known_placed || self.snap.paced_set.is_empty() || !self.snap.paced_set.contains_key(&addr))
            && can_fast_commit(self.snap, addr, idx, cache_fast, false);
        let old_res = self.snap.slot_img.get(idx as usize).copied().unwrap_or(0);
        let old_raw = self.snap.shown0.get(idx as usize).copied().unwrap_or(0);
        if fast_base && !had_buf && resource != 0 && self.snap.image_slots.contains(idx) && self.snap.non_null_slots.contains(idx) && old_res == resource && old_raw == raw_img {
            self.out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: FastOp::TexSame, words, buf_addr: 0, resource: 0 });
            self.out.fast_tex_count += 1;
            return;
        }
        // INVARIANT (#197): Known ResourceTex SRVs and aliased placed SRVs share the exact same
        // FastCommit { op: FastOp::TexTransition } delta tracking as `slots.rs` (`slot_set`),
        // eliminating serial `ChunkItem::TexPresharded` commits on the main thread.
        if fast_base
            && (known_placed || resource == 0 || self.snap.known.contains(&resource))
            && (idx as usize) < self.snap.shown0.len()
            && (idx as usize) < self.snap.slot_img.len()
        {
            let track_res = resource != 0
                && (known_placed
                    || self.snap.placed_keys.contains_key(&resource)
                    || self.snap.images.get(&resource).is_some_and(|i| {
                        i.depth
                            || (i.desc.flags & 7 == 0
                                && self.snap.tex_keys.get(&resource).is_some_and(|&(_, h)| h != crate::GPU_UNFILLED))
                    }));
            let new_res = if track_res { resource } else { 0 };
            self.out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: FastOp::TexTransition, words, buf_addr: raw_img, resource: new_res });
            if old_raw != raw_img {
                self.out.tex_img_deltas.push((old_raw, raw_img));
            }
            if old_res != new_res {
                self.out.tex_res_deltas.push((old_res, new_res, idx));
            }
            self.out.fast_tex_count += 1;
            return;
        }
        self.items.push(ChunkItem::TexPresharded { addr, fidx: idx, cache_fast, words, resource, image, srv, known_placed, clamped });
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn push_tex(&mut self, addr: u64, idx: u32, cache_fast: bool, words: [u32; 3], resource: u64, image: ash::vk::Image, view: ash::vk::ImageView, srv: bool, known_placed: bool, clamped: bool) {
        self.out.tex_count += 1;
        let binding = usize::from(!srv);
        // INVARIANT (#313): remember which sampled view each slot shows when its image is a
        // Phase 2 optimal-layout target, so a later demotion can rewrite the slot in GENERAL.
        if srv && resource != 0 && crate::optlayout::mode() == 2 && self.snap.images.get(&resource).is_some_and(|i| i.opt_layout) {
            self.out.slot_views.push((idx, ash::vk::Handle::as_raw(view)));
        }
        let uav_needs_texback = !srv && resource != 0 && self.snap.images.get(&resource).is_some_and(|i| crate::texback::wanted(&i.desc));
        if !uav_needs_texback
            && self.snap.fast_aside
            && u64::from(idx) < self.snap.strides_cap
            && crate::desccheck::check_slot(binding as u32, idx, self.snap.desc_cnt[binding])
            && !self.snap.read_hooks.contains(idx)
            && !self.snap.fresh_images.contains_key(&image)
            && let Some(blob) = self.snap.img_blobs.get(&(binding as u32, ash::vk::Handle::as_raw(view)))
        {
            self.emit_presharded_tex(addr, idx, cache_fast, words, resource, image, &blob.data[..blob.len], srv, known_placed, clamped);
            return;
        }
        self.items.push(ChunkItem::Tex { addr, fidx: idx, cache_fast, words, resource, image, view, srv, known_placed, clamped });
    }

    #[inline(always)]
    fn push_sampler(&mut self, addr: u64, words: [u32; 3], blob: &[u8], from_cache: bool) -> bool {
        let Some(h) = self.snap.sampler_heaps.values().find(|h| h.kind == 1 && addr >= h.start && addr < h.start + u64::from(h.count) * 16) else {
            return false;
        };
        let sidx = ((addr - h.start) / 16) as u32;
        if sidx >= 2048 {
            return false;
        }
        crate::descjob::Job::push_bytes(&mut self.sharded[(sidx as usize) & (crate::descjob::DESC_SHARDS - 1)], 1, u64::from(sidx) * self.snap.sampler_size, blob);
        self.items.push(ChunkItem::SamplerPresharded { addr, words, from_cache });
        true
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_placed_tex(&mut self, slot_idx: Option<(u32, bool)>, addr: u64, words: [u32; 3], fb_slot: u32, srv: bool, address: u64, resource: &[u32; 14], desc: &[u32; 10]) {
        let mut is_target = false;
        let mut res_id = None;
        if address != 0 && self.snap.watch_sh_tex_off && let Some((idx, cache_fast)) = slot_idx && idx < self.snap.heap_slots {
            let (id, known_placed, tgt) = resolve_placed_tex_id(self.snap.targets_at, self.snap.images, self.snap.placed_ids, address, resource);
            is_target = tgt;
            res_id = id;
            let first = crate::slotplan::placed_first_mip(srv, desc);
            if let Some(pid) = id
                && (!srv || !known_placed || !self.snap.held_from.get(&pid).is_some_and(|&h| first < h))
                && let Some((image, view, clamped)) = resolve_existing_tex_view(self.snap, srv, pid, desc)
            {
                self.push_tex(addr, idx, cache_fast, words, pid, image, view, srv, known_placed, clamped);
                return;
            }
            // INVARIANT (#233): a placed SRV whose placed texture is already paced/repeated must
            // not emit a fallback or increment fb_tex_miss per slot; emit one adaptive placed item
            // per slot and let the renderer-side helper make/revalidate the decision.
            if srv && self.snap.index_slots && !is_target {
                let key_words = crate::slotplan::normalize_placed_key(resource);
                let paced_hint = res_id.is_some_and(|pid| {
                    self.snap.pacing.is_some_and(|p| {
                        let has_valid_prev = self.snap.image_slots.contains(idx)
                            && !self.snap.uav_image_slots.contains(idx)
                            && self.snap.shown0.get(idx as usize).copied().is_some_and(|raw| {
                                raw != 0
                                    && !self.snap.fresh_images.contains_key(
                                        &<ash::vk::Image as ash::vk::Handle>::from_raw(raw),
                                    )
                            });
                        crate::slotplan::placed_repeat_eligible(
                            &p,
                            self.snap.images,
                            pid,
                            address,
                            &key_words,
                            addr,
                            first,
                            has_valid_prev,
                        )
                    })
                });
                let key_idx = self.out.placed_keys.len() as u32;
                self.out.placed_keys.push((address, key_words));
                self.out.placed_deferred_count += 1;
                self.items.push(ChunkItem::PlacedDeferred {
                    slot_idx: fb_slot,
                    hits_before: self.out.hits,
                    fidx: idx,
                    key_idx,
                    id: res_id,
                    first,
                    paced_hint,
                });
                return;
            }
        }
        self.out.fallback_count += 1;
        if srv { self.out.fb_tex_miss += 1; } else { record_uav_fb(self.snap, self.out, res_id, is_target, true); }
        self.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: self.out.hits });
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_res_tex(&mut self, slot_idx: Option<(u32, bool)>, fidx: Option<u32>, addr: u64, words: [u32; 3], fb_slot: u32, srv: bool, resource: u64, desc: &[u32; 10]) {
        if srv && !self.snap.watch_sh_tex_off {
            self.push_fb(fb_slot, |o| &mut o.fb_other);
            return;
        }
        if resource == 0 {
            if self.snap.watch_sh_tex_off && let Some((idx, cache_fast)) = slot_idx && idx < self.snap.heap_slots && let Some(&(img, view)) = self.snap.nulls.get(&(desc[1], !srv)) {
                self.push_tex(addr, idx, cache_fast, words, 0, img.image, view, srv, false, false);
                return;
            }
        } else if self.snap.gone_ids.contains(&resource) {
            if self.try_push_null(fidx, addr, words, NullKind::GoneBuf) {
                return;
            }
        } else if self.snap.watch_sh_tex_off && self.snap.known.contains(&resource) && let Some((idx, cache_fast)) = slot_idx && idx < self.snap.heap_slots
            && let Some((image, view, clamped)) = resolve_existing_tex_view(self.snap, srv, resource, desc)
        {
            self.push_tex(addr, idx, cache_fast, words, resource, image, view, srv, false, clamped);
            return;
        }
        self.out.fallback_count += 1;
        if srv { self.out.fb_tex_miss += 1; } else { record_uav_fb(self.snap, self.out, (resource != 0).then_some(resource), false, false); }
        self.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: self.out.hits });
    }
}

#[inline(always)]
fn slot_index_in(view_heaps: &[(u64, u64, u32)], last_heap: &mut (u64, u64, u32), addr: u64) -> Option<u32> {
    if addr >= last_heap.0 && addr < last_heap.1 {
        return Some(last_heap.2 + (((addr - last_heap.0) >> 5) as u32));
    }
    let &(s, e, base) = view_heaps.iter().find(|&&(s, e, _)| addr >= s && addr < e)?;
    *last_heap = (s, e, base);
    Some(base + (((addr - s) >> 5) as u32))
}

#[inline(always)]
fn record_uav_fb(snap: &SlotPrepSnap<'_>, out: &mut ChunkOut, res_id: Option<u64>, is_target: bool, is_placed: bool) {
    if is_target {
        out.fb_uav_target += 1;
    } else if let Some(img) = res_id.and_then(|id| snap.images.get(&id)) {
        if img.depth { out.fb_uav_depth += 1; } else { out.fb_uav_no_view += 1; }
    } else if is_placed {
        out.fb_uav_no_placed += 1;
    } else {
        out.fb_uav_other += 1;
    }
}

#[inline(always)]
fn can_fast_commit(snap: &SlotPrepSnap<'_>, addr: u64, idx: u32, cache_fast: bool, _is_buf: bool) -> bool {
    cache_fast
        && (idx as usize) < snap.slot_cache_fast_len
        && (idx as usize) < snap.view_addr_fast_len
        && ((idx >> 6) as usize) < snap.bits_words_len
        && (snap.structure_views.is_empty() || !snap.structure_views.contains_key(&idx))
        && !snap.retry_bloom.is_some_and(|b| crate::backoff::Backoff::bloom_may_contain(&b, addr))
}

#[inline(always)]
fn record_clear_img_deltas(snap: &SlotPrepSnap<'_>, out: &mut ChunkOut, idx: u32) {
    let old_raw = snap.shown0[idx as usize];
    if old_raw != 0 {
        out.tex_img_deltas.push((old_raw, 0));
    }
    let old_res = snap.slot_img[idx as usize];
    if old_res != 0 {
        out.tex_res_deltas.push((old_res, 0, idx));
    }
}

#[inline(always)]
pub(super) fn fast_commit_shard(idx: u32) -> usize {
    // INVARIANT (#197): 32k slots = 8 summary u64s (64B) so each shard owns disjoint SlotBits cache lines.
    ((idx >> 15) as usize) & (COMMIT_SHARDS - 1)
}

#[inline(always)]
fn resolve_existing_tex_view(snap: &SlotPrepSnap<'_>, srv: bool, resource: u64, desc: &[u32; 10]) -> Option<(ash::vk::Image, ash::vk::ImageView, bool)> {
    if srv {
        resolve_existing_srv_view(snap.images, snap.views, snap.partial_min_lod, snap.held_from, snap.min_lod_supported, resource, desc)
    } else {
        let instance = snap.instance?;
        resolve_existing_uav_view(instance, snap.phys, snap.images, snap.views, snap.held_from, resource, desc).map(|(i, v)| (i, v, false))
    }
}

#[cfg(test)]
pub(super) fn prepare_slots_chunk(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], base_idx: usize) -> ChunkOut {
    let mut out = ChunkOut::default();
    prepare_slots_chunk_into(snap, slots, base_idx, &mut out);
    out
}

pub(super) fn prepare_slots_chunk_into(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], base_idx: usize, out: &mut ChunkOut) {
    out.clear_for_reuse();
    out.base_idx = base_idx;
    let mut prev_addr = 0u64;
    let n = slots.len();
    let want_items = (n / 2).clamp(16, 8192);
    if out.items.capacity() < want_items {
        out.items.reserve(want_items - out.items.capacity());
    }
    if snap.fast_aside && n >= 64 {
        let cap = (n / 8).clamp(8, 2048);
        for s in &mut out.sharded {
            if s.capacity() < cap {
                s.reserve(cap - s.capacity());
            }
        }
        let fcap = (n / (COMMIT_SHARDS * 2)).clamp(8, 2048);
        for s in &mut out.fast_commits {
            if s.capacity() < fcap {
                s.reserve(fcap - s.capacity());
            }
        }
    }
    let mut items = std::mem::take(&mut out.items);
    let mut sharded = std::mem::take(&mut out.sharded);
    out.first_addr = slots.first().map_or(0, |r| r.addr);
    out.last_addr = slots.last().map_or(0, |r| r.addr);
    let cached_input = CachedPlanInput {
        view_cache: snap.view_cache,
        tex_epoch: snap.tex_epoch,
        sampler_epoch: snap.sampler_epoch,
        gone_ids: snap.gone_ids,
        images: snap.images,
        read_hooks: snap.read_hooks,
        uav_image_slots: snap.uav_image_slots,
        structure_views: snap.structure_views,
        fresh_images: snap.fresh_images,
        paced_set: snap.paced_set,
        retry_bloom: snap.retry_bloom,
        heap_slots: snap.heap_slots,
        strides_cap: snap.strides_cap,
        desc_cnt: snap.desc_cnt,
        fast_aside: snap.fast_aside,
        watch_sh_tex_off: snap.watch_sh_tex_off,
        sampler_size: snap.sampler_size,
    };
    let mut st = ChunkState { snap, out, sharded: &mut sharded, items: &mut items, last_heap: (0, 0, 0) };

    for i in 0..n {
        if i + 12 < n {
            snap.slot_cache.prefetch(unsafe { slots.get_unchecked(i + 12).addr });
        }
        let r = unsafe { slots.get_unchecked(i) };
        let fb_slot = (base_idx + i) as u32;
        if r.addr & DEDUPED != 0 {
            st.out.sorted_unique = false;
            st.out.has_deduped = true;
            st.push_fb(fb_slot, |o| &mut o.fb_other);
            continue;
        }
        if i > 0 && r.addr <= prev_addr {
            st.out.sorted_unique = false;
        }
        prev_addr = r.addr;

        let (hit, fidx) = snap.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
        if hit {
            st.out.hits += 1;
            if !snap.index_slots && let Some((idx, _)) = st.slot_idx_for(fidx, r.addr) && snap.read_hooks.contains(idx) {
                st.items.push(ChunkItem::HitHook { addr: r.addr, idx });
            }
            continue;
        }
        if !snap.stale_words.is_empty() && snap.stale_words.contains_key(&r.addr) {
            st.push_fb(fb_slot, |o| &mut o.fb_other);
            continue;
        }

        // INVARIANT (#197): Classify ViewTable kind before consulting ViewBlobCache (Stage C) so
        // rotating Constant / PlacedBuf / ResourceBuf / Struct slots skip guaranteed-miss
        // placed_blobs/table_blobs lookups and go straight to Buffer/Null lowering.
        match classify_view(snap.table, r.words) {
            ResolvedPlan::NotAView => st.push_null(fidx, r.addr, r.words, NullKind::NotAView),
            ResolvedPlan::AddrZero { len } => st.push_null(fidx, r.addr, r.words, NullKind::AddrZero(len)),
            ResolvedPlan::BeyondTable | ResolvedPlan::BadShape | ResolvedPlan::Stale => st.push_null(fidx, r.addr, r.words, NullKind::GoneBuf),
            ResolvedPlan::Constant { address, size } => {
                if snap.fast_aside && address % snap.view_align == 0 && let Some((idx, cache_fast, clear_img)) = st.pure_fast_idx(fidx, r.addr) {
                    st.push_buf(idx, cache_fast, 0, true, false, clear_img, address, u64::from(size), 0, None, r.addr, r.words);
                } else {
                    st.record_buf_fb(fidx, r.addr, false);
                    st.out.fallback_count += 1;
                    st.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: st.out.hits });
                }
            }
            ResolvedPlan::PlacedBuf { srv, base, rsize, desc } => {
                if let Err(missing_res) = st.resolve_buf(fidx, r.addr, r.words, srv, desc, Some((base, rsize))) {
                    st.record_buf_fb(fidx, r.addr, missing_res);
                    st.out.fallback_count += 1;
                    st.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: st.out.hits });
                }
            }
            ResolvedPlan::ResourceBuf { srv, resource, desc } => {
                if resource == 0 || snap.gone_ids.contains(&resource) {
                    if !st.try_push_null(fidx, r.addr, r.words, NullKind::GoneBuf) {
                        st.record_buf_fb(fidx, r.addr, true);
                        st.out.fallback_count += 1;
                        st.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: st.out.hits });
                    }
                    continue;
                }
                let buf_range = snap.buffers.get(&resource).copied().filter(|_| snap.known.contains(&resource));
                if let Err(missing_res) = st.resolve_buf(fidx, r.addr, r.words, srv, desc, buf_range) {
                    st.record_buf_fb(fidx, r.addr, missing_res && snap.known.contains(&resource));
                    st.out.fallback_count += 1;
                    st.items.push(ChunkItem::Fallback { slot_idx: fb_slot, hits_before: st.out.hits });
                }
            }
            ResolvedPlan::PlacedTex { srv, address, resource, desc } => {
                let slot_idx = st.slot_idx_for(fidx, r.addr);
                if let Some(CachedKind::Tex { srv: csrv, resource: res, image, blob, known_placed }) = try_cached_blob(&cached_input, r.addr, slot_idx.map(|(idx, _)| idx), r.words) {
                    let (idx, cache_fast) = slot_idx.expect("try_cached_blob requires Some(idx) for Tex");
                    st.out.tex_count += 1;
                    st.emit_presharded_tex(r.addr, idx, cache_fast, r.words, *res, *image, &blob.data[..blob.len], *csrv, *known_placed, false);
                } else {
                    st.resolve_placed_tex(slot_idx, r.addr, r.words, fb_slot, srv, address, resource, desc);
                }
            }
            ResolvedPlan::ResourceTex { srv, resource, desc } => {
                let slot_idx = st.slot_idx_for(fidx, r.addr);
                if let Some(CachedKind::Tex { srv: csrv, resource: res, image, blob, known_placed }) = try_cached_blob(&cached_input, r.addr, slot_idx.map(|(idx, _)| idx), r.words) {
                    let (idx, cache_fast) = slot_idx.expect("try_cached_blob requires Some(idx) for Tex");
                    st.out.tex_count += 1;
                    st.emit_presharded_tex(r.addr, idx, cache_fast, r.words, *res, *image, &blob.data[..blob.len], *csrv, *known_placed, false);
                } else {
                    st.resolve_res_tex(slot_idx, fidx, r.addr, r.words, fb_slot, srv, resource, desc);
                }
            }
            ResolvedPlan::PlacedStruct { srv: true, at, .. } | ResolvedPlan::ResourceStruct { srv: true, at, .. } => {
                if let Some((idx, cache_fast)) = st.slot_idx_for(fidx, r.addr) && idx < snap.heap_slots {
                    st.items.push(ChunkItem::StructView { addr: r.addr, fidx: idx, cache_fast, words: r.words, at });
                } else {
                    st.push_fb(fb_slot, |o| &mut o.fb_struct);
                }
            }
            ResolvedPlan::PlacedStruct { srv: false, .. } | ResolvedPlan::ResourceStruct { srv: false, .. } => st.push_fb(fb_slot, |o| &mut o.fb_struct),
            ResolvedPlan::Sampler { words } => {
                if let Some(CachedKind::Sampler { blob, .. }) = try_cached_blob(&cached_input, r.addr, None, r.words) {
                    if !st.push_sampler(r.addr, r.words, &blob.data[..blob.len], true) {
                        st.push_fb(fb_slot, |o| &mut o.fb_sampler);
                    }
                } else if !(snap.fast_aside
                    && snap.sampler_epoch_ok
                    && snap.sampler_size > 0
                    && snap.sampler_cache.get(&words).is_some_and(|&(_, blob)| st.push_sampler(r.addr, r.words, &blob.data[..blob.len], false)))
                {
                    st.push_fb(fb_slot, |o| &mut o.fb_sampler);
                }
            }
            ResolvedPlan::NoDesc => st.push_fb(fb_slot, |o| &mut o.fb_other),
        }
    }

    out.items = items;
    out.sharded = sharded;
}

#[derive(Clone, Copy)]
struct SlotPrepJob {
    epoch: u64,
    is_commit: bool,
    snap_ptr: usize,
    slots_ptr: usize,
    slots_len: usize,
    n_workers: usize,
    ranges: [(usize, usize); MAX_PREP_WORKERS],
    out_ptr: usize,
    commit_ctx_ptr: usize,
    commit_chunks_ptr: usize,
    commit_chunks_len: usize,
    commit_threads: usize,
}

#[repr(align(64))]
struct WorkerWake {
    epoch: std::sync::atomic::AtomicU64,
    parked: std::sync::atomic::AtomicBool,
    mu: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
}

impl Default for WorkerWake {
    fn default() -> Self {
        Self {
            epoch: std::sync::atomic::AtomicU64::new(0),
            parked: std::sync::atomic::AtomicBool::new(false),
            mu: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
        }
    }
}

struct SlotPrepPool {
    dispatch_lock: std::sync::Mutex<()>,
    job: std::cell::UnsafeCell<SlotPrepJob>,
    dispatch_epoch: std::sync::atomic::AtomicU64,
    workers: Vec<WorkerWake>,
    panicked: std::sync::atomic::AtomicBool,
    done_count: std::sync::atomic::AtomicUsize,
    done_lock: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
    spawn_workers: usize,
}

// SAFETY: Access to `job` is synchronized by `dispatch_lock` + Release/Acquire per-worker `epoch`
// stores and `done_count` completion before returning from dispatch.
unsafe impl Sync for SlotPrepPool {}

impl SlotPrepPool {
    fn new() -> Arc<Self> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
        // INVARIANT (#268): sized from the placed domain when `BOXON_CCD` is active (`available_parallelism()`
        // follows the creating thread's mask), and the workers place themselves below.
        let spawn_workers = ccd::parallelism(ccd::Group::Renderer)
            .map_or(MAX_PREP_WORKERS, |n| n.saturating_sub(1))
            .clamp(1, MAX_PREP_WORKERS);
        let initial_job = SlotPrepJob {
            epoch: 0,
            is_commit: false,
            snap_ptr: 0,
            slots_ptr: 0,
            slots_len: 0,
            n_workers: 0,
            ranges: [(0, 0); MAX_PREP_WORKERS],
            out_ptr: 0,
            commit_ctx_ptr: 0,
            commit_chunks_ptr: 0,
            commit_chunks_len: 0,
            commit_threads: 1,
        };
        let pool = Arc::new(Self {
            dispatch_lock: std::sync::Mutex::new(()),
            job: std::cell::UnsafeCell::new(initial_job),
            dispatch_epoch: std::sync::atomic::AtomicU64::new(0),
            workers: (0..spawn_workers).map(|_| WorkerWake::default()).collect(),
            panicked: std::sync::atomic::AtomicBool::new(false),
            done_count: std::sync::atomic::AtomicUsize::new(0),
            done_lock: std::sync::Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
            spawn_workers,
        });
        for worker_idx in 0..spawn_workers {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("vkback-slot{worker_idx}"))
                .spawn(move || {
                    ccd::pin(ccd::Group::Renderer);
                    let wake = &p.workers[worker_idx];
                    let mut seen_epoch = 0u64;
                    let mut last_was_commit = true;
                    loop {
                        let mut next_epoch = wake.epoch.load(Acquire);
                        // INVARIANT (#197): Spin briefly only right after `prepare_slots_parallel_into`
                        // (`!last_was_commit`) so `commit_fast_parallel` wakes without a futex syscall;
                        // after commit (`last_was_commit == true`), park immediately to free CPU cores
                        // for `vkback-desc`, `execpar`, `liststage`, and title threads.
                        if next_epoch == seen_epoch && !last_was_commit {
                            for _ in 0..2048 {
                                std::hint::spin_loop();
                                next_epoch = wake.epoch.load(Acquire);
                                if next_epoch != seen_epoch {
                                    break;
                                }
                            }
                        }
                        if next_epoch == seen_epoch {
                            let mut g = wake.mu.lock().unwrap_or_else(|e| e.into_inner());
                            wake.parked.store(true, Release);
                            // INVARIANT (#197): Pairs with coordinator `fence(SeqCst)` between
                            // `epoch.store(next_epoch, Release)` and `parked.load(Acquire)` so no
                            // worker can park after a wakeup check missed it.
                            std::sync::atomic::fence(SeqCst);
                            loop {
                                next_epoch = wake.epoch.load(Acquire);
                                if next_epoch != seen_epoch {
                                    break;
                                }
                                g = wake.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            wake.parked.store(false, Relaxed);
                        }
                        seen_epoch = next_epoch;
                        // SAFETY: Coordinator wrote `*p.job.get()` prior to the Release store on `wake.epoch`
                        // and does not overwrite it until all dispatched workers finish.
                        let job = unsafe { *p.job.get() };
                        last_was_commit = job.is_commit;
                        if worker_idx >= job.n_workers {
                            last_was_commit = true;
                            continue;
                        }
                        let (a, b) = job.ranges[worker_idx];
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            if job.is_commit {
                                let ctx = &*(job.commit_ctx_ptr as *const FastCommitCtx);
                                let chunks = std::slice::from_raw_parts(job.commit_chunks_ptr as *const ChunkOut, job.commit_chunks_len);
                                for s in ((worker_idx + 1)..COMMIT_SHARDS).step_by(job.commit_threads) {
                                    apply_fast_commit_shard(ctx, chunks, s);
                                }
                            } else {
                                let snap = &*(job.snap_ptr as *const SlotPrepSnap<'_>);
                                let slots = std::slice::from_raw_parts(job.slots_ptr as *const SlotRead, job.slots_len);
                                let out = &mut *(job.out_ptr as *mut ChunkOut).add(worker_idx + 1);
                                prepare_slots_chunk_into(snap, &slots[a..b], a, out);
                            }
                        }));
                        if res.is_err() {
                            p.panicked.store(true, Release);
                        }
                        if p.done_count.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1 == job.n_workers {
                            let _g = p.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                            p.done_cv.notify_one();
                        }
                    }
                });
        }
        pool
    }

    #[inline]
    fn wake_workers(&self, job: SlotPrepJob) {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
        let next_epoch = self.dispatch_epoch.fetch_add(1, Relaxed) + 1;
        // SAFETY: Caller holds `dispatch_lock` and previous batch has finished.
        unsafe {
            let slot = &mut *self.job.get();
            *slot = job;
            slot.epoch = next_epoch;
        }
        for w in 0..job.n_workers {
            let wake = &self.workers[w];
            wake.epoch.store(next_epoch, Release);
            // INVARIANT (#197): Pairs with worker `fence(SeqCst)` between `parked.store(true)` and
            // `epoch.load(Acquire)`, guaranteeing zero lost wakeups without a shared job mutex.
            std::sync::atomic::fence(SeqCst);
            if wake.parked.load(Acquire) {
                let _g = wake.mu.lock().unwrap_or_else(|e| e.into_inner());
                wake.cv.notify_one();
            }
        }
    }
}

fn shared_pool() -> &'static Arc<SlotPrepPool> {
    static POOL: std::sync::OnceLock<Arc<SlotPrepPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(SlotPrepPool::new)
}

#[cfg(test)]
pub(super) fn prepare_slots_parallel(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], threads: usize) -> Vec<ChunkOut> {
    let mut chunks = Vec::new();
    let n = prepare_slots_parallel_into(snap, slots, threads, &mut chunks);
    chunks.truncate(n);
    chunks
}

pub(super) fn prepare_slots_parallel_into(
    snap: &SlotPrepSnap<'_>,
    slots: &[SlotRead],
    threads: usize,
    chunks: &mut Vec<ChunkOut>,
) -> usize {
    let pool = shared_pool();
    let max_threads = (pool.spawn_workers + 1).clamp(2, MAX_PREP_THREADS);
    let n_chunks = threads.clamp(1, max_threads).min(slots.len().div_ceil(256).max(1));
    if chunks.is_empty() {
        chunks.push(ChunkOut::default());
    }
    if n_chunks <= 1 {
        prepare_slots_chunk_into(snap, slots, 0, &mut chunks[0]);
        return 1;
    }
    let chunk_len = slots.len().div_ceil(n_chunks);
    let mut ranges = [(0usize, 0usize); MAX_PREP_THREADS];
    let mut actual_chunks = 0usize;
    let mut start = 0usize;
    while start < slots.len() && actual_chunks < max_threads {
        let end = (start + chunk_len).min(slots.len());
        ranges[actual_chunks] = (start, end);
        actual_chunks += 1;
        start = end;
    }
    if actual_chunks <= 1 {
        prepare_slots_chunk_into(snap, slots, 0, &mut chunks[0]);
        return 1;
    }
    while chunks.len() < actual_chunks {
        chunks.push(ChunkOut::default());
    }
    let n_workers = actual_chunks - 1;
    let _dispatch = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    let out_ptr = chunks.as_mut_ptr() as usize;
    pool.panicked.store(false, std::sync::atomic::Ordering::Release);
    pool.done_count.store(0, std::sync::atomic::Ordering::Release);
    let mut worker_ranges = [(0, 0); MAX_PREP_WORKERS];
    worker_ranges.copy_from_slice(&ranges[1..MAX_PREP_THREADS]);
    pool.wake_workers(SlotPrepJob {
        epoch: 0,
        is_commit: false,
        snap_ptr: (snap as *const SlotPrepSnap<'_>) as usize,
        slots_ptr: slots.as_ptr() as usize,
        slots_len: slots.len(),
        n_workers,
        ranges: worker_ranges,
        out_ptr,
        commit_ctx_ptr: 0,
        commit_chunks_ptr: 0,
        commit_chunks_len: 0,
        commit_threads: 1,
    });

    let (a0, b0) = ranges[0];
    // SAFETY: `out_ptr` has `chunks.len() >= actual_chunks >= 1` slots and workers only touch indices `1..=n_workers`.
    unsafe { prepare_slots_chunk_into(snap, &slots[a0..b0], a0, &mut *(out_ptr as *mut ChunkOut)) };

    wait_pool_done(pool, n_workers);
    assert!(!pool.panicked.load(std::sync::atomic::Ordering::Acquire), "slot prep worker panicked");
    actual_chunks
}

/// Spins briefly on `pool.done_count` before blocking on `done_lock`/`done_cv` so short parallel
/// slot prep/commit batches complete without kernel futex wake/wait syscalls.
#[inline]
fn wait_pool_done(pool: &SlotPrepPool, n_workers: usize) {
    for _ in 0..2048 {
        if pool.done_count.load(std::sync::atomic::Ordering::Acquire) >= n_workers {
            return;
        }
        std::hint::spin_loop();
    }
    let mut dg = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
    while pool.done_count.load(std::sync::atomic::Ordering::Acquire) < n_workers {
        dg = pool.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) struct FastCommitCtx {
    pub(super) slot_cache_ptr: *mut crate::slotcache::FastSlot<[u32; 3]>,
    pub(super) slot_cache_len: usize,
    pub(super) view_addr_ptr: *mut crate::slotcache::FastSlot<u64>,
    pub(super) view_addr_len: usize,
    pub(super) buf_words_ptr: *mut u64,
    pub(super) buf_words_len: usize,
    pub(super) buf_summary_ptr: *mut u64,
    pub(super) non_null_words_ptr: *mut u64,
    pub(super) non_null_words_len: usize,
    pub(super) non_null_summary_ptr: *mut u64,
    pub(super) image_words_ptr: *mut u64,
    pub(super) image_words_len: usize,
    pub(super) image_summary_ptr: *mut u64,
    pub(super) uav_image_words_ptr: *mut u64,
    pub(super) uav_image_words_len: usize,
    pub(super) uav_image_summary_ptr: *mut u64,
    pub(super) shown0_ptr: *mut u64,
    pub(super) shown0_len: usize,
    pub(super) slot_img_ptr: *mut u64,
    pub(super) slot_img_len: usize,
}

unsafe impl Sync for FastCommitCtx {}

#[inline]
fn apply_fast_commit_shard(ctx: &FastCommitCtx, chunks: &[ChunkOut], shard: usize) {
    for chunk in chunks {
        let fcs = &chunk.fast_commits[shard];
        let m = fcs.len();
        for (ii, fc) in fcs.iter().enumerate() {
            if ii + 24 < m {
                let ni = fcs[ii + 24].fidx as usize;
                debug_assert!(ni < ctx.slot_cache_len && ni < ctx.view_addr_len);
                unsafe {
                    crate::slotcache::Paged::prefetch_fast_raw(ctx.slot_cache_ptr, ni);
                    crate::slotcache::Paged::prefetch_fast_raw(ctx.view_addr_ptr, ni);
                }
            }
            let i = fc.fidx as usize;
            debug_assert!(i < ctx.slot_cache_len);
            debug_assert!(((fc.fidx >> 6) as usize) < ctx.buf_words_len.min(ctx.non_null_words_len));
            unsafe {
                match fc.op {
                    FastOp::CbvBuf => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::write_fast_raw(ctx.view_addr_ptr, i, fc.buf_addr);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    FastOp::StorageBuf => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::write_fast_raw(ctx.view_addr_ptr, i, fc.buf_addr);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    FastOp::NullPresharded => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    FastOp::NullAlready => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                    }
                    FastOp::TexSame => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    FastOp::TexTransition => {
                        debug_assert!(i < ctx.view_addr_len && i < ctx.shown0_len && i < ctx.slot_img_len && ((fc.fidx >> 6) as usize) < ctx.image_words_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.image_words_ptr, ctx.image_summary_ptr, fc.fidx);
                        *ctx.shown0_ptr.add(i) = fc.buf_addr;
                        *ctx.slot_img_ptr.add(i) = fc.resource;
                    }
                }
                if matches!(fc.op, FastOp::CbvBuf | FastOp::StorageBuf | FastOp::NullPresharded) && fc.resource != 0 {
                    debug_assert!(i < ctx.shown0_len && i < ctx.slot_img_len && ((fc.fidx >> 6) as usize) < ctx.image_words_len.min(ctx.uav_image_words_len));
                    crate::slotcache::SlotBits::remove_raw_disjoint(ctx.image_words_ptr, ctx.image_summary_ptr, fc.fidx);
                    crate::slotcache::SlotBits::remove_raw_disjoint(ctx.uav_image_words_ptr, ctx.uav_image_summary_ptr, fc.fidx);
                    *ctx.shown0_ptr.add(i) = 0;
                    *ctx.slot_img_ptr.add(i) = 0;
                }
                crate::slotcache::Paged::write_fast_raw(ctx.slot_cache_ptr, i, fc.words);
            }
        }
    }
}

pub(super) fn commit_fast_parallel(ctx: &FastCommitCtx, chunks: &[ChunkOut], threads: usize) {
    let total: usize = chunks.iter().map(|c| c.fast_buf_count + c.fast_null_count + c.fast_tex_count).sum();
    if total == 0 {
        return;
    }
    let pool = shared_pool();
    let max_threads = (pool.spawn_workers + 1).min(COMMIT_SHARDS);
    let n_threads = threads.clamp(1, max_threads);
    if total < 2048 || n_threads <= 1 {
        for s in 0..COMMIT_SHARDS {
            apply_fast_commit_shard(ctx, chunks, s);
        }
        return;
    }
    let n_workers = n_threads - 1;
    let _dispatch = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    pool.panicked.store(false, std::sync::atomic::Ordering::Release);
    pool.done_count.store(0, std::sync::atomic::Ordering::Release);
    pool.wake_workers(SlotPrepJob {
        epoch: 0,
        is_commit: true,
        snap_ptr: 0,
        slots_ptr: 0,
        slots_len: 0,
        n_workers,
        ranges: [(0, 0); MAX_PREP_WORKERS],
        out_ptr: 0,
        commit_ctx_ptr: (ctx as *const FastCommitCtx) as usize,
        commit_chunks_ptr: chunks.as_ptr() as usize,
        commit_chunks_len: chunks.len(),
        commit_threads: n_threads,
    });

    for s in (0..COMMIT_SHARDS).step_by(n_threads) {
        apply_fast_commit_shard(ctx, chunks, s);
    }

    wait_pool_done(pool, n_workers);
    assert!(!pool.panicked.load(std::sync::atomic::Ordering::Acquire), "slot commit worker panicked");
}

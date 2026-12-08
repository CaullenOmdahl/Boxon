//! Parallel descriptor slot resolution workers (`SlotPrepPool`) for `live/slots.rs`.

use super::*;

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
    SamplerPresharded { addr: u64, words: [u32; 3] },
    StructView { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], at: u64 },
    Null { addr: u64, fidx: Option<u32>, words: [u32; 3] },
    NullPresharded { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], kind: NullKind, clear_img: bool },
    NullAlready { addr: u64, fidx: u32, cache_fast: bool, words: [u32; 3], kind: NullKind },
    AddrZero { addr: u64, fidx: Option<u32>, words: [u32; 3], len: u64 },
    Fallback { slot_idx: u32, hits_before: u64 },
}

pub(super) const COMMIT_SHARDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FastCommit {
    pub(super) fidx: u32,
    /// 0 = CBV Buf, 1 = SRV/UAV Buf, 2 = NullPresharded, 3 = NullAlready,
    /// 4 = TexPresharded (same image/resource), 5 = TexPresharded (transient image/resource change)
    pub(super) op: u8,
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
        self.items.clear();
        for s in &mut self.sharded {
            s.clear();
        }
        for s in &mut self.fast_commits {
            s.clear();
        }
        self.tex_img_deltas.clear();
        self.tex_res_deltas.clear();
        self.base_idx = 0;
        self.hits = 0;
        self.buf_count = 0;
        self.fast_buf_count = 0;
        self.tex_count = 0;
        self.fast_tex_count = 0;
        self.null_count = 0;
        self.fast_null_count = 0;
        self.null_already_count = 0;
        self.fast_nav_count = 0;
        self.fast_az_count = 0;
        self.fallback_count = 0;
        self.fb_uav_depth = 0;
        self.fb_uav_target = 0;
        self.fb_uav_no_view = 0;
        self.fb_uav_no_placed = 0;
        self.fb_uav_other = 0;
        self.fb_tex_miss = 0;
        self.fb_buf_no_idx = 0;
        self.fb_buf_hook = 0;
        self.fb_buf_no_res = 0;
        self.fb_buf_align = 0;
        self.fb_struct = 0;
        self.fb_sampler = 0;
        self.fb_other = 0;
        self.sorted_unique = true;
        self.has_deduped = false;
        self.first_addr = 0;
        self.last_addr = 0;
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
    pub(super) paced_set: &'a crate::fx::HashSet<u64>,
    pub(super) structure_views: &'a std::collections::HashMap<u32, crate::rtas::StructureViewBinding>,
    pub(super) sampler_cache: &'a HashMap<[u32; 13], (ash::vk::Sampler, crate::Blob)>,
    pub(super) sampler_heaps: &'a HashMap<u64, crate::Heap>,
    pub(super) sampler_size: u64,
    pub(super) sampler_epoch_ok: bool,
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
fn slot_idx_for(snap: &SlotPrepSnap<'_>, last_heap: &mut (u64, u64, u32), fidx: Option<u32>, addr: u64) -> Option<(u32, bool)> {
    match fidx {
        Some(idx) => Some((idx, true)),
        None => slot_index_in(snap.view_heaps, last_heap, addr).map(|idx| (idx, false)),
    }
}

#[inline(always)]
fn pure_fast_idx(snap: &SlotPrepSnap<'_>, last_heap: &mut (u64, u64, u32), fidx: Option<u32>, addr: u64) -> Option<(u32, bool, bool)> {
    let (idx, cache_fast) = slot_idx_for(snap, last_heap, fidx, addr)?;
    if idx < snap.heap_slots && u64::from(idx) < snap.strides_cap && !snap.read_hooks.contains(idx) {
        Some((idx, cache_fast, snap.image_slots.contains(idx) || snap.uav_image_slots.contains(idx)))
    } else {
        None
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_buf_fb(
    snap: &SlotPrepSnap<'_>,
    last_heap: &mut (u64, u64, u32),
    fidx: Option<u32>,
    addr: u64,
    missing_res: bool,
    no_idx: &mut usize,
    hook: &mut usize,
    no_res: &mut usize,
    align: &mut usize,
) {
    match slot_idx_for(snap, last_heap, fidx, addr) {
        Some((idx, _)) if idx < snap.heap_slots && u64::from(idx) < snap.strides_cap => {
            if snap.read_hooks.contains(idx) {
                *hook += 1;
            } else if missing_res {
                *no_res += 1;
            } else {
                *align += 1;
            }
        }
        _ => *no_idx += 1,
    }
}

#[inline]
pub(super) fn decode_buf_view(
    srv: bool,
    desc: &[u32; 10],
    base: u64,
    rsize: u64,
    view_align: u64,
    texel_align: u64,
) -> Option<(u64, u64, u32, Option<(bool, u32)>, bool)> {
    let (first, num, stride, raw0) = crate::viewdesc::buffer(srv, desc);
    let raw = raw0 || desc[0] == 39;
    let (esize, entry, texel) = if raw {
        (4u64, 1u32, None)
    } else if stride != 0 && desc[0] == 0 {
        (u64::from(stride), stride, None)
    } else {
        let b = crate::fmt::dxgi(desc[0], false).map_or(4, |f| f.1);
        (u64::from(b), b | crate::fmt::view_kind(desc[0]), Some((srv, desc[0])))
    };
    let off = first.checked_mul(esize)?;
    let at = base.checked_add(off)?;
    let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
    let min_unit = if texel.is_some() { esize } else { 4 };
    if at == 0 || len < min_unit {
        return Some((0, 0, 0, None, true));
    }
    // INVARIANT (#143, #162): 16-bit typed buffer views stay on the parallel fast path via
    // immutable R16*_UINT companion descriptors at index + RAW_TWIN; never re-introduce serial bailouts
    // or draw-time dbuf0 rewrites.
    let align_ok = at % view_align == 0 && (texel.is_none() || at % texel_align == 0);
    if !align_ok {
        return None;
    }
    Some((at, len, entry, texel, false))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn record_uav_fb(
    snap: &SlotPrepSnap<'_>,
    res_id: Option<u64>,
    is_target: bool,
    is_placed: bool,
    depth: &mut usize,
    target: &mut usize,
    no_view: &mut usize,
    no_placed: &mut usize,
    other: &mut usize,
) {
    if is_target {
        *target += 1;
    } else if let Some(img) = res_id.and_then(|id| snap.images.get(&id)) {
        if img.depth { *depth += 1; } else { *no_view += 1; }
    } else if is_placed {
        *no_placed += 1;
    } else {
        *other += 1;
    }
}

#[inline(always)]
fn can_fast_commit(snap: &SlotPrepSnap<'_>, addr: u64, idx: u32, cache_fast: bool, _is_buf: bool) -> bool {
    cache_fast
        && (idx as usize) < snap.slot_cache_fast_len
        && (idx as usize) < snap.view_addr_fast_len
        && ((idx >> 6) as usize) < snap.bits_words_len
        && (snap.structure_views.is_empty() || !snap.structure_views.contains_key(&idx))
        && !snap
            .retry_bloom
            .is_some_and(|b| crate::backoff::Backoff::bloom_may_contain(&b, addr))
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
    ((idx >> 12) as usize) & (COMMIT_SHARDS - 1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn try_push_null(
    snap: &SlotPrepSnap<'_>,
    last_heap: &mut (u64, u64, u32),
    sharded: &mut [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    items: &mut Vec<ChunkItem>,
    out: &mut ChunkOut,
    null_count: &mut usize,
    null_already_count: &mut usize,
    fidx: Option<u32>,
    addr: u64,
    words: [u32; 3],
    kind: NullKind,
) -> bool {
    let Some((idx, cache_fast)) = slot_idx_for(snap, last_heap, fidx, addr) else {
        return false;
    };
    if idx >= snap.heap_slots
        || u64::from(idx) >= snap.strides_cap
        || snap.read_hooks.contains(idx)
    {
        return false;
    }
    let has_img = snap.image_slots.contains(idx) || snap.uav_image_slots.contains(idx);
    if !has_img && !snap.non_null_slots.contains(idx) && !snap.buffer_slots.contains(idx) {
        if snap.stride_owed_none && can_fast_commit(snap, addr, idx, cache_fast, false) {
            let (sample_ok, cw, add_nav, add_az) = match kind {
                NullKind::NotAView => (!snap.sample_nav, NON_VIEW_WORDS, 1, 0),
                NullKind::AddrZero(_) => (!snap.sample_az, words, 0, 1),
                NullKind::GoneBuf => (true, cache_words_for(words), 0, 0),
            };
            if sample_ok {
                out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: 3, words: cw, buf_addr: 0, resource: 0 });
                out.fast_null_count += 1;
                out.fast_nav_count += add_nav;
                out.fast_az_count += add_az;
                *null_already_count += 1;
                return true;
            }
        }
        *null_already_count += 1;
        items.push(ChunkItem::NullAlready { addr, fidx: idx, cache_fast, words, kind });
        true
    } else if snap.fast_aside && (has_img || snap.non_null_slots.contains(idx)) {
        let zero_stride = snap.buffer_slots.contains(idx) && snap.has_strides;
        sharded[(idx as usize) & (crate::descjob::DESC_SHARDS - 1)]
            .push(crate::descjob::Job::Null { index: idx, zero_stride });
        let img_bounds_ok = !has_img || ((idx as usize) < snap.shown0.len() && (idx as usize) < snap.slot_img.len());
        if img_bounds_ok && can_fast_commit(snap, addr, idx, cache_fast, false) {
            let (sample_ok, cw, add_nav, add_az) = match kind {
                NullKind::NotAView => (!snap.sample_nav, NON_VIEW_WORDS, 1, 0),
                NullKind::AddrZero(_) => (!snap.sample_az, words, 0, 1),
                NullKind::GoneBuf => (true, cache_words_for(words), 0, 0),
            };
            if sample_ok {
                if has_img {
                    record_clear_img_deltas(snap, out, idx);
                }
                out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: 2, words: cw, buf_addr: 0, resource: u64::from(has_img) });
                out.fast_null_count += 1;
                out.fast_nav_count += add_nav;
                out.fast_az_count += add_az;
                *null_count += 1;
                return true;
            }
        }
        *null_count += 1;
        items.push(ChunkItem::NullPresharded { addr, fidx: idx, cache_fast, words, kind, clear_img: has_img });
        true
    } else {
        false
    }
}

#[inline]
fn resolve_placed_tex_id(snap: &SlotPrepSnap<'_>, address: u64, resource: &[u32; 14]) -> (Option<u64>, bool, bool) {
    let mut key_words = *resource;
    key_words[1] = 0;
    key_words[13] = 0;
    let has_target = snap.targets_at.contains_key(&address);
    let alias = if has_target {
        let mut b = [0u8; 56];
        for (k, w) in key_words.iter().enumerate() {
            b[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        crate::ResourceDesc::parse(&b)
            .and_then(|rd| crate::placed::alias_at_ro(snap.targets_at, snap.images, address, &rd))
    } else {
        None
    };
    let is_target = has_target && alias.is_none();
    let known_placed = alias.is_none();
    let id = alias.or_else(|| snap.placed_ids.get(&(address, key_words)).copied());
    (id, known_placed, is_target)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_tex_item(
    snap: &SlotPrepSnap<'_>,
    sharded: &mut [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    items: &mut Vec<ChunkItem>,
    out: &mut ChunkOut,
    tex_count: &mut usize,
    addr: u64,
    idx: u32,
    cache_fast: bool,
    words: [u32; 3],
    resource: u64,
    image: ash::vk::Image,
    view: ash::vk::ImageView,
    srv: bool,
    known_placed: bool,
    clamped: bool,
) {
    *tex_count += 1;
    let binding = if srv { 0usize } else { 1usize };
    let uav_needs_texback = !srv
        && resource != 0
        && snap.images.get(&resource).is_some_and(|i| crate::texback::wanted(&i.desc));
    let had_buf = snap.buffer_slots.contains(idx);
    if !uav_needs_texback
        && snap.fast_aside
        && u64::from(idx) < snap.strides_cap
        && crate::desccheck::check_slot(binding as u32, idx, snap.desc_cnt[binding])
        && !snap.read_hooks.contains(idx)
        && !snap.fresh_images.contains_key(&image)
        && let Some(blob) = snap.img_blobs.get(&(binding as u32, ash::vk::Handle::as_raw(view)))
    {
        let shard = (idx as usize) & (crate::descjob::DESC_SHARDS - 1);
        if had_buf && snap.has_strides {
            sharded[shard].push(crate::descjob::Job::Bytes { sel: 2, len: 4, off: u64::from(idx) * 4, data: [0; crate::DESC_MAX] });
            sharded[shard].push(crate::descjob::Job::Bytes { sel: 2, len: 8, off: crate::VIEW_ADDRESSES + u64::from(idx) * 8, data: [0; crate::DESC_MAX] });
        }
        let off = snap.desc_boff[binding] + u64::from(idx) * snap.desc_dsz[binding];
        sharded[shard].push(crate::descjob::Job::Bytes {
            sel: 0,
            len: blob.len as u8,
            off,
            data: blob.data,
        });
        let raw_img = ash::vk::Handle::as_raw(image);
        let fast_base = srv
            && !snap.uav_image_slots.contains(idx)
            && snap.index_slots
            && !clamped
            && (!known_placed || snap.paced_set.is_empty() || !snap.paced_set.contains(&addr))
            && can_fast_commit(snap, addr, idx, cache_fast, false);
        let old_res = snap.slot_img.get(idx as usize).copied().unwrap_or(0);
        let old_raw = snap.shown0.get(idx as usize).copied().unwrap_or(0);
        if fast_base
            && !had_buf
            && resource != 0
            && snap.image_slots.contains(idx)
            && snap.non_null_slots.contains(idx)
            && old_res == resource
            && old_raw == raw_img
        {
            out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: 4, words, buf_addr: 0, resource: 0 });
            out.fast_tex_count += 1;
            return;
        }
        if fast_base
            && (known_placed || resource == 0)
            && (idx as usize) < snap.shown0.len()
            && (idx as usize) < snap.slot_img.len()
        {
            let new_res = if known_placed { resource } else { 0 };
            out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: 5, words, buf_addr: raw_img, resource: new_res });
            if old_raw != raw_img {
                out.tex_img_deltas.push((old_raw, raw_img));
            }
            if old_res != new_res {
                out.tex_res_deltas.push((old_res, new_res, idx));
            }
            out.fast_tex_count += 1;
            return;
        }
        items.push(ChunkItem::TexPresharded { addr, fidx: idx, cache_fast, words, resource, image, srv, known_placed, clamped });
        return;
    }
    items.push(ChunkItem::Tex {
        addr,
        fidx: idx,
        cache_fast,
        words,
        resource,
        image,
        view,
        srv,
        known_placed,
        clamped,
    });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_buf_job(
    snap: &SlotPrepSnap<'_>,
    sharded: &mut [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    items: &mut Vec<ChunkItem>,
    out: &mut ChunkOut,
    buf_count: &mut usize,
    idx: u32,
    cache_fast: bool,
    kind: u32,
    cbv: bool,
    twin: bool,
    clear_img: bool,
    buf_addr: u64,
    len: u64,
    entry: u32,
    texel: Option<(bool, u32)>,
    addr: u64,
    words: [u32; 3],
) {
    let entry_opt = if cbv {
        (!clear_img && snap.buffer_slots.contains(idx)).then_some(0)
    } else {
        Some(entry)
    };
    sharded[(idx as usize) & (crate::descjob::DESC_SHARDS - 1)].push(crate::descjob::Job::Buf(
        crate::descjob::BufJob {
            index: idx, kind, cbv, twin, addr: buf_addr, len, texel, entry: entry_opt, clear_img,
        },
    ));
    *buf_count += 1;
    let img_bounds_ok = !clear_img || ((idx as usize) < snap.shown0.len() && (idx as usize) < snap.slot_img.len());
    if img_bounds_ok && can_fast_commit(snap, addr, idx, cache_fast, true) {
        if clear_img {
            record_clear_img_deltas(snap, out, idx);
        }
        out.fast_commits[fast_commit_shard(idx)].push(FastCommit { fidx: idx, op: if cbv { 0 } else { 1 }, words, buf_addr, resource: u64::from(clear_img) });
        out.fast_buf_count += 1;
    } else {
        items.push(ChunkItem::Buf { addr, fidx: idx, cache_fast, words, buf_addr, cbv, clear_img });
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
    let mut last_heap = (0u64, 0u64, 0u32);
    let mut hits = 0u64;
    let mut buf_count = 0usize;
    let mut tex_count = 0usize;
    let mut null_count = 0usize;
    let mut null_already_count = 0usize;
    let mut fallback_count = 0usize;
    let mut fb_uav_depth = 0usize;
    let mut fb_uav_target = 0usize;
    let mut fb_uav_no_view = 0usize;
    let mut fb_uav_no_placed = 0usize;
    let mut fb_uav_other = 0usize;
    let mut fb_tex_miss = 0usize;
    let mut fb_buf_no_idx = 0usize;
    let mut fb_buf_hook = 0usize;
    let mut fb_buf_no_res = 0usize;
    let mut fb_buf_align = 0usize;
    let mut fb_struct = 0usize;
    let mut fb_sampler = 0usize;
    let mut fb_other = 0usize;
    let mut sorted_unique = true;
    let mut has_deduped = false;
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
    let first_addr = slots.first().map_or(0, |r| r.addr);
    let last_addr = slots.last().map_or(0, |r| r.addr);

    for i in 0..n {
        if i + 12 < n {
            snap.slot_cache.prefetch(unsafe { slots.get_unchecked(i + 12).addr });
        }
        let r = unsafe { slots.get_unchecked(i) };
        if r.addr & DEDUPED != 0 {
            sorted_unique = false;
            has_deduped = true;
            fallback_count += 1;
            fb_other += 1;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }
        if i > 0 && r.addr <= prev_addr {
            sorted_unique = false;
        }
        prev_addr = r.addr;

        let (hit, fidx) = snap.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
        if hit {
            hits += 1;
            if !snap.index_slots {
                match fidx {
                    Some(idx) => {
                        if snap.read_hooks.contains(idx) {
                            items.push(ChunkItem::HitHook { addr: r.addr, idx });
                        }
                    }
                    None => {
                        if let Some(idx) = slot_index_in(snap.view_heaps, &mut last_heap, r.addr) {
                            if snap.read_hooks.contains(idx) {
                                items.push(ChunkItem::HitHook { addr: r.addr, idx });
                            }
                        }
                    }
                }
            }
            continue;
        }
        if !snap.stale_words.is_empty() && snap.stale_words.contains_key(&r.addr) {
            fallback_count += 1;
            fb_other += 1;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }

        if r.words[0] != frame::views::VIEW_TAG {
            if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::NotAView) {
                null_count += 1;
                items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
            }
            continue;
        }
        if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
            if address == 0 {
                let len = u64::from(size);
                if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::AddrZero(len)) {
                    items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len });
                }
                continue;
            }
            if snap.fast_aside && address % snap.view_align == 0 {
                if let Some((idx, cache_fast, clear_img)) = pure_fast_idx(snap, &mut last_heap, fidx, r.addr) {
                    push_buf_job(snap, &mut sharded, &mut items, out, &mut buf_count, idx, cache_fast, 0, true, false, clear_img, address, u64::from(size), 0, None, r.addr, r.words);
                    continue;
                }
            }
            fallback_count += 1;
            record_buf_fb(snap, &mut last_heap, fidx, r.addr, false, &mut fb_buf_no_idx, &mut fb_buf_hook, &mut fb_buf_no_res, &mut fb_buf_align);
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }

        match snap.table.resolve_ref(r.words) {
            frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && resource[0] == 1 =>
            {
                if address == 0 {
                    if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::AddrZero(0)) {
                        items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                    }
                    continue;
                }
                let mut zero_len = false;
                if snap.fast_aside {
                    if let Some((idx, cache_fast, clear_img)) = pure_fast_idx(snap, &mut last_heap, fidx, r.addr) {
                        let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                        let desc: [u32; 10] = rest[..10].try_into().unwrap();
                        match decode_buf_view(!unordered, &desc, address, rsize, snap.view_align, snap.texel_align) {
                            Some((_, _, _, _, true)) => zero_len = true,
                            Some((at, len, entry, texel, false)) => {
                                let kind = if unordered { 1 } else { 0 };
                                push_buf_job(snap, &mut sharded, &mut items, out, &mut buf_count, idx, cache_fast, kind, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                                continue;
                            }
                            None => {}
                        }
                    }
                }
                if zero_len {
                    if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::AddrZero(0)) {
                        items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                    }
                    continue;
                }
                fallback_count += 1;
                record_buf_fb(snap, &mut last_heap, fidx, r.addr, false, &mut fb_buf_no_idx, &mut fb_buf_hook, &mut fb_buf_no_res, &mut fb_buf_align);
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Placed { unordered: false, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && address != 0 && snap.watch_sh_tex_off =>
            {
                if let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                {
                    let (resolved_id, known_placed, _) = resolve_placed_tex_id(snap, address, resource);
                    if let Some(pid) = resolved_id {
                        let first = if rest[1] == 4 { rest[4].min(15) } else { 0 };
                        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                        if (!known_placed || !snap.held_from.get(&pid).is_some_and(|&h| first < h))
                            && let Some((image, view, clamped)) = crate::slotwrite::resolve_existing_srv_view(
                                snap.images,
                                snap.views,
                                snap.partial_min_lod, snap.held_from,
                                snap.min_lod_supported,
                                pid,
                                desc,
                            )
                        {
                            push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, pid, image, view, true, known_placed, clamped);
                            continue;
                        }
                    }
                }
                fallback_count += 1;
                fb_tex_miss += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                if address == 0 {
                    let len = u64::from(size);
                    if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::AddrZero(len)) {
                        items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len });
                    }
                    continue;
                }
                if snap.fast_aside && address % snap.view_align == 0 {
                    if let Some((idx, cache_fast, clear_img)) = pure_fast_idx(snap, &mut last_heap, fidx, r.addr) {
                        push_buf_job(snap, &mut sharded, &mut items, out, &mut buf_count, idx, cache_fast, 0, true, false, clear_img, address, u64::from(size), 0, None, r.addr, r.words);
                        continue;
                    }
                }
                fallback_count += 1;
                record_buf_fb(snap, &mut last_heap, fidx, r.addr, false, &mut fb_buf_no_idx, &mut fb_buf_hook, &mut fb_buf_no_res, &mut fb_buf_align);
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                if d[1] == 1 =>
            {
                let mut zero_addr = false;
                let mut missing_res = false;
                if *resource == 0 || snap.gone_ids.contains(resource) {
                    if try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::GoneBuf,
                    ) {
                        continue;
                    }
                    missing_res = true;
                } else if snap.fast_aside && snap.known.contains(resource) {
                    if let Some((idx, cache_fast, clear_img)) = pure_fast_idx(snap, &mut last_heap, fidx, r.addr) {
                        if let Some(&(base, rsize)) = snap.buffers.get(resource) {
                            match decode_buf_view(true, d, base, rsize, snap.view_align, snap.texel_align) {
                                Some((_, _, _, _, true)) => zero_addr = true,
                                Some((at, len, entry, texel, false)) => {
                                    push_buf_job(snap, &mut sharded, &mut items, out, &mut buf_count, idx, cache_fast, 0, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                                    continue;
                                }
                                None => {}
                            }
                        } else {
                            missing_res = true;
                        }
                    }
                }
                if zero_addr {
                    if !try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::AddrZero(0),
                    ) {
                        items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                    }
                } else {
                    fallback_count += 1;
                    record_buf_fb(snap, &mut last_heap, fidx, r.addr, missing_res, &mut fb_buf_no_idx, &mut fb_buf_hook, &mut fb_buf_no_res, &mut fb_buf_align);
                    items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
                }
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                if d[1] != crate::viewdesc::SRV_STRUCTURE && snap.watch_sh_tex_off =>
            {
                if *resource == 0 {
                    if let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                        && idx < snap.heap_slots
                        && let Some(&(img, view)) = snap.nulls.get(&(d[1], false))
                    {
                        push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, 0, img.image, view, true, false, false);
                        continue;
                    }
                } else if snap.gone_ids.contains(resource) {
                    if try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::GoneBuf,
                    ) {
                        continue;
                    }
                } else if snap.known.contains(resource)
                    && let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                    && let Some((image, view, clamped)) = crate::slotwrite::resolve_existing_srv_view(
                        snap.images,
                        snap.views,
                        snap.partial_min_lod, snap.held_from,
                        snap.min_lod_supported,
                        *resource,
                        d,
                    )
                {
                    push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, *resource, image, view, true, false, clamped);
                    continue;
                }
                fallback_count += 1;
                fb_tex_miss += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                if d[1] == 1 =>
            {
                let mut zero_addr = false;
                let mut missing_res = false;
                if *resource == 0 || snap.gone_ids.contains(resource) {
                    if try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::GoneBuf,
                    ) {
                        continue;
                    }
                    missing_res = true;
                } else if snap.fast_aside && snap.known.contains(resource) {
                    if let Some((idx, cache_fast, clear_img)) = pure_fast_idx(snap, &mut last_heap, fidx, r.addr) {
                        if let Some(&(base, rsize)) = snap.buffers.get(resource) {
                            match decode_buf_view(false, d, base, rsize, snap.view_align, snap.texel_align) {
                                Some((_, _, _, _, true)) => zero_addr = true,
                                Some((at, len, entry, texel, false)) => {
                                    push_buf_job(snap, &mut sharded, &mut items, out, &mut buf_count, idx, cache_fast, 1, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                                    continue;
                                }
                                None => {}
                            }
                        } else {
                            missing_res = true;
                        }
                    }
                }
                if zero_addr {
                    if !try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::AddrZero(0),
                    ) {
                        items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                    }
                } else {
                    fallback_count += 1;
                    record_buf_fb(snap, &mut last_heap, fidx, r.addr, missing_res, &mut fb_buf_no_idx, &mut fb_buf_hook, &mut fb_buf_no_res, &mut fb_buf_align);
                    items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
                }
            }
            frame::views::ResolvedRef::Placed { unordered: true, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && resource[0] != 1 =>
            {
                let mut is_target = false;
                let mut res_id = None;
                if address != 0
                    && snap.watch_sh_tex_off
                    && let Some(instance) = snap.instance
                    && let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                {
                    let (id, known_placed, tgt) = resolve_placed_tex_id(snap, address, resource);
                    is_target = tgt;
                    res_id = id;
                    if let Some(pid) = res_id {
                        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                        if let Some((image, view)) = crate::slotwrite::resolve_existing_uav_view(
                            instance,
                            snap.phys,
                            snap.images,
                            snap.views, snap.held_from,
                            pid,
                            desc,
                        ) {
                            push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, pid, image, view, false, known_placed, false);
                            continue;
                        }
                    }
                }
                fallback_count += 1;
                record_uav_fb(snap, res_id, is_target, true, &mut fb_uav_depth, &mut fb_uav_target, &mut fb_uav_no_view, &mut fb_uav_no_placed, &mut fb_uav_other);
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                if d[1] != 1 && d[1] != crate::viewdesc::SRV_STRUCTURE =>
            {
                if *resource == 0 {
                    if snap.watch_sh_tex_off
                        && let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                        && idx < snap.heap_slots
                        && let Some(&(img, view)) = snap.nulls.get(&(d[1], true))
                    {
                        push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, 0, img.image, view, false, false, false);
                        continue;
                    }
                } else if snap.gone_ids.contains(resource) {
                    if try_push_null(
                        snap,
                        &mut last_heap,
                        &mut sharded,
                        &mut items,
                        out,
                        &mut null_count,
                        &mut null_already_count,
                        fidx,
                        r.addr,
                        r.words,
                        NullKind::GoneBuf,
                    ) {
                        continue;
                    }
                } else if snap.watch_sh_tex_off
                    && snap.known.contains(resource)
                    && let Some(instance) = snap.instance
                    && let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                    && let Some((image, view)) = crate::slotwrite::resolve_existing_uav_view(
                        instance,
                        snap.phys,
                        snap.images,
                        snap.views, snap.held_from,
                        *resource,
                        d,
                    )
                {
                    push_tex_item(snap, &mut sharded, &mut items, out, &mut tex_count, r.addr, idx, cache_fast, r.words, *resource, image, view, false, false, false);
                    continue;
                }
                fallback_count += 1;
                record_uav_fb(snap, (*resource != 0).then_some(*resource), false, false, &mut fb_uav_depth, &mut fb_uav_target, &mut fb_uav_no_view, &mut fb_uav_no_placed, &mut fb_uav_other);
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Stale | frame::views::ResolvedRef::BeyondTable | frame::views::ResolvedRef::BadShape => {
                if !try_push_null(snap, &mut last_heap, &mut sharded, &mut items, out, &mut null_count, &mut null_already_count, fidx, r.addr, r.words, NullKind::GoneBuf) {
                    null_count += 1;
                    items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
                }
            }
            frame::views::ResolvedRef::Placed { unordered: false, rest, .. } if rest[1] == crate::viewdesc::SRV_STRUCTURE => {
                if let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                {
                    let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                    items.push(ChunkItem::StructView {
                        addr: r.addr,
                        fidx: idx,
                        cache_fast,
                        words: r.words,
                        at: crate::viewdesc::structure(desc),
                    });
                    continue;
                }
                fallback_count += 1;
                fb_struct += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { desc: Some(d), .. })
                if d[1] == crate::viewdesc::SRV_STRUCTURE =>
            {
                if let Some((idx, cache_fast)) = slot_idx_for(snap, &mut last_heap, fidx, r.addr)
                    && idx < snap.heap_slots
                {
                    items.push(ChunkItem::StructView {
                        addr: r.addr,
                        fidx: idx,
                        cache_fast,
                        words: r.words,
                        at: crate::viewdesc::structure(d),
                    });
                    continue;
                }
                fallback_count += 1;
                fb_struct += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { desc: Some(d), .. })
                if d[1] == crate::viewdesc::SRV_STRUCTURE =>
            {
                fallback_count += 1;
                fb_struct += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(v @ (frame::views::View::Sampler(_) | frame::views::View::ConsoleSampler(_))) => {
                if snap.fast_aside && snap.sampler_epoch_ok && snap.sampler_size > 0 {
                    let w = match v {
                        frame::views::View::Sampler(w) => *w,
                        frame::views::View::ConsoleSampler(c) => crate::viewdesc::console_sampler(c),
                        _ => unreachable!(),
                    };
                    if let Some(&(_, blob)) = snap.sampler_cache.get(&w)
                        && let Some(h) = snap.sampler_heaps.values().find(|h| h.kind == 1 && r.addr >= h.start && r.addr < h.start + u64::from(h.count) * 16)
                    {
                        let sidx = ((r.addr - h.start) / 16) as u32;
                        if sidx < 2048 {
                            sharded[(sidx as usize) & (crate::descjob::DESC_SHARDS - 1)].push(crate::descjob::Job::Bytes {
                                sel: 1,
                                len: blob.len as u8,
                                off: u64::from(sidx) * snap.sampler_size,
                                data: blob.data,
                            });
                            items.push(ChunkItem::SamplerPresharded { addr: r.addr, words: r.words });
                            continue;
                        }
                    }
                }
                fallback_count += 1;
                fb_sampler += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            _ => {
                fallback_count += 1;
                fb_other += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
        }
    }

    out.items = items;
    out.sharded = sharded;
    out.hits = hits;
    out.buf_count = buf_count;
    out.tex_count = tex_count;
    out.null_count = null_count;
    out.null_already_count = null_already_count;
    out.fallback_count = fallback_count;
    out.fb_uav_depth = fb_uav_depth;
    out.fb_uav_target = fb_uav_target;
    out.fb_uav_no_view = fb_uav_no_view;
    out.fb_uav_no_placed = fb_uav_no_placed;
    out.fb_uav_other = fb_uav_other;
    out.fb_tex_miss = fb_tex_miss;
    out.fb_buf_no_idx = fb_buf_no_idx;
    out.fb_buf_hook = fb_buf_hook;
    out.fb_buf_no_res = fb_buf_no_res;
    out.fb_buf_align = fb_buf_align;
    out.fb_struct = fb_struct;
    out.fb_sampler = fb_sampler;
    out.fb_other = fb_other;
    out.sorted_unique = sorted_unique;
    out.has_deduped = has_deduped;
    out.first_addr = first_addr;
    out.last_addr = last_addr;
}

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

struct SlotPrepPool {
    dispatch_lock: std::sync::Mutex<()>,
    state: std::sync::Mutex<SlotPrepJob>,
    wake: std::sync::Condvar,
    panicked: std::sync::atomic::AtomicBool,
    done_count: std::sync::atomic::AtomicUsize,
    done_lock: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
    spawn_workers: usize,
}

impl SlotPrepPool {
    fn new() -> Arc<Self> {
        let spawn_workers = std::thread::available_parallelism()
            .map_or(MAX_PREP_WORKERS, |n| n.get().saturating_sub(1))
            .clamp(1, MAX_PREP_WORKERS);
        let pool = Arc::new(Self {
            dispatch_lock: std::sync::Mutex::new(()),
            state: std::sync::Mutex::new(SlotPrepJob {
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
            }),
            wake: std::sync::Condvar::new(),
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
                    let mut seen_epoch = 0u64;
                    loop {
                        let job = {
                            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.epoch == seen_epoch {
                                st = p.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            seen_epoch = st.epoch;
                            if worker_idx >= st.n_workers {
                                None
                            } else {
                                Some((
                                    st.is_commit,
                                    st.snap_ptr,
                                    st.slots_ptr,
                                    st.slots_len,
                                    st.ranges[worker_idx],
                                    st.out_ptr,
                                    st.n_workers,
                                    st.commit_ctx_ptr,
                                    st.commit_chunks_ptr,
                                    st.commit_chunks_len,
                                    st.commit_threads,
                                ))
                            }
                        };
                        let Some((
                            is_commit,
                            snap_ptr,
                            slots_ptr,
                            slots_len,
                            (a, b),
                            out_ptr,
                            n_workers,
                            commit_ctx_ptr,
                            commit_chunks_ptr,
                            commit_chunks_len,
                            commit_threads,
                        )) = job
                        else {
                            continue;
                        };
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            if is_commit {
                                let ctx = &*(commit_ctx_ptr as *const FastCommitCtx);
                                let chunks = std::slice::from_raw_parts(commit_chunks_ptr as *const ChunkOut, commit_chunks_len);
                                for s in ((worker_idx + 1)..COMMIT_SHARDS).step_by(commit_threads) {
                                    apply_fast_commit_shard(ctx, chunks, s);
                                }
                            } else {
                                let snap = &*(snap_ptr as *const SlotPrepSnap<'_>);
                                let slots = std::slice::from_raw_parts(slots_ptr as *const SlotRead, slots_len);
                                let out = &mut *(out_ptr as *mut ChunkOut).add(worker_idx + 1);
                                prepare_slots_chunk_into(snap, &slots[a..b], a, out);
                            }
                        }));
                        if res.is_err() {
                            p.panicked.store(true, std::sync::atomic::Ordering::Release);
                        }
                        if p.done_count.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1 == n_workers {
                            let _g = p.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                            p.done_cv.notify_one();
                        }
                    }
                });
        }
        pool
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
    {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.is_commit = false;
        st.snap_ptr = (snap as *const SlotPrepSnap<'_>) as usize;
        st.slots_ptr = slots.as_ptr() as usize;
        st.slots_len = slots.len();
        st.n_workers = n_workers;
        st.ranges.copy_from_slice(&ranges[1..MAX_PREP_THREADS]);
        st.out_ptr = out_ptr;
        st.epoch += 1;
    }
    pool.wake.notify_all();

    let (a0, b0) = ranges[0];
    // SAFETY: `out_ptr` has `chunks.len() >= actual_chunks >= 1` slots and workers only touch indices `1..=n_workers`.
    unsafe { prepare_slots_chunk_into(snap, &slots[a0..b0], a0, &mut *(out_ptr as *mut ChunkOut)) };

    {
        let mut dg = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while pool.done_count.load(std::sync::atomic::Ordering::Acquire) < n_workers {
            dg = pool.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
        }
    }
    assert!(!pool.panicked.load(std::sync::atomic::Ordering::Acquire), "slot prep worker panicked");
    actual_chunks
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
                debug_assert!(ni < ctx.slot_cache_len);
                unsafe { crate::slotcache::Paged::prefetch_fast_raw(ctx.slot_cache_ptr, ni) };
                if fcs[ii + 24].op <= 1 {
                    debug_assert!(ni < ctx.view_addr_len);
                    unsafe { crate::slotcache::Paged::prefetch_fast_raw(ctx.view_addr_ptr, ni) };
                }
            }
            let i = fc.fidx as usize;
            debug_assert!(i < ctx.slot_cache_len);
            debug_assert!(((fc.fidx >> 6) as usize) < ctx.buf_words_len.min(ctx.non_null_words_len));
            unsafe {
                match fc.op {
                    0 => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::write_fast_raw(ctx.view_addr_ptr, i, fc.buf_addr);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    1 => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::write_fast_raw(ctx.view_addr_ptr, i, fc.buf_addr);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    2 | 3 => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        if fc.op == 2 {
                            crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                            crate::slotcache::SlotBits::remove_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                        }
                    }
                    4 => {
                        debug_assert!(i < ctx.view_addr_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                    }
                    5 => {
                        debug_assert!(i < ctx.view_addr_len && i < ctx.shown0_len && i < ctx.slot_img_len && ((fc.fidx >> 6) as usize) < ctx.image_words_len);
                        crate::slotcache::Paged::clear_fast_raw(ctx.view_addr_ptr, i);
                        crate::slotcache::SlotBits::remove_raw_disjoint(ctx.buf_words_ptr, ctx.buf_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.non_null_words_ptr, ctx.non_null_summary_ptr, fc.fidx);
                        crate::slotcache::SlotBits::insert_raw_disjoint(ctx.image_words_ptr, ctx.image_summary_ptr, fc.fidx);
                        *ctx.shown0_ptr.add(i) = fc.buf_addr;
                        *ctx.slot_img_ptr.add(i) = fc.resource;
                    }
                    _ => {}
                }
                if fc.op <= 2 && fc.resource != 0 {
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
    if total < 256 || n_threads <= 1 {
        for s in 0..COMMIT_SHARDS {
            apply_fast_commit_shard(ctx, chunks, s);
        }
        return;
    }
    let n_workers = n_threads - 1;
    let _dispatch = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    pool.panicked.store(false, std::sync::atomic::Ordering::Release);
    pool.done_count.store(0, std::sync::atomic::Ordering::Release);
    {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.is_commit = true;
        st.n_workers = n_workers;
        st.commit_ctx_ptr = (ctx as *const FastCommitCtx) as usize;
        st.commit_chunks_ptr = chunks.as_ptr() as usize;
        st.commit_chunks_len = chunks.len();
        st.commit_threads = n_threads;
        st.epoch += 1;
    }
    pool.wake.notify_all();

    for s in (0..COMMIT_SHARDS).step_by(n_threads) {
        apply_fast_commit_shard(ctx, chunks, s);
    }

    {
        let mut dg = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while pool.done_count.load(std::sync::atomic::Ordering::Acquire) < n_workers {
            dg = pool.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
        }
    }
    assert!(!pool.panicked.load(std::sync::atomic::Ordering::Acquire), "slot commit worker panicked");
}

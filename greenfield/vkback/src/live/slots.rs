//! Live's slot reads (`SlotRead`s an Execute or a list call brings): the slot cache, the resolve and
//! `write_view`. Moved out of live.rs (AGENTS.md
//! rule 4).

use super::*;

const PARALLEL_SLOTS_MIN: usize = 512;
const MAX_PREP_THREADS: usize = 12;
const MAX_PREP_WORKERS: usize = MAX_PREP_THREADS - 1;

/// Canonical sentinel stored in `SlotCache` for any non-view descriptor (`words[0] != VIEW_TAG`).
/// Must be non-zero (`!= [0; 3]`, which `Paged::pages` reserves for unset slots) and distinct from `VIEW_TAG`.
const NON_VIEW_WORDS: [u32; 3] = [1, 0, 0];
const _: () = assert!(frame::views::VIEW_TAG != 1);

#[inline(always)]
pub(super) fn cache_words_for(words: [u32; 3]) -> [u32; 3] {
    if words[0] == frame::views::VIEW_TAG { words } else { NON_VIEW_WORDS }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkItem {
    HitHook { addr: u64, idx: u32 },
    Buf {
        addr: u64,
        fidx: u32,
        words: [u32; 3],
        buf_addr: u64,
        cbv: bool,
        clear_img: bool,
    },
    Tex {
        addr: u64,
        fidx: u32,
        words: [u32; 3],
        resource: u64,
        image: ash::vk::Image,
        view: ash::vk::ImageView,
        srv: bool,
        known_placed: bool,
        clamped: bool,
    },
    Null { addr: u64, fidx: Option<u32>, words: [u32; 3] },
    NullPresharded { addr: u64, fidx: u32, words: [u32; 3] },
    NullAlready { addr: u64, fidx: u32, words: [u32; 3] },
    AddrZero { addr: u64, fidx: Option<u32>, words: [u32; 3], len: u64 },
    Fallback { slot_idx: u32, hits_before: u64 },
}

pub(super) struct ChunkOut {
    pub(super) items: Vec<ChunkItem>,
    pub(super) sharded: [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    pub(super) hits: u64,
    pub(super) buf_count: usize,
    pub(super) tex_count: usize,
    pub(super) null_count: usize,
    pub(super) null_already_count: usize,
    pub(super) fallback_count: usize,
    pub(super) fb_uav_tex: usize,
    pub(super) fb_tex_miss: usize,
    pub(super) fb_buf_fail: usize,
    pub(super) fb_struct: usize,
    pub(super) fb_sampler: usize,
    pub(super) fb_other: usize,
    pub(super) sorted_unique: bool,
    pub(super) first_addr: u64,
    pub(super) last_addr: u64,
}

pub(super) struct SlotPrepSnap<'a> {
    pub(super) slot_cache: crate::slotcache::PagedSnap<'a, [u32; 3]>,
    pub(super) stale_words: &'a HashMap<u64, [u32; 3]>,
    pub(super) table: &'a ViewTable,
    pub(super) view_heaps: &'a [(u64, u64)],
    pub(super) buffers: &'a HashMap<u64, (u64, u64)>,
    pub(super) placed_ids: &'a HashMap<(u64, [u32; 14]), u64>,
    pub(super) targets_at: &'a std::collections::BTreeMap<u64, u64>,
    pub(super) held_from: &'a HashMap<u64, u32>,
    pub(super) images: &'a HashMap<u64, crate::Img>,
    pub(super) views: &'a HashMap<crate::ViewKey, ash::vk::ImageView>,
    pub(super) partial_min_lod: &'a std::collections::HashMap<ash::vk::Image, u32>,
    pub(super) read_hooks: &'a crate::slotcache::SlotBits,
    pub(super) image_slots: &'a crate::slotcache::SlotBits,
    pub(super) non_null_slots: &'a crate::slotcache::SlotBits,
    pub(super) buffer_slots: &'a crate::slotcache::SlotBits,
    pub(super) instance: Option<&'a ash::Instance>,
    pub(super) phys: ash::vk::PhysicalDevice,
    pub(super) heap_slots: u32,
    pub(super) strides_cap: u64,
    pub(super) view_align: u64,
    pub(super) texel_align: u64,
    pub(super) fast_aside: bool,
    pub(super) has_strides: bool,
    pub(super) index_slots: bool,
    pub(super) min_lod_supported: bool,
    pub(super) watch_sh_tex_off: bool,
}

#[inline(always)]
fn slot_index_in(view_heaps: &[(u64, u64)], last_heap: &mut (u64, u64), addr: u64) -> Option<u32> {
    if addr >= last_heap.0 && addr < last_heap.1 {
        return Some(((addr - last_heap.0) >> 5) as u32);
    }
    let &(s, e) = view_heaps.iter().find(|&&(s, e)| addr >= s && addr < e)?;
    *last_heap = (s, e);
    Some(((addr - s) >> 5) as u32)
}

#[inline(always)]
fn pure_fast_idx(snap: &SlotPrepSnap<'_>, fidx: Option<u32>) -> Option<(u32, bool)> {
    let idx = fidx?;
    if idx < snap.heap_slots && u64::from(idx) < snap.strides_cap && !snap.read_hooks.contains(idx) {
        Some((idx, snap.image_slots.contains(idx)))
    } else {
        None
    }
}

#[inline]
fn decode_buf_view(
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
    if at == 0 {
        return Some((0, 0, 0, None, true));
    }
    let align_ok = at % view_align == 0 && (texel.is_none() || at % texel_align == 0);
    if !align_ok {
        return None;
    }
    let len = num.saturating_mul(esize).min(rsize.saturating_sub(off));
    Some((at, len, entry, texel, false))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_buf_job(
    snap: &SlotPrepSnap<'_>,
    sharded: &mut [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS],
    items: &mut Vec<ChunkItem>,
    buf_count: &mut usize,
    idx: u32,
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
            index: idx,
            kind,
            cbv,
            twin,
            addr: buf_addr,
            len,
            texel,
            entry: entry_opt,
        },
    ));
    *buf_count += 1;
    items.push(ChunkItem::Buf { addr, fidx: idx, words, buf_addr, cbv, clear_img });
}

fn prepare_slots_chunk(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], base_idx: usize) -> ChunkOut {
    const SHARD_MASK: usize = crate::descjob::DESC_SHARDS - 1;
    let mut last_heap = (0u64, 0u64);
    let mut hits = 0u64;
    let mut buf_count = 0usize;
    let mut tex_count = 0usize;
    let mut null_count = 0usize;
    let mut null_already_count = 0usize;
    let mut fallback_count = 0usize;
    let mut fb_uav_tex = 0usize;
    let mut fb_tex_miss = 0usize;
    let mut fb_buf_fail = 0usize;
    let mut fb_struct = 0usize;
    let mut fb_sampler = 0usize;
    let mut fb_other = 0usize;
    let mut sorted_unique = true;
    let mut prev_addr = 0u64;
    let n = slots.len();
    let mut items = Vec::with_capacity((n / 2).clamp(16, 8192));
    let mut sharded: [Vec<crate::descjob::Job>; crate::descjob::DESC_SHARDS] = if snap.fast_aside && n >= 64 {
        let cap = (n / 8).clamp(8, 2048);
        std::array::from_fn(|_| Vec::with_capacity(cap))
    } else {
        Default::default()
    };
    let first_addr = slots.first().map_or(0, |r| r.addr);
    let last_addr = slots.last().map_or(0, |r| r.addr);

    for i in 0..n {
        if i + 12 < n {
            snap.slot_cache.prefetch(unsafe { slots.get_unchecked(i + 12).addr });
        }
        let r = unsafe { slots.get_unchecked(i) };
        if r.addr & DEDUPED != 0 {
            sorted_unique = false;
            fallback_count += 1;
            fb_other += 1;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }
        if i > 0 && r.addr <= prev_addr {
            sorted_unique = false;
        }
        prev_addr = r.addr;

        if !snap.stale_words.is_empty() && snap.stale_words.contains_key(&r.addr) {
            fallback_count += 1;
            fb_other += 1;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }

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

        if r.words[0] != frame::views::VIEW_TAG {
            if let Some(idx) = fidx
                && idx < snap.heap_slots
                && u64::from(idx) < snap.strides_cap
                && !snap.image_slots.contains(idx)
                && !snap.read_hooks.contains(idx)
            {
                if !snap.non_null_slots.contains(idx) && !snap.buffer_slots.contains(idx) {
                    null_already_count += 1;
                    items.push(ChunkItem::NullAlready { addr: r.addr, fidx: idx, words: r.words });
                } else if snap.fast_aside && snap.non_null_slots.contains(idx) {
                    let zero_stride = snap.buffer_slots.contains(idx) && snap.has_strides;
                    sharded[(idx as usize) & SHARD_MASK].push(crate::descjob::Job::Null {
                        index: idx,
                        zero_stride,
                    });
                    null_count += 1;
                    items.push(ChunkItem::NullPresharded { addr: r.addr, fidx: idx, words: r.words });
                } else {
                    null_count += 1;
                    items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
                }
            } else {
                null_count += 1;
                items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
            }
            continue;
        }
        if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
            if address == 0 {
                items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: u64::from(size) });
                continue;
            }
            if snap.fast_aside && address % snap.view_align == 0 {
                if let Some((idx, clear_img)) = pure_fast_idx(snap, fidx) {
                    push_buf_job(snap, &mut sharded, &mut items, &mut buf_count, idx, 0, true, false, clear_img, address, u64::from(size), 0, None, r.addr, r.words);
                    continue;
                }
            }
            fallback_count += 1;
            fb_buf_fail += 1;
            items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            continue;
        }

        match snap.table.resolve_ref(r.words) {
            frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && resource[0] == 1 =>
            {
                if address == 0 {
                    items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                    continue;
                }
                if snap.fast_aside {
                    if let Some((idx, clear_img)) = pure_fast_idx(snap, fidx) {
                        let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                        let desc: [u32; 10] = rest[..10].try_into().unwrap();
                        if let Some((at, len, entry, texel, false)) = decode_buf_view(
                            !unordered,
                            &desc,
                            address,
                            rsize,
                            snap.view_align,
                            snap.texel_align,
                        ) {
                            let kind = if unordered { 1 } else { 0 };
                            push_buf_job(snap, &mut sharded, &mut items, &mut buf_count, idx, kind, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                            continue;
                        }
                    }
                }
                fallback_count += 1;
                fb_buf_fail += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Placed { unordered: false, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && address != 0 && snap.watch_sh_tex_off =>
            {
                if let Some(idx) = fidx
                    && idx < snap.heap_slots
                    && !snap.targets_at.contains_key(&address)
                {
                    let mut key_words = *resource;
                    key_words[1] = 0;
                    key_words[13] = 0;
                    if let Some(&pid) = snap.placed_ids.get(&(address, key_words)) {
                        let first = if rest[1] == 4 { rest[4].min(15) } else { 0 };
                        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                        if !snap.held_from.get(&pid).is_some_and(|&h| first < h)
                            && let Some((image, view, clamped)) = crate::slotwrite::resolve_existing_srv_view(
                                snap.images,
                                snap.views,
                                snap.partial_min_lod,
                                snap.min_lod_supported,
                                pid,
                                desc,
                            )
                        {
                            tex_count += 1;
                            items.push(ChunkItem::Tex {
                                addr: r.addr,
                                fidx: idx,
                                words: r.words,
                                resource: pid,
                                image,
                                view,
                                srv: true,
                                known_placed: true,
                                clamped,
                            });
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
                    items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: u64::from(size) });
                    continue;
                }
                if snap.fast_aside && address % snap.view_align == 0 {
                    if let Some((idx, clear_img)) = pure_fast_idx(snap, fidx) {
                        push_buf_job(snap, &mut sharded, &mut items, &mut buf_count, idx, 0, true, false, clear_img, address, u64::from(size), 0, None, r.addr, r.words);
                        continue;
                    }
                }
                fallback_count += 1;
                fb_buf_fail += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                if d[1] == 1 =>
            {
                let mut zero_addr = false;
                if snap.fast_aside {
                    if let (Some((idx, clear_img)), Some(&(base, rsize))) = (pure_fast_idx(snap, fidx), snap.buffers.get(resource)) {
                        match decode_buf_view(true, d, base, rsize, snap.view_align, snap.texel_align) {
                            Some((_, _, _, _, true)) => zero_addr = true,
                            Some((at, len, entry, texel, false)) => {
                                push_buf_job(snap, &mut sharded, &mut items, &mut buf_count, idx, 0, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                                continue;
                            }
                            None => {}
                        }
                    }
                }
                if zero_addr {
                    items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                } else {
                    fallback_count += 1;
                    fb_buf_fail += 1;
                    items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
                }
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                if d[1] != crate::viewdesc::SRV_STRUCTURE && *resource != 0 && snap.watch_sh_tex_off =>
            {
                if let Some(idx) = fidx
                    && idx < snap.heap_slots
                    && let Some((image, view, clamped)) = crate::slotwrite::resolve_existing_srv_view(
                        snap.images,
                        snap.views,
                        snap.partial_min_lod,
                        snap.min_lod_supported,
                        *resource,
                        d,
                    )
                {
                    tex_count += 1;
                    items.push(ChunkItem::Tex {
                        addr: r.addr,
                        fidx: idx,
                        words: r.words,
                        resource: *resource,
                        image,
                        view,
                        srv: true,
                        known_placed: false,
                        clamped,
                    });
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
                if snap.fast_aside {
                    if let (Some((idx, clear_img)), Some(&(base, rsize))) = (pure_fast_idx(snap, fidx), snap.buffers.get(resource)) {
                        match decode_buf_view(false, d, base, rsize, snap.view_align, snap.texel_align) {
                            Some((_, _, _, _, true)) => zero_addr = true,
                            Some((at, len, entry, texel, false)) => {
                                push_buf_job(snap, &mut sharded, &mut items, &mut buf_count, idx, 1, false, true, clear_img, at, len, entry, texel, r.addr, r.words);
                                continue;
                            }
                            None => {}
                        }
                    }
                }
                if zero_addr {
                    items.push(ChunkItem::AddrZero { addr: r.addr, fidx, words: r.words, len: 0 });
                } else {
                    fallback_count += 1;
                    fb_buf_fail += 1;
                    items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
                }
            }
            frame::views::ResolvedRef::Placed { unordered: true, resource, rest, address }
                if rest[1] != crate::viewdesc::SRV_STRUCTURE && resource[0] != 1 =>
            {
                if address != 0
                    && snap.watch_sh_tex_off
                    && let Some(instance) = snap.instance
                    && let Some(idx) = fidx
                    && idx < snap.heap_slots
                    && !snap.targets_at.contains_key(&address)
                {
                    let mut key_words = *resource;
                    key_words[1] = 0;
                    key_words[13] = 0;
                    if let Some(&pid) = snap.placed_ids.get(&(address, key_words)) {
                        let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                        if let Some((image, view)) = crate::slotwrite::resolve_existing_uav_view(
                            instance,
                            snap.phys,
                            snap.images,
                            snap.views,
                            pid,
                            desc,
                        ) {
                            tex_count += 1;
                            items.push(ChunkItem::Tex {
                                addr: r.addr,
                                fidx: idx,
                                words: r.words,
                                resource: pid,
                                image,
                                view,
                                srv: false,
                                known_placed: true,
                                clamped: false,
                            });
                            continue;
                        }
                    }
                }
                fallback_count += 1;
                fb_uav_tex += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                if d[1] != 1 && d[1] != crate::viewdesc::SRV_STRUCTURE =>
            {
                if *resource != 0
                    && snap.watch_sh_tex_off
                    && let Some(instance) = snap.instance
                    && let Some(idx) = fidx
                    && idx < snap.heap_slots
                    && let Some((image, view)) = crate::slotwrite::resolve_existing_uav_view(
                        instance,
                        snap.phys,
                        snap.images,
                        snap.views,
                        *resource,
                        d,
                    )
                {
                    tex_count += 1;
                    items.push(ChunkItem::Tex {
                        addr: r.addr,
                        fidx: idx,
                        words: r.words,
                        resource: *resource,
                        image,
                        view,
                        srv: false,
                        known_placed: false,
                        clamped: false,
                    });
                    continue;
                }
                fallback_count += 1;
                fb_uav_tex += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Stale => {
                null_count += 1;
                items.push(ChunkItem::Null { addr: r.addr, fidx, words: r.words });
            }
            frame::views::ResolvedRef::Placed { rest, .. } if rest[1] == crate::viewdesc::SRV_STRUCTURE => {
                fallback_count += 1;
                fb_struct += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { desc: Some(d), .. })
            | frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { desc: Some(d), .. })
                if d[1] == crate::viewdesc::SRV_STRUCTURE =>
            {
                fallback_count += 1;
                fb_struct += 1;
                items.push(ChunkItem::Fallback { slot_idx: (base_idx + i) as u32, hits_before: hits });
            }
            frame::views::ResolvedRef::Borrowed(frame::views::View::Sampler(_) | frame::views::View::ConsoleSampler(_)) => {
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

    ChunkOut {
        items,
        sharded,
        hits,
        buf_count,
        tex_count,
        null_count,
        null_already_count,
        fallback_count,
        fb_uav_tex,
        fb_tex_miss,
        fb_buf_fail,
        fb_struct,
        fb_sampler,
        fb_other,
        sorted_unique,
        first_addr,
        last_addr,
    }
}

struct SlotPrepJob {
    epoch: u64,
    snap_ptr: usize,
    slots_ptr: usize,
    slots_len: usize,
    n_workers: usize,
    ranges: [(usize, usize); MAX_PREP_WORKERS],
    out_ptr: usize,
}

struct SlotPrepPool {
    dispatch_lock: std::sync::Mutex<()>,
    state: std::sync::Mutex<SlotPrepJob>,
    wake: std::sync::Condvar,
    done_count: std::sync::atomic::AtomicUsize,
    done_lock: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
}

impl SlotPrepPool {
    fn new() -> Arc<Self> {
        let pool = Arc::new(Self {
            dispatch_lock: std::sync::Mutex::new(()),
            state: std::sync::Mutex::new(SlotPrepJob {
                epoch: 0,
                snap_ptr: 0,
                slots_ptr: 0,
                slots_len: 0,
                n_workers: 0,
                ranges: [(0, 0); MAX_PREP_WORKERS],
                out_ptr: 0,
            }),
            wake: std::sync::Condvar::new(),
            done_count: std::sync::atomic::AtomicUsize::new(0),
            done_lock: std::sync::Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
        });
        let spawn_workers = std::thread::available_parallelism()
            .map_or(MAX_PREP_WORKERS, |n| n.get().saturating_sub(1))
            .clamp(1, MAX_PREP_WORKERS);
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
                                Some((st.snap_ptr, st.slots_ptr, st.slots_len, st.ranges[worker_idx], st.out_ptr, st.n_workers))
                            }
                        };
                        let Some((snap_ptr, slots_ptr, slots_len, (a, b), out_ptr, n_workers)) = job else {
                            continue;
                        };
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                            let snap = &*(snap_ptr as *const SlotPrepSnap<'_>);
                            let slots = std::slice::from_raw_parts(slots_ptr as *const SlotRead, slots_len);
                            prepare_slots_chunk(snap, &slots[a..b], a)
                        }));
                        if let Ok(chunk) = res {
                            // SAFETY: `worker_idx < n_workers <= MAX_PREP_WORKERS` and each worker writes only its disjoint slot before signaling completion.
                            unsafe { *(out_ptr as *mut Option<ChunkOut>).add(worker_idx) = Some(chunk) };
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

pub(super) fn prepare_slots_parallel(snap: &SlotPrepSnap<'_>, slots: &[SlotRead], threads: usize) -> Vec<ChunkOut> {
    static POOL: std::sync::OnceLock<Arc<SlotPrepPool>> = std::sync::OnceLock::new();
    let max_threads = std::thread::available_parallelism()
        .map_or(MAX_PREP_THREADS, |n| n.get())
        .clamp(2, MAX_PREP_THREADS);
    let n_chunks = threads.clamp(1, max_threads).min(slots.len().div_ceil(256).max(1));
    if n_chunks <= 1 {
        return vec![prepare_slots_chunk(snap, slots, 0)];
    }
    let chunk_len = slots.len().div_ceil(n_chunks);
    let mut ranges = [(0usize, 0usize); MAX_PREP_THREADS];
    let mut actual_chunks = 0usize;
    let mut start = 0usize;
    while start < slots.len() && actual_chunks < MAX_PREP_THREADS {
        let end = (start + chunk_len).min(slots.len());
        ranges[actual_chunks] = (start, end);
        actual_chunks += 1;
        start = end;
    }
    if actual_chunks <= 1 {
        return vec![prepare_slots_chunk(snap, slots, 0)];
    }
    let n_workers = actual_chunks - 1;
    let pool = POOL.get_or_init(SlotPrepPool::new);
    let _dispatch = pool.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut worker_out: [Option<ChunkOut>; MAX_PREP_WORKERS] = std::array::from_fn(|_| None);
    pool.done_count.store(0, std::sync::atomic::Ordering::Release);
    {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.snap_ptr = (snap as *const SlotPrepSnap<'_>) as usize;
        st.slots_ptr = slots.as_ptr() as usize;
        st.slots_len = slots.len();
        st.n_workers = n_workers;
        st.ranges.copy_from_slice(&ranges[1..MAX_PREP_THREADS]);
        st.out_ptr = worker_out.as_mut_ptr() as usize;
        st.epoch += 1;
    }
    pool.wake.notify_all();

    let (a0, b0) = ranges[0];
    let first = prepare_slots_chunk(snap, &slots[a0..b0], a0);

    {
        let mut dg = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while pool.done_count.load(std::sync::atomic::Ordering::Acquire) < n_workers {
            dg = pool.done_cv.wait(dg).unwrap_or_else(|e| e.into_inner());
        }
    }

    let mut out = Vec::with_capacity(actual_chunks);
    out.push(first);
    for slot in worker_out.iter_mut().take(n_workers) {
        out.push(slot.take().expect("slot prep worker panicked"));
    }
    out
}

fn has_duplicates_or_deduped(slots: &[SlotRead]) -> bool {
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

impl Live {
    /// The slots the backend did not write as their words say leave the cache (`uncache`); those
    /// nulled by a supersede leave it too and their words are remembered (`stale_words`).
    #[inline]
    fn forget_slots(&mut self) {
        if self.be.superseded.is_empty() && self.be.uncache.is_empty() {
            return;
        }
        // (Those first: their words are read from the cache.)
        for a in self.be.superseded.drain(..) {
            let words = self.slot_cache.get(a);
            if words[0] == frame::views::VIEW_TAG {
                self.stale_words.insert(a, words);
                self.slot_cache.remove(a);
            }
        }
        for a in self.be.uncache.drain(..) {
            self.slot_cache.remove(a);
        }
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
        if slots.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        // Latency trace: the split of a slot read pass that made images (`imgbatch`, image-create).
        let before = (crate::lat::on() && self.be.index_slots).then(|| (self.be.prof_snap(), crate::lat::thread_usage()));
        self.slot_reads_inner(slots, seq);
        if let Some((snap, use0)) = before {
            let wall = t0.elapsed();
            crate::lat::split_line("imgbatch", "be:  of which placed image creation (write_view)", 20, slots.len(), &snap, &self.be.prof_snap(), wall, use0);
        }
        // (Two labels: the slots an Execute brings, picked by index, are most of the writes.)
        self.be.pf(if self.be.index_slots { "live: slot_reads at Execute (index slots)" } else { "live: slot_reads in lists (resolve, cache, write_view)" }, t0);
    }

    fn slot_reads_inner(&mut self, slots: &[SlotRead], seq: u64) {
        self.ev_counts[4] += slots.len() as u64;
        if self.trace.is_none() && self.be.direct {
            self.slot_cache.set_fast_ranges(&self.be.view_heaps);
            if slots.len() >= PARALLEL_SLOTS_MIN
                && self.be.live
                && self.be.watch.is_none()
                && self.be.slot_dbg.is_empty()
            {
                let avail = std::thread::available_parallelism().map_or(MAX_PREP_THREADS, |n| n.get()).clamp(2, MAX_PREP_THREADS);
                let threads = (slots.len() / 512).clamp(2, avail);
                let fast_aside = self.be.can_fast_aside_buf();
                self.be.stride_zeros_owed();
                let tp = crate::tick::Tick::now();
                let watch_sh_tex_off = crate::slotwrite::watch_sh_tex_off(self.be.watch.is_some());
                let mut chunks = {
                    let snap = SlotPrepSnap {
                        slot_cache: self.slot_cache.snap(),
                        stale_words: &self.stale_words,
                        table: &self.table,
                        view_heaps: &self.be.view_heaps,
                        buffers: &self.be.buffers,
                        placed_ids: &self.be.placed_ids,
                        targets_at: &self.be.targets_at,
                        held_from: &self.be.held_from,
                        images: &self.be.images,
                        views: &self.be.views,
                        partial_min_lod: &self.be.life.partial_min_lod,
                        read_hooks: &self.be.read_hooks,
                        image_slots: &self.be.image_slots,
                        non_null_slots: &self.be.non_null_slots,
                        buffer_slots: &self.be.buffer_slots,
                        instance: Some(&self.be.d.instance),
                        phys: self.be.d.phys,
                        heap_slots: self.be.cfg.heap_slots,
                        strides_cap: self.be.non_null_slots.bit_cap(),
                        view_align: self.be.view_align(),
                        texel_align: self.be.texel_align(),
                        fast_aside,
                        has_strides: self.be.strides.is_some(),
                        index_slots: self.be.index_slots,
                        min_lod_supported: self.be.d.min_lod,
                        watch_sh_tex_off,
                    };
                    prepare_slots_parallel(&snap, slots, threads)
                };
                self.be.pf("slots: parallel prep", tp);
                let mut all_sorted_unique = chunks.iter().all(|c| c.sorted_unique);
                if all_sorted_unique {
                    for w in chunks.windows(2) {
                        if w[0].last_addr >= w[1].first_addr {
                            all_sorted_unique = false;
                            break;
                        }
                    }
                }
                if all_sorted_unique || !has_duplicates_or_deduped(slots) {
                    let tc = crate::tick::Tick::now();
                    self.commit_prepared_chunks(slots, &mut chunks, seq);
                    self.be.pf("slots: parallel commit", tc);
                    return;
                }
                self.be.pf_count("slots: serial (had dups/deduped, count only)");
            }
            let ts = crate::tick::Tick::now();
            let batch = slots.len() >= 256 && self.be.live;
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

    fn commit_prepared_chunks(&mut self, slots: &[SlotRead], chunks: &mut [ChunkOut], seq: u64) {
        self.be.begin_aside_batch();
        let fast_aside = self.be.can_fast_aside_buf();
        let total_bufs: usize = chunks.iter().map(|c| c.buf_count).sum();
        let total_tex: usize = chunks.iter().map(|c| c.tex_count).sum();
        let total_null: usize = chunks.iter().map(|c| c.null_count).sum();
        let total_null_already: usize = chunks.iter().map(|c| c.null_already_count).sum();
        let total_fb: usize = chunks.iter().map(|c| c.fallback_count).sum();
        let total_fb_uav_tex: usize = chunks.iter().map(|c| c.fb_uav_tex).sum();
        let total_fb_tex_miss: usize = chunks.iter().map(|c| c.fb_tex_miss).sum();
        let total_fb_buf_fail: usize = chunks.iter().map(|c| c.fb_buf_fail).sum();
        let total_fb_struct: usize = chunks.iter().map(|c| c.fb_struct).sum();
        let total_fb_sampler: usize = chunks.iter().map(|c| c.fb_sampler).sum();
        let total_fb_other: usize = chunks.iter().map(|c| c.fb_other).sum();
        self.be.pf_count_n("slots: items Buf (count only)", total_bufs as u64);
        self.be.pf_count_n("slots: items Tex (count only)", total_tex as u64);
        self.be.pf_count_n("slots: items Null (count only)", total_null as u64);
        self.be.pf_count_n("slots: items NullAlready (count only)", total_null_already as u64);
        self.be.pf_count_n("slots: items Fallback (count only)", total_fb as u64);
        self.be.pf_count_n("slots: fb_uav_tex (count only)", total_fb_uav_tex as u64);
        self.be.pf_count_n("slots: fb_tex_miss (count only)", total_fb_tex_miss as u64);
        self.be.pf_count_n("slots: fb_buf_fail (count only)", total_fb_buf_fail as u64);
        self.be.pf_count_n("slots: fb_struct (count only)", total_fb_struct as u64);
        self.be.pf_count_n("slots: fb_sampler (count only)", total_fb_sampler as u64);
        self.be.pf_count_n("slots: fb_other (count only)", total_fb_other as u64);
        let base_rep0 = self.be.base_replaced;
        let mut hits = 0u64;
        let mut batched_bufs = 0u64;
        let mut batched_null_already = 0u64;
        let mut bailed_at: Option<usize> = None;

        'outer: for chunk in chunks.iter_mut() {
            let mut job_counts = [0usize; crate::descjob::DESC_SHARDS];
            let items = &chunk.items;
            let m = items.len();
            for (ii, item) in items.iter().enumerate() {
                if ii + 8 < m {
                    let na = match items[ii + 8] {
                        ChunkItem::Buf { addr, .. }
                        | ChunkItem::Tex { addr, .. }
                        | ChunkItem::Null { addr, .. }
                        | ChunkItem::NullPresharded { addr, .. }
                        | ChunkItem::NullAlready { addr, .. }
                        | ChunkItem::AddrZero { addr, .. }
                        | ChunkItem::HitHook { addr, .. } => addr,
                        ChunkItem::Fallback { slot_idx, .. } => slots[slot_idx as usize].addr,
                    };
                    self.slot_cache.prefetch(na);
                    self.be.view_addr.prefetch(na);
                }
                match *item {
                    ChunkItem::HitHook { addr, idx } => {
                        self.be.slot_read_at_index(addr, idx);
                    }
                    ChunkItem::Buf { addr, fidx, words, buf_addr, cbv, clear_img } => {
                        job_counts[(fidx as usize) & (crate::descjob::DESC_SHARDS - 1)] += 1;
                        if clear_img && self.be.image_slots.remove(fidx) {
                            self.be.slot_set(fidx, None);
                            self.be.show_image(fidx, None);
                        }
                        if self.be.stride_owed.is_some() {
                            self.be.stride_zeros_owed();
                        }
                        self.be.view_addr.insert_at(addr, Some(fidx), buf_addr);
                        if cbv {
                            self.be.buffer_slots.remove(fidx);
                        } else {
                            self.be.buffer_slots.insert(fidx);
                        }
                        self.be.non_null_slots.insert(fidx);
                        batched_bufs += 1;
                        if !self.be.slot_retry.is_empty() {
                            if let Some(tries) = self.be.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                            }
                        }
                        self.slot_cache.insert_at(addr, Some(fidx), words);
                    }
                    ChunkItem::Tex { addr, fidx, words, resource, image, view, srv, known_placed, clamped } => {
                        if !known_placed {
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
                            if known_placed && !self.be.texw.paced_set.is_empty() {
                                self.be.texw.paced_set.remove(&addr);
                            }
                            if cache {
                                self.slot_cache.insert_at(addr, Some(fidx), words);
                            } else {
                                self.forget_slots();
                            }
                        } else {
                            self.slot_read_one(&SlotRead { addr, words }, seq);
                        }
                    }
                    ChunkItem::NullPresharded { addr, fidx, words } => {
                        job_counts[(fidx as usize) & (crate::descjob::DESC_SHARDS - 1)] += 1;
                        if self.be.stride_owed.is_some() {
                            self.be.stride_zeros_owed();
                        }
                        if self.be.hot_counts.record_not_a_view() {
                            self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                        }
                        if !self.be.slot_retry.is_empty() {
                            if let Some(tries) = self.be.slot_retry.done(addr) {
                                self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                            }
                        }
                        self.be.buffer_slots.remove(fidx);
                        self.be.non_null_slots.remove(fidx);
                        batched_null_already += 1;
                        self.slot_cache.insert_at(addr, Some(fidx), NON_VIEW_WORDS);
                    }
                    ChunkItem::Null { addr, fidx, words } => {
                        if fast_aside
                            && let Some(idx) = fidx
                            && idx < self.be.cfg.heap_slots
                            && u64::from(idx) < crate::SLOT_STRIDES_COUNT
                            && !self.be.image_slots.contains(idx)
                            && !self.be.read_hooks.contains(idx)
                        {
                            if self.be.stride_owed.is_some() {
                                self.be.stride_zeros_owed();
                            }
                            if self.be.hot_counts.record_not_a_view() {
                                self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                            }
                            if !self.be.slot_retry.is_empty() {
                                if let Some(tries) = self.be.slot_retry.done(addr) {
                                    self.be.note("slot written at a retry (what it lacked is there now)", || format!("{addr:#x} after {tries} tries"));
                                }
                            }
                            let had_buf = self.be.buffer_slots.remove(idx);
                            if self.be.non_null_slots.remove(idx) {
                                self.be.aside.get_mut().push_null_sharded(idx, had_buf && self.be.strides.is_some());
                            } else if had_buf {
                                if let Some(st) = self.be.strides.as_ref().map(|b| b.buf) {
                                    self.be.queue_write(st, u64::from(idx) * 4, &0u32.to_le_bytes());
                                    self.be.queue_write(st, crate::VIEW_ADDRESSES + u64::from(idx) * 8, &0u64.to_le_bytes());
                                }
                            }
                            batched_null_already += 1;
                            self.slot_cache.insert_at(addr, Some(idx), NON_VIEW_WORDS);
                        } else if self.be.write_not_a_view_slot(addr, fidx, words) {
                            self.slot_cache.insert_at(addr, fidx, NON_VIEW_WORDS);
                        }
                    }
                    ChunkItem::NullAlready { addr, fidx, words } => {
                        if !self.be.slot_retry.is_empty() {
                            let _ = self.be.slot_retry.done(addr);
                        }
                        if self.be.stride_owed.is_none() {
                            if self.be.hot_counts.record_not_a_view() {
                                self.be.note("slot is not a view", || format!("{addr:#x} {words:x?}"));
                            }
                            batched_null_already += 1;
                            self.slot_cache.insert_at(addr, Some(fidx), NON_VIEW_WORDS);
                        } else if self.be.write_not_a_view_slot(addr, Some(fidx), words) {
                            self.slot_cache.insert_at(addr, Some(fidx), NON_VIEW_WORDS);
                        }
                    }
                    ChunkItem::AddrZero { addr, fidx, words, len } => {
                        if self.be.write_addr_zero_slot(addr, fidx, len) {
                            self.slot_cache.insert_at(addr, fidx, words);
                        }
                    }
                    ChunkItem::Fallback { slot_idx, hits_before } => {
                        self.slot_read_one(&slots[slot_idx as usize], seq);
                        if !self.stale_words.is_empty() || self.be.base_replaced != base_rep0 {
                            hits += hits_before;
                            for (s, cnt) in job_counts.iter().enumerate() {
                                chunk.sharded[s].truncate(*cnt);
                            }
                            self.be.aside.get_mut().extend_sharded(std::mem::take(&mut chunk.sharded));
                            bailed_at = Some(slot_idx as usize + 1);
                            break 'outer;
                        }
                    }
                }
            }
            self.be.aside.get_mut().extend_sharded(std::mem::take(&mut chunk.sharded));
            hits += chunk.hits;
        }
        self.be.slot_writes.0 += batched_bufs;
        self.be.hot_counts.add_write_view(batched_bufs + batched_null_already);
        self.be.flush_aside_batch();
        self.ev_counts[6] += hits;
        if let Some(next) = bailed_at {
            if next < slots.len() {
                self.slot_reads_fast_serial(&slots[next..], seq);
            }
        }
    }

    fn slot_reads_fast_serial(&mut self, slots: &[SlotRead], seq: u64) {
        {
            let index_slots = self.be.index_slots;
            let view_align = self.be.view_align();
            let mut stale_empty = self.stale_words.is_empty();
            let mut fast_aside = self.be.can_fast_aside_buf();
            let n = slots.len();
            let mut hits = 0u64;
            for i in 0..n {
                if i + 12 < n {
                    let next_addr = unsafe { slots.get_unchecked(i + 12).addr };
                    self.slot_cache.prefetch(next_addr);
                    if index_slots {
                        self.be.view_addr.prefetch(next_addr);
                    }
                }
                let r = unsafe { slots.get_unchecked(i) };
                if r.addr & DEDUPED == 0 {
                    let cw = cache_words_for(r.words);
                    let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cw);
                    if hit {
                        hits += 1;
                        match fidx {
                            Some(idx) => {
                                if self.be.read_hooks.contains(idx) {
                                    self.be.slot_read_at_index(r.addr, idx);
                                }
                            }
                            None => self.be.slot_read_at(r.addr),
                        }
                        continue;
                    }
                    if stale_empty {
                        if r.words[0] != frame::views::VIEW_TAG {
                            if self.be.write_not_a_view_slot(r.addr, fidx, r.words) {
                                self.slot_cache.insert_at(r.addr, fidx, NON_VIEW_WORDS);
                                continue;
                            }
                        } else if let Some((address, size)) = frame::views::decode_constant_words(r.words) {
                            if address == 0 {
                                if self.be.write_addr_zero_slot(r.addr, fidx, u64::from(size)) {
                                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                                    continue;
                                }
                            } else if fast_aside && address % view_align == 0 {
                                if let Some(idx) = fidx {
                                    if self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                            }
                            if self.be.write_constant_slot(r.addr, fidx, address, size) {
                                self.slot_cache.insert_at(r.addr, fidx, r.words);
                                continue;
                            }
                        } else {
                            enum MissAct {
                                Const(u64, u32),
                                PlacedBuf(bool, u64, u64, [u32; 10]),
                                PlacedTex(bool, [u32; 14], [u32; 14], u64),
                                ResBuf(bool, u64, [u32; 10]),
                                ResTex(bool, u64, [u32; 10]),
                                Stale,
                                Slow,
                            }
                            let act = match self.table.resolve_ref(r.words) {
                                frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                                    if rest[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if resource[0] == 1 {
                                        let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                                        let desc: [u32; 10] = rest[..10].try_into().unwrap();
                                        MissAct::PlacedBuf(unordered, address, rsize, desc)
                                    } else {
                                        MissAct::PlacedTex(unordered, *resource, *rest, address)
                                    }
                                }
                                frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                                    MissAct::Const(address, size)
                                }
                                frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                                    if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if d[1] == 1 { MissAct::ResBuf(true, *resource, *d) } else { MissAct::ResTex(true, *resource, *d) }
                                }
                                frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                                    if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                                {
                                    if d[1] == 1 { MissAct::ResBuf(false, *resource, *d) } else { MissAct::ResTex(false, *resource, *d) }
                                }
                                frame::views::ResolvedRef::Stale => MissAct::Stale,
                                _ => MissAct::Slow,
                            };
                            match act {
                                MissAct::PlacedBuf(unordered, address, rsize, desc) => {
                                    if fast_aside && address != 0 && address % view_align == 0 {
                                        if let Some(idx) = fidx {
                                            let (first, num, stride, raw0) = crate::viewdesc::buffer(!unordered, &desc);
                                            let raw = raw0 || desc[0] == 39;
                                            if first == 0 && (raw || (stride != 0 && desc[0] == 0)) {
                                                let (esize, entry) = if raw { (4u64, 1u32) } else { (u64::from(stride), stride) };
                                                let len = (num * esize).min(rsize);
                                                let kind = if unordered { 1 } else { 0 };
                                                if self.be.write_aligned_buf_aside(r.addr, idx, kind, false, true, address, len, entry) {
                                                    self.slot_cache.insert_at(r.addr, fidx, r.words);
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    if self.be.write_placed_buffer_slot(r.addr, fidx, unordered, address, rsize, &desc) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::PlacedTex(unordered, resource, rest, address) => {
                                    if let Some(cache) = self.be.write_placed_texture_slot(r.addr, fidx, unordered, &resource, &rest, address) {
                                        if cache {
                                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        } else {
                                            self.forget_slots();
                                            stale_empty = self.stale_words.is_empty();
                                        }
                                        continue;
                                    }
                                }
                                MissAct::Const(address, size) => {
                                    if fast_aside && address != 0 && address % view_align == 0 {
                                        if let Some(idx) = fidx {
                                            if self.be.write_aligned_buf_aside(r.addr, idx, 0, true, false, address, u64::from(size), 0) {
                                                self.slot_cache.insert_at(r.addr, fidx, r.words);
                                                continue;
                                            }
                                        }
                                    }
                                    if self.be.write_constant_slot(r.addr, fidx, address, size) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::ResBuf(srv, resource, desc) => {
                                    if self.be.write_resource_buffer_slot(r.addr, fidx, srv, resource, &desc) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::ResTex(srv, resource, desc) => {
                                    if let Some(cache) = self.be.write_existing_texture_slot(r.addr, fidx, srv, resource, &desc, false) {
                                        if cache {
                                            self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        } else {
                                            self.forget_slots();
                                            stale_empty = self.stale_words.is_empty();
                                        }
                                        continue;
                                    }
                                }
                                MissAct::Stale => {
                                    if self.be.write_not_a_view_slot(r.addr, fidx, r.words) {
                                        self.slot_cache.insert_at(r.addr, fidx, r.words);
                                        continue;
                                    }
                                }
                                MissAct::Slow => {}
                            }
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
    }

    #[inline]
    pub(super) fn slot_read_one(&mut self, r: &SlotRead, seq: u64) {
        // A read the PE side left out (`BOXON_VKBACK_DEDUPE=check`, address bit 63): not
        // processed (as with the dedupe on), only checked: it must neither change the slot
        // nor touch a depth twin.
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
        // The words this slot last resolved to a view with: nothing to resolve or write again,
        // only the read to note (precise sync's epoch read set).
        if self.trace.is_none() {
            let (hit, fidx) = self.slot_cache.fast_holds(r.addr, cache_words_for(r.words));
            fast_idx = fidx;
            if hit {
                self.ev_counts[6] += 1;
                match fidx {
                    Some(idx) => {
                        if !self.be.direct || self.be.read_hooks.contains(idx) {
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
    fn slot_read_miss(&mut self, r: &SlotRead, fast_idx: Option<u32>, seq: u64) {
        // A slot nulled because its placed texture was superseded, read with the words it had
        // then: left null at the index slots, written again when a list reads it (a draw's
        // table), as boxon-gpu-vk makes such a record's texture only at its first use
        // (`VulkanBackend::supersede_placed`). Other words: an ordinary write.
        if !self.stale_words.is_empty() {
            if self.be.index_slots && self.stale_words.get(&r.addr) == Some(&r.words) {
                self.be.retry_dropped(r.addr, "slot of a superseded placed texture read with its old words at the index slots (null until a list reads it)");
                return;
            }
            // Counted: how often the reference's "a draw's read makes it again" happens here.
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
                enum TableFast {
                    Const(u64, u32),
                    ResBuf(bool, u64, [u32; 10]),
                    ResTex(bool, u64, [u32; 10]),
                    Stale,
                    None,
                }
                let tfast = match self.table.resolve_ref(r.words) {
                    frame::views::ResolvedRef::Placed { unordered, resource, rest, address }
                        if rest[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if resource[0] == 1 {
                            let rsize = u64::from(resource[4]) | u64::from(resource[5]) << 32;
                            let desc: &[u32; 10] = rest[..10].try_into().unwrap();
                            if self.be.write_placed_buffer_slot(r.addr, fast_idx, unordered, address, rsize, desc) {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                                return;
                            }
                        } else if let Some(cache) = self.be.write_placed_texture_slot(r.addr, fast_idx, unordered, resource, rest, address) {
                            if cache {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            } else {
                                self.forget_slots();
                            }
                            return;
                        }
                        TableFast::None
                    }
                    frame::views::ResolvedRef::Borrowed(&frame::views::View::Constant { address, size }) => {
                        TableFast::Const(address, size)
                    }
                    frame::views::ResolvedRef::Borrowed(frame::views::View::Shader { resource, desc: Some(d) })
                        if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if d[1] == 1 {
                            TableFast::ResBuf(true, *resource, *d)
                        } else {
                            TableFast::ResTex(true, *resource, *d)
                        }
                    }
                    frame::views::ResolvedRef::Borrowed(frame::views::View::Unordered { resource, desc: Some(d), .. })
                        if d[1] != crate::viewdesc::SRV_STRUCTURE =>
                    {
                        if d[1] == 1 {
                            TableFast::ResBuf(false, *resource, *d)
                        } else {
                            TableFast::ResTex(false, *resource, *d)
                        }
                    }
                    frame::views::ResolvedRef::Stale => TableFast::Stale,
                    _ => TableFast::None,
                };
                match tfast {
                    TableFast::Const(address, size) if self.be.write_constant_slot(r.addr, fast_idx, address, size) => {
                        self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                        return;
                    }
                    TableFast::ResBuf(srv, resource, desc) => {
                        if resource != 0 {
                            self.obj(resource, seq);
                        }
                        if self.be.write_resource_buffer_slot(r.addr, fast_idx, srv, resource, &desc) {
                            self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            return;
                        }
                    }
                    TableFast::ResTex(srv, resource, desc) => {
                        if resource != 0 {
                            self.obj(resource, seq);
                        }
                        if let Some(cache) = self.be.write_existing_texture_slot(r.addr, fast_idx, srv, resource, &desc, false) {
                            if cache {
                                self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                            } else {
                                self.forget_slots();
                            }
                            return;
                        }
                    }
                    TableFast::Stale if self.be.write_not_a_view_slot(r.addr, fast_idx, r.words) => {
                        self.slot_cache.insert_at(r.addr, fast_idx, r.words);
                        return;
                    }
                    _ => {}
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
        // Permanent negative results (`NotAView`, `Stale`) cannot become a valid view without
        // the slot's words changing in title memory; caching them avoids re-resolving thousands
        // of non-view slots every frame. `BeyondTable` and `BadShape` stay uncached because
        // later table/shape events in the stream can make the same words resolve.
        if should_cache_resolved(&sv.resolved) {
            self.slot_cache.insert_at(r.addr, fast_idx, cache_words_for(r.words));
        } else {
            (self.ev_counts[7], self.ev_counts[8]) = (self.ev_counts[7] + 1, self.ev_counts[8] + u64::from(self.be.index_slots));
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
    }
}

fn should_cache_resolved(resolved: &Resolved) -> bool {
    matches!(resolved, Resolved::View(_) | Resolved::NotAView(_) | Resolved::Stale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::views::{VIEW_TAG, View};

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

        let view_heaps = vec![(heap_start, heap_end)];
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
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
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
        let view_heaps = vec![(heap_start, heap_end)];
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
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
        };

        let size = 64u32;
        let payload = u64::from(size) << 47;
        let zero_cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];
        let addr = heap_start + 32;
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr, words: zero_cbv_words }], 0);
        assert_eq!(
            out.items,
            vec![ChunkItem::AddrZero {
                addr,
                fidx: Some(1),
                words: zero_cbv_words,
                len: u64::from(size),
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
        let view_heaps = vec![(heap_start, heap_end)];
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
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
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
                ChunkItem::NullAlready { addr: addr_clean, fidx: 1, words: bad_words },
                ChunkItem::NullPresharded { addr: addr_dirty, fidx: 2, words: bad_words },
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
        };
        let mut images = HashMap::default();
        images.insert(res_id, img);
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
        let view_heaps = vec![(heap_start, heap_end)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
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
        let view_heaps = vec![(heap_start, heap_end)];

        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
        };

        // Slot 1 holds image_slots bit: overwriting with inline CBV emits Buf { clear_img: true }.
        let payload = (0x6000_0000u64 & ((1 << 47) - 1)) | (128u64 << 47);
        let cbv_words = [VIEW_TAG, payload as u32, ((payload >> 32) as u32) | (1 << 30)];
        let res_buf_words = [VIEW_TAG, 0, 1];
        let p_payload = (0x7000_0000u64 & ((1 << 40) - 1)) | (0u64 << 40);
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
        let view_heaps = vec![(heap_start, heap_end)];
        let snap = SlotPrepSnap {
            slot_cache: cache.snap(),
            stale_words: &stale_words,
            table: &table,
            view_heaps: &view_heaps,
            buffers: &buffers,
            placed_ids: &placed_ids,
            targets_at: &targets_at,
            held_from: &held_from,
            images: &images,
            views: &views,
            partial_min_lod: &partial_min_lod,
            read_hooks: &read_hooks,
            image_slots: &image_slots,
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
            watch_sh_tex_off: true,
        };
        let bad = [0x3f80_0000, 0, 0];
        let out = prepare_slots_chunk(&snap, &[SlotRead { addr: heap_start + 5 * 32, words: bad }], 0);
        assert_eq!(out.items, vec![ChunkItem::NullPresharded { addr: heap_start + 5 * 32, fidx: 5, words: bad }]);
        assert!(matches!(
            out.sharded[5 & (crate::descjob::DESC_SHARDS - 1)].as_slice(),
            [crate::descjob::Job::Null { index: 5, zero_stride: true }]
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
}

//! 64 KiB sub-range VRAM-to-GTT demotion & sparse VRAM chunk compaction planner (`#194`).
//!
//! # Ownership & Threading
//! `VulkanBackend::step_vram_demotion` runs one bounded planner step on the `vkback-live` thread
//! at every `Present`; the umem candidate scan, interval merges and selection run on a short-lived
//! `vkback-demote` helper thread over owned snapshots (`#232`). The plan inspects `umem::Memory::vram_chunk_candidates()`, builds a 64 KiB-aligned keep-set of ranges
//! actively fetched as raw device-local buffers (`DirectBufferPins`, `view_addr`, `buffers`),
//! subtracts that keep-set from coarse non-pool `umem::Mapping`s to demote clean placed textures
//! and dead placed render-target unified-memory backings (`targets_at` / `gpu_written`) to
//! `Kind::GttWriteCombined` while preserving `untouched_buf` (`USER_MEMORY_BASE` flat-VA global
//! pointer heaps) in VRAM, and pairs demotion with `<= 4 MiB` sub-sliced VRAM-to-VRAM chunk
//! compaction (`DEMOTE_VRAM_COMPACT_FLAG`, strict `(used DESC, id ASC)` ordering) of sparse
//! non-linear-pinned chunks so emptied `64 MiB` VRAM BOs return to RADV via `vkFreeMemory` (`O7`).
//!
//! # Invariants
//! - `// INVARIANT (#194):` Only demote 64 KiB sub-ranges belonging to known placed texture copies
//!   (`clean_tex`) or placed render-target unified-memory backings (`targets_at` / `gpu_written`),
//!   subtracting `DirectBufferPins` (including `texback` UAVs and in-place `Linear` images),
//!   `view_addr`, and `buffers`. Never demote `untouched_buf` (`USER_MEMORY_BASE` flat-VA global
//!   pointer heaps fetched directly by GPU compute/geometry shaders), and never compact dedicated
//!   or `pin_linear_image` chunks (`O5`, `O7`, `O11`).

use crate::fx::HashMap;
use crate::pins::DirectBufferPins;
use crate::{Img, VulkanBackend};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

/// High-bit tag on `(start, len)` demotion queue entries instructing `OP_UMEM_MIGRATE` to compact
/// surviving VRAM slices into denser existing VRAM chunks rather than demoting to GTT (`#194`).
pub const DEMOTE_VRAM_COMPACT_FLAG: u64 = 1u64 << 63;

const SPARSE_PAGE: u64 = 64 << 10;
const MAX_BATCH_RANGES: usize = 32;
const MAX_BATCH_BYTES: u64 = 128 << 20;
const COMPACT_SLICE_MAX: u64 = 4 << 20;

static DEMOTE_REQUESTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());
static DEMOTED_RANGES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Drains up to `max` pending demotion `(start, len)` ranges requested by `VulkanBackend::step_vram_demotion`.
pub fn take_demote_requests(max: usize) -> Vec<(u64, u64)> {
    let mut q = DEMOTE_REQUESTS.lock().unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(max);
    q.drain(..n).collect()
}

/// Records a range successfully migrated by `OP_UMEM_MIGRATE` so `vkback-live` can refresh
/// `TexWatch::set_dev` backing addresses on the next batch/present.
pub fn record_demoted(start: u64, len: u64) {
    if len != 0 {
        DEMOTED_RANGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((start, len));
    }
}

/// Drains all newly migrated `(start, len)` ranges for `TexWatch` refresh.
pub fn take_demoted() -> Vec<(u64, u64)> {
    let mut v = DEMOTED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *v)
}

#[inline]
fn merge_intervals(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|&(_, len)| len != 0);
    ranges.sort_unstable_by_key(|&(s, _)| s);
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, l) in ranges {
        let e = s.saturating_add(l);
        if let Some(last) = out.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        out.push((s, e));
    }
    out
}

/// 64 KiB-page occupancy bitmap over the title window (`2^(TITLE_ADDRESS_BITS - 16)` bits,
/// 256 KiB) that turns hundreds of thousands of `(addr, len)` marks into merged, 64 KiB-aligned
/// `(start, end)` runs in one linear pass instead of a sort (`#232`). Marks reaching past the
/// title window keep their exact bytes and are merged in at the end.
///
/// The runs equal `merge_intervals` of the marks rounded outward to 64 KiB, so every consumer
/// that aligns outward (`align_interval_64k`, the demotion `keep` list) sees the same pages.
struct PageMarks {
    words: Vec<u64>,
    outside: Vec<(u64, u64)>,
}

impl PageMarks {
    const PAGE_SHIFT: u32 = 16;

    fn new() -> Self {
        let pages = 1usize << (umem::TITLE_ADDRESS_BITS - Self::PAGE_SHIFT);
        Self { words: vec![0; pages / 64], outside: Vec::new() }
    }

    #[inline]
    fn mark(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        if end > (1u64 << umem::TITLE_ADDRESS_BITS) {
            self.outside.push((addr, len));
            return;
        }
        for p in (addr >> Self::PAGE_SHIFT)..=((end - 1) >> Self::PAGE_SHIFT) {
            self.words[(p >> 6) as usize] |= 1 << (p & 63);
        }
    }

    /// Sorted, merged `(start, end)` intervals (see the type).
    fn into_merged(self) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        let mut open: Option<u64> = None;
        for (wi, &w) in self.words.iter().enumerate() {
            if w == 0 {
                if let Some(s) = open.take() {
                    runs.push((s, ((wi as u64) * 64) << Self::PAGE_SHIFT));
                }
                continue;
            }
            if w == u64::MAX {
                open.get_or_insert(((wi as u64) * 64) << Self::PAGE_SHIFT);
                continue;
            }
            for b in 0..64u64 {
                let page = wi as u64 * 64 + b;
                if w >> b & 1 != 0 {
                    open.get_or_insert(page << Self::PAGE_SHIFT);
                } else if let Some(s) = open.take() {
                    runs.push((s, page << Self::PAGE_SHIFT));
                }
            }
        }
        if let Some(s) = open {
            runs.push((s, (self.words.len() as u64 * 64) << Self::PAGE_SHIFT));
        }
        if self.outside.is_empty() {
            return runs;
        }
        let mut all: Vec<(u64, u64)> = runs.into_iter().map(|(s, e)| (s, e - s)).collect();
        all.extend(self.outside);
        merge_intervals(all)
    }
}

/// Whether `[start, start + len)` overlaps any `(start, end)` interval of `sorted_merged`
/// (output of [`merge_intervals`]): `O(log n)`.
#[inline]
fn intervals_overlap(sorted_merged: &[(u64, u64)], start: u64, len: u64) -> bool {
    if len == 0 || sorted_merged.is_empty() {
        return false;
    }
    let end = start.saturating_add(len);
    let idx = sorted_merged.partition_point(|&(_, e)| e <= start);
    idx < sorted_merged.len() && sorted_merged[idx].0 < end
}

#[inline]
fn align_interval_64k(start: u64, len: u64) -> Option<(u64, u64)> {
    if len == 0 {
        return None;
    }
    let s = start & !(SPARSE_PAGE - 1);
    let e = (start.saturating_add(len).saturating_add(SPARSE_PAGE - 1)) & !(SPARSE_PAGE - 1);
    (e > s).then_some((s, e - s))
}

/// Intersects `[s0, e0)` with sorted merged `allow` intervals, then subtracts sorted merged `keep`
/// intervals, pushing 64 KiB-aligned `(sub_start, sub_len)` spans into `out` (`#194`).
fn intersect_allow_subtract_keep(
    s0: u64,
    e0: u64,
    allow: &[(u64, u64)],
    keep: &[(u64, u64)],
    out: &mut Vec<(u64, u64)>,
) -> u64 {
    if e0 <= s0 || allow.is_empty() {
        return 0;
    }
    let mut total = 0u64;
    let mut idx = allow.partition_point(|&(_, ae)| ae <= s0);
    while idx < allow.len() && allow[idx].0 < e0 {
        let a = s0.max(allow[idx].0).next_multiple_of(SPARSE_PAGE);
        let b = e0.min(allow[idx].1) & !(SPARSE_PAGE - 1);
        if b > a {
            total += subtract_keep_intervals(a, b, keep, out);
        }
        idx += 1;
    }
    total
}

/// Subtracts sorted merged `[ks, ke)` intervals (`keep`) from `[s0, e0)`, pushing maximal disjoint
/// `(sub_start, sub_len)` ranges into `out` and returning total unpinned bytes (`#194`).
fn subtract_keep_intervals(
    s0: u64,
    e0: u64,
    keep: &[(u64, u64)],
    out: &mut Vec<(u64, u64)>,
) -> u64 {
    if e0 <= s0 {
        return 0;
    }
    let mut cur = s0;
    let mut total = 0u64;
    let mut idx = keep.partition_point(|&(_, ke)| ke <= s0);
    while idx < keep.len() && keep[idx].0 < e0 {
        let (ks, ke) = keep[idx];
        if ks > cur {
            let l = ks - cur;
            out.push((cur, l));
            total += l;
        }
        cur = cur.max(ke);
        if cur >= e0 {
            return total;
        }
        idx += 1;
    }
    if cur < e0 {
        let l = e0 - cur;
        out.push((cur, l));
        total += l;
    }
    total
}

/// Computes bytes of `[s0, e0)` overlapping sorted merged `[is, ie)` intervals.
fn overlap_bytes(sorted_merged: &[(u64, u64)], s0: u64, e0: u64) -> u64 {
    if e0 <= s0 || sorted_merged.is_empty() {
        return 0;
    }
    let mut sum = 0u64;
    let mut idx = sorted_merged.partition_point(|&(_, ie)| ie <= s0);
    while idx < sorted_merged.len() && sorted_merged[idx].0 < e0 {
        let (is, ie) = sorted_merged[idx];
        let a = s0.max(is);
        let b = e0.min(ie);
        if b > a {
            sum += b - a;
        }
        idx += 1;
    }
    sum
}

/// Returns `true` when `[start, start + len)` has zero overlap with `DirectBufferPins`, `view_addr`,
/// or `d3d_buf` (note: clean `targets_at`, placed `(flags & 7) != 0` targets rendered in `Arena`,
/// and cold `untouched_buf` sub-ranges are eligible to demote to `GttWriteCombined`, `#194`).
#[cfg(test)]
pub(crate) fn range_eligible_for_demote(
    start: u64,
    len: u64,
    pins: &DirectBufferPins,
    view_addr_merged: &[(u64, u64)],
    d3d_buf_merged: &[(u64, u64)],
) -> bool {
    if len == 0 || start >= (1u64 << umem::TITLE_ADDRESS_BITS) {
        return false;
    }
    !pins.is_range_pinned(start, len)
        && !intervals_overlap(view_addr_merged, start, len)
        && !intervals_overlap(d3d_buf_merged, start, len)
}

/// Pushes unmerged `(start, len)` title ranges for placed targets (`targets_at` and placed
/// `(desc.flags & 7) != 0` images rendered exclusively in `Arena`, `#194`) into `raw`.
pub(crate) fn collect_placed_target_raw(
    images: &HashMap<u64, Img>,
    targets_at: &BTreeMap<u64, u64>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
    raw: &mut Vec<(u64, u64)>,
) {
    for (&addr, &id) in targets_at {
        if addr != 0 {
            let sz = images
                .get(&id)
                .map_or(SPARSE_PAGE, |img| crate::img_bytes(img).max(SPARSE_PAGE));
            raw.push((addr, sz));
        }
    }
    for (&id, img) in images {
        if (img.desc.flags & 7) == 0 {
            continue;
        }
        if let Some(&(addr, _)) = placed_keys.get(&id) {
            if addr != 0 {
                let sz = crate::img_bytes(img).max(SPARSE_PAGE);
                raw.push((addr, sz));
            }
        } else if let Some((key, _)) = tex_keys.get(&id)
            && let frame::texture::TexKey::Placed { address, .. } = *key
            && address != 0
        {
            let sz = crate::img_bytes(img).max(SPARSE_PAGE);
            raw.push((address, sz));
        }
    }
}

/// Which half of [`collect_clean_tex_raw`]'s sources one planner step walks (`#232`: the four
/// sources hold ~135k entries in the world, ~7-9 ms together; split over two presents).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CleanPart {
    /// `placed_at` and `texw`.
    PlacedAtAndWatched,
    /// `placed_keys` and `tex_keys`.
    Keys,
}

/// Pushes unmerged `(start, len)` title ranges for clean sampled placed textures
/// (`(desc.flags & 7) == 0`, whether resident in `images` or evicted to `lazy`, tracked in
/// `placed_at` / `texw` / `placed_keys` / `tex_keys`) from the sources `part` names into `raw`.
/// Both parts together, merged, are the clean-texture allow list.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_clean_tex_raw(
    images: &HashMap<u64, Img>,
    lazy: &HashMap<u64, (frame::d3d::ResourceDesc, frame::texture::TexKey)>,
    placed_at: &BTreeMap<(u64, u64), u64>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
    texw: &crate::texwatch::TexWatch,
    part: CleanPart,
    raw: &mut Vec<(u64, u64)>,
) {
    let is_clean = |id: u64| {
        images.get(&id).is_some_and(|img| (img.desc.flags & 7) == 0)
            || lazy.get(&id).is_some_and(|(d, _)| (d.flags & 7) == 0)
    };
    match part {
        CleanPart::PlacedAtAndWatched => {
            for (&(addr, id), &end) in placed_at {
                if addr != 0 && end > addr && is_clean(id) {
                    raw.push((addr, end - addr));
                }
            }
            for id in texw.ids() {
                if let Some((s, l)) = texw.title_of(id)
                    && is_clean(id)
                {
                    raw.push((s, l));
                }
            }
        }
        CleanPart::Keys => {
            for (&id, &(addr, _)) in placed_keys {
                if addr != 0 && let Some(img) = images.get(&id) && (img.desc.flags & 7) == 0 {
                    let sz = crate::img_bytes(img).max(64 << 10);
                    raw.push((addr, sz));
                }
            }
            for (&id, (key, _)) in tex_keys {
                if let frame::texture::TexKey::Placed { address, .. } = *key
                    && address != 0
                    && let Some(img) = images.get(&id)
                    && (img.desc.flags & 7) == 0
                {
                    let sz = crate::img_bytes(img).max(64 << 10);
                    raw.push((address, sz));
                }
            }
        }
    }
}

/// Removes queued `(start, len | flags)` requests overlapping any `linear` `(start, len)` hard pin
/// (`DEMOTE_VRAM_COMPACT_FLAG` is not part of the length); returns how many were removed.
fn drop_linear_pinned(queued: &mut Vec<(u64, u64)>, linear: Vec<(u64, u64)>) -> usize {
    let linear = merge_intervals(linear);
    let before = queued.len();
    queued.retain(|&(s, l)| !intervals_overlap(&linear, s, l & !DEMOTE_VRAM_COMPACT_FLAG));
    before - queued.len()
}

/// Owned copy of the [`DirectBufferPins`] state the selection reads, so it can run on the
/// planner's helper thread (`#232`): range pins and linear-in-place hard pins as `(start, len)`.
#[derive(Clone, Default, Debug)]
pub(crate) struct PinSnapshot {
    pub pinned: Vec<(u64, u64)>,
    pub linear: Vec<(u64, u64)>,
}

impl PinSnapshot {
    pub(crate) fn of(pins: &DirectBufferPins) -> Self {
        Self { pinned: pins.pinned_intervals(), linear: pins.linear_image_ranges().collect() }
    }
}

pub(crate) struct DemoteScan {
    pub tex_overlap_bytes: u64,
    pub direct_pin_bytes: u64,
    pub view_addr_bytes: u64,
    pub d3d_buf_bytes: u64,
    pub target_bytes: u64,
    pub gpu_written_bytes: u64,
    pub untouched_buf_bytes: u64,
    pub elig_chunks: usize,
    pub elig_bytes: u64,
    pub compact_elig_chunks: usize,
    pub chosen: usize,
    pub compact_chosen: usize,
    pub queued: Vec<(u64, u64)>,
}

/// Plans 64 KiB-aligned sub-range demotions (`Vram -> GttWriteCombined`) across coarse mixed
/// mappings — including clean duplicated placed textures, dead placed `targets_at` backings, and
/// cold `untouched_buf` spans — and pairs them with sparse VRAM chunk compaction (`#194`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_eligible_chunks(
    cands: &[umem::VramChunkInfo],
    pins: &PinSnapshot,
    target_keys: &[u64],
    gpu_written_merged: &[(u64, u64)],
    clean_tex_merged: &[(u64, u64)],
    view_addr_merged: &[(u64, u64)],
    d3d_buf_merged: &[(u64, u64)],
    max_ranges: usize,
    max_batch_bytes: u64,
) -> DemoteScan {
    let mut scan = DemoteScan {
        tex_overlap_bytes: 0,
        direct_pin_bytes: 0,
        view_addr_bytes: 0,
        d3d_buf_bytes: 0,
        target_bytes: 0,
        gpu_written_bytes: 0,
        untouched_buf_bytes: 0,
        elig_chunks: 0,
        elig_bytes: 0,
        compact_elig_chunks: 0,
        chosen: 0,
        compact_chosen: 0,
        queued: Vec::new(),
    };

    let pin_merged = merge_intervals(pins.pinned.clone());
    let mut keep_raw = Vec::with_capacity(pin_merged.len() + view_addr_merged.len() + d3d_buf_merged.len());
    for &(s, e) in &pin_merged {
        if let Some(al) = align_interval_64k(s, e.saturating_sub(s)) {
            keep_raw.push(al);
        }
    }
    for &(s, e) in view_addr_merged {
        if let Some(al) = align_interval_64k(s, e.saturating_sub(s)) {
            keep_raw.push(al);
        }
    }
    for &(s, e) in d3d_buf_merged {
        if let Some(al) = align_interval_64k(s, e.saturating_sub(s)) {
            keep_raw.push(al);
        }
    }
    let keep_merged = merge_intervals(keep_raw);
    let target_merged = merge_intervals(
        target_keys
            .iter()
            .map(|&a| (a & !(SPARSE_PAGE - 1), SPARSE_PAGE))
            .chain(gpu_written_merged.iter().map(|&(s, e)| (s, e.saturating_sub(s))))
            .collect(),
    );
    let mut allow_raw = Vec::with_capacity(clean_tex_merged.len() + target_merged.len());
    for &(s, e) in clean_tex_merged.iter().chain(target_merged.iter()) {
        let s_al = s.next_multiple_of(SPARSE_PAGE);
        let e_al = e & !(SPARSE_PAGE - 1);
        if e_al > s_al {
            allow_raw.push((s_al, e_al - s_al));
        }
    }
    let allow_merged = merge_intervals(allow_raw);

    // INVARIANT (#232): merged once, binary-searched per mapping (see `DirectBufferPins::linear_image_ranges`).
    let linear_merged = merge_intervals(pins.linear.clone());
    let total_non_pool_free: u64 = cands
        .iter()
        .filter(|c| !c.is_pool)
        .map(|c| c.size.saturating_sub(c.used))
        .sum();

    let _ = total_non_pool_free;

    // (fully_empties, kept_bytes, demote_bytes, sub_ranges)
    type DemoteCand = (bool, u64, u64, Vec<(u64, u64)>);
    let mut demote_cands: Vec<DemoteCand> = Vec::new();
    // (chunk_id, used_bytes, sub_sliced_mappings)
    type CompactCand = (u32, u64, Vec<(u64, u64)>);
    let mut compact_cands: Vec<CompactCand> = Vec::new();

    for c in cands {
        if c.mappings.is_empty() {
            continue;
        }
        let mut chunk_subs: Vec<(u64, u64)> = Vec::new();
        let mut chunk_demote_bytes = 0u64;
        let mut has_host_range = false;
        let mut has_linear_pin = false;

        for &(ms, len, _) in &c.mappings {
            let s = ms as u64;
            let e = s.saturating_add(len);
            if len == 0 || s >= (1u64 << umem::TITLE_ADDRESS_BITS) {
                has_host_range = true;
                continue;
            }
            if intervals_overlap(&linear_merged, s, len) {
                has_linear_pin = true;
            }
            let tex_ov = overlap_bytes(clean_tex_merged, s, e);
            let pin_ov = overlap_bytes(&pin_merged, s, e);
            let view_ov = overlap_bytes(view_addr_merged, s, e);
            let buf_ov = overlap_bytes(d3d_buf_merged, s, e);
            let tgt_ov = overlap_bytes(&target_merged, s, e);
            let gw_ov = overlap_bytes(gpu_written_merged, s, e);
            scan.tex_overlap_bytes += tex_ov;
            scan.direct_pin_bytes += pin_ov;
            scan.view_addr_bytes += view_ov;
            scan.d3d_buf_bytes += buf_ov;
            scan.target_bytes += tgt_ov;
            scan.gpu_written_bytes += gw_ov;
            let classified = tex_ov.saturating_add(pin_ov).saturating_add(view_ov).saturating_add(buf_ov).saturating_add(tgt_ov);
            if len > classified {
                scan.untouched_buf_bytes += len - classified;
            }

            let s_al = s.next_multiple_of(SPARSE_PAGE);
            let e_al = e & !(SPARSE_PAGE - 1);
            if e_al <= s_al {
                continue;
            }
            let before_n = chunk_subs.len();
            let got = intersect_allow_subtract_keep(s_al, e_al, &allow_merged, &keep_merged, &mut chunk_subs);
            if c.is_pool && got != len {
                // Pool chunks must migrate wholly at chunk granularity.
                chunk_subs.truncate(before_n);
                chunk_demote_bytes = 0;
                has_host_range = true;
                break;
            }
            chunk_demote_bytes += got;
        }

        if c.is_pool && has_host_range {
            continue;
        }
        if chunk_demote_bytes > 0 && !chunk_subs.is_empty() {
            scan.elig_chunks += 1;
            scan.elig_bytes += chunk_demote_bytes;
            let kept = c.used.saturating_sub(chunk_demote_bytes);
            demote_cands.push((kept == 0 && !has_host_range, kept, chunk_demote_bytes, chunk_subs));
        } else if !c.is_pool
            && !has_host_range
            && !has_linear_pin
            && c.used > 0
            && c.size <= (64 << 20)
            && c.used <= (c.size * 7) / 8
        {
            // INVARIANT (#194): Slice surviving non-pool VRAM mappings into `<= 4 MiB` 64 KiB-aligned
            // spans (`compact_vram_range` splits straddling non-pool mappings via `Lookup::replace_split`)
            // and require strictly denser destination chunks `(o.used > c.used) || (o.used == c.used && o.chunk < c.chunk)`
            // so fragmented holes across 64 MiB VRAM chunks pack monotonically to >87% without cycles.
            let mut slices: Vec<(u64, u64)> = Vec::new();
            let mut all_aligned = true;
            for &(ms, l, _) in &c.mappings {
                if l == 0 || l % SPARSE_PAGE != 0 {
                    all_aligned = false;
                    break;
                }
                let mut cur = ms as u64;
                let end = cur + l;
                while cur < end {
                    let step = (end - cur).min(COMPACT_SLICE_MAX);
                    slices.push((cur, step));
                    cur += step;
                }
            }
            if all_aligned && !slices.is_empty() {
                let min_slice = slices.iter().map(|x| x.1).min().unwrap_or(SPARSE_PAGE);
                let max_slice = slices.iter().map(|x| x.1).max().unwrap_or(0);
                let mut denser_free = 0u64;
                let mut max_denser_hole = 0u64;
                for o in cands {
                    if !o.is_pool
                        && o.size <= (64 << 20)
                        && o.chunk != c.chunk
                        && (o.used > c.used || (o.used == c.used && o.chunk < c.chunk))
                        && o.largest_free >= min_slice
                    {
                        denser_free += o.size.saturating_sub(o.used);
                        max_denser_hole = max_denser_hole.max(o.largest_free);
                    }
                }
                if denser_free >= c.used.saturating_add(4 << 20) && max_denser_hole >= max_slice {
                    scan.compact_elig_chunks += 1;
                    compact_cands.push((c.chunk, c.used, slices));
                }
            }
        }
    }

    // Prioritize chunks that empty completely to 0 bytes first, then chunks with smallest kept bytes / largest demotion.
    demote_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
    });
    let mut batch_bytes = 0u64;
    let range_cap = max_ranges.clamp(1, MAX_BATCH_RANGES);
    let byte_cap = max_batch_bytes.max(SPARSE_PAGE);
    for (_, _, _, subs) in demote_cands {
        if scan.queued.len() >= range_cap || batch_bytes >= byte_cap {
            break;
        }
        let mut took_any = false;
        for (s, l) in subs {
            if scan.queued.len() >= range_cap || (batch_bytes > 0 && batch_bytes + l > byte_cap) {
                break;
            }
            scan.queued.push((s, l));
            batch_bytes += l;
            took_any = true;
        }
        if took_any {
            scan.chosen += 1;
        }
    }

    // Pair with sparse VRAM chunk compaction (`DEMOTE_VRAM_COMPACT_FLAG`) so partially-emptied 64 MiB BOs drain to 0%.
    compact_cands.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    for (_, _, maps) in compact_cands {
        if scan.queued.len() >= range_cap || batch_bytes >= byte_cap {
            break;
        }
        let mut took_any = false;
        for (s, l) in maps {
            if scan.queued.len() >= range_cap || (batch_bytes > 0 && batch_bytes + l > byte_cap) {
                break;
            }
            scan.queued.push((s, l | DEMOTE_VRAM_COMPACT_FLAG));
            batch_bytes += l;
            took_any = true;
        }
        if took_any {
            scan.compact_chosen += 1;
            if scan.compact_chosen >= 6 {
                break;
            }
        }
    }
    scan
}

static DEMOTE_COOLDOWN: Mutex<DemoteCooldown> = Mutex::new(DemoteCooldown {
    last_present: 0,
    next_present: 0,
    last_refused: 0,
});

#[derive(Clone, Copy, Default)]
struct DemoteCooldown {
    last_present: u64,
    next_present: u64,
    last_refused: u64,
}

impl DemoteCooldown {
    fn should_scan(&mut self, present_no: u64, refused: u64) -> bool {
        if present_no < 300 {
            return false;
        }
        if present_no < self.last_present || refused > self.last_refused || present_no >= self.next_present {
            self.last_refused = refused;
            return true;
        }
        false
    }

    fn record_result(&mut self, present_no: u64, refused: u64, active_work: usize) {
        self.last_present = present_no;
        self.last_refused = refused;
        self.next_present = if active_work == 0 {
            present_no.saturating_add(600)
        } else {
            present_no.saturating_add(6)
        };
    }
}

static COMPACT_ATTEMPTED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Raw (unmerged) inputs gathered on the renderer over the planner's collect steps (`#232`).
#[derive(Default)]
struct PlanRaw {
    gpu_written: Vec<(u64, u64)>,
    clean_tex: Vec<(u64, u64)>,
    d3d_buf: Vec<(u64, u64)>,
    /// Already merged `(start, end)` 64 KiB-page runs (`PageMarks::into_merged`).
    view_addr: Vec<(u64, u64)>,
}

/// What the `vkback-demote` helper thread hands back.
struct PlanOut {
    scan: DemoteScan,
    total_chunks: usize,
    total_mb: u64,
    held_mb: u64,
}

/// The incremental demotion planner's state (`VulkanBackend::step_vram_demotion`, `#232`).
enum PlanPhase {
    Idle,
    /// Collecting inputs on the renderer, one source group per present (`step` 0..=3).
    Collect { step: u8, refused: u64, raw: PlanRaw },
    /// The helper thread scans umem, merges and selects.
    Select { refused: u64, job: std::thread::JoinHandle<Option<PlanOut>> },
}

static PLANNER: Mutex<PlanPhase> = Mutex::new(PlanPhase::Idle);

impl VulkanBackend {
    /// One bounded step of the VRAM demotion planner (`#194`, `#232`), called at every present.
    ///
    /// `tick` is the 60-present telemetry window: only then may an idle planner start a scan
    /// (same gating and cooldown as before: world populated, VRAM above 60 % of its budget, no
    /// requests still queued). A scan then advances one phase per present so no single present
    /// pays for it:
    /// 1. placed-target and D3D12-buffer ranges (raw),
    /// 2. clean-texture ranges from `placed_at` / `texw` (raw),
    /// 3. clean-texture ranges from `placed_keys` / `tex_keys` (raw),
    /// 4. live `view_addr` pages (`PageMarks`), then the helper thread `vkback-demote` takes the
    ///    owned inputs plus `Arc<umem::Memory>` and runs `vram_chunk_candidates`, every merge and
    ///    [`select_eligible_chunks`],
    /// 5. once it is done: the queue is re-checked against the *current* linear-in-place hard
    ///    pins, deduplicated against declined compactions, queued, and logged (`vram demote:`).
    ///
    /// INVARIANT (#232): no part of the scan runs synchronously in one present any more (it cost
    /// 39-75 ms of `present()` every 60 frames). INVARIANT (#194): ranges overlapping a linear
    /// hard pin are never queued, even when the pin appeared while the helper thread ran.
    pub(crate) fn step_vram_demotion(&mut self, tick: bool, log: &mut dyn FnMut(&str)) {
        let mut planner = PLANNER.lock().unwrap_or_else(|e| e.into_inner());
        let phase = std::mem::replace(&mut *planner, PlanPhase::Idle);
        *planner = match phase {
            PlanPhase::Idle if tick => match self.demote_scan_due() {
                Some(refused) => PlanPhase::Collect { step: 0, refused, raw: PlanRaw::default() },
                None => PlanPhase::Idle,
            },
            PlanPhase::Idle => PlanPhase::Idle,
            PlanPhase::Collect { step, refused, mut raw } => {
                if self.tm.is_none() {
                    return;
                }
                match step {
                    0 => {
                        collect_placed_target_raw(&self.res.images, &self.res.targets_at, &self.res.placed_keys, &self.res.tex_keys, &mut raw.gpu_written);
                        raw.d3d_buf.extend(self.res.buffers.values().copied().filter(|&(base, size)| base != 0 && size != 0));
                    }
                    1 | 2 => collect_clean_tex_raw(
                        &self.res.images,
                        &self.res.lazy,
                        &self.res.placed_at,
                        &self.res.placed_keys,
                        &self.res.tex_keys,
                        &self.res.texw,
                        if step == 1 { CleanPart::PlacedAtAndWatched } else { CleanPart::Keys },
                        &mut raw.clean_tex,
                    ),
                    _ => {
                        // INVARIANT (#232): live view addresses (~600k slots in the world) are marked
                        // into a page bitmap, not pushed and sorted (`PageMarks`).
                        let mut marks = PageMarks::new();
                        self.desc.view_addr.for_each_non_default(|addr| marks.mark(addr, 64 << 10));
                        raw.view_addr = marks.into_merged();
                    }
                }
                if step < 3 {
                    PlanPhase::Collect { step: step + 1, refused, raw }
                } else {
                    self.spawn_demote_select(refused, raw, log)
                }
            }
            PlanPhase::Select { refused, job } if job.is_finished() => {
                match job.join() {
                    Ok(Some(out)) => self.finish_demote_scan(refused, out, log),
                    Ok(None) => {}
                    Err(_) => log("vram demote: the planner thread panicked; scan dropped"),
                }
                PlanPhase::Idle
            }
            busy @ PlanPhase::Select { .. } => busy,
        };
    }

    /// Whether VRAM->GTT demotion scans are enabled for this device (`#362`).
    ///
    /// INVARIANT (#362): on UMA / integrated APUs (`is_uma == true`), `Kind::Vram` and `Kind::Gtt`
    /// share physical DRAM, so VRAM->GTT migration copies burn bandwidth and pause/freeze the
    /// renderer for zero bus-crossing or capacity benefit; idle-image eviction (`let_go_idle`)
    /// still enforces the unified memory budget.
    pub(crate) fn demote_allowed_for_device(is_uma: bool) -> bool {
        !is_uma
    }

    /// Whether VRAM->GTT demotion pressure is met (`#503` Phase 2).
    ///
    /// INVARIANT (#503): Triggers when EITHER `Kind::Vram` exceeds 60% of its budget (legacy
    /// threshold) OR the physical device-local heap (`physical_line_budget()`) reaches 75% or
    /// `vram_high_pressure`, so split-heap / non-ReBAR GPUs still demote under physical pressure
    /// without adding scans on low-utilization 16 GiB runs.
    pub(crate) fn demote_pressure_due(
        vram_usage: u64,
        vram_budget: u64,
        phys_usage: u64,
        phys_budget: u64,
    ) -> bool {
        let vram_high = vram_budget == 0
            || vram_usage.saturating_mul(100) >= vram_budget.saturating_mul(60);
        let phys_high = phys_budget > 0
            && (phys_usage.saturating_mul(100) >= phys_budget.saturating_mul(75)
                || crate::residency::vram_high_pressure(phys_usage, phys_budget));
        vram_high || phys_high
    }

    /// Whether a scan should start now; `Some(refusals so far)` when it should (the gating and
    /// cooldown of the former synchronous scan, unchanged).
    fn demote_scan_due(&mut self) -> Option<u64> {
        if self.present_no < 300 || self.res.images.len() < 4000 {
            return None;
        }
        if !DEMOTE_REQUESTS.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return None;
        }
        let tm = self.tm.as_ref()?;
        if !Self::demote_allowed_for_device(tm.m.is_uma()) {
            return None;
        }
        let budget = tm.m.budget(umem::Kind::Vram);
        let phys = tm.m.physical_line_budget();
        if !Self::demote_pressure_due(
            budget.heap_usage,
            budget.heap_budget,
            phys.heap_usage,
            phys.heap_budget,
        ) {
            return None;
        }
        let refused = self.res.let_go.1;
        let mut cd = DEMOTE_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
        cd.should_scan(self.present_no, refused).then_some(refused)
    }

    /// Hands the collected inputs to the `vkback-demote` helper thread (umem scan, merges,
    /// selection); falls back to idle (next window retries) if the thread cannot start.
    fn spawn_demote_select(&mut self, refused: u64, raw: PlanRaw, log: &mut dyn FnMut(&str)) -> PlanPhase {
        let Some(tm) = self.tm.as_ref() else { return PlanPhase::Idle };
        let m = tm.m.clone();
        let pins = PinSnapshot::of(&self.res.pins);
        let target_keys: Vec<u64> = self.res.targets_at.keys().copied().collect();
        let spawned = std::thread::Builder::new().name("vkback-demote".into()).spawn(move || {
            let cands = m.vram_chunk_candidates();
            if cands.is_empty() {
                return None;
            }
            let held = m.budget(umem::Kind::Vram).held;
            let gpu_written = merge_intervals(raw.gpu_written);
            let clean_tex = merge_intervals(raw.clean_tex);
            let d3d_buf = merge_intervals(raw.d3d_buf);
            let scan = select_eligible_chunks(
                &cands,
                &pins,
                &target_keys,
                &gpu_written,
                &clean_tex,
                &raw.view_addr,
                &d3d_buf,
                MAX_BATCH_RANGES,
                MAX_BATCH_BYTES,
            );
            Some(PlanOut {
                scan,
                total_chunks: cands.len(),
                total_mb: cands.iter().map(|c| c.size).sum::<u64>() >> 20,
                held_mb: held >> 20,
            })
        });
        match spawned {
            Ok(job) => PlanPhase::Select { refused, job },
            Err(e) => {
                log(&format!("vram demote: planner thread not started ({e}); retried next window"));
                PlanPhase::Idle
            }
        }
    }

    /// Queues a finished scan's ranges (see [`Self::step_vram_demotion`], step 5) and logs it.
    fn finish_demote_scan(&mut self, refused: u64, out: PlanOut, log: &mut dyn FnMut(&str)) {
        let PlanOut { mut scan, total_chunks, total_mb, held_mb } = out;
        // INVARIANT (#194): a linear-in-place image binds a chunk's raw memory; re-check against
        // the pins as they are now, not as they were when the helper thread was handed them.
        let dropped_linear = drop_linear_pinned(&mut scan.queued, self.res.pins.linear_image_ranges().collect());
        // Prevent repeating a compaction request on the exact same mapping if `compact_vram_range`
        // declined it (e.g. aliased host window or alignment boundary).
        {
            let mut tried = COMPACT_ATTEMPTED.lock().unwrap_or_else(|e| e.into_inner());
            if scan.elig_chunks > 0 || tried.len() > 128 {
                tried.clear();
            }
            scan.queued.retain(|&(s, l)| {
                if (l & DEMOTE_VRAM_COMPACT_FLAG) == 0 {
                    return true;
                }
                if tried.contains(&(s, l)) {
                    false
                } else {
                    tried.push((s, l));
                    true
                }
            });
        }
        {
            let mut cd = DEMOTE_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
            cd.record_result(self.present_no, refused, scan.queued.len());
        }
        let mut added_bytes = 0u64;
        if !scan.queued.is_empty() {
            let mut q = DEMOTE_REQUESTS.lock().unwrap_or_else(|e| e.into_inner());
            for &(s, l) in &scan.queued {
                if !q.contains(&(s, l)) {
                    q.push_back((s, l));
                    added_bytes += l & !DEMOTE_VRAM_COMPACT_FLAG;
                }
            }
        }
        crate::lat::ev("demoteq", added_bytes, scan.queued.len() as u64);
        log(&format!(
            "vram demote: chunks total={total_chunks} ({total_mb} MB, umem_held={held_mb} MB) tex_overlap={} MB direct_pin={} MB view_addr={} MB d3d_buf={} MB target={} MB gpu_written={} MB untouched_buf={} MB eligible={} ({} MB) compact_elig={} queued={} (compact={}, {} MB) dropped_linear={dropped_linear}",
            scan.tex_overlap_bytes >> 20,
            scan.direct_pin_bytes >> 20,
            scan.view_addr_bytes >> 20,
            scan.d3d_buf_bytes >> 20,
            scan.target_bytes >> 20,
            scan.gpu_written_bytes >> 20,
            scan.untouched_buf_bytes >> 20,
            scan.elig_chunks,
            scan.elig_bytes >> 20,
            scan.compact_elig_chunks,
            scan.chosen + scan.compact_chosen,
            scan.compact_chosen,
            added_bytes >> 20,
        ));
    }

    /// Updates `TexWatch::set_dev` backing slices for watched textures whose title range overlaps
    /// any newly demoted `(start, len)` span (`#194`).
    pub(crate) fn refresh_demoted_texwatch(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() || self.res.texw.is_empty() {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let ids = self.res.texw.ids_in_title_ranges(ranges);
        let mut updated = 0usize;
        for id in ids {
            let Some((t_start, t_len)) = self.res.texw.title_of(id) else { continue };
            let dev = backing_ranges_for(tm, t_start, t_len);
            if !dev.is_empty() {
                self.res.texw.set_dev(id, dev);
                updated += 1;
            }
        }
        let _ = updated;
    }
}

fn backing_ranges_for(tm: &crate::tmem::TitleMemory, start: u64, len: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = 0u64;
    while at < len {
        if let Some((b, rem)) = tm.m.backing_of((start + at) as usize) {
            let n = rem.min(len - at);
            out.push((b, n));
            at += n;
        } else {
            at = ((start + at) / crate::texwatch::PAGE + 1) * crate::texwatch::PAGE - start;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    /// Deterministic xorshift for the differential tests below (no RNG dependency).
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The legacy path: exact `(addr, len)` marks merged, then each run rounded outward to 64 KiB.
    fn outward_pages(marks: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let aligned: Vec<(u64, u64)> = merge_intervals(marks.to_vec())
            .into_iter()
            .filter_map(|(s, e)| align_interval_64k(s, e - s))
            .collect();
        merge_intervals(aligned)
    }

    #[test]
    fn queue_drops_requests_over_linear_pins_made_after_the_snapshot_232() {
        // Compact-flagged and plain requests; a linear pin covers the second and touches the last.
        let mut queued = vec![
            (0x1000_0000, 0x1_0000),
            (0x2000_0000, 0x4_0000 | DEMOTE_VRAM_COMPACT_FLAG),
            (0x3000_0000, 0x2_0000),
            (0x4000_0000, 0x1_0000),
        ];
        let dropped = drop_linear_pinned(&mut queued, vec![(0x2001_0000, 0x1000), (0x4000_ffff, 1), (0x5000_0000, 0)]);
        assert_eq!(dropped, 2);
        assert_eq!(queued, vec![(0x1000_0000, 0x1_0000), (0x3000_0000, 0x2_0000)]);
    }

    #[test]
    fn page_marks_match_outward_aligned_sorted_merge_232() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..64 {
            let mut marks = Vec::new();
            let mut pm = PageMarks::new();
            for _ in 0..(round * 37 + 1) {
                let r = xorshift(&mut st);
                // Clustered addresses (shared pages, page-crossing views) plus some past the title window.
                let addr = if r.is_multiple_of(17) {
                    (1u64 << umem::TITLE_ADDRESS_BITS) - 0x8000 + (r >> 40) % 0x40000
                } else {
                    0x1_0000_0000 + (r >> 20) % (64 << 20)
                };
                let len = [64u64 << 10, 16, 0x1_0001, 0][(r >> 8) as usize % 4];
                marks.push((addr, len));
                pm.mark(addr, len);
            }
            let got: Vec<(u64, u64)> = pm.into_merged().into_iter().map(|(s, e)| (s, e - s)).collect();
            assert_eq!(outward_pages(&got), outward_pages(&marks), "round {round}");
        }
    }

    #[test]
    fn page_marks_run_spanning_word_boundaries_and_full_words_232() {
        let mut pm = PageMarks::new();
        // Pages 60..=200: crosses the 64-bit word boundaries and fills word 1 and 2 entirely.
        pm.mark(60 << 16, (141u64) << 16);
        pm.mark((300 << 16) + 5, 10);
        assert_eq!(pm.into_merged(), vec![(60 << 16, 201 << 16), (300 << 16, 301 << 16)]);
    }

    #[test]
    fn merged_linear_pin_overlap_matches_brute_force_scan_232() {
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let pins: Vec<(u64, u64)> = (0..500)
            .map(|_| {
                let r = xorshift(&mut st);
                (0x2_0000_0000 + (r >> 24) % (256 << 20), [0u64, 4096, 1 << 20, 0x1_2345][r as usize % 4])
            })
            .collect();
        let merged = merge_intervals(pins.clone());
        for _ in 0..5000 {
            let r = xorshift(&mut st);
            let (addr, len) = (0x2_0000_0000 + (r >> 24) % (260 << 20), [0u64, 1, 64 << 10, 4 << 20][r as usize % 4]);
            let end = addr.saturating_add(len);
            let brute = len != 0 && pins.iter().any(|&(la, ll)| ll != 0 && addr < la.saturating_add(ll) && la < end);
            assert_eq!(intervals_overlap(&merged, addr, len), brute, "{addr:#x}+{len:#x}");
        }
    }

    use super::*;

    fn chunk(cid: u32, mappings: Vec<(usize, u64, bool)>) -> umem::VramChunkInfo {
        let used: u64 = mappings.iter().map(|m| m.1).sum();
        let size = 64 << 20;
        umem::VramChunkInfo {
            chunk: cid,
            size,
            used,
            largest_free: size.saturating_sub(used),
            mappings,
            is_pool: false,
            dedicated: false,
        }
    }

    #[test]
    fn splits_coarse_mixed_mappings_demotes_clean_tex_and_targets_preserving_untouched_buf() {
        use ash::vk::Handle;
        let mut pins = DirectBufferPins::default();
        pins.pin_range(0x8000_0000, 0x10_0000);
        pins.pin_linear_image(ash::vk::Image::from_raw(0x77), 0xA000_0000, 0x20_0000);

        let mut targets_at = BTreeMap::new();
        targets_at.insert(0x8030_0000, 1);
        let gpu_written = merge_intervals(vec![(0x8030_0000, 0x30_0000)]); // 3 MiB placed target
        let clean_tex = merge_intervals(vec![(0x8060_0000, 0x40_0000)]);   // 4 MiB clean placed tex
        let view_addr = merge_intervals(vec![(0x8010_0000, 0x10_0000), (0x9000_0000, 0x40_0000)]);
        let d3d_buf = merge_intervals(vec![(0x8020_0000, 0x10_0000)]);

        assert!(!range_eligible_for_demote(0x8000_0000, 0x10_0000, &pins, &view_addr, &d3d_buf));
        assert!(range_eligible_for_demote(0x8030_0000, 0x70_0000, &pins, &view_addr, &d3d_buf));

        let cands = vec![
            // Chunk 1: coarse 16 MiB mapping:
            //   [0x8000..0x8030) 3 MiB pinned, [0x8030..0x80A0) 7 MiB placed target + clean_tex (demoted!),
            //   [0x80A0..0x8100) 6 MiB untouched USER_MEMORY_BASE buffer (preserved in VRAM!)
            chunk(1, vec![(0x8000_0000, 0x100_0000, true)]),
            // Chunk 2: sparse 4 MiB pinned view_addr mapping -> compacted into denser VRAM chunk!
            chunk(2, vec![(0x9000_0000, 0x40_0000, true)]),
            // Chunk 3: sparse 2 MiB linear-in-place image -> never compacted!
            chunk(3, vec![(0xA000_0000, 0x20_0000, true)]),
        ];

        let target_keys: Vec<u64> = targets_at.keys().copied().collect();
        let scan = select_eligible_chunks(&cands, &PinSnapshot::of(&pins), &target_keys, &gpu_written, &clean_tex, &view_addr, &d3d_buf, 16, MAX_BATCH_BYTES);
        assert_eq!(scan.elig_chunks, 1);
        assert_eq!(scan.elig_bytes, 0x70_0000);
        assert_eq!(scan.untouched_buf_bytes, 0x60_0000);
        assert_eq!(scan.compact_elig_chunks, 1);
        assert_eq!(scan.chosen, 1);
        assert_eq!(scan.compact_chosen, 1);
        assert_eq!(
            scan.queued,
            vec![
                (0x8030_0000, 0x70_0000),
                (0x9000_0000, 0x40_0000 | DEMOTE_VRAM_COMPACT_FLAG),
            ]
        );
    }

    #[test]
    fn empty_scan_cooldown_skips_redundant_scans_until_expiry_or_new_refusal() {
        let mut cd = DemoteCooldown::default();
        assert!(!cd.should_scan(240, 0));
        assert!(cd.should_scan(300, 0));
        cd.record_result(300, 0, 0);
        assert!(!cd.should_scan(360, 0));
        assert!(!cd.should_scan(899, 0));
        // New VRAM refusal wakes scan early even inside cooldown.
        assert!(cd.should_scan(420, 1));
        cd.record_result(420, 1, 0);
        assert!(!cd.should_scan(480, 1));
        assert!(cd.should_scan(1020, 1));
        // Restarted session (`present_no < last_present`) resets cooldown.
        assert!(cd.should_scan(300, 0));
    }

    #[test]
    fn sub_slices_oversized_vram_mappings_into_fragmented_denser_holes_with_tie_break() {
        let pins = DirectBufferPins::default();
        let targets_at: BTreeMap<u64, u64> = BTreeMap::new();
        let empty: Vec<(u64, u64)> = Vec::new();
        let view_addr = merge_intervals(vec![
            (0x7000_0000, 44 << 20),
            (0x8000_0000, 44 << 20),
            (0x9000_0000, 12 << 20),
        ]);
        // Two denser 44 MiB chunks each with largest_free = 8 MiB (< 12 MiB!) and 20 MiB total free each,
        // plus one sparser 12 MiB chunk whose single 12 MiB mapping could not fit unsplit into an 8 MiB hole.
        let mut c1 = chunk(10, vec![(0x7000_0000, 44 << 20, false)]);
        c1.largest_free = 8 << 20;
        let mut c2 = chunk(20, vec![(0x8000_0000, 44 << 20, false)]);
        c2.largest_free = 8 << 20;
        let c3 = chunk(30, vec![(0x9000_0000, 12 << 20, false)]);

        let scan = select_eligible_chunks(
            &[c1, c2, c3],
            &PinSnapshot::of(&pins),
            &targets_at.keys().copied().collect::<Vec<u64>>(),
            &empty,
            &empty,
            &view_addr,
            &empty,
            32,
            MAX_BATCH_BYTES,
        );
        // Chunk 30 (12 MiB) splits into three 4 MiB slices -> packs into c1/c2's 8 MiB holes!
        // Chunk 20 (44 MiB) does not compact into c1 alone (denser_free = 20 MiB < 48 MiB).
        assert_eq!(scan.compact_elig_chunks, 1);
        assert_eq!(scan.compact_chosen, 1);
        assert_eq!(
            scan.queued,
            vec![
                (0x9000_0000, (4 << 20) | DEMOTE_VRAM_COMPACT_FLAG),
                (0x9040_0000, (4 << 20) | DEMOTE_VRAM_COMPACT_FLAG),
                (0x9080_0000, (4 << 20) | DEMOTE_VRAM_COMPACT_FLAG),
            ]
        );
    }

    /// `#362`: UMA / integrated APUs bypass VRAM->GTT demotion scans while discrete GPUs keep them.
    #[test]
    fn uma_bypasses_vram_demotion_scans_362() {
        assert!(VulkanBackend::demote_allowed_for_device(false));
        assert!(!VulkanBackend::demote_allowed_for_device(true));
    }

    /// `#503` Phase 2: demotion triggers on `Kind::Vram >= 60%` OR `physical_line_budget >= 75%` / high pressure.
    #[test]
    fn demote_pressure_triggers_on_physical_line_or_vram_budget_503() {
        const MIB: u64 = 1 << 20;
        // Both low -> no scan.
        assert!(!VulkanBackend::demote_pressure_due(100 * MIB, 256 * MIB, 4_000 * MIB, 8_192 * MIB));
        // Kind::Vram low (e.g. non-ReBAR BAR heap) but physical device-local >= 75% -> triggers!
        assert!(VulkanBackend::demote_pressure_due(100 * MIB, 256 * MIB, 6_200 * MIB, 8_192 * MIB));
        // Kind::Vram >= 60% still triggers even when physical is low.
        assert!(VulkanBackend::demote_pressure_due(160 * MIB, 256 * MIB, 2_000 * MIB, 8_192 * MIB));
    }
}

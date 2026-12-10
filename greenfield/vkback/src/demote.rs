//! 64 KiB sub-range VRAM-to-GTT demotion & sparse VRAM chunk compaction planner (`#194`).
//!
//! # Ownership & Threading
//! `VulkanBackend::plan_vram_demotion` runs on the `vkback-live` thread at `Present`.
//! It inspects `umem::Memory::vram_chunk_candidates()`, builds a 64 KiB-aligned keep-set of ranges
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

/// Drains up to `max` pending demotion `(start, len)` ranges requested by `VulkanBackend::plan_vram_demotion`.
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
fn overlaps(a_s: u64, a_len: u64, b_s: u64, b_len: u64) -> bool {
    a_len != 0
        && b_len != 0
        && a_s < b_s.saturating_add(b_len)
        && b_s < a_s.saturating_add(a_len)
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

#[cfg(test)]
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

/// Collects merged `(start, end)` title ranges for placed targets (`targets_at` and placed
/// `(desc.flags & 7) != 0` images rendered exclusively in `Arena`, `#194`).
pub(crate) fn collect_placed_target_ranges(
    images: &HashMap<u64, Img>,
    targets_at: &BTreeMap<u64, u64>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
) -> Vec<(u64, u64)> {
    let mut raw = Vec::new();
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
    merge_intervals(raw)
}

/// Collects merged `(start, end)` title ranges for clean sampled placed textures (`(desc.flags & 7) == 0`,
/// whether resident in `images` or evicted to `lazy`, tracked in `placed_at` / `texw` / `placed_keys`).
pub(crate) fn collect_clean_tex_ranges(
    images: &HashMap<u64, Img>,
    lazy: &HashMap<u64, (frame::d3d::ResourceDesc, frame::texture::TexKey)>,
    placed_at: &BTreeMap<(u64, u64), u64>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
    texw: &crate::texwatch::TexWatch,
) -> Vec<(u64, u64)> {
    let is_clean = |id: u64| {
        images.get(&id).is_some_and(|img| (img.desc.flags & 7) == 0)
            || lazy.get(&id).is_some_and(|(d, _)| (d.flags & 7) == 0)
    };
    let mut raw = Vec::new();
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
    merge_intervals(raw)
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
    pins: &DirectBufferPins,
    targets_at: &BTreeMap<u64, u64>,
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

    let pin_merged = merge_intervals(pins.pinned_intervals());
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
        targets_at
            .keys()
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

    let total_non_pool_free: u64 = cands
        .iter()
        .filter(|c| !c.is_pool)
        .map(|c| c.size.saturating_sub(c.used))
        .sum();

    let _ = total_non_pool_free;

    // (fully_empties, kept_bytes, demote_bytes, sub_ranges)
    let mut demote_cands: Vec<(bool, u64, u64, Vec<(u64, u64)>)> = Vec::new();
    // (chunk_id, used_bytes, sub_sliced_mappings)
    let mut compact_cands: Vec<(u32, u64, Vec<(u64, u64)>)> = Vec::new();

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
            if pins.is_linear_image_range(s, len) {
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

impl VulkanBackend {
    /// Scans `umem::Memory::vram_chunk_candidates()` once 3D world resources are populated,
    /// splits coarse non-pool mappings at 64 KiB boundaries to demote unpinned clean placed
    /// textures and placed render-target unified-memory backings (`targets_at` / `gpu_written`)
    /// to `GttWriteCombined` while keeping `USER_MEMORY_BASE` (`untouched_buf`) heaps in fast VRAM,
    /// pairs with one-shot sparse VRAM chunk compaction, and logs telemetry.
    pub(crate) fn plan_vram_demotion(&mut self, log: &mut dyn FnMut(&str)) {
        if self.present_no < 300 || self.res.images.len() < 4000 {
            return;
        }
        if !DEMOTE_REQUESTS.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let budget = tm.m.budget(umem::Kind::Vram);
        if budget.heap_budget != 0
            && budget.heap_usage.saturating_mul(100) < budget.heap_budget.saturating_mul(60)
        {
            return;
        }
        let refused = self.res.let_go.1;
        {
            let mut cd = DEMOTE_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
            if !cd.should_scan(self.present_no, refused) {
                return;
            }
        }
        let cands = tm.m.vram_chunk_candidates();
        if cands.is_empty() {
            return;
        }
        let budget = tm.m.budget(umem::Kind::Vram);
        let total_chunks = cands.len();
        let total_mb: u64 = cands.iter().map(|c| c.size).sum::<u64>() >> 20;
        let gpu_written = collect_placed_target_ranges(
            &self.res.images,
            &self.res.targets_at,
            &self.res.placed_keys,
            &self.res.tex_keys,
        );
        let clean_tex = collect_clean_tex_ranges(
            &self.res.images,
            &self.res.lazy,
            &self.res.placed_at,
            &self.res.placed_keys,
            &self.res.tex_keys,
            &self.res.texw,
        );
        let mut view_addr_raw: Vec<(u64, u64)> = Vec::with_capacity(256);
        self.desc.view_addr.for_each_non_default(|addr| {
            view_addr_raw.push((addr, 64 << 10));
        });
        let view_addr = merge_intervals(view_addr_raw);
        let mut d3d_buf_raw: Vec<(u64, u64)> = Vec::with_capacity(self.res.buffers.len());
        for &(base, size) in self.res.buffers.values() {
            if base != 0 && size != 0 {
                d3d_buf_raw.push((base, size));
            }
        }
        let d3d_buf = merge_intervals(d3d_buf_raw);
        let mut scan = select_eligible_chunks(
            &cands,
            &self.res.pins,
            &self.res.targets_at,
            &gpu_written,
            &clean_tex,
            &view_addr,
            &d3d_buf,
            MAX_BATCH_RANGES,
            MAX_BATCH_BYTES,
        );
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
            for (s, l) in scan.queued {
                if !q.contains(&(s, l)) {
                    q.push_back((s, l));
                    added_bytes += l & !DEMOTE_VRAM_COMPACT_FLAG;
                }
            }
        }
        log(&format!(
            "vram demote: chunks total={total_chunks} ({total_mb} MB, umem_held={} MB) tex_overlap={} MB direct_pin={} MB view_addr={} MB d3d_buf={} MB target={} MB gpu_written={} MB untouched_buf={} MB eligible={} ({} MB) compact_elig={} queued={} (compact={}, {} MB)",
            budget.held >> 20,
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
        let ids = self.res.texw.ids();
        let mut updated = 0usize;
        for id in ids {
            let Some((t_start, t_len)) = self.res.texw.title_of(id) else { continue };
            if !ranges.iter().any(|&(rs, rl)| overlaps(t_start, t_len, rs, rl)) {
                continue;
            }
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

        let scan = select_eligible_chunks(&cands, &pins, &targets_at, &gpu_written, &clean_tex, &view_addr, &d3d_buf, 16, MAX_BATCH_BYTES);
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
        let targets_at = BTreeMap::new();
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
            &pins,
            &targets_at,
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
}

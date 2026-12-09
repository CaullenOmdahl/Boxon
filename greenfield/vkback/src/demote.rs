//! Clean placed-texture VRAM-to-GTT demotion planner & `TexWatch` refresh (`#194`).
//!
//! # Ownership & Threading
//! `VulkanBackend::plan_vram_demotion` runs on the `vkback-live` thread at `Present`.
//! It inspects `umem::Memory::vram_chunk_candidates()`, excludes every chunk containing ANY
//! pinned buffer (`DirectBufferPins`), render-target address (`targets_at`), or live GPU-written
//! image (`(desc.flags & 7) != 0`), and enqueues whole-chunk demotion ranges onto the global
//! `DEMOTE_REQUESTS` queue. The Windows PE side (`boxon-gpu-vk::vklive`) drains those requests
//! inside `title_memory_remapping()` + `migrate_freeze`, executes `OP_UMEM_MIGRATE`, and records
//! migrated ranges in `DEMOTED_RANGES` so `vkback-live` refreshes `TexWatch::set_dev`.
//!
//! # Invariants
//! - `// INVARIANT (#194):` Never demote a chunk with any page covered by `DirectBufferPins`,
//!   `targets_at`, or `(desc.flags & 7) != 0` images; always enqueue every mapping of an eligible
//!   chunk so `umem` `reap()` frees the entire emptied VRAM BO back to Vulkan (`O7`).

use crate::fx::HashMap;
use crate::pins::DirectBufferPins;
use crate::{Img, VulkanBackend};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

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

#[inline]
fn intervals_overlap(sorted_merged: &[(u64, u64)], start: u64, len: u64) -> bool {
    if len == 0 || sorted_merged.is_empty() {
        return false;
    }
    let end = start.saturating_add(len);
    let idx = sorted_merged.partition_point(|&(_, e)| e <= start);
    idx < sorted_merged.len() && sorted_merged[idx].0 < end
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reject {
    HostRange,
    DirectPin,
    ViewAddr,
    D3dBuf,
    Target,
    GpuWritten,
}

fn mapping_reject_reason(
    start: u64,
    len: u64,
    pins: &DirectBufferPins,
    targets_at: &BTreeMap<u64, u64>,
    gpu_written_merged: &[(u64, u64)],
    view_addr_merged: &[(u64, u64)],
    d3d_buf_merged: &[(u64, u64)],
) -> Option<Reject> {
    if len == 0 || start >= (1u64 << umem::TITLE_ADDRESS_BITS) {
        return Some(Reject::HostRange);
    }
    if pins.is_range_pinned(start, len) {
        return Some(Reject::DirectPin);
    }
    if intervals_overlap(view_addr_merged, start, len) {
        return Some(Reject::ViewAddr);
    }
    if intervals_overlap(d3d_buf_merged, start, len) {
        return Some(Reject::D3dBuf);
    }
    let end = start.saturating_add(len);
    if targets_at.range(start..end).next().is_some() {
        return Some(Reject::Target);
    }
    if intervals_overlap(gpu_written_merged, start, len) {
        return Some(Reject::GpuWritten);
    }
    None
}

/// Returns `true` when `[start, start + len)` is safe to demote (`!direct_pin`, `!view_addr`,
/// `!d3d_buf`, no `targets_at`, and no live `(flags & 7) != 0` GPU-written image overlaps its title range).
#[cfg(test)]
pub(crate) fn range_eligible_for_demote(
    start: u64,
    len: u64,
    pins: &DirectBufferPins,
    targets_at: &BTreeMap<u64, u64>,
    gpu_written_merged: &[(u64, u64)],
    view_addr_merged: &[(u64, u64)],
    d3d_buf_merged: &[(u64, u64)],
) -> bool {
    mapping_reject_reason(
        start,
        len,
        pins,
        targets_at,
        gpu_written_merged,
        view_addr_merged,
        d3d_buf_merged,
    )
    .is_none()
}

/// Collects merged `(start, end)` title ranges for live images with `(desc.flags & 7) != 0`.
pub(crate) fn collect_gpu_written_ranges(
    images: &HashMap<u64, Img>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
) -> Vec<(u64, u64)> {
    let mut raw = Vec::new();
    for (&id, img) in images {
        if (img.desc.flags & 7) == 0 {
            continue;
        }
        if let Some(&(addr, _)) = placed_keys.get(&id) {
            if addr != 0 {
                let sz = crate::img_bytes(img).max(64 << 10);
                raw.push((addr, sz));
            }
        } else if let Some((key, _)) = tex_keys.get(&id) {
            if let frame::texture::TexKey::Placed { address, .. } = *key {
                if address != 0 {
                    let sz = crate::img_bytes(img).max(64 << 10);
                    raw.push((address, sz));
                }
            }
        }
    }
    merge_intervals(raw)
}

/// Collects merged `(start, end)` title ranges for clean sampled placed textures currently
/// duplicated into `Arena` (`(desc.flags & 7) == 0`, tracked in `texw` / `placed_keys`).
pub(crate) fn collect_clean_tex_ranges(
    images: &HashMap<u64, Img>,
    placed_keys: &HashMap<u64, (u64, [u32; 14])>,
    tex_keys: &BTreeMap<u64, (frame::texture::TexKey, u64)>,
    texw: &crate::texwatch::TexWatch,
) -> Vec<(u64, u64)> {
    let mut raw = Vec::new();
    for id in texw.ids() {
        if let Some((s, l)) = texw.title_of(id)
            && images.get(&id).is_some_and(|img| (img.desc.flags & 7) == 0)
        {
            raw.push((s, l));
        }
    }
    for (&id, &(addr, _)) in placed_keys {
        if addr != 0 && images.get(&id).is_some_and(|img| (img.desc.flags & 7) == 0) {
            let sz = crate::img_bytes(&images[&id]).max(64 << 10);
            raw.push((addr, sz));
        }
    }
    for (id, (key, _)) in tex_keys {
        if let frame::texture::TexKey::Placed { address, .. } = *key
            && address != 0
            && images.get(id).is_some_and(|img| (img.desc.flags & 7) == 0)
        {
            let sz = crate::img_bytes(&images[id]).max(64 << 10);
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
    pub chosen: usize,
    pub queued: Vec<(u64, u64)>,
}

/// Selects up to `max_chunks` whole eligible VRAM chunks from `cands` that contain at least one
/// clean duplicated placed texture and zero pinned/target/GPU-written ranges (`#194`).
pub(crate) fn select_eligible_chunks(
    cands: &[umem::VramChunkInfo],
    pins: &DirectBufferPins,
    targets_at: &BTreeMap<u64, u64>,
    gpu_written_merged: &[(u64, u64)],
    clean_tex_merged: &[(u64, u64)],
    view_addr_merged: &[(u64, u64)],
    d3d_buf_merged: &[(u64, u64)],
    max_chunks: usize,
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
        chosen: 0,
        queued: Vec::new(),
    };
    for c in cands {
        if c.mappings.is_empty() {
            continue;
        }
        let has_clean_tex = c
            .mappings
            .iter()
            .any(|&(s, l, _)| intervals_overlap(clean_tex_merged, s as u64, l));
        if has_clean_tex {
            scan.tex_overlap_bytes += c.used;
        }
        let mut first_reject: Option<Reject> = None;
        for &(s, l, _) in &c.mappings {
            if let Some(r) = mapping_reject_reason(
                s as u64,
                l,
                pins,
                targets_at,
                gpu_written_merged,
                view_addr_merged,
                d3d_buf_merged,
            ) {
                first_reject = Some(r);
                break;
            }
        }
        match first_reject {
            Some(Reject::DirectPin) => scan.direct_pin_bytes += c.used,
            Some(Reject::ViewAddr) => scan.view_addr_bytes += c.used,
            Some(Reject::D3dBuf) => scan.d3d_buf_bytes += c.used,
            Some(Reject::Target) => scan.target_bytes += c.used,
            Some(Reject::GpuWritten) => scan.gpu_written_bytes += c.used,
            Some(Reject::HostRange) => {}
            None if !has_clean_tex => {
                // INVARIANT (#194): Never demote untouched buffer/heap chunks with zero duplicated placed textures.
                scan.untouched_buf_bytes += c.used;
            }
            None => {
                scan.elig_chunks += 1;
                scan.elig_bytes += c.used;
                if scan.chosen < max_chunks {
                    scan.chosen += 1;
                    for &(s, l, _) in &c.mappings {
                        scan.queued.push((s as u64, l));
                    }
                }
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

    fn record_result(&mut self, present_no: u64, refused: u64, elig_chunks: usize) {
        self.last_present = present_no;
        self.last_refused = refused;
        self.next_present = if elig_chunks == 0 {
            present_no.saturating_add(1800)
        } else {
            present_no.saturating_add(60)
        };
    }
}

impl VulkanBackend {
    /// Scans `umem::Memory::vram_chunk_candidates()`, filters out chunks with pinned buffers or
    /// render targets or zero duplicated placed textures, enqueues up to 2 eligible whole chunks
    /// once past boot (`present_no >= 300`), above 80% VRAM usage, and outside empty-scan cooldown,
    /// and logs per-reason telemetry.
    pub(crate) fn plan_vram_demotion(&mut self, log: &mut dyn FnMut(&str)) {
        if self.present_no < 300 {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let budget = tm.m.budget(umem::Kind::Vram);
        if budget.heap_budget != 0
            && budget.heap_usage.saturating_mul(100) < budget.heap_budget.saturating_mul(80)
        {
            return;
        }
        let refused = self.let_go.1;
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
        let total_chunks = cands.len();
        let total_mb: u64 = cands.iter().map(|c| c.size).sum::<u64>() >> 20;
        let gpu_written = collect_gpu_written_ranges(&self.images, &self.placed_keys, &self.tex_keys);
        let clean_tex = collect_clean_tex_ranges(&self.images, &self.placed_keys, &self.tex_keys, &self.texw);
        let mut view_addr_raw: Vec<(u64, u64)> = Vec::with_capacity(256);
        self.view_addr.for_each_non_default(|addr| {
            view_addr_raw.push((addr, 64 << 10));
        });
        let view_addr = merge_intervals(view_addr_raw);
        let mut d3d_buf_raw: Vec<(u64, u64)> = Vec::with_capacity(self.buffers.len());
        for &(base, size) in self.buffers.values() {
            if base != 0 && size != 0 {
                d3d_buf_raw.push((base, size));
            }
        }
        let d3d_buf = merge_intervals(d3d_buf_raw);
        let scan = select_eligible_chunks(
            &cands,
            &self.pins,
            &self.targets_at,
            &gpu_written,
            &clean_tex,
            &view_addr,
            &d3d_buf,
            2,
        );
        {
            let mut cd = DEMOTE_COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
            cd.record_result(self.present_no, refused, scan.elig_chunks);
        }

        let mut added_bytes = 0u64;
        if !scan.queued.is_empty() {
            let mut q = DEMOTE_REQUESTS.lock().unwrap_or_else(|e| e.into_inner());
            for (s, l) in scan.queued {
                if !q.contains(&(s, l)) {
                    q.push_back((s, l));
                    added_bytes += l;
                }
            }
        }
        log(&format!(
            "vram demote: chunks total={total_chunks} ({total_mb} MB, umem_held={} MB) tex_overlap={} MB direct_pin={} MB view_addr={} MB d3d_buf={} MB target={} MB gpu_written={} MB untouched_buf={} MB eligible={} ({} MB) queued={} ({} MB)",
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
            scan.chosen,
            added_bytes >> 20,
        ));
    }

    /// Updates `TexWatch::set_dev` backing slices for watched textures whose title range overlaps
    /// any newly demoted `(start, len)` span (`#194`).
    pub(crate) fn refresh_demoted_texwatch(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() || self.texw.is_empty() {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let ids = self.texw.ids();
        let mut updated = 0usize;
        for id in ids {
            let Some((t_start, t_len)) = self.texw.title_of(id) else { continue };
            if !ranges.iter().any(|&(rs, rl)| overlaps(t_start, t_len, rs, rl)) {
                continue;
            }
            let dev = backing_ranges_for(tm, t_start, t_len);
            if !dev.is_empty() {
                self.texw.set_dev(id, dev);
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
        let used = mappings.iter().map(|m| m.1).sum();
        umem::VramChunkInfo { chunk: cid, size: 64 << 20, used, mappings, is_pool: false }
    }

    #[test]
    fn excludes_pinned_target_gpu_written_and_untouched_buf_while_selecting_clean_tex_chunks() {
        let mut pins = DirectBufferPins::default();
        pins.pin_range(0x8000_0000, 0x10_0000);
        let mut targets_at = BTreeMap::new();
        targets_at.insert(0x9002_0000, 1);
        let gpu_written = merge_intervals(vec![(0xA000_0000, 0x4_0000)]);
        let clean_tex = merge_intervals(vec![(0xB000_0000, 0x10_0000)]);
        let view_addr = merge_intervals(vec![(0xD000_0000, 0x10_0000)]);
        let d3d_buf = merge_intervals(vec![(0xE000_0000, 0x10_0000)]);

        let cands = vec![
            chunk(1, vec![(0x8000_0000, 0x10_0000, true), (0x8020_0000, 0x10_0000, true)]), // pinned via DirectBufferPins
            chunk(2, vec![(0x9000_0000, 0x10_0000, false)]),                                // has targets_at
            chunk(3, vec![(0xA000_0000, 0x10_0000, true)]),                                 // has flags&7 != 0
            chunk(4, vec![(0xB000_0000, 0x20_0000, false), (0xB040_0000, 0x20_0000, true)]), // clean duplicated tex!
            chunk(5, vec![(0xC000_0000, 0x30_0000, false)]),                                // untouched buffer chunk
            chunk(6, vec![(0xD000_0000, 0x10_0000, true)]),                                 // live view_addr
            chunk(7, vec![(0xE000_0000, 0x10_0000, true)]),                                 // D3D12 buffer resource
        ];

        assert!(!range_eligible_for_demote(0x8000_0000, 0x10_0000, &pins, &targets_at, &gpu_written, &view_addr, &d3d_buf));
        assert!(!range_eligible_for_demote(0xD000_0000, 0x10_0000, &pins, &targets_at, &gpu_written, &view_addr, &d3d_buf));
        assert!(!range_eligible_for_demote(0xE000_0000, 0x10_0000, &pins, &targets_at, &gpu_written, &view_addr, &d3d_buf));
        assert!(range_eligible_for_demote(0xB000_0000, 0x20_0000, &pins, &targets_at, &gpu_written, &view_addr, &d3d_buf));

        let scan = select_eligible_chunks(&cands, &pins, &targets_at, &gpu_written, &clean_tex, &view_addr, &d3d_buf, 2);
        assert_eq!(scan.tex_overlap_bytes, 0x40_0000);
        assert_eq!(scan.direct_pin_bytes, 0x20_0000);
        assert_eq!(scan.view_addr_bytes, 0x10_0000);
        assert_eq!(scan.d3d_buf_bytes, 0x10_0000);
        assert_eq!(scan.target_bytes, 0x10_0000);
        assert_eq!(scan.gpu_written_bytes, 0x10_0000);
        assert_eq!(scan.untouched_buf_bytes, 0x30_0000);
        assert_eq!(scan.elig_chunks, 1);
        assert_eq!(scan.chosen, 1);
        assert_eq!(scan.elig_bytes, 0x40_0000);
        assert_eq!(scan.queued, vec![(0xB000_0000, 0x20_0000), (0xB040_0000, 0x20_0000)]);
    }

    #[test]
    fn empty_scan_cooldown_skips_redundant_scans_until_expiry_or_new_refusal() {
        let mut cd = DemoteCooldown::default();
        assert!(!cd.should_scan(240, 0));
        assert!(cd.should_scan(300, 0));
        cd.record_result(300, 0, 0);
        assert!(!cd.should_scan(360, 0));
        assert!(!cd.should_scan(2099, 0));
        // New VRAM refusal wakes scan early even inside cooldown.
        assert!(cd.should_scan(420, 1));
        cd.record_result(420, 1, 0);
        assert!(!cd.should_scan(480, 1));
        assert!(cd.should_scan(2220, 1));
        // Restarted session (`present_no < last_present`) resets cooldown.
        assert!(cd.should_scan(300, 0));
    }
}

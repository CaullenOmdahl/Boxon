//! Live: a texture copy lives as long as its source bytes (row 5, user 2026-11-29), and a texture that does
//! not fit in the card's memory goes to GTT instead of being refused.
//!
//! - **Spill**: past the VRAM line a texture filled from title memory is made in GTT
//!   memory (slower to sample, always right) while GTT is under its line; only past both lines it is refused
//!   as before. The console never refuses a texture (tex-letgo.md); refusal was our stand-in.
//! - **Source gone**: the title streams a placed texture out by unmapping its first page and
//!   sometimes maps it back soon at the same place (5b6d24c76, boxon-gpu-vk resource.rs
//!   `streamed_out_candidate`, `STREAMED_OUT_IDLE_MS` = 6 s). A copy whose first page has been unmapped for
//!   [`GONE_MS`] goes whatever the card's use: unnamed ones as `let_go_idle` lets go (made again from title
//!   memory if a slot names them later), and named ones too: their slots read null (vkback's neutral, as
//!   `hold_new`) and are written again from title memory by the slot retries (`slotwrite::Exit::Retry`'s
//!   backoff), which make the image again once its memory is back. A freed or decommitted range is unmapped
//!   for umem too, so the same test covers it. Remapped or overwritten memory is the texture watch's refill.
//!
//! The census in the memory line (`report`) says how many copies' sources are gone, named or not.

use crate::{img_bytes, VulkanBackend};
use ash::vk;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

/// How long a copy's first page must have been unmapped before the copy goes: boxon-gpu-vk's
/// `STREAMED_OUT_IDLE_MS` (5b6d24c76: 3 s made 17k copies again against 9k at 6 s).
pub(crate) const GONE_MS: u64 = 6000;

/// Pages kept in `Life::gap_seen` at most (diagnostic; emptied past it, counted).
pub(crate) const GAP_PAGES_MAX: usize = 1 << 20;

/// Copies looked at per present (the table is walked in parts, as boxon-gpu-vk's sweep does: `PART`).
const PART: usize = 512;

// Both were A/B switches, removed in the merge (rule 28): `VKB_TEXTURE_SPILL` (off: refused past the VRAM line;
// the user's rule that the console never refuses a texture, 2026-11-29, decides it: refusal left slots black)
// and `VKB_GONE_FREE` (off: census only; vram-3 a1 against b1/b2: 4.0-5.0 GB of gone-source copies freed per
// stream run, copies with a gone source alive at the end 1,392 -> 108-619 MB, gates PASS; learnings vram-3.md).

/// Where a texture filled from title memory is made.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Place {
    Vram,
    Gtt,
    /// Past both lines (or spill off and past the VRAM line): refused.
    None,
}

/// Bounded FIFO tracker mapping unmapped gap page numbers to waiting texture IDs.
#[derive(Default)]
pub(crate) struct GapTracker {
    pages: HashMap<u64, Vec<u64>>,
    order: VecDeque<u64>,
}

impl GapTracker {
    pub(crate) fn record_with_cap(&mut self, page: u64, tex_id: Option<u64>, cap: usize) {
        if !self.pages.contains_key(&page) {
            while self.pages.len() >= cap {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                self.pages.remove(&oldest);
            }
            self.pages.insert(page, Vec::new());
            self.order.push_back(page);
        }
        if let Some(id) = tex_id
            && let Some(ids) = self.pages.get_mut(&page)
                && !ids.contains(&id) && ids.len() < 8 {
                    ids.push(id);
                }
    }

    pub(crate) fn record(&mut self, page: u64, tex_id: Option<u64>) {
        self.record_with_cap(page, tex_id, GAP_PAGES_MAX);
    }

    pub(crate) fn take(&mut self, page: u64) -> Option<Vec<u64>> {
        self.pages.remove(&page)
    }

    pub(crate) fn len(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
}

#[derive(Default)]
pub(crate) struct Life {
    /// The next `make_image` takes GTT memory (`Place::Gtt`), taken by it.
    pub(crate) next_in_gtt: bool,
    /// Images in GTT memory now, with their approximate bytes.
    gtt: HashMap<vk::Image, u64>,
    /// Cached GTT headroom decision (`over_line().1 < 0`), valid across a 100 ms burst window.
    pub(crate) gtt_room_at: Option<(Instant, bool)>,
    /// Last time `let_go_idle` ran an eviction/budget check.
    pub(crate) sweep_at: Option<Instant>,
    /// Highest mapped mip level for partially-filled images whose top mips are unmapped.
    pub(crate) partial_min_lod: HashMap<vk::Image, u32>,
    /// Last `frame_no` in which each watched texture ID was refreshed.
    pub(crate) last_refreshed_frame: HashMap<u64, u64>,
    /// Textures made in GTT, refused past both lines (counters).
    pub(crate) spilled: u64,
    pub(crate) refused_both: u64,
    /// Warm VRAM <-> GTT tiering counters (`#503` Phase 4).
    pub(crate) warm_demoted: u64,
    pub(crate) warm_demoted_bytes: u64,
    pub(crate) warm_promoted: u64,
    pub(crate) warm_promoted_bytes: u64,
    /// Consecutive active-sweep streak per named GTT texture ID for hot promotion (`#503` Phase 4).
    pub(crate) gtt_hot: HashMap<u64, u8>,
    /// Stale GPU-written target VRAM <-> GTT tiering counters and tracking (`#503` Phase 5).
    pub(crate) target_demoted: u64,
    pub(crate) target_demoted_bytes: u64,
    pub(crate) target_promoted: u64,
    pub(crate) target_promoted_bytes: u64,
    pub(crate) target_sweep_at: Option<Instant>,
    pub(crate) gtt_targets: HashSet<u64>,
    pub(crate) gtt_target_touched: HashSet<u64>,
    /// Copies whose first page was found unmapped, since when.
    gone: HashMap<u64, Instant>,
    /// Where the walk over the copies goes on (an id: the walk is in id order).
    walk_from: u64,
    /// Copies let go because their source was gone: unnamed, named (their slots nulled), and their MB (counters).
    pub(crate) freed: (u64, u64, u64),
    /// Slots nulled for a copy whose source went (counter).
    pub(crate) slots_nulled: u64,
    /// Lazy textures a slot named while their source was still gone: the slot stayed null for a retry (counter).
    pub(crate) still_gone: u64,
    /// Partial fills by which levels lacked memory (`fill::partial_shape`: only the largest, a hole, the tail too,
    /// padding only, no layout).
    pub(crate) partial_shape: [u64; 5],
    /// Copies whose source was a partly filled texture (counter).
    pub(crate) partial_copied: u64,
    /// Gap pages seen during partial fills, paired with waiting texture IDs for immediate wakeup
    /// when `umem` maps those pages.
    pub(crate) gaps: GapTracker,
    pub(crate) gap_unmap_ahead: u64,
    pub(crate) gap_mapped_later: u64,
}

impl Life {
    /// `image` was freed (its memory goes back). Callers on `VulkanBackend` must also bump
    /// `tex_epoch` when retiring/freeing live images so `view_cache` invalidates (`#197`).
    pub(crate) fn image_freed(&mut self, image: vk::Image) {
        self.gtt.remove(&image);
        self.partial_min_lod.remove(&image);
    }

    pub(crate) fn in_gtt(&mut self, image: vk::Image, bytes: u64) {
        self.gtt.insert(image, bytes);
        self.spilled += 1;
    }

    /// Records a reused pooled `image` (`bytes`) in `gtt` without incrementing `spilled`,
    /// because reusing an `ImgPool` entry from GTT memory is not a fresh VRAM spill (`#195`).
    #[allow(dead_code)]
    pub(crate) fn restore_gtt(&mut self, image: vk::Image, bytes: u64) {
        self.gtt.insert(image, bytes);
    }

    pub(crate) fn is_gtt(&self, image: vk::Image) -> bool {
        self.gtt.contains_key(&image)
    }

    pub(crate) fn remove_gtt(&mut self, image: vk::Image) -> Option<u64> {
        self.gtt.remove(&image)
    }

    pub(crate) fn gtt_is_empty(&self) -> bool {
        self.gtt.is_empty()
    }

    /// Clears target GTT tracking when a GPU-written target resource is destroyed (`#503` Phase 5).
    pub(crate) fn target_destroyed(&mut self, id: u64) {
        self.gtt_targets.remove(&id);
        self.gtt_target_touched.remove(&id);
    }
}

impl VulkanBackend {
    /// Where a texture filled from title memory is made now (`room_for_textures` decides the VRAM line). Sets
    /// `Life::next_in_gtt` for the `make_image` that follows when it is GTT.
    pub(crate) fn texture_place(&mut self) -> Place {
        if self.room_for_textures() {
            return Place::Vram;
        }
        let gtt_room = match self.res.life.gtt_room_at {
            Some((at, room)) if at.elapsed().as_millis() < 100 => room,
            _ => {
                let room = self.over_line().is_none_or(|(_, g, _)| g < 0);
                self.res.life.gtt_room_at = Some((Instant::now(), room));
                room
            }
        };
        if gtt_room {
            self.res.life.next_in_gtt = true;
            return Place::Gtt;
        }
        self.res.life.refused_both += 1;
        Place::None
    }

    /// The memory type for a texture image in GTT: host-visible, not device-local, write-combined (not cached)
    /// where the card has one; None: no such type for this image.
    pub(crate) fn gtt_memory_type(&self, bits: u32) -> Option<u32> {
        let props = |i: u32| self.d.mem.memory_types[i as usize].property_flags;
        let ok = |i: u32| bits & (1 << i) != 0 && props(i).contains(vk::MemoryPropertyFlags::HOST_VISIBLE) && !props(i).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let n = self.d.mem.memory_type_count;
        (0..n).find(|&i| ok(i) && !props(i).contains(vk::MemoryPropertyFlags::HOST_CACHED)).or_else(|| (0..n).find(|&i| ok(i)))
    }

    /// Whether memory type `ty` is the card's (device-local).
    pub(crate) fn device_local(&self, ty: u32) -> bool {
        self.d.mem.memory_types.get(ty as usize).is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
    }

    /// The title address of the first byte of copy `id`'s source, if it is a placed texture filled from title memory.
    fn source_of(&self, id: u64) -> Option<u64> {
        match self.res.tex_keys.get(&id)?.0 {
            frame::texture::TexKey::Placed { address, .. } if address != 0 => Some(address),
            _ => None,
        }
    }

    /// Whether the first page of title memory at `address` is mapped (umem holds it).
    fn source_mapped(&self, address: u64) -> bool {
        self.tm.as_ref().is_none_or(|t| t.locate(address).is_some())
    }

    /// At each present: a part of the copies filled from title memory is looked at; a copy whose first page has
    /// been unmapped for `GONE_MS` goes, named or not.
    pub(crate) fn source_sweep(&mut self) {
        if self.tm.is_none() || self.res.tex_keys.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        let now = Instant::now();
        let ids: Vec<u64> = self.res.tex_keys.range(self.res.life.walk_from..).take(PART).map(|(&id, _)| id).collect();
        self.res.life.walk_from = if ids.len() == PART { ids[PART - 1] + 1 } else { 0 };
        let mut go = vec![];
        for id in ids {
            let Some(address) = self.source_of(id) else { continue };
            if self.source_mapped(address) {
                self.res.life.gone.remove(&id);
                continue;
            }
            let since = *self.res.life.gone.entry(id).or_insert(now);
            if now.duration_since(since) >= Duration::from_millis(GONE_MS) && self.evictable(id) {
                go.push(id);
            }
        }
        for id in go {
            self.free_gone(id);
        }
        if self.res.life.walk_from == 0 {
            self.res.life.gone.retain(|id, _| self.res.images.contains_key(id));
        }
        self.pf("tex: source sweep (copies whose memory went)", t0);
    }

    /// Lets copy `id` go: its source has been gone `GONE_MS`. Its slots read null and are written again from title
    /// memory by the slot retries (`slot_retry`); `ensure_image_or` makes it again once its memory is back.
    fn free_gone(&mut self, id: u64) {
        let Some(img) = self.res.images.remove(&id) else { return };
        let named = self.res.naming.contains_key(&id);
        if named {
            let slots: Vec<u32> = self.res.img_slots.remove(&id).unwrap_or_default().into_iter().filter(|&s| self.res.slot_img.get(s as usize) == Some(&id)).collect();
            for s in slots {
                self.slot_set(s, None);
                self.write_null_slot(s);
                if let Some(at) = self.slot_addr_of(s) {
                    // Rule 24: the words leave the slot cache when the retry comes (`take_retry_slots` uncaches them).
                    self.desc.slot_retry.clock(self.res.frame_no);
                    self.desc.slot_retry.failed(at);
                }
                self.res.life.slots_nulled += 1;
            }
        }
        let bytes = img_bytes(&img);
        let key = self.tex_key_of(id);
        self.res.lazy.insert(id, (img.desc, key));
        self.res.unnamed.remove(&id);
        let views = self.take_views(img.image);
        self.retire_image(img, views, "image let go (source gone) while descriptors show it");
        self.bump_tex_epoch();
        self.res.texw.remove(id);
        self.res.texw.publish();
        self.res.tex_keys.remove(&id);
        self.res.fill_info.remove(&id);
        self.res.img_slots.remove(&id);
        self.res.life.gone.remove(&id);
        if named {
            self.res.life.freed.1 += 1;
        } else {
            self.res.life.freed.0 += 1;
        }
        self.res.life.freed.2 += bytes;
    }

    /// Whether lazy texture `id` (let go or refused) still has its source gone: then a slot that names it stays null
    /// and is tried again later, rather than a copy made of zeros.
    pub(crate) fn lazy_source_gone(&mut self, id: u64) -> bool {
        let Some(&(_, frame::texture::TexKey::Placed { address, .. })) = self.res.lazy.get(&id) else { return false };
        let gone = address != 0 && !self.source_mapped(address);
        self.res.life.still_gone += u64::from(gone);
        gone
    }

    /// Remap reports (title ranges written, in stream order) against the gap pages fills saw (`Life::gaps`).
    pub(crate) fn gap_reports(&mut self, ranges: &[(u64, u64)]) {
        if self.res.life.gaps.is_empty() {
            return;
        }
        const PAGE: u64 = crate::texwatch::PAGE;
        for &(start, len) in ranges {
            for p in start / PAGE..(start + len.max(1)).div_ceil(PAGE) {
                if let Some(waiting_ids) = self.res.life.gaps.take(p) {
                    if self.source_mapped(p * PAGE) {
                        self.res.life.gap_mapped_later += 1;
                        for id in waiting_ids {
                            if self.res.texw.watched(id) {
                                self.res.texw.dirty.insert(id);
                            }
                        }
                    } else {
                        self.res.life.gap_unmap_ahead += 1;
                    }
                }
            }
        }
    }

    /// The memory line's part: spill, sources gone (census over every copy filled from title memory, named or
    /// not, MB), copies freed for it, stale texture-seconds.
    pub(crate) fn life_report(&self) -> String {
        let (mut n, mut b, mut named, mut named_b) = (0u64, 0u64, 0u64, 0u64);
        for (&id, k) in &self.res.tex_keys {
            let frame::texture::TexKey::Placed { address, .. } = k.0 else { continue };
            if address == 0 || self.source_mapped(address) {
                continue;
            }
            let Some(img) = self.res.images.get(&id) else { continue };
            n += 1;
            b += img_bytes(img);
            if self.res.naming.contains_key(&id) {
                named += 1;
                named_b += img_bytes(img);
            }
        }
        let gtt_b: u64 = self.res.life.gtt.values().sum();
        let (secs, now) = self.res.texw.stale_report();
        let l = &self.res.life;
        let w = &self.res.texw;
        let parity = format!(
            "; partial fills by missing levels: only the largest {} a hole {} the tail too {} padding {} no layout {}; completed after <50 ms {} <250 {} <1 s {} <5 s {} later {} (at a time-only retry {}, named at the partial fill {}); went while partial: unnamed {} named {}; partly filled now: named {}; copies from a partly filled texture {}; gap pages reported later: still unmapped (an unmap ahead of the fill in stream order) {} mapped {} (waiting {})",
            l.partial_shape[0], l.partial_shape[1], l.partial_shape[2], l.partial_shape[3], l.partial_shape[4],
            w.partial_done[0], w.partial_done[1], w.partial_done[2], w.partial_done[3], w.partial_done[4], w.partial_done_timer, w.partial_done_named,
            w.partial_never[0], w.partial_never[1], w.partial_named_now(|id| self.res.naming.contains_key(&id)), l.partial_copied, l.gap_unmap_ahead, l.gap_mapped_later, l.gaps.len()
        );
        format!(
            "  texture life: in GTT {} (~{} MB; spilled {}, refused past both lines {}, warm demoted {} ~{} MB, promoted {} ~{} MB, target demoted {} ~{} MB, target promoted {} ~{} MB); copies whose first page is unmapped {n} (~{} MB), named {named} (~{} MB); let go for a source gone {} unnamed {} named ({} MB, {} slots nulled, {} slot writes kept null while gone); stale texture-seconds: no contents {:.0} ({} now), an older fill {:.0} ({} now), partial {:.0} ({} now); partial fills {} (reads skipped, nothing new mapped: {})",
            l.gtt.len(), gtt_b >> 20, l.spilled, l.refused_both, l.warm_demoted, l.warm_demoted_bytes >> 20, l.warm_promoted, l.warm_promoted_bytes >> 20, l.target_demoted, l.target_demoted_bytes >> 20, l.target_promoted, l.target_promoted_bytes >> 20, b >> 20, named_b >> 20, l.freed.0, l.freed.1, l.freed.2 >> 20, l.slots_nulled, l.still_gone,
            secs[0], now[0], secs[1], now[1], secs[2], now[2], self.res.texw.partial_fills, self.res.texw.partial_skipped
        ) + &parity
    }
}

#[cfg(test)]
mod tests {
    use super::{GapTracker, Life};
    use ash::vk::{self, Handle};

    #[test]
    fn restore_gtt_tracks_bytes_without_incrementing_spilled() {
        let mut life = Life::default();
        let img1 = vk::Image::from_raw(101);
        let img2 = vk::Image::from_raw(102);
        life.in_gtt(img1, 4096);
        assert_eq!(life.spilled, 1);
        assert_eq!(life.gtt.get(&img1), Some(&4096));

        life.restore_gtt(img2, 8192);
        assert!(life.is_gtt(img2));
        assert_eq!(life.gtt.get(&img2), Some(&8192));
        assert_eq!(life.gtt.values().sum::<u64>(), 12288);
        assert_eq!(life.spilled, 1);
    }

    #[test]
    fn gap_tracker_evicts_oldest_fifo_and_dedupes_waiters() {
        let mut g = GapTracker::default();
        g.record_with_cap(10, Some(100), 3);
        g.record_with_cap(10, Some(100), 3); // dup tex_id ignored
        g.record_with_cap(10, Some(101), 3);
        g.record_with_cap(11, Some(102), 3);
        g.record_with_cap(12, Some(103), 3);
        // Fourth distinct page evicts oldest (10) while keeping 11 and 12.
        g.record_with_cap(13, Some(104), 3);
        assert_eq!(g.len(), 3);
        assert!(g.take(10).is_none());
        assert_eq!(g.take(11), Some(vec![102]));
        assert_eq!(g.take(12), Some(vec![103]));
        assert_eq!(g.take(13), Some(vec![104]));
        assert!(g.is_empty());
    }
}

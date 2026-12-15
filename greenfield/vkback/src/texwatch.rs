//! Live: which textures filled from title memory must be filled again, from the writes the PE
//! side reports (no per-frame polling, no hashing).
//!
//! The D3D12 path (`boxon-gpu-vk` texture.rs) detiles a texture again when a page of its memory
//! was written since the last detiling: the kernel's write watch, or, for views and umem memory,
//! the guards (64 KiB blocks made read-only, a fault handler that notes the first write). Here the
//! PE side keeps those guards over the ranges we ask for ([`GUARD_REQUESTS`], fetched through
//! `OP_LIVE_GUARDS`) and pushes what was written into the event stream (`boxrec::event::WRITTEN`):
//! guard faults, the kernel's writes (file reads, DirectStorage into addresses), remappings, and
//! DirectStorage's writes into physical pages (reported at the pool window's address).
//!
//! A written range is matched twice: by title address (the texture's own view), and by backing
//! address through umem (`TitleMemory::backing`: the page's place in its buffer object), so a write
//! through another view of the same pages (the pool window) finds the texture too. Not by `locate`'s
//! device address: in sparse-window mode every view has its own (bias + title address).
//!
//! A refill that is refused or fails (part of the texture's memory is not umem's at that moment:
//! the title holds a prefix of the chain; a staging buffer could not be made) keeps the texture on
//! the list: it is tried again by [`crate::backoff`]'s rule ([`TexWatch::refused`]), and at most
//! once a present however often its memory is reported written. Before 2026-11-28 the texture
//! left the dirty set with the failed try and waited for the next write report, which often never
//! matched (the pool-window writes are matched by backing address, and the backing ranges were
//! those of the last fill that worked): stale textures (audit A1).
use crate::fx::HashMap;
use ash::vk;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// Matching unit: the console's page, the guards' block.
pub const PAGE: u64 = 64 << 10;
/// Set in a request's length: stop guarding the range (the texture went).
pub const UNGUARD: u64 = 1 << 63;

/// Ranges (title address, length | [`UNGUARD`]) the PE side is to guard, taken by `OP_LIVE_GUARDS`.
pub static GUARD_REQUESTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Takes up to `max` requests.
pub fn take_requests(max: usize) -> Vec<(u64, u64)> {
    let mut r = umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner());
    let n = r.len().min(max);
    r.drain(..n).collect()
}

struct Entry {
    title: (u64, u64),
    dev: Vec<(u64, u64)>,
}

/// Queued setup image layout transitions and clears, as taken by `take_pending_img_setup`.
/// Each barrier entry carries `(image, range, opt_layout)` and each clear entry carries
/// `(image, range, is_depth, opt_layout)` (`#313`).
type ImgSetup = (
    Vec<(vk::Image, vk::ImageSubresourceRange, bool)>,
    Vec<(vk::Image, vk::ImageSubresourceRange, bool, bool)>,
);

#[derive(Default)]
pub struct TexWatch {
    by_title: HashMap<u64, Vec<u64>>,
    by_dev: HashMap<u64, Vec<u64>>,
    of: HashMap<u64, Entry>,
    /// Textures to fill again, in id order.
    pub dirty: BTreeSet<u64>,
    /// Coalesced dirty textures deferred until `frame_no` advances (already refreshed this frame).
    pub next_frame_dirty: BTreeSet<u64>,
    /// Textures whose last refill was refused or failed, and when each is tried again.
    retry: crate::backoff::Backoff,
    /// Refills refused or failed, of those the ones put off although written again (at most one
    /// try a present), and textures filled after such refusals (counters).
    pub put_off: (u64, u64, u64),
    /// Guard requests not yet published ([`TexWatch::publish`]).
    pub outbox: Vec<(u64, u64)>,
    /// Ranges reported written, textures marked by them, and of those the ones only the backing
    /// match found (written through another view; counters).
    pub reports: (u64, u64, u64),
    /// Textures shown without what their memory holds now, since when and how ([`Stale`]): the
    /// measure of row 5's garbage while pages arrive (texture-seconds, [`TexWatch::stale_report`]).
    stale: HashMap<u64, (std::time::Instant, Stale)>,
    /// Texture-seconds that ended, per [`Stale`] state (counters).
    stale_secs: [f64; 3],
    /// Fills from the mapped part of a texture's memory, zeros for the rest ([`TexWatch::partial`]; counter), and
    /// reads of one skipped because nothing more of it was mapped and nothing written (counter).
    pub partial_fills: u64,
    pub partial_skipped: u64,
    /// Partly filled textures: the bytes of their memory mapped at that fill.
    partial_held: HashMap<u64, u64>,
    /// Textures made dirty by their retry's time alone, no write reported since ([`TexWatch::tick`]), and those
    /// written while they waited (`take_dirty` hurried them: their next try is for a write).
    timer: std::collections::HashSet<u64>,
    hurried: std::collections::HashSet<u64>,
    /// Dirty textures deferred while unnamed by any descriptor slot (woken on bind or copy).
    pub deferred: std::collections::HashSet<u64>,
    pub forced: std::collections::HashSet<u64>,
    /// Row 5 parity question: partly filled textures since their first partial fill, and whether a slot named
    /// them then; how long until a fill found all of their memory (ms: < 50, < 250, < 1000, < 5000, more), of
    /// those completed at a retry due by time alone (no write or page-map report) and those named; partly filled
    /// textures that went (destroyed, let go, superseded) before that (unnamed, named at their partial fill).
    partial_at: HashMap<u64, (std::time::Instant, bool)>,
    pub partial_done: [u64; 5],
    pub partial_done_timer: u64,
    pub partial_done_named: u64,
    pub partial_never: [u64; 2],
    /// Per-present budget tracking for `refresh_dirty` and speculative `index_slots` first fills.
    pub refresh_frame: u64,
    pub refresh_us: u64,
    pub refresh_bytes: u64,
    pub in_refresh: bool,
    /// Pending `UNDEFINED -> GENERAL` image transitions and clears queued for the setup command buffer.
    pub pending_img_barriers: Vec<(vk::Image, vk::ImageSubresourceRange, bool)>,
    pub pending_img_clears: Vec<(vk::Image, vk::ImageSubresourceRange, bool, bool)>,
    /// Per-present budget tracking for speculative `index_slots` placed-image creation.
    pub placed_frame: u64,
    pub placed_index_made: u32,
    pub placed_index_us: u64,
    /// Per-present count of `<= 64 KiB` tail-mip fallback images created during `index_slots` pacing (#210).
    pub tail_fallbacks_made: u32,
    /// Per-present pre-`Execute` `ViewEntry` placed-texture prewarm budget counters (#210).
    pub prewarm_frame: u64,
    pub prewarm_made: u32,
    pub prewarm_us: u64,
    /// Sorted, merged `[start, end)` virtual descriptor-heap windows bound by the current `Execute`'s
    /// root descriptor tables so active-draw slots get priority headroom and drain first (#210).
    pub active_root_ranges: Vec<(u64, u64)>,
    /// Paced speculative `index_slots` placed-image slot addresses queued for a future present, in
    /// four fixed FIFO priority buckets drained strictly `0 -> 1 -> 2 -> 3` (#283, `PacedBucket`).
    // INVARIANT (#283, #486): `paced_set` records each queued slot's *current* tag (`bucket | hot_bit`);
    // a bucket entry is live only while `paced_set[addr]` matches its bucket and sub-queue, so a slot
    // re-queued at a higher priority leaves a stale entry that `drain_paced_slots` skips. Inactive hot
    // promotion never exceeds `Normal` and never precedes `Urgent`/`High`. Never sort, never scan.
    pub paced_buckets: [std::collections::VecDeque<u64>; PACED_BUCKETS],
    /// Hot-asset sub-queues drained ahead of `paced_buckets[b]` within the same bucket `b` (#486).
    pub paced_hot_buckets: [std::collections::VecDeque<u64>; PACED_BUCKETS],
    /// Slot address -> encoded `(bucket | hot_bit)` tag of its live entry (see `paced_buckets`).
    pub paced_set: HashMap<u64, u8>,
    pub paced_pop_frame: Option<u64>,
}

/// Per-present refresh limits from `VKB_REFRESH_MB` / `overlay.conf` (default 64 MiB, live-adjustable
/// via the F10 overlay) and `VKB_REFRESH_MS` (default 4 ms).
pub fn refresh_limits() -> (u64, u64) {
    static INIT: std::sync::Once = std::sync::Once::new();
    static LIMIT_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    INIT.call_once(|| {
        let _ = crate::envc!("VKB_REFRESH_MB");
        crate::config_overlay::init_once();
    });
    let limit_us = *LIMIT_US.get_or_init(|| crate::envc!("VKB_REFRESH_MS").ok().and_then(|v| v.parse::<f64>().ok()).map_or(4000, |ms| (ms * 1000.0) as u64));
    (crate::config_overlay::refresh_budget_bytes(), limit_us)
}

/// How a texture shows something other than what its memory holds now.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stale {
    /// No contents at all: its first fill was refused, the image holds what its memory held before
    /// (the arena's last tenant: uninitialized for the title).
    Empty = 0,
    /// An older fill: a refill was refused (part of its memory not mapped).
    Old = 1,
    /// Filled from the pages that are mapped, zeros for the others (boxon-gpu-vk's partly mapped
    /// texture, texture.rs `fill`): right where the title can read it, read again as pages come.
    Partial = 2,
}

/// Presents between two reads of a partly mapped texture while no write to it is reported, as
/// boxon-gpu-vk's `PARTIAL_EVERY` (texture.rs: 30). A write report brings it to the next present
/// (`Backoff::hurry`, boxon-gpu-vk's `BOXON_PARTIAL_WRITTEN=1`).
pub const PARTIAL_EVERY: u64 = 30;
/// Per-present speculative `index_slots` placed-image count budget.
pub(crate) const INDEX_PLACED_MAX_COUNT: u32 = 256;
/// Per-present speculative `index_slots` placed-image creation time budget (microseconds).
pub(crate) const INDEX_PLACED_MAX_US: u64 = 4_000;
/// Extra priority budget reserved for slots inside the current `Execute`'s bound root tables (#210).
pub(crate) const ACTIVE_DRAW_PLACED_BONUS_COUNT: u32 = 128;
pub(crate) const ACTIVE_DRAW_PLACED_BONUS_US: u64 = 2_000;
/// Largest placed texture (texel or block bytes of all its mips and layers) that
/// `INDEX_PLACED_MAX_COUNT` neither refuses nor counts; the time budget still bounds it (#233).
pub(crate) const TINY_PLACED_MAX_BYTES: u64 = 4_096;
/// Safety ceiling on `<= 64 KiB` tail-mip fallbacks created in a single present (#210).
pub(crate) const INDEX_TAIL_FALLBACK_MAX: u32 = 2_048;
/// Per-present pre-`Execute` `ViewEntry` placed-image prewarm budget (#210).
pub(crate) const PREWARM_PLACED_MAX_COUNT: u32 = 64;
pub(crate) const PREWARM_PLACED_MAX_US: u64 = 1_500;
/// Number of priority buckets of the paced placed-texture fill queue (#283).
pub(crate) const PACED_BUCKETS: usize = 4;
/// Largest estimated placed-texture size (all mips and layers) that drains in the `Normal` bucket;
/// bigger non-active-draw textures are `Low` speculative upgrades (#283).
pub(crate) const PACED_NORMAL_MAX_BYTES: u64 = 256 * 1024;
/// Root-table priority window size in bytes (`128` 32-byte descriptor slots from table base).
pub(crate) const ROOT_TABLE_PRIORITY_WINDOW: u64 = 128 * 32;

fn pages(start: u64, len: u64) -> std::ops::Range<u64> {
    start / PAGE..(start + len.max(1)).div_ceil(PAGE)
}

fn unlink(map: &mut HashMap<u64, Vec<u64>>, start: u64, len: u64, id: u64) {
    for p in pages(start, len) {
        if let Some(v) = map.get_mut(&p) {
            v.retain(|&x| x != id);
            if v.is_empty() {
                map.remove(&p);
            }
        }
    }
}

impl TexWatch {
    /// Watches texture `id`: title memory `title` (address, length), its backing ranges `dev`.
    pub fn add(&mut self, id: u64, title: (u64, u64), dev: Vec<(u64, u64)>) {
        self.remove(id);
        for p in pages(title.0, title.1) {
            self.by_title.entry(p).or_default().push(id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        self.outbox.push(title);
        self.of.insert(id, Entry { title, dev });
    }

    pub fn watched(&self, id: u64) -> bool {
        self.of.contains_key(&id)
    }

    pub fn len(&self) -> usize {
        self.of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }

    pub fn ids(&self) -> Vec<u64> {
        self.of.keys().copied().collect()
    }

    /// Returns deduplicated IDs of watched textures whose title-address pages overlap `ranges`.
    // INVARIANT (#231): Indexed by `by_title` (`O(demoted_pages)`) so `refresh_demoted_texwatch`
    // never scans all `30k+` watched textures on `vkback-live`.
    pub fn ids_in_title_ranges(&self, ranges: &[(u64, u64)]) -> Vec<u64> {
        let mut seen = crate::fx::HashSet::default();
        let mut out = Vec::new();
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            for p in pages(start, len) {
                if let Some(v) = self.by_title.get(&p) {
                    for &id in v {
                        if seen.insert(id) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn title_of(&self, id: u64) -> Option<(u64, u64)> {
        self.of.get(&id).map(|e| e.title)
    }

    /// The backing ranges changed (the texture was filled again after a remapping).
    pub fn set_dev_slice(&mut self, id: u64, dev: &[(u64, u64)]) {
        if self.of.get(&id).is_some_and(|e| e.dev.as_slice() == dev) {
            return;
        }
        self.set_dev(id, dev.to_vec());
    }

    pub fn set_dev(&mut self, id: u64, dev: Vec<(u64, u64)>) {
        let Some(e) = self.of.get_mut(&id) else { return };
        if e.dev == dev {
            return;
        }
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        e.dev = dev;
    }

    /// No longer watched (destroyed, or written by the GPU: host-rendered from then on).
    pub fn remove(&mut self, id: u64) {
        let Some(e) = self.of.remove(&id) else { return };
        unlink(&mut self.by_title, e.title.0, e.title.1, id);
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        self.dirty.remove(&id);
        self.deferred.remove(&id);
        self.forced.remove(&id);
        self.retry.done(id);
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.timer.remove(&id);
        self.hurried.remove(&id);
        if let Some((_, named)) = self.partial_at.remove(&id) {
            self.partial_never[usize::from(named)] += 1;
        }
        self.outbox.push((e.title.0, e.title.1 | UNGUARD));
    }

    /// `id` shows `how` from now on (kept since its first moment while the state stays the same).
    pub fn stale_mark(&mut self, id: u64, how: Stale) {
        let now = std::time::Instant::now();
        match self.stale.get(&id) {
            Some(&(_, h)) if h == how => {}
            Some(&(at, h)) => {
                self.stale_secs[h as usize] += now.duration_since(at).as_secs_f64();
                self.stale.insert(id, (now, how));
            }
            None => {
                self.stale.insert(id, (now, how));
            }
        }
    }

    /// `id` shows what its memory holds (filled), or is gone.
    pub fn stale_clear(&mut self, id: u64) {
        if let Some((at, h)) = self.stale.remove(&id) {
            self.stale_secs[h as usize] += at.elapsed().as_secs_f64();
        }
    }

    /// Texture-seconds per [`Stale`] state since the start (those still going counted up to now),
    /// and the textures in each state now.
    pub fn stale_report(&self) -> ([f64; 3], [usize; 3]) {
        let (mut secs, mut now) = (self.stale_secs, [0usize; 3]);
        for &(at, h) in self.stale.values() {
            secs[h as usize] += at.elapsed().as_secs_f64();
            now[h as usize] += 1;
        }
        (secs, now)
    }

    /// `id` was filled from the mapped part of its memory: read again in [`PARTIAL_EVERY`] presents,
    /// sooner when its memory is reported written (a page mapped there is reported as a write).
    /// `held`: the bytes of its memory mapped at this fill ([`TexWatch::partial_unchanged`]).
    /// `named`: a slot names it now.
    pub fn partial(&mut self, id: u64, held: u64, named: bool) {
        if !self.of.contains_key(&id) {
            return;
        }
        self.partial_at.entry(id).or_insert((std::time::Instant::now(), named));
        self.partial_held.insert(id, held);
        self.partial_fills += 1;
        self.stale_mark(id, Stale::Partial);
        self.retry.after(id, PARTIAL_EVERY);
    }

    /// The present counter is at `now`: the refused textures whose next try is due are dirty again.
    pub fn tick(&mut self, now: u64) {
        let due = self.retry.due(now);
        for id in due.into_iter().filter(|id| self.of.contains_key(id)) {
            self.dirty.insert(id);
            if !self.hurried.remove(&id) {
                self.timer.insert(id);
            }
        }
    }

    /// `id` was filled with all of its memory there: if it had been partly filled, how long that took (counters).
    /// `timer`: this fill came at a retry due by time alone.
    pub fn partial_complete(&mut self, id: u64, timer: bool) {
        let Some((at, named)) = self.partial_at.remove(&id) else { return };
        let ms = at.elapsed().as_millis();
        let b = [50, 250, 1000, 5000].iter().position(|&l| ms < l).unwrap_or(4);
        self.partial_done[b] += 1;
        self.partial_done_timer += u64::from(timer);
        self.partial_done_named += u64::from(named);
    }

    /// Whether `id` is partly filled now.
    pub fn is_partial(&self, id: u64) -> bool {
        self.stale.get(&id).is_some_and(|&(_, h)| h == Stale::Partial)
    }

    /// Partly filled textures now that `named` says a slot names.
    pub fn partial_named_now(&self, named: impl Fn(u64) -> bool) -> usize {
        self.stale.iter().filter(|e| e.1 .1 == Stale::Partial && named(*e.0)).count()
    }

    /// Whether `id` is dirty only because its retry was due (no write reported since); forgets it.
    pub fn by_timer(&mut self, id: u64) -> bool {
        !self.timer.is_empty() && self.timer.remove(&id)
    }

    /// Whether partly filled `id` has `held` bytes of its memory mapped as at its last fill (then nothing new to
    /// read: it waits [`PARTIAL_EVERY`] presents again, counted).
    pub fn partial_unchanged(&mut self, id: u64, held: u64) -> bool {
        if self.partial_held.get(&id) != Some(&held) {
            return false;
        }
        self.partial_skipped += 1;
        self.retry.after(id, PARTIAL_EVERY);
        true
    }

    /// The refill of `id` was refused or failed for a cause that can pass: it is tried again
    /// later (`backoff`: after 1, 2, 4 ... 64 presents). The tries that failed so far; 0 for a
    /// texture that is not watched (nothing brings it back).
    pub fn refused(&mut self, id: u64) -> u32 {
        if !self.of.contains_key(&id) {
            return 0;
        }
        self.put_off.0 += 1;
        self.retry.failed(id)
    }

    /// `id` was filled: no retry is owed. The tries that had failed before, if any.
    pub fn filled(&mut self, id: u64) -> Option<u32> {
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.hurried.remove(&id);
        let tries = self.retry.done(id)?;
        self.put_off.2 += 1;
        Some(tries)
    }

    /// Textures waiting for another try.
    pub fn refused_now(&self) -> usize {
        self.retry.len()
    }

    /// Ranges (CPU address, length) were written. `locate(addr)` gives the backing address of a
    /// CPU address and the bytes that follow it in the same piece. Returns textures newly dirty.
    pub fn written(&mut self, ranges: &[(u64, u64)], locate: impl Fn(u64) -> Option<(u64, u64)>) -> usize {
        self.written_notify(ranges, locate, |_| {})
    }

    /// Same as [`Self::written`], invoking `on_dirty(id)` for every watched texture touched by
    /// `ranges` (used by `#486` to invalidate per-`id` hot-asset activation scores on overwrite).
    pub fn written_notify(
        &mut self,
        ranges: &[(u64, u64)],
        locate: impl Fn(u64) -> Option<(u64, u64)>,
        mut on_dirty: impl FnMut(u64),
    ) -> usize {
        let before = self.dirty.len();
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            self.reports.0 += 1;
            for p in pages(start, len) {
                if let Some(v) = self.by_title.get(&p) {
                    for &id in v {
                        self.dirty.insert(id);
                        on_dirty(id);
                    }
                    if !self.timer.is_empty() {
                        for id in v {
                            self.timer.remove(id);
                        }
                    }
                }
            }
            if self.by_dev.is_empty() {
                continue;
            }
            let by_title = self.dirty.len();
            let mut at = start;
            while at < start + len {
                let Some((dev, remaining)) = locate(at) else {
                    // Not umem memory: on to the next page.
                    at = (at / PAGE + 1) * PAGE;
                    continue;
                };
                let n = remaining.max(1).min(start + len - at);
                for p in pages(dev, n) {
                    if let Some(v) = self.by_dev.get(&p) {
                        for &id in v {
                            self.dirty.insert(id);
                            on_dirty(id);
                        }
                        if !self.timer.is_empty() {
                            for id in v {
                                self.timer.remove(id);
                            }
                        }
                    }
                }
                at += n;
            }
            self.reports.2 += (self.dirty.len() - by_title) as u64;
        }
        let n = self.dirty.len() - before;
        self.reports.1 += n as u64;
        n
    }

    /// The textures to fill now. One refused within this present waits for its next try (written
    /// again meanwhile: that try comes with the next present at the latest).
    pub fn take_dirty(&mut self) -> Vec<u64> {
        let all = std::mem::take(&mut self.dirty);
        if self.retry.is_empty() {
            return all.into_iter().collect();
        }
        let mut out = Vec::with_capacity(all.len());
        for id in all {
            if self.retry.waits(id) {
                self.retry.hurry(id);
                self.hurried.insert(id);
                self.put_off.1 += 1;
            } else {
                out.push(id);
            }
        }
        out
    }

    /// Wakes a deferred dirty texture when a descriptor slot names it or a copy reads it.
    pub fn wake_deferred(&mut self, id: u64) -> bool {
        if self.deferred.remove(&id) {
            self.dirty.insert(id);
            true
        } else {
            false
        }
    }

    fn sync_placed_frame(&mut self, frame_no: u64) {
        if self.placed_frame != frame_no {
            self.placed_frame = frame_no;
            self.placed_index_made = 0;
            self.placed_index_us = 0;
            self.tail_fallbacks_made = 0;
        }
    }

    /// Returns `true` when `addr` falls within one of the current `Execute`'s bound root-table windows.
    #[inline]
    pub fn is_active_root_addr(&self, addr: u64) -> bool {
        let idx = self.active_root_ranges.partition_point(|&(s, _)| s <= addr);
        idx > 0 && addr < self.active_root_ranges[idx - 1].1
    }

    /// Whether speculative `index_slots` placed-image creation has reached its per-present budget
    /// (`>= INDEX_PLACED_MAX_COUNT` images or `>= INDEX_PLACED_MAX_US` us in `frame_no`).
    pub fn index_placed_over_budget(&mut self, frame_no: u64) -> bool {
        self.sync_placed_frame(frame_no);
        self.placed_index_made >= INDEX_PLACED_MAX_COUNT || self.placed_index_us >= INDEX_PLACED_MAX_US
    }

    /// Read-only budget check accounting for extra priority headroom when `addr` belongs to a root
    /// descriptor table bound by the current `Execute`'s active draws/dispatches (#210, #233).
    ///
    /// Returns `false` when `self.placed_frame != frame_no` (new present resets budget).
    #[inline]
    pub fn is_index_placed_over_budget_for(&self, frame_no: u64, addr: u64) -> bool {
        if self.placed_frame != frame_no {
            return false;
        }
        if self.placed_index_made < INDEX_PLACED_MAX_COUNT && self.placed_index_us < INDEX_PLACED_MAX_US {
            return false;
        }
        if self.is_active_root_addr(addr) {
            return self.placed_index_made >= INDEX_PLACED_MAX_COUNT + ACTIVE_DRAW_PLACED_BONUS_COUNT
                || self.placed_index_us >= INDEX_PLACED_MAX_US + ACTIVE_DRAW_PLACED_BONUS_US;
        }
        true
    }

    /// Budget check accounting for extra priority headroom when `addr` belongs to a root descriptor
    /// table bound by the current `Execute`'s active draws/dispatches (#210).
    pub fn index_placed_over_budget_for(&mut self, frame_no: u64, addr: u64) -> bool {
        self.sync_placed_frame(frame_no);
        self.is_index_placed_over_budget_for(frame_no, addr)
    }

    /// Records one speculative `index_slots` placed-image creation taking `us` microseconds in
    /// `frame_no`.
    pub fn index_placed_record(&mut self, frame_no: u64, us: u64) {
        self.sync_placed_frame(frame_no);
        self.placed_index_made += 1;
        self.placed_index_us = self.placed_index_us.saturating_add(us);
    }

    /// Read-only [`Self::index_placed_over_time_budget_for`] for parallel workers and Stage 1
    /// purity checks (#233).
    #[inline]
    pub fn is_index_placed_over_time_budget_for(&self, frame_no: u64, addr: u64) -> bool {
        if self.placed_frame != frame_no {
            return false;
        }
        self.placed_index_us >= INDEX_PLACED_MAX_US
            && (!self.is_active_root_addr(addr) || self.placed_index_us >= INDEX_PLACED_MAX_US + ACTIVE_DRAW_PLACED_BONUS_US)
    }

    /// [`Self::index_placed_over_budget_for`] for a tiny texture (`placed::is_tiny_placed`): the
    /// time budget only, with the same active-root headroom.
    // INVARIANT (#233): the count budget never refuses a tiny texture.
    pub fn index_placed_over_time_budget_for(&mut self, frame_no: u64, addr: u64) -> bool {
        self.sync_placed_frame(frame_no);
        self.is_index_placed_over_time_budget_for(frame_no, addr)
    }

    /// Charges one tiny texture's creation: its time, not a count (#233).
    pub fn index_placed_record_tiny(&mut self, frame_no: u64, us: u64) {
        self.sync_placed_frame(frame_no);
        self.placed_index_us = self.placed_index_us.saturating_add(us);
    }

    /// Read-only [`Self::can_make_tail_fallback`] for parallel workers and Stage 1 purity checks (#233).
    #[inline]
    pub fn can_make_tail_fallback_ro(&self, frame_no: u64) -> bool {
        self.placed_frame != frame_no || self.tail_fallbacks_made < INDEX_TAIL_FALLBACK_MAX
    }

    /// Whether another `<= 64 KiB` tail-mip fallback image may be created in `frame_no` (#210).
    pub fn can_make_tail_fallback(&mut self, frame_no: u64) -> bool {
        self.sync_placed_frame(frame_no);
        self.can_make_tail_fallback_ro(frame_no)
    }

    /// Records creation of one `<= 64 KiB` tail-mip fallback image in `frame_no` (#210).
    pub fn record_tail_fallback(&mut self, frame_no: u64) {
        self.sync_placed_frame(frame_no);
        self.tail_fallbacks_made += 1;
    }

    /// Whether pre-`Execute` `ViewEntry` prewarm still has budget in `frame_no` (#210).
    pub fn prewarm_under_budget(&mut self, frame_no: u64) -> bool {
        if self.prewarm_frame != frame_no {
            self.prewarm_frame = frame_no;
            self.prewarm_made = 0;
            self.prewarm_us = 0;
        }
        self.prewarm_made < PREWARM_PLACED_MAX_COUNT && self.prewarm_us < PREWARM_PLACED_MAX_US
    }

    /// Charges `us` microseconds against the pre-`Execute` `ViewEntry` prewarm budget (#210).
    pub fn prewarm_record(&mut self, frame_no: u64, us: u64) {
        if self.prewarm_frame != frame_no {
            self.prewarm_frame = frame_no;
            self.prewarm_made = 0;
            self.prewarm_us = 0;
        }
        self.prewarm_made += 1;
        self.prewarm_us = self.prewarm_us.saturating_add(us);
    }

    /// Resets per-present refresh budget counters when `frame_no` advances and promotes any
    /// per-frame coalesced refreshes queued in `next_frame_dirty`.
    pub fn refresh_begin_frame(&mut self, frame_no: u64) {
        if self.refresh_frame != frame_no {
            self.refresh_frame = frame_no;
            self.refresh_us = 0;
            self.refresh_bytes = 0;
            if !self.next_frame_dirty.is_empty() {
                self.dirty.extend(std::mem::take(&mut self.next_frame_dirty));
            }
        }
    }

    /// Whether the per-present refresh budget (`byte_limit` / `limit_us`) is exhausted for `frame_no`.
    pub fn refresh_over_budget_with(&mut self, frame_no: u64, extra_us: u64, byte_limit: u64, limit_us: u64) -> bool {
        self.refresh_begin_frame(frame_no);
        self.refresh_us.saturating_add(extra_us) >= limit_us || self.refresh_bytes >= byte_limit
    }

    /// Whether the per-present `VKB_REFRESH_MS` / `VKB_REFRESH_MB` budget is exhausted for `frame_no`.
    pub fn refresh_over_budget(&mut self, frame_no: u64, extra_us: u64) -> bool {
        let (byte_limit, limit_us) = refresh_limits();
        self.refresh_over_budget_with(frame_no, extra_us, byte_limit, limit_us)
    }

    /// Charges `us` microseconds and `bytes` against the per-present refresh budget for `frame_no`.
    pub fn refresh_record(&mut self, frame_no: u64, us: u64, bytes: u64) {
        self.refresh_begin_frame(frame_no);
        self.refresh_us = self.refresh_us.saturating_add(us);
        self.refresh_bytes = self.refresh_bytes.saturating_add(bytes);
    }

    /// Queues an `UNDEFINED -> resting_layout(opt_layout)` layout transition for `image` in the active setup batch.
    pub fn queue_img_barrier(&mut self, image: vk::Image, range: vk::ImageSubresourceRange, opt_layout: bool) {
        self.pending_img_barriers.push((image, range, opt_layout));
    }

    /// Removes `image` from `pending_img_barriers` after `vkTransitionImageLayoutEXT` completes
    /// its `UNDEFINED -> GENERAL` transition on the host (#224).
    ///
    /// Returns `true` if a pending barrier was removed.
    pub fn cancel_img_barrier(&mut self, image: vk::Image) -> bool {
        let before = self.pending_img_barriers.len();
        self.pending_img_barriers.retain(|(im, _, _)| *im != image);
        self.pending_img_barriers.len() != before
    }

    /// Queues a whole-image zero clear for `image` in the active setup batch (after its barrier).
    pub fn queue_img_clear(&mut self, image: vk::Image, range: vk::ImageSubresourceRange, is_depth: bool, opt_layout: bool) {
        self.pending_img_clears.push((image, range, is_depth, opt_layout));
    }

    /// Returns true if any setup image layout transitions or clears are queued.
    pub fn has_pending_img_setup(&self) -> bool {
        !self.pending_img_barriers.is_empty() || !self.pending_img_clears.is_empty()
    }

    /// Takes all queued setup image layout transitions and clears.
    pub fn take_pending_img_setup(&mut self) -> ImgSetup {
        (std::mem::take(&mut self.pending_img_barriers), std::mem::take(&mut self.pending_img_clears))
    }

    /// Hands the guard requests to the PE side.
    pub fn publish(&mut self) {
        if self.outbox.is_empty() {
            return;
        }
        umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()).append(&mut self.outbox);
    }
}

/// Parses a `WRITTEN` event's payload: (address u64, length u64) pairs.
pub fn parse_written(p: &[u8]) -> Vec<(u64, u64)> {
    p.as_chunks::<16>().0.iter().map(|c| (u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_at_the_title_address_marks_the_texture() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000), vec![]);
        w.add(8, (0x20_0000, 0x1000), vec![]);
        assert_eq!(w.written(&[(0x11_0010, 4)], |_| None), 1);
        assert_eq!(w.take_dirty(), vec![7]);
        assert_eq!(w.written(&[(0x30_0000, 4)], |_| None), 0);
    }

    #[test]
    fn a_write_through_another_view_marks_the_texture_by_backing_address() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0xdead_0000, 0x1_0000)]);
        // The pool window at 0x9000_0000 shows the same pages.
        let locate = |a: u64| (0x9000_0000..0x9001_0000).contains(&a).then(|| (0xdead_0000 + (a - 0x9000_0000), 0x9001_0000 - a));
        assert_eq!(w.written(&[(0x9000_8000, 0x100)], locate), 1);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn removed_textures_are_not_marked_and_are_unguarded() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.written(&[(0x10_0000, 1)], |_| None);
        w.remove(1);
        assert!(w.dirty.is_empty());
        assert_eq!(w.written(&[(0x10_0000, 1)], |_| Some((0x5000_0000, 0x1_0000))), 0);
        assert_eq!(w.outbox, vec![(0x10_0000, 0x1_0000), (0x10_0000, 0x1_0000 | UNGUARD)]);
    }

    #[test]
    fn device_ranges_follow_a_refill() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.set_dev(1, vec![(0x6000_0000, 0x1_0000)]);
        let at = |d: u64| move |_a: u64| Some((d, 0x1_0000));
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x5000_0000)), 0);
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x6000_0000)), 1);
    }

    /// Audit A1: a refused refill is not dropped; it comes back by itself, later each time, and
    /// a write report does not bring it back more than once a present.
    #[test]
    fn a_refused_refill_stays_on_the_list_and_is_tried_again() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 1);
        // The same present: written again (every Execute asks), not tried again.
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        assert!(w.dirty.is_empty(), "a waiting texture must not keep the dirty set non-empty");
        // The next present: tried again without any report.
        w.tick(1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 2);
        w.tick(2);
        assert!(w.take_dirty().is_empty());
        w.tick(3);
        assert_eq!(w.take_dirty(), vec![1]);
        // Filled at last: no further try, and counted.
        assert_eq!(w.filled(1), Some(2));
        w.tick(100);
        assert!(w.take_dirty().is_empty());
        assert_eq!(w.put_off, (2, 1, 1));
        assert_eq!(w.refused_now(), 0);
    }

    #[test]
    fn a_write_report_brings_a_long_wait_to_the_next_present() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        for _ in 0..7 {
            w.refused(1);
        }
        w.tick(1);
        assert!(w.take_dirty().is_empty());
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(2);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn a_removed_or_unwatched_texture_owes_no_retry() {
        let mut w = TexWatch::default();
        assert_eq!(w.refused(9), 0);
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.refused(1);
        w.remove(1);
        w.tick(10);
        assert!(w.take_dirty().is_empty() && w.refused_now() == 0);
        assert_eq!(w.filled(1), None);
    }

    /// A partly filled texture comes back after PARTIAL_EVERY presents, at once when written, and a
    /// full fill ends its stale time.
    #[test]
    fn a_partly_filled_texture_is_read_again_later_or_when_written() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.partial(1, 0x8000, false);
        w.tick(PARTIAL_EVERY - 1);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(w.by_timer(1) && w.partial_unchanged(1, 0x8000) && !w.partial_unchanged(1, 0x1_0000));
        w.partial(1, 0x8000, false);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY + 1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(!w.by_timer(1), "brought by a write, not by the timer");
        assert_eq!(w.stale_report().1, [0, 0, 1]);
        w.filled(1);
        assert_eq!(w.stale_report().1, [0, 0, 0]);
        assert_eq!(w.partial_fills, 2);
    }

    #[test]
    fn payload_round_trip() {
        let mut p = vec![];
        for (a, n) in [(1u64, 2u64), (0x7fff_0000, 0x1_0000)] {
            p.extend_from_slice(&a.to_le_bytes());
            p.extend_from_slice(&n.to_le_bytes());
        }
        assert_eq!(parse_written(&p), vec![(1, 2), (0x7fff_0000, 0x1_0000)]);
    }

    #[test]
    fn deferred_wakes_and_clears_on_remove() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.add(2, (0x20_0000, 0x1_0000), vec![]);
        w.deferred.insert(1);
        w.deferred.insert(2);
        w.forced.insert(2);
        assert!(w.wake_deferred(1));
        assert!(!w.wake_deferred(1));
        assert_eq!(w.take_dirty(), vec![1]);
        w.remove(2);
        assert!(!w.deferred.contains(&2));
        assert!(!w.forced.contains(&2));
    }

    #[test]
    fn pending_img_barriers_and_clears_batch_and_drain() {
        use vk::Handle;
        let mut w = TexWatch::default();
        let r1 = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let r2 = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH).level_count(2).layer_count(1);
        w.queue_img_barrier(vk::Image::from_raw(10), r1, false);
        w.queue_img_barrier(vk::Image::from_raw(20), r2, false);
        w.queue_img_clear(vk::Image::from_raw(20), r2, true, false);
        let (barriers, clears) = w.take_pending_img_setup();
        assert_eq!(barriers.len(), 2);
        assert_eq!(barriers[0].0.as_raw(), 10);
        assert_eq!(barriers[1].0.as_raw(), 20);
        assert_eq!(clears.len(), 1);
        assert_eq!((clears[0].0.as_raw(), clears[0].2), (20, true));
        let (barriers2, clears2) = w.take_pending_img_setup();
        assert!(barriers2.is_empty() && clears2.is_empty());
    }

    #[test]
    fn refresh_budget_gates_speculative_and_resets_per_frame() {
        let mut w = TexWatch::default();
        let bytes_cap = 64 << 20;
        let us_cap = 4_000;
        assert!(!w.refresh_over_budget_with(1, 0, bytes_cap, us_cap));
        w.refresh_record(1, 1_500, 32 << 20);
        assert!(!w.refresh_over_budget_with(1, 1_000, bytes_cap, us_cap));
        assert!(w.refresh_over_budget_with(1, 2_500, bytes_cap, us_cap));
        w.refresh_record(1, 500, 32 << 20);
        assert!(w.refresh_over_budget_with(1, 0, bytes_cap, us_cap));
        assert!(!w.refresh_over_budget_with(2, 0, bytes_cap, us_cap));
        assert_eq!((w.refresh_frame, w.refresh_us, w.refresh_bytes), (2, 0, 0));
    }

    #[test]
    fn forced_bypass_and_dirty_tracking_for_speculative_first_fill() {
        let mut w = TexWatch::default();
        let bytes_cap = 1024;
        let us_cap = 100;
        w.refresh_record(5, 100, 1024);
        assert!(w.refresh_over_budget_with(5, 0, bytes_cap, us_cap));
        w.add(10, (0x1000, 0x1000), vec![]);
        w.dirty.insert(10);
        assert!(!w.forced.contains(&10));
        assert!(w.dirty.contains(&10));
        w.forced.insert(10);
        assert!(w.forced.remove(&10));
        assert!(!w.forced.contains(&10));
    }

    #[test]
    fn next_frame_dirty_coalesces_until_frame_advances() {
        let mut w = TexWatch::default();
        w.refresh_begin_frame(10);
        w.next_frame_dirty.insert(42);
        // Repeating refresh_begin_frame within frame 10 must keep 42 out of dirty.
        w.refresh_begin_frame(10);
        assert!(w.dirty.is_empty());
        assert!(w.next_frame_dirty.contains(&42));
        // Advancing to frame 11 promotes 42 back into dirty once.
        w.refresh_begin_frame(11);
        assert!(w.dirty.contains(&42));
        assert!(w.next_frame_dirty.is_empty());
    }

    #[test]
    fn texwatch_cancel_img_barrier_removes_only_target_image() {
        use vk::Handle;
        let mut w = TexWatch::default();
        let r = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        w.queue_img_barrier(vk::Image::from_raw(10), r, false);
        w.queue_img_barrier(vk::Image::from_raw(20), r, false);
        assert!(w.cancel_img_barrier(vk::Image::from_raw(10)));
        assert!(!w.cancel_img_barrier(vk::Image::from_raw(10)));
        let (barriers, _) = w.take_pending_img_setup();
        assert_eq!(barriers.len(), 1);
        assert_eq!(barriers[0].0.as_raw(), 20);
    }

    #[test]
    fn ids_in_title_ranges_matches_overlapping_watched_textures_deduped_231() {
        let mut w = TexWatch::default();
        w.add(10, (0x10_0000, 2 * PAGE), vec![]);
        w.add(20, (0x11_0000, PAGE), vec![]);
        w.add(30, (0x40_0000, PAGE), vec![]);
        let mut got = w.ids_in_title_ranges(&[(0x10_0000, 2 * PAGE), (0x11_0000, PAGE)]);
        got.sort_unstable();
        assert_eq!(got, vec![10, 20]);
        assert!(w.ids_in_title_ranges(&[(0x20_0000, PAGE)]).is_empty());
    }

    #[test]
    fn title_written_dirty_range_invalidates_placed_heat_486() {
        let mut w = TexWatch::default();
        let mut hot = crate::hotasset::HotAssets::default();
        let id_hit = 0x8000_0000_0000_0010u64;
        let id_other = 0x8000_0000_0000_0020u64;
        w.add(id_hit, (0x10_0000, PAGE), vec![]);
        w.add(id_other, (0x40_0000, PAGE), vec![]);
        for f in 1..=4 {
            hot.record_activation(id_hit, f);
            hot.record_activation(id_other, f);
        }
        assert!(hot.is_hot(id_hit) && hot.is_hot(id_other));

        w.written_notify(&[(0x10_0000, PAGE)], |_| None, |id| hot.invalidate_id(id));
        assert_eq!(hot.score_of(id_hit), 0, "overwritten placed texture must reset heat");
        assert!(hot.is_hot(id_other), "unrelated placed texture must keep heat");
    }
}

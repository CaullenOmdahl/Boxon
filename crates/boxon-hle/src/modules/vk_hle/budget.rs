//! Guest-only memory accounting for `XMemGetWorkingSetStatistics` (#223).
//!
//! `xmem` reports a title how much of its console memory budget it has used
//! (`title_used`, `gpu_optimal_used`). Those figures must be what the *title*
//! committed, never what the host process holds (Boxon's own heaps, Vulkan
//! driver memory, shader and pipeline caches, DirectStorage workers all live
//! in the same process and add gigabytes): a title that budgets streaming
//! against `used` versus `limit` would otherwise decide it is over budget and
//! evict or refuse loads.
//!
//! # Ownership and threading
//!
//! One process-wide [`Budget`] ([`global`]). Two byte counters, one per
//! bandwidth [`Class`], are atomics read lock-free by the statistics call.
//! They are only changed with the interval map's mutex held, so a reader never
//! sees a counter that disagrees with a completed operation by more than the
//! operation in flight, and the counters never underflow (all subtraction is
//! saturating, and nothing is subtracted that was not added: removals come out
//! of the map of what was committed).
//!
//! # What is counted, and where (one accounting point per byte)
//!
//! - Virtual memory: a *commit* of the title's ([`Budget::commit`]) counts the
//!   bytes of its range not already counted (recommitting is free, as on the
//!   host); [`Budget::decommit`] and [`Budget::release`] uncount exactly the
//!   committed bytes inside the range, so a partial decommit leaves the rest
//!   counted. Ranges are kept at 4 KiB granularity (the host page).
//! - Heap blocks (`XMemAlloc` of a cacheable heap type): the requested size,
//!   counted at allocation, uncounted at free ([`Budget::add`] / [`Budget::sub`]).
//! - Physical pages: counted when *allocated* (`XMemAllocatePhysicalPages`),
//!   uncounted when freed. Mapping a page into a reservation
//!   (`XMemMapPhysicalPages`, its scatter form) counts nothing: the page is
//!   already counted, and counting both would charge it twice.
//! - `XMemTransferMemory` moves part of the *limit* to the system and changes
//!   no use.
//!
//! Memory the title obtains by other means (its own `VirtualAlloc`, the CRT
//! heap) is not seen here and not counted.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use boxon_gpu_vk::console::Console;

/// The host page: the granularity committed ranges are kept at.
const GRANULE: usize = 4096;

/// A console bandwidth class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    /// The fast range (Series X: 10 GiB), reported as `gpu_optimal_used`.
    GpuOptimal,
    /// Everything else.
    Standard,
}

/// The class memory belongs to on `console`.
///
/// Series S has a single range, so everything is [`Class::Standard`] there
/// (its GPU-optimal limit is 0: any use reported there would read as over
/// budget). On Series X, memory the GPU reaches (graphics and physical
/// memory types, protections with the console's GPU access bits) is
/// [`Class::GpuOptimal`]; CPU-only memory is standard.
// shortcut: the console's own class is the title's choice of an
// `XMemAllocatePhysicalPages` / `XMemVirtualAlloc` attribute that is not
// decoded here; GPU reachability stands in for it. The split moves use
// between the two reported figures only, never `title_used`. A GPU-optimal
// total past its limit is not spilled into standard.
pub(crate) fn class_for(console: Console, gpu_reachable: bool) -> Class {
    if console == Console::SeriesX && gpu_reachable { Class::GpuOptimal } else { Class::Standard }
}

/// Ranges taken out by [`Budget::decommit`] / [`Budget::release`]; hand back
/// to [`Budget::restore`] if the host refused the operation.
#[derive(Debug, Default)]
pub(crate) struct Removed {
    reservation: Option<(usize, usize)>,
    ranges: Vec<(usize, usize, Class)>,
}

#[derive(Default)]
struct Ranges {
    /// Committed ranges `start -> (end, class)`, disjoint.
    committed: BTreeMap<usize, (usize, Class)>,
    /// Reservations `base -> len`, to bound a release.
    reserved: BTreeMap<usize, usize>,
}

/// See the module docs.
pub(crate) struct Budget {
    ranges: Mutex<Ranges>,
    gpu_optimal: AtomicUsize,
    standard: AtomicUsize,
}

fn granule_range(at: usize, len: usize) -> Option<(usize, usize)> {
    let end = at.checked_add(len)?;
    let (start, end) = (at & !(GRANULE - 1), end.checked_next_multiple_of(GRANULE)?);
    (start < end).then_some((start, end))
}

impl Ranges {
    /// Committed pieces overlapping `[start, end)`, as stored.
    fn overlapping(&self, start: usize, end: usize) -> Vec<(usize, usize, Class)> {
        let before = self.committed.range(..start).next_back().filter(|(_, (e, _))| *e > start);
        before
            .into_iter()
            .chain(self.committed.range(start..end))
            .map(|(&s, &(e, c))| (s, e, c))
            .collect()
    }
}

impl Budget {
    pub(crate) const fn new() -> Self {
        Budget {
            ranges: Mutex::new(Ranges { committed: BTreeMap::new(), reserved: BTreeMap::new() }),
            gpu_optimal: AtomicUsize::new(0),
            standard: AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Ranges> {
        self.ranges.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn counter(&self, class: Class) -> &AtomicUsize {
        match class {
            Class::GpuOptimal => &self.gpu_optimal,
            Class::Standard => &self.standard,
        }
    }

    /// Counts `bytes` of `class` (heap blocks, physical pages).
    pub(crate) fn add(&self, class: Class, bytes: usize) {
        let _guard = self.lock();
        let _ = self.counter(class).fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| Some(u.saturating_add(bytes)));
    }

    /// Uncounts `bytes` of `class`; saturates at 0.
    pub(crate) fn sub(&self, class: Class, bytes: usize) {
        let _guard = self.lock();
        let _ = self.counter(class).fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| Some(u.saturating_sub(bytes)));
    }

    /// Notes a reservation `[base, base + len)`, so a later release knows its extent.
    pub(crate) fn reserve(&self, base: usize, len: usize) {
        if len > 0 {
            self.lock().reserved.insert(base, len);
        }
    }

    /// Counts the part of `[at, at + len)` not already counted as committed.
    pub(crate) fn commit(&self, at: usize, len: usize, class: Class) {
        let Some((start, end)) = granule_range(at, len) else { return };
        let mut ranges = self.lock();
        self.commit_locked(&mut ranges, start, end, class);
    }

    fn commit_locked(&self, ranges: &mut Ranges, start: usize, end: usize, class: Class) {
        let mut at = start;
        let mut gaps = Vec::new();
        for (s, e, _) in ranges.overlapping(start, end) {
            if s > at {
                gaps.push((at, s));
            }
            at = at.max(e);
        }
        if at < end {
            gaps.push((at, end));
        }
        for (s, e) in gaps {
            ranges.committed.insert(s, (e, class));
            let _ = self.counter(class).fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| Some(u.saturating_add(e - s)));
        }
    }

    /// Uncounts the committed bytes inside `[at, at + len)`; a range inside a
    /// larger committed one splits it. `len == 0` means the rest of the
    /// reservation holding `at` (as the host's whole-reservation decommit).
    pub(crate) fn decommit(&self, at: usize, len: usize) -> Removed {
        let mut ranges = self.lock();
        let len = if len == 0 {
            ranges.reserved.range(..=at).next_back().filter(|(b, l)| at < **b + **l).map_or(0, |(b, l)| *b + *l - at)
        } else {
            len
        };
        let Some((start, end)) = granule_range(at, len) else { return Removed::default() };
        Removed { reservation: None, ranges: self.remove_locked(&mut ranges, start, end) }
    }

    /// Forgets the reservation based at `base` and uncounts all it committed.
    pub(crate) fn release(&self, base: usize) -> Removed {
        let mut ranges = self.lock();
        let Some(len) = ranges.reserved.remove(&base) else { return Removed::default() };
        let removed = granule_range(base, len).map(|(s, e)| self.remove_locked(&mut ranges, s, e)).unwrap_or_default();
        Removed { reservation: Some((base, len)), ranges: removed }
    }

    fn remove_locked(&self, ranges: &mut Ranges, start: usize, end: usize) -> Vec<(usize, usize, Class)> {
        let mut out = Vec::new();
        for (s, e, class) in ranges.overlapping(start, end) {
            ranges.committed.remove(&s);
            if s < start {
                ranges.committed.insert(s, (start, class));
            }
            if e > end {
                ranges.committed.insert(end, (e, class));
            }
            let (cs, ce) = (s.max(start), e.min(end));
            let _ = self.counter(class).fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| Some(u.saturating_sub(ce - cs)));
            out.push((cs, ce, class));
        }
        out
    }

    /// Puts back what a refused host operation did not take.
    pub(crate) fn restore(&self, removed: Removed) {
        let mut ranges = self.lock();
        if let Some((base, len)) = removed.reservation {
            ranges.reserved.entry(base).or_insert(len);
        }
        for (s, e, class) in removed.ranges {
            self.commit_locked(&mut ranges, s, e, class);
        }
    }

    /// (GPU-optimal, standard) bytes the title has committed.
    pub(crate) fn used(&self) -> (usize, usize) {
        (self.gpu_optimal.load(Ordering::Relaxed), self.standard.load(Ordering::Relaxed))
    }
}

/// The process-wide budget.
///
/// Under test each thread has a budget of its own (the tests of `xmem` run
/// in parallel in one process and read exact figures); a free on another
/// thread than its allocation then finds nothing to uncount, which is
/// harmless there (saturating, ignored).
pub(crate) fn global() -> &'static Budget {
    #[cfg(test)]
    {
        thread_local! {
            static LOCAL: &'static Budget = Box::leak(Box::new(Budget::new()));
        }
        LOCAL.with(|b| *b)
    }
    #[cfg(not(test))]
    {
        static GLOBAL: Budget = Budget::new();
        &GLOBAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: usize = 1024;
    const BASE: usize = 0x10_0000_0000;

    #[test]
    fn classes_follow_console_and_gpu_reach() {
        assert_eq!(class_for(Console::SeriesS, true), Class::Standard);
        assert_eq!(class_for(Console::SeriesX, true), Class::GpuOptimal);
        assert_eq!(class_for(Console::SeriesX, false), Class::Standard);
    }

    #[test]
    fn commit_counts_once_and_release_returns_to_zero() {
        let b = Budget::new();
        b.reserve(BASE, 1 << 20);
        b.commit(BASE, 256 * KIB, Class::GpuOptimal);
        b.commit(BASE + 128 * KIB, 256 * KIB, Class::GpuOptimal); // overlaps 128 KiB
        assert_eq!(b.used(), (384 * KIB, 0));
        b.commit(BASE + (512 * KIB), 100, Class::Standard); // one 4 KiB page
        assert_eq!(b.used(), (384 * KIB, 4 * KIB));
        let _ = b.release(BASE);
        assert_eq!(b.used(), (0, 0));
        assert!(b.release(BASE).ranges.is_empty(), "a second release finds nothing");
        assert_eq!(b.used(), (0, 0));
    }

    #[test]
    fn partial_decommit_splits_and_leaves_the_rest_counted() {
        let b = Budget::new();
        b.reserve(BASE, 1 << 20);
        b.commit(BASE, 1 << 20, Class::Standard);
        // Middle 256 KiB out: head and tail stay.
        let _ = b.decommit(BASE + 256 * KIB, 256 * KIB);
        assert_eq!(b.used(), (0, 768 * KIB));
        // Decommitting it again, or a range reaching into it, removes only what was there.
        let _ = b.decommit(BASE + 256 * KIB, 256 * KIB);
        let _ = b.decommit(BASE + 128 * KIB, 256 * KIB); // 128 KiB of head, 128 KiB already gone
        assert_eq!(b.used(), (0, 640 * KIB));
        // Unaligned edges widen to pages: [BASE+0x200, +0x1000) touches two pages.
        let _ = b.decommit(BASE + 0x200, 0x1000);
        assert_eq!(b.used(), (0, 640 * KIB - 8 * KIB));
        // Recommit refills only the hole.
        b.commit(BASE, 1 << 20, Class::Standard);
        assert_eq!(b.used(), (0, 1 << 20));
        let _ = b.release(BASE);
        assert_eq!(b.used(), (0, 0));
    }

    #[test]
    fn decommit_keeps_each_ranges_own_class() {
        let b = Budget::new();
        b.reserve(BASE, 1 << 20);
        b.commit(BASE, 128 * KIB, Class::GpuOptimal);
        b.commit(BASE + 128 * KIB, 128 * KIB, Class::Standard);
        let _ = b.decommit(BASE + 64 * KIB, 128 * KIB); // 64 KiB of each
        assert_eq!(b.used(), (64 * KIB, 64 * KIB));
    }

    #[test]
    fn zero_length_decommit_takes_the_rest_of_the_reservation() {
        let b = Budget::new();
        b.reserve(BASE, 512 * KIB);
        b.commit(BASE, 512 * KIB, Class::Standard);
        let _ = b.decommit(BASE + 256 * KIB, 0);
        assert_eq!(b.used(), (0, 256 * KIB));
        let _ = b.decommit(BASE + (4 << 20), 0); // outside any reservation: nothing
        assert_eq!(b.used(), (0, 256 * KIB));
    }

    #[test]
    fn nothing_underflows_and_unknown_frees_are_ignored() {
        let b = Budget::new();
        b.sub(Class::Standard, 1 << 30);
        let _ = b.release(BASE);
        let _ = b.decommit(BASE, 1 << 20);
        b.add(Class::Standard, 10);
        b.sub(Class::Standard, 100);
        assert_eq!(b.used(), (0, 0));
        b.add(Class::GpuOptimal, usize::MAX);
        b.add(Class::GpuOptimal, 1);
        assert_eq!(b.used().0, usize::MAX, "saturates instead of wrapping");
        b.commit(usize::MAX - 10, 100, Class::Standard); // wraps the address space: ignored
        assert_eq!(b.used().1, 0);
    }

    #[test]
    fn heap_and_physical_counts_pair_up() {
        let b = Budget::new();
        b.add(Class::Standard, 1000);
        b.add(Class::GpuOptimal, 64 * KIB);
        b.sub(Class::Standard, 1000);
        b.sub(Class::GpuOptimal, 64 * KIB);
        assert_eq!(b.used(), (0, 0));
    }

    #[test]
    fn a_refused_host_operation_is_restored() {
        let b = Budget::new();
        b.reserve(BASE, 1 << 20);
        b.commit(BASE, 256 * KIB, Class::GpuOptimal);
        let gone = b.release(BASE);
        assert_eq!(b.used(), (0, 0));
        b.restore(gone);
        assert_eq!(b.used(), (256 * KIB, 0));
        let gone = b.decommit(BASE, 64 * KIB);
        b.restore(gone);
        assert_eq!(b.used(), (256 * KIB, 0));
        let _ = b.release(BASE); // the reservation came back too
        assert_eq!(b.used(), (0, 0));
    }

    #[test]
    fn concurrent_commit_and_release_balance() {
        let b = std::sync::Arc::new(Budget::new());
        let threads: Vec<_> = (0..8)
            .map(|t| {
                let b = b.clone();
                std::thread::spawn(move || {
                    for i in 0..200 {
                        let base = BASE + (t * 1000 + i) * (1 << 20);
                        b.reserve(base, 1 << 20);
                        b.commit(base, 1 << 20, Class::Standard);
                        let _ = b.decommit(base, 512 * KIB);
                        let _ = b.release(base);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(b.used(), (0, 0));
    }
}

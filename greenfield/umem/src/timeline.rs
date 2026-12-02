//! Title memory mapping timeline (`UMEM_TIMELINE=1`): when each 64 KiB title page entered and left
//! umem's lookup, so a reader that finds a hole (`locate` None: a page with nothing mapped) can say
//! which kind of hole it met:
//! - **never mapped so far**: no mapping ever covered the page. If one comes later, the hole is
//!   counted again as "mapped later" with the delay: the reader came before the mapping (an
//!   ordering question: ours, or the title's own).
//! - **after an unmap**: the page was mapped and is gone now (stale words or a texture read after
//!   its memory was freed), with how long ago it went and whether it is mapped again later.
//! - **mapped per the timeline**: the timeline holds the 4 KiB sub-page as mapped though the lookup
//!   had no record (a reader that raced a replacement, or a mapping ending inside the page).
//! - **left by a failed remap**: the host refused to map a page after the PE side had taken the old
//!   one away (xmem.rs `XMemMapPhysicalPages`, `map_alias`, `change`; since up-xmem-remap an unknown
//!   page refuses before anything changes and leaves no hole), told through `OP_UNVIEW` a2 bit 0
//!   ([`left_by_failed_remap`]).
//! - **null page** (below 0x10000) and **above 2^40** (the host heap, `XMemAllocDefault`, or no
//!   title address at all) are classed by address alone.
//!
//! Owner: memtimeline (the roadmap strict abort, flatva counters, blackworld holes,
//! 2026-11-29). Reason: decide for each hole kind whether it is a read before mapping, after an
//! unmap, or not title memory. Removal: when those kinds are explained and fixed or turned into
//! notes with the reason (loud-fail.md, memory-timeline learnings); the module goes then.
//!
//! Cost: nothing when off (one relaxed load of a once-read flag per call). On: the mapping side
//! (`mapped`/`unmapped`, under umem's state lock, title mapping threads and the remapper) updates
//! one hash entry per 64 KiB page under this module's own lock; a reader (`hole`, renderer, descjob
//! helpers) does one lookup and at most one insert. Lines go through `crate::warn` (vkback-unix:
//! its log writer thread, rule 31), the first [`SAMPLES`] per kind and class; the rest is counted
//! and summed up in the stats line ([`summary`]). Memory: about 40 bytes per page ever mapped
//! (50 GiB of title addresses: ~30 MB).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const PAGE_SHIFT: u32 = 16;
const SUB_SHIFT: u32 = 12;
/// Lines in full per kind and class (and per kind for "mapped later").
pub const SAMPLES: u32 = 8;
/// Pending holes (pages read as holes and not mapped since) kept; more are counted as dropped.
const PENDING_MAX: usize = 1 << 18;
/// Delay buckets: below 1 ms, 10 ms, 100 ms, 1 s, 10 s, and longer.
const BUCKET_NS: [u64; 5] = [1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 10_000_000_000];
const BUCKETS: usize = BUCKET_NS.len() + 1;
const BUCKET_NAMES: [&str; BUCKETS] = ["<1ms", "<10ms", "<100ms", "<1s", "<10s", ">=10s"];

/// The classes of a hole at the time it is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Never = 0,
    AfterUnmap = 1,
    MappedNow = 2,
    NullPage = 3,
    Above40 = 4,
    FailedRemap = 5,
}
const CLASSES: usize = 6;
const CLASS_NAMES: [&str; CLASSES] = ["never mapped so far", "after an unmap", "mapped per the timeline (race or partial page)", "null page", "above 2^40 (not umem's range)", "left by a failed remap"];

/// `UMEM_TIMELINE` as read once.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UMEM_TIMELINE").is_ok_and(|v| v.trim() != "0" && !v.trim().is_empty()))
}

#[derive(Clone, Copy, Default)]
struct Page {
    /// 4 KiB sub-pages mapped now.
    mask: u16,
    maps: u32,
    unmaps: u32,
    /// Last time a sub-page of it was entered / left (ns, CLOCK_MONOTONIC).
    mapped: u64,
    unmapped: u64,
    /// A failed remap left it unmapped at this time (0: not since it was last mapped).
    failed: u64,
}

#[derive(Default)]
struct Kind {
    name: &'static str,
    class: [u64; CLASSES],
    logged: [u32; CLASSES],
    /// After an unmap: how long ago the page went.
    gone_ago: [u64; BUCKETS],
    /// Holes that were never mapped when read and got mapped later: the delay.
    later: [u64; BUCKETS],
    /// Holes after an unmap (or a failed remap) whose page got mapped again: the delay.
    again: [u64; BUCKETS],
    logged_later: u32,
    /// Hits at the last summary.
    seen: u64,
}

impl Kind {
    fn hits(&self) -> u64 {
        self.class.iter().sum()
    }
}

#[derive(Default)]
struct Tl {
    pages: HashMap<u64, Page>,
    /// page -> (kind index, class, first read ns) of holes not mapped since.
    pending: HashMap<u64, Vec<(u8, Class, u64)>>,
    pending_dropped: u64,
    kinds: Vec<Kind>,
}

fn tl() -> std::sync::MutexGuard<'static, Tl> {
    static T: OnceLock<Mutex<Tl>> = OnceLock::new();
    T.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

fn bucket(ns: u64) -> usize {
    BUCKET_NS.iter().position(|&b| ns < b).unwrap_or(BUCKETS - 1)
}

fn ms(ns: u64) -> String {
    format!("{:.1} ms", ns as f64 / 1e6)
}

/// The 4 KiB sub-pages of page `p` that `[start, end)` covers.
fn sub_mask(p: u64, start: u64, end: u64) -> u16 {
    let base = p << PAGE_SHIFT;
    let lo = (start.max(base) - base) >> SUB_SHIFT;
    let hi = (end.min(base + (1 << PAGE_SHIFT)) - base).div_ceil(1 << SUB_SHIFT);
    let mut m = 0u16;
    for i in lo..hi {
        m |= 1 << i;
    }
    m
}

/// `[start, start + len)` was entered into the lookup (`Memory::insert_mapping`). A part that was
/// mapped already (a survivor of a carve entered again) changes nothing.
pub(crate) fn mapped(start: u64, len: u64) {
    if on() && len != 0 {
        mapped_at(start, len, now_ns());
    }
}

fn mapped_at(start: u64, len: u64, now: u64) {
    let end = start + len;
    let mut lines = vec![];
    {
        let mut t = tl();
        let t = &mut *t;
        for p in (start >> PAGE_SHIFT)..=((end - 1) >> PAGE_SHIFT) {
            let m = sub_mask(p, start, end);
            let e = t.pages.entry(p).or_default();
            if e.mask & m == m {
                continue;
            }
            e.mask |= m;
            e.maps += 1;
            e.mapped = now;
            e.failed = 0;
            if let Some(v) = t.pending.remove(&p) {
                for (k, class, at) in v {
                    let d = now.saturating_sub(at);
                    let kind = &mut t.kinds[k as usize];
                    if class == Class::Never {
                        kind.later[bucket(d)] += 1;
                        if kind.logged_later < SAMPLES {
                            kind.logged_later += 1;
                            lines.push(format!("umem timeline: {}: page {:#x} read as a hole (never mapped then) was mapped {} later [{}/{SAMPLES}]", kind.name, p << PAGE_SHIFT, ms(d), kind.logged_later));
                        }
                    } else {
                        kind.again[bucket(d)] += 1;
                    }
                }
            }
        }
    }
    for l in lines {
        crate::warn(&l);
    }
}

/// `[start, start + len)` left the lookup (`Memory::carve`).
pub(crate) fn unmapped(start: u64, len: u64) {
    if on() && len != 0 {
        unmapped_at(start, len, now_ns());
    }
}

fn unmapped_at(start: u64, len: u64, now: u64) {
    let end = start + len;
    let mut t = tl();
    for p in (start >> PAGE_SHIFT)..=((end - 1) >> PAGE_SHIFT) {
        let m = sub_mask(p, start, end);
        if let Some(e) = t.pages.get_mut(&p) {
            if e.mask & m != 0 {
                e.mask &= !m;
                e.unmaps += 1;
                e.unmapped = now;
            }
        }
    }
}

/// The PE side's remap of `[start, start + len)` failed after it took the old pages away: the pages
/// of it not mapped now are holes it left (until mapped again).
pub fn left_by_failed_remap(start: u64, len: u64) {
    if on() && len != 0 {
        failed_at(start, len, now_ns());
    }
}

fn failed_at(start: u64, len: u64, now: u64) {
    let end = start + len;
    let mut t = tl();
    for p in (start >> PAGE_SHIFT)..=((end - 1) >> PAGE_SHIFT) {
        let e = t.pages.entry(p).or_default();
        if e.mask != 0xffff {
            e.failed = now;
        }
    }
}

/// A reader found no mapping at `addr` (`what`: a fixed text naming the reader; one kind each).
/// Returns the hole's class and history as text for the caller's own line (empty when off).
pub fn hole(what: &'static str, addr: u64) -> String {
    if !on() {
        return String::new();
    }
    hole_at(what, addr, now_ns())
}

fn hole_at(what: &'static str, addr: u64, now: u64) -> String {
    let p = addr >> PAGE_SHIFT;
    let mut g = tl();
    let t = &mut *g;
    let k = match t.kinds.iter().position(|k| std::ptr::eq(k.name, what) || k.name == what) {
        Some(i) => i,
        None => {
            t.kinds.push(Kind { name: what, ..Default::default() });
            t.kinds.len() - 1
        }
    };
    let page = t.pages.get(&p).copied();
    let (class, text) = if addr < 0x10000 {
        (Class::NullPage, String::new())
    } else if addr >= 1 << 40 {
        (Class::Above40, String::new())
    } else {
        match page {
            None => (Class::Never, String::new()),
            Some(e) if e.mask & (1 << ((addr >> SUB_SHIFT) & 15)) != 0 => {
                (Class::MappedNow, format!(", entered {} ago, {} maps / {} unmaps", ms(now.saturating_sub(e.mapped)), e.maps, e.unmaps))
            }
            Some(e) if e.failed != 0 => (Class::FailedRemap, format!(", the remap failed {} ago ({} maps / {} unmaps)", ms(now.saturating_sub(e.failed)), e.maps, e.unmaps)),
            // Other sub-pages are (or were) mapped, never this one as far as unmaps tell.
            Some(e) if e.unmaps == 0 => (Class::Never, format!(", page partly mapped (sub-pages {:#06x})", e.mask)),
            Some(e) => {
                let ago = now.saturating_sub(e.unmapped);
                t.kinds[k].gone_ago[bucket(ago)] += 1;
                (Class::AfterUnmap, format!(", gone {} ago after {} maps / {} unmaps (last entered {} ago, sub-pages mapped now {:#06x})", ms(ago), e.maps, e.unmaps, ms(now.saturating_sub(e.mapped)), e.mask))
            }
        }
    };
    let kind = &mut t.kinds[k];
    kind.class[class as usize] += 1;
    let n = kind.class[class as usize];
    let log = kind.logged[class as usize] < SAMPLES;
    if log {
        kind.logged[class as usize] += 1;
    }
    let logged = kind.logged[class as usize];
    if matches!(class, Class::Never | Class::AfterUnmap | Class::FailedRemap) {
        if t.pending.len() < PENDING_MAX || t.pending.contains_key(&p) {
            let v = t.pending.entry(p).or_default();
            if !v.iter().any(|e| e.0 == k as u8) {
                v.push((k as u8, class, now));
            }
        } else {
            t.pending_dropped += 1;
        }
    }
    let out = format!("timeline: {}{text} (hit {n} of this class)", CLASS_NAMES[class as usize]);
    if log {
        let line = format!("umem timeline: {what}: {addr:#x} {out} [{logged}/{SAMPLES}]");
        drop(g);
        crate::warn(&line);
    }
    out
}

/// The counts for the stats line, cumulative per kind; None when off or when no hole came since
/// the last summary.
pub fn summary() -> Option<String> {
    if !on() {
        return None;
    }
    summary_now()
}

fn summary_now() -> Option<String> {
    let mut t = tl();
    let t = &mut *t;
    if t.kinds.iter().all(|k| k.hits() == k.seen) {
        return None;
    }
    let mut pend = vec![0u64; t.kinds.len()];
    for v in t.pending.values() {
        for e in v {
            pend[e.0 as usize] += 1;
        }
    }
    let hist = |h: &[u64; BUCKETS]| -> String {
        h.iter().zip(BUCKET_NAMES).filter(|(n, _)| **n != 0).map(|(n, b)| format!("{b} {n}")).collect::<Vec<_>>().join(" ")
    };
    let mut parts = vec![];
    for (i, k) in t.kinds.iter_mut().enumerate() {
        k.seen = k.hits();
        let classes: Vec<String> = k.class.iter().zip(CLASS_NAMES).filter(|(n, _)| **n != 0).map(|(n, c)| format!("{c} {n}")).collect();
        parts.push(format!(
            "{}: {} holes ({}); gone ago [{}]; never-mapped mapped later [{}]; unmapped mapped again [{}]; pages still unmapped {}",
            k.name,
            k.seen,
            classes.join(", "),
            hist(&k.gone_ago),
            hist(&k.later),
            hist(&k.again),
            pend[i]
        ));
    }
    Some(format!("  memory timeline (UMEM_TIMELINE, {} pages known, pending dropped {}): {}", t.pages.len(), t.pending_dropped, parts.join(" | ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_masks() {
        assert_eq!(sub_mask(1, 0x10000, 0x20000), 0xffff);
        assert_eq!(sub_mask(1, 0x11000, 0x13000), 0b110);
        assert_eq!(sub_mask(1, 0x0, 0x10800), 0b1);
        assert_eq!(sub_mask(1, 0x1f000, 0x30000), 0x8000);
    }

    /// One test for the shared state (tests run in parallel): each kind of hole, and the delays.
    #[test]
    fn classes_and_delays() {
        let a = 0x7_0000_0000u64;
        let s = 1_000_000_000u64;
        // Read before it is mapped, mapped 5 ms later.
        assert!(hole_at("tl test a", a, 100 * s).contains("never mapped so far"));
        mapped_at(a, 0x10000, 100 * s + 5_000_000);
        // Mapped now: a reader that raced it.
        assert!(hole_at("tl test a", a + 0x100, 101 * s).contains("mapped per the timeline"));
        // Gone 2 s ago, mapped again 3 s after the read.
        unmapped_at(a, 0x10000, 102 * s);
        let h = hole_at("tl test a", a + 0x8000, 104 * s);
        assert!(h.contains("after an unmap") && h.contains("gone 2000.0 ms ago"), "{h}");
        mapped_at(a, 0x10000, 107 * s);
        // A mapping that ends inside the page: the sub-page after it was never mapped.
        mapped_at(a + 0x10000, 0x1000, 108 * s);
        let h = hole_at("tl test a", a + 0x12000, 108 * s);
        assert!(h.contains("never mapped so far") && h.contains("partly mapped (sub-pages 0x0001)"), "{h}");
        assert!(hole_at("tl test b", 0x9, 108 * s).contains("null page"));
        // A failed remap's hole, until the page is mapped again.
        unmapped_at(a + 0x20000, 0x10000, 0);
        failed_at(a + 0x20000, 0x10000, 109 * s);
        assert!(hole_at("tl test c", a + 0x20000, 110 * s).contains("left by a failed remap"));
        mapped_at(a + 0x20000, 0x10000, 111 * s);
        unmapped_at(a + 0x20000, 0x10000, 112 * s);
        assert!(hole_at("tl test c", a + 0x20000, 113 * s).contains("after an unmap"));
        assert!(hole_at("tl test b", 1 << 41, 108 * s).contains("above 2^40"));
        let sum = summary_now().unwrap();
        assert!(sum.contains("never-mapped mapped later [<10ms 1]"), "{sum}");
        assert!(sum.contains("gone ago [<10s 1]") && sum.contains("unmapped mapped again [<10s 1]"), "{sum}");
    }

    #[test]
    fn buckets() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(5_000_000), 1);
        assert_eq!(bucket(20_000_000_000), BUCKETS - 1);
    }
}

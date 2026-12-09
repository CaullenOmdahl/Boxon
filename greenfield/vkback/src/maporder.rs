//! Page mappings in queue order (the roadmap, map-order).
//!
//! On the console `CopyPageMappingsBatchX` is a queue operation: it changes the GPU's page table
//! after the work submitted to that queue before it, and before the work submitted after it
//! (matching boxon-gpu-vk's queue-ordered CopyPageMappingsBatchX timeline semantics;
//! learnings map-order.md). greenfield mapped at the
//! title's call, while vkback still had earlier work of that queue in its decode, record or hold
//! (live.rs `held`), so that work read the new mapping: a hole or another texture's pages.
//!
//! The protocol (one place for both sides' state, shared by vkback-unix's calls and the renderer):
//! - The PE side (boxon-gpu-vk `queue::copy_page_mappings`) records the call; under the event
//!   buffer's lock it registers the call's event sequence number here with its destination ranges
//!   ([`register`]): `deferred` when it leaves the mapping to its remapper thread, otherwise it
//!   maps at once and says so ([`applied`]).
//! - The renderer reaches the call in its queue's order (`Live::remap_reached`: at once, or when a
//!   held queue gets there). A deferred one is released to the remapper ([`release_and_wait`]) after
//!   every earlier submission went to the GPU (so umem's sparse-bind flush comes after them), and
//!   the renderer records nothing more until the remapper says it is done: later work of every
//!   queue sees the new mapping, earlier work the old.
//! - The remapper thread (boxon-gpu-vk `maporder.rs`) takes released numbers (`OP_LIVE_REMAPS`),
//!   maps, and reports them done with its next call.
//!
//! The counter (rule 32: counted and in the stats line): every title-memory address vkback resolves
//! while recording (`check`: fills, buffer views, copies, labels, indirect arguments through
//! `TitleMemory::locate`/`locate_span` and descjob) that lies in a page some remap changed ahead of
//! the renderer's place in the stream ("mapped from the future"). With the mappings in queue order
//! it stays 0; any count names a path that maps out of order.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

const PAGE: u64 = 64 << 10;

#[derive(Default)]
struct Shared {
    /// Pages changed by remaps applied ahead of the renderer's place: page -> remaps holding it.
    ahead: BTreeMap<u64, u32>,
    /// The pages each such remap holds in `ahead`, by sequence number.
    by_seq: BTreeMap<u64, Vec<u64>>,
    /// Registered remaps and their destination ranges, until reached.
    ranges: BTreeMap<u64, Vec<(u64, u64)>>,
    /// Registered remaps the PE side leaves to its remapper (released by the renderer).
    deferred: BTreeSet<u64>,
    /// The highest sequence number the renderer reached.
    reached: u64,
    /// Released, not yet taken by the remapper.
    released: VecDeque<u64>,
    /// Released and taken, not yet reported done.
    taken: BTreeSet<u64>,
    /// The remapper reported every number up to here done.
    done: u64,
    /// The renderer stopped: deferred remaps are released at once from now on.
    stopped: bool,
    /// Pages of remaps released and not yet seen done by the renderer (`release` .. `reached`), and
    /// those remaps.
    inflight: BTreeMap<u64, u32>,
    released_at: BTreeSet<u64>,
}

fn pages_of(r: &[(u64, u64)]) -> Vec<u64> {
    r.iter().flat_map(|&(a, n)| a / PAGE..(a + n.max(1)).div_ceil(PAGE)).collect()
}

fn add(m: &mut BTreeMap<u64, u32>, pages: &[u64]) {
    for &p in pages {
        *m.entry(p).or_insert(0) += 1;
    }
}

fn sub(m: &mut BTreeMap<u64, u32>, pages: &[u64]) {
    for &p in pages {
        if let std::collections::btree_map::Entry::Occupied(mut e) = m.entry(p) {
            *e.get_mut() -= 1;
            if *e.get() == 0 {
                e.remove();
            }
        }
    }
}

fn shared() -> &'static (Mutex<Shared>, Condvar) {
    static S: std::sync::OnceLock<(Mutex<Shared>, Condvar)> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

fn lock() -> std::sync::MutexGuard<'static, Shared> {
    shared().0.lock().unwrap_or_else(|p| p.into_inner())
}

/// Pages in `ahead` (the fast path of `check`: 0 almost always once mappings are in order).
static AHEAD_PAGES: AtomicUsize = AtomicUsize::new(0);
/// Highest sequence number reported done by the remapper (`done_seq`, lock-free fast poll for `Live`).
static DONE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Counters since the run began: [remaps applied ahead, their pages, reads into ahead pages, pages
/// those reads touched, deferred remaps released, renderer waits for the remapper (us, total),
/// longest wait (us), waits given up, remaps reached that were never registered].
pub static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const C_AHEAD: usize = 0;
const C_AHEAD_PAGES: usize = 1;
const C_READS: usize = 2;
const C_READ_PAGES: usize = 3;
const C_RELEASED: usize = 4;
const C_WAIT_US: usize = 5;
const C_WAIT_MAX: usize = 6;
const C_GIVEN_UP: usize = 7;
const C_UNKNOWN: usize = 8;

/// Reads into pages of a remap under way (`check`).
pub static INFLIGHT_READS: AtomicU64 = AtomicU64::new(0);

/// How long the renderer waits for one remap before it goes on without it (loud: rule 32). A remap
/// takes 0.1-50 ms; seconds mean the remapper is stuck (or blocked behind the renderer).
const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);

/// The PE side recorded remap `seq` (under its event buffer's lock, so before the renderer can see
/// the event) with its destination ranges (address, bytes). `deferred`: it maps only once released.
/// False: refused (the renderer stopped), the caller maps at once.
pub fn register(seq: u64, ranges: Vec<(u64, u64)>, deferred: bool) -> bool {
    let mut s = lock();
    if deferred && s.stopped {
        return false;
    }
    if deferred {
        s.deferred.insert(seq);
    }
    s.ranges.insert(seq, ranges);
    true
}

/// The PE side is about to change the mappings of remap `seq` (registered). Applied ahead of the
/// renderer's place: its pages count as changed from the future until the renderer reaches it.
pub fn applied(seq: u64) {
    let mut s = lock();
    if seq <= s.reached {
        return;
    }
    let Some(r) = s.ranges.get(&seq) else { return };
    let pages = pages_of(r);
    COUNTS[C_AHEAD].fetch_add(1, Relaxed);
    COUNTS[C_AHEAD_PAGES].fetch_add(pages.len() as u64, Relaxed);
    add(&mut s.ahead, &pages);
    AHEAD_PAGES.store(s.ahead.len() + s.inflight.len(), Relaxed);
    s.by_seq.insert(seq, pages);
}

/// Whether the renderer must release remap `seq` and wait for it (`release_and_wait`).
pub fn is_deferred(seq: u64) -> bool {
    lock().deferred.contains(&seq)
}

/// The renderer reached remap `seq` in its queue's order: from here on its pages are not ahead.
pub fn reached(seq: u64) {
    let mut s = lock();
    s.reached = s.reached.max(seq);
    match s.ranges.remove(&seq) {
        None => {
            COUNTS[C_UNKNOWN].fetch_add(1, Relaxed);
        }
        Some(r) if s.released_at.remove(&seq) => {
            let pages = pages_of(&r);
            sub(&mut s.inflight, &pages);
        }
        Some(_) => {}
    }
    if let Some(pages) = s.by_seq.remove(&seq) {
        sub(&mut s.ahead, &pages);
    }
    AHEAD_PAGES.store(s.ahead.len() + s.inflight.len(), Relaxed);
}

/// Releases deferred remap `seq` to the remapper (not waiting). Called once every earlier submission
/// reached the GPU queue (vkback: on the submission thread, `queue_call`), so umem's next bind flush
/// waits for them. Its queue position counts as reached from here on: the remapper's `applied` is in
/// order.
pub fn release(seq: u64) {
    let (m, cv) = shared();
    let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
    s.reached = s.reached.max(seq);
    if s.deferred.remove(&seq) {
        // Latency trace (frec): a remap's steps hand (renderer) -> rmrel (here, the submission thread)
        // -> rmtake (the remapper took it) -> rmdone (reported mapped), for frames.py's remap split.
        crate::lat::ev("rmrel", seq, 0);
        s.released.push_back(seq);
        COUNTS[C_RELEASED].fetch_add(1, Relaxed);
        if let Some(r) = s.ranges.get(&seq) {
            let pages = pages_of(r);
            add(&mut s.inflight, &pages);
            s.released_at.insert(seq);
            AHEAD_PAGES.store(s.ahead.len() + s.inflight.len(), Relaxed);
        }
        cv.notify_all();
    }
}

/// Lock-free read of the highest remap sequence number reported completed by the remapper (#210).
#[inline]
pub fn done_seq() -> u64 {
    DONE_SEQ.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether released remap `seq` is mapped (or the renderer stopped).
pub fn is_done(seq: u64) -> bool {
    let s = lock();
    s.done >= seq || s.stopped
}

/// Blocks until released remap `seq` is mapped (a present runs what queues hold). False: given up
/// after `WAIT_LIMIT` (logged by the caller, counted here). The time is the renderer's blocked time.
pub fn wait_done(seq: u64) -> bool {
    let t0 = std::time::Instant::now();
    let (m, cv) = shared();
    let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
    let ok = loop {
        if s.done >= seq || s.stopped {
            break true;
        }
        let left = WAIT_LIMIT.saturating_sub(t0.elapsed());
        if left.is_zero() {
            COUNTS[C_GIVEN_UP].fetch_add(1, Relaxed);
            break false;
        }
        s = cv.wait_timeout(s, left).unwrap_or_else(|p| p.into_inner()).0;
    };
    drop(s);
    let us = t0.elapsed().as_micros() as u64;
    COUNTS[C_WAIT_US].fetch_add(us, Relaxed);
    COUNTS[C_WAIT_MAX].fetch_max(us, Relaxed);
    ok
}

/// [`release`] and [`wait_done`].
pub fn release_and_wait(seq: u64) -> bool {
    release(seq);
    wait_done(seq)
}

/// Remap latency while the renderer goes on: [release to done us total, longest, remaps over 50 ms].
/// The first 16 over 50 ms go to `log`.
pub static LATENCY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Remap released `took` ago is done (its queue goes on).
pub fn finished(took: std::time::Duration, log: impl FnOnce(&str)) {
    let us = took.as_micros() as u64;
    LATENCY[0].fetch_add(us, Relaxed);
    LATENCY[1].fetch_max(us, Relaxed);
    if us > 50_000 && LATENCY[2].fetch_add(1, Relaxed) < 16 {
        log(&format!("took {:.1} ms from its release to done (its queue waited, the renderer went on)", us as f64 / 1e3));
    }
}

/// The remapper's call (`OP_LIVE_REMAPS`): every number up to `done` is mapped; then up to `out.len()`
/// released numbers, waiting up to `wait` for one. Returns how many it wrote.
pub fn take_released(out: &mut [u64], wait: std::time::Duration, done: u64) -> usize {
    let (m, cv) = shared();
    let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
    if done > s.done {
        crate::lat::ev("rmdone", done, 0);
        s.done = done;
        DONE_SEQ.store(done, std::sync::atomic::Ordering::Release);
        let gone: Vec<u64> = s.taken.range(..=done).copied().collect();
        for g in gone {
            s.taken.remove(&g);
        }
        cv.notify_all();
    }
    if s.stopped {
        // Nobody releases any more: every deferred remap goes now, in order.
        let all: Vec<u64> = std::mem::take(&mut s.deferred).into_iter().collect();
        s.released.extend(all);
    }
    if s.released.is_empty() {
        s = cv.wait_timeout(s, wait).unwrap_or_else(|p| p.into_inner()).0;
    }
    let n = s.released.len().min(out.len());
    for (i, seq) in s.released.drain(..n).enumerate() {
        out[i] = seq;
    }
    for &seq in &out[..n] {
        s.taken.insert(seq);
        crate::lat::ev("rmtake", seq, n as u64);
    }
    n
}

/// The renderer stopped (panic, lost device): deferred remaps are not waited for any more.
pub fn stop() {
    lock().stopped = true;
    shared().1.notify_all();
}

/// A title-memory read set up while recording: `[address, address + len)`. Counted when it touches a
/// page some remap changed ahead of the renderer's place.
#[inline]
pub fn check(address: u64, len: u64) {
    if AHEAD_PAGES.load(Relaxed) == 0 || address == 0 {
        return;
    }
    let s = lock();
    let (first, end) = (address / PAGE, (address + len.max(1)).div_ceil(PAGE));
    let n = s.ahead.range(first..end).count() as u64;
    if n > 0 {
        COUNTS[C_READS].fetch_add(1, Relaxed);
        COUNTS[C_READ_PAGES].fetch_add(n, Relaxed);
    }
    // While a remap is under way: legal for other queues' work (not ordered against it on the
    // console either), a race for its own queue's slot reads (they come at its Execute, before the
    // held parts run). Counted apart.
    if s.inflight.range(first..end).next().is_some() {
        INFLIGHT_READS.fetch_add(1, Relaxed);
    }
}

/// The stats line's part.
pub fn report() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let (pending, deferred) = {
        let s = lock();
        (s.ranges.len(), s.deferred.len())
    };
    let released = c(C_RELEASED);
    format!(
        "page mappings: applied ahead of their queue position {} ({} pages), reads of pages mapped from the future {} ({} pages); deferred remaps released {} (release to done {:.1} ms total, {:.2} ms each, longest {:.1} ms, over 50 ms {}: only their queue waits; renderer blocked on one at a present {:.1} ms, longest {:.1} ms, given up {}; reads while a remap was under way {}), registered not reached {} (deferred {}), reached but never registered {}",
        c(C_AHEAD),
        c(C_AHEAD_PAGES),
        c(C_READS),
        c(C_READ_PAGES),
        released,
        LATENCY[0].load(Relaxed) as f64 / 1e3,
        if released > 0 { LATENCY[0].load(Relaxed) as f64 / 1e3 / released as f64 } else { 0.0 },
        LATENCY[1].load(Relaxed) as f64 / 1e3,
        LATENCY[2].load(Relaxed),
        c(C_WAIT_US) as f64 / 1e3,
        c(C_WAIT_MAX) as f64 / 1e3,
        c(C_GIVEN_UP),
        INFLIGHT_READS.load(Relaxed),
        pending,
        deferred,
        c(C_UNKNOWN)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test for the shared state (it is a process-wide singleton).
    #[test]
    fn ahead_reads_and_release() {
        // Applied ahead (immediate mode): reads into the pages count until reached.
        assert!(register(10, vec![(0x10_0000, 2 * PAGE)], false));
        applied(10);
        check(0x10_0000 + PAGE, 4);
        check(0x20_0000, 4);
        assert_eq!(COUNTS[C_READS].load(Relaxed), 1);
        reached(10);
        check(0x10_0000, 4);
        assert_eq!(COUNTS[C_READS].load(Relaxed), 1);
        assert_eq!(AHEAD_PAGES.load(Relaxed), 0);
        // Applied after the renderer reached it: not ahead.
        assert!(register(11, vec![(0x30_0000, PAGE)], false));
        reached(11);
        applied(11);
        assert_eq!(COUNTS[C_AHEAD].load(Relaxed), 1);
        // Deferred: the renderer releases it and waits for the remapper.
        assert!(register(12, vec![(0x40_0000, PAGE)], true));
        assert!(is_deferred(12));
        let remapper = std::thread::spawn(|| {
            let mut out = [0u64; 4];
            let mut got = 0;
            while got == 0 {
                got = take_released(&mut out, std::time::Duration::from_millis(50), 0);
            }
            assert_eq!(&out[..got], &[12]);
            applied(12);
            take_released(&mut out, std::time::Duration::from_millis(1), 12);
        });
        assert!(release_and_wait(12));
        reached(12);
        remapper.join().unwrap();
        assert_eq!(COUNTS[C_AHEAD].load(Relaxed), 1, "applied after release: not ahead");
        assert!(!is_deferred(12));
    }
}

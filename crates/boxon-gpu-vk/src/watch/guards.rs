//! Read-only page guards, alias coverage, kernel-write exclusion, and remapping serialization
//! for title view memory (split from `watch.rs`, `AGENTS.md` rule 4).
//!
//! [`GUARDS`] tracks guarded, clean, absent, held, foreign, and aliased 64 KiB blocks and serializes
//! guard protection changes with [`Flight`], while [`MAPPING`] serializes runtime remappings
//! against in-place reads and title fault retries.

use std::ops::{Bound, RangeBounds};

use super::*;

/// The guards' lock, the wait for it counted.
fn guards_timed() -> std::sync::MutexGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
pub(super) struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    pub(super) fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    pub(super) fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    pub(super) fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`BOXON_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("BOXON_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            boxon_core::env::var("BOXON_GUARD_REST").and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    pub(super) static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

pub(super) struct Guards {
    /// Blocks we made read-only.
    pub(super) protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    pub(super) clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    pub(super) absent: Blocks,
    /// Of those, the ones in placeholders.
    pub(super) held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    pub(super) kernel: Vec<(usize, usize)>,
    pub(super) changing: Vec<(usize, usize)>,
    /// Blocks (first, past the last) frozen mid-DMA by an in-flight VRAM demotion/compaction
    /// ([`migrate_begin`], `#231`). Separated from [`Self::changing`] so migrations do not hold
    /// [`MAPPING`] across `migwait` GPU fence waits.
    pub(super) migrating: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    pub(super) aliased: Blocks,
    /// Blocks opened by a write fault, and when ([`rest`]).
    opened: std::collections::HashMap<usize, std::time::Instant, std::hash::BuildHasherDefault<PageHash>>,
    /// Ranges being made read-only with the lock not held.
    pub(super) flights: Vec<std::sync::Arc<Flight>>,
}

/// A range of blocks made read-only with the guards' lock let go
/// (exercised by tests). Noted guarded and clean (and in [`PROTECTED`]) under
/// the lock before; `landed` once the change of protection is made, with or
/// without success; `done` once what failed is undone and the other views
/// are covered, under the lock again, and the flight has left the list.
pub(super) struct Flight {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) landed: std::sync::atomic::AtomicBool,
    pub(super) done: std::sync::atomic::AtomicBool,
}

impl Flight {
    fn overlaps(&self, first: usize, last: usize) -> bool {
        self.from < last && first < self.to
    }
}

/// Waits a little, for a flight: its change of protection is one call.
fn wait_for(flag: &std::sync::atomic::AtomicBool) {
    let mut spins = 0u32;
    while !flag.load(std::sync::atomic::Ordering::SeqCst) {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

impl Guards {
    /// Before a change of the protection of blocks `[first, last)`, or of
    /// what is mapped there, under the lock: waits until no flight over
    /// them is still changing their protection, so that it cannot make one
    /// read-only after this (which would leave the block read-only with
    /// nobody knowing). Its thread needs no lock for that, so waiting with
    /// the lock held cannot deadlock. What it does after, under the lock,
    /// leaves alone the blocks no longer guarded by then.
    pub(super) fn land(&self, first: usize, last: usize) {
        for flight in &self.flights {
            if flight.overlaps(first, last) {
                wait_for(&flight.landed);
            }
        }
    }

    /// Whether a flight over `[first, last)` is not done.
    pub(super) fn flying(&self, first: usize, last: usize) -> bool {
        self.flights.iter().any(|f| f.overlaps(first, last))
    }

    pub(super) fn left_alone(&self, block: usize) -> bool {
        self.kernel
            .iter()
            .chain(&self.changing)
            .chain(&self.migrating)
            .any(|&(first, last)| (first..last).contains(&block))
    }

    pub(super) fn migrating_overlaps(&self, first: usize, last: usize) -> bool {
        self.migrating.iter().any(|&(m_first, m_last)| m_first < last && first < m_last)
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        !rest.is_zero() && self.opened.get(&block).is_some_and(|at| at.elapsed() < rest)
    }

    /// A write fault opened `block`.
    pub(super) fn opened(&mut self, block: usize) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, at| at.elapsed().as_millis() < 50);
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        self.opened.insert(block, std::time::Instant::now());
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    foreign: BTreeSet::new(),
    kernel: Vec::new(),
    changing: Vec::new(),
    migrating: Vec::new(),
    aliased: Blocks::new(),
    opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    flights: Vec::new(),
});

/// The guards' lock with no flight over `[first, last)` ([`Flight`]): one
/// is waited for until done, with the lock let go.
fn guards_settled(first: usize, last: usize) -> std::sync::MutexGuard<'static, Guards> {
    loop {
        let g = guards_timed();
        let Some(flight) = g.flights.iter().find(|f| f.overlaps(first, last)).cloned() else {
            return g;
        };
        drop(g);
        wait_for(&flight.done);
    }
}

pub(super) fn guards() -> std::sync::MutexGuard<'static, Guards> {
    if let Ok(g) = GUARDS.try_lock() {
        return g;
    }
    lock_waited(0, || waited(3, || GUARDS.lock().unwrap_or_else(|e| e.into_inner())))
}

thread_local! {
    /// Nanoseconds this thread waited for the guards' lock and for the live guards' lock
    /// ([`lock_waits`]).
    static LOCK_WAITS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Runs `take`, a lock acquisition that found the lock held, and adds its time to this thread's
/// waits for lock `which` (0 guards, 1 live guards).
pub(super) fn lock_waited<T>(which: usize, take: impl FnOnce() -> T) -> T {
    let began = std::time::Instant::now();
    let got = take();
    LOCK_WAITS.with(|w| {
        let mut v = w.get();
        v[which] += began.elapsed().as_nanos() as u64;
        w.set(v);
    });
    got
}

/// How long this thread has waited, since it started, for the guards' lock and for the live
/// guards' lock, in nanoseconds: what DirectStorage's streaming log reports per request (the
/// notice of written bytes takes both).
pub fn lock_waits() -> [u64; 2] {
    LOCK_WAITS.with(|w| w.get())
}


/// A page's number, spread.
#[derive(Default)]
pub(super) struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
pub(super) fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows.
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = PROTECTED.any(first, first + 1) || {
        let g = guards_timed();
        g.protected.contains(first) || g.absent.contains(first)
    };
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = {
        let g = guards_settled(first, last);
        let known = g.clean.range(first..last).count() == last - first;
        if known && !BESIDE.any(first, last) {
            // Nothing written, mapped or new since the range was last taken.
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        g.absent.range(first..last).filter(|block| !g.held.contains(*block)).collect()
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    let rest = rest();
    let mut g = guards_settled(first, last);
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    let mut run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&mut g, from, to);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(g);
            g = guards_settled(first, last);
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&mut g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            if cover(&mut g, block, block + 1) {
                g.clean.insert(block);
                CLEAN.set(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect(&mut g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect(&mut g, from, to);
    }
    drop(g);
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
pub(super) fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut at = start;
    loop {
        // umem's mappings are shared memory Windows knows as private: they are guarded like views.
        if umem_has(at) {
            return true;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours).
        if info.State == MEM_COMMIT {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.aliased.insert(block);
        let mut covered = true;
        for other in others {
            covered &= protect_alias(g, other / BLOCK);
        }
        if !covered {
            all = false;
            g.clean.remove(block);
            CLEAN.clear(block);
        }
    }
    all
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
pub(super) fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    g.aliased.insert(block);
    // Being made read-only by another thread (flight): noted guarded already,
    // but maybe writable yet. Not counted as covered, so the block whose
    // other view this is stays not clean and is told as written at the next
    // asking.
    if g.flying(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) || g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    if gpu_only_blocks(block, block + 1) { g.protected.insert(block); return true; } // nothing CPU-mapped to protect
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// Makes blocks `[from, to)` read-only; whether they are (else they are as
/// they were: one call failed, or what is there is not ours to guard).
pub(super) fn set_read_only(from: usize, to: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if gpu_only_blocks(from, to) { return true; } // nothing CPU-mapped to protect (gpuonly.rs)
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let mut done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 };
    if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        // What is there is not for us to guard (code, or memory the
        // title protects itself): as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
        done = false;
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(5, (to - from) as u64);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    done
}

/// [`protect`] with the change of protection made with the guards' lock let
/// go (exercised by tests). Decided under the lock, made without it,
/// finished under it again:
///
/// 1. Under the lock: the blocks are set in [`PROTECTED`] and noted guarded
///    and clean, as [`protect`] notes them after the change, and a
///    [`Flight`] for them joins `Guards::flights`.
/// 2. Without it: the one call that makes them read-only; then `landed`.
/// 3. Under it again: the flight leaves the list; if the call failed, the
///    blocks still guarded are done one by one as [`protect_here`] does
///    (holes noted absent, the rest left out); the other views are
///    covered; then `done`.
#[cfg(test)]
pub(super) fn protect_unlocked(
    mut g: std::sync::MutexGuard<'static, Guards>,
    from: usize,
    to: usize,
) -> std::sync::MutexGuard<'static, Guards> {
    // 1. Decided.
    (from..to).for_each(|block| { PROTECTED.set(block); CLEAN.set(block); });
    g.protected.insert_all(from..to);
    g.clean.insert_all(from..to);
    let flight = std::sync::Arc::new(Flight {
        from,
        to,
        landed: std::sync::atomic::AtomicBool::new(false),
        done: std::sync::atomic::AtomicBool::new(false),
    });
    g.flights.push(flight.clone());
    drop(g);
    // 2. Made, with nobody waiting for the lock meanwhile.
    let all = set_read_only(from, to);
    flight.landed.store(true, std::sync::atomic::Ordering::SeqCst);
    // 3. Finished.
    let mut g = guards_timed();
    g.flights.retain(|f| !std::sync::Arc::ptr_eq(f, &flight));
    if !all {
        let mut uncommitted_until = from;
        for block in from..to {
            if !g.protected.contains(block) {
                continue; // opened or forgotten meanwhile: as that left it
            }
            if block >= uncommitted_until && set_read_only(block, block + 1) {
                continue; // read-only now: stays guarded and clean
            }
            g.protected.remove(block);
            g.clean.remove(block);
            CLEAN.clear(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block < uncommitted_until {
                g.absent.insert(block);
                if placeholder(block) {
                    g.held.insert(block);
                }
            }
        }
    }
    cover(&mut g, from, to);
    flight.done.store(true, std::sync::atomic::Ordering::SeqCst);
    g
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    let set = set_read_only;
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
        (from..to).for_each(|block| CLEAN.set(block));
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    if set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            g.absent.insert(block);
            if placeholder(block) {
                g.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, though the other views stay read-only.
pub(super) fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        for block in aliased {
            g.aliased.remove(block);
            for other in crate::sections::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                // Before the first can be written.
                g.clean.remove(other);
                CLEAN.clear(other);
                PUBLISHED.clear(other);
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add(0, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // None is made read-only after this by a flight.
    if !g.flights.is_empty() {
        for &block in blocks {
            g.land(block, block + 1);
        }
    }
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        CLEAN.clear(block);
        PUBLISHED.clear(block);
    }
    let restore_one = |block: usize| {
        if gpu_only_blocks(block, block + 1) { return; }
        let mut old = 0;
        // SAFETY: a block we made read-only (a GPU-only one was never protected).
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
    };
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 { k += 1; }
        let (from, to) = (blocks[i], blocks[k - 1] + 1);
        let run_ok = if gpu_only_blocks(from, to) {
            true
        } else if k - i == 1 {
            restore_one(from);
            true
        } else {
            let mut old = 0;
            // SAFETY: contiguous blocks we made read-only; falls back per-block on failure or non-RW/RO old prot.
            let done = unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READWRITE, &mut old) != 0 };
            if done && matches!(old, PAGE_READONLY | PAGE_READWRITE) {
                true
            } else {
                if done {
                    // SAFETY: restores unexpected protection on the run before per-block fallback.
                    unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old); }
                }
                false
            }
        };
        if !run_ok { for &b in &blocks[i..k] { restore_one(b); } }
        for &b in &blocks[i..k] { PROTECTED.clear(b); }
        live_note(from * BLOCK, (to - from) * BLOCK);
        i = k;
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_timed();
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
        }
        let _ = opened;
    }
    live_note(at, len);
    // A placed texture there changes with no descriptor written.
}

/// Post-write notification for DirectStorage streaming writes whose bytes are already in memory
/// (`xmem::pages_written`, `dstorage::into_destination`, `#231`).
///
/// INVARIANT (#231): `CLEAN` mirrors `Guards::clean` (D3D12 / placed descriptor-heap blocks)
/// lock-free. For `vkback`-only streaming textures (`!CLEAN.any(first, last)`), pushing to
/// `LIVE_WRITTEN` while leaving `at` `PAGE_READONLY` eliminates the `GUARDS` + `VirtualProtect`
/// unprotect/re-protect storm (~10.6 s DirectStorage `GuardWait` / 40s cutscene). Blocks in
/// `CLEAN` are opened under `GUARDS` identically to [`writing`].
pub fn title_memory_streamed(at: usize, len: usize) {
    title_memory_streamed_batch(&[(at, len)]);
}

/// Batched form of [`title_memory_streamed`] (`#231`).
pub fn title_memory_streamed_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() { return; }
    if ranges.len() == 1 {
        if ranges[0].1 == 0 { return; }
        live_note(ranges[0].0, ranges[0].1);
    } else {
        live_note_batch(ranges);
    }
    if ranges.iter().any(|&(at, len)| len != 0 && CLEAN.any(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))) {
        let mut g = guards_timed();
        for &(at, len) in ranges {
            if len != 0 {
                let opened = open(&mut g, at, at.saturating_add(len));
                #[cfg(feature = "diagnostics")]
                tally(6, opened as u64);
                let _ = opened;
            }
        }
    }
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = guards_timed();
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            g.kernel.push((first, last));
        }
    }
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
            g.kernel.swap_remove(i);
        }
    }
}

/// What `BOXON_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match boxon_core::env::var_result("BOXON_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    // vkback refills what it took from there, whatever the D3D12 path does.
    live_note(at, len);
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    // INVARIANT (#231): `PROTECTED.set(b)` is always published (`SeqCst`) before
    // `g.protected.insert(b)` and cleared only after `g.protected.remove(b)`. Checking the
    // lock-free `PROTECTED` bitset first (matching `writing()`) lets DirectStorage workers
    // writing to unguarded streaming pages skip `GUARDS` completely, eliminating ~8 s of
    // cross-thread `GuardWait` contention during cutscene streaming.
    if !PROTECTED.any(at / BLOCK, end.div_ceil(BLOCK)) {
        return;
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
}

/// Whether `page`'s 64 KiB block is currently marked read-only in [`PROTECTED`] (lock-free).
pub(crate) fn page_is_protected(page: usize) -> bool {
    let block = page / BLOCK;
    PROTECTED.any(block, block + 1)
}

/// The runtime mapped one or more views whose physical pages are also shown at `pages`
/// (`crate::sections::title_memory_views_batch`), at least one of which was [`PROTECTED`]:
/// unguards every currently guarded block among `pages` under one [`GUARDS`] lock (`#231`).
pub(crate) fn views_mapped_pages(pages: &[usize]) {
    if pages.is_empty() {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut g = guards();
    let blocks: Vec<usize> = pages
        .iter()
        .map(|&page| page / BLOCK)
        .filter(|&block| g.protected.contains(block))
        .collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    if !blocks.is_empty() {
        unguard(&mut g, &blocks);
    }
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// (`views_mapped_pages`). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        CLEAN.clear(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            guards().changing.clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) use super::migrate::is_migrating_block;
use super::migrate::{again_after_migration, migrating, wait_migrating_if_overlaps};

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
pub(super) fn came_back(at: usize, write: bool) -> bool {
    let mut there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut guards(), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    let before_mig = migrating();
    if there() || again_after_change(before, &mut there) || again_after_migration(before_mig, &mut there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    // INVARIANT (#245): `umem` pool views (`show_pool`) are private commits (`MEM_PRIVATE`)
    // registered via `title_umem_mapped` rather than `MEM_MAPPED` file views. `came_back`
    // must recognize them as readable views (matching `is_view`) so a title thread reading a
    // surviving page during an `XMemMapPhysicalPages` split retries instead of crashing.
    n != 0
        && info.State == MEM_COMMIT
        && (info.Type == MEM_MAPPED || umem_has(at))
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Number of threads currently waiting to acquire `MAPPING.write()` in [`title_memory_remapping`].
///
/// INVARIANT (#231): Non-blocking readers (`title_memory_reading_now`, `live_guard`,
/// `live_take_written`) check this counter and yield immediately rather than acquiring or holding
/// `MAPPING.read()` across large `VirtualProtect` batches while `xmem` / `vkback-remaps` waits on
/// `MAPPING.write()` under `PHYSICAL`.
static REMAPPING_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether a thread is currently waiting for `MAPPING.write()` in [`title_memory_remapping`].
pub(super) fn remapping_waiting() -> bool {
    REMAPPING_WAITERS.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    struct WaiterGuard;
    impl Drop for WaiterGuard {
        fn drop(&mut self) {
            REMAPPING_WAITERS.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
    REMAPPING_WAITERS.fetch_add(1, std::sync::atomic::Ordering::Release);
    let _waiter = WaiterGuard;
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    drop(_waiter);
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    if remapping_waiting() {
        return None;
    }
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}


/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    title_memory_remapped_batch(&[(at, len)]);
}

/// Batched [`title_memory_remapped`]: notifies `vkback`, clears section views, clears
/// absent/foreign/aliased watch state, and opens any guarded blocks across all `ranges`
/// under a single `LIVE_WRITTEN`, `VIEWS.write()`, and `GUARDS` acquisition (`#231`).
///
/// // INVARIANT (#231): `xmem::change` and `xmem::map_runs` MUST call the batched
/// // `title_memory_remapped_batch` / `title_memory_views_batch` APIs rather than acquiring
/// // `GUARDS` + `VIEWS` per 64 KiB page while holding `PHYSICAL`; per-page lock thrash
/// // inflated `PHYSICAL` hold time (`~1.5 s` / 40s cutscene) and DirectStorage `GuardWait`
/// // (`~8.0 s`). Lock order matches single-range `title_memory_remapped`:
/// // `wait_migrating_if_overlaps` -> `live_note_batch` -> `views_gone_batch` -> `GUARDS`.
pub fn title_memory_remapped_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    for &(at, len) in ranges {
        wait_migrating_if_overlaps(at, len);
    }
    // What vkback filled from there is stale.
    live_note_batch(ranges);
    crate::sections::views_gone_batch(ranges);
    let mut g = guards();
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        clear_changed_range(&mut g, at, len);
        let first = at / BLOCK;
        let end = at.saturating_add(len);
        let last = end.div_ceil(BLOCK);
        if last == first + 1 {
            if g.protected.contains(first) || g.aliased.contains(first) {
                open(&mut g, at, end);
            }
        } else {
            open(&mut g, at, end);
        }
    }
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    title_memory_unmapping_batch(&[(at, len)]);
}

/// Batched [`title_memory_unmapping`]: notifies `vkback`, clears section views, records
/// `Guards::changing` ranges, and forgets guarded blocks across all `ranges` under a single
/// `LIVE_WRITTEN`, `VIEWS.write()`, and `GUARDS` acquisition (`#231`).
pub fn title_memory_unmapping_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    for &(at, len) in ranges {
        wait_migrating_if_overlaps(at, len);
    }
    // What vkback filled from there is stale.
    live_note_batch(ranges);
    crate::sections::views_gone_batch(ranges);
    let changing = CHANGING.get().0;
    let mut g = guards();
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        clear_changed_range(&mut g, at, len);
        let first = at / BLOCK;
        let last = at.saturating_add(len).div_ceil(BLOCK);
        if changing {
            CHANGING.set((true, true));
            match g.changing.last_mut() {
                Some(before) if before.1 == first => before.1 = last,
                _ => g.changing.push((first, last)),
            }
        }
        if last == first + 1 {
            if g.protected.remove(first) {
                g.clean.remove(first);
                CLEAN.clear(first);
                PUBLISHED.clear(first);
                PROTECTED.clear(first);
            }
        } else {
            let blocks: Vec<usize> = g.protected.range(first..last).collect();
            for block in blocks {
                g.protected.remove(block);
                g.clean.remove(block);
                CLEAN.clear(block);
                PUBLISHED.clear(block);
                PROTECTED.clear(block);
            }
        }
    }
}


/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    if len != 0 {
        wait_migrating_if_overlaps(at, len);
    }
    let mut g = guards();
    let first = at / BLOCK;
    let noted = [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Clears absent/held/foreign/aliased state for `[at, at + len)` under an already-held
/// [`GUARDS`] lock, waiting for any overlapping protection flight to land first.
fn clear_changed_range(g: &mut Guards, at: usize, len: usize) {
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if first >= last {
        return;
    }
    // No flight makes a block read-only after this, under what the runtime
    // maps there next.
    if !g.flights.is_empty() {
        g.land(first, last);
    }
    if last == first + 1 {
        if g.absent.remove(first) && g.held.remove(first) {
            PUBLISHED.clear(first);
        }
        if !g.foreign.is_empty() {
            g.foreign.remove(&first);
        }
        g.aliased.remove(first);
        return;
    }
    let range = first..last;
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    if !g.foreign.is_empty() {
        let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
        for block in foreign {
            g.foreign.remove(&block);
        }
    }
    let aliased: Vec<usize> = g.aliased.range(range).collect();
    for block in aliased {
        g.aliased.remove(block);
    }
}

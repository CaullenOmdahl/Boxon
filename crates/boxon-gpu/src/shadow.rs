//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    id: u64,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    buffer_width: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Most recent and largest contiguous `[from, to)` spans copied whole at `asking`
    /// (`BOXON_SPARSE_EPOCHS=1`), preventing repeated copies of partial edge pages.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// With `BOXON_COLD_SKIP`: per 2 MiB chunk, the journal mark when a walk
    /// last left it fresh (`crate::cold_skip::Chunks`).
    verified: Mutex<Vec<u64>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy, and how many there are,
    /// read without the lock (a world submission refreshes thousands of
    /// ranges, and most find none).
    pending: Mutex<crate::fx::Set<(usize, usize)>>,
    pending_len: std::sync::atomic::AtomicUsize,
    /// Per-flight reference count of declared write ranges (`BOXON_RELAY`).
    flights: Mutex<Flights>,
    /// Coordinates read-only `relay_*_merge` against Stage 2 `merge_under_writes`.
    merging: std::sync::RwLock<()>,
    /// Ranges shaders wrote that stay on the card (`BOXON_WC_NO_BACK=1`).
    card_owned: Mutex<crate::wc::Ranges>,
    /// The copy's bytes before the submission ran, from an offset on,
    /// covering the ranges its shaders write: what the GPU wrote differs.
    before: Mutex<Before>,
    /// The buffer is the title's memory itself ([`direct`]): nothing is
    /// copied either way.
    direct: Option<Direct>,
    /// Ranges that cannot be watched, with the frame they were copied in.
    unwatched: Mutex<crate::fx::Map<(usize, usize), u64>>,
    /// Ranges already guarded and copied at `region_epoch(from, to)` (O(1) fast
    /// path when no guard fault/remap/rewrite occurred in those 64 MiB regions).
    clean_spans: Mutex<crate::fx::Map<(usize, usize), u64>>,
    /// Lock-free per-64 KiB page last-observed [`crate::watch::block_epoch`];
    /// skips `writes_guarded` + `GUARDS` lock entirely on unchanged pages.
    page_epochs: Box<[AtomicU64]>,
    /// The buffer has memory only where it was brought up to date.
    sparse: Option<Sparse>,
    /// Device-local VRAM mirror (`DEFAULT`) + Wave64 GPU hash state (`card.rs`).
    card: Option<Arc<crate::card::CardState>>,
    /// The title released the buffer (`crate::shadow::unregister`) while
    /// a copy-back may still be pending: writing back through the registered
    /// address would land in whatever took the addresses, so skip copy-back.
    gone: std::sync::atomic::AtomicBool,
}

struct Direct {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// The same memory from other 64 KiB starts, for views whose elements
    /// do not fall on multiples of their size from this one's.
    aliases: Mutex<Vec<(u64, Arc<Shadow>)>>,
    /// The title mapped other memory there since.
    dead: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct Before {
    segments: Vec<(usize, Vec<u8>)>,
    unchanged: UnchangedPages,
}

/// Pages already compared in full against this submission's snapshot.
#[derive(Default)]
struct UnchangedPages {
    start: usize,
    end: usize,
    pages: Vec<bool>,
}

impl UnchangedPages {
    fn begin(&mut self, start: usize, end: usize) {
        if self.pages.is_empty() {
            self.start = start;
            self.end = end;
            self.pages.resize(end.div_ceil(PAGE) - start / PAGE, false);
        }
    }

    fn differs(&mut self, address: usize, current: &[u8], before: &[u8]) -> bool {
        let page = address / PAGE;
        let unchanged = &mut self.pages[page - self.start / PAGE];
        if *unchanged {
            return false;
        }
        if !slices_equal(current, before) {
            return true;
        }
        // A later range can touch bytes a partial comparison missed. At
        // the edges, only bytes covered by the snapshot can be compared.
        *unchanged = address == (page * PAGE).max(self.start)
            && address + current.len() == ((page + 1) * PAGE).min(self.end);
        false
    }

    fn clear(&mut self) {
        self.pages.clear();
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one.
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => {
            // `Vec::with_capacity` aborts when the allocation fails: try it
            // first, and on failure free the idle buffers (none fits) before
            // one last attempt, which still aborts if that fails too.
            let mut v = Vec::new();
            if v.try_reserve_exact(n).is_err() && !pool.is_empty() {
                tracing::warn!(
                    bytes = n,
                    "snapshot allocation failed; freeing the idle pool"
                );
                pool.clear();
            }
            v.reserve_exact(n);
            v
        }
    };
    v.clear();
    v
}

/// Snapshot memory of one tile each, kept for reuse: a world frame takes
/// thousands, and the pool above keeps 8 (the rest was allocated and freed
/// each time, a tenth of the submitting thread's time).
static TILE_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Tile snapshots kept at most (512 MiB).
const TILE_POOL_MOST: usize = 8192;

/// `n` empty buffers with room for a tile, under one lock of the pool.
fn pooled_tiles(n: usize) -> Vec<Vec<u8>> {
    let mut pool = TILE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    (0..n)
        .map(|_| {
            let mut v = pool.pop().unwrap_or_else(|| Vec::with_capacity(PAGE));
            v.clear();
            v
        })
        .collect()
}

/// Returns tile snapshots to their pool.
fn give_back_tiles(all: impl Iterator<Item = Vec<u8>>) {
    let mut pool = TILE_POOL.lock().unwrap_or_else(|e| e.into_inner());
    for v in all {
        if pool.len() < TILE_POOL_MOST && v.capacity() >= PAGE {
            pool.push(v);
        }
    }
}

/// Of sparse copies shaders write: bytes declared, bytes of snapshots taken,
/// bytes in marked pages, bytes compared after and bytes of those that differed.
#[cfg(feature = "diagnostics")]
static SPARSE_WRITES: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Logs and resets the counts above.
#[cfg(feature = "diagnostics")]
pub(crate) fn sparse_writes_text() -> String {
    let [declared, taken, marked, compared, differed] =
        [0, 1, 2, 3, 4].map(|i| SPARSE_WRITES[i].swap(0, Ordering::Relaxed) as f64 / 1e6);
    format!(
        "declared {declared:.1} MB, snapshots {taken:.1} MB, marked {marked:.1} MB, compared {compared:.1} MB, differed {differed:.1} MB"
    )
}

/// Whether `copy_stale` skips 2 MiB chunks with unchanged journal marks
/// (`BOXON_COLD_SKIP=1|alt`, off by default).
fn cold_skip() -> bool {
    match crate::cold_skip::mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20)
                .is_multiple_of(2);
            static LAST: AtomicU8 = AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes pass over chunks with no write since from now (BOXON_COLD_SKIP=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, every page looked at as usual"
                    }
                );
            }
            on
        }
    }
}

/// With [`cold_skip`], since the last log: pages looked at one by one, pages
/// passed over without walking.
static COLD_SKIP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`cold_skip`] stats alongside periodic frame metrics when active.
#[cfg(feature = "diagnostics")]
pub(crate) fn cold_skip_log(frames: f64) {
    let [walked, passed] = COLD_SKIP.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if walked + passed == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "refreshes with BOXON_COLD_SKIP per frame: {:.0} pages of 64 KiB passed over, {:.0} looked at ({:.1}% passed over)",
        passed as f64 / frames,
        walked as f64 / frames,
        passed as f64 * 100.0 / (walked + passed) as f64
    );
}

/// Bytes of the snapshot memory kept for reuse.
pub(crate) fn pool_bytes() -> u64 {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.iter().map(|v| v.capacity() as u64).sum()
}

/// Bytes the pool keeps at most: snapshots of the world's 174 MB heap
/// would otherwise keep 8 of that size (1.4 GB of host memory) for good.
const POOL_BYTES: usize = 512 << 20;

/// Returns a snapshot buffer to the pool (at most 8 kept, the largest,
/// and no more than [`POOL_BYTES`] in all).
fn give_back(v: Vec<u8>) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    pool.truncate(8);
    let mut total = 0;
    pool.retain(|v| {
        total += v.capacity();
        total <= POOL_BYTES
    });
}

const NOT_WATCHED: u8 = 2;
const WATCHED_GUARDED: u8 = 3;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.direct.is_some() || self.sparse.is_some() {
            return;
        }
        // SAFETY: a live resource.
        let bytes = unsafe { self.buffer.GetDesc() }.Width;
        crate::memstat::sub(&crate::memstat::SHADOWS, bytes);
        crate::memstat::sub(&crate::memstat::SHADOW_COUNT, 1);
    }
}

/// High bit stored in `page_epochs` when a page (e.g. `MEM_PRIVATE` inside a
/// `WATCHED_GUARDED` sparse chunk or `watched == 1` shadow) is tracked via
/// `GetWriteWatch` rather than guard protection (`BOXON_SPARSE_EPOCHS=1`).
/// The low 63 bits hold `watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK` from
/// the last `ask_once` / `writes_marked` pass so unchanged private pages skip
/// kernel `GetWriteWatch` and journal locks completely.
const PAGE_FLAG_WW: u64 = 1 << 63;
const PAGE_EPOCH_MASK: u64 = !PAGE_FLAG_WW;

/// Whether sparse shadows stamp `MEM_PRIVATE` pages with `PAGE_FLAG_WW | epoch`
/// and cache partial-edge spans in `Shadow::ranged` (`BOXON_SPARSE_EPOCHS=0` off; default ON).
pub(crate) fn sparse_epochs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_SPARSE_EPOCHS").is_none_or(|v| v != "0"))
}

/// Whether registered title buffers in `BUFFERS` route through 2 GiB sparse L0 chunks
/// (`BOXON_SPARSE_BUFFERS=1` default) or per-buffer shadows / GDDR6 `CardState` VRAM
/// (`BOXON_SPARSE_BUFFERS=0`).
fn sparse_buffers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_SPARSE_BUFFERS").is_none_or(|v| v != "0"))
}

static PREPARED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

pub(crate) fn relay_fetched_val() -> u64 {
    RELAY_FETCHED.load(Ordering::Acquire)
}

static MERGED: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

pub(crate) fn merged_stats() -> [u64; 3] {
    [
        MERGED[0].swap(0, Ordering::Relaxed),
        MERGED[1].swap(0, Ordering::Relaxed),
        MERGED[2].swap(0, Ordering::Relaxed),
    ]
}

pub(crate) fn stale_why() -> usize {
    STALE_WHY.load(Ordering::Relaxed)
}

fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() <= 1 {
        return ranges;
    }
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        if let Some(last) = out.last_mut()
            && a <= last.1
        {
            last.1 = last.1.max(b);
        } else {
            out.push((a, b));
        }
    }
    out
}

#[derive(Default)]
struct Flights(crate::fx::Map<(usize, usize), (u32, u64)>);

impl Flights {
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    fn done_into(&mut self, ranges: &[(usize, usize)], pending: &mut crate::fx::Set<(usize, usize)>) {
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    pending.remove(range);
                }
                None => {
                    pending.remove(range);
                }
            }
        }
    }

    #[cfg(test)]
    fn done(&mut self, ranges: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let before: crate::fx::Set<(usize, usize)> = self.0.keys().copied().collect();
        let mut pending = before.clone();
        self.done_into(ranges, &mut pending);
        let mut retired: Vec<(usize, usize)> = before.difference(&pending).copied().collect();
        let mut remaining: Vec<(usize, usize)> = pending.into_iter().collect();
        retired.sort_unstable();
        remaining.sort_unstable();
        (retired, remaining)
    }
}

/// Relay merge of a slice: stores changed GPU bytes (`now != held`) into both
/// `title` and `held` without writing to `now`. Returns whether `title` changed.
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_merge() {
        // SAFETY: `use_avx2_merge()` verified runtime AVX2 support.
        return unsafe { merge_piece_avx2(now, held, title) };
    }
    merge_piece_scalar(now, held, title)
}

fn merge_piece_scalar(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_piece_avx2(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_cmpeq_epi8, _mm256_loadu_si256,
        _mm256_movemask_epi8, _mm256_storeu_si256,
    };
    let len = now.len().min(held.len()).min(title.len());
    let mut changed = false;
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` bounds unaligned 32-byte loads/stores on disjoint slices.
        unsafe {
            let n = _mm256_loadu_si256(now.as_ptr().add(i).cast::<__m256i>());
            let h = _mm256_loadu_si256(held.as_ptr().add(i).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi8(n, h);
            if _mm256_movemask_epi8(eq) != -1i32 {
                let t = _mm256_loadu_si256(title.as_ptr().add(i).cast::<__m256i>());
                let merged = _mm256_blendv_epi8(n, t, eq);
                if _mm256_movemask_epi8(_mm256_cmpeq_epi8(merged, t)) != -1i32 {
                    changed = true;
                    _mm256_storeu_si256(title.as_mut_ptr().add(i).cast::<__m256i>(), merged);
                }
                _mm256_storeu_si256(held.as_mut_ptr().add(i).cast::<__m256i>(), n);
            }
        }
        i += 32;
    }
    if i < len && merge_piece_scalar(&now[i..len], &mut held[i..len], &mut title[i..len]) {
        changed = true;
    }
    changed
}

#[inline]
fn push_dword_byte_range(
    out: &mut Vec<(usize, usize)>,
    at: usize,
    len: usize,
    b_lo: usize,
    b_hi: usize,
) {
    let lo = ((at + b_lo) & !3).max(at) - at;
    let hi = ((at + b_hi + 3) & !3).min(at + len) - at;
    match out.last_mut() {
        Some((a, l)) if lo <= *a + *l => *l = (*l).max(hi - *a),
        _ => out.push((lo, hi - lo)),
    }
}

fn merge_piece_runs(
    at: usize,
    now: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    out: &mut Vec<(usize, usize)>,
) -> bool {
    out.clear();
    let len = now.len().min(held.len()).min(title.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2_merge() {
        // SAFETY: `use_avx2_merge()` verified runtime AVX2 support.
        unsafe {
            merge_piece_avx2_runs(
                at,
                &now[..len],
                &mut held[..len],
                &mut title[..len],
                out,
            );
        }
        return !out.is_empty();
    }
    let mut i = 0;
    while i < len {
        let n = now[i];
        if n != held[i] {
            held[i] = n;
            if title[i] != n {
                title[i] = n;
                push_dword_byte_range(out, at, len, i, i + 1);
            }
        }
        i += 1;
    }
    !out.is_empty()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_piece_avx2_runs(
    at: usize,
    now: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    out: &mut Vec<(usize, usize)>,
) {
    use core::arch::x86_64::{
        __m256i, _mm256_blendv_epi8, _mm256_castsi256_ps, _mm256_cmpeq_epi8, _mm256_cmpeq_epi32,
        _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_movemask_ps, _mm256_storeu_si256,
    };
    let len = now.len();
    let aligned4 = (at & 3) == 0;
    let mut i = 0usize;
    while i + 32 <= len {
        // SAFETY: `i + 32 <= len` bounds unaligned 32-byte loads/stores on disjoint slices.
        unsafe {
            let n = _mm256_loadu_si256(now.as_ptr().add(i).cast::<__m256i>());
            let h = _mm256_loadu_si256(held.as_ptr().add(i).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi8(n, h);
            if _mm256_movemask_epi8(eq) != -1i32 {
                let t = _mm256_loadu_si256(title.as_ptr().add(i).cast::<__m256i>());
                let merged = _mm256_blendv_epi8(n, t, eq);
                let mut emitted = false;
                if aligned4 {
                    let mut diff_dwords =
                        (!_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(merged, t))))
                            & 0xff;
                    if diff_dwords != 0 {
                        emitted = true;
                        while diff_dwords != 0 {
                            let d = diff_dwords.trailing_zeros() as usize;
                            let run = (diff_dwords >> d).trailing_ones() as usize;
                            let lo = i + d * 4;
                            let hi = lo + run * 4;
                            match out.last_mut() {
                                Some((a, l)) if lo <= *a + *l => *l = hi - *a,
                                _ => out.push((lo, hi - lo)),
                            }
                            diff_dwords &= !((((1u16 << run) - 1) << d) as i32);
                        }
                    }
                } else {
                    let mut diff = (!_mm256_movemask_epi8(_mm256_cmpeq_epi8(merged, t))) as u32;
                    if diff != 0 {
                        emitted = true;
                        while diff != 0 {
                            let b = diff.trailing_zeros() as usize;
                            let run = (diff >> b).trailing_ones() as usize;
                            push_dword_byte_range(out, at, len, i + b, i + b + run);
                            diff &= !(((1u64 << run) - 1) << b) as u32;
                        }
                    }
                }
                if emitted {
                    _mm256_storeu_si256(title.as_mut_ptr().add(i).cast::<__m256i>(), merged);
                }
                _mm256_storeu_si256(held.as_mut_ptr().add(i).cast::<__m256i>(), n);
            }
        }
        i += 32;
    }
    while i < len {
        let n = now[i];
        if n != held[i] {
            held[i] = n;
            if title[i] != n {
                title[i] = n;
                push_dword_byte_range(out, at, len, i, i + 1);
            }
        }
        i += 1;
    }
}

/// `[from, to)` without `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

fn changed_runs(a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    let n = a.len().min(b.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` bounds both unaligned `u64` reads.
        let wa = unsafe { a.as_ptr().add(i).cast::<u64>().read_unaligned() };
        let wb = unsafe { b.as_ptr().add(i).cast::<u64>().read_unaligned() };
        if wa != wb {
            for k in i..i + 8 {
                if a[k] != b[k] {
                    match runs.last_mut() {
                        Some((s, len)) if *s + *len == k => *len += 1,
                        _ => runs.push((k, 1)),
                    }
                }
            }
        }
        i += 8;
    }
    for k in i..n {
        if a[k] != b[k] {
            match runs.last_mut() {
                Some((s, len)) if *s + *len == k => *len += 1,
                _ => runs.push((k, 1)),
            }
        }
    }
    runs
}

fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

fn put_changed_runs(at: usize, was: &[u8], merged: &[u8], mode: u8) -> usize {
    let mut runs = dword_runs(at, was, merged, 0);
    if runs.is_empty() {
        return 0;
    }
    if mode != 1 && crate::watch::write_beside_runs(at, merged, &runs) {
        let lo = at.saturating_add(runs[0].0);
        let &(last_from, last_n) = runs.last().unwrap();
        let hi = at.saturating_add(last_from.saturating_add(last_n));
        crate::resource::textures_rewritten(lo as u64, hi as u64);
        return runs.iter().map(|&(_, n)| n).sum();
    }
    if runs.len() > 64 {
        runs = dword_runs(at, was, merged, 32);
    }
    let mut written = 0usize;
    for &(from, n) in &runs {
        let dst = at + from;
        if mode == 1 || !crate::watch::write_beside(dst, &merged[from..from + n]) {
            if mode != 1 {
                crate::watch::open_for_sync_write(dst, n);
            }
            crate::host::write_mapped(dst as *mut u8, merged[from..].as_ptr(), n);
        }
        written += n;
    }
    if written > 0 {
        let lo = at.saturating_add(runs[0].0);
        let &(last_from, last_n) = runs.last().unwrap();
        let hi = at.saturating_add(last_from.saturating_add(last_n));
        crate::resource::textures_rewritten(lo as u64, hi as u64);
    }
    written
}

fn put_changed_runs_pre(
    at: usize,
    merged: &[u8],
    runs: &mut Vec<(usize, usize)>,
    mode: u8,
) -> usize {
    if runs.is_empty() {
        return 0;
    }
    if mode != 1 && crate::watch::write_beside_runs(at, merged, runs) {
        let lo = at.saturating_add(runs[0].0);
        let &(last_from, last_n) = runs.last().unwrap();
        let hi = at.saturating_add(last_from.saturating_add(last_n));
        crate::resource::textures_rewritten(lo as u64, hi as u64);
        return runs.iter().map(|&(_, n)| n).sum();
    }
    if runs.len() > 64 {
        let mut w = 0usize;
        for r in 0..runs.len() {
            let (lo, n) = runs[r];
            if w > 0 && lo <= runs[w - 1].0 + runs[w - 1].1 + 32 {
                runs[w - 1].1 = (runs[w - 1].1).max((lo + n) - runs[w - 1].0);
            } else {
                runs[w] = (lo, n);
                w += 1;
            }
        }
        runs.truncate(w);
    }
    let mut written = 0usize;
    for &(from, n) in runs.iter() {
        let dst = at + from;
        if mode == 1 || !crate::watch::write_beside(dst, &merged[from..from + n]) {
            if mode != 1 {
                crate::watch::open_for_sync_write(dst, n);
            }
            crate::host::write_mapped(dst as *mut u8, merged[from..].as_ptr(), n);
        }
        written += n;
    }
    if written > 0 {
        let lo = at.saturating_add(runs[0].0);
        let &(last_from, last_n) = runs.last().unwrap();
        let hi = at.saturating_add(last_from.saturating_add(last_n));
        crate::resource::textures_rewritten(lo as u64, hi as u64);
    }
    written
}

pub(crate) enum RelayPieces {
    Flat(Vec<(usize, usize)>),
    Sparse(Vec<(usize, usize, usize)>),
}

impl Shadow {
    /// Unique identifier for this shadow copy (distinguishes recycled allocations).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The host GPU virtual address at offset `0` of this buffer copy.
    pub(crate) fn base_gpu(&self) -> u64 {
        self.gpu
    }

    /// Width in bytes of `self.buffer` (`GetDesc().Width`).
    #[inline]
    pub(crate) fn buffer_width(&self) -> u64 {
        self.buffer_width
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// The copy's bytes at `[address, address + len)` (inside the buffer).
    #[cfg(test)]
    pub(crate) fn host_bytes(&self, address: u64, len: usize) -> Vec<u8> {
        // SAFETY: inside the mapping; no submission runs while tests read.
        unsafe { std::slice::from_raw_parts(self.data.add(self.offset(address) as usize), len) }.to_vec()
    }

    /// Writes `bytes` into the copy at `address` (test helper simulating a shader write).
    #[cfg(test)]
    pub(crate) fn write_host(&self, address: u64, bytes: &[u8]) {
        let offset = self.offset(address) as usize;
        assert!(offset.checked_add(bytes.len()).is_some_and(|e| e <= self.len as usize));
        // SAFETY: `offset..offset + bytes.len()` lies inside `self.data`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(offset), bytes.len()) };
    }

    #[cfg(test)]
    pub(crate) fn byte_at(&self, offset: usize) -> u8 {
        assert!(offset < self.len as usize);
        // SAFETY: `offset` is bounds-checked inside `self.data` of length `self.len`.
        unsafe { *self.data.add(offset) }
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if let Some((address, len)) = self.refresh_params(address, len) {
            list.defer_refresh(self, address, len);
        }
    }

    /// The range [`Shadow::refresh`] would bring up to date, for callers that
    /// collect several buffers and defer them under one lock.
    pub(crate) fn refresh_params(&self, address: u64, len: u64) -> Option<(usize, usize)> {
        if self.direct.is_some() {
            return None;
        }
        Some((
            address as usize,
            len.min((self.start + self.len).saturating_sub(address)) as usize,
        ))
    }

    fn new(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        card: Option<Arc<crate::card::CardState>>,
    ) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        // SAFETY: a live resource.
        let bytes = unsafe { buffer.GetDesc() }.Width;
        crate::memstat::add(&crate::memstat::SHADOWS, bytes);
        crate::memstat::add(&crate::memstat::SHADOW_COUNT, 1);
        Shadow {
            id: next_id(),
            buffer,
            data,
            gpu,
            buffer_width: bytes,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::new([(0, 0, 0); 2]),
            verified: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_len: std::sync::atomic::AtomicUsize::new(0),
            flights: Mutex::default(),
            merging: std::sync::RwLock::new(()),
            card_owned: Mutex::default(),
            before: Mutex::default(),
            direct: None,
            unwatched: Mutex::default(),
            clean_spans: Mutex::default(),
            page_epochs: (0..pages).map(|_| AtomicU64::new(0)).collect(),
            sparse: None,
            card,
            gone: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn is_card(&self) -> bool {
        self.card.is_some()
    }

    pub(crate) fn watched_known(&self) -> bool {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.watched_known();
        }
        matches!(self.watched.load(Ordering::Relaxed), 1 | WATCHED_GUARDED)
    }

    pub(crate) fn is_guarded_known(&self) -> bool {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.is_guarded_known();
        }
        self.watched.load(Ordering::Relaxed) == WATCHED_GUARDED
    }

    /// Shaders wrote `[address, address + len)` and it stays on the card
    /// (`BOXON_WC_NO_BACK=1`).
    pub(crate) fn card_owns(&self, address: usize, len: usize) {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.card_owns(address, len);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return;
        }
        self.card_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add(from, to);
        if self.card.is_none() && self.sparse.is_none() {
            crate::wc::uncarded((to - from) as u64);
        }
    }

    pub(crate) fn card_state(&self) -> Option<Arc<crate::card::CardState>> {
        self.card.clone()
    }

    pub(crate) fn inside_offsets(&self, address: usize, len: usize) -> (usize, usize) {
        self.inside(address, len)
    }

    /// Merges GPU-modified card pieces (fetched from VRAM into `runs`:
    /// `(first_piece, count, readback_ptr)`) into title memory and `card.staging`.
    /// Returns bytes written to title memory.
    pub(crate) fn merge_card_pieces(
        &self,
        card: &Arc<crate::card::CardState>,
        runs: &[(u32, u32, usize)],
    ) -> usize {
        let start = self.start as usize;
        let shadow_len = self.len as usize;
        let mode = self.watched.load(Ordering::Relaxed);
        let piece_bytes = crate::card::piece_bytes();
        let mut written = 0usize;
        let mut title_buf = pooled(piece_bytes);
        title_buf.resize(piece_bytes, 0);
        let mut synced_pages: Vec<usize> = Vec::new();
        let mut min_addr = usize::MAX;
        let mut max_addr = 0usize;

        for &(first_piece, count, rb_ptr) in runs {
            for k in 0..count {
                let piece = (first_piece + k) as usize;
                let off = piece * piece_bytes;
                if off >= shadow_len {
                    break;
                }
                let n = piece_bytes.min(shadow_len - off);
                let title_addr = start + off;
                // SAFETY: `rb_ptr` holds `count * piece_bytes` bytes fetched from VRAM;
                // `self.data` maps `card.staging` of at least `shadow_len` bytes.
                let gpu_new = unsafe {
                    std::slice::from_raw_parts((rb_ptr + (k as usize) * piece_bytes) as *const u8, n)
                };
                let staging_old =
                    unsafe { std::slice::from_raw_parts_mut(self.data.add(off), n) };
                if gpu_new == staging_old {
                    continue;
                }
                let title_slice = &mut title_buf[..n];
                if !crate::host::read_into(title_addr as *const u8, title_slice) {
                    // Unmapped in title memory: still sync staging to VRAM so
                    // future diffs compare against the latest GPU bytes.
                    staging_old.copy_from_slice(gpu_new);
                    continue;
                }
                let (dirty_span, cpu_modified) =
                    merge_gpu_writes_card(title_slice, staging_old, gpu_new);
                if let Some((dirty_start, dirty_end)) = dirty_span {
                    let dirty_len = dirty_end - dirty_start;
                    let dst = title_addr + dirty_start;
                    if mode == 1 || !crate::watch::write_beside(dst, &title_slice[dirty_start..dirty_end]) {
                        if mode != 1 {
                            crate::watch::open_for_sync_write(dst, dirty_len);
                        }
                        crate::host::write_mapped(
                            dst as *mut u8,
                            title_slice[dirty_start..].as_ptr(),
                            dirty_len,
                        );
                    }
                    written += dirty_len;
                }
                if cpu_modified {
                    // Concurrent CPU write on the same page: upload merged
                    // `staging` back to VRAM before the next submission.
                    card.mark_dirty(off, off + n);
                }
                let page_lo = title_addr.div_ceil(PAGE);
                let page_hi = (title_addr + n) / PAGE;
                for p in page_lo..page_hi {
                    synced_pages.push(p);
                }
                min_addr = min_addr.min(title_addr);
                max_addr = max_addr.max(title_addr + n);
            }
        }
        give_back(title_buf);

        if !synced_pages.is_empty() && mode != NOT_WATCHED && min_addr < max_addr {
            let (first, last) = (min_addr.div_ceil(PAGE), max_addr / PAGE);
            if first < last {
                let res = if mode == WATCHED_GUARDED {
                    crate::watch::writes_guarded(first * PAGE, last * PAGE)
                } else {
                    crate::watch::writes(first * PAGE, last * PAGE, true)
                };
                if let Some((now, _)) = res {
                    let base = start / PAGE;
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    for page in synced_pages {
                        if let Some(slot) = copied.get_mut(page.wrapping_sub(base)) {
                            *slot = now;
                        }
                    }
                }
            }
        }
        written
    }

    pub(crate) fn merge_card_pieces_relay(
        &self,
        card: &Arc<crate::card::CardState>,
        runs: &[(u32, u32, usize)],
        fetched_after: u64,
    ) -> usize {
        if self.gone.load(Ordering::Relaxed) || runs.is_empty() {
            return 0;
        }
        let start = self.start as usize;
        let shadow_len = self.len as usize;
        let mode = self.watched.load(Ordering::Relaxed);
        let piece_bytes = crate::card::piece_bytes();
        let mut min_off = usize::MAX;
        let mut max_off = 0usize;
        for &(first_piece, count, _) in runs {
            let lo = (first_piece as usize) * piece_bytes;
            let hi = ((first_piece + count) as usize * piece_bytes).min(shadow_len);
            if lo < hi {
                min_off = min_off.min(lo);
                max_off = max_off.max(hi);
            }
        }
        if min_off >= max_off {
            return 0;
        }
        let mut written = 0usize;
        let mut synced_pages: Vec<usize> = Vec::new();
        let mut min_addr = usize::MAX;
        let mut max_addr = 0usize;
        {
            let _m = self.merging.read().unwrap_or_else(|e| e.into_inner());
            let skip = card.skip_ranges(fetched_after, min_off, max_off);
            let mut title_buf = pooled(piece_bytes);
            title_buf.resize(piece_bytes, 0);
            let mut was_buf = pooled(piece_bytes);
            was_buf.resize(piece_bytes, 0);

            for &(first_piece, count, rb_ptr) in runs {
                for k in 0..count {
                    let piece = (first_piece + k) as usize;
                    let off = piece * piece_bytes;
                    if off >= shadow_len {
                        break;
                    }
                    let n = piece_bytes.min(shadow_len - off);
                    let piece_skip: Vec<(usize, usize)> = skip
                        .iter()
                        .filter(|&&(a, b)| a < off + n && b > off)
                        .map(|&(a, b)| (a.max(off), b.min(off + n)))
                        .collect();
                    let subranges = outside(off, off + n, piece_skip.clone());
                    for &(lo, hi) in &subranges {
                        let sub_n = hi - lo;
                        let title_addr = start + lo;
                        // SAFETY: `rb_ptr` holds `count * piece_bytes` fetched from VRAM and
                        // `self.data` maps `card.staging` over `[off..off + n)`.
                        let gpu_new = unsafe {
                            std::slice::from_raw_parts(
                                (rb_ptr + (k as usize) * piece_bytes + (lo - off)) as *const u8,
                                sub_n,
                            )
                        };
                        let staging_old = unsafe {
                            std::slice::from_raw_parts_mut(self.data.add(lo), sub_n)
                        };
                        if slices_equal(gpu_new, staging_old) {
                            continue;
                        }
                        let title_slice = &mut title_buf[..sub_n];
                        if !crate::host::read_into(title_addr as *const u8, title_slice) {
                            continue;
                        }
                        was_buf[..sub_n].copy_from_slice(title_slice);
                        if merge_piece(gpu_new, staging_old, title_slice) {
                            written += put_changed_runs(
                                title_addr,
                                &was_buf[..sub_n],
                                title_slice,
                                mode,
                            );
                        }
                        if piece_skip.is_empty() {
                            for p in title_addr.div_ceil(PAGE)..(title_addr + sub_n) / PAGE {
                                synced_pages.push(p);
                            }
                            min_addr = min_addr.min(title_addr);
                            max_addr = max_addr.max(title_addr + sub_n);
                        }
                    }
                }
            }
            give_back(title_buf);
            give_back(was_buf);
        }
        if !synced_pages.is_empty() && min_addr < max_addr {
            self.stamp_synced_pages(&synced_pages, min_addr.div_ceil(PAGE), max_addr / PAGE, false);
        }
        written
    }

    pub(crate) fn finish_card_pending(&self, declared: &[(usize, usize)]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        for &(address, len) in declared {
            pending.remove(&(address, address + len));
        }
        self.pending_len.store(pending.len(), Ordering::Relaxed);
    }

    pub(crate) fn finish_card_pending_relay(&self, declared: &[(usize, usize)]) {
        let ranges: Vec<(usize, usize)> = declared.iter().map(|&(a, l)| (a, a + l)).collect();
        self.copy_back_done(&ranges);
    }

    #[cfg(test)]
    pub(crate) fn new_card_test(
        card: Arc<crate::card::CardState>,
        data: *mut u8,
        start: u64,
        len: u64,
    ) -> Arc<Self> {
        let buffer = card.vram.clone();
        // SAFETY: live VRAM resource.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let shadow = Shadow::new(buffer, data, gpu, start, len, Some(card));
        shadow.watched.store(NOT_WATCHED, Ordering::Relaxed);
        Arc::new(shadow)
    }

    #[cfg(test)]
    pub(crate) fn copy_for_test(&self, from: usize, to: usize) -> usize {
        self.copy(from, to)
    }

    /// Whether the buffer is the title's memory itself.
    pub(crate) fn is_direct(&self) -> bool {
        self.direct.is_some()
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.sparse.is_some()
    }

    /// The same for copies that share their memory.
    pub(crate) fn root_key(&self) -> usize {
        self.sparse_root()
            .map_or(std::ptr::from_ref(self) as usize, |(r, _)| std::ptr::from_ref(r) as usize)
    }

    /// Whether the title mapped other memory there since.
    pub(crate) fn is_dead(&self) -> bool {
        self.direct
            .as_ref()
            .is_some_and(|d| d.dead.load(Ordering::Acquire))
    }

    /// This memory from a start `address` is a multiple of `element` bytes
    /// after.
    fn on_element(self: &Arc<Self>, address: u64, element: u64) -> Option<Arc<Shadow>> {
        if element == 0 || (address - self.start) % element == 0 {
            return Some(self.clone());
        }
        let direct = self.direct.as_ref()?;
        let (page, first) = (PAGE as u64, self.start);
        let mut base = first + page;
        while base <= address && base - first <= 4096 * page {
            if (address - base) % element == 0 {
                let mut aliases = direct.aliases.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((_, s)) = aliases.iter().find(|(b, _)| *b == base) {
                    return Some(s.clone());
                }
                let made = Arc::new(placed(&direct.heap, base - first, base, first + self.len - base)?);
                aliases.push((base, made.clone()));
                return Some(made);
            }
            base += page;
        }
        None
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.direct.is_some() {
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Like [`Shadow::gpu_writes`], for non-shader GPU writes (such as
    /// `ResolveQueryData`) that do not emit shader write-marks on the GPU.
    pub(crate) fn gpu_writes_unmarked(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.direct.is_some() {
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        list.defer_gpu_write_unmarked(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, grown to cover every range the
    /// submission declares (the world declares overlapping views of its
    /// 174 MB heap dozens of times), in reused memory (fresh snapshots cost
    /// ~2.3 million page faults per world frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if len == 0 || self.direct.is_some() {
            return;
        }
        if self.card.is_some() {
            let range = (address, address + len);
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if crate::host::relay() {
                self.flights
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .declare(range, PREPARED.load(Ordering::Relaxed));
            }
            pending.insert(range);
            self.pending_len.store(pending.len(), Ordering::Relaxed);
            return;
        }
        if let Some((root, s)) = self.sparse_root() {
            return root.sparse_writing(s, address, len);
        }
        {
            let range = (address, address + len);
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if crate::host::relay() {
                self.flights
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .declare(range, PREPARED.load(Ordering::Relaxed));
            }
            pending.insert(range);
            self.pending_len.store(pending.len(), Ordering::Relaxed);
        }
        let (from, to) = self.inside(address, len);
        // SAFETY: inside the mapping.
        let host =
            |a: usize, b: usize| unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let segments = &mut before.segments;
        let mut i = segments.partition_point(|(at, bytes)| at + bytes.len() <= from);
        let mut cur = from;
        while cur < to {
            let next_start = segments.get(i).map_or(to, |(at, _)| (*at).min(to));
            if cur < next_start {
                let mut gap = pooled(next_start - cur);
                gap.extend_from_slice(host(cur, next_start));
                segments.insert(i, (cur, gap));
                i += 1;
                cur = next_start;
            } else {
                let seg_end = segments[i].0 + segments[i].1.len();
                cur = cur.max(seg_end);
                i += 1;
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (e.g. a fence list read as -1). Returns the bytes
    /// written.
    fn stamp_synced_pages(
        &self,
        synced: &[usize],
        first: usize,
        last: usize,
        sparse_known_view_only: bool,
    ) {
        let mode = self.watched.load(Ordering::Relaxed);
        if first >= last || synced.is_empty() || mode == NOT_WATCHED {
            return;
        }
        let res = if mode == WATCHED_GUARDED {
            crate::watch::writes_guarded(first * PAGE, last * PAGE)
        } else {
            crate::watch::writes(first * PAGE, last * PAGE, true)
                .or_else(|| crate::watch::writes_guarded(first * PAGE, last * PAGE))
        };
        if let Some((now, _)) = res {
            let start = self.start as usize;
            let base = start / PAGE;
            let max_p = base + self.page_epochs.len();
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            for &page in synced.iter().filter(|p| (first..last).contains(p)) {
                if let Some(slot) = copied.get_mut(page.wrapping_sub(base)) {
                    *slot = (*slot).max(now);
                }
                if (mode == WATCHED_GUARDED || self.sparse.is_some())
                    && page >= base
                    && page < max_p
                {
                    let live = crate::watch::block_epoch(page * PAGE) & PAGE_EPOCH_MASK;
                    let is_view = (!sparse_known_view_only && mode == WATCHED_GUARDED && self.sparse.is_none())
                        || crate::watch::known_view(page * PAGE);
                    let val = if is_view { live } else { PAGE_FLAG_WW | live };
                    self.page_epochs[page - base].store(val, Ordering::Release);
                }
            }
        }
    }

    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.direct.is_some() || ranges.is_empty() {
            return;
        }
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.copy_back_done(ranges);
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::relay() {
            self.flights
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .done_into(ranges, &mut pending);
        } else {
            for range in ranges {
                pending.remove(range);
            }
        }
        self.pending_len.store(pending.len(), Ordering::Relaxed);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        drop(pending);
        if let Some((_, s)) = self.sparse_root() {
            if !crate::marks::filter_copy_back() {
                s.before_any.store(false, Ordering::Release);
                for w in s.before_bits.iter() {
                    w.store(0, Ordering::Release);
                }
                let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                give_back_tiles(before.drain().map(|(_, buf)| buf));
            }
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if !before.segments.is_empty() {
            before.unchanged.clear();
            for (_, bytes) in before.segments.drain(..) {
                give_back(bytes);
            }
        }
    }

    pub(crate) fn find_relay_pieces(&self, ranges: &[(usize, usize)]) -> RelayPieces {
        if self.gone.load(Ordering::Relaxed) || self.direct.is_some() || self.card.is_some() {
            return RelayPieces::Flat(Vec::new());
        }
        if let Some((root, s)) = self.sparse_root() {
            let start = root.start as usize;
            let marks_ptr = (!cfg!(test) && crate::marks::filter_copy_back())
                .then(crate::marks::words_ptr)
                .flatten();
            let mut dirty_words = Vec::new();
            let need_seen = ranges.windows(2).any(|w| w[0].1 > w[1].0);
            let mut seen = need_seen.then(crate::fx::Set::default);
            let before = s.before.lock().unwrap_or_else(|e| e.into_inner());
            if before.is_empty() {
                return RelayPieces::Sparse(Vec::new());
            }
            let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let mut candidates: Vec<(usize, usize, usize, usize)> = Vec::new();
            for &(from, to) in ranges {
                let mut at = from;
                while at < to {
                    let n = (PAGE - at % PAGE).min(to - at);
                    if let Some(s_set) = seen.as_mut()
                        && !s_set.insert((at, n))
                    {
                        at += n;
                        continue;
                    }
                    if let Some(mptr) = marks_ptr {
                        // SAFETY: `mptr` points to the 524,288-word persistent bitmap.
                        let (marked, w) = unsafe { crate::marks::is_word_bit_set(mptr, at) };
                        if !marked {
                            at += n;
                            continue;
                        }
                        if dirty_words.last().copied() != Some(w) {
                            dirty_words.push(w);
                        }
                    }
                    let tile = ((at - start) / PAGE) as u32;
                    let Some(old) = before.get(&tile) else {
                        at += n;
                        continue;
                    };
                    if let Some(t) = tiles.get(&tile) {
                        let off = at % PAGE;
                        candidates.push((at, t.data + off, n, old.as_ptr() as usize + off));
                    }
                    at += n;
                }
            }
            drop(tiles);
            crate::marks::note_dirty_words(&dirty_words);
            if candidates.is_empty() {
                return RelayPieces::Sparse(Vec::new());
            }
            let pieces_mu = Mutex::new(Vec::new());
            crate::host::in_parallel(&candidates, 8, |chunk| {
                let mut local = Vec::new();
                for &(at, data, n, old_ptr) in chunk {
                    // SAFETY: `before` lock is held across `in_parallel`; `data` points to `n` live tile bytes.
                    let host = unsafe { std::slice::from_raw_parts(data as *const u8, n) };
                    let old_slice = unsafe { std::slice::from_raw_parts(old_ptr as *const u8, n) };
                    if !slices_equal(host, old_slice) {
                        local.push((at, data, n));
                    }
                }
                if !local.is_empty() {
                    pieces_mu.lock().unwrap_or_else(|e| e.into_inner()).extend(local);
                }
            });
            let pieces = pieces_mu.into_inner().unwrap_or_else(|e| e.into_inner());
            return RelayPieces::Sparse(pieces);
        }
        let start = self.start as usize;
        let marks_ptr = (!cfg!(test) && crate::marks::filter_copy_back())
            .then(crate::marks::words_ptr)
            .flatten();
        let mut dirty_words = Vec::new();
        let need_seen = ranges.windows(2).any(|w| w[0].1 > w[1].0);
        let mut seen = need_seen.then(crate::fx::Set::default);
        let mut pieces = Vec::new();
        let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let segments = &before.segments;
        if segments.is_empty() {
            return RelayPieces::Flat(Vec::new());
        }
        for &(address, end) in ranges {
            if address >= end {
                continue;
            }
            let (from, to) = self.inside(address, end - address);
            if from < to && crate::wc::skip_back(&[(start + from, start + to)], (to - from) as u64)
            {
                continue;
            }
            let mut seg_idx = segments.partition_point(|(at, bytes)| at + bytes.len() <= from);
            let mut at = from;
            while at < to && seg_idx < segments.len() {
                let (taken, seg) = &segments[seg_idx];
                let seg_end = *taken + seg.len();
                if at < *taken {
                    at = (*taken).min(to);
                    continue;
                }
                let n = (PAGE - (start + at) % PAGE).min(to - at).min(seg_end - at);
                let w_opt = marks_ptr.and_then(|mptr| {
                    // SAFETY: `mptr` points to the 524,288-word persistent bitmap.
                    let (marked, w) = unsafe { crate::marks::is_word_bit_set(mptr, start + at) };
                    marked.then_some(w)
                });
                if (marks_ptr.is_none() || w_opt.is_some())
                    && seen.as_mut().is_none_or(|s_set| s_set.insert((at, n)))
                {
                    if let Some(w) = w_opt {
                        if dirty_words.last().copied() != Some(w) {
                            dirty_words.push(w);
                        }
                    }
                    // SAFETY: inside `self.data` mapping (`at + n <= self.len`).
                    let host = unsafe { std::slice::from_raw_parts(self.data.add(at), n) };
                    let old = &seg[at - *taken..at - *taken + n];
                    if !slices_equal(host, old) {
                        pieces.push((at, n));
                    }
                }
                at += n;
                if at >= seg_end {
                    seg_idx += 1;
                }
            }
        }
        crate::marks::note_dirty_words(&dirty_words);
        RelayPieces::Flat(pieces)
    }

    pub(crate) fn relay_merge_pieces(&self, pieces: &RelayPieces) -> usize {
        if self.gone.load(Ordering::Relaxed) {
            return 0;
        }
        match pieces {
            RelayPieces::Flat(items) => self.relay_merge(items),
            RelayPieces::Sparse(items) => {
                if let Some((root, s)) = self.sparse_root() {
                    root.sparse_relay_merge(s, items)
                } else {
                    0
                }
            }
        }
    }

    fn relay_merge(&self, pieces: &[(usize, usize)]) -> usize {
        if pieces.is_empty() {
            return 0;
        }
        let start = self.start as usize;
        let mode = self.watched.load(Ordering::Relaxed);
        let mut written = 0usize;
        let mut synced = Vec::new();
        let mut min_addr = usize::MAX;
        let mut max_addr = 0usize;
        {
            let _m = self.merging.read().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let segments = &mut before.segments;
            let mut now_buf = pooled(PAGE);
            now_buf.resize(PAGE, 0);
            let mut title_buf = pooled(PAGE);
            title_buf.resize(PAGE, 0);
            let mut runs: Vec<(usize, usize)> = Vec::new();

            for &(at, n) in pieces {
                if n == 0 || n > PAGE {
                    continue;
                }
                // SAFETY: `self.data` covers `[at..at + n)` inside shadow bounds.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.data.add(at), now_buf.as_mut_ptr(), n);
                }
                let mut cur = at;
                let end = at + n;
                let mut seg_idx = segments.partition_point(|(sa, sb)| sa + sb.len() <= cur);
                while cur < end && seg_idx < segments.len() {
                    let (taken, seg) = &mut segments[seg_idx];
                    let seg_end = *taken + seg.len();
                    if cur < *taken {
                        cur = (*taken).min(end);
                        continue;
                    }
                    let sub_n = (end - cur).min(seg_end - cur);
                    let now_sub = &now_buf[cur - at..cur - at + sub_n];
                    let held = &mut seg[cur - *taken..cur - *taken + sub_n];
                    if !slices_equal(now_sub, held) {
                        let title_addr = start + cur;
                        let title_slice = &mut title_buf[..sub_n];
                        if crate::host::read_into(title_addr as *const u8, title_slice) {
                            if merge_piece_runs(title_addr, now_sub, held, title_slice, &mut runs) {
                                written +=
                                    put_changed_runs_pre(title_addr, title_slice, &mut runs, mode);
                            }
                            if sub_n == PAGE && title_addr % PAGE == 0 {
                                synced.push(title_addr / PAGE);
                                min_addr = min_addr.min(title_addr);
                                max_addr = max_addr.max(title_addr + sub_n);
                            }
                        }
                    }
                    cur += sub_n;
                    if cur >= seg_end {
                        seg_idx += 1;
                    }
                }
            }
            give_back(now_buf);
            give_back(title_buf);
        }
        if !synced.is_empty() && min_addr < max_addr {
            self.stamp_synced_pages(&synced, min_addr / PAGE, max_addr.div_ceil(PAGE), false);
        }
        written
    }

    fn sparse_relay_merge(&self, s: &Sparse, pieces: &[(usize, usize, usize)]) -> usize {
        if pieces.is_empty() {
            return 0;
        }
        let start = self.start as usize;
        let mode = self.watched.load(Ordering::Relaxed);
        let written = std::sync::atomic::AtomicUsize::new(0);
        let synced_pages = Mutex::new(Vec::<usize>::new());
        {
            let _m = self.merging.read().unwrap_or_else(|e| e.into_inner());
            let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
            let work: Vec<(usize, usize, usize, usize)> = pieces
                .iter()
                .filter_map(|&(at, data, n)| {
                    if n == 0 || n > PAGE {
                        return None;
                    }
                    let old = before.get_mut(&(((at - start) / PAGE) as u32))?;
                    let off = at % PAGE;
                    if off + n > old.len() {
                        return None;
                    }
                    Some((at, data, n, old.as_mut_ptr() as usize + off))
                })
                .collect();
            if !work.is_empty() {
                crate::host::in_parallel(&work, 8, |chunk| {
                    thread_local! {
                        static RELAY_SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
                            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
                    }
                    RELAY_SCRATCH.with_borrow_mut(|(now_buf, title_buf)| {
                        if now_buf.len() != PAGE {
                            now_buf.resize(PAGE, 0);
                            title_buf.resize(PAGE, 0);
                        }
                        let mut runs: Vec<(usize, usize)> = Vec::new();
                        let mut local_synced = Vec::new();
                        for &(at, data, n, old_ptr) in chunk {
                            // SAFETY: live tile view & snapshot slice exclusively indexed per tile.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    data as *const u8,
                                    now_buf.as_mut_ptr(),
                                    n,
                                );
                            }
                            let now_sub = &now_buf[..n];
                            let held =
                                unsafe { std::slice::from_raw_parts_mut(old_ptr as *mut u8, n) };
                            if slices_equal(now_sub, held) {
                                continue;
                            }
                            let title_slice = &mut title_buf[..n];
                            if !crate::host::read_into(at as *const u8, title_slice) {
                                continue;
                            }
                            if merge_piece_runs(at, now_sub, held, title_slice, &mut runs) {
                                written.fetch_add(
                                    put_changed_runs_pre(at, title_slice, &mut runs, mode),
                                    Ordering::Relaxed,
                                );
                            }
                            if n == PAGE && at % PAGE == 0 {
                                local_synced.push(at / PAGE);
                            }
                        }
                        if !local_synced.is_empty() {
                            synced_pages
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .extend(local_synced);
                        }
                    });
                });
            }
        }
        let written = written.into_inner();
        let mut synced = synced_pages.into_inner().unwrap_or_else(|e| e.into_inner());
        if !synced.is_empty() {
            synced.sort_unstable();
            synced.dedup();
            let mut i = 0;
            while i < synced.len() {
                let run_start = i;
                let r0 = synced[i];
                let mut r1 = r0 + 1;
                while i + 1 < synced.len() && synced[i + 1] == r1 {
                    i += 1;
                    r1 += 1;
                }
                self.stamp_synced_pages(&synced[run_start..=i], r0, r1, true);
                i += 1;
            }
        }
        written
    }

    pub(crate) fn writes_pending(&self) -> bool {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.writes_pending();
        }
        self.pending_len.load(Ordering::Relaxed) > 0
    }

    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.writes_pending_in(from, to);
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, b)| a < to && b > from)
    }

    fn stale_pages_in(&self, a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
        let base = self.start as usize / PAGE;
        let first = (a / PAGE).max(base);
        let last = e.div_ceil(PAGE).min(base + self.len as usize / PAGE);
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut stale = Vec::new();
        for p in first..last {
            let Some(&last_copied) = copied.get(p.wrapping_sub(base)) else {
                continue;
            };
            if last_copied == 0
                || written
                    .binary_search_by_key(&p, |&(wp, _)| wp)
                    .ok()
                    .is_some_and(|i| written[i].1 > last_copied)
            {
                stale.push(p);
            }
        }
        stale
    }

    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        if self.direct.is_some() {
            return false;
        }
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.stale_under_writes(address, len);
        }
        let (start, end_all) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.max(start);
        let end = address.saturating_add(len).min(end_all);
        if from >= end {
            return false;
        }
        let busy: Vec<(usize, usize)> = joined(
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, b)| a < end && b > from)
                .map(|(a, b)| (a.max(from), b.min(end)))
                .collect(),
        );
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        for (a, e) in busy {
            let Some((_, written)) = crate::watch::asked(a, e) else {
                return true;
            };
            if !self.stale_pages_in(a, e, &written).is_empty() {
                return true;
            }
        }
        false
    }

    /// Stage 2 selective merge for `[address, address + len)` overlapping `pending`.
    /// Returns `true` if caller must still wait for an overlapping flight to land.
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
    ) -> bool {
        if self.direct.is_some() {
            return false;
        }
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.merge_under_writes(address, len, runs_left);
        }
        let (start, end_all) = (self.start as usize, (self.start + self.len) as usize);
        let end = address.saturating_add(len).min(end_all);
        let from = address.max(start);
        if from >= end {
            return false;
        }
        let busy: Vec<(usize, usize)> = joined(
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, b)| a < end && b > from)
                .map(|(a, b)| (a.max(from), b.min(end)))
                .collect(),
        );
        if busy.is_empty() {
            return false;
        }
        let mode = self.watched.load(Ordering::Relaxed);
        if mode == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        let base = start / PAGE;
        let max_p = base + self.page_epochs.len();
        let stamp_done = |stamped_pages: &[usize], now: u64| {
            if stamped_pages.is_empty() {
                return;
            }
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            for &p in stamped_pages {
                if let Some(slot) = copied.get_mut(p.wrapping_sub(base)) {
                    *slot = (*slot).max(now);
                }
                if (mode == WATCHED_GUARDED || self.sparse.is_some()) && p >= base && p < max_p {
                    let live = crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK;
                    let is_view = (mode == WATCHED_GUARDED && self.sparse.is_none())
                        || crate::watch::known_view(p * PAGE);
                    let val = if is_view { live } else { PAGE_FLAG_WW | live };
                    self.page_epochs[p - base].store(val, Ordering::Release);
                }
            }
        };
        let mut need_wait = false;
        if let Some((_, s)) = self.sparse_root() {
            'busy_sparse: for (a, e) in busy {
                if !self.writes_pending_in(a, e) {
                    continue;
                }
                let views = self.tiles_of(s, a, e);
                if views.is_empty() {
                    continue;
                }
                let mut stale_views: Vec<(usize, usize, usize)> = Vec::new();
                let mut priv_runs: Vec<(usize, usize, usize)> = Vec::new();
                let flush_priv = |runs: &mut Vec<(usize, usize, usize)>,
                                      stale_out: &mut Vec<(usize, usize, usize)>,
                                      wait_flag: &mut bool|
                 -> u64 {
                    if runs.is_empty() {
                        return 0;
                    }
                    let r0 = runs[0].1;
                    let r1 = runs.last().unwrap().1 + PAGE;
                    let Some((wnow, written)) = crate::watch::asked(r0, r1)
                        .or_else(|| crate::watch::writes(r0, r1, false))
                    else {
                        note_stale(1);
                        *wait_flag = true;
                        runs.clear();
                        return 0;
                    };
                    let stale_ps = self.stale_pages_in(r0, r1, &written);
                    for &(p, va, data) in runs.iter() {
                        if stale_ps.binary_search(&p).is_ok() {
                            stale_out.push((p, va, data));
                        }
                    }
                    runs.clear();
                    wnow
                };
                let mut max_now = 1u64;
                for &(va, data, _, _) in &views {
                    let p = va / PAGE;
                    if crate::watch::known_view(va) {
                        max_now = max_now.max(flush_priv(&mut priv_runs, &mut stale_views, &mut need_wait));
                        if need_wait {
                            break 'busy_sparse;
                        }
                        let ep_stale = p < base
                            || p >= max_p
                            || self.page_epochs[p - base].load(Ordering::Acquire)
                                != crate::watch::block_epoch(va);
                        if ep_stale {
                            stale_views.push((p, va, data));
                        }
                    } else {
                        if let Some(&(prev_p, _, _)) = priv_runs.last()
                            && prev_p + 1 != p
                        {
                            max_now = max_now.max(flush_priv(
                                &mut priv_runs,
                                &mut stale_views,
                                &mut need_wait,
                            ));
                            if need_wait {
                                break 'busy_sparse;
                            }
                        }
                        priv_runs.push((p, va, data));
                    }
                }
                max_now = max_now.max(flush_priv(&mut priv_runs, &mut stale_views, &mut need_wait));
                if need_wait {
                    break 'busy_sparse;
                }
                if stale_views.is_empty() {
                    continue;
                }
                let mut stamped_pages = Vec::new();
                let mut merged_pages = 0u64;
                let mut merged_runs = 0u64;
                let mut merged_bytes = 0u64;
                {
                    let _m = self.merging.write().unwrap_or_else(|e| e.into_inner());
                    let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                    let mut buf = pooled(PAGE);
                    buf.resize(PAGE, 0);
                    for (page, va, data) in stale_views {
                        let lo = va.max(a);
                        let hi = (va + PAGE).min(e);
                        let n = hi - lo;
                        let tile = (va - start) / PAGE;
                        let Some(seg) = before.get_mut(&(tile as u32)) else {
                            if !self.writes_pending_in(lo, hi)
                                || !s.before_any.load(Ordering::Acquire)
                            {
                                continue;
                            }
                            note_stale(3);
                            need_wait = true;
                            break;
                        };
                        if !crate::host::read_into(lo as *const u8, &mut buf[..n]) {
                            note_stale(3);
                            need_wait = true;
                            break;
                        }
                        let tile_off = lo - va;
                        // SAFETY: live mapped tile view at `data + tile_off` for `n` bytes.
                        let host_slice = unsafe {
                            std::slice::from_raw_parts_mut((data as *mut u8).add(tile_off), n)
                        };
                        let seg_slice = &mut seg[tile_off..tile_off + n];
                        let runs = dword_runs(lo, host_slice, &buf[..n], 0);
                        if runs.len() > *runs_left {
                            note_stale(2);
                            need_wait = true;
                            break;
                        }
                        *runs_left -= runs.len();
                        merged_pages += 1;
                        merged_runs += runs.len() as u64;
                        for (r_from, r_len) in runs {
                            merged_bytes += r_len as u64;
                            host_slice[r_from..r_from + r_len]
                                .copy_from_slice(&buf[r_from..r_from + r_len]);
                            seg_slice[r_from..r_from + r_len]
                                .copy_from_slice(&buf[r_from..r_from + r_len]);
                        }
                        if lo == va && hi == va + PAGE {
                            stamped_pages.push(page);
                        }
                    }
                    give_back(buf);
                }
                MERGED[0].fetch_add(merged_pages, Ordering::Relaxed);
                MERGED[1].fetch_add(merged_runs, Ordering::Relaxed);
                MERGED[2].fetch_add(merged_bytes, Ordering::Relaxed);
                stamp_done(&stamped_pages, max_now);
                if need_wait {
                    break 'busy_sparse;
                }
            }
            return need_wait;
        }
        'busy: for (a, e) in busy {
            let written_opt = if mode == 1 {
                crate::watch::asked(a, e).or_else(|| crate::watch::writes(a, e, false))
            } else {
                crate::watch::writes(a, e, true)
            };
            let Some((now, written)) = written_opt else {
                note_stale(1);
                return true;
            };
            let stale = self.stale_pages_in(a, e, &written);
            if stale.is_empty() {
                continue;
            }
            let mut stamped_pages = Vec::new();
            let mut merged_pages = 0u64;
            let mut merged_runs = 0u64;
            let mut merged_bytes = 0u64;
            {
                let _m = self.merging.write().unwrap_or_else(|e| e.into_inner());
                if let Some(card) = &self.card {
                    let mut buf = pooled(PAGE);
                    buf.resize(PAGE, 0);
                    for &page in &stale {
                        let lo = (page * PAGE).max(a);
                        let hi = ((page + 1) * PAGE).min(e);
                        let n = hi - lo;
                        if !crate::host::read_into(lo as *const u8, &mut buf[..n]) {
                            note_stale(3);
                            need_wait = true;
                            break;
                        }
                        let off = lo - start;
                        // SAFETY: `self.data + off..+n` is mapped `card.staging`.
                        let host_slice =
                            unsafe { std::slice::from_raw_parts_mut(self.data.add(off), n) };
                        let runs = dword_runs(lo, host_slice, &buf[..n], 0);
                        if runs.len() > *runs_left {
                            note_stale(2);
                            need_wait = true;
                            break;
                        }
                        *runs_left -= runs.len();
                        merged_pages += 1;
                        merged_runs += runs.len() as u64;
                        for (r_from, r_len) in runs {
                            merged_bytes += r_len as u64;
                            host_slice[r_from..r_from + r_len]
                                .copy_from_slice(&buf[r_from..r_from + r_len]);
                            card.mark_dirty(off + r_from, off + r_from + r_len);
                        }
                        if lo == page * PAGE && hi == (page + 1) * PAGE {
                            stamped_pages.push(page);
                        }
                    }
                    give_back(buf);
                } else {
                    let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                    let Before {
                        segments,
                        unchanged,
                    } = &mut *before;
                    let mut buf = pooled(PAGE);
                    buf.resize(PAGE, 0);
                    for &page in &stale {
                        let lo = (page * PAGE).max(a);
                        let hi = ((page + 1) * PAGE).min(e);
                        let seg_lo = lo - start;
                        let seg_hi = hi - start;
                        // Verify full segment coverage before reading/updating.
                        let mut chk = seg_lo;
                        let mut sidx =
                            segments.partition_point(|(sa, sb)| sa + sb.len() <= chk);
                        while chk < seg_hi && sidx < segments.len() {
                            let (sa, ref sb) = segments[sidx];
                            if chk < sa {
                                break;
                            }
                            chk = (sa + sb.len()).min(seg_hi);
                            sidx += 1;
                        }
                        if chk < seg_hi {
                            note_stale(3);
                            need_wait = true;
                            break;
                        }
                        let n = hi - lo;
                        if !crate::host::read_into(lo as *const u8, &mut buf[..n]) {
                            note_stale(3);
                            need_wait = true;
                            break;
                        }
                        // SAFETY: `self.data + seg_lo..+n` is mapped inside shadow bounds.
                        let host_slice = unsafe {
                            std::slice::from_raw_parts_mut(self.data.add(seg_lo), n)
                        };
                        let runs = dword_runs(lo, host_slice, &buf[..n], 0);
                        if runs.len() > *runs_left {
                            note_stale(2);
                            need_wait = true;
                            break;
                        }
                        *runs_left -= runs.len();
                        merged_pages += 1;
                        merged_runs += runs.len() as u64;
                        for (r_from, r_len) in runs {
                            merged_bytes += r_len as u64;
                            let src = &buf[r_from..r_from + r_len];
                            host_slice[r_from..r_from + r_len].copy_from_slice(src);
                            let mut cur = seg_lo + r_from;
                            let r_end = cur + r_len;
                            let mut si =
                                segments.partition_point(|(sa, sb)| sa + sb.len() <= cur);
                            while cur < r_end && si < segments.len() {
                                let (sa, ref mut sb) = segments[si];
                                let s_end = sa + sb.len();
                                let w_len = (r_end - cur).min(s_end - cur);
                                let buf_off = r_from + (cur - (seg_lo + r_from));
                                sb[cur - sa..cur - sa + w_len]
                                    .copy_from_slice(&buf[buf_off..buf_off + w_len]);
                                cur += w_len;
                                si += 1;
                            }
                        }
                        if !unchanged.pages.is_empty()
                            && lo >= unchanged.start
                            && hi <= unchanged.end
                        {
                            let idx = page - unchanged.start / PAGE;
                            if let Some(slot) = unchanged.pages.get_mut(idx) {
                                *slot = false;
                            }
                        }
                        if lo == page * PAGE && hi == (page + 1) * PAGE {
                            stamped_pages.push(page);
                        }
                    }
                    give_back(buf);
                }
            }
            MERGED[0].fetch_add(merged_pages, Ordering::Relaxed);
            MERGED[1].fetch_add(merged_runs, Ordering::Relaxed);
            MERGED[2].fetch_add(merged_bytes, Ordering::Relaxed);
            stamp_done(&stamped_pages, now);
            if need_wait {
                break 'busy;
            }
        }
        need_wait
    }

    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        if len == 0 || self.gone.load(Ordering::Relaxed) {
            return 0;
        }
        if self.direct.is_some() || self.card.is_some() {
            return 0;
        }
        if let Some((root, s)) = self.sparse_root() {
            return root.sparse_back(s, address, len);
        }
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if from < to && crate::wc::skip_back(&[(start + from, start + to)], (to - from) as u64) {
            self.copy_back_done(&[(address, address + len)]);
            return 0;
        }
        let mut written = 0;
        let mut synced = Vec::new();
        {
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let Before {
                segments,
                unchanged,
            } = &mut *before;
            if from < to && !segments.is_empty() {
                let first_at = segments[0].0;
                let last_end = segments.last().map_or(first_at, |(at, b)| at + b.len());
                unchanged.begin(start + first_at, start + last_end);
                let mode = self.watched.load(Ordering::Relaxed);
                let filter_marks = crate::marks::filter_copy_back();
                let mut dirty_words = Vec::new();
                let mut title: Option<Vec<u8>> = None;
                let mut seg_idx = segments.partition_point(|(at, bytes)| at + bytes.len() <= from);
                let mut at = from;
                while at < to && seg_idx < segments.len() {
                    let (taken, seg) = &mut segments[seg_idx];
                    let seg_end = *taken + seg.len();
                    if at < *taken {
                        at = (*taken).min(to);
                        continue;
                    }
                    let n = (PAGE - (start + at) % PAGE).min(to - at).min(seg_end - at);
                    if filter_marks {
                        if !crate::marks::is_page_marked(start + at) {
                            at += n;
                            if at >= seg_end {
                                seg_idx += 1;
                            }
                            continue;
                        }
                        let w = crate::marks::word_index(start + at);
                        if dirty_words.last().copied() != Some(w) {
                            dirty_words.push(w);
                        }
                    }
                    // SAFETY: inside the mapping; only the submitting thread
                    // writes it.
                    let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let old = &mut seg[at - *taken..at - *taken + n];
                    if unchanged.differs(start + at, host, old) {
                        let buf = title.get_or_insert_with(|| {
                            let mut v = pooled(PAGE);
                            v.resize(PAGE, 0);
                            v
                        });
                        let title_slice = &mut buf[..n];
                        if crate::host::read_into((start + at) as *const u8, title_slice) {
                            if let Some((dirty_start, dirty_end)) =
                                merge_gpu_writes_mut(title_slice, host, old)
                            {
                                let dirty_len = dirty_end - dirty_start;
                                let dst = start + at + dirty_start;
                                if mode == 1
                                    || !crate::watch::write_beside(
                                        dst,
                                        &title_slice[dirty_start..dirty_end],
                                    )
                                {
                                    if mode != 1 {
                                        crate::watch::open_for_sync_write(dst, dirty_len);
                                    }
                                    crate::host::write_mapped(
                                        dst as *mut u8,
                                        title_slice[dirty_start..].as_ptr(),
                                        dirty_len,
                                    );
                                }
                                written += dirty_len;
                            }
                            synced.push((start + at) / PAGE);
                        }
                    }
                    at += n;
                    if at >= seg_end {
                        seg_idx += 1;
                    }
                }
                crate::marks::note_dirty_words(&dirty_words);
                if let Some(buf) = title {
                    give_back(buf);
                }
            }
        }
        let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
        let mode = self.watched.load(Ordering::Relaxed);
        if first < last && !synced.is_empty() && mode != NOT_WATCHED {
            self.stamp_synced_pages(&synced, first, last, false);
            static BACK_QUIET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let back_quiet = *BACK_QUIET.get_or_init(|| {
                boxon_core::env::var_os("BOXON_BACK_QUIET").is_some_and(|v| v == "1")
            });
            if back_quiet && mode == 1 {
                let mut sorted: Vec<usize> =
                    synced.into_iter().filter(|p| (first..last).contains(p)).collect();
                sorted.sort_unstable();
                sorted.dedup();
                let mut i = 0;
                while i < sorted.len() {
                    let run_start = sorted[i];
                    let mut run_end = run_start + 1;
                    while i + 1 < sorted.len() && sorted[i + 1] == run_end {
                        i += 1;
                        run_end += 1;
                    }
                    crate::watch::reset_write_watch(
                        run_start * PAGE,
                        (run_end - run_start) * PAGE,
                    );
                    i += 1;
                }
            }
        }
        self.copy_back_done(&[(address, address + len)]);
        written
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        self.update_lazily(address, len, false)
    }

    /// Refreshes multiple sorted non-overlapping `[from, to)` byte spans of
    /// this shadow in one batch, coalescing adjacent `GetWriteWatch` syscalls
    /// when spans share or border the same 64 KiB page.
    pub(crate) fn update_spans(&self, spans: &[(usize, usize)], lazy: bool) -> usize {
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.update_spans(spans, lazy);
        }
        let mode = self.watched.load(Ordering::Relaxed);
        let guarded_epochs =
            mode == WATCHED_GUARDED && sparse_epochs_enabled() && !self.page_epochs.is_empty();
        if spans.len() <= 1
            || self.direct.is_some()
            || (mode != 1 && !guarded_epochs)
        {
            return spans
                .iter()
                .map(|&(from, to)| self.update_lazily(from, to.saturating_sub(from), lazy))
                .sum();
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut clamped: Vec<(usize, usize)> = spans
            .iter()
            .filter_map(|&(a, b)| {
                let (from, to) = (a.max(start), b.min(end));
                (from < to).then_some((from, to))
            })
            .collect();
        if self.pending_len.load(Ordering::Relaxed) != 0 && !clamped.is_empty() {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                let mut free = Vec::with_capacity(clamped.len());
                for (mut cur, to) in clamped {
                    let mut busy: Vec<(usize, usize)> = pending
                        .iter()
                        .copied()
                        .filter(|&(a, b)| a < to && b > cur)
                        .map(|(a, b)| (a.max(cur), b.min(to)))
                        .collect();
                    if busy.is_empty() {
                        free.push((cur, to));
                        continue;
                    }
                    busy.sort_unstable();
                    for (a, b) in busy {
                        if cur < a {
                            free.push((cur, a));
                        }
                        cur = cur.max(b);
                    }
                    if cur < to {
                        free.push((cur, to));
                    }
                }
                clamped = free;
            }
        }
        if clamped.is_empty() {
            return 0;
        }
        if clamped.len() <= 1 {
            let (from, to) = clamped[0];
            return self.update_free(from, to, lazy);
        }
        if !self.page_epochs.is_empty() {
            let base = start / PAGE;
            let max_p = base + self.page_epochs.len();
            let mut dirty_only: Vec<(usize, usize)> = Vec::new();
            let mut any_clean = false;
            crate::watch::with_ahead_pages(|page_in_ahead| {
                for (idx, &(from, to)) in clamped.iter().enumerate() {
                    let p0 = from / PAGE;
                    let p1 = (to - 1) / PAGE;
                    let clean = from >= (p0 * PAGE).max(start)
                        && to <= ((p1 + 1) * PAGE).min(end)
                        && p1 < max_p
                        && (p0..=p1).all(|p| {
                            let ep = self.page_epochs[p - base].load(Ordering::Acquire);
                            let masked = ep & PAGE_EPOCH_MASK;
                            if masked == 0 {
                                return false;
                            }
                            let live = crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK;
                            if (ep & PAGE_FLAG_WW) != 0 {
                                masked == live && page_in_ahead(p)
                            } else {
                                guarded_epochs && masked == live
                            }
                        });
                    if clean {
                        if !any_clean {
                            any_clean = true;
                            dirty_only.extend_from_slice(&clamped[..idx]);
                        }
                        #[cfg(feature = "diagnostics")]
                        {
                            use crate::copystat::{C, add};
                            let n = (to - from) as u64;
                            add(C::Checked, n);
                            add(C::Unchanged, n);
                            add(C::Skipped, 1);
                            add(C::SkippedBytes, n);
                        }
                    } else if any_clean {
                        dirty_only.push((from, to));
                    }
                }
            });
            if any_clean {
                if dirty_only.is_empty() {
                    return 0;
                }
                clamped = dirty_only;
            }
        }
        let mut copied = 0usize;
        let mut pre_buf: Vec<u64> = Vec::new();
        let mut marks: Vec<(usize, u64)> = Vec::new();
        let mut i = 0;
        while i < clamped.len() {
            let c_start = clamped[i].0;
            let mut c_end = clamped[i].1;
            let mut last_page = (c_end - 1) / PAGE;
            let mut j = i + 1;
            while j < clamped.len() {
                let next_first_page = clamped[j].0 / PAGE;
                if next_first_page > last_page + 1 {
                    break;
                }
                c_end = c_end.max(clamped[j].1);
                last_page = (c_end - 1) / PAGE;
                j += 1;
            }
            if j - i == 1 {
                let (from, to) = clamped[i];
                copied += self.update_free(from, to, lazy);
            } else {
                let (cp0, cp1) = (c_start / PAGE, (c_end - 1) / PAGE);
                let base = start / PAGE;
                let all_ww = !guarded_epochs
                    || (cp1 < base + self.page_epochs.len()
                        && (cp0..=cp1).all(|p| {
                            (self.page_epochs[p - base].load(Ordering::Relaxed) & PAGE_FLAG_WW) != 0
                        }));
                let skip = cold_skip();
                marks.clear();
                pre_buf.clear();
                if all_ww && !self.page_epochs.is_empty() {
                    pre_buf.extend((cp0..=cp1).map(|p| crate::watch::block_epoch(p * PAGE)));
                }
                if all_ww
                    && let Some((now, written)) =
                        crate::watch::writes_marked(c_start, c_end, false, skip.then_some(&mut marks))
                {
                    let subs = if written.is_empty() {
                        Vec::new()
                    } else {
                        crate::watch::subpages(c_start, c_end)
                    };
                    let marks = skip.then_some(marks.as_slice());
                    for &(from, to) in &clamped[i..j] {
                        let p0 = from / PAGE;
                        let p1 = to.div_ceil(PAGE);
                        let w0 = written.partition_point(|&(p, _)| p < p0);
                        let w1 = written.partition_point(|&(p, _)| p < p1);
                        let s0 = subs.partition_point(|&(p, ..)| p < p0);
                        let s1 = subs.partition_point(|&(p, ..)| p < p1);
                        let n = self.copy_stale(
                            from,
                            to,
                            now,
                            &written[w0..w1],
                            &subs[s0..s1],
                            marks,
                        );
                        copied += n;
                        if !pre_buf.is_empty() {
                            let lo_p = from / PAGE;
                            let hi_p = (to - 1) / PAGE;
                            let off = lo_p - cp0;
                            self.stamp_page_epochs_with(
                                from,
                                to,
                                lo_p,
                                hi_p,
                                &pre_buf[off..=hi_p - cp0],
                                PAGE_FLAG_WW,
                            );
                        }
                        #[cfg(feature = "diagnostics")]
                        {
                            use crate::copystat::{C, add};
                            add(C::Checked, (to - from) as u64);
                            add(C::Unchanged, (to - from).saturating_sub(n) as u64);
                        }
                    }
                } else {
                    for &(from, to) in &clamped[i..j] {
                        copied += self.update_free(from, to, lazy);
                    }
                }
            }
            i = j;
        }
        copied
    }

    /// [`Shadow::update`]; `lazy`: the tiles of a sparse copy that did not
    /// change the last times are looked at less often.
    pub(crate) fn update_lazily(&self, address: usize, len: usize, lazy: bool) -> usize {
        if self.direct.is_some() {
            return 0;
        }
        if let Some(root) = self.sparse.as_ref().and_then(|s| s.of.as_ref()) {
            return root.update_lazily(address, len, lazy);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        // Most ranges refreshed in a submission have none: ask the count
        // first, not the lock.
        let mut busy: Vec<(usize, usize)> = if self.pending_len.load(Ordering::Relaxed) == 0 {
            Vec::new()
        } else {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect()
        };
        if !self.watched_known() {
            let owned = self.card_owned.lock().unwrap_or_else(|e| e.into_inner());
            if !owned.is_empty() {
                let before = busy.len();
                busy.extend(owned.overlapping(from, to));
                let left: usize = busy[before..]
                    .iter()
                    .map(|&(a, e)| e.min(to) - a.max(from))
                    .sum();
                if left != 0 {
                    crate::wc::unwatched(left as u64);
                }
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a, lazy);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to, lazy);
            }
            return bytes;
        }
        self.update_free(from, to, lazy)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize, lazy: bool) -> usize {
        // Diagnostics (`BOXON_ALWAYS_COPY`): 1 no write watch and no
        // guard, every copy taken again once a frame, every tile looked at
        // (slow); 2 only every tile looked at (no waiting 2 to 16 frames for
        // one that had not changed); 3 only guarded memory taken again each
        // frame (a guard does not see a write through another view of the
        // page). They tell which of these leaves a copy stale.
        static ALWAYS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let always = *ALWAYS
            .get_or_init(|| boxon_core::env::var_result("BOXON_ALWAYS_COPY").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        let mut mode = self.watched.load(Ordering::Relaxed);
        let forced = always == 1 || always == 3 && mode == WATCHED_GUARDED;
        if forced {
            mode = NOT_WATCHED;
        }
        let lazy = lazy && !forced && always != 2;
        if !forced && mode == WATCHED_GUARDED {
            if !self.page_epochs.is_empty() {
                return self.update_guarded_pages(from, to, lazy);
            }
            // Subdivide large guarded spans into 8 MiB chunks so a single write
            // fault in one corner of a 174 MiB buffer does not invalidate
            // `clean_spans` or scan all 2,784 pages on every submission.
            const SPAN_CHUNK: usize = 8 << 20;
            if to - from > SPAN_CHUNK {
                let mut copied = 0usize;
                let mut at = from;
                while at < to {
                    let next = ((at + SPAN_CHUNK) & !(SPAN_CHUNK - 1)).min(to);
                    let next = if next <= at { (at + SPAN_CHUNK).min(to) } else { next };
                    copied += self.update_guarded_chunk(at, next, lazy);
                    at = next;
                }
                return copied;
            }
            return self.update_guarded_chunk(from, to, lazy);
        } else if mode != NOT_WATCHED {
            let skip = cold_skip();
            let mut marks = Vec::new();
            let start = self.start as usize;
            let base = start / PAGE;
            let (p0, p1) = (from / PAGE, (to - 1) / PAGE);
            if mode == 1
                && !self.page_epochs.is_empty()
                && p1 < base + self.page_epochs.len()
                && crate::watch::ahead_covers(from, to).is_some()
                && (p0..=p1).all(|p| {
                    let ep = self.page_epochs[p - base].load(Ordering::Acquire);
                    (ep & PAGE_FLAG_WW) != 0
                        && (ep & PAGE_EPOCH_MASK) != 0
                        && (ep & PAGE_EPOCH_MASK)
                            == (crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK)
                })
            {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    let n = (to - from) as u64;
                    add(C::Checked, n);
                    add(C::Unchanged, n);
                    add(C::Skipped, 1);
                    add(C::SkippedBytes, n);
                }
                return 0;
            }
            let pre: Vec<u64> = if !self.page_epochs.is_empty() {
                (p0..=p1).map(|p| crate::watch::block_epoch(p * PAGE)).collect()
            } else {
                Vec::new()
            };
            // Probe write-watch first; if that fails and guard succeeds, mark
            // this shadow as guarded so subsequent calls skip GetWriteWatch.
            if let Some((now, written)) =
                crate::watch::writes_marked(from, to, false, skip.then_some(&mut marks))
            {
                self.watched.store(1, Ordering::Relaxed);
                let subs = if written.is_empty() {
                    Vec::new()
                } else {
                    crate::watch::subpages(from, to)
                };
                let copied =
                    self.copy_stale(from, to, now, &written, &subs, skip.then_some(marks.as_slice()));
                if !pre.is_empty() {
                    self.stamp_page_epochs_with(from, to, p0, p1, &pre, PAGE_FLAG_WW);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            let ge = crate::watch::region_epoch(from, to);
            let mut g_marks = Vec::new();
            if let Some((now, written)) =
                crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut g_marks))
            {
                self.watched.store(WATCHED_GUARDED, Ordering::Relaxed);
                let copied =
                    self.copy_stale(from, to, now, &written, &[], skip.then_some(g_marks.as_slice()));
                if !self.page_epochs.is_empty() {
                    self.stamp_page_epochs(from, to, p0, p1, &pre);
                } else if crate::watch::region_epoch(from, to) == ge {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((from, to), ge);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            // A sparse shadow spans a 2 GiB chunk that may contain both
            // watchable mapped/private regions and unmapped holes: one
            // unwatchable sub-range must not permanently disable watching for
            // the rest of the chunk.
            if self.sparse.is_none() {
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
        }
        // shortcut: memory that cannot be watched (unmapped, mostly) is copied
        // once a frame.
        self.update_unwatched(from, to, lazy)
    }

    /// Collects write-watch spans in `[address, address + len)` that still
    /// need `ask_once` queries (skipping `known_view` guarded pages inside
    /// `WATCHED_GUARDED` 2 GiB sparse chunks while batching `MEM_PRIVATE` pages).
    pub(crate) fn push_ask_spans(
        &self,
        address: usize,
        len: usize,
        out: &mut Vec<(usize, usize, usize)>,
    ) {
        if len == 0 || self.is_direct() {
            return;
        }
        if let Some((root, _)) = self.sparse_root() {
            let Some(end) = address.checked_add(len) else {
                return;
            };
            let (rstart, rend) = (root.start as usize, (root.start + root.len) as usize);
            let (from, to) = (address.max(rstart), end.min(rend));
            if from >= to {
                return;
            }
            if root.is_guarded_known() {
                if !sparse_epochs_enabled() || root.page_epochs.is_empty() {
                    return;
                }
                let base = rstart / PAGE;
                let (p0, p1) = (from / PAGE, (to - 1) / PAGE);
                if p1 < base + root.page_epochs.len()
                    && (p0..=p1).all(|p| {
                        let ep = root.page_epochs[p - base].load(Ordering::Relaxed);
                        ep != 0 && (ep & PAGE_FLAG_WW) == 0
                    })
                {
                    return;
                }
            }
            if !crate::watch::is_known_view_span(from, to) {
                out.push((root.root_key(), from, to));
            }
            return;
        }
        let Some(end) = address.checked_add(len) else {
            return;
        };
        if !self.is_guarded_known() && !crate::watch::is_known_view_span(address, end) {
            out.push((self.root_key(), address, end));
        }
    }

    /// Stamps `page_epochs` for whole pages in `p0..=p1` whose live block epoch
    /// still matches `pre` after `copy_stale` finishes (partial-page refreshes
    /// leave the uncopied part of the page unstamped).
    fn stamp_page_epochs(&self, from: usize, to: usize, p0: usize, p1: usize, pre: &[u64]) {
        self.stamp_page_epochs_with(from, to, p0, p1, pre, 0);
    }

    fn stamp_page_epochs_with(
        &self,
        from: usize,
        to: usize,
        p0: usize,
        p1: usize,
        pre: &[u64],
        flag: u64,
    ) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let max_p = base + self.page_epochs.len();
        for (i, p) in (p0..=p1.min(max_p.saturating_sub(1))).enumerate() {
            if (p * PAGE).max(start) >= from
                && ((p + 1) * PAGE).min(end) <= to
                && let Some(&expected) = pre.get(i)
                && expected != 0
            {
                let masked = expected & PAGE_EPOCH_MASK;
                if masked != 0
                    && (crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK) == masked
                {
                    self.page_epochs[p - base].store(flag | masked, Ordering::Release);
                }
            }
        }
    }

    /// Lock-free per-64 KiB page epoch scan: skips `writes_guarded` completely
    /// for clean pages (including `ask_once`-verified `MEM_PRIVATE` pages via
    /// `PAGE_FLAG_WW`), coalescing only pages whose `watch::block_epoch`
    /// advanced since this shadow last checked them.
    fn update_guarded_pages(&self, from: usize, to: usize, lazy: bool) -> usize {
        let base = self.start as usize / PAGE;
        let max_p = base + self.page_epochs.len();
        let (p0, p1) = (from / PAGE, ((to - 1) / PAGE).min(max_p.saturating_sub(1)));
        let use_sparse_epochs = sparse_epochs_enabled() && !self.page_epochs.is_empty();
        let mut dirty_runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut ww_runs: Vec<(usize, usize)> = Vec::new();
        crate::watch::with_ahead_pages(|page_in_ahead| {
            for p in p0..=p1 {
                let ep = self.page_epochs[p - base].load(Ordering::Acquire);
                if use_sparse_epochs && (ep & PAGE_FLAG_WW) != 0 {
                    let live = crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK;
                    if page_in_ahead(p)
                        && (ep & PAGE_EPOCH_MASK) != 0
                        && (ep & PAGE_EPOCH_MASK) == live
                    {
                        continue;
                    }
                    if let Some((_, last_p)) = ww_runs.last_mut().filter(|(_, end)| *end + 1 == p) {
                        *last_p = p;
                    } else {
                        ww_runs.push((p, p));
                    }
                    continue;
                }
                let live = crate::watch::block_epoch(p * PAGE) & PAGE_EPOCH_MASK;
                if ep != live {
                    let in_ahead = page_in_ahead(p);
                    if let Some((_, last_p, run_ahead)) =
                        dirty_runs.last_mut().filter(|(_, end, _)| *end + 1 == p)
                    {
                        *last_p = p;
                        *run_ahead &= in_ahead;
                    } else {
                        dirty_runs.push((p, p, in_ahead));
                    }
                }
            }
        });
        if dirty_runs.is_empty() && ww_runs.is_empty() {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let n = (to - from) as u64;
                add(C::Checked, n);
                add(C::Unchanged, n);
                add(C::Skipped, 1);
                add(C::SkippedBytes, n);
            }
            return 0;
        }
        let mut copied = 0usize;
        #[cfg(feature = "diagnostics")]
        let mut checked_bytes = 0usize;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let skip = cold_skip();
        let mut marks = Vec::new();
        let mut pre: Vec<u64> = Vec::new();
        while let Some((rp0, rp1)) = ww_runs.pop() {
            let rs = (rp0 * PAGE).max(from);
            let re = ((rp1 + 1) * PAGE).min(to);
            marks.clear();
            pre.clear();
            pre.extend((rp0..=rp1).map(|p| crate::watch::block_epoch(p * PAGE)));
            if let Some((now, written)) =
                crate::watch::writes_marked(rs, re, false, skip.then_some(&mut marks))
            {
                let subs = if written.is_empty() {
                    Vec::new()
                } else {
                    crate::watch::subpages(rs, re)
                };
                let n = self.copy_stale(rs, re, now, &written, &subs, skip.then_some(marks.as_slice()));
                copied += n;
                if use_sparse_epochs {
                    self.stamp_page_epochs_with(rs, re, rp0, rp1, &pre, PAGE_FLAG_WW);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    checked_bytes += re - rs;
                    add(C::Checked, (re - rs) as u64);
                    add(C::Unchanged, (re - rs).saturating_sub(n) as u64);
                }
            } else if rp0 < rp1 {
                let mid = (rp0 + rp1) / 2;
                ww_runs.push((mid + 1, rp1));
                ww_runs.push((rp0, mid));
            } else {
                self.page_epochs[rp0 - base].store(0, Ordering::Release);
                dirty_runs.push((rp0, rp1, false));
            }
        }
        for (rp0, rp1, run_in_ahead) in dirty_runs {
            let rs = (rp0 * PAGE).max(from);
            let re = ((rp1 + 1) * PAGE).min(to);
            let partial = rs > (rp0 * PAGE).max(start) || re < ((rp1 + 1) * PAGE).min(end);
            if partial {
                let ge = crate::watch::region_epoch(rs, re);
                let hit = self
                    .clean_spans
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&(rs, re))
                    == Some(&ge);
                if hit {
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let n = (re - rs) as u64;
                        add(C::Checked, n);
                        add(C::Unchanged, n);
                        add(C::Skipped, 1);
                        add(C::SkippedBytes, n);
                        checked_bytes += re - rs;
                    }
                    continue;
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                checked_bytes += re - rs;
            }
            marks.clear();
            pre.clear();
            pre.extend((rp0..=rp1).map(|p| crate::watch::block_epoch(p * PAGE)));
            let may_be_private =
                (rp0..=rp1).any(|p| self.page_epochs[p - base].load(Ordering::Relaxed) == 0);
            let private_ahead = may_be_private && run_in_ahead;
            if !private_ahead
                && let Some((now, written)) =
                    crate::watch::writes_guarded_marked(rs, re, skip.then_some(&mut marks))
            {
                let post_ge = partial.then(|| crate::watch::region_epoch(rs, re));
                let n = self.copy_stale(rs, re, now, &written, &[], skip.then_some(marks.as_slice()));
                copied += n;
                self.stamp_page_epochs(rs, re, rp0, rp1, &pre);
                if let Some(ge) = post_ge
                    && crate::watch::region_epoch(rs, re) == ge
                {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((rs, re), ge);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (re - rs) as u64);
                    add(C::Unchanged, (re - rs).saturating_sub(n) as u64);
                }
            } else if let Some((now, written)) = {
                    marks.clear();
                    crate::watch::writes_marked(rs, re, false, skip.then_some(&mut marks))
                }
            {
                let subs = if written.is_empty() {
                    Vec::new()
                } else {
                    crate::watch::subpages(rs, re)
                };
                let n = self.copy_stale(rs, re, now, &written, &subs, skip.then_some(marks.as_slice()));
                copied += n;
                if use_sparse_epochs {
                    self.stamp_page_epochs_with(rs, re, rp0, rp1, &pre, PAGE_FLAG_WW);
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (re - rs) as u64);
                    add(C::Unchanged, (re - rs).saturating_sub(n) as u64);
                }
            } else {
                copied += self.update_unwatched(rs, re, lazy);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let skipped = (to - from).saturating_sub(checked_bytes);
            if skipped > 0 {
                use crate::copystat::{C, add};
                add(C::Checked, skipped as u64);
                add(C::Unchanged, skipped as u64);
                add(C::SkippedBytes, skipped as u64);
            }
        }
        copied
    }

    /// Updates `[from, to)` via write-guard tracking, caching clean chunks by
    /// their 1 MiB region epochs and falling back cleanly when unguarded.
    fn update_guarded_chunk(&self, from: usize, to: usize, lazy: bool) -> usize {
        let ge = crate::watch::region_epoch(from, to);
        {
            let spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
            if spans.get(&(from, to)) == Some(&ge) {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    let n = (to - from) as u64;
                    add(C::Checked, n);
                    add(C::Unchanged, n);
                    add(C::Skipped, 1);
                    add(C::SkippedBytes, n);
                }
                return 0;
            }
        }
        let skip = cold_skip();
        let mut marks = Vec::new();
        if let Some((now, written)) =
            crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut marks))
        {
            let copied =
                self.copy_stale(from, to, now, &written, &[], skip.then_some(marks.as_slice()));
            if crate::watch::region_epoch(from, to) == ge {
                let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                if spans.len() >= 8192 {
                    spans.clear();
                }
                spans.insert((from, to), ge);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
            }
            return copied;
        }
        // A sparse 2 GiB chunk can hold MEM_PRIVATE allocations alongside
        // MEM_MAPPED views; probe GetWriteWatch before unwatched hashing.
        if self.sparse.is_some()
            && let Some((now, written)) = {
                marks.clear();
                crate::watch::writes_marked(from, to, false, skip.then_some(&mut marks))
            }
        {
            let subs = crate::watch::subpages(from, to);
            let copied =
                self.copy_stale(from, to, now, &written, &subs, skip.then_some(marks.as_slice()));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
            }
            return copied;
        }
        self.update_unwatched(from, to, lazy)
    }

    fn update_unwatched(&self, from: usize, to: usize, lazy: bool) -> usize {
        let frame = crate::queue::presented() + 1;
        {
            let mut seen = self.unwatched.lock().unwrap_or_else(|e| e.into_inner());
            if !cfg!(test) && seen.insert((from, to), frame) == Some(frame) {
                return 0;
            }
        }
        if let Some(s) = self.sparse.as_ref().filter(|_| !cfg!(test)) {
            return self.copy_tiles(s, from, to, frame, lazy);
        }
        self.copy(from, to);
        to - from
    }

    /// Copies title memory `[from, to)` into the tiles of a sparse copy where
    /// the title changed it since the last time: what shaders wrote into the
    /// copy only is left as it is. `lazy`: not the tiles whose turn it is not.
    ///
    /// shortcut: a tile that did not change when looked at twice is next
    /// looked at after 2, 4 and at most 16 frames, unless something new reads
    /// it: the title fills memory, then makes views of it.
    fn copy_tiles(&self, s: &Sparse, from: usize, to: usize, frame: u64, lazy: bool) -> usize {
        thread_local! {
            static READ: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; PAGE]);
        }
        let mut bytes = 0;
        // The title's unmapped memory found last: tiles of it have no memory
        // here either (reads give zeros). Tens of thousands of tiles a frame
        // were zeros copied, 1.4 GB of them.
        let mut hole = 0..0;
        let mut at = from;
        while at < to {
            let n = (PAGE - at % PAGE).min(to - at);
            let next = at + n;
            let tile = ((at - self.start as usize) / PAGE) as u32;
            let whole = at - at % PAGE..at - at % PAGE + PAGE;
            let look = {
                let mut looks = s.looks.lock().unwrap_or_else(|e| e.into_inner());
                looks.entry(tile).or_default().clone()
            };
            let mut look = look.lock().unwrap_or_else(|e| e.into_inner());
            if lazy && n == PAGE && frame < look.next || look.hole && frame < look.next {
                at = next;
                continue;
            }
            if !(hole.contains(&whole.start) && whole.end <= hole.end) {
                hole = match unmapped(whole.start) {
                    Some(end) => whole.start..end,
                    None => 0..0,
                };
            }
            if whole.start >= hole.start && whole.end <= hole.end {
                if !look.hole {
                    look.hole = true;
                    look.blocks = [0; PAGE / BLOCK];
                    let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(t) = tiles.get(&tile) {
                        // SAFETY: the tile's mapping.
                        unsafe { std::ptr::write_bytes(t.data as *mut u8, 0, PAGE) };
                    }
                }
                // Memory committed later is copied by the next frame: zeros
                // read for what the title filled can hang the GPU.
                look.next = frame + 1;
                at = next;
                continue;
            }
            look.hole = false;
            let Some((data, _)) = self.tile(s, at) else {
                at = next;
                continue;
            };
            let data = (data + at % PAGE) as *mut u8;
            bytes += n;
            let mut same = true;
            READ.with_borrow_mut(|read| {
                if !crate::host::read_into(at as *const u8, &mut read[..n]) {
                    crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, n, false);
                }
                let first = at % PAGE;
                let mut done = 0;
                while done < n {
                    let block = (first + done) / BLOCK;
                    let len = (BLOCK - (first + done) % BLOCK).min(n - done);
                    let part = &read[done..done + len];
                    let known = &mut look.blocks[block];
                    let changed = if len == BLOCK {
                        let now = mixed(part);
                        std::mem::replace(known, now) != now
                    } else {
                        // Part of a block: not known any more.
                        *known = 0;
                        true
                    };
                    if changed {
                        same = false;
                        // SAFETY: the tile's mapping; only submissions write it.
                        unsafe { std::ptr::copy_nonoverlapping(part.as_ptr(), data.add(done), len) };
                    }
                    done += len;
                }
            });
            if n == PAGE {
                look.still = if same { (look.still + 1).min(5) } else { 0 };
                // Not all in the same frame.
                let wait = match look.still {
                    0 | 1 => 1,
                    k => (1 << (k - 1)) - u64::from(tile) % 2,
                };
                look.next = frame + wait;
            }
            at = next;
        }
        bytes
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer, or only the 4 KiB sub-pages in
    /// `subs` (`BOXON_DIRTY_4K=1`) when `prev_ask <= taken`.
    fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
        marks: Option<&[(usize, u64)]>,
    ) -> usize {
        const KERNEL_PAGE: usize = 4096;
        let base = self.start as usize / PAGE;
        let use_ranged = sparse_epochs_enabled();
        let ranged_at = if use_ranged {
            let r = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            r.iter()
                .filter(|x| x.0 <= from && to <= x.1)
                .map(|x| x.2)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut verified = marks
            .is_some()
            .then(|| self.verified.lock().unwrap_or_else(|e| e.into_inner()));
        let pages = base..base + copied.len();
        let mut chunks = marks
            .zip(verified.as_deref_mut())
            .map(|(marks, v)| crate::cold_skip::Chunks::new(v, pages, marks));
        let mut writes = written.iter().peekable();
        let mut sub_iter = subs.iter().peekable();
        let (mut to_copy, mut run): (Vec<(usize, usize)>, Option<usize>) = (Vec::new(), None);
        let push_copy = |to_copy: &mut Vec<(usize, usize)>, a: usize, b: usize| {
            if a >= b {
                return;
            }
            if let Some(last) = to_copy.last_mut()
                && a <= last.1.saturating_add(KERNEL_PAGE)
            {
                last.1 = last.1.max(b);
            } else {
                to_copy.push((a, b));
            }
        };
        let (mut walked, mut passed) = (0usize, 0usize);
        let last = (to - 1) / PAGE;
        for span in crate::cold_skip::spans(from / PAGE, last) {
            if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
                if let Some(first) = run.take() {
                    let a = (first * PAGE).max(from);
                    let b = (span.start * PAGE).min(to);
                    push_copy(&mut to_copy, a, b);
                }
                passed += span.len();
                continue;
            }
            walked += span.len();
            let mut all_fresh = true;
            for page in span.clone() {
                while writes.peek().is_some_and(|w| w.0 < page) {
                    writes.next();
                }
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                while sub_iter.peek().is_some_and(|s| s.0 < page) {
                    sub_iter.next();
                }
                let sub = sub_iter
                    .peek()
                    .filter(|s| s.0 == page && s.1 == write && write != 0)
                    .map(|s| (s.2, s.3));
                let at = &mut copied[page - base];
                let eff = (*at).max(ranged_at);
                if eff == 0 || write > eff {
                    let taken = eff;
                    // A page only partly in the range is copied in part: it
                    // stays stale for the rest.
                    let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        *at = now;
                    }
                    all_fresh &= crate::cold_skip::fresh(*at, write);
                    if let Some((prev_ask, bits)) = sub
                        && taken != 0
                        && prev_ask <= taken
                        && bits != 0
                        && bits != u16::MAX
                    {
                        if let Some(first) = run.take() {
                            let a = (first * PAGE).max(from);
                            let b = (page * PAGE).min(to);
                            push_copy(&mut to_copy, a, b);
                        }
                        let mut k = 0usize;
                        while k < PAGE / KERNEL_PAGE {
                            if bits & (1 << k) == 0 {
                                k += 1;
                                continue;
                            }
                            let k_start = k;
                            while k < PAGE / KERNEL_PAGE && (bits & (1 << k)) != 0 {
                                k += 1;
                            }
                            let sub_from = (page * PAGE + k_start * KERNEL_PAGE).max(from);
                            let sub_to = (page * PAGE + k * KERNEL_PAGE).min(to);
                            push_copy(&mut to_copy, sub_from, sub_to);
                        }
                    } else {
                        run.get_or_insert(page);
                    }
                } else if let Some(first) = run.take() {
                    let a = (first * PAGE).max(from);
                    let b = (page * PAGE).min(to);
                    push_copy(&mut to_copy, a, b);
                }
            }
            if let Some(chunks) = chunks.as_mut() {
                chunks.walked(&span, all_fresh);
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            let a = (first * PAGE).max(from);
            let b = ((last + 1) * PAGE).min(to);
            push_copy(&mut to_copy, a, b);
        }
        if use_ranged {
            let mut r = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            r[0] = (from, to, now);
            if to - from >= r[1].1 - r[1].0 {
                r[1] = (from, to, now);
            }
        }
        drop(chunks);
        drop(verified);
        drop(copied);
        let mut bytes = 0usize;
        if let Some(s) = &self.sparse {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            for (a, b) in &mut to_copy {
                *a = (*a).max(start);
                *b = (*b).min(end);
            }
            to_copy.retain(|&(a, b)| a < b);
            if !to_copy.is_empty() {
                let views = self.tiles_of_spans(s, &to_copy);
                let mut any_wc = false;
                for &(at, data, n, vram) in &views {
                    if vram {
                        crate::host::copy_mapped_wc_nofence(data as *mut u8, at as *const u8, n);
                        any_wc = true;
                    } else {
                        crate::host::copy_mapped(data as *mut u8, at as *const u8, n, false);
                    }
                }
                if any_wc {
                    crate::host::fence_wc();
                }
                if s.before_any.load(Ordering::Acquire)
                    && views
                        .iter()
                        .any(|&(at, ..)| s.has_before(((at - start) / PAGE) as u32))
                {
                    let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                    for &(at, data, n, _) in &views {
                        let tile = ((at - start) / PAGE) as u32;
                        if let Some(buf) = before.get_mut(&tile) {
                            // SAFETY: `data` points inside the live tile mapping (`at % PAGE + n <= PAGE`)
                            // and `buf` has length `PAGE`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    data as *const u8,
                                    buf.as_mut_ptr().add(at % PAGE),
                                    n,
                                );
                            }
                        }
                    }
                }
                bytes = to_copy.iter().map(|&(a, b)| b - a).sum();
            }
        } else {
            for (a, b) in to_copy {
                bytes += self.copy(a, b);
            }
        }
        if marks.is_some() {
            COLD_SKIP[0].fetch_add(walked as u64, Ordering::Relaxed);
            COLD_SKIP[1].fetch_add(passed as u64, Ordering::Relaxed);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if let Some(s) = &self.sparse {
            let views = self.tiles_of(s, from, to);
            let mut any_wc = false;
            for &(at, data, n, vram) in &views {
                if vram {
                    crate::host::copy_mapped_wc_nofence(data as *mut u8, at as *const u8, n);
                    any_wc = true;
                } else {
                    crate::host::copy_mapped(data as *mut u8, at as *const u8, n, false);
                }
            }
            if any_wc {
                crate::host::fence_wc();
            }
            if s.before_any.load(Ordering::Acquire)
                && views
                    .iter()
                    .any(|&(at, ..)| s.has_before(((at - start) / PAGE) as u32))
            {
                let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                for &(at, data, n, _) in &views {
                    let tile = ((at - start) / PAGE) as u32;
                    if let Some(buf) = before.get_mut(&tile) {
                        // SAFETY: `data` points inside the live tile mapping (`at % PAGE + n <= PAGE`)
                        // and `buf` has length `PAGE`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                data as *const u8,
                                buf.as_mut_ptr().add(at % PAGE),
                                n,
                            );
                        }
                    }
                }
            }
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        if let Some(card) = &self.card {
            card.mark_dirty(from - start, to - start);
        }
        to - from
    }
}

/// Windows of title memory the host GPU reads and writes in place, by start:
/// each a run of committed pages of one allocation.
static DIRECT: Mutex<BTreeMap<u64, Arc<Shadow>>> = Mutex::new(BTreeMap::new());

fn windows_of_memory() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Shadow>>> {
    DIRECT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buffers of windows gone since (by interface address): views of them are
/// made again.
static GONE: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
static HAS_GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether any window shadow has ever been retired into `GONE`.
pub(crate) fn has_gone() -> bool {
    HAS_GONE.load(Ordering::Acquire)
}

/// Whether a host buffer is one of a window gone since.
pub(crate) fn gone(buffer: &ID3D12Resource) -> bool {
    use windows::core::Interface;
    if !HAS_GONE.load(Ordering::Acquire) {
        return false;
    }
    let gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
    !gone.is_empty() && gone.contains(&(buffer.as_raw() as usize))
}

/// A buffer over part of a heap.
fn placed(
    heap: &windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    offset: u64,
    start: u64,
    len: u64,
) -> Option<Shadow> {
    use windows::Win32::Graphics::Direct3D12::*;
    // Custom L0 heaps (`port_placed`) are created without `D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER`,
    // whereas `OpenExistingHeapFromAddress1` heaps allow `ALLOW_CROSS_ADAPTER`.
    // SAFETY: `heap` is a live `ID3D12Heap`.
    let heap_flags = unsafe { heap.GetDesc() }.Flags;
    let res_flags = if (heap_flags.0 & D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0) != 0 {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER
    } else {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: res_flags,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: a live heap that holds the range.
    let made = unsafe {
        host()?.device.CreatePlacedResource(
            heap,
            offset,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    if let Err(error) = made {
        tracing::warn!(%error, start = format_args!("{start:#x}"), len, "no buffer over title memory");
        return None;
    }
    let buffer = buffer?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} in place"));
    // SAFETY: a live buffer.
    let (gpu, buffer_width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    Some(Shadow {
        id: next_id(),
        buffer,
        data: start as *mut u8,
        gpu,
        buffer_width,
        start,
        len,
        copied: Mutex::default(),
        ranged: Mutex::new([(0, 0, 0); 2]),
        verified: Mutex::default(),
        watched: AtomicU8::new(NOT_WATCHED),
        pending: Mutex::default(),
        pending_len: std::sync::atomic::AtomicUsize::new(0),
        flights: Mutex::default(),
        merging: std::sync::RwLock::new(()),
        card_owned: Mutex::default(),
        before: Mutex::default(),
        direct: Some(Direct {
            heap: heap.clone(),
            aliases: Mutex::default(),
            dead: std::sync::atomic::AtomicBool::new(false),
        }),
        unwatched: Mutex::default(),
        clean_spans: Mutex::default(),
        page_epochs: Box::default(),
        sparse: None,
        card: None,
        gone: std::sync::atomic::AtomicBool::new(false),
    })
}

/// How far a window reaches at most (host heaps end below 4 GiB).
const WINDOW_REACH: u64 = 1 << 30;

/// Whether the current process is running under Wine/Proton.
pub(crate) fn on_wine() -> bool {
    static ON_WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON_WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: querying ntdll for Wine's version export.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null()
                && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// The run of committed pages of one allocation that holds `[from, to)`, in
/// whole 64 KiB pages.
fn run_of(from: u64, to: u64) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    let query = |at: u64| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query of our own address space.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        (n != 0).then_some(info)
    };
    let usable = |i: &MEMORY_BASIC_INFORMATION| {
        i.State == MEM_COMMIT
            && i.Type != MEM_IMAGE
            && matches!(i.Protect, PAGE_READWRITE | PAGE_READONLY)
    };
    let first = query(from).filter(usable)?;
    let allocation = first.AllocationBase as u64;
    let low = (from & !(WINDOW_REACH - 1)).max(allocation);
    let high = to.checked_next_multiple_of(WINDOW_REACH)?;
    // A query gives the region from the address up, not down: from the
    // bottom on.
    let (mut start, mut end) = (low, low);
    while end < high
        && let Some(i) = query(end)
        && i.AllocationBase as u64 == allocation
    {
        let next = i.BaseAddress as u64 + i.RegionSize as u64;
        if !usable(&i) {
            if end > from {
                break;
            }
            start = next;
        }
        end = next;
    }
    let page = PAGE as u64;
    let (start, end) = (start.max(low).next_multiple_of(page), end.min(high) & !(page - 1));
    // Not short views: the title maps and unmaps those (streaming), which
    // the host refuses while the GPU uses them. Under Wine/Proton,
    // vkd3d-proton + RADV silently reads/writes zeroes on `MEM_MAPPED` views
    // via `OpenExistingHeapFromAddress1`, so keep `MEM_MAPPED` copied/guarded
    // while using `MEM_PRIVATE` buffers in place.
    if first.Type == windows_sys::Win32::System::Memory::MEM_MAPPED
        && (end - start < 16 << 20
            || (on_wine() && boxon_core::env::var_os("BOXON_IN_PLACE_MAPPED").is_none()))
    {
        return None;
    }
    if !cfg!(test)
        && on_wine()
        && end - start < 64 << 20
        && boxon_core::env::var_os("BOXON_IN_PLACE_SMALL").is_none()
    {
        return None;
    }
    (start <= from && end >= to).then_some((start, end))
}

/// Whether `[address, end)` lies in a window made already.
pub(crate) fn in_place(address: u64, end: u64) -> bool {
    windows_of_memory()
        .range(..=address)
        .rev()
        .take(8)
        .any(|(_, s)| s.start + s.len >= end)
}

/// Retires any cached in-place window overlapping `[start, end)`.
pub(crate) fn retire_direct(start: u64, end: u64) {
    use windows::core::Interface;
    let mut removed = Vec::new();
    {
        let mut map = windows_of_memory();
        let keys: Vec<u64> = map
            .iter()
            .filter(|(_, s)| s.start < end && s.start + s.len > start)
            .map(|(&k, _)| k)
            .collect();
        for k in keys {
            if let Some(s) = map.remove(&k) {
                removed.push(s);
            }
        }
    }
    for s in removed {
        if let Some(d) = &s.direct {
            d.dead.store(true, Ordering::Release);
            DIED.fetch_add(1, Ordering::Release);
        }
        GONE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(s.buffer.as_raw() as usize);
        HAS_GONE.store(true, Ordering::Release);
        crate::host::retire(s);
    }
}

/// The window of title memory holding `[address, end)`, made on first use.
/// `None` where the host GPU cannot use the memory in place: parts of it
/// not committed, or of several allocations (views of physical pages).
fn direct(address: u64, end: u64) -> Option<Arc<Shadow>> {
    use windows::Win32::Graphics::Direct3D12::{ID3D12Device13, ID3D12Heap};
    use windows::core::Interface;
    static DEVICE: std::sync::OnceLock<Option<ID3D12Device13>> = std::sync::OnceLock::new();
    if cfg!(test) {
        return None;
    }
    if crate::port_placed::on() && crate::port_placed::placed_touches(address, end - address) {
        let mut map = windows_of_memory();
        if let Some(s) = map
            .range(..=address)
            .rev()
            .take(8)
            .map(|(_, s)| s)
            .find(|s| s.start + s.len >= end)
        {
            return Some(s.clone());
        }
        if let Some(h) = host()
            && let Some((heap, buffer, start, len)) =
                crate::port_placed::place_in(&h.device, address, end - address)
        {
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} placed"));
            // SAFETY: `buffer` is a live D3D12 resource.
            let (gpu, buffer_width) =
                unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
            let window = Arc::new(Shadow {
                id: next_id(),
                buffer,
                data: start as *mut u8,
                gpu,
                buffer_width,
                start,
                len,
                copied: Mutex::default(),
                ranged: Mutex::new([(0, 0, 0); 2]),
                verified: Mutex::default(),
                watched: AtomicU8::new(NOT_WATCHED),
                pending: Mutex::default(),
                pending_len: std::sync::atomic::AtomicUsize::new(0),
                flights: Mutex::default(),
                merging: std::sync::RwLock::new(()),
                card_owned: Mutex::default(),
                before: Mutex::default(),
                direct: Some(Direct {
                    heap,
                    aliases: Mutex::default(),
                    dead: std::sync::atomic::AtomicBool::new(false),
                }),
                unwatched: Mutex::default(),
                clean_spans: Mutex::default(),
                page_epochs: Box::default(),
                sparse: None,
                card: None,
                gone: std::sync::atomic::AtomicBool::new(false),
            });
            tracing::info!(
                start = format_args!("{:#x}", window.start),
                len = window.len,
                "title memory placed in L0 VRAM at title address"
            );
            map.insert(window.start, window.clone());
            return Some(window);
        }
    }
    let device = DEVICE.get_or_init(|| {
        let on_wine = on_wine();
        // On discrete GPUs under Wine/Proton (`vkd3d-proton` + RADV),
        // `OpenExistingHeapFromAddress1` backs GPU reads with host RAM over PCIe,
        // slowing GPU execution ~15-20x (~8-12 s vs ~0.36 s). Keep disabled by
        // default unless `BOXON_IN_PLACE_WINE=1` is set.
        let wine_allowed = !on_wine || boxon_core::env::var_os("BOXON_IN_PLACE_WINE").is_some();
        let on = wine_allowed && boxon_core::env::var_os("BOXON_COPY_MEMORY").is_none();
        let device: Option<ID3D12Device13> = if on {
            host().and_then(|h| h.device.cast().ok())
        } else {
            None
        };
        tracing::info!(
            on = device.is_some(),
            on_wine,
            private_only = on_wine && boxon_core::env::var_os("BOXON_IN_PLACE_MAPPED").is_none(),
            "title memory used in place by the host GPU"
        );
        device
    });
    let device = device.as_ref()?;
    let mut map = windows_of_memory();
    if let Some(s) = map
        .range(..=address)
        .rev()
        .take(8)
        .map(|(_, s)| s)
        .find(|s| s.start + s.len >= end)
    {
        return Some(s.clone());
    }
    // Asked over and over for the same memory: not looked at each time.
    static REFUSED: Mutex<BTreeMap<u64, (u64, u64)>> = Mutex::new(BTreeMap::new());
    let frame = crate::queue::presented();
    let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(e, f)) = refused.get(&address)
        && e == end
        && f + 30 > frame
    {
        return None;
    }
    let page = PAGE as u64;
    let window = run_of(address & !(page - 1), end.next_multiple_of(page)).and_then(|(start, stop)| {
        // Read-only guards would refuse the GPU's writes.
        crate::watch::writing(start as usize, (stop - start) as usize);
        // SAFETY: committed memory; the heap keeps its pages.
        let heap: Result<ID3D12Heap, _> = unsafe {
            device.OpenExistingHeapFromAddress1(start as *const _, (stop - start) as usize)
        };
        match heap {
            Ok(heap) => placed(&heap, 0, start, stop - start),
            Err(error) => {
                tracing::warn!(%error, start = format_args!("{start:#x}"), len = stop - start, "title memory refused by the host GPU");
                None
            }
        }
    });
    let Some(window) = window else {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 16 || count.is_power_of_two() {
            tracing::info!(
                count,
                address = format_args!("{address:#x}"),
                len = end - address,
                "title memory not usable in place: copied"
            );
            if count <= 3 || address > 0xa_0000_0000 {
                use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
                let (mut at, mut text) = (address, String::new());
                while at < end && text.len() < 1500 {
                    let mut i = MEMORY_BASIC_INFORMATION::default();
                    // SAFETY: a query of our own address space.
                    if unsafe { VirtualQuery(at as *const _, &mut i, size_of_val(&i)) } == 0 {
                        break;
                    }
                    text.push_str(&format!(
                        " {:x}+{:x}@{:x}:{:x}/{:x}/{:x}",
                        i.BaseAddress as usize, i.RegionSize, i.AllocationBase as usize, i.State, i.Type, i.Protect
                    ));
                    at = i.BaseAddress as u64 + i.RegionSize as u64;
                }
                tracing::info!("its regions:{text}");
            }
        }
        refused.insert(address, (end, frame));
        return None;
    };
    let count = map.len() + 1;
    if count <= 16 || count.is_power_of_two() {
        tracing::info!(
            count,
            start = format_args!("{:#x}", window.start),
            len = window.len,
            "title memory in place"
        );
    }
    let window = Arc::new(window);
    map.insert(window.start, window.clone());
    Some(window)
}

/// Where the unmapped title memory `address` is in ends, if it is.
fn unmapped(address: usize) -> Option<usize> {
    if let Some(end) = crate::watch::cached_unmapped_end(address) {
        return Some(end);
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    // SAFETY: the query looks at an address and fills a local structure.
    unsafe {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let snap_map = crate::watch::map_epoch();
        let size = size_of_val(&info);
        if VirtualQuery(address as *const _, &mut info, size) != size {
            return Some((address | (CHUNK as usize - 1)) + 1);
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            let lo = info.BaseAddress as usize;
            let hi = lo.saturating_add(info.RegionSize);
            if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                crate::watch::record_unmapped_hole_at_epoch(lo, hi, snap_map);
            }
            Some(hi)
        } else {
            None
        }
    }
}

/// Tiles of `[start, end)` known to have no title memory are looked at again.
static FILLED_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn filled_generation() -> u64 {
    FILLED_GEN.load(Ordering::Acquire)
}

pub(crate) fn filled(start: u64, end: u64) {
    FILLED_GEN.fetch_add(1, Ordering::Release);
    let over = sparse_in(start, end);
    for root in over {
        let Some(s) = &root.sparse else { continue };
        let page = PAGE as u64;
        let first = (start.max(root.start) - root.start) / page;
        let last = (end.min(root.start + root.len) - root.start).div_ceil(page);
        for tile in first..last {
            s.kept
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(tile as u32));
            let look = s
                .looks
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(tile as u32))
                .cloned();
            if let Some(look) = look {
                // Being copied now: it is looked at again soon anyway.
                if let Ok(mut look) = look.try_lock() {
                    look.next = 0;
                }
            }
        }
    }
}

/// The title mapped or unmapped memory in `[start, end)`.
/// Counts windows of title memory used in place that died (the title
/// mapped other memory there): who holds such windows looks at them again
/// only when it moved ([`died`]).
static DIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn died() -> u64 {
    DIED.load(Ordering::Acquire)
}

pub(crate) fn remapped(start: u64, end: u64) {
    use windows::core::Interface;
    filled(start, end);
    let roots = sparse_in(start, end);
    let page = PAGE as u64;
    for root in roots {
        let first = ((start.max(root.start) - root.start) / page) as usize;
        let last = ((end.min(root.start + root.len) - root.start).div_ceil(page)) as usize;
        for tile in first..last.min(root.page_epochs.len()) {
            root.page_epochs[tile].store(0, Ordering::Release);
        }
        *root.ranged.lock().unwrap_or_else(|e| e.into_inner()) = [(0, 0, 0); 2];
    }
    crate::memory::remapped(start, end);
    let mut map = windows_of_memory();
    if map.is_empty() {
        return;
    }
    let over: Vec<u64> = map
        .range(..end)
        .filter(|(_, s)| s.start + s.len > start)
        .map(|(k, _)| *k)
        .collect();
    for key in over {
        let Some(s) = map.remove(&key) else { continue };
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        gone.insert(s.buffer.as_raw() as usize);
        HAS_GONE.store(true, Ordering::Release);
        if let Some(d) = &s.direct {
            d.dead.store(true, Ordering::Release);
            DIED.fetch_add(1, Ordering::Release);
            for (_, a) in d.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                gone.insert(a.buffer.as_raw() as usize);
                if let Some(d) = &a.direct {
                    d.dead.store(true, Ordering::Release);
                    DIED.fetch_add(1, Ordering::Release);
                }
            }
        }
        // shortcut: kept for good, pages too (`GONE` names its buffers by
        // address); drop them with their last view if the title remaps much.
        std::mem::forget(s);
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            tracing::info!(count, "title memory in place was mapped anew");
        }
    }
}

/// Invalidates cached shadow state for a recycled sub-allocation `[start, end)`
/// inside a live `MEM_PRIVATE | MEM_WRITE_WATCH` slab without tearing down any
/// slab-wide `DIRECT` (`OpenExistingHeapFromAddress1`) window.
pub(crate) fn recycled(start: u64, end: u64) {
    if start >= end {
        return;
    }
    filled(start, end);
    let roots = sparse_in(start, end);
    let page = PAGE as u64;
    for root in roots {
        let first = ((start.max(root.start) - root.start) / page) as usize;
        let last = ((end.min(root.start + root.len) - root.start).div_ceil(page)) as usize;
        for tile in first..last.min(root.page_epochs.len()) {
            root.page_epochs[tile].store(0, Ordering::Release);
        }
        {
            let mut copied = root.copied.lock().unwrap_or_else(|e| e.into_inner());
            let hi = last.min(copied.len());
            if first < hi {
                copied[first..hi].fill(0);
            }
        }
        {
            let mut verified = root.verified.lock().unwrap_or_else(|e| e.into_inner());
            let (c0, c1) = (
                first / crate::cold_skip::CHUNK_PAGES,
                last.div_ceil(crate::cold_skip::CHUNK_PAGES),
            );
            let hi = c1.min(verified.len());
            if c0 < hi {
                verified[c0..hi].fill(0);
            }
        }
        *root.ranged.lock().unwrap_or_else(|e| e.into_inner()) = [(0, 0, 0); 2];
    }
}

/// The memory behind a buffer view with elements of `element` bytes, of
/// `len` bytes at `address`.
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    let shadow = find(address, len)?;
    if shadow.sparse.is_some() {
        return shadow.sparse_on_element(address, element);
    }
    if !shadow.is_direct() {
        if !sparse_buffers_enabled()
            && element != 0
            && (address - shadow.start) % element != 0
            && let Some(end) = address.checked_add(len.max(1))
            && let Some(copy) = sparse(address, end)
        {
            return copy.sparse_on_element(address, element);
        }
        return Some(shadow);
    }
    shadow.on_element(address, element).or_else(|| {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(address = format_args!("{address:#x}"), element, "a view off its elements: copied");
        });
        let copy = find_copy(address, len)?;
        if copy.sparse.is_some() {
            return copy.sparse_on_element(address, element);
        }
        Some(copy)
    })
}

/// Copies of title memory the host GPU cannot use in place: a buffer as long
/// as the address space chunk it stands for, with memory behind the 64 KiB
/// tiles that were brought up to date. Reads of the others give zeros, where
/// a copy ending too soon was a GPU page fault; and memory many buffers of
/// the title overlap in is copied once.
/// The first 32 words of `size` bytes of title memory, in hexadecimal.
#[cfg(feature = "diagnostics")]
pub(crate) fn words_text(address: u64, size: usize) -> String {
    let mut words = [0u32; 32];
    let n = (size / 4).min(32);
    // SAFETY: plain words.
    let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), n * 4) };
    let read = crate::host::read_into(address as *const u8, bytes);
    format!("{read} {:x?}", &words[..n])
}

/// The first dwords at `address`: as the title has them, as the copy has
/// them now, and what that is.
pub(crate) fn args_text(address: u64) -> String {
    let mut title = [0u32; 4];
    // SAFETY: plain words.
    let bytes = unsafe { std::slice::from_raw_parts_mut(title.as_mut_ptr().cast::<u8>(), 16) };
    let read = crate::host::read_into(address as *const u8, bytes);
    let Some(shadow) = find(address, 16) else {
        return format!("{title:x?} {read} no buffer");
    };
    if shadow.is_direct() {
        return format!("{title:x?} in place");
    }
    let mut copy = [0u32; 4];
    if let Some(s) = &shadow.sparse {
        if let Some((data, _)) = shadow.tile(s, address as usize) {
            // SAFETY: the tile's mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (data as *const u8).add(address as usize % PAGE),
                    copy.as_mut_ptr().cast(),
                    16,
                );
            }
        }
        return format!("{title:x?} {read} sparse {copy:x?}");
    }
    format!("{title:x?} {read} copy")
}

/// What was seen of a tile's title memory.
struct Look {
    /// The frame to look at it next in, and how often in a row it had not
    /// changed.
    next: u64,
    still: u32,
    /// The title has no memory there.
    hole: bool,
    /// A hash of each [`BLOCK`] as last copied (0: not known).
    blocks: [u64; PAGE / BLOCK],
}

impl Default for Look {
    fn default() -> Self {
        Look {
            next: 0,
            still: 0,
            hole: false,
            blocks: [0; PAGE / BLOCK],
        }
    }
}

/// Bytes of title memory copied as one.
const BLOCK: usize = 1 << 10;

/// A quick hash, never 0.
fn mixed(bytes: &[u8]) -> u64 {
    let mut h = [0x9e37_79b9_7f4a_7c15_u64, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x27d4_eb2f_1656_67c5];
    for c in bytes.chunks_exact(32) {
        for (k, h) in h.iter_mut().enumerate() {
            let x = u64::from_le_bytes(c[8 * k..8 * k + 8].try_into().unwrap_or_default());
            *h = (*h ^ x).wrapping_mul(0x9fb2_1c65_1e98_df25).rotate_left(29);
        }
    }
    let x = h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47);
    (x ^ x >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1
}

/// A quick hash for tile numbers.
#[derive(Clone, Copy, Default)]
struct Mix(u64);
impl std::hash::BuildHasher for Mix {
    type Hasher = Mix;
    fn build_hasher(&self) -> Mix {
        Mix(0)
    }
}
impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u32(u32::from(b));
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

struct Sparse {
    /// By tile: where the CPU writes it, and where it is in which heap.
    tiles: Mutex<std::collections::HashMap<u32, Tile, Mix>>,
    /// What tiles shaders write held before the submission.
    before: Mutex<std::collections::HashMap<u32, Vec<u8>, Mix>>,
    /// Whether `before` holds any persistent per-tile snapshots.
    before_any: std::sync::atomic::AtomicBool,
    /// By tile: the frame to look at it next in, and how often in a row it
    /// had not changed.
    looks: Mutex<std::collections::HashMap<u32, Arc<Mutex<Look>>, Mix>>,
    /// Tiles shaders reach by address: kept whatever asks about them.
    kept: Mutex<std::collections::HashSet<u32, Mix>>,
    /// The same from other 64 KiB starts ([`Direct::aliases`]).
    aliases: Mutex<Vec<Arc<Shadow>>>,
    /// Tiles that must live in cached `L0` system RAM (GPU->CPU copy-back ranges).
    l0_pinned: Box<[AtomicU64]>,
    /// Lock-free filter for tiles currently holding a retained snapshot in `before`.
    before_bits: Box<[AtomicU64]>,
    /// This is an alias of that one.
    of: Option<Arc<Shadow>>,
}

#[cfg(windows)]
impl Sparse {
    #[inline]
    fn has_before(&self, tile: u32) -> bool {
        let idx = (tile as usize) >> 6;
        self.before_bits
            .get(idx)
            .is_some_and(|w| (w.load(Ordering::Acquire) & (1u64 << (tile & 63))) != 0)
    }

    #[inline]
    fn set_before(&self, tile: u32) {
        if let Some(w) = self.before_bits.get((tile as usize) >> 6) {
            w.fetch_or(1u64 << (tile & 63), Ordering::Release);
        }
    }

    #[inline]
    fn clear_before(&self, tile: u32) {
        if let Some(w) = self.before_bits.get((tile as usize) >> 6) {
            w.fetch_and(!(1u64 << (tile & 63)), Ordering::Release);
        }
    }

    #[inline]
    fn is_l0_pinned(&self, tile: u32) -> bool {
        let w = (tile as usize) >> 6;
        let bit = 1u64 << (tile & 63);
        self.l0_pinned
            .get(w)
            .is_some_and(|a| (a.load(Ordering::Relaxed) & bit) != 0)
    }

    #[inline]
    fn pin_l0_tile(&self, tile: u32) {
        let w = (tile as usize) >> 6;
        let bit = 1u64 << (tile & 63);
        if let Some(a) = self.l0_pinned.get(w) {
            a.fetch_or(bit, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy)]
struct Tile {
    data: usize,
    heap: usize,
    offset: u32,
    vram: bool,
    /// The frame it was last brought up to date or written in.
    used: u64,
}

/// Address space a sparse copy stands for.
const CHUNK: u64 = 2 << 30;

/// Tiles given back, kept out of reuse until the host GPU fence past their
/// unmap has completed.
struct TileFreeList<T> {
    free: Vec<T>,
    pending: std::collections::VecDeque<(u64, Vec<T>)>,
}

impl<T> TileFreeList<T> {
    const fn new() -> Self {
        Self {
            free: Vec::new(),
            pending: std::collections::VecDeque::new(),
        }
    }

    /// Holds `tiles` until the host GPU fence reaches at least `fence`.
    fn defer(&mut self, fence: u64, tiles: Vec<T>) {
        if !tiles.is_empty() {
            self.pending.push_back((fence, tiles));
        }
    }

    /// Moves every batch whose fence has passed into `free`; returns how many
    /// tiles became reusable.
    fn reclaim(&mut self, completed_fence: u64) -> usize {
        let mut reclaimed = 0;
        while self
            .pending
            .front()
            .is_some_and(|(fence, _)| *fence <= completed_fence)
        {
            if let Some((_, tiles)) = self.pending.pop_front() {
                reclaimed += tiles.len();
                self.free.extend(tiles);
            }
        }
        reclaimed
    }

    /// Pops a tile whose unmap fence has passed, if any.
    fn pop(&mut self, completed_fence: u64) -> Option<T> {
        self.reclaim(completed_fence);
        self.free.pop()
    }
}

/// Swept tiles waiting on [`crate::host::retire`] and their unmap fence before
/// returning to [`TILES`].
struct RetiredTiles {
    fence: u64,
    tiles: Vec<Tile>,
}

impl Drop for RetiredTiles {
    fn drop(&mut self) {
        if self.tiles.is_empty() {
            return;
        }
        let completed = host().map_or(0, crate::host::Host::completed_fence);
        let (reclaimed_l0, reclaimed_l1) = {
            let mut l0 = Vec::new();
            let mut l1 = Vec::new();
            for t in std::mem::take(&mut self.tiles) {
                if t.vram {
                    l1.push(t);
                } else {
                    l0.push(t);
                }
            }
            let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
            pool.free_l0.defer(self.fence, l0);
            pool.free_l1.defer(self.fence, l1);
            (pool.free_l0.reclaim(completed), pool.free_l1.reclaim(completed))
        };
        if reclaimed_l1 > 0 {
            crate::memstat::sub(&VRAM_TILES_BYTES, (reclaimed_l1 * PAGE) as u64);
        }
        let reclaimed = reclaimed_l0 + reclaimed_l1;
        if reclaimed > 0 {
            crate::memstat::sub(&crate::memstat::SHADOWS, (reclaimed * PAGE) as u64);
        }
    }
}

/// Memory for tiles, in heaps the CPU maps (`L1` ReBAR GDDR6 VRAM or `L0` cached RAM).
struct TilePool {
    heaps: Vec<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, ID3D12Resource, usize)>,
    l0_head: Option<(usize, u32)>,
    l1_head: Option<(usize, u32)>,
    l1_heaps: u32,
    free_l0: TileFreeList<Tile>,
    free_l1: TileFreeList<Tile>,
}
// SAFETY: free-threaded objects and a persistent mapping.
unsafe impl Send for TilePool {}

static TILES: Mutex<TilePool> = Mutex::new(TilePool {
    heaps: Vec::new(),
    l0_head: None,
    l1_head: None,
    l1_heaps: 0,
    free_l0: TileFreeList::new(),
    free_l1: TileFreeList::new(),
});

static VRAM_TILES_BYTES: AtomicU64 = AtomicU64::new(0);
static VRAM_DEMOTIONS: AtomicU64 = AtomicU64::new(0);
static VRAM_PROMOTIONS: AtomicU64 = AtomicU64::new(0);

/// `(vram_tiles_bytes, demoted_tiles_count, promoted_tiles_count)` for memory diagnostics.
pub(crate) fn vram_tile_stats() -> (u64, u64, u64) {
    (
        VRAM_TILES_BYTES.load(Ordering::Relaxed),
        VRAM_DEMOTIONS.load(Ordering::Relaxed),
        VRAM_PROMOTIONS.load(Ordering::Relaxed),
    )
}

fn vram_tiles_limit_mb() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        if cfg!(test) {
            return 0;
        }
        if let Some(mb) = boxon_core::env::var_result("BOXON_VRAM_TILES_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            return mb;
        }
        #[cfg(windows)]
        if let Some([local, _]) = crate::host::video_memory()
            && local.1 > 0
        {
            return ((local.1 >> 20) * 65 / 100).max(4096);
        }
        4096
    })
}

#[cfg(windows)]
fn vram_headroom_bytes(budget: u64) -> u64 {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if let Some(mb) = *MB.get_or_init(|| {
        boxon_core::env::var_result("BOXON_VRAM_HEADROOM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    }) {
        return mb << 20;
    }
    (budget / 12).clamp(768 << 20, 1152 << 20)
}

const POOL_TILES: u32 = 512;
static HEAP_ALLOC_LOCK: Mutex<()> = Mutex::new(());

#[cfg(windows)]
fn alloc_tile_heap(vram: bool) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, ID3D12Resource, usize)> {
    use windows::Win32::Graphics::Direct3D12::*;
    let host = host()?;
    if vram && !host.gpu_upload {
        return None;
    }
    let size = u64::from(POOL_TILES) * PAGE as u64;
    if vram {
        if let Some([local, _]) = crate::host::video_memory()
            && local.1 > 0
            && local.0.saturating_add(vram_headroom_bytes(local.1)) > local.1
        {
            return None;
        }
    }
    let (page_prop, mem_pool) = if vram {
        (D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_MEMORY_POOL_L1)
    } else {
        (D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_MEMORY_POOL_L0)
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: page_prop,
            MemoryPoolPreference: mem_pool,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let mut whole: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: plain creation; the mapping lives as long as the heap.
    let made = unsafe {
        let device = &host.device;
        device
            .CreateHeap(&desc, &mut heap)
            .and_then(|()| {
                device.CreatePlacedResource(
                    heap.as_ref(),
                    0,
                    &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut whole,
                )
            })
            .and_then(|()| match &whole {
                Some(w) => w.Map(0, None, Some(&mut data)),
                None => Err(windows::core::Error::empty()),
            })
    };
    if let Err(error) = made {
        if !vram {
            tracing::warn!(%error, "no memory for copies of title memory");
        }
        return None;
    }
    let heap = heap?;
    crate::memstat::track(&heap, 5, size);
    Some((heap, whole?, data as usize))
}

fn try_pop_existing_tile(pool: &mut TilePool, completed: u64, want_vram: bool) -> Result<Tile, bool> {
    let rec_l0 = pool.free_l0.reclaim(completed);
    let rec_l1 = pool.free_l1.reclaim(completed);
    if rec_l1 > 0 {
        crate::memstat::sub(&VRAM_TILES_BYTES, (rec_l1 * PAGE) as u64);
    }
    if rec_l0 + rec_l1 > 0 {
        crate::memstat::sub(&crate::memstat::SHADOWS, ((rec_l0 + rec_l1) * PAGE) as u64);
    }
    if want_vram {
        if let Some(tile) = pool.free_l1.pop(completed) {
            crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
            crate::memstat::add(&VRAM_TILES_BYTES, PAGE as u64);
            return Ok(tile);
        }
        if let Some((heap, used)) = &mut pool.l1_head
            && *used < POOL_TILES
        {
            let h = *heap;
            let offset = *used;
            *used += 1;
            let data = pool.heaps[h].2 + offset as usize * PAGE;
            crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
            crate::memstat::add(&VRAM_TILES_BYTES, PAGE as u64);
            return Ok(Tile {
                data,
                heap: h,
                offset,
                vram: true,
                used: 0,
            });
        }
        if (VRAM_TILES_BYTES.load(Ordering::Relaxed) >> 20) < vram_tiles_limit_mb() {
            return Err(true);
        }
    }
    if let Some(tile) = pool.free_l0.pop(completed) {
        crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
        return Ok(tile);
    }
    if let Some((heap, used)) = &mut pool.l0_head
        && *used < POOL_TILES
    {
        let h = *heap;
        let offset = *used;
        *used += 1;
        let data = pool.heaps[h].2 + offset as usize * PAGE;
        crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
        return Ok(Tile {
            data,
            heap: h,
            offset,
            vram: false,
            used: 0,
        });
    }
    Err(false)
}

fn new_tile(want_vram: bool) -> Option<Tile> {
    let completed = host().map_or(0, crate::host::Host::completed_fence);
    {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(tile) = try_pop_existing_tile(&mut pool, completed, want_vram) {
            return Some(tile);
        }
    }
    let _serial = HEAP_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let need_l1 = {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        match try_pop_existing_tile(&mut pool, completed, want_vram) {
            Ok(tile) => return Some(tile),
            Err(need_l1) => need_l1,
        }
    };
    if need_l1 && let Some(made) = alloc_tile_heap(true) {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        let data = made.2;
        let h = pool.heaps.len();
        pool.heaps.push(made);
        pool.l1_heaps += 1;
        pool.l1_head = Some((h, 1));
        crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
        crate::memstat::add(&VRAM_TILES_BYTES, PAGE as u64);
        return Some(Tile {
            data,
            heap: h,
            offset: 0,
            vram: true,
            used: 0,
        });
    }
    {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(tile) = try_pop_existing_tile(&mut pool, completed, false) {
            return Some(tile);
        }
    }
    let made = alloc_tile_heap(false)?;
    let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
    let data = made.2;
    let h = pool.heaps.len();
    pool.heaps.push(made);
    pool.l0_head = Some((h, 1));
    crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
    Some(Tile {
        data,
        heap: h,
        offset: 0,
        vram: false,
        used: 0,
    })
}

#[cfg(windows)]
fn new_l1_tile_only() -> Option<Tile> {
    let limit_mb = vram_tiles_limit_mb();
    if limit_mb == 0 {
        return None;
    }
    let completed = host().map_or(0, crate::host::Host::completed_fence);
    {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(tile) = try_pop_existing_tile(&mut pool, completed, true) {
            return Some(tile);
        }
        if (VRAM_TILES_BYTES.load(Ordering::Relaxed) >> 20) >= limit_mb {
            return None;
        }
    }
    let _serial = HEAP_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(tile) = try_pop_existing_tile(&mut pool, completed, true) {
            return Some(tile);
        }
        if (VRAM_TILES_BYTES.load(Ordering::Relaxed) >> 20) >= limit_mb {
            return None;
        }
    }
    let made = alloc_tile_heap(true)?;
    let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
    let data = made.2;
    let h = pool.heaps.len();
    pool.heaps.push(made);
    pool.l1_heaps += 1;
    pool.l1_head = Some((h, 1));
    crate::memstat::add(&crate::memstat::SHADOWS, PAGE as u64);
    crate::memstat::add(&VRAM_TILES_BYTES, PAGE as u64);
    Some(Tile {
        data,
        heap: h,
        offset: 0,
        vram: true,
        used: 0,
    })
}

#[cfg(windows)]
unsafe fn copy_to_wc_page(src: *const u8, dst: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
        // SAFETY: `src` (64 KiB WB tile) and `dst` (64 KiB aligned WC tile) are valid non-overlapping `PAGE`-byte mappings.
        unsafe {
            let mut off = 0usize;
            while off < PAGE {
                let v0 = _mm_loadu_si128(src.add(off).cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.add(off + 16).cast::<__m128i>());
                let v2 = _mm_loadu_si128(src.add(off + 32).cast::<__m128i>());
                let v3 = _mm_loadu_si128(src.add(off + 48).cast::<__m128i>());
                _mm_stream_si128(dst.add(off).cast::<__m128i>(), v0);
                _mm_stream_si128(dst.add(off + 16).cast::<__m128i>(), v1);
                _mm_stream_si128(dst.add(off + 32).cast::<__m128i>(), v2);
                _mm_stream_si128(dst.add(off + 48).cast::<__m128i>(), v3);
                off += 64;
            }
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: `src` and `dst` span `PAGE` non-overlapping valid bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, PAGE);
    }
}

#[cfg(windows)]
fn promote_l0_tiles(frame: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    if LAST.swap(frame, Ordering::Relaxed) == frame {
        return;
    }
    let limit_mb = vram_tiles_limit_mb();
    if limit_mb == 0 || (VRAM_TILES_BYTES.load(Ordering::Relaxed) >> 20) >= limit_mb {
        return;
    }
    let Some(host) = host() else { return };
    if !host.gpu_upload {
        return;
    }
    let can_alloc_heap = crate::host::video_memory().is_none_or(|[local, _]| {
        local.1 == 0 || local.0.saturating_add(vram_headroom_bytes(local.1)) <= local.1
    });
    if !can_alloc_heap {
        let pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        let has_free = !pool.free_l1.free.is_empty()
            || !pool.free_l1.pending.is_empty()
            || pool.l1_head.is_some_and(|(_, used)| used < POOL_TILES);
        if !has_free {
            return;
        }
    }
    const BATCH_MOST: usize = 512;
    let mut batches: Vec<(Arc<Shadow>, Vec<u32>)> = Vec::new();
    let mut total = 0usize;
    for shadow in sparse_all() {
        if total >= BATCH_MOST {
            break;
        }
        if shadow.gone.load(Ordering::Relaxed) || shadow.pending_len.load(Ordering::Relaxed) != 0 {
            continue;
        }
        let Some(s) = &shadow.sparse else { continue };
        if s.of.is_some() {
            continue;
        }
        let start = shadow.start as usize;
        let mut cands: Vec<(u32, u64)> = {
            let card_owned = shadow.card_owned.lock().unwrap_or_else(|e| e.into_inner());
            let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            tiles
                .iter()
                .filter(|&(&at, t)| {
                    if t.vram || s.is_l0_pinned(at) || s.has_before(at) {
                        return false;
                    }
                    let lo = start + at as usize * PAGE;
                    card_owned.overlapping(lo, lo + PAGE).next().is_none()
                })
                .map(|(&at, t)| (at, t.used))
                .collect()
        };
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by_key(|&(at, _)| at);
        let mut gone_until = 0usize;
        cands.retain(|&(at, _)| {
            let address = start + at as usize * PAGE;
            if address < gone_until {
                return false;
            }
            if let Some(end) = unmapped(address) {
                gone_until = end;
                return false;
            }
            true
        });
        if cands.is_empty() {
            continue;
        }
        cands.sort_unstable_by_key(|&(_, used)| std::cmp::Reverse(used));
        cands.truncate(BATCH_MOST - total);
        total += cands.len();
        batches.push((shadow, cands.into_iter().map(|(at, _)| at).collect()));
    }
    if total == 0 {
        return;
    }
    let mut l1_pool = Vec::with_capacity(total);
    for _ in 0..total {
        let Some(t) = new_l1_tile_only() else {
            break;
        };
        l1_pool.push(t);
    }
    if l1_pool.is_empty() {
        return;
    }
    let mut retired = Vec::with_capacity(l1_pool.len());
    {
        let _submitted = host.lock_submitted_no_drain();
        let mut copied_any = false;
        let mut remapped_batches: Vec<(Arc<Shadow>, Vec<(u32, Tile)>)> = Vec::new();
        for (shadow, cands) in batches {
            if l1_pool.is_empty() {
                break;
            }
            if shadow.gone.load(Ordering::Relaxed)
                || !shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            {
                continue;
            }
            let Some(s) = &shadow.sparse else { continue };
            let start = shadow.start as usize;
            let mut remapped = Vec::new();
            {
                let card_owned = shadow.card_owned.lock().unwrap_or_else(|e| e.into_inner());
                let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
                for at in cands {
                    let Some(mut l1_tile) = l1_pool.pop() else {
                        break;
                    };
                    let lo = start + at as usize * PAGE;
                    let card_free = card_owned.overlapping(lo, lo + PAGE).next().is_none();
                    match tiles.get_mut(&at) {
                        Some(cur)
                            if card_free
                                && !cur.vram
                                && !s.is_l0_pinned(at)
                                && !s.has_before(at) =>
                        {
                            let old = *cur;
                            // SAFETY: `lock_submitted_no_drain` prevents concurrent CPU tile
                            // updates; read-only (`!l0_pinned`, `!has_before`, `!card_owned`)
                            // tiles are not written by in-flight shaders, `UpdateTileMappings`
                            // orders after already-queued GPU work, and `old` retires past
                            // `in_flight_fence`.
                            unsafe {
                                copy_to_wc_page(old.data as *const u8, l1_tile.data as *mut u8);
                            }
                            copied_any = true;
                            l1_tile.used = old.used;
                            *cur = l1_tile;
                            remapped.push((at, l1_tile));
                            retired.push(old);
                        }
                        _ => l1_pool.push(l1_tile),
                    }
                }
            }
            if !remapped.is_empty() {
                remapped_batches.push((shadow, remapped));
            }
        }
        if copied_any {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: orders streaming WC stores before `UpdateTileMappings` exposes the L1 pages to GPU.
            unsafe {
                core::arch::x86_64::_mm_sfence();
            }
        }
        for (shadow, remapped) in remapped_batches {
            VRAM_PROMOTIONS.fetch_add(remapped.len() as u64, Ordering::Relaxed);
            map_tiles(&shadow.buffer, &remapped);
            if let Some(s) = &shadow.sparse {
                for alias in s.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    let shift = ((alias.start - shadow.start) / PAGE as u64) as u32;
                    let shifted: Vec<(u32, Tile)> = remapped
                        .iter()
                        .filter(|&&(at, _)| at >= shift)
                        .map(|&(at, t)| (at - shift, t))
                        .collect();
                    if !shifted.is_empty() {
                        map_tiles(&alias.buffer, &shifted);
                    }
                }
            }
        }
    }
    if !l1_pool.is_empty() {
        drop(RetiredTiles {
            fence: 0,
            tiles: l1_pool,
        });
    }
    if !retired.is_empty() {
        let fence = crate::host::in_flight_fence()
            .max(crate::host::finished_fence())
            .saturating_add(8);
        crate::host::retire(RetiredTiles {
            fence,
            tiles: retired,
        });
    }
}

/// Which tiles are given back (`BOXON_SWEEP_TILES`): 0 none, 1 those
/// nothing has asked about for 120 frames, 2 those nothing has asked about
/// for 600 frames AND whose title memory is no longer there.
// shortcut: 0 by default, so the copies' memory only grows (3.8 GB of tiles
// after a quarter of an hour's drive, 2026-11-25). With 1 the host GPU
// stopped about when the first tiles of the world were given back: what
// still uses a tile does not always say so. 2 gives back only what the
// title itself has unmapped, which nothing of its own may read any more.
fn sweeps() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if cfg!(test) {
            return 1;
        }
        boxon_core::env::var_result("BOXON_SWEEP_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    })
}

/// Removes every candidate tile still at its observed `used` frame and not in
/// `kept`, then runs `unmap` on the removed indices while `tiles` stays locked
/// so a concurrent [`Shadow::tile`] cannot reinsert and map a tile before its
/// unmap is queued.
fn take_and_unmap<T>(
    tiles: &Mutex<std::collections::HashMap<u32, T, Mix>>,
    kept: &Mutex<std::collections::HashSet<u32, Mix>>,
    candidates: &[(u32, u64)],
    used_of: impl Fn(&T) -> u64,
    unmap: impl FnOnce(&[u32]),
) -> Vec<(u32, T)> {
    let mut tiles = tiles.lock().unwrap_or_else(|e| e.into_inner());
    let old: Vec<(u32, T)> = {
        let kept = kept.lock().unwrap_or_else(|e| e.into_inner());
        let mut old = Vec::new();
        for &(at, used) in candidates {
            if !kept.contains(&at)
                && tiles.get(&at).is_some_and(|t| used_of(t) == used)
                && let Some(t) = tiles.remove(&at)
            {
                old.push((at, t));
            }
        }
        old
    };
    if !old.is_empty() {
        let indices: Vec<u32> = old.iter().map(|&(at, _)| at).collect();
        unmap(&indices);
    }
    old
}

/// Gives back the tiles nothing has asked about for some frames: what
/// viewed them is gone. At the present of `frame`.
pub(crate) fn sweep(frame: u64) {
    #[cfg(windows)]
    if frame.is_multiple_of(32) {
        promote_l0_tiles(frame);
    }
    const EVERY: u64 = 32;
    let mode = sweeps();
    if !frame.is_multiple_of(EVERY) || mode == 0 {
        return;
    }
    let Some(host) = host() else { return };
    // Once a frame, whoever asks.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if LAST.swap(frame, Ordering::Relaxed) == frame {
        return;
    }
    let gone_only = mode >= 2;
    let keep: u64 = if gone_only { 600 } else { 120 };
    let mut given = 0u64;
    let started = std::time::Instant::now();
    let all = sparse_all();
    for shadow in all {
        let Some(s) = &shadow.sparse else { continue };
        if !shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
            continue;
        }
        // Those old enough, taken under the lock; whether their title memory
        // is gone is asked of the system outside it, a region at a time (one
        // question answers for every tile of an unmapped region); then those
        // still as they were are taken out and unmapped under the submission
        // lock once in-flight GPU work has drained.
        let mut candidates: Vec<(u32, u64)> = {
            let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let kept = s.kept.lock().unwrap_or_else(|e| e.into_inner());
            tiles
                .iter()
                .filter(|(at, t)| t.used + keep < frame && !kept.contains(at))
                .map(|(&at, t)| (at, t.used))
                .collect()
        };
        if gone_only && !candidates.is_empty() {
            candidates.sort_unstable();
            let mut gone_until = 0usize;
            candidates.retain(|&(at, _)| {
                let address = shadow.start as usize + at as usize * PAGE;
                if address + PAGE <= gone_until {
                    return true;
                }
                match unmapped(address) {
                    Some(end) => {
                        gone_until = end;
                        address + PAGE <= end
                    }
                    None => false,
                }
            });
        }
        if candidates.is_empty() {
            continue;
        }
        let (old, unmap_fence) = host.drain_and_signal(|| {
            if !shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                return (Vec::new(), false);
            }
            let old = take_and_unmap(
                &s.tiles,
                &s.kept,
                &candidates,
                |t| t.used,
                |indices| {
                    unmap_tiles(&shadow.buffer, indices.iter().copied());
                    for alias in s.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                        let shift = ((alias.start - shadow.start) / PAGE as u64) as u32;
                        unmap_tiles(
                            &alias.buffer,
                            indices.iter().copied().filter(|&at| at >= shift).map(|at| at - shift),
                        );
                    }
                },
            );
            if old.is_empty() {
                return (old, false);
            }
            {
                let mut looks = s.looks.lock().unwrap_or_else(|e| e.into_inner());
                for (at, _) in &old {
                    looks.remove(at);
                }
            }
            if s.before_any.load(Ordering::Acquire) {
                let mut removed = Vec::new();
                {
                    let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
                    for (at, _) in &old {
                        if let Some(buf) = before.remove(at) {
                            s.clear_before(*at);
                            removed.push(buf);
                        }
                    }
                }
                give_back_tiles(removed.into_iter());
            }
            {
                let base = shadow.start as usize / PAGE;
                let mut copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner());
                for (at, _) in &old {
                    let page = (shadow.start as usize / PAGE + *at as usize) - base;
                    if let Some(c) = copied.get_mut(page) {
                        *c = 0;
                    }
                    if let Some(ep) = shadow.page_epochs.get(page) {
                        ep.store(0, Ordering::Release);
                    }
                }
            }
            shadow
                .unwatched
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            (old, true)
        });
        if old.is_empty() {
            continue;
        }
        given += old.len() as u64;
        if let Some(fence) = unmap_fence {
            crate::host::retire(RetiredTiles {
                fence,
                tiles: old.into_iter().map(|(_, t)| t).collect(),
            });
        }
    }
    let took = started.elapsed();
    if given > 0 || took > std::time::Duration::from_millis(20) {
        tracing::info!(
            tiles = given,
            megabytes = given * PAGE as u64 >> 20,
            frame,
            ms = took.as_millis() as u64,
            "tiles given back"
        );
    }
    sweep_loose();
}

/// Reads of these tiles give zeros again.
fn unmap_tiles(buffer: &ID3D12Resource, tiles: impl Iterator<Item = u32>) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = host() else { return };
    let mut list: Vec<u32> = tiles.collect();
    if list.is_empty() {
        return;
    }
    list.sort_unstable();
    list.dedup();
    let mut coords = Vec::with_capacity(list.len());
    let mut regions = Vec::with_capacity(list.len());
    let mut i = 0usize;
    while i < list.len() {
        let at0 = list[i];
        let mut run = 1u32;
        while i + (run as usize) < list.len() && list[i + (run as usize)] == at0 + run {
            run += 1;
        }
        coords.push(D3D12_TILED_RESOURCE_COORDINATE {
            X: at0,
            ..Default::default()
        });
        regions.push(D3D12_TILE_REGION_SIZE {
            NumTiles: run,
            ..Default::default()
        });
        i += run as usize;
    }
    let flags = vec![D3D12_TILE_RANGE_FLAG_NULL; coords.len()];
    let counts: Vec<u32> = regions.iter().map(|r| r.NumTiles).collect();
    let _order = host.lock_queue_order();
    // SAFETY: a live sparse buffer, coalesced null tile runs inside it.
    unsafe {
        host.queue().UpdateTileMappings(
            buffer,
            coords.len() as u32,
            Some(coords.as_ptr()),
            Some(regions.as_ptr()),
            None,
            counts.len() as u32,
            Some(flags.as_ptr()),
            None,
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

fn buffer_desc(
    len: u64,
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
) -> windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::*;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// Sparse copies by 2 GiB chunk (`SPARSE` covers `< 1 TiB` lock-free).
static SPARSE: [std::sync::OnceLock<Option<Arc<Shadow>>>; 512] =
    [const { std::sync::OnceLock::new() }; 512];
static SPARSE_HIGH: Mutex<BTreeMap<u64, Option<Arc<Shadow>>>> = Mutex::new(BTreeMap::new());

fn sparse_all() -> Vec<Arc<Shadow>> {
    let mut out: Vec<Arc<Shadow>> = SPARSE
        .iter()
        .filter_map(|cell| cell.get().and_then(|s| s.clone()))
        .collect();
    out.extend(
        SPARSE_HIGH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .flatten()
            .cloned(),
    );
    out
}

fn sparse_in(start: u64, end: u64) -> Vec<Arc<Shadow>> {
    if start >= end {
        return Vec::new();
    }
    let first = start / CHUNK;
    let last = (end - 1) / CHUNK;
    let mut out: Vec<Arc<Shadow>> = (first..=last.min(511))
        .filter_map(|chunk| SPARSE[chunk as usize].get().and_then(|s| s.clone()))
        .collect();
    if last >= 512 {
        out.extend(
            SPARSE_HIGH
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|(chunk, _)| *chunk * CHUNK < end && start < (*chunk + 1) * CHUNK)
                .filter_map(|(_, s)| s.clone()),
        );
    }
    out
}

fn sparse_buffer(start: u64, len: u64, of: Option<Arc<Shadow>>) -> Option<Shadow> {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a buffer without memory.
    let made = unsafe {
        host()?.device.CreateReservedResource(
            &buffer_desc(len, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    if let Err(error) = made {
        tracing::warn!(%error, len, "no sparse buffer");
        return None;
    }
    let buffer = buffer?;
    crate::host::name(&buffer, || format!("copies of title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::info!(
        start = format_args!("{start:#x}"),
        len,
        alias = of.is_some(),
        gpu = format_args!("{gpu:#x}"),
        "sparse copies of title memory"
    );
    // SAFETY: `buffer` is a live D3D12 resource.
    let buffer_width = unsafe { buffer.GetDesc() }.Width;
    Some(Shadow {
        id: next_id(),
        buffer,
        data: std::ptr::null_mut(),
        gpu,
        buffer_width,
        start,
        len,
        copied: Mutex::new(if of.is_some() { Vec::new() } else { vec![0; (len / PAGE as u64) as usize] }),
        ranged: Mutex::new([(0, 0, 0); 2]),
        verified: Mutex::default(),
        watched: AtomicU8::new(0),
        pending: Mutex::default(),
        pending_len: std::sync::atomic::AtomicUsize::new(0),
        flights: Mutex::default(),
        merging: std::sync::RwLock::new(()),
        card_owned: Mutex::default(),
        before: Mutex::default(),
        direct: None,
        unwatched: Mutex::default(),
        clean_spans: Mutex::default(),
        page_epochs: if of.is_some() {
            Box::default()
        } else {
            let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
            (0..pages).map(|_| AtomicU64::new(0)).collect()
        },
        sparse: Some(Sparse {
            tiles: Mutex::default(),
            before: Mutex::default(),
            before_any: std::sync::atomic::AtomicBool::new(false),
            looks: Mutex::default(),
            kept: Mutex::default(),
            aliases: Mutex::default(),
            l0_pinned: if of.is_some() {
                Box::default()
            } else {
                let pages = ((start + len).div_ceil(PAGE as u64) - start / PAGE as u64) as usize;
                (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
            },
            before_bits: if of.is_some() {
                Box::default()
            } else {
                let pages = ((start + len).div_ceil(PAGE as u64) - start / PAGE as u64) as usize;
                (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
            },
            of,
        }),
        card: None,
        gone: std::sync::atomic::AtomicBool::new(false),
    })
}

/// The sparse copy `[address, end)` lies in.
fn sparse(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if cfg!(test) || (end - 1) / CHUNK != address / CHUNK {
        return None;
    }
    let chunk = address / CHUNK;
    if let Some(slot) = SPARSE.get(chunk as usize) {
        return slot
            .get_or_init(|| sparse_buffer(chunk * CHUNK, CHUNK, None).map(Arc::new))
            .clone();
    }
    SPARSE_HIGH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(chunk)
        .or_insert_with(|| sparse_buffer(chunk * CHUNK, CHUNK, None).map(Arc::new))
        .clone()
}

/// The sparse copy of the 2 GiB `address` is in.
pub(crate) fn chunk(address: u64) -> Option<Arc<Shadow>> {
    sparse(address, address + 1)
}

/// Shaders run by `list` reach the memory at `address` (and `len` bytes
/// after it, more or less) by its address.
pub(crate) fn declare(list: &HostList, address: u64, len: u64) {
    if address >> 40 != 0 || address < 1 << 20 {
        return;
    }
    if !list.mark_declared(address, len, filled_generation()) {
        return;
    }
    let Some(s) = find_reaching(address, 1) else { return };
    if s.is_direct() {
        crate::memory::reach(address, Some((&s.buffer, s.start, s.len)));
        return;
    }
    crate::memory::reach(address, None);
    let fallback;
    let root = if s.sparse.is_some() {
        s.sparse.as_ref().and_then(|sp| sp.of.as_ref()).unwrap_or(&s)
    } else {
        fallback = chunk(address);
        let Some(r) = fallback.as_ref() else { return };
        r
    };
    let Some(sparse) = &root.sparse else { return };
    let end = (address + len).min(root.start + root.len);
    {
        let page = PAGE as u64;
        let mut kept = sparse.kept.lock().unwrap_or_else(|e| e.into_inner());
        for tile in (address - root.start) / page..(end - root.start).div_ceil(page) {
            kept.insert(tile as u32);
        }
    }
    root.refresh(list, address, end - address);
}

/// Maps tiles of a sparse buffer (`first`, then each the next) to heaps,
/// batched per heap with contiguous runs coalesced.
fn map_tiles(buffer: &ID3D12Resource, tiles: &[(u32, Tile)]) {
    use windows::Win32::Graphics::Direct3D12::*;
    if tiles.is_empty() {
        return;
    }
    let Some(host) = host() else { return };
    let mut by_heap: std::collections::BTreeMap<usize, Vec<(u32, u32)>> =
        std::collections::BTreeMap::new();
    for &(at, tile) in tiles {
        by_heap.entry(tile.heap).or_default().push((at, tile.offset));
    }
    let heaps_and_lists: Vec<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, Vec<(u32, u32)>)> = {
        let pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
        by_heap
            .into_iter()
            .map(|(heap_idx, list)| (pool.heaps[heap_idx].0.clone(), list))
            .collect()
    };
    let _order = host.lock_queue_order();
    for (heap, mut list) in heaps_and_lists {
        list.sort_unstable();
        let mut coords = Vec::with_capacity(list.len());
        let mut regions = Vec::with_capacity(list.len());
        let mut flags = Vec::with_capacity(list.len());
        let mut offsets = Vec::with_capacity(list.len());
        let mut counts = Vec::with_capacity(list.len());
        let mut i = 0;
        while i < list.len() {
            let (at0, off0) = list[i];
            let mut run = 1u32;
            while i + (run as usize) < list.len()
                && list[i + (run as usize)] == (at0 + run, off0 + run)
            {
                run += 1;
            }
            coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                X: at0,
                ..Default::default()
            });
            regions.push(D3D12_TILE_REGION_SIZE {
                NumTiles: run,
                ..Default::default()
            });
            flags.push(D3D12_TILE_RANGE_FLAG_NONE);
            offsets.push(off0);
            counts.push(run);
            i += run as usize;
        }
        // SAFETY: a live sparse buffer and heap, coalesced tile runs inside both.
        unsafe {
            host.queue().UpdateTileMappings(
                buffer,
                coords.len() as u32,
                Some(coords.as_ptr()),
                Some(regions.as_ptr()),
                &heap,
                counts.len() as u32,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "sse4.1")]
unsafe fn copy_wc_page_sse41(src: *const u8, dst: *mut u8) {
    use core::arch::x86_64::{__m128i, _mm_mfence, _mm_storeu_si128, _mm_stream_load_si128};
    // SAFETY: `src` (64 KiB aligned WC tile) and `dst` (64 KiB aligned WB tile) are valid for `PAGE` bytes.
    unsafe {
        _mm_mfence();
        let mut off = 0usize;
        while off < PAGE {
            let v0 = _mm_stream_load_si128(src.add(off).cast::<__m128i>());
            let v1 = _mm_stream_load_si128(src.add(off + 16).cast::<__m128i>());
            let v2 = _mm_stream_load_si128(src.add(off + 32).cast::<__m128i>());
            let v3 = _mm_stream_load_si128(src.add(off + 48).cast::<__m128i>());
            _mm_storeu_si128(dst.add(off).cast::<__m128i>(), v0);
            _mm_storeu_si128(dst.add(off + 16).cast::<__m128i>(), v1);
            _mm_storeu_si128(dst.add(off + 32).cast::<__m128i>(), v2);
            _mm_storeu_si128(dst.add(off + 48).cast::<__m128i>(), v3);
            off += 64;
        }
        _mm_mfence();
    }
}

#[cfg(windows)]
unsafe fn copy_wc_page(src: *const u8, dst: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: SSE4.1 verified at runtime; `src` and `dst` span `PAGE` valid bytes.
        unsafe { copy_wc_page_sse41(src, dst) };
        return;
    }
    // SAFETY: `src` and `dst` span `PAGE` non-overlapping valid bytes.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, PAGE) };
}

impl Shadow {
    /// Marks tiles covering `[address, address + len)` as pinned to cached `L0`
    /// system memory so GPU->CPU copy-back never reads write-combined VRAM.
    pub(crate) fn pin_sparse_l0(&self, address: usize, len: usize) {
        #[cfg(not(windows))]
        let _ = (address, len);
        #[cfg(windows)]
        {
            if len == 0 {
                return;
            }
            let Some((root, s)) = self.sparse_root() else {
                return;
            };
            let start = root.start as usize;
            let end = address.saturating_add(len).min(start + root.len as usize);
            let from = address.max(start);
            if from >= end {
                return;
            }
            let first = ((from - start) / PAGE) as u32;
            let last = ((end - 1 - start) / PAGE) as u32;
            for t in first..=last {
                s.pin_l0_tile(t);
            }
        }
    }

    /// The copy whose tiles these are.
    fn sparse_root(&self) -> Option<(&Shadow, &Sparse)> {
        let s = self.sparse.as_ref()?;
        match &s.of {
            Some(root) => Some((root, root.sparse.as_ref()?)),
            None => Some((self, s)),
        }
    }

    /// The CPU's view of the tile `address` is in, with memory behind it,
    /// and whether it resides in `L1` write-combined VRAM.
    fn tile(&self, s: &Sparse, address: usize) -> Option<(usize, bool)> {
        let at = ((address - self.start as usize) / PAGE) as u32;
        {
            let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let frame = crate::queue::presented();
            if let Some(t) = tiles.get_mut(&at) {
                t.used = frame;
                return Some((t.data, t.vram));
            }
        }
        let want_vram = !s.is_l0_pinned(at) && vram_tiles_limit_mb() > 0;
        let mut tile = new_tile(want_vram)?;
        let frame = crate::queue::presented();
        tile.used = frame;
        let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = tiles.get_mut(&at) {
            existing.used = frame;
            let res = (existing.data, existing.vram);
            drop(tiles);
            drop(RetiredTiles {
                fence: 0,
                tiles: vec![tile],
            });
            return Some(res);
        }
        tiles.insert(at, tile);
        drop(tiles);
        map_tiles(&self.buffer, &[(at, tile)]);
        for alias in s.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let shift = ((alias.start - self.start) / PAGE as u64) as u32;
            if at >= shift {
                map_tiles(&alias.buffer, &[(at - shift, tile)]);
            }
        }
        Some((tile.data, tile.vram))
    }

    fn map_missing_tiles(
        &self,
        s: &Sparse,
        missing: &[(usize, usize)],
        out: &mut Vec<(usize, usize, usize, bool)>,
    ) {
        if missing.len() <= 1 {
            for &(at, n) in missing {
                if let Some((data, vram)) = self.tile(s, at) {
                    out.push((at, data + at % PAGE, n, vram));
                }
            }
            return;
        }
        let start = self.start as usize;
        let vram_on = vram_tiles_limit_mb() > 0;
        let mut unique: Vec<u32> = missing
            .iter()
            .map(|&(at, _)| ((at - start) / PAGE) as u32)
            .collect();
        unique.sort_unstable();
        unique.dedup();
        let completed = host().map_or(0, crate::host::Host::completed_fence);
        let mut allocs: Vec<(u32, Tile)> = Vec::with_capacity(unique.len());
        let mut need_new: Vec<(u32, bool)> = Vec::new();
        {
            let mut pool = TILES.lock().unwrap_or_else(|e| e.into_inner());
            for &tile_idx in &unique {
                let want_vram = vram_on && !s.is_l0_pinned(tile_idx);
                if let Ok(t) = try_pop_existing_tile(&mut pool, completed, want_vram) {
                    allocs.push((tile_idx, t));
                } else {
                    need_new.push((tile_idx, want_vram));
                }
            }
        }
        for (tile_idx, want_vram) in need_new {
            if let Some(t) = new_tile(want_vram) {
                allocs.push((tile_idx, t));
            }
        }
        let frame = crate::queue::presented();
        let mut mapped: Vec<(u32, Tile)> = Vec::with_capacity(allocs.len());
        let mut retired = Vec::new();
        {
            let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, mut tile) in allocs {
                if tiles.contains_key(&idx) {
                    retired.push(tile);
                    continue;
                }
                tile.used = frame;
                tiles.insert(idx, tile);
                mapped.push((idx, tile));
            }
            for &(at, n) in missing {
                let idx = ((at - start) / PAGE) as u32;
                if let Some(t) = tiles.get_mut(&idx) {
                    t.used = frame;
                    out.push((at, t.data + at % PAGE, n, t.vram));
                }
            }
        }
        if !retired.is_empty() {
            drop(RetiredTiles {
                fence: 0,
                tiles: retired,
            });
        }
        if !mapped.is_empty() {
            map_tiles(&self.buffer, &mapped);
            for alias in s.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                let shift = ((alias.start - self.start) / PAGE as u64) as u32;
                let alias_tiles: Vec<(u32, Tile)> = mapped
                    .iter()
                    .filter(|&&(at, _)| at >= shift)
                    .map(|&(at, t)| (at - shift, t))
                    .collect();
                map_tiles(&alias.buffer, &alias_tiles);
            }
        }
    }

    /// Demotes any existing `L1` VRAM tiles in `[from, to)` to cached `L0` RAM
    /// before CPU snapshot/copy-back reads them.
    fn demote_vram_tiles(&self, s: &Sparse, from: usize, to: usize) {
        let start = self.start as usize;
        let end = to.min(start + self.len as usize);
        let lo = from.max(start);
        if lo >= end {
            return;
        }
        let first = ((lo - start) / PAGE) as u32;
        let last = ((end - 1 - start) / PAGE) as u32;
        let mut candidates = Vec::new();
        {
            let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            for at in first..=last {
                s.pin_l0_tile(at);
                if let Some(t) = tiles.get(&at)
                    && t.vram
                {
                    candidates.push(at);
                }
            }
        }
        if candidates.is_empty() {
            return;
        }
        if let Some(h) = host() {
            h.drain_for_sparse_demote();
        }
        let mut new_l0 = Vec::with_capacity(candidates.len());
        for _ in &candidates {
            let Some(t) = new_tile(false) else {
                break;
            };
            new_l0.push(t);
        }
        let mut remapped = Vec::with_capacity(new_l0.len());
        let mut retired = Vec::with_capacity(new_l0.len());
        let mut unused_l0 = Vec::new();
        {
            let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            for (at, mut l0_tile) in candidates.into_iter().zip(new_l0) {
                match tiles.get_mut(&at) {
                    Some(cur) if cur.vram => {
                        let old = *cur;
                        // SAFETY: in-flight GPU work was drained above; `old.data` and `l0_tile.data`
                        // are distinct `PAGE`-byte mappings.
                        unsafe {
                            copy_wc_page(old.data as *const u8, l0_tile.data as *mut u8);
                        }
                        l0_tile.used = old.used;
                        *cur = l0_tile;
                        remapped.push((at, l0_tile));
                        retired.push(old);
                    }
                    _ => unused_l0.push(l0_tile),
                }
            }
        }
        if !unused_l0.is_empty() {
            drop(RetiredTiles {
                fence: 0,
                tiles: unused_l0,
            });
        }
        if remapped.is_empty() {
            return;
        }
        VRAM_DEMOTIONS.fetch_add(remapped.len() as u64, Ordering::Relaxed);
        map_tiles(&self.buffer, &remapped);
        for alias in s.aliases.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let shift = ((alias.start - self.start) / PAGE as u64) as u32;
            let shifted: Vec<(u32, Tile)> = remapped
                .iter()
                .filter(|&&(at, _)| at >= shift)
                .map(|&(at, t)| (at - shift, t))
                .collect();
            if !shifted.is_empty() {
                map_tiles(&alias.buffer, &shifted);
            }
        }
        let fence = crate::host::in_flight_fence()
            .max(crate::host::finished_fence())
            .saturating_add(4);
        crate::host::retire(RetiredTiles {
            fence,
            tiles: retired,
        });
    }

    /// Runs `f` on the CPU's view of each tile's part of `[from, to)`: its
    /// title address, the view, its length.
    fn each_tile(&self, s: &Sparse, from: usize, to: usize, mut f: impl FnMut(usize, *mut u8, usize)) {
        let mut at = from;
        while at < to {
            let n = (PAGE - at % PAGE).min(to - at);
            if let Some((data, _)) = self.tile(s, at) {
                f(at, (data + at % PAGE) as *mut u8, n);
            }
            at += n;
        }
    }

    /// A sparse copy from a start `address` is a multiple of `element` bytes
    /// after.
    fn sparse_on_element(self: &Arc<Self>, address: u64, element: u64) -> Option<Arc<Shadow>> {
        if element == 0 || (address - self.start) % element == 0 {
            return Some(self.clone());
        }
        let s = self.sparse.as_ref()?;
        let page = PAGE as u64;
        let mut base = self.start + page;
        while base <= address && base - self.start <= 4096 * page {
            if (address - base) % element == 0 {
                let mut aliases = s.aliases.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(a) = aliases.iter().find(|a| a.start == base) {
                    return Some(a.clone());
                }
                let len = self.start + self.len - base;
                let made = Arc::new(sparse_buffer(base, len, Some(self.clone()))?);
                aliases.push(made.clone());
                drop(aliases);
                let shift = ((base - self.start) / page) as u32;
                let tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
                let known: Vec<(u32, Tile)> = tiles
                    .iter()
                    .filter(|(at, _)| **at >= shift)
                    .map(|(at, t)| (at - shift, *t))
                    .collect();
                map_tiles(&made.buffer, &known);
                drop(tiles);
                return Some(made);
            }
            base += page;
        }
        None
    }

    /// The CPU's views of each tile's part of `[from, to)`: its title
    /// address, the view, its length. Tiles already mapped are found under
    /// one lock (the world declares ~160 GB of ranges a frame: one lock per
    /// 64 KiB tile was a tenth of the submitting thread's time).
    fn tiles_of(&self, s: &Sparse, from: usize, to: usize) -> Vec<(usize, usize, usize, bool)> {
        self.tiles_of_spans(s, &[(from, to)])
    }

    fn tiles_of_spans(
        &self,
        s: &Sparse,
        spans: &[(usize, usize)],
    ) -> Vec<(usize, usize, usize, bool)> {
        let start = self.start as usize;
        let total_pages: usize = spans
            .iter()
            .map(|&(from, to)| (to - from).div_ceil(PAGE) + 1)
            .sum();
        let mut views = Vec::with_capacity(total_pages);
        let mut missing = Vec::new();
        {
            let mut tiles = s.tiles.lock().unwrap_or_else(|e| e.into_inner());
            let frame = crate::queue::presented();
            for &(from, to) in spans {
                let mut at = from;
                while at < to {
                    let n = (PAGE - at % PAGE).min(to - at);
                    match tiles.get_mut(&(((at - start) / PAGE) as u32)) {
                        Some(t) => {
                            t.used = frame;
                            views.push((at, t.data + at % PAGE, n, t.vram));
                        }
                        None => missing.push((at, n)),
                    }
                    at += n;
                }
            }
        }
        if !missing.is_empty() {
            self.map_missing_tiles(s, &missing, &mut views);
        }
        views
    }

    /// [`Shadow::writing`] of a sparse copy. A range inside one already
    /// declared for this submission has its tiles' snapshots taken; new
    /// snapshots are copied on several threads (hundreds of MB a frame).
    fn sparse_writing(&self, s: &Sparse, address: usize, len: usize) {
        let end = address + len;
        let covered = {
            let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let covered = pending.iter().any(|&(a, b)| a <= address && end <= b);
            if crate::host::relay() {
                self.flights
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .declare((address, end), PREPARED.load(Ordering::Relaxed));
            }
            pending.insert((address, end));
            self.pending_len.store(pending.len(), Ordering::Relaxed);
            covered
        };
        #[cfg(feature = "diagnostics")]
        SPARSE_WRITES[0].fetch_add(len as u64, Ordering::Relaxed);
        self.demote_vram_tiles(s, address, end);
        if covered {
            return;
        }
        let views = self.tiles_of(s, address, end);
        let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
        let start = self.start as usize;
        // (tile, the start of its view) of tiles without a snapshot yet.
        let new: Vec<(u32, usize)> = views
            .iter()
            .map(|&(at, data, _, _)| (((at - start) / PAGE) as u32, data - at % PAGE))
            .filter(|(tile, _)| !before.contains_key(tile))
            .collect();
        if new.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        SPARSE_WRITES[1].fetch_add((new.len() * PAGE) as u64, Ordering::Relaxed);
        let mut bufs = pooled_tiles(new.len());
        let copies: Vec<(usize, usize)> =
            new.iter().zip(&mut bufs).map(|(&(_, view), buf)| (view, buf.as_mut_ptr() as usize)).collect();
        crate::host::in_parallel(&copies, 16, |chunk| {
            for &(view, buf) in chunk {
                // SAFETY: the tile's mapping; a buffer with room for a tile,
                // each written by one thread.
                unsafe { std::ptr::copy_nonoverlapping(view as *const u8, buf as *mut u8, PAGE) };
            }
        });
        for (&(tile, _), mut buf) in new.iter().zip(bufs) {
            // SAFETY: filled above, within its capacity.
            unsafe { buf.set_len(PAGE) };
            before.insert(tile, buf);
            s.set_before(tile);
        }
        s.before_any.store(true, Ordering::Release);
    }

    /// [`Shadow::copy_back`] of a sparse copy, its tiles on several threads.
    fn sparse_back(&self, s: &Sparse, address: usize, len: usize) -> usize {
        let views = self.tiles_of(s, address, address + len);
        let filter_marks = crate::marks::filter_copy_back();
        let start = self.start as usize;
        let synced_pages = Mutex::new(Vec::<usize>::new());
        let written = std::sync::atomic::AtomicUsize::new(0);
        {
            let mut dirty_words = Vec::new();
            let mut before = s.before.lock().unwrap_or_else(|e| e.into_inner());
            let work: Vec<(usize, usize, usize, usize)> = views
                .iter()
                .filter_map(|&(at, data, n, _)| {
                    if filter_marks {
                        if !crate::marks::is_page_marked(at) {
                            return None;
                        }
                        let w = crate::marks::word_index(at);
                        if dirty_words.last().copied() != Some(w) {
                            dirty_words.push(w);
                        }
                        #[cfg(feature = "diagnostics")]
                        SPARSE_WRITES[2].fetch_add(n as u64, Ordering::Relaxed);
                    }
                    let old = before.get_mut(&(((at - start) / PAGE) as u32))?;
                    Some((at, data, n, old.as_mut_ptr() as usize + at % PAGE))
                })
                .collect();
            crate::marks::note_dirty_words(&dirty_words);
            crate::host::in_parallel(&work, 8, |chunk| {
                let mut title: Option<Vec<u8>> = None;
                let mut local_synced: Vec<usize> = Vec::new();
                for &(at, data, n, old) in chunk {
                    // SAFETY: the tile's mapping and its snapshot (kept under the
                    // lock held above); this tile is this thread's alone.
                    let host = unsafe { std::slice::from_raw_parts_mut(data as *mut u8, n) };
                    let old = unsafe { std::slice::from_raw_parts_mut(old as *mut u8, n) };
                    #[cfg(feature = "diagnostics")]
                    SPARSE_WRITES[3].fetch_add(n as u64, Ordering::Relaxed);
                    if slices_equal(host, old) {
                        continue;
                    }
                    #[cfg(feature = "diagnostics")]
                    SPARSE_WRITES[4].fetch_add(n as u64, Ordering::Relaxed);
                    let buf = title.get_or_insert_with(|| {
                        let mut v = pooled(PAGE);
                        v.resize(PAGE, 0);
                        v
                    });
                    if !crate::host::read_into(at as *const u8, &mut buf[..n]) {
                        continue;
                    }
                    if let Some((dirty_start, dirty_end)) =
                        merge_gpu_writes_mut(&mut buf[..n], host, old)
                    {
                        let dirty_len = dirty_end - dirty_start;
                        let dst = at + dirty_start;
                        if !crate::watch::write_beside(dst, &buf[dirty_start..dirty_end]) {
                            crate::watch::open_for_sync_write(dst, dirty_len);
                            crate::host::write_mapped(
                                dst as *mut u8,
                                buf[dirty_start..].as_ptr(),
                                dirty_len,
                            );
                        }
                        if n == PAGE && at % PAGE == 0 {
                            local_synced.push(at / PAGE);
                        }
                        written.fetch_add(dirty_len, Ordering::Relaxed);
                    }
                }
                if !local_synced.is_empty() {
                    synced_pages
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(local_synced);
                }
                if let Some(buf) = title {
                    give_back(buf);
                }
            });
        }
        let written = written.into_inner();
        let mut synced = synced_pages.into_inner().unwrap_or_else(|e| e.into_inner());
        if !synced.is_empty() {
            synced.sort_unstable();
            synced.dedup();
            let mut i = 0;
            while i < synced.len() {
                let r0 = synced[i];
                let mut r1 = r0 + 1;
                while i + 1 < synced.len() && synced[i + 1] == r1 {
                    i += 1;
                    r1 += 1;
                }
                self.stamp_synced_pages(&synced[..], r0, r1, true);
                i += 1;
            }
        }
        self.copy_back_done(&[(address, address + len)]);
        written
    }
}

/// Merges bytes the GPU changed (`host != staging_old` / `old`) into `title`
/// and updates both `host` and `old` to match `title`, returning the tight
/// `[first, last)` byte span where `title` was modified (or `None` if nothing
/// changed). Uses 32-byte AVX2 comparisons when available, else 8-byte `u64`
/// scans, so unchanged blocks skip per-byte branching.
fn merge_gpu_writes_mut(
    title: &mut [u8],
    host: &mut [u8],
    old: &mut [u8],
) -> Option<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_merge() {
        // SAFETY: `use_avx2_merge()` verified runtime AVX2 support.
        return unsafe { merge_gpu_writes_mut_avx2(title, host, old) };
    }
    merge_gpu_writes_mut_scalar(title, host, old)
}

/// Compares two byte slices for equality using 32-byte AVX2 comparisons when
/// available so `UnchangedPages::differs` and `sparse_back` avoid external C
/// `memcmp` calls across Wine.
#[inline]
fn slices_equal(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2_merge() {
        // SAFETY: `use_avx2_merge()` verified runtime AVX2 support.
        return unsafe { slices_equal_avx2(a, b) };
    }
    a == b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slices_equal_avx2(a: &[u8], b: &[u8]) -> bool {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
    };
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 128 <= n {
        // SAFETY: `i + 128 <= n` bounds all four 32-byte unaligned loads in both slices.
        let same = unsafe {
            let eq0 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
            );
            let eq1 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i + 32).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i + 32).cast::<__m256i>()),
            );
            let eq2 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i + 64).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i + 64).cast::<__m256i>()),
            );
            let eq3 = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i + 96).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i + 96).cast::<__m256i>()),
            );
            let combined = _mm256_and_si256(_mm256_and_si256(eq0, eq1), _mm256_and_si256(eq2, eq3));
            _mm256_movemask_epi8(combined) == -1i32
        };
        if !same {
            return false;
        }
        i += 128;
    }
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps both 32-byte unaligned loads in bounds.
        let same = unsafe {
            let eq = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(pa.add(i).cast::<__m256i>()),
                _mm256_loadu_si256(pb.add(i).cast::<__m256i>()),
            );
            _mm256_movemask_epi8(eq) == -1i32
        };
        if !same {
            return false;
        }
        i += 32;
    }
    a[i..] == b[i..]
}

#[cfg(target_arch = "x86_64")]
fn use_avx2_merge() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

fn merge_gpu_writes_mut_scalar(
    title: &mut [u8],
    host: &mut [u8],
    old: &mut [u8],
) -> Option<(usize, usize)> {
    let n = title.len().min(host.len()).min(old.len());
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut i = 0;
    while i + 8 <= n {
        let hw = u64::from_ne_bytes(host[i..i + 8].try_into().unwrap());
        let ow = u64::from_ne_bytes(old[i..i + 8].try_into().unwrap());
        if hw == ow {
            let tw = &title[i..i + 8];
            host[i..i + 8].copy_from_slice(tw);
            old[i..i + 8].copy_from_slice(tw);
        } else {
            for k in i..i + 8 {
                let h = host[k];
                if h != old[k] && title[k] != h {
                    title[k] = h;
                    first = first.min(k);
                    last = k + 1;
                }
                let t = title[k];
                host[k] = t;
                old[k] = t;
            }
        }
        i += 8;
    }
    for k in i..n {
        let h = host[k];
        if h != old[k] && title[k] != h {
            title[k] = h;
            first = first.min(k);
            last = k + 1;
        }
        let t = title[k];
        host[k] = t;
        old[k] = t;
    }
    (first < last).then_some((first, last))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_gpu_writes_mut_avx2(
    title: &mut [u8],
    host: &mut [u8],
    old: &mut [u8],
) -> Option<(usize, usize)> {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_storeu_si256,
    };
    let n = title.len().min(host.len()).min(old.len());
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` bounds every slice and unaligned AVX2 loads/stores are valid here.
        let unchanged = unsafe {
            let h = _mm256_loadu_si256(host.as_ptr().add(i).cast::<__m256i>());
            let o = _mm256_loadu_si256(old.as_ptr().add(i).cast::<__m256i>());
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(h, o)) == -1i32
        };
        if unchanged {
            // SAFETY: `i + 32 <= n` and `title` does not alias `host` or `old`.
            unsafe {
                let t = _mm256_loadu_si256(title.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(host.as_mut_ptr().add(i).cast::<__m256i>(), t);
                _mm256_storeu_si256(old.as_mut_ptr().add(i).cast::<__m256i>(), t);
            }
        } else {
            for k in i..i + 32 {
                let h = host[k];
                if h != old[k] && title[k] != h {
                    title[k] = h;
                    first = first.min(k);
                    last = k + 1;
                }
                let t = title[k];
                host[k] = t;
                old[k] = t;
            }
        }
        i += 32;
    }
    for k in i..n {
        let h = host[k];
        if h != old[k] && title[k] != h {
            title[k] = h;
            first = first.min(k);
            last = k + 1;
        }
        let t = title[k];
        host[k] = t;
        old[k] = t;
    }
    (first < last).then_some((first, last))
}

/// Merges GPU-modified bytes (`gpu_new != staging_old`) into `title` and syncs
/// `staging_old` to the merged bytes. Returns `(dirty_span_for_title, cpu_modified)`
/// where `cpu_modified` is true if any byte unchanged by the GPU differed in `title`
/// (a concurrent title CPU write that must be uploaded back to VRAM).
fn merge_gpu_writes_card(
    title: &mut [u8],
    staging_old: &mut [u8],
    gpu_new: &[u8],
) -> (Option<(usize, usize)>, bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_merge() {
        // SAFETY: `use_avx2_merge()` verified runtime AVX2 support.
        return unsafe { merge_gpu_writes_card_avx2(title, staging_old, gpu_new) };
    }
    merge_gpu_writes_card_scalar(title, staging_old, gpu_new)
}

fn merge_gpu_writes_card_scalar(
    title: &mut [u8],
    staging_old: &mut [u8],
    gpu_new: &[u8],
) -> (Option<(usize, usize)>, bool) {
    let n = title.len().min(staging_old.len()).min(gpu_new.len());
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut cpu_modified = false;
    let mut i = 0;
    while i + 8 <= n {
        let gw = u64::from_ne_bytes(gpu_new[i..i + 8].try_into().unwrap());
        let ow = u64::from_ne_bytes(staging_old[i..i + 8].try_into().unwrap());
        if gw == ow {
            let tw = u64::from_ne_bytes(title[i..i + 8].try_into().unwrap());
            if tw != ow {
                staging_old[i..i + 8].copy_from_slice(&title[i..i + 8]);
                cpu_modified = true;
            }
        } else {
            for k in i..i + 8 {
                let g = gpu_new[k];
                let o = staging_old[k];
                if g != o {
                    if title[k] != g {
                        title[k] = g;
                        first = first.min(k);
                        last = k + 1;
                    }
                    staging_old[k] = g;
                } else if title[k] != o {
                    staging_old[k] = title[k];
                    cpu_modified = true;
                }
            }
        }
        i += 8;
    }
    for k in i..n {
        let g = gpu_new[k];
        let o = staging_old[k];
        if g != o {
            if title[k] != g {
                title[k] = g;
                first = first.min(k);
                last = k + 1;
            }
            staging_old[k] = g;
        } else if title[k] != o {
            staging_old[k] = title[k];
            cpu_modified = true;
        }
    }
    ((first < last).then_some((first, last)), cpu_modified)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_gpu_writes_card_avx2(
    title: &mut [u8],
    staging_old: &mut [u8],
    gpu_new: &[u8],
) -> (Option<(usize, usize)>, bool) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_storeu_si256,
    };
    let n = title.len().min(staging_old.len()).min(gpu_new.len());
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut cpu_modified = false;
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` bounds every slice and unaligned AVX2 loads are valid here.
        let (g, o) = unsafe {
            (
                _mm256_loadu_si256(gpu_new.as_ptr().add(i).cast::<__m256i>()),
                _mm256_loadu_si256(staging_old.as_ptr().add(i).cast::<__m256i>()),
            )
        };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(g, o)) == -1i32 {
            // SAFETY: `i + 32 <= n` bounds `title` and `staging_old`.
            unsafe {
                let t = _mm256_loadu_si256(title.as_ptr().add(i).cast::<__m256i>());
                if _mm256_movemask_epi8(_mm256_cmpeq_epi8(t, o)) != -1i32 {
                    _mm256_storeu_si256(staging_old.as_mut_ptr().add(i).cast::<__m256i>(), t);
                    cpu_modified = true;
                }
            }
        } else {
            for k in i..i + 32 {
                let g = gpu_new[k];
                let o = staging_old[k];
                if g != o {
                    if title[k] != g {
                        title[k] = g;
                        first = first.min(k);
                        last = k + 1;
                    }
                    staging_old[k] = g;
                } else if title[k] != o {
                    staging_old[k] = title[k];
                    cpu_modified = true;
                }
            }
        }
        i += 32;
    }
    for k in i..n {
        let g = gpu_new[k];
        let o = staging_old[k];
        if g != o {
            if title[k] != g {
                title[k] = g;
                first = first.min(k);
                last = k + 1;
            }
            staging_old[k] = g;
        } else if title[k] != o {
            staging_old[k] = title[k];
            cpu_modified = true;
        }
    }
    ((first < last).then_some((first, last)), cpu_modified)
}

// Small buffers are common. Once a backward search is a page away from
// the requested end, only entries in the long-buffer index can reach it.
const SHORT_BUFFER: u64 = PAGE as u64;

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

struct BufferMap {
    entries: BTreeMap<(u64, usize), Entry>,
    long_ends: BTreeMap<(u64, usize), u64>,
    // Releasing a buffer can leave this bound larger than necessary.
    longest: u64,
}

impl BufferMap {
    const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            long_ends: BTreeMap::new(),
            longest: 0,
        }
    }

    fn register(&mut self, resource: usize, start: u64, len: u64) -> Option<Entry> {
        let key = (start, resource);
        let end = start.saturating_add(len);
        self.longest = self.longest.max(len);
        let previous = self.entries.insert(key, Entry { end, shadow: None });
        if len > SHORT_BUFFER {
            self.long_ends.insert(key, end);
        } else if previous.is_some() {
            self.long_ends.remove(&key);
        }
        previous
    }

    fn unregister(&mut self, resource: usize, start: u64) -> Option<Entry> {
        let key = (start, resource);
        self.long_ends.remove(&key);
        self.entries.remove(&key)
    }

    fn containing(&self, address: u64, end: u64) -> Option<(&(u64, usize), &Entry)> {
        let last = (address, usize::MAX);
        let mut earlier = self.entries.range(..=last).rev();
        let nearest = earlier.next()?;
        if nearest.1.end >= end {
            return Some(nearest);
        }
        let nearby = end.saturating_sub(SHORT_BUFFER);
        if let Some(hit) = earlier
            .take_while(|(key, _)| key.0 >= nearby)
            .find(|(_, entry)| entry.end >= end)
        {
            return Some(hit);
        }
        let earliest = end.saturating_sub(self.longest);
        let (key, _) = self
            .long_ends
            .range(..=last)
            .rev()
            .take_while(|(key, _)| key.0 >= earliest)
            .find(|(_, limit)| **limit >= end)?;
        self.entries.get_key_value(key)
    }

    /// Picks a buffer covering `[address, end)`, preferring one whose shadow
    /// copy already exists so inner sub-buffers share an enclosing copy.
    fn containing_prefer_made(&self, address: u64, end: u64) -> Option<(u64, usize)> {
        let last = (address, usize::MAX);
        let hybrid = !sparse_buffers_enabled() && crate::card::enabled();
        let min_card = if hybrid { crate::card::min_bytes() } else { u64::MAX };
        let mut first = None;
        let mut first_cardable = None;
        let mut earlier = self.entries.range(..=last).rev();
        if let Some((k, e)) = earlier.next()
            && e.end >= end
        {
            if e.shadow.is_some() {
                return Some(*k);
            }
            first = Some(*k);
            if hybrid && (e.end - k.0).next_multiple_of(1 << 16) >= min_card {
                first_cardable = Some(*k);
            }
        }
        let nearby = end.saturating_sub(SHORT_BUFFER);
        for (k, e) in earlier.take_while(|(k, _)| k.0 >= nearby) {
            if e.end >= end {
                if first.is_none() {
                    first = Some(*k);
                }
                if e.shadow.is_some() {
                    return Some(*k);
                }
                if hybrid
                    && first_cardable.is_none()
                    && (e.end - k.0).next_multiple_of(1 << 16) >= min_card
                {
                    first_cardable = Some(*k);
                }
            }
        }
        let earliest = end.saturating_sub(self.longest);
        for (k, &limit) in self
            .long_ends
            .range(..=last)
            .rev()
            .take_while(|(k, _)| k.0 >= earliest)
        {
            if limit >= end
                && let Some(e) = self.entries.get(k)
            {
                if first.is_none() {
                    first = Some(*k);
                }
                if e.shadow.is_some() {
                    return Some(*k);
                }
                if hybrid
                    && first_cardable.is_none()
                    && (e.end - k.0).next_multiple_of(1 << 16) >= min_card
                {
                    first_cardable = Some(*k);
                }
            }
        }
        first_cardable.or(first)
    }
}

/// Title buffers by (start address, resource), with their copy once made.
static BUFFERS: std::sync::RwLock<BufferMap> = std::sync::RwLock::new(BufferMap::new());
static BUFFER_GENERATION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn buffer_generation() -> u64 {
    BUFFER_GENERATION.load(Ordering::Acquire)
}

const FIND_CACHE_LIMIT: usize = 8192;

fn lookup_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_LOOKUP_CACHE").is_none_or(|v| v != "0"))
}

struct FindCache {
    generation: u64,
    map: crate::fx::Map<(u64, u64), Weak<Shadow>>,
}

impl Default for FindCache {
    fn default() -> Self {
        Self {
            generation: u64::MAX,
            map: crate::fx::Map::default(),
        }
    }
}

const REACHING_CACHE_LEN: usize = 1024;

#[derive(Clone)]
struct ReachingSlot {
    address: u64,
    reach: u64,
    generation: u64,
    end: Option<u64>,
    shadow: Weak<Shadow>,
}

impl Default for ReachingSlot {
    fn default() -> Self {
        Self {
            address: 0,
            reach: 0,
            generation: u64::MAX,
            end: None,
            shadow: Weak::new(),
        }
    }
}

const IN_BUFFER_SLOTS: usize = 8;

#[derive(Clone, Copy, Default)]
struct InBufferSlot {
    start: u64,
    end: u64,
    generation: u64,
}

thread_local! {
    static FIND_CACHE: RefCell<FindCache> = RefCell::new(FindCache::default());
    static IN_BUFFER_CACHE: RefCell<([InBufferSlot; IN_BUFFER_SLOTS], usize)> =
        const {
            RefCell::new((
                [InBufferSlot {
                    start: 0,
                    end: 0,
                    generation: u64::MAX,
                }; IN_BUFFER_SLOTS],
                0,
            ))
        };
    static REACHING_CACHE: RefCell<Box<[ReachingSlot]>> = RefCell::new(
        std::iter::repeat_with(ReachingSlot::default)
            .take(REACHING_CACHE_LEN)
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
}

fn buffers() -> std::sync::RwLockWriteGuard<'static, BufferMap> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BufferMap> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    let before = map.register(resource, start, len);
    // Counted after the insert while holding `BUFFERS`, so concurrent readers
    // cannot cache pre-insert table results under the new generation.
    BUFFER_GENERATION.fetch_add(1, Ordering::SeqCst);
    drop(map);
    // A buffer made again at the same place and address: its old copy may
    // still be named by lists and descriptors, as one the title released.
    if let Some(shadow) = before.and_then(|e| e.shadow) {
        crate::host::retire(shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    let gone = map.unregister(resource, start);
    if gone.is_some() {
        // Counted after the remove while holding `BUFFERS`, so concurrent readers
        // cannot cache pre-remove table results under the new generation.
        BUFFER_GENERATION.fetch_add(1, Ordering::SeqCst);
    }
    drop(map);
    if let Some(shadow) = gone.and_then(|e| e.shadow) {
        shadow.gone.store(true, Ordering::Relaxed);
        crate::host::retire(shadow);
    }
}

/// Whether a title buffer holds `[address, address + len)` (its memory is
/// the title's, without asking the kernel).
pub(crate) fn in_buffer(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return false;
    };
    if lookup_cache() {
        let generation = buffer_generation();
        let hit = IN_BUFFER_CACHE.with(|cache| {
            let (slots, _) = &*cache.borrow();
            slots
                .iter()
                .any(|s| s.generation == generation && s.start <= address && end <= s.end)
        });
        if hit && buffer_generation() == generation {
            return true;
        }
        let found = buffers_read()
            .containing(address, end)
            .map(|(&(s, _), e)| (s, e.end));
        let Some((entry_start, entry_end)) = found else {
            return false;
        };
        if buffer_generation() == generation {
            IN_BUFFER_CACHE.with(|cache| {
                let (slots, next) = &mut *cache.borrow_mut();
                slots[*next] = InBufferSlot {
                    start: entry_start,
                    end: entry_end,
                    generation,
                };
                *next = (*next + 1) & (IN_BUFFER_SLOTS - 1);
            });
        }
        return true;
    }
    buffers_read().containing(address, end).is_some()
}

/// The copy of a title buffer holding `[address, address + len)`: of one
/// whose copy is made already if there is one (a buffer inside another,
/// say in the world's 174 MB heap, then shares its copy instead of paying
/// for its bytes twice, and the GPU's writes land in one copy), else of
/// the innermost, made now.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if address == 0 {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    if let Some(window) = direct(address, end) {
        return Some(window);
    }
    if sparse_buffers_enabled() {
        if let Some(copy) = sparse(address, end) {
            return Some(copy);
        }
        return cached_lookup(address, len);
    }
    if let Some(shadow) = cached_lookup(address, len) {
        return Some(shadow);
    }
    sparse(address, end)
}

fn cached_lookup(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if !lookup_cache() {
        return find_copy_inner(address, len).map(|(shadow, _)| shadow);
    }
    let generation = buffer_generation();
    let key = (address, len.max(1));
    let cached = FIND_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.generation != generation {
            cache.map.clear();
            cache.generation = generation;
            return None;
        }
        cache.map.get(&key).and_then(Weak::upgrade)
    });
    if cached.is_some() && buffer_generation() == generation {
        return cached;
    }
    let (shadow, registered) = find_copy_inner(address, len)?;
    if registered {
        FIND_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            let now = buffer_generation();
            if now != generation {
                cache.map.clear();
                cache.generation = now;
            } else {
                if cache.map.len() >= FIND_CACHE_LIMIT {
                    cache.map.clear();
                }
                cache.map.insert(key, Arc::downgrade(&shadow));
            }
        });
    }
    Some(shadow)
}

fn find_copy(address: u64, len: u64) -> Option<Arc<Shadow>> {
    find_copy_inner(address, len).map(|(shadow, _)| shadow)
}

fn find_copy_inner(address: u64, len: u64) -> Option<(Arc<Shadow>, bool)> {
    let end = address.checked_add(len.max(1))?;
    if sparse_buffers_enabled()
        && let Some(copy) = sparse(address, end)
    {
        return Some((copy, false));
    }
    let hybrid = !sparse_buffers_enabled() && crate::card::enabled();
    // Shared read fast path: most lookups hit an already-allocated shadow.
    {
        let map = buffers_read();
        match map.containing_prefer_made(address, end) {
            Some(key) => {
                if let Some(entry) = map.entries.get(&key) {
                    if let Some(shadow) = &entry.shadow {
                        return Some((shadow.clone(), true));
                    }
                    if hybrid
                        && (entry.end - key.0).next_multiple_of(1 << 16) < crate::card::min_bytes()
                    {
                        drop(map);
                        if let Some(copy) = sparse(address, end) {
                            return Some((copy, false));
                        }
                    }
                }
            }
            None => {
                drop(map);
                return loose(address, end).map(|s| (s, false));
            }
        }
    }
    let mut map = buffers();
    let key = map.containing_prefer_made(address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end).map(|s| (s, false));
    };
    let entry_len = map.entries.get(&key)?.end - key.0;
    let size = entry_len.next_multiple_of(1 << 16);
    if map.entries.get(&key)?.shadow.is_none()
        && hybrid
        && !crate::card::can_place(host()?, size)
    {
        drop(map);
        if let Some(copy) = sparse(address, end) {
            return Some((copy, false));
        }
        map = buffers();
    }
    let entry = map.entries.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        let size = len.next_multiple_of(1 << 16);
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let h = host()?;
        let (staging, data) = h.shared_buffer(size)?;
        crate::host::name(&staging, || format!("title buffer {:#x}+{len:#x}", key.0));
        let (buffer, card) = match crate::card::CardState::try_new(h, &staging, data as usize, size) {
            Some(card) => {
                let vram = card.vram.clone();
                crate::host::name(&vram, || format!("title buffer {:#x}+{len:#x} VRAM", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "large buffer placed in VRAM (card buffer)"
                );
                (vram, Some(card))
            }
            None => {
                if hybrid && !cfg!(test) && (end - 1) / CHUNK == address / CHUNK {
                    drop(map);
                    crate::host::retire(staging);
                    if let Some(copy) = sparse(address, end) {
                        return Some((copy, false));
                    }
                    return None;
                }
                if len >= 16 << 20 {
                    tracing::info!(
                        start = format_args!("{:#x}", key.0),
                        len,
                        "large buffer copied to the host"
                    );
                } else {
                    tracing::debug!(
                        start = format_args!("{:#x}", key.0),
                        len,
                        "buffer copied to the host"
                    );
                }
                (staging, None)
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        entry.shadow = Some(Arc::new(Shadow::new(buffer, data, gpu, key.0, len, card)));
    }
    entry.shadow.clone().map(|s| (s, true))
}

/// The copy holding `address` for a view without a size (a root view, which
/// the host does not bound): in memory outside buffers, one with at least
/// `reach` bytes after `address`. A window ending sooner than the data read
/// through the view is a GPU page fault.
pub(crate) fn has_direct_in(start: u64, end: u64) -> bool {
    start < end
        && windows_of_memory()
            .range(..end)
            .any(|(_, s)| s.start + s.len > start)
}

pub(crate) fn find_reaching_with_end(address: u64, reach: u64) -> Option<(Arc<Shadow>, Option<u64>)> {
    if address == 0 {
        return None;
    }
    let use_cache = lookup_cache();
    let idx = (((address >> 4) ^ (address >> 16) ^ reach) as usize) & (REACHING_CACHE_LEN - 1);
    let generation = if use_cache { buffer_generation() } else { 0 };
    if use_cache {
        let hit = REACHING_CACHE.with(|cache| {
            let cache = cache.borrow();
            let slot = &cache[idx];
            if slot.generation == generation && slot.address == address && slot.reach == reach {
                slot.shadow.upgrade().map(|s| (s, slot.end))
            } else {
                None
            }
        });
        if hit.is_some() && buffer_generation() == generation {
            return hit;
        }
    }
    // To the end of the innermost buffer holding it: a window ending sooner
    // faults.
    let end = address
        .checked_add(1)
        .and_then(|e| buffers_read().containing(address, e).map(|(_, entry)| entry.end));
    let shadow = if let Some(end) = end {
        direct(address, end).or_else(|| find_copy(address, 1))?
    } else {
        let limit = address.checked_add(reach)?;
        direct(address, limit).or_else(|| loose(address, limit))?
    };
    if use_cache && buffer_generation() == generation {
        REACHING_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            cache[idx] = ReachingSlot {
                address,
                reach,
                generation,
                end,
                shadow: Arc::downgrade(&shadow),
            };
        });
    }
    Some((shadow, end))
}

pub(crate) fn find_reaching(address: u64, reach: u64) -> Option<Arc<Shadow>> {
    find_reaching_with_end(address, reach).map(|(s, _)| s)
}

/// Targets also use memory outside any buffer object as GPU memory
/// (e.g. UI vertices, from their own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// shortcut: copies of windows are never freed; key them to the title's
/// allocations if memory use grows.
/// Copies of title memory outside buffers align to this window size
/// (`BOXON_LOOSE_WINDOW_KIB`, default 256 KiB, clamped power of two `[64, 4096]`).
fn loose_window() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        let kib = boxon_core::env::var_result("BOXON_LOOSE_WINDOW_KIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(256)
            .clamp(64, 4096);
        kib.next_power_of_two() << 10
    })
}

/// Copies of title memory outside buffers, by (start, length), paired with their
/// last-access timestamp in milliseconds.
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>> =
    std::sync::RwLock::new(BTreeMap::new());

fn loose_now_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

fn window_idle_ms() -> u64 {
    static IDLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *IDLE.get_or_init(|| {
        boxon_core::env::var_result("BOXON_WINDOW_IDLE_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(30)
            .saturating_mul(1000)
    })
}

/// Frees loose shadow windows unreferenced for at least `idle_ms`.
fn sweep_loose_with(idle_ms: u64) -> usize {
    if idle_ms == 0 {
        return 0;
    }
    let now = loose_now_ms();
    let evicted: Vec<(u64, Arc<Shadow>)> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let stale: Vec<(u64, u64)> = map
            .iter()
            .filter_map(|(&key, (shadow, last_used))| {
                (now.saturating_sub(last_used.load(Ordering::Relaxed)) >= idle_ms
                    && shadow.pending_len.load(Ordering::Relaxed) == 0
                    && Arc::strong_count(shadow) == 1)
                    .then_some(key)
            })
            .collect();
        if stale.is_empty() {
            return 0;
        }
        let mut out = Vec::with_capacity(stale.len());
        for key in stale {
            if let Some((shadow, _)) = map.remove(&key) {
                out.push((key.1, shadow));
            }
        }
        BUFFER_GENERATION.fetch_add(1, Ordering::SeqCst);
        out
    };
    let count = evicted.len();
    let megabytes: u64 = evicted.iter().map(|(len, _)| *len).sum::<u64>() >> 20;
    for (_, shadow) in evicted {
        crate::host::retire(shadow);
    }
    tracing::info!(windows = count, megabytes, "idle loose windows freed");
    count
}

fn sweep_loose() {
    sweep_loose_with(window_idle_ms());
}

/// Windows a covering window answered instead of a new copy (diagnostics).
pub(crate) static REUSES: AtomicU64 = AtomicU64::new(0);

/// The loose windows by count and bytes (diagnostics): the shared segment's
/// own content; the copies are never freed, so what this reaches is what
/// the segment carries until the process ends.
pub(crate) fn loose_stats() -> (usize, u64) {
    let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let bytes = map.iter().map(|((_, len), _)| *len).sum();
    (map.len(), bytes)
}

fn find_loose_in(
    map: &BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>,
    address: u64,
    end: u64,
    start: u64,
    len: u64,
    now: u64,
) -> Option<Arc<Shadow>> {
    if let Some((shadow, last_used)) = map.get(&(start, len)) {
        last_used.store(now, Ordering::Relaxed);
        return Some(shadow.clone());
    }
    // Any window copied already that holds the range: a range crossing a
    // window's end used to get a second copy of the same bytes.
    if let Some(shadow) = map
        .range(..=(start, u64::MAX))
        .rev()
        .take(64)
        .find(|((s, l), _)| *s <= address && s + l >= end)
        .map(|(_, (shadow, last_used))| {
            last_used.store(now, Ordering::Relaxed);
            shadow.clone()
        })
    {
        REUSES.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "loose memory covered by a wider window"
        );
        return Some(shadow);
    }
    None
}

/// Removes unreferenced, idle inner loose windows strictly contained within
/// `[start, start + len)` so inserting a wider window does not keep duplicate
/// smaller copies alive.
fn reclaim_superseded_loose(
    map: &mut BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>,
    start: u64,
    len: u64,
) -> Vec<Arc<Shadow>> {
    let end = start.saturating_add(len);
    let keys: Vec<(u64, u64)> = map
        .range((start, 0)..(end, 0))
        .filter_map(|(&(ks, kl), (shadow, _))| {
            ((ks, kl) != (start, len)
                && ks >= start
                && ks.saturating_add(kl) <= end
                && shadow.pending_len.load(Ordering::Relaxed) == 0
                && Arc::strong_count(shadow) == 1)
                .then_some((ks, kl))
        })
        .collect();
    keys.into_iter()
        .filter_map(|key| map.remove(&key).map(|(shadow, _)| shadow))
        .collect()
}

fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if let Some(copy) = sparse(address, end) {
        return Some(copy);
    }
    let window = loose_window();
    let start = address & !(window - 1);
    let len = end.next_multiple_of(window) - start;
    let now = loose_now_ms();
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = find_loose_in(&map, address, end, start, len, now) {
            return Some(shadow);
        }
    }
    // Allocate outside `LOOSE` so concurrent lookups never block behind D3D12 resource creation.
    let h = host()?;
    let (staging, data) = h.shared_buffer(len)?;
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x}"));
    let (buffer, card) = match crate::card::CardState::try_new(h, &staging, data as usize, len) {
        Some(card) => {
            let vram = card.vram.clone();
            crate::host::name(&vram, || format!("title memory {start:#x}+{len:#x} VRAM"));
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                "loose memory placed in VRAM (card buffer)"
            );
            (vram, Some(card))
        }
        None => (staging, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, start, len, card));
    let superseded = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = find_loose_in(&map, address, end, start, len, now) {
            drop(map);
            drop(shadow);
            return Some(existing);
        }
        map.insert((start, len), (shadow.clone(), AtomicU64::new(now)));
        reclaim_superseded_loose(&mut map, start, len)
    };
    for old in superseded {
        crate::host::retire(old);
    }
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    Some(shadow)
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .entries
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|(s, _)| (s.gpu, s.start, s.len)),
    );
    for s in sparse_all() {
        all.push((s.gpu, s.start, s.len));
        if let Some(sparse) = &s.sparse {
            let aliases = sparse.aliases.lock().unwrap_or_else(|e| e.into_inner());
            all.extend(aliases.iter().map(|a| (a.gpu, a.start, a.len)));
        }
    }
    all.extend(windows_of_memory().values().map(|s| (s.gpu, s.start, s.len)));
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    /// The copy holding a view's first byte holds it to that copy's end:
    /// a lookup of that whole range finds the same copy, in an inner buffer
    /// inside an outer one, in the outer one, and in loose memory in no
    /// buffer.
    #[test]
    fn the_copy_holding_a_views_first_byte_holds_it_to_its_end() {
        let same = |address: u64, size: u64| {
            let Some(first) = find(address, 1) else {
                return;
            };
            let len = size.min(first.left(address));
            let whole = find(address, len).expect("a copy");
            assert!(Arc::ptr_eq(&first, &whole), "{address:#x}+{size}");
        };
        let memory = vec![0u8; 4 * PAGE];
        let base = memory.as_ptr() as u64;
        let page = PAGE as u64;
        // Resource ids of their own (the addresses are the memory's).
        let (outer, inner) = (base as usize | 1, base as usize | 2);
        register(outer, base, 4 * page);
        register(inner, base + page, page);
        // In the outer buffer; in the inner one; past the inner one's end.
        for (address, size) in [
            (base + 16, 10_000),
            (base + page + 256, 10_000),
            (base + 2 * page - 100, 10_000),
        ] {
            same(address, size);
        }
        unregister(inner, base + page);
        unregister(outer, base);
        drop(memory);
        // Loose memory: copies of the windows it touches.
        let loose = vec![0u8; 2 * PAGE];
        let address = loose.as_ptr() as u64 + 64;
        same(address, 1 << 20);
        same(address, 64);
    }

    /// A loose window wider than a later ask covers it: the narrower ask
    /// reuses the wider copy instead of making another host buffer for
    /// memory a copy already spans (the shared segment's bulk was these).
    #[test]
    fn a_wider_loose_window_covers_a_later_smaller_ask() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // One window-aligned pair of pages inside a reservation that
        // guarantees the addresses, found free again (other tests allocate
        // meanwhile: tried again if taken).
        let window = loose_window();
        let pair = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then the
                // two window-aligned allocations where it was, kept (as the
                // other tests' pools: their copies must not name memory a
                // later test reuses).
                unsafe {
                    let p = VirtualAlloc(
                        std::ptr::null(),
                        3 * window as usize,
                        MEM_RESERVE,
                        PAGE_READWRITE,
                    ) as usize;
                    if p == 0 {
                        return None;
                    }
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let aligned = p.next_multiple_of(window as usize);
                    let at = |q: usize| {
                        VirtualAlloc(
                            q as *const _,
                            window as usize,
                            MEM_RESERVE | MEM_COMMIT,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (one, two) = (at(aligned), at(aligned + window as usize));
                    if one == aligned && two == aligned + window as usize {
                        return Some((one, two));
                    }
                    [one, two].into_iter().filter(|&q| q != 0).for_each(|q| {
                        VirtualFree(q as *mut _, 0, MEM_RELEASE);
                    });
                    None
                }
            })
            .expect("a window-aligned pair of pages");
        let (one, two) = (pair.0 as u64, pair.1 as u64);
        let Some(wide) = find(one, 2 * window) else {
            return; // no host GPU here
        };
        let before = REUSES.load(Ordering::Relaxed);
        let narrow = find(two, window);
        let Some(narrow) = narrow else {
            return; // no host GPU here (the wide one already was)
        };
        assert!(
            Arc::ptr_eq(&wide, &narrow),
            "the narrower ask reuses the covering window"
        );
        assert_eq!(
            REUSES.load(Ordering::Relaxed),
            before + 1,
            "the reuse is counted"
        );
        // An ask the wide window does not reach still gets its own copy.
        let beyond = find(two, 2 * window);
        if let Some(beyond) = beyond {
            assert!(
                !Arc::ptr_eq(&wide, &beyond),
                "an ask past the covering window makes its own"
            );
            assert_eq!(
                REUSES.load(Ordering::Relaxed),
                before + 1,
                "no reuse for an ask past the window"
            );
        }
    }

    /// Overlapping copy-backs within a single submission must update the saved
    /// `before` snapshot after merging so a second overlapping copy-back does
    /// not mistake earlier CPU writes (copied into `host`) for GPU writes.
    #[test]
    fn overlapping_copy_backs_do_not_clobber_newer_cpu_writes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 2 * PAGE;
        let cases = [
            ("partial_then_wider", (0, 0x1000), (0, 0x2000), 0),
            ("partial_then_whole_page", (0x1000, 0x1000), (0, PAGE), 0x1000),
        ];
        for (label, (off1, len1), (off2, len2), probe) in cases {
            // SAFETY: fresh RW allocation of two pages, freed below.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            let write_title = |at: usize, v: u8| {
                // SAFETY: bytes inside our allocated test pages.
                unsafe { ((p + at) as *mut u8).write_volatile(v) };
            };
            let read_title = |at: usize| {
                // SAFETY: bytes inside our allocated test pages.
                unsafe { ((p + at) as *const u8).read_volatile() }
            };
            write_title(probe, 0x11);
            write_title(probe + 1, 0x11);
            register(p, p as u64, len as u64);
            let Some(copy) = find(p as u64, len as u64) else {
                unregister(p, p as u64);
                // SAFETY: freeing our allocation.
                unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
                return;
            };
            copy.update(p, len);
            copy.writing(p + off1, len1);
            copy.writing(p + off2, len2);
            // GPU writes byte `probe`; CPU concurrently writes byte `probe + 1`.
            // SAFETY: `probe` is inside `copy.data` of length `len`.
            unsafe { copy.data.add(probe).write_volatile(0xAA) };
            write_title(probe + 1, 0x22);
            copy.copy_back(p + off1, len1);
            assert_eq!(read_title(probe), 0xAA, "{label}: first GPU writeback");
            assert_eq!(read_title(probe + 1), 0x22, "{label}: first CPU write preserved");

            // Title writes a newer byte to `probe + 1` before the overlapping
            // second copy-back of the same submission runs.
            write_title(probe + 1, 0x33);
            copy.copy_back(p + off2, len2);
            assert_eq!(read_title(probe), 0xAA, "{label}: GPU write stays");
            assert_eq!(
                read_title(probe + 1),
                0x33,
                "{label}: newer CPU write must not be clobbered by stale before snapshot"
            );
            unregister(p, p as u64);
            // SAFETY: freeing our allocation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// Pending copy-back when title unregisters and reuses an address range
    /// must not overwrite the newly allocated title memory.
    #[test]
    fn a_pending_copy_back_does_not_write_into_memory_the_title_took_back() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = PAGE;
        // SAFETY: fresh RW allocation of one page, freed below.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            // SAFETY: freeing our allocation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
            return;
        };
        copy.update(p, len);
        copy.writing(p, 64);
        // SAFETY: inside `copy.data`.
        unsafe { copy.data.add(24).write_volatile(0x99) };
        unregister(p, p as u64);
        // SAFETY: freeing our own allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // SAFETY: re-allocating a fresh page to test reuse guard.
        let q = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(q, 0);
        // SAFETY: filling our fresh page.
        unsafe { std::ptr::write_bytes(q as *mut u8, 0xee, len) };
        if q != p {
            // SAFETY: freeing our page.
            unsafe { VirtualFree(q as *mut _, 0, MEM_RELEASE) };
            // Still verify `copy_back` short-circuits via `gone`.
            assert_eq!(copy.copy_back(p, 64), 0);
            return;
        }
        assert_eq!(copy.copy_back(p, 64), 0);
        // SAFETY: reading from our re-used page.
        let after = unsafe { (q as *const u8).add(24).read_volatile() };
        // SAFETY: freeing our page.
        unsafe { VirtualFree(q as *mut _, 0, MEM_RELEASE) };
        assert_eq!(after, 0xee);
    }

    #[test]
    fn partial_match_leaves_unchecked_bytes_visible() {
        let mut unchanged = UnchangedPages::default();
        let before = vec![0; PAGE];
        let mut host = before.clone();
        host[PAGE - 1] = 1;
        unchanged.begin(PAGE, 2 * PAGE);

        assert!(!unchanged.differs(PAGE, &host[..4], &before[..4]));
        assert!(!unchanged.pages[0]);
        assert!(unchanged.differs(PAGE, &host, &before));
        assert!(!unchanged.pages[0]);
    }

    #[test]
    fn snapshot_edges_are_cacheable_and_survive_later_ranges() {
        let mut unchanged = UnchangedPages::default();
        unchanged.begin(PAGE - 3, PAGE + 4);
        assert!(!unchanged.differs(PAGE - 3, &[1; 3], &[1; 3]));
        assert!(!unchanged.differs(PAGE, &[2; 4], &[2; 4]));
        assert_eq!(unchanged.pages, [true, true]);

        unchanged.begin(PAGE - 3, PAGE + 4);
        assert!(!unchanged.differs(PAGE - 2, &[1; 2], &[1; 2]));
        assert!(!unchanged.differs(PAGE + 1, &[2; 2], &[2; 2]));
        assert_eq!(unchanged.pages, [true, true]);
    }

    #[test]
    fn next_submission_checks_the_same_page_again() {
        let mut unchanged = UnchangedPages::default();
        unchanged.begin(0, 4);
        assert!(!unchanged.differs(0, &[0; 4], &[0; 4]));
        unchanged.clear();
        unchanged.begin(0, 4);
        assert!(unchanged.differs(0, &[0, 0, 0, 1], &[0; 4]));
    }

    // Both versions walk exactly the same declared ranges, in their
    // original order. Only the page comparison differs.
    fn scan(
        host: &[u8],
        before: &[u8],
        ranges: &[Range<usize>],
        mut differs: impl FnMut(usize, &[u8], &[u8]) -> bool,
    ) -> usize {
        let mut changed = 0;
        for range in ranges {
            let mut at = range.start;
            while at < range.end {
                let n = (PAGE - at % PAGE).min(range.end - at);
                changed += usize::from(differs(at, &host[at..at + n], &before[at..at + n]));
                at += n;
            }
        }
        changed
    }

    #[test]
    fn overlapping_ranges_match_uncached_comparisons() {
        let before = vec![0; 4 * PAGE];
        let mut host = before.clone();
        for at in [2, PAGE - 1, PAGE + 5, 3 * PAGE + 7] {
            host[at] = 1;
        }
        let ranges = [
            0..4,
            2..2 * PAGE + 3,
            PAGE - 2..4 * PAGE,
            2 * PAGE..3 * PAGE,
        ];
        let uncached = scan(&host, &before, &ranges, |_, host, before| host != before);
        let mut unchanged = UnchangedPages::default();
        unchanged.begin(0, before.len());
        let cached = scan(&host, &before, &ranges, |at, host, before| {
            unchanged.differs(at, host, before)
        });
        assert_eq!(uncached, 6);
        assert_eq!(cached, uncached);
        assert_eq!(unchanged.pages, [false, false, true, false]);
    }

    #[test]
    fn swept_tiles_wait_for_their_unmap_fence_before_reuse() {
        let mut free = TileFreeList::new();
        free.defer(10, vec![1u32, 2]);
        free.defer(15, vec![3]);

        assert_eq!(free.reclaim(0), 0);
        assert_eq!(free.pop(0), None);
        assert_eq!(free.pop(9), None);

        assert_eq!(free.pop(10), Some(2));
        assert_eq!(free.pop(10), Some(1));
        assert_eq!(free.pop(10), None);
        assert_eq!(free.pop(14), None);

        assert_eq!(free.pop(15), Some(3));
        assert_eq!(free.pop(15), None);
    }

    #[test]
    fn reinserted_tile_is_not_unmapped_by_sweep() {
        let tiles: Mutex<std::collections::HashMap<u32, u64, Mix>> = Mutex::default();
        let kept: Mutex<std::collections::HashSet<u32, Mix>> = Mutex::default();
        {
            let mut map = tiles.lock().unwrap();
            map.insert(1, 10);
            map.insert(2, 10);
            map.insert(3, 10);
        }
        let candidates = [(1, 10), (2, 10), (3, 10)];

        // Between candidate discovery and sweep: tile 1 is reinserted/touched
        // at a newer frame and tile 2 is marked kept.
        tiles.lock().unwrap().insert(1, 700);
        kept.lock().unwrap().insert(2);

        let mut unmapped = Vec::new();
        let old = take_and_unmap(&tiles, &kept, &candidates, |&used| used, |indices| {
            unmapped.extend_from_slice(indices);
        });

        assert_eq!(old, vec![(3, 10)]);
        assert_eq!(unmapped, vec![3]);
        let map = tiles.lock().unwrap();
        assert_eq!(map.get(&1), Some(&700));
        assert_eq!(map.get(&2), Some(&10));
        assert!(!map.contains_key(&3));
    }

    #[test]
    fn concurrent_reinsert_waits_for_sweep_unmap_before_mapping() {
        let tiles: Arc<Mutex<std::collections::HashMap<u32, u64, Mix>>> = Arc::default();
        let kept: Arc<Mutex<std::collections::HashSet<u32, Mix>>> = Arc::default();
        tiles.lock().unwrap().insert(7, 10);

        let events: Arc<Mutex<Vec<(&'static str, u32)>>> = Arc::default();
        let (tx, rx) = std::sync::mpsc::channel();

        let tiles_reinsert = tiles.clone();
        let events_reinsert = events.clone();
        let reinsert = std::thread::spawn(move || {
            rx.recv().unwrap();
            let mut map = tiles_reinsert.lock().unwrap();
            map.insert(7, 700);
            events_reinsert.lock().unwrap().push(("map", 7));
        });

        let old = take_and_unmap(&tiles, &kept, &[(7, 10)], |&used| used, |indices| {
            assert_eq!(indices, &[7]);
            tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            events.lock().unwrap().push(("unmap", 7));
        });

        reinsert.join().unwrap();
        assert_eq!(old, vec![(7, 10)]);
        assert_eq!(*events.lock().unwrap(), vec![("unmap", 7), ("map", 7)]);
        assert_eq!(tiles.lock().unwrap().get(&7), Some(&700));
    }

    // cargo test --release -p boxon-gpu benchmark_overlapping_copy_back -- --ignored --nocapture
    #[test]
    #[ignore = "synthetic CPU release benchmark"]
    fn benchmark_overlapping_copy_back() {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        const SIZE: usize = 128 << 20;
        let before = vec![0xA5; SIZE];
        let mut host = before.clone();
        for page in (0..SIZE / PAGE).step_by(64) {
            host[page * PAGE + PAGE / 2] ^= 0xFF;
        }
        let ranges: Vec<_> = (0..24).map(|i| i * PAGE + i..SIZE - i * 13).collect();
        let mut baseline = [Duration::ZERO; 5];
        let mut cached = [Duration::ZERO; 5];
        let mut unchanged = UnchangedPages::default();
        for (baseline, cached) in baseline.iter_mut().zip(&mut cached) {
            let started = Instant::now();
            let expected = scan(
                black_box(&host),
                black_box(&before),
                black_box(&ranges),
                |_, host, before| host != before,
            );
            *baseline = started.elapsed();

            unchanged.clear();
            let started = Instant::now();
            unchanged.begin(0, before.len());
            let actual = scan(
                black_box(&host),
                black_box(&before),
                black_box(&ranges),
                |at, host, before| unchanged.differs(at, host, before),
            );
            *cached = started.elapsed();
            assert_eq!(actual, expected);
        }
        baseline.sort_unstable();
        cached.sort_unstable();
        println!(
            "median of five runs, 24 overlapping ranges across 128 MiB: {:?} -> {:?} ({:.1}x)",
            baseline[2],
            cached[2],
            baseline[2].as_secs_f64() / cached[2].as_secs_f64(),
        );
    }

    #[test]
    fn in_place_private_write_watch_round_trips_on_gpu() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::*;

        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(device) = host.device.cast::<ID3D12Device13>() else {
            return;
        };

        // Allocate with `MEM_WRITE_WATCH` (same flags as `xmem`) and verify
        // both CPU->GPU reads and GPU->CPU writes work in place via `run_of`.
        // SAFETY: private allocation freed at the end of the test.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u32;
        assert!(!ptr.is_null());
        assert!(run_of(ptr as u64, ptr as u64 + PAGE as u64).is_some());

        // SAFETY: `ptr` points to 64 KiB of committed RW memory.
        unsafe {
            for i in 0..16 {
                ptr.add(i).write_volatile(0xDEAD_BEEF);
            }
        }
        // SAFETY: committed 64 KiB `MEM_PRIVATE` allocation.
        let heap: ID3D12Heap = unsafe { device.OpenExistingHeapFromAddress1(ptr.cast(), PAGE) }
            .expect("OpenExistingHeapFromAddress1 on MEM_PRIVATE | MEM_WRITE_WATCH");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut placed: Option<ID3D12Resource> = None;
        // SAFETY: live heap of `PAGE` bytes and valid buffer description.
        unsafe {
            host.device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut placed,
                )
                .unwrap();
        }
        let placed = placed.unwrap();
        let (readback, rb_ptr) = host.readback_buffer(PAGE as u64).unwrap();
        let (upload, up_ptr) = host.upload_buffer(PAGE as u64).unwrap();
        // SAFETY: valid mapped staging pointers.
        unsafe {
            std::ptr::write_bytes(rb_ptr.cast_mut(), 0, PAGE);
            for i in 0..16 {
                up_ptr.cast::<u32>().add(i).write_volatile(0xCAFE_BABE);
            }
        }
        let list = host.new_list().unwrap();
        // SAFETY: open command list with live buffers.
        unsafe {
            list.list.CopyBufferRegion(&readback, 0, &placed, 0, 64);
            list.list.CopyBufferRegion(&placed, 128, &upload, 0, 64);
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: `host.execute` waited for GPU completion.
        let (gpu_read, cpu_saw) = unsafe {
            (
                rb_ptr.cast::<u32>().read_volatile(),
                ptr.add(32).read_volatile(),
            )
        };
        assert_eq!(gpu_read, 0xDEAD_BEEF, "GPU must read CPU writes in place");
        assert_eq!(cpu_saw, 0xCAFE_BABE, "CPU must read GPU writes in place");

        // SAFETY: freeing private allocation.
        unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) };

        // Also confirm `run_of` rejects `MEM_MAPPED` views under Wine unless opted in.
        // SAFETY: pagefile-backed mapped view freed below.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let map_ptr = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize;
            assert_ne!(map_ptr, 0);
            assert!(run_of(map_ptr as u64, map_ptr as u64 + 4096).is_none());
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: map_ptr as *mut _,
            });
            CloseHandle(section);
        }
    }
}

#[cfg(test)]
mod find_cache_tests {
    use super::*;

    #[test]
    fn cached_find_follows_buffer_generation() {
        if host().is_none() {
            return;
        }
        static DATA: [u8; 0x100] = [0; 0x100];
        let address = DATA.as_ptr() as u64;
        const FIRST: usize = 0x46434331;
        const SECOND: usize = 0x46434332;
        register(FIRST, address, DATA.len() as u64);
        let first = find(address, DATA.len() as u64).unwrap();
        let again = find(address, DATA.len() as u64).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        unregister(FIRST, address);
        register(SECOND, address, DATA.len() as u64);
        let second = find(address, DATA.len() as u64).unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(
            FIND_CACHE.with(|cache| cache.borrow().generation),
            buffer_generation()
        );
        unregister(SECOND, address);
    }

    #[test]
    fn a_pending_registration_invalidates_readers_of_the_old_table() {
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        let table = buffers();
        let initial = BUFFER_GENERATION.load(Ordering::Acquire);
        let ready = std::sync::Barrier::new(2);
        let observed = std::thread::scope(|scope| {
            scope.spawn(|| {
                ready.wait();
                register(resource, start, 8);
            });
            ready.wait();
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
            while BUFFER_GENERATION.load(Ordering::Acquire) == initial
                && std::time::Instant::now() < deadline
            {
                std::thread::yield_now();
            }
            let count = BUFFER_GENERATION.load(Ordering::Acquire);
            assert!(!table.entries.contains_key(&(start, resource)));
            drop(table);
            count
        });
        let committed = BUFFER_GENERATION.load(Ordering::Acquire);
        unregister(resource, start);
        assert_ne!(committed, observed, "the old table still has the current generation");
    }

    #[test]
    fn null_address_does_not_allocate_shadow_copy() {
        assert!(find(0, 1).is_none());
    }

    #[test]
    fn sweep_loose_evicts_idle_unreferenced_windows_only() {
        let Some(h) = host() else {
            return;
        };
        let make = |start: u64| -> Arc<Shadow> {
            let (buf, data) = h.shared_buffer(PAGE as u64).unwrap();
            // SAFETY: live D3D12 resource.
            let gpu = unsafe { buf.GetGPUVirtualAddress() };
            Arc::new(Shadow::new(buf, data, gpu, start, PAGE as u64, None))
        };
        let idle_key = (0x7FFE_0000_0000u64, PAGE as u64);
        let pinned_key = (0x7FFE_0010_0000u64, PAGE as u64);
        let fresh_key = (0x7FFE_0020_0000u64, PAGE as u64);
        let held = make(pinned_key.0);
        {
            let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
            map.insert(idle_key, (make(idle_key.0), AtomicU64::new(0)));
            map.insert(pinned_key, (held.clone(), AtomicU64::new(0)));
            map.insert(
                fresh_key,
                (make(fresh_key.0), AtomicU64::new(loose_now_ms().saturating_add(60_000))),
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        let gen_before = buffer_generation();
        let freed = sweep_loose_with(5);
        assert!(freed >= 1);
        assert_ne!(buffer_generation(), gen_before);
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        assert!(!map.contains_key(&idle_key));
        assert!(map.contains_key(&pinned_key));
        assert!(map.contains_key(&fresh_key));
        map.remove(&pinned_key);
        map.remove(&fresh_key);
    }

    #[test]
    fn wider_loose_window_reclaims_superseded_unused_inner_window() {
        let Some(h) = host() else {
            return;
        };
        let make = |start: u64, len: u64| -> Arc<Shadow> {
            let (buf, data) = h.shared_buffer(len).unwrap();
            // SAFETY: live D3D12 resource.
            let gpu = unsafe { buf.GetGPUVirtualAddress() };
            Arc::new(Shadow::new(buf, data, gpu, start, len, None))
        };
        let base = 0x7FFD_0000_0000u64;
        let inner_unused = (base + PAGE as u64, PAGE as u64);
        let inner_held = (base + 2 * PAGE as u64, PAGE as u64);
        let outer = (base, 8 * PAGE as u64);
        let outside = (base + 8 * PAGE as u64, PAGE as u64);
        let held = make(inner_held.0, inner_held.1);
        let wide = make(outer.0, outer.1);

        let mut map = BTreeMap::new();
        map.insert(inner_unused, (make(inner_unused.0, inner_unused.1), AtomicU64::new(0)));
        map.insert(inner_held, (held.clone(), AtomicU64::new(0)));
        map.insert(outer, (wide.clone(), AtomicU64::new(0)));
        map.insert(outside, (make(outside.0, outside.1), AtomicU64::new(0)));

        let reclaimed = reclaim_superseded_loose(&mut map, outer.0, outer.1);
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].start, inner_unused.0);
        assert!(!map.contains_key(&inner_unused));
        assert!(map.contains_key(&inner_held));
        assert!(map.contains_key(&outer));
        assert!(map.contains_key(&outside));
    }

    #[test]
    fn loose_window_defaults_to_256k_and_partial_page_caches_clean_spans() {
        let win = loose_window();
        assert!(win.is_power_of_two() && win >= (64 << 10));
        assert_eq!(win, 256 << 10);

        let Some(h) = host() else {
            return;
        };
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };
        // SAFETY: isolated pagefile-backed MEM_MAPPED view owned by this test.
        let (section, p) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let p = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize;
            assert_ne!(p, 0);
            (section, p)
        };
        // SAFETY: writable view just mapped.
        unsafe { (p as *mut u32).write(0x1122_3344) };
        let (buf, data) = h.shared_buffer(PAGE as u64).unwrap();
        // SAFETY: live D3D12 resource.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let shadow = Shadow::new(buf, data, gpu, p as u64, PAGE as u64, None);
        // Force WATCHED_GUARDED + partial-page run (first 256 bytes of PAGE).
        shadow.watched.store(WATCHED_GUARDED, Ordering::Relaxed);
        let first = shadow.update_guarded_pages(p, p + 256, false);
        assert_eq!(first, 256);
        assert!(
            shadow
                .clean_spans
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&(p, p + 256))
        );
        // Repeat partial refresh at the same epoch skips copy work cleanly.
        assert_eq!(shadow.update_guarded_pages(p, p + 256, false), 0);
        // Simulating a title write bumps region_epoch so the partial span re-copies.
        crate::watch::open_for_sync_write(p, 4);
        // SAFETY: writable allocation.
        unsafe { (p as *mut u32).write(0x5566_7788) };
        let after_write = shadow.update_guarded_pages(p, p + 256, false);
        assert_eq!(after_write, 256);
        // SAFETY: read host copy bytes written by update_guarded_pages.
        assert_eq!(unsafe { (data as *const u32).read() }, 0x5566_7788);
        crate::watch::title_memory_remapped(p, PAGE);
        // SAFETY: release isolated test mapping and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: p as *mut _ });
            CloseHandle(section);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_merge_gpu_writes_matches_scalar_for_unaligned_and_short_inputs() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x51a7_992b_c3d4_e811u64;
        let next = |s: &mut u64| -> u8 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s & 0xFF) as u8
        };
        for offset in 0..8usize {
            for n in [0usize, 1, 7, 8, 31, 32, 33, 63, 64, 65, 127, 259] {
                for gpu_stride in [0usize, 1, 7, 64] {
                    for cpu_stride in [0usize, 3, 19] {
                        let base = (0..n + offset).map(|_| next(&mut seed)).collect::<Vec<u8>>();
                        let mut title_a = base.clone();
                        let mut old_a = base.clone();
                        let mut host_a = base.clone();
                        let mut gpu_a = base.clone();
                        if gpu_stride != 0 {
                            for (idx, b) in host_a[offset..].iter_mut().enumerate() {
                                if idx % gpu_stride == 0 {
                                    *b ^= 0x5A;
                                    gpu_a[offset + idx] ^= 0x5A;
                                }
                            }
                        }
                        if cpu_stride != 0 {
                            for (idx, b) in title_a[offset..].iter_mut().enumerate() {
                                if idx % cpu_stride == 0 {
                                    *b ^= 0xA5;
                                }
                            }
                        }
                        let mut title_b = title_a.clone();
                        let mut old_b = old_a.clone();
                        let mut host_b = host_a.clone();

                        let span_s = super::merge_gpu_writes_mut_scalar(
                            &mut title_a[offset..],
                            &mut host_a[offset..],
                            &mut old_a[offset..],
                        );
                        // SAFETY: runtime AVX2 verified above.
                        let span_a = unsafe {
                            super::merge_gpu_writes_mut_avx2(
                                &mut title_b[offset..],
                                &mut host_b[offset..],
                                &mut old_b[offset..],
                            )
                        };
                        assert_eq!(span_a, span_s, "mut span mismatch offset={offset} n={n}");
                        assert_eq!(title_b, title_a);
                        assert_eq!(host_b, host_a);
                        assert_eq!(old_b, old_a);

                        let mut c_title_a = base.clone();
                        let mut c_old_a = base.clone();
                        if cpu_stride != 0 {
                            for (idx, b) in c_title_a[offset..].iter_mut().enumerate() {
                                if idx % cpu_stride == 0 {
                                    *b ^= 0x33;
                                }
                            }
                        }
                        let mut c_title_b = c_title_a.clone();
                        let mut c_old_b = c_old_a.clone();

                        let res_s = super::merge_gpu_writes_card_scalar(
                            &mut c_title_a[offset..],
                            &mut c_old_a[offset..],
                            &gpu_a[offset..],
                        );
                        // SAFETY: runtime AVX2 verified above.
                        let res_a = unsafe {
                            super::merge_gpu_writes_card_avx2(
                                &mut c_title_b[offset..],
                                &mut c_old_b[offset..],
                                &gpu_a[offset..],
                            )
                        };
                        assert_eq!(res_a, res_s, "card mismatch offset={offset} n={n}");
                        assert_eq!(c_title_b, c_title_a);
        assert_eq!(
            c_old_b, c_old_a
        );
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_slices_equal_matches_scalar_for_unaligned_and_short_inputs() {
        for offset in 0..7usize {
            for n in [0usize, 1, 7, 16, 31, 32, 33, 127, 128, 129, 255, 513] {
                let a = vec![0x3Cu8; offset + n + 8];
                let mut b = a.clone();
                assert_eq!(
                    super::slices_equal(&a[offset..offset + n], &b[offset..offset + n]),
                    a[offset..offset + n] == b[offset..offset + n]
                );
                if n > 0 {
                    b[offset + n - 1] ^= 0x80;
                    assert!(!super::slices_equal(&a[offset..offset + n], &b[offset..offset + n]));
                    b[offset + n - 1] ^= 0x80;
                    b[offset] ^= 1;
                    assert!(!super::slices_equal(&a[offset..offset + n], &b[offset..offset + n]));
                }
            }
        }
    }

    #[test]
    fn writing_non_adjacent_ranges_keeps_separate_segments_without_gap_copy() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let mut memory = vec![0xAAu8; 3 * PAGE];
        let base = memory.as_mut_ptr() as u64;
        let resource = (base as usize) | 0x3;
        register(resource, base, (3 * PAGE) as u64);
        let s = find(base, 1).expect("shadow");
        s.update(base as usize, 3 * PAGE);
        s.writing(base as usize + 128, 64);
        s.writing(base as usize + 2 * PAGE + 256, 64);
        {
            let before = s.before.lock().unwrap();
            assert_eq!(before.segments.len(), 2, "two disjoint segments without gap");
            assert_eq!(before.segments[0].0, 128);
            assert_eq!(before.segments[0].1.len(), 64);
            assert_eq!(before.segments[1].0, 2 * PAGE + 256);
            assert_eq!(before.segments[1].1.len(), 64);
        }
        // Mutate the covered shadow byte before extending so we verify the
        // existing segment keeps its original snapshot while only the gap is copied.
        // SAFETY: `s.data` maps `s.len` host bytes.
        unsafe { s.data.add(130).write(0x55) };
        s.writing(base as usize + 160, 128);
        {
            let before = s.before.lock().unwrap();
            assert_eq!(before.segments.len(), 3);
            assert_eq!(before.segments[0].1[2], 0xAA, "original segment preserved");
            assert_eq!(before.segments[1].0, 192);
            assert_eq!(before.segments[1].1.len(), 96);
            assert_eq!(before.segments[2].0, 2 * PAGE + 256);
        }
        // Simulate a GPU write in segment 2 as well, then drain all pending ranges.
        // SAFETY: `s.data` maps `s.len` host bytes.
        unsafe { s.data.add(2 * PAGE + 260).write(0x77) };
        let w1 = s.copy_back(base as usize + 128, 64);
        let w2 = s.copy_back(base as usize + 160, 128);
        let w3 = s.copy_back(base as usize + 2 * PAGE + 256, 64);
        assert!(w1 >= 1 && w2 == 0 && w3 >= 1);
        assert_eq!(memory[130], 0x55);
        assert_eq!(memory[2 * PAGE + 260], 0x77);
        assert!(s.before.lock().unwrap().segments.is_empty());
        unregister(resource, base);
    }

    #[test]
    fn copy_stale_with_subpages_copies_only_dirty_4k_runs() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let mut backing = vec![0x33u8; 2 * PAGE];
        let base = backing.as_mut_ptr() as usize;
        let page_addr = (base + PAGE - 1) & !(PAGE - 1);
        let page = page_addr / PAGE;
        let resource = page_addr | 0x5;
        register(resource, page_addr as u64, PAGE as u64);
        let s = find(page_addr as u64, 1).expect("shadow");
        // Seed initial copy at ask 10.
        assert_eq!(s.copy_stale(page_addr, page_addr + PAGE, 10, &[], &[], None), PAGE);
        // Subpages 1 and 4 dirty at ask 20, prev_ask 5 <= taken 10 -> copies 8192 B.
        let bits = (1u16 << 1) | (1u16 << 4);
        let copied = s.copy_stale(
            page_addr,
            page_addr + PAGE,
            20,
            &[(page, 20)],
            &[(page, 20, 5, bits)],
            None,
        );
        assert_eq!(copied, 8192);
        // prev_ask 25 > taken 20 -> falls back to full 64 KiB page copy.
        let fallback = s.copy_stale(
            page_addr,
            page_addr + PAGE,
            30,
            &[(page, 30)],
            &[(page, 30, 25, bits)],
            None,
        );
        assert_eq!(fallback, PAGE);
        unregister(resource, page_addr as u64);
        let _ = backing.len();
    }

    #[test]
    fn zero_sized_uav_readback_safely_clamps_without_panic() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let mut backing = vec![0x44u8; 4096];
        let base = backing.as_mut_ptr() as usize;
        let resource = base | 0x3;
        register(resource, base as u64, backing.len() as u64);
        let s = find(base as u64, 64).expect("shadow");

        // Zero-length or past-end UAV writes/readbacks clamp safely and write 0 bytes.
        assert_eq!(s.left((base + backing.len()) as u64), 0);
        assert_eq!(s.left((base + backing.len() + 512) as u64), 0);
        s.writing(base, 0);
        s.writing(base + backing.len(), 64);
        assert_eq!(s.copy_back(base, 0), 0);
        assert_eq!(s.copy_back(base + backing.len(), 64), 0);
        assert_eq!(s.inside(base + backing.len() + 128, 64), (backing.len(), backing.len()));
        assert!(backing.iter().all(|&b| b == 0x44));

        drop(s);
        unregister(resource, base as u64);
    }
}

#[cfg(test)]
mod buffer_map_tests {
    use super::{BUFFER_GENERATION, BufferMap, SHORT_BUFFER, register, unregister};
    use std::sync::atomic::Ordering;

    #[test]
    fn a_long_buffer_still_covers_the_query_after_many_shorter_buffers() {
        let mut map = BufferMap::new();
        map.register(0, 0, SHORT_BUFFER);
        for start in 1..=300 {
            map.register(1, start, 1);
        }
        assert_eq!(
            map.containing(300, 301).map(|(key, _)| *key),
            Some((300, 1))
        );
        assert_eq!(
            map.containing(300, 302).map(|(key, _)| *key),
            Some((0, 0))
        );
        assert!(map.containing(SHORT_BUFFER, SHORT_BUFFER + 1).is_none());
        map.unregister(0, 0);
        assert!(map.containing(300, 302).is_none());
    }

    #[test]
    fn the_long_buffer_index_tracks_replacement_and_removal() {
        let mut map = BufferMap::new();
        map.register(1, 0, 8 * SHORT_BUFFER);
        map.register(2, SHORT_BUFFER, 4 * SHORT_BUFFER);
        for i in 0..300 {
            map.register(3, 2 * SHORT_BUFFER + i, 1);
        }
        let query = |m: &BufferMap| {
            m.containing(3 * SHORT_BUFFER, 3 * SHORT_BUFFER + 1)
                .map(|(key, _)| *key)
        };
        assert_eq!(query(&map), Some((SHORT_BUFFER, 2)));
        map.register(2, SHORT_BUFFER, 1);
        assert_eq!(query(&map), Some((0, 1)));
        map.unregister(1, 0);
        assert_eq!(query(&map), None);
        map.register(2, SHORT_BUFFER, 4 * SHORT_BUFFER);
        assert_eq!(query(&map), Some((SHORT_BUFFER, 2)));
    }

    #[test]
    fn containing_prefer_made_finds_outer_buffer_past_many_shorter_ones() {
        let mut map = BufferMap::new();
        map.register(0, 0, 4 * SHORT_BUFFER);
        for start in 1..=300 {
            map.register(1, start, 1);
        }
        assert_eq!(map.containing_prefer_made(300, 302), Some((0, 0)));
    }

    #[test]
    fn unregister_only_bumps_generation_when_removing_an_entry() {
        let slot = 0u64;
        let start = (&raw const slot) as u64;
        let resource = start as usize;
        unregister(resource, start);
        let gen0 = BUFFER_GENERATION.load(Ordering::Acquire);
        unregister(resource, start);
        assert_eq!(BUFFER_GENERATION.load(Ordering::Acquire), gen0);

        register(resource, start, 64);
        let gen1 = BUFFER_GENERATION.load(Ordering::Acquire);
        assert_ne!(gen1, gen0);
        unregister(resource, start);
        assert_ne!(BUFFER_GENERATION.load(Ordering::Acquire), gen1);
    }

    #[test]
    fn update_spans_coalesces_write_watch_across_same_page_spans() {
        let Some(_host) = crate::host::host() else { return };
        use crate::watch::PAGE;
        use crate::shadow::{find, register, unregister};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let total = 2 * PAGE;
        // SAFETY: allocates a private write-watched buffer owned exclusively by this test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                total,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        // SAFETY: `base` spans `total` committed bytes.
        unsafe { std::ptr::write_bytes(base as *mut u8, 0x11, total) };
        register(base, base as u64, total as u64);
        let shadow = find(base as u64, total as u64).unwrap();
        let spans = [
            (base, base + 256),
            (base + 4096, base + 4352),
            (base + PAGE, base + PAGE + 256),
            (base + PAGE + 8192, base + PAGE + 8448),
        ];
        // Initial full-page updates mark `watched = 1` and stamp both pages clean.
        assert!(shadow.update(base, PAGE) > 0);
        assert!(shadow.update(base + PAGE, PAGE) > 0);
        assert_eq!(shadow.update_spans(&spans, false), 0, "clean spans must not re-copy");

        // Write only page 1 offset 8192: coalesced update_spans skips clean page 0
        // (copies 0 bytes from page 0) and copies only the two spans in dirty page 1 (512 bytes).
        // SAFETY: inside second 64 KiB page.
        unsafe { ((base + PAGE + 8192) as *mut u8).write(0x7a) };
        let copied = shadow.update_spans(&spans, false);
        assert_eq!(copied, 512);
        assert_eq!(shadow.byte_at(PAGE + 8192), 0x7a);

        drop(shadow);
        unregister(base, base as u64);
        // SAFETY: frees test allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn relay_flights_and_dword_runs_behave() {
        let mut flights = super::Flights::default();
        let a = (0x1000, 0x2000);
        let b = (0x1800, 0x3000);
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        assert_eq!(flights.done(&[a, b]), (vec![b], vec![a]));
        assert_eq!(flights.done(&[a]), (vec![a], vec![]));

        let was = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut now = was;
        now[1] = 99;
        now[10] = 77;
        assert_eq!(super::dword_runs(0x100, &was, &now, 0), vec![(0, 4), (8, 4)]);
        assert_eq!(super::dword_runs(0x100, &was, &now, 4), vec![(0, 12)]);
    }
}

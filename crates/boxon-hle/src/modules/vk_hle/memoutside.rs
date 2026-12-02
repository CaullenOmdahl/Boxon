//! Counters for title memory that may lie outside umem (flatva REPORT.md sections 4/5, memtimeline
//! 2026-11-29): what the GPU could be handed but umem does not back.
//!
//! - `XMemVirtualAlloc` with a title-given base: per call, where the base lies (in a umem block, so
//!   the GPU sees it already; in one of the title's reservations umem does not back, a placeholder
//!   whose pages come by `XMemMapPhysicalPages`; or outside every reservation), whether it commits,
//!   and the placeholder splits that change nothing (`MEM_REPLACE_PLACEHOLDER`).
//! - Commits umem did not take because their attributes say CPU memory (`umem::commit_range` ret 1),
//!   by whether they lie below 4 GiB (the 32-bit range).
//! - `XMemAllocDefault`: bytes through the host heap (never umem; under Wine below 4 GiB, t1-prison
//!   highest end 0x43f10000) and through `XMemVirtualAlloc` (graphics memory types since 6430dcaa7, and
//!   32-bit addresses; committed read-write, so CPU attributes and not umem's either), as the title
//!   reaches it directly (its `XMemAlloc` goes to its own hooks).
//!
//! Always on: a few relaxed atomics per call of rare calls (allocations, not page mappings). The line
//! goes out with umem's 5 s summary (`umem::summary`, its own thread) when a count changed.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Base-given calls: [count, bytes] per class.
static GIVEN: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
const GIVEN_NAMES: [&str; 5] = [
    "in a umem block (GPU-visible)",
    "in a reservation umem does not back (placeholder)",
    "outside every reservation",
    "placeholder splits (no change)",
    "refused",
];
/// Of the base-given calls: [count, bytes] that commit.
static GIVEN_COMMIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Commits umem left as CPU memory: [count, bytes] below 4 GiB, then above.
static CPU_ONLY: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// XMemAllocDefault: [count, bytes, highest end] for the host heap, [count, bytes] through XMemVirtualAlloc.
static DEFAULT_HEAP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DEFAULT_32: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Failed remaps that left pages unmapped: [count, bytes] (`umem::remap_failed`).
static REMAP_FAILED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Physical page allocations: [count, bytes] in umem's pool, then as Wine sections (never umem: the GPU
/// cannot see what is mapped from them).
static PHYSICAL: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
/// The first XMemAllocDefault host heap blocks (start, bytes), and how many of them `line` said.
static BLOCKS: std::sync::Mutex<(Vec<(usize, usize)>, usize)> = std::sync::Mutex::new((Vec::new(), 0));
/// Sum of every count at the last line.
static SEEN: AtomicU64 = AtomicU64::new(0);

fn add(c: &[AtomicU64], bytes: usize) {
    c[0].fetch_add(1, Relaxed);
    c[1].fetch_add(bytes as u64, Relaxed);
}

/// `XMemVirtualAlloc(base, size, kind ...)` with `base` not null, before anything is done.
/// `class`: 0 in a umem block, 1 in a reservation umem does not back, 2 outside, 3 a placeholder split, 4 refused.
pub(crate) fn base_given(class: usize, size: usize, commit: bool) {
    add(&GIVEN[class.min(4)], size);
    if commit {
        add(&GIVEN_COMMIT, size);
    }
}

/// Where a title-given base lies (class for [`base_given`]).
pub(crate) fn class_of(base: usize) -> usize {
    if super::umem::backs(base) {
        0
    } else if super::viewspace::class_at(base) != super::viewspace::UNKNOWN {
        1
    } else {
        2
    }
}

/// A commit umem did not take: CPU attributes.
pub(crate) fn cpu_only(at: usize, len: usize) {
    add(&CPU_ONLY[usize::from(at as u64 >= 1 << 32)], len);
}

/// A remap left `len` bytes without pages.
pub(crate) fn remap_failed(len: usize) {
    add(&REMAP_FAILED, len);
}

/// `XMemAllocatePhysicalPages` made `size` bytes, in umem's pool or not.
pub(crate) fn physical(pool: bool, size: usize) {
    add(&PHYSICAL[usize::from(!pool)], size);
}

/// `XMemAllocDefault` handed out `[at, at + len)`: host heap (`heap`) or through `XMemVirtualAlloc`.
pub(crate) fn alloc_default(heap: bool, at: usize, len: usize) {
    if heap {
        // The first blocks, to match the "memory umem does not back" samples of vkback's notes; said by
        // `line` on umem's summary thread, not here on the title's (rule 31).
        let mut b = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        if b.0.len() < 32 {
            b.0.push((at, len));
        }
        drop(b);
        add(&DEFAULT_HEAP, len);
        DEFAULT_HEAP[2].fetch_max((at + len) as u64, Relaxed);
    } else {
        add(&DEFAULT_32, len);
    }
}

fn mb(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// The line for umem's summary, None when nothing changed since the last one.
pub(crate) fn line() -> Option<String> {
    let all: u64 = GIVEN.iter().map(|c| c[0].load(Relaxed)).sum::<u64>()
        + CPU_ONLY.iter().map(|c| c[0].load(Relaxed)).sum::<u64>()
        + DEFAULT_HEAP[0].load(Relaxed)
        + DEFAULT_32[0].load(Relaxed)
        + REMAP_FAILED[0].load(Relaxed)
        + PHYSICAL.iter().map(|c| c[0].load(Relaxed)).sum::<u64>();
    if all == SEEN.swap(all, Relaxed) {
        return None;
    }
    let blocks = {
        let mut b = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        let new: Vec<String> = b.0[b.1..].iter().map(|&(a, n)| format!("{a:#x}+{n:#x}")).collect();
        b.1 = b.0.len();
        new
    };
    let given: Vec<String> = GIVEN
        .iter()
        .zip(GIVEN_NAMES)
        .filter(|(c, _)| c[0].load(Relaxed) != 0)
        .map(|(c, n)| format!("{n} {} ({:.1} MB)", c[0].load(Relaxed), mb(c[1].load(Relaxed))))
        .collect();
    Some(format!(
        "title memory outside umem (cumulative): XMemVirtualAlloc with a base: [{}], committing {} ({:.1} MB) | CPU-attribute commits umem left: below 4 GiB {} ({:.1} MB), above {} ({:.1} MB) | XMemAllocDefault host heap {} ({:.1} MB, highest end {:#x}), through XMemVirtualAlloc {} ({:.1} MB) | physical pages in umem's pool {} ({:.1} MB), as Wine sections {} ({:.1} MB) | failed remaps leaving holes {} ({:.1} MB){}",
        given.join(", "),
        GIVEN_COMMIT[0].load(Relaxed),
        mb(GIVEN_COMMIT[1].load(Relaxed)),
        CPU_ONLY[0][0].load(Relaxed),
        mb(CPU_ONLY[0][1].load(Relaxed)),
        CPU_ONLY[1][0].load(Relaxed),
        mb(CPU_ONLY[1][1].load(Relaxed)),
        DEFAULT_HEAP[0].load(Relaxed),
        mb(DEFAULT_HEAP[1].load(Relaxed)),
        DEFAULT_HEAP[2].load(Relaxed),
        DEFAULT_32[0].load(Relaxed),
        mb(DEFAULT_32[1].load(Relaxed)),
        PHYSICAL[0][0].load(Relaxed),
        mb(PHYSICAL[0][1].load(Relaxed)),
        PHYSICAL[1][0].load(Relaxed),
        mb(PHYSICAL[1][1].load(Relaxed)),
        REMAP_FAILED[0].load(Relaxed),
        mb(REMAP_FAILED[1].load(Relaxed)),
        if blocks.is_empty() { String::new() } else { format!(" | new host heap blocks (not umem's: GPU work on them is staged or landed by the CPU): {}", blocks.join(" ")) },
    ))
}

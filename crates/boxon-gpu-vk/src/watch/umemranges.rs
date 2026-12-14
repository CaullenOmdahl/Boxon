//! umem's ranges of title memory as the guards see them: CPU-mapped ones (`title_umem_mapped`, watched like
//! views) and GPU-only views (C2: boxon-hle xmem `show_pool` gives a pool view in one of the
//! title's GPU-only view spaces, console protection 0x800, the GPU's binding alone, with nothing mapped for
//! the CPU; the guards keep their blocks as read-only without a VirtualProtect, [`gpu_only_blocks`]).
use std::sync::Mutex;

use super::BLOCK;

/// Ranges of title memory with a GPU-only view (boxon-hle xmem `show_pool` in a GPU-only view space,
/// console protection 0x800): bound on the GPU, nothing mapped for the CPU, start -> end. No CPU write can
/// reach them (the title's faults on the console as here; our own writers go through the pool window), so
/// the guards count their blocks as read-only without a VirtualProtect, which a placeholder refuses
/// ([`gpu_only_blocks`]).
static GPU_ONLY: Mutex<std::collections::BTreeMap<usize, usize>> = Mutex::new(std::collections::BTreeMap::new());
static GPU_ONLY_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// boxon-hle made (`on`) or took away a GPU-only view of `[at, at + len)` (see [`GPU_ONLY`]).
pub fn title_gpu_only_mapped(at: usize, len: usize, on: bool) {
    title_gpu_only_mapped_batch(&[(at, len)], on);
}

/// Batched [`title_gpu_only_mapped`]: registers (`on`) or removes every `(at, len)` under one
/// `GPU_ONLY` lock (`#231`).
pub fn title_gpu_only_mapped_batch(ranges: &[(usize, usize)], on: bool) {
    if ranges.is_empty() {
        return;
    }
    let mut m = GPU_ONLY.lock().unwrap_or_else(|e| e.into_inner());
    GPU_ONLY_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
    for &(at, len) in ranges {
        if on {
            m.insert(at, at + len);
        } else {
            m.remove(&at);
        }
    }
}

/// Whether every byte of blocks `[from, to)` is in a GPU-only view: guarded as they are, with no
/// protection change (nothing CPU-mapped there to change; the title's own aliases of their pages are
/// guarded through `cover` as before).
pub(crate) fn gpu_only_blocks(from: usize, to: usize) -> bool {
    if !GPU_ONLY_ANY.load(std::sync::atomic::Ordering::Relaxed) || from >= to {
        return false;
    }
    let m = GPU_ONLY.lock().unwrap_or_else(|e| e.into_inner());
    let (mut at, end) = (from * BLOCK, to * BLOCK);
    while at < end {
        match m.range(..=at).next_back() {
            Some((_, &e)) if e > at => at = e,
            _ => return false,
        }
    }
    true
}


/// Ranges of title memory that umem (`BOXON_UMEM`) backs with dma-buf mappings: start -> end.
static UMEM: Mutex<std::collections::BTreeMap<usize, usize>> = Mutex::new(std::collections::BTreeMap::new());
static UMEM_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// umem mapped (`on`) or unmapped `[at, at + len)`: the kernel's write watch does not see
/// writes there, so such memory is watched by the guards like a view.
pub fn title_umem_mapped(at: usize, len: usize, on: bool) {
    title_umem_mapped_batch(&[(at, len)], on);
}

/// Batched [`title_umem_mapped`]: registers (`on`) or removes every `(at, len)` under one
/// `UMEM` lock (`#231`).
pub fn title_umem_mapped_batch(ranges: &[(usize, usize)], on: bool) {
    if ranges.is_empty() {
        return;
    }
    let mut m = UMEM.lock().unwrap_or_else(|e| e.into_inner());
    UMEM_ANY.store(true, std::sync::atomic::Ordering::Relaxed);
    for &(at, len) in ranges {
        if on {
            m.insert(at, at + len);
        } else {
            m.remove(&at);
        }
    }
    // (The caller tells the change itself: `title_memory_remapped` after a mapping,
    // `title_memory_unmapping` before an unmapping.)
}

pub(super) fn umem_has(at: usize) -> bool {
    if !UMEM_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let m = UMEM.lock().unwrap_or_else(|e| e.into_inner());
    !m.is_empty() && m.range(..=at).next_back().is_some_and(|(_, &end)| at < end)
}

pub(super) fn umem_overlaps(start: usize, end: usize) -> bool {
    if !UMEM_ANY.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let m = UMEM.lock().unwrap_or_else(|e| e.into_inner());
    !m.is_empty() && m.range(..end).next_back().is_some_and(|(_, &e)| e > start)
}

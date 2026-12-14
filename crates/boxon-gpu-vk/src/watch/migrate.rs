//! Non-blocking VRAM migration/compaction freeze guards (`#194`, `#231`, split from
//! `watch/guards.rs` under `AGENTS.md` policy cap).
//!
//! `MigrationFreeze` suspends `PAGE_READONLY` guards across an in-flight `umem::migrate_ranges`
//! GPU fence wait without acquiring `MAPPING.write()`, gating only guest write faults and
//! overlapping unmap/remap calls on the migrating blocks themselves.

use super::*;

/// How often a VRAM demotion/compaction batch began or ended (`migrate_begin` / `Drop` of
/// [`MigrationFreeze`]): odd while a migration batch is frozen/in-flight (`#231`).
static MIGRATING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For [`again_after_migration`]: odd while a migration batch is in flight.
pub(super) fn migrating() -> u64 {
    MIGRATING.load(std::sync::atomic::Ordering::SeqCst)
}

/// Whether `block` is currently frozen mid-DMA by an in-flight [`MigrationFreeze`].
/// Fast-path is a single atomic load when no migration is active.
pub(crate) fn is_migrating_block(block: usize) -> bool {
    if migrating().is_multiple_of(2) {
        return false;
    }
    guards().migrating.iter().any(|&(first, last)| (first..last).contains(&block))
}

/// [`migrating`], when no migration batch is in flight (or one has been for a second).
fn migration_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = migrating();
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

/// Like `guards::again_after_change`, waiting for an in-flight [`MigrationFreeze`] to complete.
pub(super) fn again_after_migration(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = migration_done();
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

/// Waits for an in-flight [`MigrationFreeze`] only when `[at, at + len)` actually overlaps one of
/// its frozen block ranges (`#231`). Unrelated ranges return immediately without blocking.
pub(super) fn wait_migrating_if_overlaps(at: usize, len: usize) {
    if len == 0 || migrating().is_multiple_of(2) {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    for _ in 0..4 {
        if migrating().is_multiple_of(2) {
            return;
        }
        let overlaps = guards().migrating_overlaps(first, last);
        if !overlaps {
            return;
        }
        let _ = migration_done();
    }
}

/// RAII guard holding suspended read-only watch guards for an in-flight VRAM demotion/compaction
/// batch without acquiring `MAPPING` (`#194`, `#231`).
///
/// // INVARIANT (#231): `MigrationFreeze` must NOT acquire `MAPPING.write()` across `migwait`
/// // (the 29–121 ms GPU fence wait in `umem::migrate_complete`), because holding `MAPPING.write()`
/// // stalls all unrelated `XMemMapPhysicalPages` and `vkback-remaps` calls (and cascades into
/// // `xmem::PHYSICAL`). Instead, `MIGRATING` + `Guards::migrating` gates only guest write faults
/// // (`came_back` / `live_open`), guard refreshes (`left_alone` / `live_protect`), and overlapping
/// // unmap/remap calls on the migrating blocks themselves.
pub struct MigrationFreeze {
    saved_blocks: Vec<usize>,
    active: bool,
}

impl MigrationFreeze {
    /// Suspended 64 KiB block indices that will have `PAGE_READONLY` restored on drop.
    #[cfg(test)]
    pub(crate) fn saved_blocks(&self) -> &[usize] {
        &self.saved_blocks
    }
}

/// Suspends active read-only guards over `ranges` (`(at, len)` pairs) for an in-flight VRAM
/// demotion/compaction batch without acquiring `MAPPING` (`#194`, `#231`). Any concurrent guest
/// write to a frozen block faults past `PROTECTED` into `came_back`, waiting on
/// [`migration_done`] until [`MigrationFreeze`] drops after `umem::migrate_complete`.
pub fn migrate_begin(ranges: &[(usize, usize)]) -> MigrationFreeze {
    install();
    let mut saved_blocks = Vec::new();
    let mut g = guards();
    let mut any = false;
    for &(at, len) in ranges {
        if len == 0 {
            continue;
        }
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        g.land(first, last);
        match g.migrating.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.migrating.push((first, last)),
        }
        let blocks: Vec<usize> = g.protected.range(first..last).collect();
        for &block in &blocks {
            g.protected.remove(block);
            PROTECTED.clear(block);
        }
        saved_blocks.extend(blocks);
        any = true;
    }
    if any {
        MIGRATING.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    MigrationFreeze { saved_blocks, active: any }
}

impl Drop for MigrationFreeze {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
        let mut g = guards();
        for &block in &self.saved_blocks {
            PROTECTED.set(block);
            if gpu_only_blocks(block, block + 1) {
                g.protected.insert(block);
                continue;
            }
            let mut old = 0;
            // SAFETY: title view memory frozen during migration; restoring its read-only guard.
            let ok = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
            if ok {
                g.protected.insert(block);
            } else {
                PROTECTED.clear(block);
                g.clean.remove(block);
                CLEAN.clear(block);
                PUBLISHED.clear(block);
                // SAFETY: restores read/write on a block this module protected.
                unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
            }
        }
        g.migrating.clear();
        MIGRATING.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

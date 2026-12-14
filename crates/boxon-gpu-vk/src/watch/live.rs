//! vkback live guards (split from watch.rs, AGENTS.md rule 4): the texture ranges vkback names are
//! guarded, writes to them are noted, and each batch takes the notes and guards the blocks again.

use super::*;

// ---- vkback live: title writes pushed to the renderer -------------------------------------------
//
// The D3D12 path asks, per submission, which pages of each texture it samples were written
// (`writes`). vkback (`BOXON_VKBACK`) renders in the unix library and cannot ask; instead it
// names the texture ranges to guard (`OP_LIVE_GUARDS`, [`live_guard`]) and the writes come to it:
// every guard fault, kernel write ([`writing`]), remapping ([`title_memory_remapped`]) and write
// of ours through another view ([`title_memory_written`]) is noted, and at each batch handed to
// the unix side ([`live_take_written`]) the notes go along and the blocks are guarded again.
// Blocks the D3D12 path guards stay its own: a block guarded again here is left out of its clean
// set, so its own asking still sees the write.

struct LiveGuards {
    /// Blocks vkback wants guarded, with the number of its ranges in each.
    blocks: BTreeMap<usize, u32>,
    /// Written blocks not guarded again yet (a remapping was under way).
    rearm: BTreeSet<usize>,
    /// Blocks of other views made read-only for a vkback block ([`live_cover`]), with that block.
    /// A write through one opens only it ([`open`]), and
    /// is noted at its own address, which is no block of vkback's: this says which block to guard
    /// again (and so cover again) and tell as written. Stale entries (the block no longer
    /// vkback's) are skipped.
    covers: BTreeMap<usize, usize>,
    /// How many `covers` entries the last pruning kept: the next one waits until there are twice
    /// as many ([`live_guard`]).
    covers_kept: usize,
}

static LIVE: Mutex<LiveGuards> = Mutex::new(LiveGuards {
    blocks: BTreeMap::new(),
    rearm: BTreeSet::new(),
    covers: BTreeMap::new(),
    covers_kept: 0,
});

/// Written since the last batch: (start, end). A lock of its own, held only to add or take, never
/// with another taken under it: noting a write (DirectStorage's workers, the fault handler) does not
/// wait for [`LIVE`], which the renderer holds while it guards blocks again (a `VirtualProtect` per
/// run of blocks, [`live_take_written`]). A note that comes while it does goes with the next batch,
/// as one that waited for [`LIVE`] did. (DirectStorage's workers waited 0.3-0.45 ms a request for
/// [`LIVE`] during streaming, dstor m3; the A/B switch `BOXON_LIVE_NOTE_SPLIT` was removed in the
/// merge, rule 28: live wait 132 -> 0 us a request, kept under rule 26, dstorage.md.)
static LIVE_WRITTEN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn live_written() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    LIVE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner())
}

static LIVE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn live() -> std::sync::MutexGuard<'static, LiveGuards> {
    if let Ok(l) = LIVE.try_lock() {
        return l;
    }
    lock_waited(1, || LIVE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// A write fault opened a guarded block (counted for the stats line, diagnostics builds); takes the
/// handler's `drop` of its guards so the count costs no line in watch.rs (over its size limit).
pub(super) fn fault_opened(_dropped: ()) {
    #[cfg(feature = "vklive")]
    crate::vklive::LIVE_WAITS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Notes `[at, at + len)` written, for vkback.
pub(super) fn live_note(at: usize, len: usize) {
    if len == 0 || !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    live_written().push((at, at.saturating_add(len)));
}

/// Notes every non-empty `[at, at + len)` range written, for vkback, under one `LIVE_WRITTEN` lock.
pub(super) fn live_note_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() || !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut out = live_written();
    out.reserve(ranges.len());
    for &(at, len) in ranges {
        if len != 0 {
            out.push((at, at.saturating_add(len)));
        }
    }
}

/// A write fault at `at` in a block vkback has guarded that the guards no longer hold as
/// read-only (a remapping cleared their note after we protected it): write access back, noted.
pub(super) fn live_reopen(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    // INVARIANT (#194, #231): While `title_memory_remapping` is active (`changes()` is odd), or
    // `at`'s block is frozen mid-DMA by `MigrationFreeze` (`is_migrating_block`), do not reopen
    // `live`-guarded pages; fall through to `came_back` so guest writers wait until the remap or
    // migration completes and restores `PAGE_READONLY`.
    if super::guards::changes() & 1 == 1 || super::guards::is_migrating_block(at / BLOCK) {
        return false;
    }
    let block = at / BLOCK;
    let l = live();
    if !l.blocks.contains_key(&block) {
        return false;
    }
    let mut old = 0;
    // SAFETY: a block of title memory we may have made read-only.
    let ok = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    if ok {
        live_written().push((block * BLOCK, (block + 1) * BLOCK));
    }
    ok
}

/// Diagnostics, since the start: blocks vkback guards whose pages other views show (covered as
/// [`cover`] does), and of those, the times one could not be covered (then told as written).
pub(crate) static LIVE_ALIASES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Makes the blocks read-only that are not already, and notes them guarded (not clean: the D3D12
/// path's own asking still copies them once). Leaves out blocks that fail (not mapped now) and
/// blocks the kernel writes or a remapping changes now (`Guards::kernel`, `Guards::changing`:
/// [`guard`] leaves those as they are too). Called with the guards held; [`PROTECTED`] is set
/// ahead of the protection, as [`guard`] does, so a fault in between waits for the lock.
///
/// Every other view of a guarded block's pages is made read-only too, as [`protect`] does with
/// [`cover`]: the title writes a texture's pages through another view of them (the Bink intro's
/// planes: guarded, read-only and never faulting while the video played, b3/b5), and [`open`]
/// then opens and notes every view, the texture's own among them. Returns the guarded blocks
/// whose other views could not all be made read-only: a write through those would not be seen,
/// so the caller tells them as written until they can be ([`cover`]: "not clean").
fn live_protect(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: impl Iterator<Item = usize>) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let busy = |b: usize| g.kernel.iter().chain(&g.changing).chain(&g.migrating).any(|&(from, to)| from <= b && b < to);
    let asked: Vec<usize> = blocks.collect();
    let todo: Vec<usize> = asked.iter().copied().filter(|&b| !g.protected.contains(b) && !busy(b)).collect();
    let set = |from: usize, to: usize| {
        if super::gpu_only_blocks(from, to) {
            return true;
        }
        let mut old = 0;
        // SAFETY: title memory; only its protection changes.
        unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 }
    };
    let mut i = 0;
    while i < todo.len() {
        let mut k = i + 1;
        while k < todo.len() && todo[k] == todo[k - 1] + 1 {
            k += 1;
        }
        for &b in &todo[i..k] {
            PROTECTED.set(b);
        }
        if set(todo[i], todo[k - 1] + 1) {
            for &b in &todo[i..k] {
                g.protected.insert(b);
            }
        } else {
            for &b in &todo[i..k] {
                if set(b, b + 1) {
                    g.protected.insert(b);
                } else {
                    PROTECTED.clear(b);
                }
            }
        }
        i = k;
    }
    live_cover(g, covers, &asked)
}

/// [`cover`] for vkback's blocks (in order): the other views of those of them that are guarded
/// now are made read-only ([`protect_alias`]) and noted in `covers`. Returns the blocks not all of
/// whose views could be.
fn live_cover(g: &mut Guards, covers: &mut BTreeMap<usize, usize>, blocks: &[usize]) -> Vec<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut uncovered = vec![];
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        for (page, others) in elsewhere(blocks[i] * BLOCK, (blocks[k - 1] + 1 - blocks[i]) * BLOCK) {
            let block = page / BLOCK;
            if !g.protected.contains(block) {
                continue;
            }
            LIVE_ALIASES[0].fetch_add(1, Relaxed);
            g.aliased.insert(block);
            // Every view, not up to the first that fails.
            let covered = others.into_iter().fold(true, |all, other| {
                covers.insert(other / BLOCK, block);
                protect_alias(g, other / BLOCK) & all
            });
            if !covered {
                uncovered.push(block);
            }
        }
        i = k;
    }
    if !uncovered.is_empty() {
        let n = LIVE_ALIASES[1].fetch_add(uncovered.len() as u64, Relaxed);
        static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TOLD.swap(true, Relaxed) {
            tracing::info!(
                block = format_args!("{:#x}", uncovered[0] * BLOCK),
                so_far = n + uncovered.len() as u64,
                "vkback guards: another view of a guarded texture page could not be made read-only; \
                 told as written at each batch until it can (counted in LIVE_ALIASES)"
            );
        }
    }
    uncovered
}

/// Maximum blocks protected per `GUARDS` + `MAPPING.read()` critical section (`#231`).
///
/// INVARIANT (#231): `live_guard` and `live_take_written` MUST NOT hold `MAPPING.read()` or
/// `GUARDS` across `covers.retain()` or unbounded `live_protect()` runs, and MUST yield any
/// remaining blocks to `LiveGuards::rearm` between chunks whenever a remapping is active or
/// waiting (`remapping_waiting()` / `title_memory_reading_now().is_none()`). Otherwise
/// `vkback-remaps` (`xmem::map_aliases`) stalls on `MAPPING.write()` for >100 ms while holding
/// `PHYSICAL`, cascading into title mapping stalls and DirectStorage `GuardWait` spikes.
const PROTECT_CHUNK: usize = 64;

/// Guards `blocks` in bounded [`PROTECT_CHUNK`] slices, releasing `GUARDS` and `MAPPING.read()`
/// between slices so waiting remappers (`title_memory_remapping`) and DirectStorage `GUARDS`
/// callers proceed promptly. Any blocks remaining when a remapping is active or waiting are
/// deferred to `LiveGuards::rearm` for the next batch.
fn live_protect_chunked(blocks: &[usize]) -> usize {
    if blocks.is_empty() {
        return 0;
    }
    let mut done = 0;
    while done < blocks.len() {
        if super::guards::remapping_waiting() {
            live().rearm.extend(blocks[done..].iter().copied());
            break;
        }
        let mut g = guards();
        let mut l = live();
        let Some(_reading) = title_memory_reading_now() else {
            l.rearm.extend(blocks[done..].iter().copied());
            break;
        };
        let end = (done + PROTECT_CHUNK).min(blocks.len());
        let LiveGuards { blocks: live_blocks, covers, .. } = &mut *l;
        let uncovered = live_protect(
            &mut g,
            covers,
            blocks[done..end].iter().copied().filter(|b| live_blocks.contains_key(b)),
        );
        if !uncovered.is_empty() {
            live_written().extend(uncovered.into_iter().map(|b| (b * BLOCK, (b + 1) * BLOCK)));
        }
        done = end;
    }
    done
}

/// vkback's guard requests: (start, length) ranges to guard, or to stop guarding with
/// `length | 1 << 63`.
///
/// shortcut: a write between vkback's first fill (when the GPU runs it) and the guard going up
/// here is not seen until the next write. Counting each new range as written closed that, but
/// filled every texture twice: the title places thousands of textures anew a second during the
/// intro (tex-r3: 7.6 s of refills per 5 s).
pub(crate) fn live_guard(ranges: &[(u64, u64)]) {
    const UNGUARD: u64 = 1 << 63;
    if ranges.is_empty() {
        return;
    }
    LIVE_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    install();
    let mut fresh = vec![];
    {
        let mut l = live();
        for &(a, n) in ranges {
            let unguard = n & UNGUARD != 0;
            let (a, n) = (a as usize, (n & !UNGUARD) as usize);
            for b in a / BLOCK..a.saturating_add(n).div_ceil(BLOCK) {
                if unguard {
                    if let Some(c) = l.blocks.get_mut(&b) {
                        *c -= 1;
                        if *c == 0 {
                            l.blocks.remove(&b);
                        }
                    }
                } else {
                    *l.blocks.entry(b).or_default() += 1;
                    fresh.push(b);
                }
            }
        }
        // Entries of blocks vkback let go: dropped now and then, not per unguard (no reverse index).
        // Stale ones are skipped where they are read, so how often this runs changes no outcome; once
        // the map has grown to twice what the last pruning kept, the cost stays a constant per entry.
        // (The old rule pruned whenever the map held more than 65,536 entries: with more live entries than
        // that, a `retain` over the whole map at every batch, 10-14 % of the title's submitting thread in the
        // streaming, twait t2. The A/B switch `BOXON_LIVE_PRUNE_GROW` was removed in the merge, rule 28:
        // prunings 7.5-7.9 s -> 0 per 45 s of stream-in, title-waits.md.)
        let floor = (2 * l.covers_kept).max(1 << 16);
        if l.covers.len() > floor {
            let began = std::time::Instant::now();
            let LiveGuards { covers, blocks, covers_kept, .. } = &mut *l;
            covers.retain(|_, b| blocks.contains_key(b));
            *covers_kept = covers.len();
            #[cfg(feature = "vklive")]
            {
                let w = &crate::vklive::LIVE_WAITS;
                w[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                w[5].fetch_add(began.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            let _ = began;
        }
    }
    fresh.sort_unstable();
    fresh.dedup();
    live_protect_chunked(&fresh);
}

/// What was written since the last batch (merged ranges), with vkback's blocks among it guarded
/// again first: a write after this faults anew and goes with a later batch.
pub(crate) fn live_take_written() -> Vec<(usize, usize)> {
    if !LIVE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return vec![];
    }
    let (merged, want_vec) = {
        let mut l = live();
        let mut w = std::mem::take(&mut *live_written());
        let remapping_busy =
            super::guards::remapping_waiting() || title_memory_reading_now().is_none();
        if w.is_empty() && (l.rearm.is_empty() || remapping_busy) {
            return vec![];
        }
        // INVARIANT (#231): Any block deferred in `LiveGuards::rearm` stayed writable
        // (`PAGE_READWRITE`) after the previous batch returned, so CPU writes during that gap
        // could not fault. Wait until remapping is idle to drain `l.rearm`, and report every
        // still-guarded `rearm` block as written alongside re-protecting it so `vkback` refills
        // after `PAGE_READONLY` is restored and never misses a CPU update (`texcheck_differ`,
        // `not dirty`).
        let mut want: BTreeSet<usize> = if remapping_busy {
            BTreeSet::new()
        } else {
            std::mem::take(&mut l.rearm)
        };
        for &b in &want {
            if l.blocks.contains_key(&b) {
                w.push((b * BLOCK, (b + 1) * BLOCK));
            }
        }
        w.sort_unstable();
        let mut merged: Vec<(usize, usize)> = vec![];
        for (s, e) in w {
            match merged.last_mut() {
                Some(m) if s <= m.1 => m.1 = m.1.max(e),
                _ => merged.push((s, e)),
            }
        }
        let mut through_other_views = vec![];
        for &(s, e) in &merged {
            want.extend(l.blocks.range(s / BLOCK..e.div_ceil(BLOCK)).map(|(&b, _)| b));
            // Written through another view of a vkback block's pages (the Bink planes: the title writes
            // them at title-0x600000000, b8): that block's bytes changed, and the view that was
            // written is open now; guarding the block again covers it again, as the D3D12 path's next
            // refresh of the texture does (`protect` -> `cover`).
            for (_, &b) in l.covers.range(s / BLOCK..e.div_ceil(BLOCK)) {
                if l.blocks.contains_key(&b) && want.insert(b) {
                    through_other_views.push((b * BLOCK, (b + 1) * BLOCK));
                }
            }
        }
        merged.extend(through_other_views);
        (merged, want.into_iter().collect::<Vec<usize>>())
    };
    let protected = live_protect_chunked(&want_vec);
    #[cfg(feature = "vklive")]
    if protected > 0 {
        crate::vklive::LIVE_WAITS[7].fetch_add(protected as u64, std::sync::atomic::Ordering::Relaxed);
    }
    let _ = protected;
    merged
}


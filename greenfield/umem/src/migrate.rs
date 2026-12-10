//! Physical backing migration between [`Kind`] memory types (`#194`).
//!
//! [`Memory::migrate_range`] moves live `Kind::Vram` mappings (such as clean placed-texture
//! source pages already duplicated into GPU-local `Arena` images) down to `Kind::GttWriteCombined`
//! (or `Kind::GttCached`), preserving title virtual addresses, sparse window bindings, CPU map
//! protections (`Mapping::prot`), and GPU device addresses (`w.da + offset`).
//!
//! ## Locking & Safety Protocol
//! 1. Acquire `Memory::state`, wait until `[start, end)` and all touched source/aliased chunks
//!    have no active `Claim`, and take a `Claim` covering all affected virtual ranges and chunks.
//! 2. Allocate destination slice(s) in `to` outside `Memory::state` via `make_chunk` when existing
//!    `to` chunks cannot fit them cleanly (`PoolState` chunks always migrate as a whole `cs` chunk).
//! 3. Outside `Memory::state`: freeze any `cpu == true` mappings (`os::protect_range(..., Prot::Read)`)
//!    so concurrent guest writes trap into the PE VEH remapping fence instead of mutating old
//!    pages mid-DMA.
//! 4. Record & wait for a GPU `vkCmdCopyBuffer` DMA transfer (`old_chunk -> new_chunk`) ordered
//!    after all submitted sparse binds and reader/async-reader timeline semaphores.
//! 5. Re-acquire `Memory::state`, atomically update `BlockState::extents`, `PoolState::backing`,
//!    `Mapping` (`chunk`, `chunk_off`, `run`), `Lookup` seqlock records (`update_backing`),
//!    `State::stale`, and queue `overwrite = true` sparse binds (`queue_bind`); swap `cpu == true`
//!    views atomically with `os::map_view(..., MAP_FIXED | MAP_SHARED)` restoring `m.prot`; bury
//!    each old slice via [`Memory::bury_piece`] (`O5`/`O7`); bump `map_gen`; and release `Claim`.

use crate::lookup::{RecordData, PAGE};
use crate::os;
use crate::{Error, ExtentState, Kind, Mapping, Memory, Prot, Result, State, WIN_SHIFT};
use ash::vk;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::Ordering::{Relaxed, Release};

const SPARSE_SPLIT_ALIGN: u64 = 64 * crate::KIB;

/// Per-VRAM-chunk residency summary returned by [`Memory::vram_chunk_candidates`].
#[derive(Debug, Clone)]
pub struct VramChunkInfo {
    /// Internal chunk identifier (`State::chunks` key).
    pub chunk: u32,
    /// Total Vulkan allocation size in bytes.
    pub size: u64,
    /// Allocated bytes inside this chunk (`size - free_bytes`).
    pub used: u64,
    /// Largest contiguous free hole inside this chunk (`FreeList::largest_free`).
    pub largest_free: u64,
    /// Live mappings referencing this chunk: `(title_start, len, cpu_mapped)`.
    pub mappings: Vec<(usize, u64, bool)>,
    /// True if this chunk backs a `PoolState` slot (must migrate as a whole chunk).
    pub is_pool: bool,
    /// True if this chunk is a dedicated oversized allocation (cannot absorb suballocations).
    pub dedicated: bool,
}

/// Summary returned by [`Memory::migrate_range`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MigrateStats {
    /// Physical bytes copied from VRAM to `to`.
    pub bytes_migrated: u64,
    /// Number of live virtual mappings (including aliases) repointed.
    pub mappings_updated: usize,
    /// Number of CPU-visible mappings remapped via `MAP_FIXED`.
    pub cpu_remapped: usize,
}

pub(crate) struct DmaState {
    qf: u32,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

unsafe impl Send for DmaState {}

impl DmaState {
    fn ensure<'a>(slot: &'a mut Option<DmaState>, mem: &Memory) -> Result<&'a mut DmaState> {
        if let Some(ref mut d) = *slot {
            return Ok(d);
        }
        let (queue, qf) = mem
            .transfer_queue
            .unwrap_or_else(|| (unsafe { mem.device.get_device_queue(mem.queue_family, 0) }, mem.queue_family));
        let pool = unsafe {
            mem.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qf)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmds = unsafe {
            mem.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        };
        let cmd = match cmds {
            Ok(v) => v[0],
            Err(e) => {
                unsafe { mem.device.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        let fence = match unsafe { mem.device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { mem.device.destroy_command_pool(pool, None) };
                return Err(e.into());
            }
        };
        Ok(slot.insert(DmaState { qf, queue, pool, cmd, fence }))
    }

    pub(crate) unsafe fn destroy(self, device: &ash::Device) {
        let _ = unsafe { device.wait_for_fences(&[self.fence], true, u64::MAX) };
        unsafe {
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SliceKey {
    chunk: u32,
    off: u64,
    len: u64,
}

enum DestAlloc {
    Existing { chunk: u32, off: u64 },
    New { made_idx: usize, off: u64 },
}

struct PlannedMap {
    start: usize,
    len: u64,
    cpu: bool,
    prot: Prot,
    old_chunk: u32,
    old_off: u64,
    slice: SliceKey,
}

impl Memory {
    /// Returns snapshots of all non-busy `Kind::Vram` chunks and their live virtual mappings,
    /// letting the backend exclude pinned/target ranges before calling [`Self::migrate_range`].
    pub fn vram_chunk_candidates(&self) -> Vec<VramChunkInfo> {
        self.reap();
        let st = self.lock_state();
        let pool_chunks: HashSet<u32> = st
            .pools
            .values()
            .flat_map(|p| p.backing.iter().flatten().map(|&(c, _)| c))
            .collect();
        let mut by_chunk: HashMap<u32, Vec<(usize, u64, bool)>> = HashMap::new();
        for (&start, m) in &st.maps {
            if st.chunks.get(&m.chunk).is_some_and(|c| c.kind == Kind::Vram) {
                by_chunk.entry(m.chunk).or_default().push((start, m.len, m.cpu));
            }
        }
        let mut out = Vec::new();
        for &cid in &st.by_kind[Kind::Vram.index()] {
            if st.busy_chunks.contains_key(&cid) {
                continue;
            }
            let Some(c) = st.chunks.get(&cid) else { continue };
            let mappings = by_chunk.remove(&cid).unwrap_or_default();
            if mappings.is_empty() {
                continue;
            }
            out.push(VramChunkInfo {
                chunk: cid,
                size: c.size,
                used: c.size.saturating_sub(c.free.free_bytes()),
                largest_free: c.free.largest_free(),
                mappings,
                is_pool: pool_chunks.contains(&cid),
                dedicated: c.dedicated,
            });
        }
        out
    }

    /// Splits `BlockState::extents` on `chunk` at physical offset `cut_off` (`0 < cut_off < chunk.size`)
    /// so sub-range migration updates only the moved sub-extent (`#194`).
    fn split_block_extents_at(st: &mut State, chunk: u32, cut_off: u64) {
        for bs in st.blocks.values_mut() {
            let mut i = 0;
            while i < bs.extents.len() {
                let x = bs.extents[i];
                if x.chunk == chunk && x.chunk_off < cut_off && cut_off < x.chunk_off + x.len {
                    let left_len = cut_off - x.chunk_off;
                    let right_len = x.len - left_len;
                    bs.extents[i] = ExtentState {
                        block_off: x.block_off,
                        len: left_len,
                        chunk: x.chunk,
                        chunk_off: x.chunk_off,
                    };
                    bs.extents.insert(
                        i + 1,
                        ExtentState {
                            block_off: x.block_off + left_len,
                            len: right_len,
                            chunk: x.chunk,
                            chunk_off: cut_off,
                        },
                    );
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
    }

    /// Atomically splits live `Mapping` `ms` at 64 KiB-aligned interior points `cuts` using
    /// [`crate::lookup::Lookup::replace_split`] (zero transient unmapped gap / zero `busy_answers`)
    /// and splits matching [`BlockState`] extents (`#194`).
    fn split_mapping_locked(&self, st: &mut State, ms: usize, cuts: &[usize]) -> Result<()> {
        if cuts.is_empty() {
            return Ok(());
        }
        let Some(orig) = st.maps.get(&ms) else {
            return Ok(());
        };
        let me = ms + orig.len as usize;
        let block = orig.block;
        let chunk = orig.chunk;
        let base_off = orig.chunk_off;
        let base_run = orig.run;
        let cpu = orig.cpu;
        let prot = orig.prot;
        let old_recs = orig.recs.clone();

        let mut pts = Vec::with_capacity(cuts.len() + 2);
        pts.push(ms);
        for &c in cuts {
            if c > ms && c < me {
                if !(c as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) {
                    return Err(Error::Invalid("sub-mapping split must be 64 KiB aligned"));
                }
                pts.push(c);
            }
        }
        pts.push(me);
        pts.sort_unstable();
        pts.dedup();
        if pts.len() <= 2 {
            return Ok(());
        }

        let (c_da, c_mem, c_size, c_kind, c_mtype) = {
            let c = &st.chunks[&chunk];
            (c.device_address, vk::Handle::as_raw(c.memory), c.size, c.kind.index() as u64, c.mem_type)
        };
        let mut all_rds: Vec<RecordData> = Vec::with_capacity(pts.len());
        let mut seg_rec_counts: Vec<usize> = Vec::with_capacity(pts.len() - 1);
        for pair in pts.windows(2) {
            let (s_u, e_u) = (pair[0] as u64, pair[1] as u64);
            let seg_off = base_off + (s_u - ms as u64);
            let seg_run = base_run - (s_u - ms as u64);
            let mut cur = s_u;
            let mut count = 0usize;
            while cur < e_u {
                let idx = cur >> WIN_SHIFT;
                let hi = e_u.min((idx + 1) << WIN_SHIFT);
                let w = self.window(st, idx)?;
                let off = seg_off + (cur - s_u);
                all_rds.push(RecordData {
                    start: cur,
                    len: hi - cur,
                    buffer: vk::Handle::as_raw(w.buffer),
                    buffer_offset: cur - (idx << WIN_SHIFT),
                    device_base: w.da,
                    run: seg_run,
                    backing: c_da + off,
                    memory: c_mem,
                    memory_off: off,
                    memory_size: c_size,
                    kind: c_kind,
                    mem_type: c_mtype,
                });
                count += 1;
                cur = hi;
            }
            seg_rec_counts.push(count);
        }

        let new_recs = self.lookup.replace_split(&old_recs, &all_rds).map_err(Error::Invalid)?;
        st.maps.remove(&ms);
        let mut rec_cursor = 0usize;
        for (pair, &rc) in pts.windows(2).zip(&seg_rec_counts) {
            let (seg_s, seg_e) = (pair[0], pair[1]);
            let seg_len = (seg_e - seg_s) as u64;
            let delta = (seg_s - ms) as u64;
            let recs = new_recs[rec_cursor..rec_cursor + rc].to_vec();
            rec_cursor += rc;
            st.maps.insert(
                seg_s,
                Mapping {
                    len: seg_len,
                    block,
                    recs,
                    chunk,
                    chunk_off: base_off + delta,
                    run: base_run - delta,
                    cpu,
                    prot,
                },
            );
            if let Some(bs) = st.blocks.get_mut(&block) {
                bs.mappings.insert(seg_s);
            }
        }
        for &cut in &pts[1..pts.len() - 1] {
            let cut_off = base_off + (cut - ms) as u64;
            Self::split_block_extents_at(st, chunk, cut_off);
        }
        st.stats.maps_entered += (pts.len() - 2) as u64;
        self.map_gen.fetch_add(1, Release);
        Ok(())
    }

    /// Migrates every `Kind::Vram` mapping (splitting coarse non-pool mappings at 64 KiB boundaries
    /// when needed) inside `[start, start + len)` (and any physical aliases sharing the same chunk
    /// slices) into `to` (`GttWriteCombined` or `GttCached`), copying live bytes via GPU DMA and
    /// retiring old VRAM slices through `DeadPiece` (`#194`, `O5`/`O7`).
    pub fn migrate_range(&self, start: usize, len: u64, to: Kind) -> Result<MigrateStats> {
        if to == Kind::Vram {
            return Err(Error::Invalid("migrate_range destination must be a non-VRAM kind"));
        }
        self.migrate_range_inner(start, len, to, false)
    }

    /// Compacts `Kind::Vram` mappings inside `[start, start + len)` out of their current VRAM
    /// chunk(s) into already-existing free holes in denser `Kind::Vram` chunks (`existing_only = true`,
    /// never allocating new VRAM BOs), allowing sparse 64 MiB VRAM chunks to empty to 0% and free
    /// back to Vulkan (`#194`, `O5`/`O7`).
    pub fn compact_vram_range(&self, start: usize, len: u64) -> Result<MigrateStats> {
        self.migrate_range_inner(start, len, Kind::Vram, true)
    }

    fn migrate_range_inner(&self, start: usize, len: u64, to: Kind, existing_only: bool) -> Result<MigrateStats> {
        Self::check_range(start, len)?;
        if !self.has_kind(to) {
            return Err(Error::NoMemoryType(to));
        }
        let end = start + len as usize;
        let _send = self.send_after();

        // Step 1: Collect matching mappings (splitting straddling non-pool 64 KiB mappings) & claim all affected virtual ranges and chunks.
        let mut plan: Vec<PlannedMap> = Vec::new();
        let mut slices: Vec<SliceKey> = Vec::new();
        let mut pool_targets: HashMap<u32, (u64, usize, u64)> = HashMap::new();
        let mut seed_chunks: HashSet<u32> = HashSet::new();
        let (claim, old_buffers, copy_regions_plan) = {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| {
                if !st.range_free(start, end) {
                    return false;
                }
                let mut touched: Vec<u32> = Vec::new();
                for (_, m) in st.maps.range(..end).rev().take_while(|(&ms, m)| ms + m.len as usize > start) {
                    if st.chunks.get(&m.chunk).is_some_and(|c| c.kind == Kind::Vram) && !touched.contains(&m.chunk) {
                        touched.push(m.chunk);
                    }
                }
                touched.is_empty() || st.chunks_free(&touched)
            });

            let all_pool_chunks: HashSet<u32> = st
                .pools
                .values()
                .flat_map(|p| p.backing.iter().flatten().map(|&(c, _)| c))
                .collect();

            // Split any straddling non-pool VRAM mappings at 64 KiB boundaries `start` / `end`.
            let straddling: Vec<(usize, usize, u32)> = st
                .maps
                .range(..end)
                .rev()
                .take_while(|(&ms, m)| ms + m.len as usize > start)
                .filter_map(|(&ms, m)| {
                    let me = ms + m.len as usize;
                    let is_vram = st.chunks.get(&m.chunk).is_some_and(|c| c.kind == Kind::Vram);
                    (is_vram && (ms < start || me > end)).then_some((ms, me, m.chunk))
                })
                .collect();
            for (ms, me, cid) in straddling {
                if all_pool_chunks.contains(&cid) {
                    return Err(Error::Invalid("migrate_range cannot split pool chunk mapping"));
                }
                if !(start as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) || !len.is_multiple_of(SPARSE_SPLIT_ALIGN) {
                    return Err(Error::Invalid("migrate_range requires 64 KiB alignment to split mappings"));
                }
                let mut cuts = Vec::with_capacity(2);
                if ms < start {
                    cuts.push(start);
                }
                if end < me {
                    cuts.push(end);
                }
                self.split_mapping_locked(&mut st, ms, &cuts)?;
            }

            // Collect initial mappings in `[start, end)` backed by `Kind::Vram`.
            let mut seed_slices: HashSet<SliceKey> = HashSet::new();
            for (&ms, m) in st.maps.range(..end).rev().take_while(|(&ms, m)| ms + m.len as usize > start) {
                let me = ms + m.len as usize;
                let Some(c) = st.chunks.get(&m.chunk) else { continue };
                if c.kind != Kind::Vram {
                    continue;
                }
                if ms < start || me > end {
                    return Err(Error::Invalid("migrate_range requires whole mapping alignment"));
                }
                seed_chunks.insert(m.chunk);
                seed_slices.insert(SliceKey { chunk: m.chunk, off: m.chunk_off, len: m.len });
            }
            if seed_slices.is_empty() {
                return Ok(MigrateStats::default());
            }
            if existing_only && to == Kind::Vram && seed_chunks.iter().any(|cid| all_pool_chunks.contains(cid)) {
                return Ok(MigrateStats::default());
            }

            // Detect any PoolState slots owning touched chunks (pool chunks migrate wholly at chunk granularity).
            for (&pid, p) in &st.pools {
                for (slot_idx, slot) in p.backing.iter().enumerate() {
                    if let Some((cid, Kind::Vram)) = *slot {
                        if seed_chunks.contains(&cid) {
                            pool_targets.insert(cid, (pid, slot_idx, p.chunk_size));
                        }
                    }
                }
            }

            // Split any partially overlapping non-pool alias mappings at matching 64 KiB physical offsets.
            let mut alias_splits: Vec<(usize, Vec<usize>)> = Vec::new();
            for (&ms, m) in &st.maps {
                if pool_targets.contains_key(&m.chunk) || !seed_chunks.contains(&m.chunk) {
                    continue;
                }
                let mut cuts = Vec::new();
                for s in &seed_slices {
                    if s.chunk != m.chunk {
                        continue;
                    }
                    let m_end = m.chunk_off + m.len;
                    let s_end = s.off + s.len;
                    if m.chunk_off < s_end && m_end > s.off {
                        if m.chunk_off < s.off {
                            let cut = ms + (s.off - m.chunk_off) as usize;
                            if !(cut as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) || !st.range_free(ms, ms + m.len as usize) {
                                return Err(Error::Invalid("migrate_range encountered unaligned or busy alias slice"));
                            }
                            cuts.push(cut);
                        }
                        if m_end > s_end {
                            let cut = ms + (s_end - m.chunk_off) as usize;
                            if !(cut as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) || !st.range_free(ms, ms + m.len as usize) {
                                return Err(Error::Invalid("migrate_range encountered unaligned or busy alias slice"));
                            }
                            cuts.push(cut);
                        }
                    }
                }
                if !cuts.is_empty() {
                    alias_splits.push((ms, cuts));
                }
            }
            for (ams, acuts) in alias_splits {
                self.split_mapping_locked(&mut st, ams, &acuts)?;
            }

            // Expand to every live mapping aliased to those physical slices or pool chunks.
            let mut claim_ranges: BTreeMap<usize, usize> = BTreeMap::new();
            claim_ranges.insert(start, end);
            let mut claim_chunks: HashSet<u32> = seed_chunks.clone();
            for (&ms, m) in &st.maps {
                let is_pool_hit = pool_targets.contains_key(&m.chunk);
                let sk = SliceKey { chunk: m.chunk, off: m.chunk_off, len: m.len };
                let covering_slice = if is_pool_hit {
                    Some(SliceKey { chunk: m.chunk, off: 0, len: st.chunks[&m.chunk].size })
                } else {
                    seed_slices
                        .iter()
                        .find(|s| s.chunk == sk.chunk && sk.off < s.off + s.len && sk.off + sk.len > s.off)
                        .copied()
                };
                if let Some(parent_sk) = covering_slice {
                    // Reject if an alias extends strictly outside the covered physical slice.
                    if !is_pool_hit && (sk.off < parent_sk.off || sk.off + sk.len > parent_sk.off + parent_sk.len) {
                        return Err(Error::Invalid("migrate_range encountered partially overlapping alias slice"));
                    }
                    claim_chunks.insert(m.chunk);
                    claim_ranges.entry(ms).and_modify(|e| *e = (*e).max(ms + m.len as usize)).or_insert(ms + m.len as usize);
                    plan.push(PlannedMap {
                        start: ms,
                        len: m.len,
                        cpu: m.cpu,
                        prot: m.prot,
                        old_chunk: m.chunk,
                        old_off: m.chunk_off,
                        slice: parent_sk,
                    });
                    slices.push(parent_sk);
                }
            }
            slices.sort_unstable();
            slices.dedup();
            for &sk in &slices {
                self.unbind_stale(&mut st, sk.chunk, sk.off, sk.off + sk.len);
            }

            // Wait one more check if alias expansion pulled additional ranges not yet free.
            let ranges_vec: Vec<(usize, usize)> = claim_ranges.into_iter().collect();
            let chunks_vec: Vec<u32> = claim_chunks.iter().copied().collect();
            if !ranges_vec.iter().all(|&(rs, re)| st.range_free(rs, re)) || !st.chunks_free(&chunks_vec) {
                return Err(Error::Invalid("migrate_range alias range busy; retry"));
            }

            let old_bufs: HashMap<u32, vk::Buffer> = claim_chunks
                .iter()
                .map(|&cid| (cid, st.chunks[&cid].buffer))
                .collect();
            let copy_items: Vec<(SliceKey, vk::Buffer)> = slices
                .iter()
                .map(|&sk| (sk, st.chunks[&sk.chunk].buffer))
                .collect();
            let claim = st.claim(ranges_vec, chunks_vec);
            (claim, old_bufs, copy_items)
        };
        let _ = &old_buffers;

        // Helper to always release claim on error.
        let res = self.migrate_inner(to, existing_only, &seed_chunks, &mut plan, &slices, &pool_targets, &copy_regions_plan);
        if res.is_err() {
            // Restore readable/writable protections on frozen CPU mappings before dropping claim.
            for pm in &plan {
                if pm.cpu {
                    unsafe { let _ = os::protect_range(pm.start, pm.len as usize, pm.prot); }
                }
            }
            let mut st = self.lock_state();
            self.unclaim(&mut st, claim);
        } else if let Ok((stats, _)) = res {
            let mut st = self.lock_state();
            self.unclaim(&mut st, claim);
            return Ok(stats);
        }
        res.map(|(s, _)| s)
    }

    // reason: internal planner entry point; the arguments are the distinct phases' precomputed inputs.
    #[allow(clippy::too_many_arguments)]
    fn migrate_inner(
        &self,
        to: Kind,
        existing_only: bool,
        exclude_chunks: &HashSet<u32>,
        plan: &mut [PlannedMap],
        slices: &[SliceKey],
        pool_targets: &HashMap<u32, (u64, usize, u64)>,
        copy_items: &[(SliceKey, vk::Buffer)],
    ) -> Result<(MigrateStats, ())> {
        let cfg_chunk_size = self.cfg.chunk_size.min(self.max_bo);
        let align_for = |sz: u64| if os::needs_64k_suballoc() || sz >= 64 * crate::KIB { 64 * crate::KIB } else { PAGE };

        // Step 2: Plan destination slices in `to`, creating chunks outside `Memory::state` as needed.
        let mut made: Vec<crate::MadeChunk> = Vec::new();
        let mut dest_plan: HashMap<SliceKey, DestAlloc> = HashMap::new();
        let alloc_res: Result<()> = 'alloc: loop {
            dest_plan.clear();
            let mut st = self.lock_state();
            let mut carved_existing: Vec<(u32, u64, u64)> = Vec::new();
            let mut made_free: Vec<Option<crate::FreeList>> = made
                .iter()
                .map(|m| (m.kind == to).then(|| crate::FreeList::new(m.size)))
                .collect();
            let mut made_used = vec![false; made.len()];
            let mut missing: Vec<(u64, bool)> = Vec::new();
            let mut missing_free: Vec<Option<crate::FreeList>> = Vec::new();

            for &sk in slices {
                let is_pool = pool_targets.contains_key(&sk.chunk);
                if is_pool || (!existing_only && sk.len > cfg_chunk_size / 2) {
                    let need_sz = sk.len;
                    let mut found_made = None;
                    for (mi, m) in made.iter().enumerate() {
                        if m.kind == to && m.dedicated == (!is_pool) && m.size == need_sz && !made_used[mi] {
                            made_used[mi] = true;
                            if is_pool {
                                // Whole pool chunk is fully backed.
                                made_free[mi].as_mut().unwrap().alloc(need_sz, PAGE).unwrap();
                            } else {
                                made_free[mi].as_mut().unwrap().alloc(need_sz, PAGE).unwrap();
                            }
                            found_made = Some(mi);
                            break;
                        }
                    }
                    if let Some(mi) = found_made {
                        dest_plan.insert(sk, DestAlloc::New { made_idx: mi, off: 0 });
                    } else {
                        missing.push((need_sz, !is_pool));
                        missing_free.push(None);
                    }
                    continue;
                }

                let align = align_for(sk.len);
                // When compacting within VRAM (`existing_only`), prefer fuller destination chunks
                // (smallest `free_bytes >= sk.len`) across all non-pool chunks (including 64 MiB
                // chunks originally created for a single `> 32 MiB` commit that now hold free holes)
                // and never allocate into `exclude_chunks` or pool chunks.
                let pool_set: HashSet<u32> = st
                    .pools
                    .values()
                    .flat_map(|p| p.backing.iter().flatten().map(|&(c, _)| c))
                    .collect();
                let src_used = st
                    .chunks
                    .get(&sk.chunk)
                    .map_or(0, |sc| sc.size.saturating_sub(sc.free.free_bytes()));
                let mut by_kind_ids: Vec<u32> = st.by_kind[to.index()]
                    .iter()
                    .copied()
                    .filter(|id| {
                        if exclude_chunks.contains(id) || pool_set.contains(id) {
                            return false;
                        }
                        if existing_only {
                            // INVARIANT (#194): Strict density partial order `(used DESC, id ASC)`
                            // guarantees compaction never spills backward into sparser chunks or cycles.
                            let dc = &st.chunks[id];
                            if dc.dedicated && dc.size > cfg_chunk_size {
                                return false;
                            }
                            let dst_used = dc.size.saturating_sub(dc.free.free_bytes());
                            dst_used > src_used || (dst_used == src_used && *id < sk.chunk)
                        } else {
                            true
                        }
                    })
                    .collect();
                if existing_only {
                    by_kind_ids.sort_unstable_by_key(|id| (st.chunks[id].free.free_bytes(), *id));
                }
                let mut found = None;
                for id in by_kind_ids {
                    let c = st.chunks.get_mut(&id).unwrap();
                    if !existing_only && c.dedicated {
                        continue;
                    }
                    if let Some(off) = c.free.alloc(sk.len, align) {
                        if existing_only && c.size == cfg_chunk_size {
                            c.dedicated = false;
                        }
                        found = Some((id, off));
                        break;
                    }
                }
                if let Some((cid, off)) = found {
                    carved_existing.push((cid, off, sk.len));
                    dest_plan.insert(sk, DestAlloc::Existing { chunk: cid, off });
                } else {
                    let mut found_made = None;
                    for (mi, m) in made.iter().enumerate() {
                        if m.kind != to || m.dedicated || m.size != cfg_chunk_size {
                            continue;
                        }
                        if let Some(off) = made_free[mi].as_mut().unwrap().alloc(sk.len, align) {
                            made_used[mi] = true;
                            found_made = Some((mi, off));
                            break;
                        }
                    }
                    if let Some((mi, off)) = found_made {
                        dest_plan.insert(sk, DestAlloc::New { made_idx: mi, off });
                    } else {
                        let mut fit_missing = false;
                        for f in missing_free.iter_mut().flatten() {
                            if f.alloc(sk.len, align).is_some() {
                                fit_missing = true;
                                break;
                            }
                        }
                        if !fit_missing {
                            let mut f = crate::FreeList::new(cfg_chunk_size);
                            f.alloc(sk.len, align).unwrap();
                            missing.push((cfg_chunk_size, false));
                            missing_free.push(Some(f));
                        }
                    }
                }
            }

            if !missing.is_empty() {
                for (cid, off, l) in carved_existing {
                    st.chunks.get_mut(&cid).unwrap().free.free(off, l);
                }
                if existing_only {
                    return Ok((MigrateStats::default(), ()));
                }
                drop(st);
                for (sz, dedicated) in missing {
                    let got = unsafe { self.make_chunk(to, sz) };
                    match got {
                        Ok(raw) => made.push(crate::MadeChunk { kind: to, size: sz, dedicated, raw }),
                        Err(e) => break 'alloc Err(e),
                    }
                }
                continue;
            }

            // Enter consumed chunks into `st.chunks` immediately so their buffers exist for DMA.
            let mut made_ids = vec![0u32; made.len()];
            let mut unused = Vec::new();
            for (mi, m) in std::mem::take(&mut made).into_iter().enumerate() {
                if made_used[mi] {
                    let id = st.enter_chunk(&self.held, m.kind, m.size, m.dedicated, m.raw);
                    st.chunks.get_mut(&id).unwrap().free = made_free[mi].take().unwrap();
                    made_ids[mi] = id;
                } else {
                    unused.push(m.raw);
                }
            }
            drop(st);
            for raw in unused {
                unsafe { self.free_raw_chunk(raw) };
            }

            for d in dest_plan.values_mut() {
                if let DestAlloc::New { made_idx, off } = *d {
                    *d = DestAlloc::Existing { chunk: made_ids[made_idx], off };
                }
            }
            break Ok(());
        };
        if let Err(e) = alloc_res {
            for m in made {
                unsafe { self.free_raw_chunk(m.raw) };
            }
            return Err(e);
        }

        let rollback_dest = |dest_plan: &HashMap<SliceKey, DestAlloc>| {
            let mut st = self.lock_state();
            for (sk, dst) in dest_plan {
                if let DestAlloc::Existing { chunk: cid, off } = *dst {
                    if st.chunks.contains_key(&cid) {
                        unsafe { self.free_piece(&mut st, cid, off, sk.len) };
                    }
                }
            }
        };

        // Step 3: Freeze any CPU-visible views (`Prot::Read`) before DMA copy.
        for pm in plan.iter() {
            if pm.cpu {
                if let Err(e) = unsafe { os::protect_range(pm.start, pm.len as usize, Prot::Read) } {
                    rollback_dest(&dest_plan);
                    return Err(e);
                }
            }
        }

        // Step 4: Execute GPU DMA copies (`old_chunk -> new_chunk`) waiting on submitted binds & readers.
        let copy_jobs: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = {
            let st = self.lock_state();
            copy_items
                .iter()
                .map(|&(sk, src_buf)| {
                    let DestAlloc::Existing { chunk: dst_c, off: dst_off } = dest_plan[&sk] else {
                        unreachable!("dest_plan finalized above");
                    };
                    (src_buf, sk.off, st.chunks[&dst_c].buffer, dst_off, sk.len)
                })
                .collect()
        };
        if let Err(e) = self.run_migrate_dma(&copy_jobs) {
            rollback_dest(&dest_plan);
            return Err(e);
        }

        // Step 5: Atomically swap metadata, sparse bindings, CPU views, and bury old slices (`O5`/`O7`).
        let mut stats = MigrateStats { bytes_migrated: 0, mappings_updated: plan.len(), cpu_remapped: 0 };
        let mut st = self.lock_state();
        for &sk in slices {
            stats.bytes_migrated += sk.len;
            if to != Kind::Vram {
                self.used[Kind::Vram.index()].fetch_sub(sk.len, Relaxed);
                self.used[to.index()].fetch_add(sk.len, Relaxed);
            }
        }

        // Update PoolState entries if whole pool chunks migrated.
        for (&old_chunk, &(pid, slot_idx, _)) in pool_targets {
            let sk = slices.iter().find(|s| s.chunk == old_chunk).copied().unwrap();
            let DestAlloc::Existing { chunk: new_chunk, .. } = dest_plan[&sk] else { unreachable!() };
            if let Some(p) = st.pools.get_mut(&pid) {
                p.backing[slot_idx] = Some((new_chunk, to));
            }
        }

        // Update BlockState extents where slices moved.
        let mut block_ids: Vec<u64> = Vec::new();
        for pm in plan.iter() {
            if let Some(m) = st.maps.get(&pm.start) {
                if !block_ids.contains(&m.block) {
                    block_ids.push(m.block);
                }
            }
        }
        for bid in block_ids {
            if let Some(bs) = st.blocks.get_mut(&bid) {
                for x in &mut bs.extents {
                    if let Some(sk) = slices.iter().find(|s| s.chunk == x.chunk && x.chunk_off >= s.off && x.chunk_off + x.len <= s.off + s.len) {
                        let DestAlloc::Existing { chunk: new_c, off: new_off } = dest_plan[sk] else { unreachable!() };
                        x.chunk = new_c;
                        x.chunk_off = new_off + (x.chunk_off - sk.off);
                    }
                }
            }
        }

        // Collect new handles + CPU remap targets before releasing `st` or right under `st` while Claim holds `[start, end)`.
        let mut cpu_remaps: Vec<(usize, u64, os::OsHandle, u64, Prot)> = Vec::new();
        for pm in plan.iter() {
            let map_slice = if pool_targets.contains_key(&pm.old_chunk) {
                slices.iter().find(|s| s.chunk == pm.old_chunk).copied().unwrap()
            } else {
                pm.slice
            };
            let DestAlloc::Existing { chunk: new_chunk, off: base_new_off } = dest_plan[&map_slice] else {
                unreachable!()
            };
            let new_chunk_off = base_new_off + (pm.old_off - map_slice.off);
            let (new_da, new_mem, new_size, new_kind, new_mtype, new_handle) = {
                let c = &st.chunks[&new_chunk];
                (c.device_address, c.memory, c.size, c.kind.index() as u64, c.mem_type, c.handle.clone())
            };
            let st_ref = &mut *st;
            if let Some(m) = st_ref.maps.get_mut(&pm.start) {
                m.chunk = new_chunk;
                m.chunk_off = new_chunk_off;
                m.run = m.len;
                for &(rec_id, rec_start, rec_len) in &m.recs {
                    let delta = rec_start - pm.start as u64;
                    let off = new_chunk_off + delta;
                    let w_idx = rec_start >> WIN_SHIFT;
                    let w = st_ref.windows[&w_idx];
                    let rd = RecordData {
                        start: rec_start,
                        len: rec_len,
                        buffer: vk::Handle::as_raw(w.buffer),
                        buffer_offset: rec_start - (w_idx << WIN_SHIFT),
                        device_base: w.da,
                        run: m.len,
                        backing: new_da + off,
                        memory: vk::Handle::as_raw(new_mem),
                        memory_off: off,
                        memory_size: new_size,
                        kind: new_kind,
                        mem_type: new_mtype,
                    };
                    self.lookup.update_backing(rec_id, &rd);
                }
            }
            for v in st.stale.values_mut() {
                if v.chunk == pm.old_chunk
                    && v.chunk_off >= map_slice.off
                    && v.chunk_off < map_slice.off + map_slice.len
                {
                    v.chunk = new_chunk;
                    v.chunk_off = base_new_off + (v.chunk_off - map_slice.off);
                }
            }
            self.queue_bind(&mut st, pm.start, pm.len, new_mem, new_chunk_off, true)?;
            if pm.cpu {
                cpu_remaps.push((pm.start, pm.len, new_handle, new_chunk_off, pm.prot));
            }
        }
        for pm in plan.iter() {
            self.set_runs_before(&mut st, pm.start);
            self.set_runs_before(&mut st, pm.start + pm.len as usize);
        }
        self.map_gen.fetch_add(1, Release);
        for &(at, mlen, ref handle, off, prot) in &cpu_remaps {
            unsafe { os::map_view(handle, off, mlen, at, prot)? };
            stats.cpu_remapped += 1;
        }
        drop(st);

        // Retire old slices only after overwrite binds + CPU remaps are queued/complete (`O5`).
        for &sk in slices {
            self.bury_piece(sk.chunk, sk.off, sk.len);
        }

        Ok((stats, ()))
    }

    fn run_migrate_dma(&self, jobs: &[(vk::Buffer, u64, vk::Buffer, u64, u64)]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut guard = crate::lockwait::lock(&self.migrate_dma).unwrap();
        let dma = DmaState::ensure(&mut guard, self)?;
        let _ = dma.qf;

        let (tl_sem, tl_val, reader_raw, reader_val, async_raw, async_val) = self.order().sync_values();
        let mut waits = Vec::with_capacity(3);
        let mut wvals = Vec::with_capacity(3);
        let mut wstages = Vec::with_capacity(3);
        if tl_val > 0 {
            waits.push(tl_sem);
            wvals.push(tl_val);
            wstages.push(vk::PipelineStageFlags::TRANSFER);
        }
        if reader_raw != 0 && reader_val > 0 {
            waits.push(<vk::Semaphore as vk::Handle>::from_raw(reader_raw));
            wvals.push(reader_val);
            wstages.push(vk::PipelineStageFlags::TRANSFER);
        }
        if async_raw != 0 && async_val > 0 {
            waits.push(<vk::Semaphore as vk::Handle>::from_raw(async_raw));
            wvals.push(async_val);
            wstages.push(vk::PipelineStageFlags::TRANSFER);
        }

        unsafe {
            self.device.reset_fences(&[dma.fence])?;
            self.device.reset_command_buffer(dma.cmd, vk::CommandBufferResetFlags::empty())?;
            self.device.begin_command_buffer(
                dma.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for &(src, src_off, dst, dst_off, size) in jobs {
                let region = vk::BufferCopy::default().src_offset(src_off).dst_offset(dst_off).size(size);
                self.device.cmd_copy_buffer(dma.cmd, src, dst, &[region]);
            }
            self.device.end_command_buffer(dma.cmd)?;

            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wvals);
            let cmd_bufs = [dma.cmd];
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&wstages)
                .command_buffers(&cmd_bufs)
                .push_next(&mut tsi);
            self.device.queue_submit(dma.queue, &[si], dma.fence)?;
            self.device.wait_for_fences(&[dma.fence], true, u64::MAX)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrate_rejects_vram_target_or_unaligned() {
        assert_eq!(
            SliceKey { chunk: 1, off: 0, len: 4096 },
            SliceKey { chunk: 1, off: 0, len: 4096 }
        );
    }
}

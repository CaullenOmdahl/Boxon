//! Physical backing migration between [`Kind`] memory types (`#194`), batched (`#235`).
//!
//! [`Memory::migrate_ranges`] moves live `Kind::Vram` mappings (such as clean placed-texture
//! source pages already duplicated into GPU-local `Arena` images) down to `Kind::GttWriteCombined`
//! (or `Kind::GttCached`), or compacts them into denser VRAM chunks (`to == Kind::Vram`),
//! preserving title virtual addresses, sparse window bindings, CPU map protections
//! (`Mapping::prot`), and GPU device addresses (`w.da + offset`).
//!
//! ## Batch protocol (`#235`)
//! One batch = many `(start, len, to)` ranges with one destination. [`Memory::migrate_submit`]
//! does steps 1-4, [`Memory::migrate_complete`] steps 5-6; [`Memory::migrate_ranges`] runs both.
//! The caller (the unix bridge) parks the renderer only across the submit when no GPU work writes
//! the ranges (placed-texture sources, dead target backings), so a title or renderer pause no
//! longer spans the copy's wait for the frame in flight: the old per-range path paid that wait
//! (27-74 ms) plus a submit, fence wait, rebind and retire per range (1.4-4.7 ms x 15-22 ranges).
//!
//! ## Locking & Safety Protocol
//! 1. Acquire `Memory::state`, wait until every `[start, end)` and all touched source/aliased chunks
//!    have no active `Claim`, seed each range (a range refused on its own is skipped, not the
//!    batch), expand to physical aliases, and take **one** `Claim` covering the union.
//! 2. Allocate destination slice(s) in `to` outside `Memory::state` via `make_chunk` when existing
//!    `to` chunks cannot fit them cleanly (`PoolState` chunks always migrate as a whole `cs` chunk).
//! 3. Outside `Memory::state`: freeze any `cpu == true` mappings (`os::protect_range(..., Prot::Read)`)
//!    so concurrent guest writes trap into the PE VEH remapping fence instead of mutating old
//!    pages mid-DMA.
//! 4. Record **one** GPU `vkCmdCopyBuffer` command buffer (`old_chunk -> new_chunk`, every slice)
//!    and submit it once, ordered after all submitted sparse binds and reader/async-reader timeline
//!    semaphores. No CPU wait here.
//! 5. [`Memory::migrate_complete`] waits the batch's single fence (no umem lock held).
//! 6. Re-acquire `Memory::state`, atomically update `BlockState::extents`, `PoolState::backing`,
//!    `Mapping` (`chunk`, `chunk_off`, `run`), `Lookup` seqlock records (`update_backing`),
//!    `State::stale`, and queue `overwrite = true` sparse binds (`queue_bind`); swap `cpu == true`
//!    views atomically with `os::map_view(..., MAP_FIXED | MAP_SHARED)` restoring `m.prot`; bury
//!    each old slice via [`Memory::bury_piece`] (`O5`/`O7`) only *after* those are queued; bump
//!    `map_gen`; and release the `Claim`.
//!
//! // INVARIANT (#235): the old slices stay bound and intact from submit to step 6. A GPU write to
//! them in that window would be lost by the rebind. Demotions rule GPU writers out (the planner's
//! keep-set); compactions (live buffers) do step 6's bookkeeping and binds inside
//! [`Memory::migrate_submit`] under the caller's renderer pause, with the binds gated on the GPU by
//! a host-signalled timeline (`Order::gate`) that [`Memory::migrate_complete`] opens only after the
//! copy's fence and the CPU views' move: every submission after the pause runs behind the rebind,
//! so neither class needs the renderer parked across the copy's wait.

use crate::lookup::{RecordData, PAGE};
use crate::os;
use crate::mapping::Claim;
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

/// Summary of the bytes moved by a migration batch ([`BatchStats::stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MigrateStats {
    /// Physical bytes copied from VRAM to `to`.
    pub bytes_migrated: u64,
    /// Number of live virtual mappings (including aliases) repointed.
    pub mappings_updated: usize,
    /// Number of CPU-visible mappings remapped via `MAP_FIXED`.
    pub cpu_remapped: usize,
}

/// The command pool, buffer and fence one migration batch's copy is recorded and submitted with
/// (`#235`). Taken out of `Memory::migrate_dma` by `submit_migrate_dma`, owned by the
/// [`MigrationTicket`] while the copy runs, and parked again once its fence is waited.
pub(crate) struct DmaState {
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

unsafe impl Send for DmaState {}

impl DmaState {
    fn create(mem: &Memory) -> Result<DmaState> {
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
        Ok(DmaState { queue, pool, cmd, fence })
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

#[derive(Clone, Copy)]
enum DestAlloc {
    Existing { chunk: u32, off: u64 },
    New { made_idx: usize, off: u64 },
}

struct PlannedMap {
    start: usize,
    len: u64,
    cpu: bool,
    /// Bound in the title window (`Mapping::gpu`, #236).
    gpu: bool,
    prot: Prot,
    old_chunk: u32,
    old_off: u64,
    slice: SliceKey,
}

impl Memory {
    /// Returns snapshots of all non-busy `Kind::Vram` chunks and their live virtual mappings,
    /// letting the backend exclude pinned/target ranges before calling [`Self::migrate_ranges`].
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
        let gpu = orig.gpu;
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

        let (c_da, c_mem, c_size, c_kind, c_mtype, c_buf) = {
            let c = &st.chunks[&chunk];
            (c.device_address, vk::Handle::as_raw(c.memory), c.size, c.kind.index() as u64, c.mem_type, c.buffer)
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
                let off = seg_off + (cur - s_u);
                // INVARIANT (#236): an unbound (CPU-only space) mapping's records name the chunk's own buffer.
                let (buffer, buffer_offset, device_base) = if gpu {
                    let w = self.window(st, idx)?;
                    (w.buffer, cur - (idx << WIN_SHIFT), w.da)
                } else {
                    (c_buf, off, c_da)
                };
                all_rds.push(RecordData {
                    start: cur,
                    len: hi - cur,
                    buffer: vk::Handle::as_raw(buffer),
                    buffer_offset,
                    device_base,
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
                    gpu,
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
}

/// One range of a migration batch: `(start, len, to)`, page aligned, inside the title's address
/// space. `to` is `GttWriteCombined` / `GttCached` for a demotion, or `Kind::Vram` for a
/// compaction into denser existing VRAM chunks (`#194`, `#235`).
pub type MigrateRequest = (usize, u64, Kind);

/// Result of [`Memory::migrate_ranges`] / [`Memory::migrate_complete`] (`#235`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchStats {
    /// Totals over every slice the batch copied (a slice shared by aliases counts once).
    pub stats: MigrateStats,
    /// The requested `(start, len)` ranges that had at least one mapping moved.
    pub migrated: Vec<(usize, u64)>,
    /// Requested ranges refused on their own (a pool chunk straddling the range, a split that is
    /// not 64 KiB aligned, a mapping that crosses the range's edge); the batch went on without them.
    pub skipped: usize,
    /// Microseconds the caller waited on the copy's fence in [`Memory::migrate_complete`]
    /// (0 when the copy was already done, or nothing was copied).
    pub wait_us: u64,
}

/// A batch whose DMA copy is submitted and whose claim, frozen CPU views and destination slices
/// are held; [`Memory::migrate_complete`] waits for the copy, rebinds and retires (`#235`).
///
/// Must be completed (dropping it leaks the claim, so title ranges stay busy). One ticket may be
/// outstanding per batch; several tickets in flight need disjoint ranges and chunks.
#[must_use = "a submitted migration holds claims until `Memory::migrate_complete`"]
pub struct MigrationTicket {
    inner: Option<Box<Inflight>>,
    skipped: usize,
}

impl MigrationTicket {
    fn nothing(skipped: usize) -> Self {
        Self { inner: None, skipped }
    }

    /// Whether the batch copies nothing (no VRAM mapping in range, or no room to compact into):
    /// [`Memory::migrate_complete`] then returns at once.
    pub fn is_empty(&self) -> bool {
        self.inner.is_none()
    }

    /// Bytes the batch copies (`0` for an empty ticket).
    pub fn bytes(&self) -> u64 {
        self.inner.as_ref().map_or(0, |f| f.slices.iter().map(|s| s.len).sum())
    }
}

/// A validated batch: one destination, sorted disjoint `[start, end)` ranges.
struct Batch {
    to: Kind,
    /// `to == Kind::Vram`: compact into existing denser VRAM chunks (never a new BO).
    existing_only: bool,
    ranges: Vec<(usize, usize)>,
}

impl Batch {
    /// Pure validation (`#235`): every range page aligned and inside the address space, one
    /// destination for the whole batch, no two ranges overlapping. Sorted by start.
    fn check(reqs: &[MigrateRequest]) -> Result<Batch> {
        let Some(&(_, _, to)) = reqs.first() else {
            return Ok(Batch { to: Kind::Vram, existing_only: false, ranges: Vec::new() });
        };
        let mut ranges = Vec::with_capacity(reqs.len());
        for &(start, len, k) in reqs {
            Memory::check_range(start, len)?;
            if k != to {
                return Err(Error::Invalid("a migration batch has one destination kind (split demotions and compactions)"));
            }
            ranges.push((start, start + len as usize));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(Error::Invalid("migration batch ranges must not overlap"));
        }
        Ok(Batch { to, existing_only: to == Kind::Vram, ranges })
    }

    /// No claim on any range or on any VRAM chunk mapped inside one.
    fn free_in(&self, st: &State) -> bool {
        if !self.ranges.iter().all(|&(s, e)| st.range_free(s, e)) {
            return false;
        }
        let mut touched: Vec<u32> = Vec::new();
        for &(s, e) in &self.ranges {
            for (_, m) in st.maps.range(..e).rev().take_while(|(&ms, m)| ms + m.len as usize > s) {
                if st.chunks.get(&m.chunk).is_some_and(|c| c.kind == Kind::Vram) && !touched.contains(&m.chunk) {
                    touched.push(m.chunk);
                }
            }
        }
        touched.is_empty() || st.chunks_free(&touched)
    }
}

/// What planning produced, with the claim covering it.
struct Planned {
    claim: Option<Claim>,
    plan: Vec<PlannedMap>,
    slices: Vec<SliceKey>,
    pool_targets: HashMap<u32, (u64, usize, u64)>,
    seed_chunks: HashSet<u32>,
    copy_items: Vec<(SliceKey, vk::Buffer)>,
    /// The requested ranges that had a VRAM mapping.
    active: Vec<(usize, usize)>,
    skipped: usize,
}

/// A submitted batch (`MigrationTicket`'s payload).
struct Inflight {
    to: Kind,
    claim: Claim,
    plan: Vec<PlannedMap>,
    slices: Vec<SliceKey>,
    pool_targets: HashMap<u32, (u64, usize, u64)>,
    dest_plan: HashMap<SliceKey, DestAlloc>,
    active: Vec<(usize, usize)>,
    skipped: usize,
    /// The command pool, buffer and fence the copy was submitted with (back to the slot once waited).
    dma: DmaState,
    /// A compaction rebound at submit (`#235`): its stats, the CPU views still to move, and the gate
    /// its rebinds wait for on the GPU (opened by `migrate_complete`).
    early: Option<Early>,
}

/// What a compaction's GPU-ordered rebind left for `migrate_complete` (`#235`).
struct Early {
    stats: MigrateStats,
    cpu_remaps: Vec<CpuRemap>,
    gate: u64,
    /// The rebind stopped part way (the error goes to the caller once the gate is open).
    failed: Option<Error>,
}

/// A CPU view to move to its new slice: `(title start, len, new chunk's handle, offset in it, prot)`.
type CpuRemap = (usize, u64, os::OsHandle, u64, Prot);

impl Memory {
    /// Migrates every mapping inside the batch's ranges in one go (`#235`): plans and claims all of
    /// them together, records **one** DMA command buffer for every slice, submits it **once**,
    /// waits **once**, then rebinds and retires per range. Equivalent to
    /// [`Self::migrate_submit`] followed by [`Self::migrate_complete`]; use the two halves when the
    /// caller can do something else during the copy.
    ///
    /// `to` is `GttWriteCombined` / `GttCached` (demote), or `Kind::Vram` (compact into denser
    /// existing VRAM chunks); one batch has one `to`. Coarse non-pool mappings straddling a range
    /// edge are split at 64 KiB boundaries first. Ranges are processed as one union: aliases
    /// of a chunk slice shared by several ranges are copied once.
    pub fn migrate_ranges(&self, reqs: &[MigrateRequest]) -> Result<BatchStats> {
        let ticket = self.migrate_submit(reqs)?;
        self.migrate_complete(ticket)
    }

    /// First half of [`Self::migrate_ranges`] (`#235`): plan, claim, allocate the destinations,
    /// freeze the CPU views (`Prot::Read`) and submit the single DMA copy that waits (on the GPU)
    /// for the bind timeline and the reader timelines current *now*. Returns without waiting for
    /// the copy.
    ///
    /// INVARIANT (#235): the caller keeps the renderer quiescent (the `OP_UMEM_MIGRATE` pause) across this
    /// call so those timeline values include every submitted GPU write, and `vkQueueSubmit` on the
    /// DMA queue (the renderer's own queue when the device has no transfer-only family) is
    /// externally synchronised. Nothing in the batch is rebound or retired until
    /// [`Self::migrate_complete`]: the old slices stay bound, intact and readable meanwhile.
    pub fn migrate_submit(&self, reqs: &[MigrateRequest]) -> Result<MigrationTicket> {
        let batch = Batch::check(reqs)?;
        if batch.ranges.is_empty() {
            return Ok(MigrationTicket::nothing(0));
        }
        if !self.has_kind(batch.to) {
            return Err(Error::NoMemoryType(batch.to));
        }
        // INVARIANT (#235): everything is planned and claimed *before* anything is allocated, frozen or
        // submitted, so one batch is one claim, one command buffer and one fence however many ranges it has.
        let _send = self.send_after();
        let mut planned = self.plan_batch(&batch)?;
        let Some(claim) = planned.claim.take() else {
            return Ok(MigrationTicket::nothing(planned.skipped));
        };
        let submitted = self.submit_batch(batch.to, batch.existing_only, &planned);
        match submitted {
            Ok(Some((dest_plan, dma))) => {
                let mut inflight = Inflight {
                    to: batch.to,
                    claim,
                    plan: planned.plan,
                    slices: planned.slices,
                    pool_targets: planned.pool_targets,
                    dest_plan,
                    active: planned.active,
                    skipped: planned.skipped,
                    dma,
                    early: None,
                };
                // INVARIANT (#235): a compaction moves live buffers the GPU writes, so it is rebound *now*,
                // under the caller's renderer pause, with its sparse binds gated on the GPU behind the copy
                // and the CPU views' move (`gate_binds` / `open_gate` in `migrate_complete`): every later
                // submission waits for those binds (`bind_wait`), so no GPU write lands in an old slice
                // after the copy read it, and none lands in a new one before the copy wrote it or while
                // the title's CPU view still shows the old one. The caller may then end the pause before
                // the copy's wait, as for demotions.
                if batch.to == Kind::Vram {
                    let gate = self.gate_binds();
                    let (stats, cpu_remaps, failed) = {
                        let mut st = self.lock_state();
                        let mut stats = MigrateStats { bytes_migrated: 0, mappings_updated: inflight.plan.len(), cpu_remapped: 0 };
                        let mut cpu_remaps = Vec::new();
                        let r = self.rebind_locked(&mut st, inflight.to, &inflight.plan, &inflight.slices, &inflight.pool_targets, &inflight.dest_plan, &mut stats, &mut cpu_remaps);
                        (stats, cpu_remaps, r.err())
                    };
                    // The rebinds go out in a flush now (it waits for the gate on the GPU), so the
                    // renderer's next `bind_wait` cannot return before them.
                    self.flush_binds();
                    inflight.early = Some(Early { stats, cpu_remaps, gate, failed });
                }
                Ok(MigrationTicket { inner: Some(Box::new(inflight)), skipped: 0 })
            }
            other => {
                // Restore readable/writable protections on frozen CPU mappings before dropping the claim.
                for pm in &planned.plan {
                    if pm.cpu {
                        unsafe { let _ = os::protect_range(pm.start, pm.len as usize, pm.prot); }
                    }
                }
                let mut st = self.lock_state();
                self.unclaim(&mut st, claim);
                drop(st);
                other.map(|_| MigrationTicket::nothing(planned.skipped))
            }
        }
    }

    /// Second half of [`Self::migrate_ranges`] (`#235`): waits for the submitted copy, then
    /// rebinds every moved mapping (overwrite binds, `Lookup` records, CPU views) and only after
    /// those are queued retires the old slices through `DeadPiece` (`O5`/`O7`), and releases the
    /// claim. The wait is the only blocking step and holds no umem lock.
    ///
    /// INVARIANT (#235): between [`Self::migrate_submit`] and this call the GPU may still read the
    /// old slices (they are retired only here, behind the three timelines) but must not write them:
    /// a write submitted after the copy ran would be lost by the rebind. Demotions cover only ranges
    /// no GPU work writes (placed-texture sources, dead target backings); compactions were rebound at
    /// submit behind a GPU gate this call opens, so later GPU writes land in the new slices.
    pub fn migrate_complete(&self, ticket: MigrationTicket) -> Result<BatchStats> {
        let Some(inflight) = ticket.inner else {
            return Ok(BatchStats { skipped: ticket.skipped, ..BatchStats::default() });
        };
        let _send = self.send_after();
        let Inflight { to, claim, plan, slices, pool_targets, dest_plan, active, skipped, dma, early } = *inflight;
        // INVARIANT (#235): the one blocking step of a batch; no umem lock is held across it, and the
        // rebind (`commit_batch`) comes only after it, so a rebound range never shows a half-copied slice.
        let t_wait = std::time::Instant::now();
        let waited = unsafe { self.device.wait_for_fences(&[dma.fence], true, u64::MAX) };
        let wait_us = t_wait.elapsed().as_micros() as u64;
        let res = match (waited, early) {
            (waited, Some(early)) => {
                // Rebound at submit: the copy is done (or the device is lost); move the CPU views, retire
                // the old slices, then let the gated rebinds run.
                let Early { mut stats, cpu_remaps, gate, failed } = early;
                let moved = match waited {
                    Ok(()) => {
                        self.park_dma(dma);
                        // A rebind that stopped part way leaves some old slices bound: none is retired (leaked).
                        self.finish_cpu(&cpu_remaps, if failed.is_none() { &slices } else { &[] }, &mut stats)
                    }
                    Err(e) => Err(e.into()),
                };
                self.open_gate(gate);
                match (failed, moved) {
                    (Some(e), _) | (None, Err(e)) => Err(e),
                    (None, Ok(())) => Ok(stats),
                }
            }
            (Ok(()), None) => {
                self.park_dma(dma);
                self.commit_batch(to, &plan, &slices, &pool_targets, &dest_plan)
            }
            (Err(e), None) => {
                // The copy may still be running: its command pool and fence are leaked (`DmaState` has
                // no `Drop`), neither reset nor reused.
                let _ = dma;
                self.rollback_dest(&slices, &dest_plan);
                Err(e.into())
            }
        };
        if res.is_err() {
            for pm in &plan {
                if pm.cpu {
                    unsafe { let _ = os::protect_range(pm.start, pm.len as usize, pm.prot); }
                }
            }
        }
        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        drop(st);
        let stats = res?;
        let migrated = active
            .iter()
            .filter(|&&(s, e)| plan.iter().any(|pm| pm.start >= s && pm.start < e))
            .map(|&(s, e)| (s, (e - s) as u64))
            .collect();
        Ok(BatchStats { stats, migrated, skipped, wait_us })
    }

    /// Step 1 (`#235`): under the state lock, waits for every range and chunk to be unclaimed,
    /// seeds the batch from each range (splitting straddling mappings), expands to physical
    /// aliases and pool chunks, and claims the union.
    fn plan_batch(&self, batch: &Batch) -> Result<Planned> {
        let (to, existing_only) = (batch.to, batch.existing_only);
        let mut plan: Vec<PlannedMap> = Vec::new();
        let mut slices: Vec<SliceKey> = Vec::new();
        let mut pool_targets: HashMap<u32, (u64, usize, u64)> = HashMap::new();
        let mut seed_chunks: HashSet<u32> = HashSet::new();
        let mut active: Vec<(usize, usize)> = Vec::new();
        let mut skipped = 0usize;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| batch.free_in(st));

        let all_pool_chunks: HashSet<u32> = st
            .pools
            .values()
            .flat_map(|p| p.backing.iter().flatten().map(|&(c, _)| c))
            .collect();
        let mut seed_slices: HashSet<SliceKey> = HashSet::new();
        for &(start, end) in &batch.ranges {
            match self.seed_range(&mut st, start, end, &all_pool_chunks, to, existing_only) {
                Ok(Some((chunks, slices))) => {
                    seed_chunks.extend(chunks);
                    seed_slices.extend(slices);
                    active.push((start, end));
                }
                Ok(None) => {}
                // A range refused on its own is skipped; the rest of the batch goes on.
                Err(_) => skipped += 1,
            }
        }
        if seed_slices.is_empty() {
            return Ok(Planned {
                claim: None,
                plan,
                slices,
                pool_targets,
                seed_chunks,
                copy_items: Vec::new(),
                active,
                skipped,
            });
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
                            return Err(Error::Invalid("migrate_ranges encountered unaligned or busy alias slice"));
                        }
                        cuts.push(cut);
                    }
                    if m_end > s_end {
                        let cut = ms + (s_end - m.chunk_off) as usize;
                        if !(cut as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) || !st.range_free(ms, ms + m.len as usize) {
                            return Err(Error::Invalid("migrate_ranges encountered unaligned or busy alias slice"));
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
        for &(start, end) in &active {
            claim_ranges.insert(start, end);
        }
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
                    return Err(Error::Invalid("migrate_ranges encountered partially overlapping alias slice"));
                }
                claim_chunks.insert(m.chunk);
                claim_ranges.entry(ms).and_modify(|e| *e = (*e).max(ms + m.len as usize)).or_insert(ms + m.len as usize);
                plan.push(PlannedMap {
                    start: ms,
                    len: m.len,
                    cpu: m.cpu,
                    gpu: m.gpu,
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
            return Err(Error::Invalid("migrate_ranges alias range busy; retry"));
        }
        let copy_items: Vec<(SliceKey, vk::Buffer)> =
            slices.iter().map(|&sk| (sk, st.chunks[&sk.chunk].buffer)).collect();
        let claim = Some(st.claim(ranges_vec, chunks_vec));
        Ok(Planned { claim, plan, slices, pool_targets, seed_chunks, copy_items, active, skipped })
    }

    /// Seeds one requested range (`#235`): splits non-pool mappings straddling its edges at 64 KiB
    /// boundaries and returns the chunks and physical slices of its `Kind::Vram` mappings, or
    /// `None` when there is nothing to move (no VRAM mapping, or a compaction touching a pool
    /// chunk). An `Err` refuses this range only.
    fn seed_range(
        &self,
        st: &mut State,
        start: usize,
        end: usize,
        all_pool_chunks: &HashSet<u32>,
        to: Kind,
        existing_only: bool,
    ) -> Result<Option<(Vec<u32>, Vec<SliceKey>)>> {
        let len = (end - start) as u64;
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
                return Err(Error::Invalid("migrate_ranges cannot split pool chunk mapping"));
            }
            if !(start as u64).is_multiple_of(SPARSE_SPLIT_ALIGN) || !len.is_multiple_of(SPARSE_SPLIT_ALIGN) {
                return Err(Error::Invalid("migrate_ranges requires 64 KiB alignment to split mappings"));
            }
            let mut cuts = Vec::with_capacity(2);
            if ms < start {
                cuts.push(start);
            }
            if end < me {
                cuts.push(end);
            }
            self.split_mapping_locked(st, ms, &cuts)?;
        }

        // Collect initial mappings in `[start, end)` backed by `Kind::Vram`.
        let mut chunks: Vec<u32> = Vec::new();
        let mut slices: Vec<SliceKey> = Vec::new();
        for (&ms, m) in st.maps.range(..end).rev().take_while(|(&ms, m)| ms + m.len as usize > start) {
            let me = ms + m.len as usize;
            let Some(c) = st.chunks.get(&m.chunk) else { continue };
            if c.kind != Kind::Vram {
                continue;
            }
            if ms < start || me > end {
                return Err(Error::Invalid("migrate_ranges requires whole mapping alignment"));
            }
            chunks.push(m.chunk);
            slices.push(SliceKey { chunk: m.chunk, off: m.chunk_off, len: m.len });
        }
        if slices.is_empty() {
            return Ok(None);
        }
        if existing_only && to == Kind::Vram && chunks.iter().any(|cid| all_pool_chunks.contains(cid)) {
            return Ok(None);
        }
        Ok(Some((chunks, slices)))
    }

    /// Steps 2-4 (`#235`): allocates the destination slices, freezes CPU views, and submits the one
    /// DMA command buffer. `None`: nothing to copy (a compaction with no room in existing chunks).
    fn submit_batch(
        &self,
        to: Kind,
        existing_only: bool,
        planned: &Planned,
    ) -> Result<Option<(HashMap<SliceKey, DestAlloc>, DmaState)>> {
        let Some(dest_plan) = self.alloc_dest(to, existing_only, &planned.seed_chunks, &planned.slices, &planned.pool_targets)?
        else {
            return Ok(None);
        };

        // Step 3: Freeze any CPU-visible views (`Prot::Read`) before the copy is submitted.
        for pm in &planned.plan {
            if pm.cpu {
                if let Err(e) = unsafe { os::protect_range(pm.start, pm.len as usize, Prot::Read) } {
                    self.rollback_dest(&planned.slices, &dest_plan);
                    return Err(e);
                }
            }
        }

        // Step 4: one command buffer for every slice, submitted once waiting on binds & readers (GPU side).
        let copy_jobs: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = {
            let st = self.lock_state();
            planned
                .copy_items
                .iter()
                .map(|&(sk, src_buf)| {
                    let DestAlloc::Existing { chunk: dst_c, off: dst_off } = dest_plan[&sk] else {
                        unreachable!("dest_plan finalized above");
                    };
                    (src_buf, sk.off, st.chunks[&dst_c].buffer, dst_off, sk.len)
                })
                .collect()
        };
        match self.submit_migrate_dma(&copy_jobs) {
            Ok(dma) => Ok(Some((dest_plan, dma))),
            Err(e) => {
                self.rollback_dest(&planned.slices, &dest_plan);
                Err(e)
            }
        }
    }

    /// DMA command buffers submitted for migration batches so far: one per batch that copied
    /// anything, however many ranges it had (`#235`; tests and `VKB_LAT` diagnostics).
    pub fn migrate_submits(&self) -> u64 {
        self.migrate_submits.load(Relaxed)
    }

    /// Returns the destination slices carved for a batch that did not run (`rollback`).
    fn rollback_dest(&self, slices: &[SliceKey], dest_plan: &HashMap<SliceKey, DestAlloc>) {
        let mut st = self.lock_state();
        for sk in slices {
            if let Some(&DestAlloc::Existing { chunk: cid, off }) = dest_plan.get(sk) {
                if st.chunks.contains_key(&cid) {
                    unsafe { self.free_piece(&mut st, cid, off, sk.len) };
                }
            }
        }
    }

    /// Step 2: plans destination slices in `to`, creating chunks outside `Memory::state` as needed.
    /// `None`: `existing_only` and the slices do not fit existing chunks.
    fn alloc_dest(
        &self,
        to: Kind,
        existing_only: bool,
        exclude_chunks: &HashSet<u32>,
        slices: &[SliceKey],
        pool_targets: &HashMap<u32, (u64, usize, u64)>,
    ) -> Result<Option<HashMap<SliceKey, DestAlloc>>> {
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
                    return Ok(None);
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
        Ok(Some(dest_plan))
    }

    /// Step 5 (`#235`): atomically swaps metadata, sparse bindings and CPU views for every moved
    /// mapping, then buries the old slices (`O5`/`O7`).
    ///
    /// INVARIANT (#235): the old slices are buried *after* every overwrite bind is queued and every
    /// CPU view is remapped, never before, and never while the copy may still run: the caller waited
    /// the copy's fence first.
    fn commit_batch(
        &self,
        to: Kind,
        plan: &[PlannedMap],
        slices: &[SliceKey],
        pool_targets: &HashMap<u32, (u64, usize, u64)>,
        dest_plan: &HashMap<SliceKey, DestAlloc>,
    ) -> Result<MigrateStats> {
        let mut stats = MigrateStats { bytes_migrated: 0, mappings_updated: plan.len(), cpu_remapped: 0 };
        let mut cpu_remaps: Vec<CpuRemap> = Vec::new();
        let mut st = self.lock_state();
        self.rebind_locked(&mut st, to, plan, slices, pool_targets, dest_plan, &mut stats, &mut cpu_remaps)?;
        for &(at, mlen, ref handle, off, prot) in &cpu_remaps {
            unsafe { os::map_view(handle, off, mlen, at, prot)? };
            stats.cpu_remapped += 1;
        }
        drop(st);

        // INVARIANT (#235): retire old slices only after overwrite binds + CPU remaps are queued (`O5`),
        // and only here, after `migrate_complete` waited the copy's fence: never at submit.
        for &sk in slices {
            self.bury_piece(sk.chunk, sk.off, sk.len);
        }

        Ok(stats)
    }

    /// The second half of a compaction rebound at submit (`#235`): after its copy's fence, moves the
    /// CPU views under the state lock (the claim still holds the ranges), then retires the old slices
    /// (`O5`: their rebinds were queued at submit). The caller opens the gate after this.
    fn finish_cpu(&self, cpu_remaps: &[CpuRemap], slices: &[SliceKey], stats: &mut MigrateStats) -> Result<()> {
        let st = self.lock_state();
        let mut res = Ok(());
        for &(at, mlen, ref handle, off, prot) in cpu_remaps {
            match unsafe { os::map_view(handle, off, mlen, at, prot) } {
                Ok(_) => stats.cpu_remapped += 1,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        drop(st);
        for &sk in slices {
            self.bury_piece(sk.chunk, sk.off, sk.len);
        }
        res
    }

    /// The bookkeeping and GPU half of a rebind, under the state lock: extents, pool backing,
    /// mappings, lookup records, stale ranges and the overwrite binds; the CPU views to move go to
    /// `cpu_remaps` (`commit_batch` moves them at once, a compaction after its copy).
    #[allow(clippy::too_many_arguments)]
    fn rebind_locked(
        &self,
        st: &mut State,
        to: Kind,
        plan: &[PlannedMap],
        slices: &[SliceKey],
        pool_targets: &HashMap<u32, (u64, usize, u64)>,
        dest_plan: &HashMap<SliceKey, DestAlloc>,
        stats: &mut MigrateStats,
        cpu_remaps: &mut Vec<CpuRemap>,
    ) -> Result<()> {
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

        // Collect new handles + CPU remap targets under `st` while Claim holds `[start, end)`.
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
            let (new_da, new_mem, new_size, new_kind, new_mtype, new_handle, new_buf) = {
                let c = &st.chunks[&new_chunk];
                (c.device_address, c.memory, c.size, c.kind.index() as u64, c.mem_type, c.handle.clone(), c.buffer)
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
                    // An unbound (CPU-only space, #236) mapping's records follow its bytes to the new chunk's buffer.
                    let (buffer, buffer_offset, device_base) = if m.gpu {
                        let w = st_ref.windows[&w_idx];
                        (w.buffer, rec_start - (w_idx << WIN_SHIFT), w.da)
                    } else {
                        (new_buf, off, new_da)
                    };
                    let rd = RecordData {
                        start: rec_start,
                        len: rec_len,
                        buffer: vk::Handle::as_raw(buffer),
                        buffer_offset,
                        device_base,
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
            if pm.gpu {
                self.queue_bind(st, pm.start, pm.len, new_mem, new_chunk_off, true)?;
            }
            if pm.cpu {
                cpu_remaps.push((pm.start, pm.len, new_handle, new_chunk_off, pm.prot));
            }
        }
        for pm in plan.iter() {
            self.set_runs_before(st, pm.start);
            self.set_runs_before(st, pm.start + pm.len as usize);
        }
        self.map_gen.fetch_add(1, Release);
        Ok(())
    }

    /// Puts a waited-for DMA state back in the slot for the next batch (or frees it if the slot is
    /// taken by one created meanwhile).
    fn park_dma(&self, dma: DmaState) {
        let mut slot = crate::lockwait::lock(&self.migrate_dma).unwrap();
        if slot.is_none() {
            *slot = Some(dma);
        } else {
            drop(slot);
            unsafe { dma.destroy(&self.device) };
        }
    }

    /// Records the copies of `jobs` into one command buffer and submits it once, waiting on the
    /// GPU for the bind timeline and both reader timelines (`sync_values`). Does not wait for the
    /// fence: the returned [`DmaState`] owns it until [`Self::migrate_complete`] (`#235`).
    fn submit_migrate_dma(&self, jobs: &[(vk::Buffer, u64, vk::Buffer, u64, u64)]) -> Result<DmaState> {
        let taken = crate::lockwait::lock(&self.migrate_dma).unwrap().take();
        let dma = match taken {
            Some(d) => d,
            None => DmaState::create(self)?,
        };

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

        let recorded = unsafe {
            (|| -> Result<()> {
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
                self.migrate_submits.fetch_add(1, Relaxed);
                Ok(())
            })()
        };
        match recorded {
            Ok(()) => Ok(dma),
            Err(e) => {
                // Nothing was submitted (the failing call is before or is the submit): reusable.
                self.park_dma(dma);
                Err(e)
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    /// `#235`: batch validation is pure, sorted, and refuses what a union plan cannot take.
    #[test]
    fn batch_check_sorts_ranges_and_refuses_mixed_destinations_overlaps_and_misalignment_235() {
        let b = Batch::check(&[
            (0x4000_0000, MIB, Kind::GttWriteCombined),
            (0x1000_0000, 2 * MIB, Kind::GttWriteCombined),
        ])
        .unwrap();
        assert_eq!(b.to, Kind::GttWriteCombined);
        assert!(!b.existing_only);
        assert_eq!(b.ranges, vec![(0x1000_0000, 0x1000_0000 + 2 * MIB as usize), (0x4000_0000, 0x4000_0000 + MIB as usize)]);

        // Touching ranges are disjoint; one byte of overlap is not.
        assert!(Batch::check(&[(0x1000_0000, MIB, Kind::GttWriteCombined), (0x1000_0000 + MIB as usize, MIB, Kind::GttWriteCombined)]).is_ok());
        assert!(Batch::check(&[(0x1000_0000, MIB, Kind::GttWriteCombined), (0x1000_0000 + MIB as usize - 4096, MIB, Kind::GttWriteCombined)]).is_err());
        // One destination per batch: a compaction (`Vram`) cannot ride with a demotion.
        assert!(Batch::check(&[(0x1000_0000, MIB, Kind::GttWriteCombined), (0x2000_0000, MIB, Kind::Vram)]).is_err());
        // Page aligned, non-empty.
        assert!(Batch::check(&[(0x1000_0001, MIB, Kind::GttWriteCombined)]).is_err());
        assert!(Batch::check(&[(0x1000_0000, 0, Kind::GttWriteCombined)]).is_err());
    }

    #[test]
    fn batch_check_marks_vram_destination_as_compaction_and_empty_batch_as_nothing_235() {
        let c = Batch::check(&[(0x1000_0000, 4 * MIB, Kind::Vram)]).unwrap();
        assert!(c.existing_only, "`Kind::Vram` compacts into existing VRAM chunks, never a new BO");
        assert!(Batch::check(&[]).unwrap().ranges.is_empty());
    }

    #[test]
    fn migration_ticket_without_a_copy_reports_empty_and_zero_bytes_235() {
        let t = MigrationTicket::nothing(3);
        assert!(t.is_empty());
        assert_eq!(t.bytes(), 0);
        assert_eq!(t.skipped, 3);
    }
}

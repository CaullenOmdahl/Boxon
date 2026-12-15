//! Stable-SRV ReBAR VRAM shadow cache (`#312`, default-on `VKB_SRV_SHADOW`).
//!
//! # Ownership & threading
//! One [`SrvShadowCache`] per [`crate::VulkanBackend`], shared as an `Arc` with `descjob::Ctx` so
//! the descriptor helper thread (`vkback-desc`), inline descriptor jobs on `vkback-live`, the
//! recording workers (`BackendSnap`), and the renderer's invalidation hooks all see the same slab
//! and page state. Every field behind [`Inner`] is guarded by an `RwLock` (concurrent read hits
//! across descriptor/recording workers) plus lock-free atomic counters; the slab allocator inside
//! also serves the helper thread.
//!
//! # Dataflow
//! * A read-only SRV buffer view over purely `GttCached` title memory is copied once into a
//!   `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (ReBAR) slice; the descriptor gets the slice's
//!   device address while the stride table keeps the original guest VA
//!   (`// INVARIANT (#312)` in `descjob::Ctx::buf_view`).
//! * 64 KiB pages are fingerprinted by `umem::Memory::backing_of`; a CPU write, a GPU copy, or any
//!   other GPU write to a watched page evicts the entries that reference it.
//! * An evicted slice is not reusable until `serial + 64` (in-flight submissions are past it).
//!
//! # Switch
//! `VKB_SRV_SHADOW` unset, empty, or `1` enables the cache with a 1536 MiB default budget; `0`
//! disables it (zero allocation, no descriptor change); an integer `N >= 64` selects an `N` MiB
//! budget. Slab growth requires `>= clamp(cap / 4, 1 GiB, 3 GiB)` free VRAM and `<= 78%` VRAM
//! usage (`room_in_budget`), enables 2-hit admission on `<= 8 GiB` usable budgets, and evicts the
//! coldest slab when physical VRAM crosses `82%` (`#503`).
//!
//! # Obligations
//! `O77` in `docs/wiki/obligations.md`, `// INVARIANT (#312)` and `// INVARIANT (#503)` anchors at
//! the coupled sites.

#[path = "srvshadow_reclaim.rs"]
mod reclaim;
pub(crate) use reclaim::{VkAllocator, VramState};
#[cfg(test)]
pub(crate) use reclaim::{EMERGENCY_EVICT_VRAM_PCT, EVICT_VRAM_PCT, MIN_HEADROOM};

use crate::fx::{FxMap, FxSet};
use crate::texwatch::{GUARD_REQUESTS, PAGE, UNGUARD};
use ash::vk;
use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// A slab's size: allocated on demand, sub-allocated in 256-byte slices.
pub(crate) const SLAB_BYTES: u64 = 64 << 20;
/// Sub-allocation alignment: satisfies both `minStorageBufferOffsetAlignment` and
/// `minTexelBufferOffsetAlignment` on every Vulkan 1.3 device (both are at most 256).
pub(crate) const SLICE_ALIGN: u64 = 256;
/// An evicted slice is recycled only when the submission serial has advanced past this margin.
pub(crate) const RETIRE_SERIALS: u64 = 64;
/// Smallest SRV range worth mirroring.
pub(crate) const MIN_RANGE: u64 = 256;
/// Default ReBAR shadow cache budget when `VKB_SRV_SHADOW` is unset, empty, or `1` (`1536 MiB`).
pub(crate) const DEFAULT_BUDGET: u64 = 1536 << 20;
/// Largest SRV range mirrored (a single view's copy is bounded).
pub(crate) const MAX_RANGE: u64 = 32 << 20;
/// Per-present cold-miss mirroring byte budget (`8 MiB`, `#231`). One entry per present is always
/// permitted even if larger than this budget so large static SRVs up to `MAX_RANGE` are never starved.
// INVARIANT (#231): Pace cold-miss ReBAR mirroring per present so cutscene DirectStorage bursts
// never stall `vkback-desc` -> `vkback-submit` -> `umem` remap release for 100+ ms; steady-state
// working sets warm over the first few seconds and retain full ReBAR shadowing.
pub(crate) const COLD_BYTES_PER_PRESENT: u64 = 8 << 20;
/// Per-present cold-miss mirroring entry count budget (`128`, `#231`).
pub(crate) const COLD_COUNT_PER_PRESENT: u32 = 128;
/// VRAM that must stay free before a new slab is taken.
pub(crate) const HEADROOM: u64 = 3 << 30;
/// Maximum total VRAM usage percentage permitted for shadow slab growth (keeps >= 7% margin below
/// `residency::vram_high_pressure`'s 85% cliff so arena textures never spill to GTT).
pub(crate) const MAX_VRAM_PCT: u64 = 78;
/// Number of independent shards in immutable [`ReadSnap`] snapshots (#312).
pub(crate) const SNAP_SHARDS: usize = 64;
/// Virtual address bound covered by L2 atomic 64 KiB page exclusion bitsets (`128 GiB`).
pub(crate) const BITSET_LIMIT: u64 = 1u64 << 37;
const BITSET_PAGES: u64 = BITSET_LIMIT >> 16;
const BITSET_WORDS: usize = (BITSET_PAGES / 64) as usize;

/// Maximum slabs tracked in the lockless per-slab recency table (`64 * 64 MiB = 4 GiB`, `#503`).
const MAX_TRACKED_SLABS: usize = 64;

/// A slab-backed buffer: persistently mapped, its base device address cached.
#[derive(Clone, Copy)]
pub(crate) struct Slab {
    pub(crate) buf: vk::Buffer,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) ptr: usize,
    pub(crate) da: u64,
}

/// Creates and releases the ReBAR slabs. The real implementation holds a cloned `ash::Device`
/// (the helper thread has no `&VulkanBackend`); tests use an address-only fake.
pub(crate) trait SlabAllocator: Send + Sync {
    /// Allocates one mapped slab, or `None` when the device has no covering memory type left.
    fn alloc(&self, size: u64) -> Option<Slab>;
    /// Releases a previously allocated slab after its GPU fence has completed (`#503`).
    fn free(&self, slab: Slab);
}

/// The guest range `(addr, len)` identifying a mirrored buffer view.
type Key = (u64, u64);

#[inline]
fn shard_of(key: Key) -> usize {
    (((key.0 >> 12) ^ (key.1 >> 8)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

#[derive(Clone)]
struct MirroredEntry {
    id: u32,
    slab: u16,
    da: u64,
    p0: u64,
    b0: u64,
    p1: u64,
    b1: u64,
    alive: Arc<AtomicBool>,
}

/// Immutable 64-shard snapshot of active mirrored views only for lock-free worker lookups (#312).
pub(crate) struct ReadSnap {
    shards: [Arc<FxMap<Key, MirroredEntry>>; SNAP_SHARDS],
}

/// Stack-allocated per-batch mirror counters and deferred slot-ownership pairs (#312).
/// Keeping counters and slot updates on the caller stack avoids `cdylib` `__tls_get_addr@plt`
/// inside hot descriptor worker loops.
#[derive(Default)]
pub(crate) struct MirrorLocal {
    hits: u64,
    misses: u64,
    skip_len: u64,
    skip_kind: u64,
    skip_span: u64,
    skip_excl: u64,
    skip_read: u64,
    skip_alloc: u64,
    skip_paced: u64,
    slab_mask: u64,
    new_slots: Vec<(u32, u32)>,
}

struct Entry {
    id: u32,
    addr: u64,
    len: u64,
    slab: usize,
    off: u64,
    da: u64,
    /// Watched 64 KiB pages and their backing fingerprints (`backing_of(page)`).
    pages: Vec<u64>,
    backing: Vec<u64>,
    /// Cleared (`false`) under `Release` immediately on eviction for lockless `ReadSnap` readers.
    alive: Arc<AtomicBool>,
}

impl Entry {
    fn mirrored_entry(&self) -> MirroredEntry {
        let p0 = *self.pages.first().unwrap_or(&0);
        let b0 = *self.backing.first().unwrap_or(&0);
        let p1 = *self.pages.last().unwrap_or(&p0);
        let b1 = *self.backing.last().unwrap_or(&b0);
        MirroredEntry {
            id: self.id,
            slab: self.slab.min(u16::MAX as usize) as u16,
            da: self.da,
            p0,
            b0,
            p1,
            b1,
            alive: self.alive.clone(),
        }
    }
}

struct Free {
    slab: usize,
    off: u64,
    len: u64,
    retire_at: u64,
    /// Compute-queue timeline serial that must complete before reuse (`#264`; `0` when idle/off).
    retire_comp: u64,
}

#[derive(Default)]
struct Counters {
    cpu_inv: u64,
    gpu_copy_sync: u64,
    cold_filtered: u64,
    slabs_evicted: u64,
    slabs_freed: u64,
}

#[derive(Default)]
struct AtomicStats {
    hits: AtomicU64,
    misses: AtomicU64,
    skip_len: AtomicU64,
    skip_kind: AtomicU64,
    skip_span: AtomicU64,
    skip_excl: AtomicU64,
    skip_read: AtomicU64,
    skip_alloc: AtomicU64,
    skip_paced: AtomicU64,
}

struct Inner {
    budget: u64,
    /// The submission serial last set by the renderer (used to retire evicted slices); shared
    /// with the cache so `set_serial` never waits on a helper thread's mirror copy.
    serial: Arc<AtomicU64>,
    /// Title async-compute queue submission serial and completed counter (`#264`).
    compute_serial: Arc<AtomicU64>,
    compute_done: Arc<AtomicU64>,
    /// Shared flag signaling `ReadSnap` has pending shard updates to publish at the next batch.
    snap_dirty: Arc<AtomicBool>,
    /// Packed `(serial_bucket << 1) | has_room` cache for pre-read slab growth checks.
    room_probe: Arc<AtomicU64>,
    /// L2 atomic 64 KiB page bitset for permanent exclusions (`gpu_written` / `cpu_hot`) < 128 GiB.
    perm_excl_bits: Arc<[AtomicU64]>,
    /// L2 atomic 64 KiB page bitset for stamp exclusions (`desc_heaps` / `pins` / `targets`) < 128 GiB.
    dyn_excl_bits: Arc<[AtomicU64]>,
    /// Set whenever any exclusion page or heap lies at or above `BITSET_LIMIT`.
    high_excl: Arc<AtomicBool>,
    /// Shadow copy of `dyn_excl_bits` words so stamp updates write only changed words.
    dyn_prev: Vec<u64>,
    /// The allocator found no usable ReBAR slab: stop retrying (cleanly disabled mirroring).
    disabled: bool,
    slabs: Vec<Option<Slab>>,
    slab_bytes: u64,
    retiring_slabs: Vec<(u64, u64, Slab)>,
    has_retiring: Arc<AtomicBool>,
    admit_seen: FxSet<Key>,
    free: Vec<Free>,
    entries: FxMap<Key, Entry>,
    snap_shards: [Arc<FxMap<Key, MirroredEntry>>; SNAP_SHARDS],
    snap_pending: FxMap<Key, Option<MirroredEntry>>,
    current_snap: Arc<ReadSnap>,
    /// Monotonic invalidation generation bumped on CPU/GPU writes to fence lockless reads (#312).
    inv_gen: u64,
    /// Monotonic nonzero entry identifier assigned under `self.lock()` (#312).
    next_id: u32,
    /// Lockless per-slot mirror owner id (`slot < RAW_TWIN`), updated on hit and checked on eviction.
    slot_owner: Arc<[AtomicU32]>,
    /// Reverse index `entry.id -> bound slots` for targeted invalidation retries on eviction (#312).
    id_slots: FxMap<u32, Vec<u32>>,
    /// Guest page -> entries referencing it (the guard reference count).
    page_entries: FxMap<u64, Vec<Key>>,
    /// Backing page address -> entries (the dual lookup for pool-window writes/remaps).
    backing_pages: FxMap<u64, Vec<Key>>,
    /// Guest page -> number of entries referencing it.
    page_refs: FxMap<u64, u32>,
    /// A page already handed to `texwatch::UNGUARD` (emitted once).
    unguarded: FxSet<u64>,
    /// 64 KiB pages ever targeted by a GPU write; never mirrored again.
    gpu_written: FxSet<u64>,
    /// CPU-written pages, and how often (`cpu_hot` at `>= 2`).
    strikes: FxMap<u64, u32>,
    cpu_hot: FxSet<u64>,
    /// In-stream GPU copy updates per page (`gpu_copy_updates`).
    gpu_copy_updates: FxMap<u64, u32>,
    desc_heaps: Vec<(u64, u64)>,
    pin_pages: FxSet<u64>,
    target_pages: FxSet<u64>,
    pending_retry: Vec<u32>,
    bytes: u64,
    counters: Counters,
}

/// A copy from the guest range into a live mirror, as recorded in the same command buffer.
pub(crate) struct ShadowCopy {
    pub(crate) buf: vk::Buffer,
    /// Destination offset in the shadow slab buffer (`entry.off + entry_sub_off`).
    pub(crate) shadow_off: u64,
    /// Offset of the overlapping subrange inside the source guest copy range (`s.offset + src_sub_off`).
    pub(crate) sub_off: u64,
    pub(crate) len: u64,
}

/// Change-detection stamp for [`SrvShadowCache::sync_exclusions_if_changed`].
pub(crate) type ExclStamp = (usize, usize, usize, usize, u64);

/// The opt-in stable-SRV shadow cache.
pub(crate) struct SrvShadowCache {
    inner: RwLock<Inner>,
    /// Serializes 64 MiB Vulkan ReBAR slab allocations off `inner`'s write lock (#231).
    alloc_mu: Mutex<()>,
    alloc: Box<dyn SlabAllocator>,
    vram_state: Box<dyn Fn() -> Option<VramState> + Send + Sync>,
    has_retiring: Arc<AtomicBool>,
    admit_two_hit: AtomicBool,
    slab_last_serial: [AtomicU64; MAX_TRACKED_SLABS],
    excl_stamp: Mutex<ExclStamp>,
    snap_dirty: Arc<AtomicBool>,
    room_probe: Arc<AtomicU64>,
    perm_excl_bits: Arc<[AtomicU64]>,
    dyn_excl_bits: Arc<[AtomicU64]>,
    high_excl: Arc<AtomicBool>,
    slot_owner: Arc<[AtomicU32]>,
    serial: Arc<AtomicU64>,
    compute_serial: Arc<AtomicU64>,
    compute_done: Arc<AtomicU64>,
    /// Per-present cold-miss pacing counters reset by `begin_present()` (#231).
    frame_cold_bytes: AtomicU64,
    frame_cold_count: AtomicU32,
    stats: AtomicStats,
}

impl SrvShadowCache {
    /// INVARIANT (#362): on UMA (`is_uma`), `VKB_SRV_SHADOW` unset/empty disables mirroring; explicit overrides still work.
    pub(crate) fn budget_for_env_value(is_uma: bool, env_val: Option<&str>) -> Option<u64> {
        match env_val {
            Some(v) if is_uma && v.trim().is_empty() => None,
            Some(v) => Self::budget_value(v),
            None => (!is_uma).then_some(DEFAULT_BUDGET),
        }
    }

    pub(crate) fn budget_from_env_for(is_uma: bool) -> Option<u64> {
        let raw = crate::envc!("VKB_SRV_SHADOW").ok();
        let b = Self::budget_for_env_value(is_uma, raw);
        if is_uma && b.is_none() && raw.is_none_or(|v| v.trim().is_empty()) { crate::hotkey::log("srvshadow: disabled (UMA / integrated GPU)"); }
        b
    }

    /// `VKB_SRV_SHADOW` semantics: `0` off; unset/empty/`1` = `1536 MiB`; `N >= 64` = `N` MiB.
    pub(crate) fn budget_value(v: &str) -> Option<u64> {
        let v = v.trim();
        if v == "0" { return None; }
        if v.is_empty() || v == "1" { return Some(DEFAULT_BUDGET); }
        v.parse::<u64>().ok().filter(|&n| n >= 64).map(|n| n << 20)
    }

    /// Builds the cache from the switch and device (`is_uma` disables by default, `#362`).
    pub(crate) fn from_env_for(alloc: Option<Box<dyn SlabAllocator>>, num_slots: usize, is_uma: bool) -> Option<Arc<Self>> {
        let budget = Self::budget_from_env_for(is_uma)?;
        let alloc = alloc?;
        let vram_state: Box<dyn Fn() -> Option<VramState> + Send + Sync> = Box::new(|| {
            let m = crate::selfread::UMEM.get()?;
            let state = |b: umem::Budget| {
                let cap = if b.budget_ext { b.heap_budget } else { b.heap_size };
                let used = if b.budget_ext { b.heap_usage } else { b.held };
                Self::vram_state_from_pair(used, cap)
            };
            let s_vram = state(m.budget(umem::Kind::Vram));
            let b_phys = m.physical_line_budget();
            Some(if b_phys.budget_ext {
                let s_phys = state(b_phys);
                VramState {
                    room: s_vram.room.min(s_phys.room),
                    cap: s_vram.cap.min(s_phys.cap),
                    used_pct: s_vram.used_pct.max(s_phys.used_pct),
                }
            } else {
                s_vram
            })
        });
        Some(Arc::new(Self::new_with_slots(alloc, budget, vram_state, num_slots)))
    }

    #[cfg(test)]
    pub(crate) fn new(alloc: Box<dyn SlabAllocator>, budget: u64, vram_room: Box<dyn Fn() -> Option<u64> + Send + Sync>) -> Self {
        let vram_state: Box<dyn Fn() -> Option<VramState> + Send + Sync> =
            Box::new(move || vram_room().map(|room| VramState { room, cap: 16 << 30, used_pct: 0 }));
        Self::new_with_slots(alloc, budget, vram_state, 1024)
    }

    #[cfg(test)]
    pub(crate) fn new_with_vram_state(
        alloc: Box<dyn SlabAllocator>,
        budget: u64,
        vram_state: Box<dyn Fn() -> Option<VramState> + Send + Sync>,
    ) -> Self {
        Self::new_with_slots(alloc, budget, vram_state, 1024)
    }

    pub(crate) fn new_with_slots(
        alloc: Box<dyn SlabAllocator>,
        budget: u64,
        vram_state: Box<dyn Fn() -> Option<VramState> + Send + Sync>,
        num_slots: usize,
    ) -> Self {
        let serial = Arc::new(AtomicU64::new(0));
        let compute_serial = Arc::new(AtomicU64::new(0));
        let compute_done = Arc::new(AtomicU64::new(0));
        let snap_dirty = Arc::new(AtomicBool::new(false));
        let room_probe = Arc::new(AtomicU64::new(0));
        let has_retiring = Arc::new(AtomicBool::new(false));
        let initial_two_hit = vram_state().is_some_and(|st| st.cap <= reclaim::TWO_HIT_CAP_BYTES);
        let perm_excl_bits: Arc<[AtomicU64]> = std::iter::repeat_with(|| AtomicU64::new(0)).take(BITSET_WORDS).collect();
        let dyn_excl_bits: Arc<[AtomicU64]> = std::iter::repeat_with(|| AtomicU64::new(0)).take(BITSET_WORDS).collect();
        let high_excl = Arc::new(AtomicBool::new(false));
        let slot_owner: Arc<[AtomicU32]> = std::iter::repeat_with(|| AtomicU32::new(0)).take(num_slots).collect();
        let snap_shards: [Arc<FxMap<Key, MirroredEntry>>; SNAP_SHARDS] = std::array::from_fn(|_| Arc::new(FxMap::default()));
        let current_snap = Arc::new(ReadSnap { shards: snap_shards.clone() });
        Self {
            inner: RwLock::new(Inner {
                budget,
                serial: serial.clone(),
                compute_serial: compute_serial.clone(),
                compute_done: compute_done.clone(),
                snap_dirty: snap_dirty.clone(),
                room_probe: room_probe.clone(),
                perm_excl_bits: perm_excl_bits.clone(),
                dyn_excl_bits: dyn_excl_bits.clone(),
                high_excl: high_excl.clone(),
                dyn_prev: vec![0u64; BITSET_WORDS],
                disabled: false,
                slabs: vec![],
                slab_bytes: 0,
                retiring_slabs: vec![],
                has_retiring: has_retiring.clone(),
                admit_seen: FxSet::default(),
                free: vec![],
                entries: FxMap::default(),
                snap_shards,
                snap_pending: FxMap::default(),
                current_snap,
                inv_gen: 0,
                next_id: 1,
                slot_owner: slot_owner.clone(),
                id_slots: FxMap::default(),
                page_entries: FxMap::default(),
                backing_pages: FxMap::default(),
                page_refs: FxMap::default(),
                unguarded: FxSet::default(),
                gpu_written: FxSet::default(),
                strikes: FxMap::default(),
                cpu_hot: FxSet::default(),
                gpu_copy_updates: FxMap::default(),
                desc_heaps: vec![],
                pin_pages: FxSet::default(),
                target_pages: FxSet::default(),
                pending_retry: vec![],
                bytes: 0,
                counters: Counters::default(),
            }),
            alloc_mu: Mutex::new(()),
            alloc,
            vram_state,
            has_retiring,
            admit_two_hit: AtomicBool::new(initial_two_hit),
            slab_last_serial: std::array::from_fn(|_| AtomicU64::new(0)),
            excl_stamp: Mutex::new((usize::MAX, 0, 0, 0, 0)),
            snap_dirty,
            room_probe,
            perm_excl_bits,
            dyn_excl_bits,
            high_excl,
            slot_owner,
            serial,
            compute_serial,
            compute_done,
            frame_cold_bytes: AtomicU64::new(0),
            frame_cold_count: AtomicU32::new(0),
            stats: AtomicStats::default(),
        }
    }

    #[inline]
    fn record_slot_fast(&self, slot: u32, id: u32, local: &mut MirrorLocal) {
        if let Some(cell) = self.slot_owner.get(slot as usize) {
            if cell.load(Relaxed) != id {
                cell.store(id, Relaxed);
                local.new_slots.push((slot, id));
            }
        } else {
            local.new_slots.push((slot, id));
        }
    }

    fn bind_slot_locked(s: &mut Inner, slot: u32, id: u32) {
        let prev = if let Some(cell) = s.slot_owner.get(slot as usize) {
            let p = cell.load(Relaxed);
            if p == id {
                return;
            }
            cell.store(id, Relaxed);
            Some(p)
        } else {
            None
        };
        let owner = &s.slot_owner;
        let v = s.id_slots.entry(id).or_default();
        if v.len() >= 64 && v.len() == v.capacity() {
            v.retain(|&sl| owner.get(sl as usize).is_none_or(|a| a.load(Relaxed) == id));
            v.sort_unstable();
            v.dedup();
        }
        if prev.is_some() || !v.contains(&slot) {
            v.push(slot);
        }
    }

    fn next_entry_id(s: &mut Inner) -> u32 {
        loop {
            let id = s.next_id;
            s.next_id = s.next_id.wrapping_add(1).max(1);
            if !s.id_slots.contains_key(&id) {
                return id;
            }
        }
    }

    /// Flushes stack-local mirror stats and deferred `(slot, entry_id)` ownership pairs once per batch (#312).
    pub(crate) fn finish_local(&self, local: &mut MirrorLocal) {
        if local.hits != 0 {
            self.stats.hits.fetch_add(std::mem::take(&mut local.hits), Relaxed);
        }
        if local.misses != 0 {
            self.stats.misses.fetch_add(std::mem::take(&mut local.misses), Relaxed);
        }
        if local.skip_len != 0 {
            self.stats.skip_len.fetch_add(std::mem::take(&mut local.skip_len), Relaxed);
        }
        if local.skip_kind != 0 {
            self.stats.skip_kind.fetch_add(std::mem::take(&mut local.skip_kind), Relaxed);
        }
        if local.skip_span != 0 {
            self.stats.skip_span.fetch_add(std::mem::take(&mut local.skip_span), Relaxed);
        }
        if local.skip_excl != 0 {
            self.stats.skip_excl.fetch_add(std::mem::take(&mut local.skip_excl), Relaxed);
        }
        if local.skip_read != 0 {
            self.stats.skip_read.fetch_add(std::mem::take(&mut local.skip_read), Relaxed);
        }
        if local.skip_alloc != 0 {
            self.stats.skip_alloc.fetch_add(std::mem::take(&mut local.skip_alloc), Relaxed);
        }
        if local.skip_paced != 0 {
            self.stats.skip_paced.fetch_add(std::mem::take(&mut local.skip_paced), Relaxed);
        }
        let mut slab_mask = std::mem::take(&mut local.slab_mask);
        if slab_mask != 0 {
            let serial = self.serial.load(Relaxed);
            while slab_mask != 0 {
                let idx = slab_mask.trailing_zeros() as usize;
                self.slab_last_serial[idx].store(serial, Relaxed);
                slab_mask &= slab_mask - 1;
            }
        }
        if local.new_slots.is_empty() {
            return;
        }
        let mut guard = self.lock();
        let s = &mut *guard;
        for (slot, id) in local.new_slots.drain(..) {
            if s.slot_owner.get(slot as usize).is_some_and(|c| c.load(Relaxed) != id) {
                continue;
            }
            if let Some(v) = s.id_slots.get_mut(&id) {
                if v.len() >= 64 && v.len() == v.capacity() {
                    let owner = &s.slot_owner;
                    v.retain(|&sl| owner.get(sl as usize).is_none_or(|a| a.load(Relaxed) == id));
                    v.sort_unstable();
                    v.dedup();
                }
                v.push(slot);
            } else {
                if let Some(c) = s.slot_owner.get(slot as usize) {
                    let _ = c.compare_exchange(id, 0, Relaxed, Relaxed);
                }
                s.pending_retry.push(slot);
            }
        }
    }

    pub(crate) fn has_pending_snap(&self) -> bool {
        self.snap_dirty.load(Acquire)
    }

    pub(crate) fn current_snapshot(&self) -> Arc<ReadSnap> {
        self.read().current_snap.clone()
    }

    /// Commits pending shard updates into a new immutable [`ReadSnap`] for the next batch (#312).
    pub(crate) fn flush_snapshot(&self) -> Arc<ReadSnap> {
        let mut s = self.lock();
        if s.snap_pending.is_empty() {
            s.snap_dirty.store(false, Release);
            return s.current_snap.clone();
        }
        let pending = std::mem::take(&mut s.snap_pending);
        s.snap_dirty.store(false, Release);
        for (key, val) in pending {
            let sh = shard_of(key);
            let m = Arc::make_mut(&mut s.snap_shards[sh]);
            match val {
                Some(fv) => {
                    m.insert(key, fv);
                }
                None => {
                    m.remove(&key);
                }
            }
        }
        s.current_snap = Arc::new(ReadSnap { shards: s.snap_shards.clone() });
        s.current_snap.clone()
    }

    /// The renderer's current submission serial (`VulkanBackend::bump_serial`).
    pub(crate) fn set_serial(&self, serial: u64) {
        self.serial.store(serial, Relaxed);
    }

    /// The renderer's current title compute-queue submission serial (`#264`).
    pub(crate) fn set_compute_serial(&self, serial: u64) {
        self.compute_serial.store(serial, Release);
    }

    /// Highest completed counter observed on `VulkanBackend::compute_timeline` (`#264`).
    pub(crate) fn set_compute_done(&self, done: u64) {
        self.compute_done.store(done, Release);
    }

    /// Resets the per-present cold-miss mirroring pacing budget (`Live::present`, `#231`).
    pub(crate) fn begin_present(&self) {
        self.frame_cold_bytes.store(0, Relaxed);
        self.frame_cold_count.store(0, Relaxed);
    }

    /// Attempts to claim per-present cold-miss budget for `len` bytes. Always allows at least one
    /// entry per present so static SRVs larger than `COLD_BYTES_PER_PRESENT` are never starved.
    #[inline]
    fn try_take_cold_budget(&self, len: u64) -> bool {
        let count = self.frame_cold_count.load(Relaxed);
        let bytes = self.frame_cold_bytes.load(Relaxed);
        if count > 0 && (count >= COLD_COUNT_PER_PRESENT || bytes >= COLD_BYTES_PER_PRESENT) {
            return false;
        }
        let prev_count = self.frame_cold_count.fetch_add(1, Relaxed);
        let prev_bytes = self.frame_cold_bytes.fetch_add(len, Relaxed);
        if prev_count > 0 && (prev_count >= COLD_COUNT_PER_PRESENT || prev_bytes >= COLD_BYTES_PER_PRESENT) {
            self.frame_cold_count.fetch_sub(1, Relaxed);
            self.frame_cold_bytes.fetch_sub(len, Relaxed);
            return false;
        }
        true
    }

    #[cfg(test)]
    fn serial(&self) -> u64 {
        self.serial.load(Relaxed)
    }

    fn read(&self) -> RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn lock(&self) -> RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Descriptor heaps, hard/range pins, and targets are never mirrored: synced by
    /// `descjob::VulkanBackend::desc_ctx` only when `stamp` changes (#312).
    pub(crate) fn sync_exclusions_if_changed(
        &self,
        stamp: ExclStamp,
        build: impl FnOnce() -> (Vec<(u64, u64)>, Vec<u64>, Vec<u64>),
    ) {
        {
            let mut prev = self.excl_stamp.lock().unwrap_or_else(|e| e.into_inner());
            if *prev == stamp {
                return;
            }
            *prev = stamp;
        }
        let (heaps, pins, targets) = build();
        let mut tmp = vec![0u64; BITSET_WORDS];
        let mut any_high = false;
        let mark_page = |tmp: &mut [u64], any_high: &mut bool, p: u64| {
            let p_idx = p >> 16;
            if p_idx < BITSET_PAGES {
                tmp[(p_idx >> 6) as usize] |= 1u64 << (p_idx & 63);
            } else {
                *any_high = true;
            }
        };
        for &p in &pins {
            mark_page(&mut tmp, &mut any_high, p);
        }
        for &p in &targets {
            mark_page(&mut tmp, &mut any_high, p);
        }
        for &(hs, he) in &heaps {
            if hs >= he {
                continue;
            }
            if he > BITSET_LIMIT {
                any_high = true;
            }
            let capped_end = he.min(BITSET_LIMIT);
            if hs < capped_end {
                for p in Self::pages(hs, capped_end - hs) {
                    mark_page(&mut tmp, &mut any_high, p);
                }
            }
        }
        let mut s = self.lock();
        s.inv_gen = s.inv_gen.wrapping_add(1);
        for (w, &word) in tmp.iter().enumerate() {
            if word != s.dyn_prev[w] {
                s.dyn_excl_bits[w].store(word, Relaxed);
                s.dyn_prev[w] = word;
            }
        }
        if !any_high {
            any_high = s.gpu_written.iter().chain(s.cpu_hot.iter()).any(|&p| p >= BITSET_LIMIT);
        }
        s.high_excl.store(any_high, Relaxed);
        s.desc_heaps = heaps;
        s.pin_pages = pins.into_iter().collect();
        s.target_pages = targets.into_iter().collect();
        let mut evict_keys: Vec<Key> = Vec::new();
        if !s.page_entries.is_empty() {
            for (&p, keys) in &s.page_entries {
                let hit = s.pin_pages.contains(&p)
                    || s.target_pages.contains(&p)
                    || s.desc_heaps.iter().any(|&(hs, he)| p < he && hs < p.saturating_add(PAGE));
                if hit {
                    evict_keys.extend(keys.iter().copied());
                }
            }
        }
        evict_keys.sort_unstable();
        evict_keys.dedup();
        for key in evict_keys {
            Self::evict_locked(&mut s, key, false);
        }
    }

    #[inline]
    fn set_perm_bit(bits: &[AtomicU64], high: &AtomicBool, page: u64) {
        let p_idx = page >> 16;
        if p_idx < BITSET_PAGES {
            bits[(p_idx >> 6) as usize].fetch_or(1u64 << (p_idx & 63), Relaxed);
        } else {
            high.store(true, Relaxed);
        }
    }

    /// Lock-free L2 bitset check for `[addr, addr + len)` with `addr + len <= BITSET_LIMIT` and `len > 0`.
    #[inline]
    pub(crate) fn bitset_has_any(perm: &[AtomicU64], dyn_b: &[AtomicU64], addr: u64, len: u64) -> bool {
        let first_page = (addr >> 16) as usize;
        let last_page = ((addr + len - 1) >> 16) as usize;
        let w0 = first_page >> 6;
        let w1 = last_page >> 6;
        let lo_mask = u64::MAX << (first_page & 63);
        let hi_mask = u64::MAX >> (63 - (last_page & 63));
        if w0 == w1 {
            return ((perm[w0].load(Relaxed) | dyn_b[w0].load(Relaxed)) & (lo_mask & hi_mask)) != 0;
        }
        if ((perm[w0].load(Relaxed) | dyn_b[w0].load(Relaxed)) & lo_mask) != 0 {
            return true;
        }
        for w in (w0 + 1)..w1 {
            if (perm[w].load(Relaxed) | dyn_b[w].load(Relaxed)) != 0 {
                return true;
            }
        }
        ((perm[w1].load(Relaxed) | dyn_b[w1].load(Relaxed)) & hi_mask) != 0
    }

    /// The page a title address falls in (`64 KiB`).
    #[inline]
    pub(crate) fn page_of(addr: u64) -> u64 {
        addr & !(PAGE - 1)
    }

    /// `(entry_off, copy_off, len)` of the intersection between `entry` and `copy`, or `None` when
    /// disjoint (`#312`): `entry_off` is measured from `entry.0` (destination in the shadow slab)
    /// and `copy_off` is measured from `copy.0` (source offset in the copy command).
    pub(crate) fn overlap(entry: (u64, u64), copy: (u64, u64)) -> Option<(u64, u64, u64)> {
        let (ea, el) = entry;
        let (ca, cl) = copy;
        if el == 0 || cl == 0 {
            return None;
        }
        let (es, ee) = (ea, ea.saturating_add(el));
        let (cs, ce) = (ca, ca.saturating_add(cl));
        let s = es.max(cs);
        let e = ee.min(ce);
        (s < e).then_some((s - es, s - cs, e - s))
    }

    /// Maps a flat descriptor slot index to its guest slot address across `desc.view_heaps`
    /// (`(start, end, slot_base)`): `s + (index - base) * 32`.
    pub(crate) fn slot_addr(view_heaps: &[(u64, u64, u32)], index: u32) -> Option<u64> {
        for &(start, end, base) in view_heaps {
            if end < start.saturating_add(32) {
                continue;
            }
            let slots = ((end - start) / 32) as u32;
            if index >= base && index - base < slots {
                return Some(start + u64::from(index - base) * 32);
            }
        }
        None
    }

    /// The page-level exclusions a range must avoid before it is mirrored.
    fn excluded(inner: &Inner, pages: impl Iterator<Item = u64>) -> bool {
        for p in pages {
            if inner.gpu_written.contains(&p) || inner.cpu_hot.contains(&p) || inner.pin_pages.contains(&p) || inner.target_pages.contains(&p) {
                return true;
            }
        }
        false
    }

    fn overlaps_desc_heap(inner: &Inner, addr: u64, len: u64) -> bool {
        let first = addr & !(PAGE - 1);
        let last = addr.saturating_add(len.saturating_sub(1)) & !(PAGE - 1);
        let end = last.saturating_add(PAGE);
        inner.desc_heaps.iter().any(|&(s, e)| first < e && s < end)
    }

    /// The watched pages of `[addr, addr + len)`.
    fn pages(addr: u64, len: u64) -> impl Iterator<Item = u64> {
        let first = addr & !(PAGE - 1);
        let last = addr.saturating_add(len.saturating_sub(1)) & !(PAGE - 1);
        (first..=last).step_by(PAGE as usize)
    }

    fn backing_matches(m: &umem::Memory, addr: u64, len: u64, e: &Entry) -> bool {
        let first = Self::page_of(addr);
        let last = Self::page_of(addr + len - 1);
        match (e.pages.first(), e.backing.first(), e.pages.last(), e.backing.last()) {
            (Some(&p0), Some(&b0), Some(&p1), Some(&b1)) => {
                (m.backing_of(p0 as usize).map(|x| x.0) == Some(b0) && m.backing_of(p1 as usize).map(|x| x.0) == Some(b1))
                    || p0 == p1 && first == p0 && last == p1 && m.backing_of(p0 as usize).map(|x| x.0) == Some(b0)
            }
            _ => false,
        }
    }

    /// Mirrors `[addr, addr + len)` without a pre-fetched snapshot (convenience wrapper).
    #[allow(dead_code)]
    pub(crate) fn mirror(&self, m: &umem::Memory, addr: u64, len: u64, slot: u32) -> Option<u64> {
        let mut local = MirrorLocal::default();
        let r = self.mirror_with_snap(None, m, addr, len, slot, &mut local);
        self.finish_local(&mut local);
        r
    }

    /// Mirrors `[addr, addr + len)` when eligible and returns the shadow device address; `None`
    /// leaves the caller on `loc.device_address`. Called from `descjob::Ctx::buf_view` on the
    /// descriptor helper thread (`ReadSnap` + lockless `slot_owner` + L2 atomic exclusion bitsets
    /// avoid any `LOCK` instruction, TLS PLT lookup, or heap allocation on steady-state hits and rejections).
    // INVARIANT (#312): only read-only SRV storage/texel views over purely GttCached title memory
    // are mirrored; `VIEW_ADDRESSES` keeps the guest VA, only the `buf_blob` address changes.
    pub(crate) fn mirror_with_snap(
        &self,
        snap: Option<&ReadSnap>,
        m: &umem::Memory,
        addr: u64,
        len: u64,
        slot: u32,
        local: &mut MirrorLocal,
    ) -> Option<u64> {
        if addr == 0 || !(MIN_RANGE..=MAX_RANGE).contains(&len) {
            local.skip_len += 1;
            return None;
        }
        if addr.saturating_add(len) <= BITSET_LIMIT {
            if Self::bitset_has_any(&self.perm_excl_bits, &self.dyn_excl_bits, addr, len) {
                local.skip_excl += 1;
                return None;
            }
        } else if self.high_excl.load(Relaxed) {
            let r = self.read();
            if Self::overlaps_desc_heap(&r, addr, len) || Self::excluded(&r, Self::pages(addr, len)) {
                local.skip_excl += 1;
                return None;
            }
        }
        let key = (addr, len);
        if let Some(snap) = snap
            && let Some(e) = snap.shards[shard_of(key)].get(&key)
            && e.alive.load(Acquire)
            && m.backing_of(e.p0 as usize).map(|x| x.0) == Some(e.b0)
            && (e.p0 == e.p1 || m.backing_of(e.p1 as usize).map(|x| x.0) == Some(e.b1))
        {
            self.record_slot_fast(slot, e.id, local);
            local.slab_mask |= 1u64 << (e.slab as usize).min(MAX_TRACKED_SLABS - 1);
            local.hits += 1;
            return Some(e.da);
        }
        if !m.is_all_kind(addr as usize, len, umem::Kind::GttCached) {
            local.skip_kind += 1;
            return None;
        }
        self.mirror_slow(m, addr, len, slot, local)
    }

    #[cold]
    fn mirror_slow(&self, m: &umem::Memory, addr: u64, len: u64, slot: u32, local: &mut MirrorLocal) -> Option<u64> {
        enum LookupState {
            CheckWrite,
            Cold(u64),
        }
        let key = (addr, len);
        let state = {
            let r = self.read();
            if r.disabled {
                return None;
            }
            if let Some(e) = r.entries.get(&key) {
                if Self::backing_matches(m, addr, len, e) {
                    self.record_slot_fast(slot, e.id, local);
                    local.slab_mask |= 1u64 << e.slab.min(MAX_TRACKED_SLABS - 1);
                    local.hits += 1;
                    return Some(e.da);
                }
                LookupState::CheckWrite
            } else if Self::overlaps_desc_heap(&r, addr, len) || Self::excluded(&r, Self::pages(addr, len)) {
                local.skip_excl += 1;
                return None;
            } else {
                LookupState::Cold(r.inv_gen)
            }
        };
        let inv_gen = match state {
            LookupState::CheckWrite => {
                let mut s = self.lock();
                if s.disabled {
                    return None;
                }
                if let Some(e) = s.entries.get(&key) {
                    if Self::backing_matches(m, addr, len, e) {
                        let (da, id, slab) = (e.da, e.id, e.slab);
                        Self::bind_slot_locked(&mut s, slot, id);
                        local.slab_mask |= 1u64 << slab.min(MAX_TRACKED_SLABS - 1);
                        local.hits += 1;
                        return Some(da);
                    }
                    // Stale backing: evict immediately before attempting a lockless re-read so a
                    // subsequent read failure cannot leave a stale mirror in the map (#312).
                    Self::evict_locked(&mut s, key, false);
                }
                if Self::overlaps_desc_heap(&s, addr, len) || Self::excluded(&s, Self::pages(addr, len)) {
                    local.skip_excl += 1;
                    return None;
                }
                s.inv_gen
            }
            LookupState::Cold(g) => g,
        };
        // Handle backing mismatch or cold miss without holding the cache write lock across `umem`.
        let Some(loc) = m.locate_span(addr as usize, len) else {
            local.skip_span += 1;
            return None;
        };
        if loc.remaining < len {
            local.skip_span += 1;
            return None;
        }
        // Pre-read slab growth check: when no retired free slice exists and the slab budget or
        // VRAM headroom ceiling is reached, skip `m.read_backing` copies in O(1) (#312).
        {
            let r = self.read();
            let need = (len + SLICE_ALIGN - 1) & !(SLICE_ALIGN - 1);
            let serial = self.serial.load(Relaxed);
            let comp_done = self.compute_done.load(Acquire);
            let has_free = r.free.iter().any(|f| f.retire_at <= serial && f.retire_comp <= comp_done && f.len >= need);
            if !has_free {
                if r.disabled || r.slab_bytes.saturating_add(SLAB_BYTES) > r.budget {
                    local.skip_alloc += 1;
                    return None;
                }
                let bucket = (serial >> 4) + 1;
                let packed = self.room_probe.load(Relaxed);
                let has_room = if (packed >> 1) == bucket {
                    (packed & 1) != 0
                } else {
                    let ok = self.query_vram_state().is_some_and(|st| st.room >= SLAB_BYTES);
                    self.room_probe.store((bucket << 1) | u64::from(ok), Relaxed);
                    ok
                };
                if !has_room {
                    local.skip_alloc += 1;
                    return None;
                }
            }
        }
        // On <= 8 GiB usable budgets, require >= 2 touches before mirroring a cold SRV range (#503).
        if !self.admit_check(key) {
            return None;
        }
        // Pace cold-miss `read_backing` + ReBAR copies per present (#231) so cutscene streaming
        // bursts never stall `vkback-desc` -> `vkback-submit` -> `umem` remap release.
        if !self.try_take_cold_budget(len) {
            local.skip_paced += 1;
            return None;
        }
        let mut backing = Vec::new();
        for p in Self::pages(addr, len) {
            let Some((b, _)) = m.backing_of(p as usize) else {
                local.skip_span += 1;
                return None;
            };
            backing.push(b);
        }

        // Read directly from `umem`'s backing (`with_cached_mapping` -> `copy_from_wc`) into a
        // thread-local scratch buffer BEFORE taking the write lock or allocating a ReBAR slice:
        // works on Linux dma-buf PFN mappings (`process_vm_readv` returns `-EFAULT`) and GPU-only
        // pool spaces alike, and never leaks `Free` slices on failed reads.
        thread_local! {
            static STAGING: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        STAGING.with(|cell| {
            let mut staging = cell.borrow_mut();
            staging.resize(len as usize, 0);
            if m.read_backing(addr as usize, &mut staging[..len as usize]).is_err() {
                local.skip_read += 1;
                return None;
            }
            // INVARIANT (#231): Allocate the slice (and any new 64 MiB ReBAR slab) and perform the
            // PCIe ReBAR `copy_nonoverlapping` OUTSIDE `self.inner`'s write lock so `vkback-desc0..3`
            // and `vkback-live` (`title_written`, `flush_snapshot`) never serialize on slab ioctls or
            // multi-megabyte ReBAR copies.
            let serial = self.serial.load(Relaxed);
            let comp_done = self.compute_done.load(Acquire);
            let Some((slab, off, slab_ptr, slab_da)) = self.alloc_slice(len, serial) else {
                local.skip_alloc += 1;
                return None;
            };
            let need = (len + SLICE_ALIGN - 1) & !(SLICE_ALIGN - 1);
            if slab_ptr != 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(staging.as_ptr(), (slab_ptr as *mut u8).add(off as usize), len as usize);
                }
            }
            let da = slab_da + off;
            let mut s = self.lock();
            let slab_alive = s.slabs.get(slab).is_some_and(Option::is_some);
            if let Some(e) = s.entries.get(&key) {
                if Self::backing_matches(m, addr, len, e) {
                    let (existing_da, id, eslab) = (e.da, e.id, e.slab);
                    if slab_alive {
                        Self::push_free_coalesced(&mut s.free, slab, off, need, 0, 0, serial, comp_done);
                    }
                    Self::bind_slot_locked(&mut s, slot, id);
                    local.slab_mask |= 1u64 << eslab.min(MAX_TRACKED_SLABS - 1);
                    local.hits += 1;
                    return Some(existing_da);
                }
                Self::evict_locked(&mut s, key, false);
            }
            let first = Self::page_of(addr);
            let last = Self::page_of(addr + len - 1);
            let backing_ok = m.backing_of(first as usize).map(|x| x.0) == backing.first().copied()
                && m.backing_of(last as usize).map(|x| x.0) == backing.last().copied();
            if !backing_ok {
                if slab_alive {
                    Self::push_free_coalesced(&mut s.free, slab, off, need, 0, 0, serial, comp_done);
                }
                local.skip_span += 1;
                return None;
            }
            if !slab_alive
                || s.disabled
                || s.inv_gen != inv_gen
                || Self::overlaps_desc_heap(&s, addr, len)
                || Self::excluded(&s, Self::pages(addr, len))
            {
                if slab_alive {
                    Self::push_free_coalesced(&mut s.free, slab, off, need, 0, 0, serial, comp_done);
                }
                local.skip_excl += 1;
                return None;
            }
            let pages: Vec<u64> = Self::pages(addr, len).collect();
            let id = Self::next_entry_id(&mut s);
            let entry = Entry {
                id,
                addr,
                len,
                slab,
                off,
                da,
                pages,
                backing,
                alive: Arc::new(AtomicBool::new(true)),
            };
            let fv = entry.mirrored_entry();
            // Guards are requested once per page; a shared page is only unguarded at refcount 0.
            for (i, &p) in entry.pages.iter().enumerate() {
                s.page_entries.entry(p).or_default().push(key);
                *s.page_refs.entry(p).or_insert(0) += 1;
                if let Some(b) = entry.backing.get(i).copied() {
                    s.backing_pages.entry(b).or_default().push(key);
                }
                if s.page_entries.get(&p).is_some_and(|v| v.len() == 1) {
                    s.unguarded.remove(&p);
                    push_guard((p, PAGE));
                }
            }
            s.bytes += len;
            s.admit_seen.remove(&key);
            local.slab_mask |= 1u64 << slab.min(MAX_TRACKED_SLABS - 1);
            local.misses += 1;
            s.entries.insert(key, entry);
            Self::bind_slot_locked(&mut s, slot, id);
            s.snap_pending.insert(key, Some(fv));
            s.snap_dirty.store(true, Release);
            Some(da)
        })
    }

    fn take_free_locked(s: &mut Inner, need: u64, serial: u64, comp_done: u64) -> Option<(usize, u64, usize, u64)> {
        let i = s.free.iter().position(|f| {
            f.retire_at <= serial
                && f.retire_comp <= comp_done
                && f.len >= need
                && s.slabs.get(f.slab).is_some_and(Option::is_some)
        })?;
        let f = s.free.remove(i);
        if f.len > need {
            s.free.push(Free { slab: f.slab, off: f.off + need, len: f.len - need, retire_at: f.retire_at, retire_comp: f.retire_comp });
        }
        let slab = s.slabs[f.slab]?;
        Some((f.slab, f.off, slab.ptr, slab.da))
    }

    /// Reserves a 256-byte-aligned ReBAR slice, allocating a new `64 MiB` slab under `alloc_mu`
    /// (outside `self.inner`'s write lock) when no retired free slice fits (#231).
    fn alloc_slice(&self, len: u64, serial: u64) -> Option<(usize, u64, usize, u64)> {
        let need = (len + SLICE_ALIGN - 1) & !(SLICE_ALIGN - 1);
        let comp_done = self.compute_done.load(Acquire);
        {
            let mut s = self.lock();
            if let Some(hit) = Self::take_free_locked(&mut s, need, serial, comp_done) {
                return Some(hit);
            }
            if s.disabled || s.slab_bytes.saturating_add(SLAB_BYTES) > s.budget {
                return None;
            }
        }
        let _alloc_guard = self.alloc_mu.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut s = self.lock();
            if let Some(hit) = Self::take_free_locked(&mut s, need, serial, comp_done) {
                return Some(hit);
            }
            if s.disabled || s.slab_bytes.saturating_add(SLAB_BYTES) > s.budget {
                return None;
            }
        }
        // INVARIANT (#312, #503): never take a slab past `min(78% cap, cap - scaled_headroom)`;
        // an unknown figure disables growth.
        let Some(st) = self.query_vram_state() else {
            self.lock().disabled = true;
            return None;
        };
        if st.room < SLAB_BYTES {
            return None;
        }
        let Some(slab) = self.alloc.alloc(SLAB_BYTES) else {
            self.lock().disabled = true;
            return None;
        };
        let mut s = self.lock();
        s.room_probe.store(0, Relaxed);
        let idx = if let Some(empty) = s.slabs.iter().position(Option::is_none) {
            s.slabs[empty] = Some(slab);
            empty
        } else {
            s.slabs.push(Some(slab));
            s.slabs.len() - 1
        };
        self.slab_last_serial[idx.min(MAX_TRACKED_SLABS - 1)].store(serial, Relaxed);
        // INVARIANT (#312): slices are 256-byte aligned in device-address space too, so a slab whose
        // base is not 256-aligned starts its first slice at the next 256-byte boundary.
        let skip = (SLICE_ALIGN - slab.da % SLICE_ALIGN) % SLICE_ALIGN;
        s.slab_bytes += SLAB_BYTES;
        if s.disabled {
            if SLAB_BYTES > skip {
                s.free.push(Free { slab: idx, off: skip, len: SLAB_BYTES - skip, retire_at: 0, retire_comp: 0 });
            }
            return None;
        }
        if SLAB_BYTES > skip + need {
            s.free.push(Free { slab: idx, off: skip + need, len: SLAB_BYTES - skip - need, retire_at: 0, retire_comp: 0 });
        }
        (skip + need <= SLAB_BYTES).then_some((idx, skip, slab.ptr, slab.da))
    }

    #[allow(clippy::too_many_arguments)]
    fn push_free_coalesced(free: &mut Vec<Free>, slab: usize, mut off: u64, mut len: u64, retire_at: u64, retire_comp: u64, serial: u64, comp_done: u64) {
        if retire_at <= serial && retire_comp <= comp_done {
            let mut merged = true;
            while merged {
                merged = false;
                if let Some(i) = free.iter().position(|f| {
                    f.slab == slab
                        && f.retire_at <= serial
                        && f.retire_comp <= comp_done
                        && (f.off + f.len == off || off + len == f.off)
                }) {
                    let f = free.swap_remove(i);
                    off = off.min(f.off);
                    len += f.len;
                    merged = true;
                }
            }
        }
        free.push(Free { slab, off, len, retire_at, retire_comp });
    }

    /// Evicts one entry: its slots go to the retry list, its pages are unguarded at refcount 0, and
    /// its slice is retired for `serial + 64`.
    // INVARIANT (#312): never reuse an evicted VRAM shadow slice until in-flight GPU submissions
    // past `serial + 64` complete.
    fn evict_locked(s: &mut Inner, key: Key, cpu: bool) {
        let Some(e) = s.entries.remove(&key) else { return };
        e.alive.store(false, Release);
        s.snap_pending.insert(key, None);
        s.snap_dirty.store(true, Release);
        s.bytes = s.bytes.saturating_sub(e.len);
        for (i, &p) in e.pages.iter().enumerate() {
            if let Some(v) = s.page_entries.get_mut(&p) {
                v.retain(|k| *k != key);
                if v.is_empty() {
                    s.page_entries.remove(&p);
                }
            }
            if let Some(b) = e.backing.get(i).copied()
                && let Some(v) = s.backing_pages.get_mut(&b)
            {
                v.retain(|k| *k != key);
                if v.is_empty() {
                    s.backing_pages.remove(&b);
                }
            }
            if let Some(c) = s.page_refs.get_mut(&p) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    s.page_refs.remove(&p);
                    if s.unguarded.insert(p) {
                        push_guard((p, PAGE | UNGUARD));
                    }
                }
            }
        }
        if let Some(slots) = s.id_slots.remove(&e.id) {
            for slot in slots {
                if let Some(cell) = s.slot_owner.get(slot as usize) {
                    if cell.load(Relaxed) != e.id {
                        continue;
                    }
                    let _ = cell.compare_exchange(e.id, 0, Relaxed, Relaxed);
                }
                s.pending_retry.push(slot);
            }
        }
        let serial = s.serial.load(Relaxed);
        let retire_at = serial.saturating_add(RETIRE_SERIALS);
        let retire_comp = s.compute_serial.load(Acquire);
        let comp_done = s.compute_done.load(Acquire);
        Self::push_free_coalesced(&mut s.free, e.slab, e.off, (e.len + SLICE_ALIGN - 1) & !(SLICE_ALIGN - 1), retire_at, retire_comp, serial, comp_done);
        if cpu {
            s.counters.cpu_inv += 1;
        }
    }

    /// CPU/remap/DirectStorage writes: matched by title page **and** by backing page (the same dual
    /// lookup as `TexWatch::written`), striking pages and evicting every overlapping mirror.
    pub(crate) fn title_written(&self, ranges: &[(u64, u64)], backing: impl Fn(u64) -> Option<(u64, u64)>) -> usize {
        if ranges.is_empty() {
            return 0;
        }
        // INVARIANT (#231): Fast-path under shared read lock: skip already-`cpu_hot` pages with
        // no live entries, and advance contiguous `backing` spans without per-page `umem` lookups.
        let mut hits: Vec<(u64, Option<u64>)> = Vec::new();
        {
            let r = self.read();
            if r.page_entries.is_empty() && r.backing_pages.is_empty() && r.strikes.is_empty() {
                return 0;
            }
            let check_backing = !r.backing_pages.is_empty();
            for &(start, len) in ranges.iter().filter(|&&(_, l)| l != 0) {
                let (mut span_end, mut span_p, mut span_b) = (0u64, 0u64, 0u64);
                for p in Self::pages(start, len) {
                    let b_hit = check_backing.then(|| {
                        if p >= span_end {
                            span_end = backing(p).map_or(0, |(b, rem)| {
                                (span_p, span_b) = (p, b);
                                p.saturating_add(rem.max(PAGE) & !(PAGE - 1))
                            });
                        }
                        (p < span_end).then(|| span_b.wrapping_add(p - span_p)).filter(|b| r.backing_pages.contains_key(b))
                    }).flatten();
                    if b_hit.is_some() || r.page_entries.contains_key(&p) || (!r.cpu_hot.contains(&p) && r.strikes.contains_key(&p)) {
                        hits.push((p, b_hit));
                    }
                }
            }
        }
        if hits.is_empty() {
            return 0;
        }
        let mut s = self.lock();
        let before = s.counters.cpu_inv;
        let mut bumped = false;
        for (p, b_hit) in hits {
            let mut keys: Vec<Key> = Vec::new();
            if let Some(v) = s.page_entries.get(&p) {
                keys.extend(v.iter().copied());
            }
            if let Some(b) = b_hit
                && let Some(v) = s.backing_pages.get(&b)
            {
                keys.extend(v.iter().copied());
            }
            let watched = !keys.is_empty() || s.strikes.contains_key(&p) || s.cpu_hot.contains(&p);
            if !watched {
                continue;
            }
            if !bumped {
                s.inv_gen = s.inv_gen.wrapping_add(1);
                bumped = true;
            }
            keys.sort_unstable();
            keys.dedup();
            for key in keys {
                Self::evict_locked(&mut s, key, true);
            }
            let n = s.strikes.entry(p).or_insert(0);
            *n = n.saturating_add(1);
            if *n >= 2 && s.cpu_hot.insert(p) {
                Self::set_perm_bit(&s.perm_excl_bits, &s.high_excl, p);
                // Permanently hot: evict anything a later miss bound and unguard once.
                let keys: Vec<Key> = s.page_entries.get(&p).cloned().unwrap_or_default();
                for key in keys {
                    Self::evict_locked(&mut s, key, true);
                }
            }
        }
        s.counters.cpu_inv.saturating_sub(before) as usize
    }

    /// A GPU write (UAV, clear, label, query resolve, readback) marks every page and evicts the
    /// mirrors overlapping them, returning how many active entries were evicted.
    pub(crate) fn gpu_written(&self, addr: u64, len: u64) -> usize {
        if len == 0 {
            return 0;
        }
        {
            let r = self.read();
            if Self::pages(addr, len).all(|p| r.gpu_written.contains(&p) && !r.page_entries.contains_key(&p)) {
                return 0;
            }
        }
        let mut s = self.lock();
        let before = s.entries.len();
        let mut bumped = false;
        for p in Self::pages(addr, len) {
            let inserted = s.gpu_written.insert(p);
            if inserted {
                Self::set_perm_bit(&s.perm_excl_bits, &s.high_excl, p);
            }
            let keys: Vec<Key> = s.page_entries.get(&p).cloned().unwrap_or_default();
            if (inserted || !keys.is_empty()) && !bumped {
                s.inv_gen = s.inv_gen.wrapping_add(1);
                bumped = true;
            }
            for key in keys {
                Self::evict_locked(&mut s, key, false);
            }
        }
        before.saturating_sub(s.entries.len())
    }

    /// In-stream GPU `CopyBuffer`/`CopyMemory` into `[addr, addr + len)`: the mirrors overlapping
    /// it get an extra copy recorded in the same command buffer, so a same-`Execute` draw sees the
    /// new bytes. A page copied `>= 3` times is banned as dynamic and its mirror is evicted.
    pub(crate) fn gpu_copy(&self, addr: u64, len: u64) -> Vec<ShadowCopy> {
        if len == 0 {
            return vec![];
        }
        {
            let r = self.read();
            if r.entries.is_empty() || !Self::pages(addr, len).any(|p| r.page_entries.contains_key(&p)) {
                return vec![];
            }
        }
        let mut s = self.lock();
        let mut keys: Vec<Key> = Vec::new();
        for p in Self::pages(addr, len) {
            if let Some(v) = s.page_entries.get(&p) {
                keys.extend(v.iter().copied());
            }
        }
        if keys.is_empty() {
            return vec![];
        }
        s.inv_gen = s.inv_gen.wrapping_add(1);
        keys.sort_unstable();
        keys.dedup();
        let mut out = Vec::new();
        for key in keys {
            let Some((ea, el, slab, eoff, epages)) = s.entries.get(&key).map(|e| (e.addr, e.len, e.slab, e.off, e.pages.clone())) else { continue };
            let Some((entry_off, copy_off, sub_len)) = Self::overlap((ea, el), (addr, len)) else { continue };
            let mut ban = false;
            let first = (ea + entry_off) & !(PAGE - 1);
            let end = ea + entry_off + sub_len;
            for p in Self::pages(first, end.saturating_sub(first)) {
                let n = s.gpu_copy_updates.entry(p).or_insert(0);
                *n = n.saturating_add(1);
                if *n >= 3 {
                    ban = true;
                }
            }
            // The copy is recorded even on the ban: the slice is retired for `serial + 64`, so it
            // is still valid for this submission and the descriptor keeps fresh bytes until the
            // retry rewrites it at the next Execute.
            if let Some(slab_obj) = s.slabs.get(slab).and_then(|o| o.as_ref()) {
                out.push(ShadowCopy { buf: slab_obj.buf, shadow_off: eoff + entry_off, sub_off: copy_off, len: sub_len });
            }
            if ban {
                for p in epages {
                    if s.gpu_written.insert(p) {
                        Self::set_perm_bit(&s.perm_excl_bits, &s.high_excl, p);
                    }
                }
                Self::evict_locked(&mut s, key, false);
            }
        }
        s.counters.gpu_copy_sync += out.len() as u64;
        out
    }

    /// Slot indices whose descriptors must be written again (`Live::retry_slot_reads`).
    pub(crate) fn take_retry_slots(&self) -> Vec<u32> {
        let mut s = self.lock();
        let mut v = std::mem::take(&mut s.pending_retry);
        v.sort_unstable();
        v.dedup();
        v
    }
}

fn push_guard(r: (u64, u64)) {
    if let Ok(mut g) = GUARD_REQUESTS.lock() {
        g.push(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct FakeAlloc {
        next: AtomicU64,
        freed: Arc<AtomicU64>,
    }

    impl FakeAlloc {
        fn new() -> (Self, Arc<AtomicU64>) {
            let freed = Arc::new(AtomicU64::new(0));
            (Self { next: AtomicU64::new(0), freed: freed.clone() }, freed)
        }
    }

    impl SlabAllocator for FakeAlloc {
        fn alloc(&self, size: u64) -> Option<Slab> {
            let n = self.next.fetch_add(1, Ordering::Relaxed);
            let _ = size;
            Some(Slab { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: 0, da: 0x1000_0000 + n * 64 })
        }

        fn free(&self, _slab: Slab) {
            self.freed.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn cache(budget_mb: u64) -> SrvShadowCache {
        // Test slabs have ptr 0: the mirror path's copy is only reached through a real umem.
        let (a, _) = FakeAlloc::new();
        SrvShadowCache::new(Box::new(a), budget_mb << 20, Box::new(|| Some(u64::MAX)))
    }

    fn alloc(c: &SrvShadowCache, len: u64, serial: u64) -> Option<(usize, u64)> {
        c.alloc_slice(len, serial).map(|(slab, off, _, _)| (slab, off))
    }

    fn free(c: &SrvShadowCache, slab: usize, off: u64, len: u64, retire_at: u64) {
        c.lock().free.push(Free { slab, off, len, retire_at, retire_comp: 0 });
    }

    #[test]
    fn budget_switch_reads_only_64_and_up() {
        assert_eq!(SrvShadowCache::budget_value("0"), None);
        assert_eq!(SrvShadowCache::budget_value(""), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_value("   "), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_value("1"), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_value(" 1 "), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_value("64"), Some(64 << 20));
        assert_eq!(SrvShadowCache::budget_value("2048"), Some(2048 << 20));
        assert_eq!(SrvShadowCache::budget_value("63"), None, "2..=63 is not a budget and not the default");
        assert_eq!(SrvShadowCache::budget_value("junk"), None);
    }

    #[test]
    fn sub_allocations_are_256_aligned_and_fill_a_slab_then_another() {
        let c = cache(128);
        let (s0, o0) = alloc(&c, 256, 0).unwrap();
        let (s1, o1) = alloc(&c, 512, 0).unwrap();
        assert_eq!((s0, o0), (0, 0));
        assert_eq!((s1, o1), (0, 256));
        assert_eq!(o0 % SLICE_ALIGN, 0);
        assert_eq!(o1 % SLICE_ALIGN, 0);
        // A 60 MiB slice does not fit the remaining 64 MiB slab after the 768 used bytes.
        let (s2, o2) = alloc(&c, 60 << 20, 0).unwrap();
        assert_eq!(s2, 0);
        assert_eq!(o2 % SLICE_ALIGN, 0);
        let (s3, _) = alloc(&c, 8 << 20, 0).unwrap();
        assert_eq!(s3, 1, "a new 64 MiB slab is taken on demand");
    }

    #[test]
    fn a_retired_slice_is_not_reused_until_serial_64() {
        let c = cache(64);
        let (slab, off) = alloc(&c, SLAB_BYTES, 0).unwrap();
        free(&c, slab, off, SLAB_BYTES, RETIRE_SERIALS);
        assert!(alloc(&c, SLAB_BYTES, RETIRE_SERIALS - 1).is_none(), "the slab is full and the retired slice is not ready");
        let (slab2, off2) = alloc(&c, SLAB_BYTES, RETIRE_SERIALS).unwrap();
        assert_eq!((slab2, off2), (slab, off), "the retired slice is reused once serial >= retire_at");
    }

    #[test]
    fn evicted_slice_waits_for_compute_timeline_done_264() {
        let c = cache(64);
        c.set_serial(10);
        c.set_compute_serial(4);
        c.set_compute_done(2);
        let (slab, off) = alloc(&c, SLAB_BYTES, 10).unwrap();
        c.lock().free.push(Free { slab, off, len: SLAB_BYTES, retire_at: 10 + RETIRE_SERIALS, retire_comp: 4 });
        // Graphics reached retire_at, but compute_done is still 2 < 4: must not reuse.
        assert!(alloc(&c, SLAB_BYTES, 10 + RETIRE_SERIALS).is_none());
        // Once compute_done reaches 4, the slice becomes reusable even if compute_serial stops advancing.
        c.set_compute_done(4);
        let (slab2, off2) = alloc(&c, SLAB_BYTES, 10 + RETIRE_SERIALS).unwrap();
        assert_eq!((slab2, off2), (slab, off));
    }

    #[test]
    fn eviction_retires_at_serial_plus_64() {
        let c = cache(128);
        c.set_serial(10);
        let (slab, off, _, _) = c.alloc_slice(4096, 10).unwrap();
        let mut s = c.lock();
        let key = (0x1000u64 << 20, 4096u64);
        let id = SrvShadowCache::next_entry_id(&mut s);
        s.entries.insert(
            key,
            Entry {
                id,
                addr: key.0,
                len: key.1,
                slab,
                off,
                da: 0,
                pages: vec![],
                backing: vec![],
                alive: Arc::new(AtomicBool::new(true)),
            },
        );
        SrvShadowCache::bind_slot_locked(&mut s, 3, id);
        SrvShadowCache::evict_locked(&mut s, key, false);
        let f = s.free.iter().find(|f| f.slab == slab && f.off == off).unwrap();
        assert_eq!(f.retire_at, 10 + RETIRE_SERIALS);
        assert_eq!(s.pending_retry, vec![3]);
    }

    /// Test-only mirror of `mirror`'s page bookkeeping: an entry without a umem source.
    fn insert(c: &SrvShadowCache, addr: u64, len: u64, slot: u32, backing: &[u64]) {
        let serial = c.serial();
        let (slab, off, _, _) = c.alloc_slice(len, serial).unwrap();
        let mut s = c.lock();
        let key = (addr, len);
        let pages: Vec<u64> = SrvShadowCache::pages(addr, len).collect();
        for (i, &p) in pages.iter().enumerate() {
            s.page_entries.entry(p).or_default().push(key);
            *s.page_refs.entry(p).or_insert(0) += 1;
            if let Some(b) = backing.get(i).copied() {
                s.backing_pages.entry(b).or_default().push(key);
            }
            if s.page_entries.get(&p).is_some_and(|v| v.len() == 1) {
                push_guard((p, PAGE));
            }
        }
        s.bytes += len;
        let id = SrvShadowCache::next_entry_id(&mut s);
        let entry = Entry {
            id,
            addr,
            len,
            slab,
            off,
            da: 0,
            pages,
            backing: backing.to_vec(),
            alive: Arc::new(AtomicBool::new(true)),
        };
        let fv = entry.mirrored_entry();
        s.entries.insert(key, entry);
        SrvShadowCache::bind_slot_locked(&mut s, slot, id);
        s.snap_pending.insert(key, Some(fv));
        s.snap_dirty.store(true, Release);
    }

    fn drain_guards(pages: &[u64]) -> Vec<(u64, u64)> {
        let mut g = GUARD_REQUESTS.lock().unwrap();
        let (ours, rest): (Vec<_>, Vec<_>) = g.drain(..).partition(|r| pages.contains(&r.0));
        g.extend(rest);
        ours
    }

    #[test]
    fn two_strikes_ban_a_page_and_unguard_is_refcounted() {
        let base = 0x7fff_0000_0000u64;
        let pages = [base, base + PAGE];
        let _ = drain_guards(&pages);
        let c = cache(128);
        insert(&c, base, PAGE * 2, 1, &pages);
        let guards = drain_guards(&pages);
        assert_eq!(guards.len(), 2, "each watched page is guarded once");
        // One entry shares the first page with a later mirror: refcount 2.
        insert(&c, base, PAGE, 2, &[pages[0]]);
        let _ = drain_guards(&pages);
        let mut s = c.lock();
        let keys: Vec<Key> = s.page_entries.get(&base).unwrap().clone();
        assert_eq!(keys.len(), 2);
        SrvShadowCache::evict_locked(&mut s, keys[0], false);
        drop(s);
        let unguarded: Vec<_> = drain_guards(&pages).into_iter().filter(|r| r.0 == pages[0] && r.1 & UNGUARD != 0).collect();
        assert!(unguarded.is_empty(), "a shared page is not unguarded at refcount 1");
        let mut s = c.lock();
        let keys: Vec<Key> = s.page_entries.get(&base).unwrap().clone();
        SrvShadowCache::evict_locked(&mut s, keys[0], false);
        drop(s);
        let guards: Vec<_> = drain_guards(&pages).into_iter().filter(|r| r.0 == pages[0] && r.1 & UNGUARD != 0).collect();
        assert_eq!(guards, vec![(pages[0], PAGE | UNGUARD)], "the shared page unguards once at refcount 0");
        // Two CPU writes ban the page permanently; after the first eviction the second write still
        // strikes the watched page (strikes survive the entry) and bans it.
        insert(&c, base, PAGE, 5, &[pages[0]]);
        let _ = drain_guards(&pages);
        c.title_written(&[(pages[0], 4)], |_| None);
        assert!(c.lock().strikes.get(&pages[0]).copied().unwrap_or(0) >= 1);
        c.title_written(&[(pages[0], 4)], |_| None);
        assert!(c.lock().cpu_hot.contains(&pages[0]), "two strikes ban the page");
        let late: Vec<_> = drain_guards(&pages).into_iter().filter(|r| r.0 == pages[0] && r.1 & UNGUARD != 0).collect();
        assert!(late.is_empty(), "the page was already unguarded exactly once at refcount 0");
    }
    #[test]
    fn title_written_matches_by_backing_page_too() {
        let base = 0x7ffe_0000_0000u64;
        let backing = 0x9000_0000u64;
        let c = cache(128);
        insert(&c, base, PAGE, 7, &[backing]);
        let _ = drain_guards(&[base]);
        // A write through another view of the same physical page: title address elsewhere, same backing.
        let other = base + PAGE * 4;
        let n = c.title_written(&[(other, 4)], move |_| Some((backing, PAGE)));
        assert_eq!(n, 1, "the pool-window write evicts the mirror");
        assert!(c.lock().entries.is_empty());
    }

    #[test]
    fn slot_index_round_trips_through_view_heaps() {
        let heaps = [(0x1000u64, 0x1000 + 32 * 4, 0u32), (0x9000, 0x9000 + 32 * 2, 4u32)];
        assert_eq!(SrvShadowCache::slot_addr(&heaps, 0), Some(0x1000));
        assert_eq!(SrvShadowCache::slot_addr(&heaps, 3), Some(0x1000 + 3 * 32));
        assert_eq!(SrvShadowCache::slot_addr(&heaps, 4), Some(0x9000));
        assert_eq!(SrvShadowCache::slot_addr(&heaps, 5), Some(0x9000 + 32));
        assert_eq!(SrvShadowCache::slot_addr(&heaps, 6), None);
    }

    #[test]
    fn copy_overlap_slice_math_covers_left_right_interior_and_span() {
        let entry = (0x1000u64, 0x1000u64);
        assert_eq!(SrvShadowCache::overlap(entry, (0x0800, 0x1000)), Some((0, 0x0800, 0x0800)), "left overlap");
        assert_eq!(SrvShadowCache::overlap(entry, (0x1800, 0x1000)), Some((0x0800, 0, 0x0800)), "right overlap");
        assert_eq!(SrvShadowCache::overlap(entry, (0x1400, 0x200)), Some((0x400, 0, 0x200)), "interior");
        assert_eq!(SrvShadowCache::overlap(entry, (0x0000, 0x3000)), Some((0, 0x1000, 0x1000)), "copy spans the entry");
        assert_eq!(SrvShadowCache::overlap(entry, (0x2000, 0x10)), None);
        assert_eq!(SrvShadowCache::overlap(entry, (0x0f00, 0x100)), None);
    }

    #[test]
    fn gpu_copy_returns_the_overlapping_mirror_slice() {
        let base = 0x7ffd_0000_0000u64;
        let c = cache(128);
        insert(&c, base, 0x1000, 9, &[0x1234_0000]);
        let _ = drain_guards(&[base]);
        // Interior copy at base + 0x400: source starts at offset 0 of copy, destination at shadow_off 0x400.
        let out = c.gpu_copy(base + 0x400, 0x300);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].sub_off, 0);
        assert_eq!(out[0].len, 0x300);
        assert_eq!(out[0].shadow_off, 0x400);
        assert_eq!(c.lock().counters.gpu_copy_sync, 1);

        // Copy starting 0x200 before entry: source starts at sub_off=0x200, destination at shadow_off=0.
        let out2 = c.gpu_copy(base - 0x200, 0x500);
        assert_eq!(out2.len(), 1);
        assert_eq!(out2[0].sub_off, 0x200);
        assert_eq!(out2[0].len, 0x300);
        assert_eq!(out2[0].shadow_off, 0);
    }

    #[test]
    fn gpu_copy_three_times_evicts_and_bans_the_page() {
        let base = 0x7ffc_0000_0000u64;
        let c = cache(128);
        insert(&c, base, 0x1000, 9, &[0x2345_0000]);
        let _ = drain_guards(&[base]);
        assert_eq!(c.gpu_copy(base, 0x1000).len(), 1);
        assert_eq!(c.gpu_copy(base, 0x1000).len(), 1);
        assert_eq!(c.gpu_copy(base, 0x1000).len(), 1, "the banning copy is still recorded");
        assert!(c.lock().entries.is_empty());
        assert_eq!(c.lock().counters.gpu_copy_sync, 3);
        assert!(c.lock().gpu_written.contains(&base));
    }

    #[test]
    fn descriptor_job_stays_48_bytes() {
        assert_eq!(std::mem::size_of::<crate::descjob::Job>(), 48);
    }

    #[test]
    fn sync_exclusions_if_changed_skips_matching_stamp_and_checks_page_aligned_heap() {
        let c = cache(128);
        let mut builds = 0;
        let stamp1 = (1, 0, 1, 1, 0x1000_0000);
        c.sync_exclusions_if_changed(stamp1, || {
            builds += 1;
            (vec![(0x1000_0000, 0x1000_1000)], vec![0x2000_0000], vec![0x3000_0000])
        });
        c.sync_exclusions_if_changed(stamp1, || {
            builds += 1;
            (vec![], vec![], vec![])
        });
        assert_eq!(builds, 1, "identical stamp must skip rebuilding exclusions");
        let s = c.lock();
        assert!(SrvShadowCache::overlaps_desc_heap(&s, 0x1000_8000, 256), "same 64 KiB page as heap must be excluded");
        assert!(!SrvShadowCache::overlaps_desc_heap(&s, 0x1001_0000, 256));
    }

    #[test]
    fn unwatched_gpu_copy_and_repeat_gpu_written_leave_inv_gen_untouched() {
        let c = cache(128);
        assert_eq!(c.read().inv_gen, 0);
        // No active entries: gpu_copy takes the read fast path without bumping inv_gen.
        assert!(c.gpu_copy(0x4000_0000, 4096).is_empty());
        assert_eq!(c.read().inv_gen, 0);

        // With an active entry on a disjoint page, unwatched gpu_copy still leaves inv_gen intact.
        insert(&c, 0x7ffb_0000_0000, 0x1000, 1, &[0x3456_0000]);
        let _ = drain_guards(&[0x7ffb_0000_0000]);
        assert!(c.gpu_copy(0x4000_0000, 4096).is_empty());
        assert_eq!(c.read().inv_gen, 0);

        // First gpu_written on an address bumps inv_gen once; repeating it hits the read fast path.
        assert_eq!(c.gpu_written(0x4000_0000, 4096), 0);
        assert_eq!(c.read().inv_gen, 1);
        assert_eq!(c.gpu_written(0x4000_0000, 4096), 0);
        assert_eq!(c.read().inv_gen, 1);
    }

    #[test]
    fn read_snap_serves_mirrored_hit_and_observes_atomic_eviction_immediately() {
        let base = 0x7ffa_0000_0000u64;
        let base2 = 0x7ff9_0000_0000u64;
        let c = cache(128);
        insert(&c, base, 0x1000, 42, &[0x4567_0000]);
        let _ = drain_guards(&[base]);
        assert!(c.has_pending_snap());
        let snap = c.flush_snapshot();
        assert!(!c.has_pending_snap());

        let key = (base, 0x1000);
        let Some(MirroredEntry { id, alive, .. }) = snap.shards[shard_of(key)].get(&key) else {
            panic!("expected MirroredEntry in ReadSnap");
        };
        let id = *id;
        assert!(alive.load(Acquire));
        assert_eq!(c.slot_owner[42].load(Relaxed), id);
        assert_eq!(c.slot_owner[99].load(Relaxed), 0);

        // Lockless ring-buffer slot hit updates `slot_owner[99]` and buffers `(99, id)` in `local`
        // without touching the entry lock; `finish_local` registers slot 99 under `id_slots[id]`.
        let mut local = MirrorLocal::default();
        c.record_slot_fast(99, id, &mut local);
        assert_eq!(local.new_slots, vec![(99, id)]);
        c.finish_local(&mut local);
        assert_eq!(c.slot_owner[99].load(Relaxed), id);
        assert!(c.read().id_slots.get(&id).is_some_and(|v| v.contains(&42) && v.contains(&99)));

        // Ring-buffer overwrite: another mirror takes over slot 42 before key 1 evicts.
        insert(&c, base2, 0x1000, 42, &[0x5678_0000]);
        let _ = drain_guards(&[base2]);

        // Evict via CPU write without flushing a new snapshot: the old ReadSnap's AtomicBool flips
        // immediately, slot 42 is skipped (now owned by mirror 2), and only slot 99 queues for retry.
        assert_eq!(c.title_written(&[(base, 4)], |_| None), 1);
        assert!(!alive.load(Acquire), "eviction must invalidate active ReadSnap entries immediately");
        assert_eq!(c.take_retry_slots(), vec![99]);
    }

    #[test]
    fn room_in_budget_enforces_both_3gib_headroom_and_78pct_high_pressure_guard() {
        let rx6800_cap = 14_164u64 << 20;
        let max_78_cap = rx6800_cap * MAX_VRAM_PCT / 100;
        assert!(max_78_cap < rx6800_cap * 85 / 100, "78% ceiling stays well below 85% high pressure");
        assert_eq!(SrvShadowCache::room_in_budget(0, rx6800_cap), max_78_cap);
        assert_eq!(SrvShadowCache::room_in_budget(max_78_cap - SLAB_BYTES, rx6800_cap), SLAB_BYTES);
        assert_eq!(SrvShadowCache::room_in_budget(max_78_cap, rx6800_cap), 0);

        // On a 16 GiB heap, 78% (12,779 MiB) vs 3 GiB headroom (13,312 MiB) picks the tighter 78%.
        let cap16 = 16_384u64 << 20;
        assert_eq!(SrvShadowCache::room_in_budget(0, cap16), cap16 * MAX_VRAM_PCT / 100);
    }

    #[test]
    fn bitset_has_any_covers_single_word_cross_word_and_multi_word_ranges() {
        let perm: Vec<AtomicU64> = std::iter::repeat_with(|| AtomicU64::new(0)).take(BITSET_WORDS).collect();
        let dyn_b: Vec<AtomicU64> = std::iter::repeat_with(|| AtomicU64::new(0)).take(BITSET_WORDS).collect();
        let high = AtomicBool::new(false);

        assert!(!SrvShadowCache::bitset_has_any(&perm, &dyn_b, 0x1000_0000, PAGE));

        // Page 63 (word 0, bit 63) in perm_excl_bits.
        SrvShadowCache::set_perm_bit(&perm, &high, 63 * PAGE);
        assert!(!high.load(Relaxed));
        assert!(SrvShadowCache::bitset_has_any(&perm, &dyn_b, 63 * PAGE, 256));
        assert!(!SrvShadowCache::bitset_has_any(&perm, &dyn_b, 62 * PAGE, PAGE));
        assert!(!SrvShadowCache::bitset_has_any(&perm, &dyn_b, 64 * PAGE, PAGE));
        // Cross-word query 63..=64 catches page 63.
        assert!(SrvShadowCache::bitset_has_any(&perm, &dyn_b, 63 * PAGE, 2 * PAGE));

        // Middle word check: page 65 (word 1, bit 1) in dyn_b, query spans 0..=129 (words 0..=2).
        dyn_b[1].store(1 << 1, Relaxed);
        assert!(SrvShadowCache::bitset_has_any(&perm, &dyn_b, 0, 129 * PAGE));
        assert!(!SrvShadowCache::bitset_has_any(&perm, &dyn_b, 64 * PAGE, PAGE));
        assert!(SrvShadowCache::bitset_has_any(&perm, &dyn_b, 65 * PAGE, 512));

        // High address >= BITSET_LIMIT flips high_excl instead of indexing past BITSET_WORDS.
        SrvShadowCache::set_perm_bit(&perm, &high, BITSET_LIMIT);
        assert!(high.load(Relaxed));
    }

    #[test]
    fn cold_miss_pacing_caps_count_and_bytes_per_present_without_starving_large_srvs_231() {
        let c = cache(128);
        // Count cap: allows `COLD_COUNT_PER_PRESENT` small entries, then refuses until `begin_present`.
        for _ in 0..COLD_COUNT_PER_PRESENT {
            assert!(c.try_take_cold_budget(256));
        }
        assert!(!c.try_take_cold_budget(256));
        c.begin_present();
        assert!(c.try_take_cold_budget(256));

        // Byte cap: fills up to `COLD_BYTES_PER_PRESENT` across entries, then refuses.
        c.begin_present();
        assert!(c.try_take_cold_budget(COLD_BYTES_PER_PRESENT / 2));
        assert!(c.try_take_cold_budget(COLD_BYTES_PER_PRESENT / 2));
        assert!(!c.try_take_cold_budget(256));

        // Large single SRV (> `COLD_BYTES_PER_PRESENT`) is always allowed as the first entry of a present.
        c.begin_present();
        assert!(c.try_take_cold_budget(COLD_BYTES_PER_PRESENT * 2));
        assert!(!c.try_take_cold_budget(256));
    }

    #[test]
    fn alloc_slice_does_not_hold_inner_write_lock_across_slab_allocation_231() {
        struct ReaderCheckAlloc {
            cache: std::sync::OnceLock<Arc<SrvShadowCache>>,
            saw_read_ok: Arc<AtomicBool>,
        }
        impl SlabAllocator for ReaderCheckAlloc {
            fn alloc(&self, _size: u64) -> Option<Slab> {
                if let Some(c) = self.cache.get() {
                    let ok = c.inner.try_read().is_ok();
                    self.saw_read_ok.store(ok, Ordering::Relaxed);
                }
                Some(Slab { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: 0, da: 0x2000_0000 })
            }
            fn free(&self, _slab: Slab) {}
        }
        let saw_read_ok = Arc::new(AtomicBool::new(false));
        let slot = Arc::new(ReaderCheckAlloc { cache: std::sync::OnceLock::new(), saw_read_ok: saw_read_ok.clone() });
        struct Wrap(Arc<ReaderCheckAlloc>);
        impl SlabAllocator for Wrap {
            fn alloc(&self, size: u64) -> Option<Slab> {
                self.0.alloc(size)
            }
            fn free(&self, _slab: Slab) {}
        }
        let c = Arc::new(SrvShadowCache::new(Box::new(Wrap(slot.clone())), 128 << 20, Box::new(|| Some(u64::MAX))));
        let _ = slot.cache.set(c.clone());
        assert!(c.alloc_slice(4096, 0).is_some());
        assert!(saw_read_ok.load(Ordering::Relaxed), "SlabAllocator::alloc must run outside inner write lock");
    }

    #[test]
    fn title_written_fast_path_skips_write_lock_for_unrelated_ranges_231() {
        let c = cache(128);
        let base = 0x7000_0000;
        insert(&c, base, 0x1000, 7, &[0x9999_0000]);
        let _ = drain_guards(&[base]);

        // Hold a shared read guard across `title_written` on an unrelated range: if `title_written`
        // attempted to acquire `self.inner.write()` unconditionally, this would deadlock.
        let _r = c.read();
        assert_eq!(c.title_written(&[(base + 0x10_0000, PAGE)], |_| Some((0x8888_0000, PAGE))), 0);
        drop(_r);

        // Overlapping range still evicts cleanly.
        assert_eq!(c.title_written(&[(base, 4)], |_| None), 1);
    }

    #[test]
    fn title_written_skips_write_lock_for_cpu_hot_and_advances_contiguous_backing_spans_231() {
        let c = cache(128);
        let base = 0x7100_0000u64;
        // Strike 1 evicts the mirror; strike 2 promotes the page to `cpu_hot`.
        insert(&c, base, 0x1000, 1, &[0xaaa0_0000]);
        let _ = drain_guards(&[base]);
        assert_eq!(c.title_written(&[(base, PAGE)], |_| None), 1);
        assert_eq!(c.title_written(&[(base, PAGE)], |_| None), 0);
        assert!(c.read().cpu_hot.contains(&base));
        let gen_after_hot = c.read().inv_gen;

        // Subsequent writes to an already-`cpu_hot` page with no live entries must stay on the
        // read lock (no write-lock deadlock while `_r` is held, and no `inv_gen` bump).
        let _r = c.read();
        assert_eq!(c.title_written(&[(base, PAGE)], |_| None), 0);
        assert_eq!(c.read().inv_gen, gen_after_hot);
        drop(_r);

        // Multi-page contiguous backing span: `backing()` is called once for all 4 pages, and
        // a mirror whose backing lives on the 3rd page of the span is still evicted.
        let alias_va = 0x7200_0000u64;
        let mirror_va = 0x7300_0000u64;
        let backing_base = 0xbbb0_0000u64;
        insert(&c, mirror_va, 0x1000, 2, &[backing_base + 2 * PAGE]);
        let _ = drain_guards(&[mirror_va]);
        let calls = std::cell::Cell::new(0usize);
        let evicted = c.title_written(&[(alias_va, 4 * PAGE)], |a| {
            calls.set(calls.get() + 1);
            assert_eq!(a, alias_va, "contiguous 4-page span must query backing once at span start");
            Some((backing_base, 4 * PAGE))
        });
        assert_eq!(calls.get(), 1);
        assert_eq!(evicted, 1);
    }

    /// `#362`: `SrvShadowCache` defaults off on UMA / integrated APUs (no PCIe bus to cross) while
    /// still honoring explicit `VKB_SRV_SHADOW` overrides and staying default-on for discrete GPUs.
    #[test]
    fn srv_shadow_defaults_off_on_uma_and_on_for_discrete_362() {
        // Discrete GPU: default-on when unset or empty, honors explicit overrides.
        assert_eq!(SrvShadowCache::budget_for_env_value(false, None), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_for_env_value(false, Some("")), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_for_env_value(false, Some("0")), None);
        assert_eq!(SrvShadowCache::budget_for_env_value(false, Some("1")), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_for_env_value(false, Some("512")), Some(512 << 20));

        // UMA / integrated APU: default-off when unset or empty, honors explicit overrides.
        assert_eq!(SrvShadowCache::budget_for_env_value(true, None), None);
        assert_eq!(SrvShadowCache::budget_for_env_value(true, Some("")), None);
        assert_eq!(SrvShadowCache::budget_for_env_value(true, Some("  ")), None);
        assert_eq!(SrvShadowCache::budget_for_env_value(true, Some("0")), None);
        assert_eq!(SrvShadowCache::budget_for_env_value(true, Some("1")), Some(DEFAULT_BUDGET));
        assert_eq!(SrvShadowCache::budget_for_env_value(true, Some("512")), Some(512 << 20));
    }

    /// `#503` Phase 3: `scaled_headroom` keeps 3 GiB on >= 12 GiB GPUs while unlocking ReBAR slabs
    /// on 6–8 GiB usable budgets (never exceeding `min(78% cap, cap - scaled_headroom)`).
    #[test]
    fn scaled_headroom_unlocks_6gib_vram_without_changing_16gib_503() {
        let cap6 = 6u64 << 30;
        let cap8 = 8u64 << 30;
        let cap12 = 12u64 << 30;
        let cap16 = 16u64 << 30;
        assert_eq!(SrvShadowCache::scaled_headroom(cap6), 1536 << 20);
        assert_eq!(SrvShadowCache::scaled_headroom(cap8), 2 << 30);
        assert_eq!(SrvShadowCache::scaled_headroom(cap12), HEADROOM);
        assert_eq!(SrvShadowCache::scaled_headroom(cap16), HEADROOM);
        assert_eq!(SrvShadowCache::scaled_headroom(2 << 30), MIN_HEADROOM);

        // On a 6 GiB usable budget at 3.5 GiB used, old flat 3 GiB headroom yielded 0 bytes;
        // scaled headroom (1.5 GiB) yields 1.0 GiB so ReBAR slabs can allocate.
        assert_eq!(SrvShadowCache::room_in_budget(3584 << 20, cap6), 1024 << 20);
        // At 4.5 GiB used (cap - 1.5 GiB), room hits 0.
        assert_eq!(SrvShadowCache::room_in_budget(4608 << 20, cap6), 0);
        // 16 GiB remains identical to before (78% ceiling tighter than 3 GiB headroom).
        assert_eq!(SrvShadowCache::room_in_budget(0, cap16), cap16 * MAX_VRAM_PCT / 100);
    }

    /// `#503` Phase 3: 2-hit admission filter activates on <= 8 GiB usable budgets and is bypassed
    /// on > 8 GiB budgets.
    #[test]
    fn two_hit_admission_filters_first_touch_only_on_low_vram_503() {
        let (a_low, _) = FakeAlloc::new();
        let low = SrvShadowCache::new_with_vram_state(
            Box::new(a_low),
            256 << 20,
            Box::new(|| Some(SrvShadowCache::vram_state_from_pair(2 << 30, 6 << 30))),
        );
        let key = (0x8000_0000, 4096);
        assert!(!low.admit_check(key), "first touch on <= 8 GiB must be filtered");
        assert_eq!(low.read().counters.cold_filtered, 1);
        assert!(low.admit_check(key), "second touch on <= 8 GiB must be admitted");

        let (a_hi, _) = FakeAlloc::new();
        let hi = SrvShadowCache::new_with_vram_state(
            Box::new(a_hi),
            256 << 20,
            Box::new(|| Some(SrvShadowCache::vram_state_from_pair(2 << 30, 16 << 30))),
        );
        assert!(hi.admit_check(key), "> 8 GiB budget must admit immediately on first touch");
        assert_eq!(hi.read().counters.cold_filtered, 0);
    }

    /// `#503` Phase 3: under >= 82% physical VRAM pressure, `reclaim_under_pressure` evicts the
    /// coldest slab, marks its entries `!alive`, queues bound slots for retry, and frees the slab
    /// only once `done_serial >= retire_at` and `compute_done >= retire_comp`.
    #[test]
    fn pressure_evicts_coldest_slab_and_frees_after_gpu_fence_503() {
        let (a, freed) = FakeAlloc::new();
        let pct = Arc::new(AtomicU64::new(50));
        let pct_probe = pct.clone();
        let c = SrvShadowCache::new_with_vram_state(
            Box::new(a),
            256 << 20,
            Box::new(move || {
                let p = pct_probe.load(Ordering::Relaxed);
                let cap = 6u64 << 30;
                let used = (cap * p).div_ceil(100);
                Some(SrvShadowCache::vram_state_from_pair(used, cap))
            }),
        );
        c.set_serial(10);
        // Allocate slab 0 (old/cold) and slab 1 (hot, touched at serial 50).
        let (s0, _) = alloc(&c, 60 << 20, 10).unwrap();
        let (s1, _) = alloc(&c, 60 << 20, 50).unwrap();
        assert_eq!((s0, s1), (0, 1));
        assert_eq!(c.read().slab_bytes, 2 * SLAB_BYTES);

        // Attach a live entry + bound slot to slab 0, and mark slab 1 hotter.
        let alive0 = Arc::new(AtomicBool::new(true));
        {
            let mut s = c.lock();
            let id = SrvShadowCache::next_entry_id(&mut s);
            s.entries.insert(
                (0x9000_0000, 4096),
                Entry {
                    id,
                    addr: 0x9000_0000,
                    len: 4096,
                    slab: s0,
                    off: 0,
                    da: 0x1000_0000,
                    pages: vec![0x9000_0000],
                    backing: vec![0x1111_0000],
                    alive: alive0.clone(),
                },
            );
            SrvShadowCache::bind_slot_locked(&mut s, 77, id);
            s.bytes += 4096;
        }
        c.slab_last_serial[s0].store(10, Ordering::Relaxed);
        c.slab_last_serial[s1].store(50, Ordering::Relaxed);

        // Below 82%: no eviction.
        pct.store(EVICT_VRAM_PCT - 1, Ordering::Relaxed);
        assert_eq!(c.reclaim_under_pressure(10), 0);
        assert!(alive0.load(Acquire));

        // Cross 82% at serial 100, compute_serial 5: slab 0 (coldest) is evicted and retired.
        c.set_serial(100);
        c.set_compute_serial(5);
        pct.store(EVICT_VRAM_PCT, Ordering::Relaxed);
        assert_eq!(c.reclaim_under_pressure(100), 1);
        assert!(!alive0.load(Acquire), "evicted slab entries must flip alive=false immediately");
        assert_eq!(c.take_retry_slots(), vec![77], "bound slots must queue for guest-VA restoration");
        assert!(c.read().slabs[s0].is_none(), "coldest slab 0 must be taken");
        assert!(c.read().slabs[s1].is_some(), "hotter slab 1 must remain resident");
        assert_eq!(c.read().slab_bytes, SLAB_BYTES);
        assert_eq!(freed.load(Ordering::Relaxed), 0, "must not free before graphics & compute fences pass");

        // Graphics fence passed (100 + 64), compute fence still behind (4 < 5): still held.
        c.set_compute_done(4);
        assert_eq!(c.reap_retired_slabs(100 + RETIRE_SERIALS), 0);
        assert_eq!(freed.load(Ordering::Relaxed), 0);

        // Both fences passed: slab memory is freed cleanly.
        c.set_compute_done(5);
        assert_eq!(c.reap_retired_slabs(100 + RETIRE_SERIALS), 1);
        assert_eq!(freed.load(Ordering::Relaxed), 1);

        // On > 8 GiB GPUs (e.g. 16 GiB RX 6800 at 84% series-x peak), normal 82–89% usage must NOT
        // evict resident shadow slabs; only >= 90% emergency pressure evicts.
        let cap16 = 14u64 << 30;
        assert!(!SrvShadowCache::evict_pressure_due(VramState { room: 0, cap: cap16, used_pct: 84 }));
        assert!(SrvShadowCache::evict_pressure_due(VramState { room: 0, cap: cap16, used_pct: EMERGENCY_EVICT_VRAM_PCT }));
    }
}

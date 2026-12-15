//! Pre-bound `(VkImage, arena::Piece, mem_ty)` reuse pool for `#195`.
//!
//! # Ownership & Threading
//! `ImgPool` is owned by the `Images` table in `vkback` and synchronized by the caller alongside
//! `Arena` and `Images` state. It stores only handle/range metadata (`vk::Image`,
//! [`crate::arena::Piece`], keys, and byte counters) and performs no Vulkan calls directly; any
//! evicted or drained `(vk::Image, crate::arena::Piece)` pairs are returned to the caller to
//! destroy the image and return its suballocation to `Arena`.
//!
//! # O5 Timeline Safety
//! - `park()` must only be called once the caller has verified **both** `retire_serial <= done`
//!   (no in-flight GPU work still references the image) and the backing block's `b.ready <= done`
//!   (so unready `Got::FreshPiece` allocations are never parked while still pending readiness).
//! - On a `take()` hit, the caller must call `arena.made(image, last_draw_serial)` so live-draw
//!   freshness tracking covers the reused image before descriptor publication.
//!
//! # O7 Block Occupancy & Caps
//! - `pooled_bytes_by_block` tracks exact parked byte occupancy per arena block (`piece.0` block
//!   index, `piece.2` byte size) so block reclamation can account for parked bytes and call
//!   `drain_block(blk)` before freeing an empty block.
//! - Pool residency is bounded by [`ImgPool::MAX_IMAGES`] (`2048`), [`ImgPool::MAX_BYTES`]
//!   (`192 MiB`), and [`ImgPool::TTL`] (`5s`), with oldest-first eviction/expiration and LIFO
//!   per-key reuse on `take()`.
//! - Background [`ImgPrecreator`] (`vkback-imgmake` thread) pre-creates unbound
//!   `(vk::Image, vk::MemoryRequirements)` handles (`0` bytes of `VkDeviceMemory` until bound) off
//!   `vkback-live` so cold working-set growth and burst misses skip `vkCreateImage` and
//!   `vkGetImageMemoryRequirements` on the renderer thread.

use ash::vk;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Lookup key for caching `vkGetImageMemoryRequirements` `memoryTypeBits` across identical
/// image creation templates.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct MemBitsKey {
    pub(crate) image_type: vk::ImageType,
    pub(crate) format: vk::Format,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) flags: vk::ImageCreateFlags,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) sharing_concurrent: bool,
}

/// Exact structural key for pre-creating an unbound `vk::Image` (`0` bytes of `VkDeviceMemory`)
/// off `vkback-live` before arena memory selection and binding (#195).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct UnboundImageKey {
    pub(crate) image_type: vk::ImageType,
    pub(crate) format: vk::Format,
    pub(crate) extent: [u32; 3],
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) tiling: vk::ImageTiling,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) flags: vk::ImageCreateFlags,
    pub(crate) sharing_concurrent: bool,
}

impl UnboundImageKey {
    pub(crate) fn with_mem_ty(self, mem_ty: u32) -> ImagePoolKey {
        ImagePoolKey {
            image_type: self.image_type,
            format: self.format,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            samples: self.samples,
            tiling: self.tiling,
            usage: self.usage,
            flags: self.flags,
            sharing_concurrent: self.sharing_concurrent,
            mem_ty,
        }
    }
}

/// Exact structural and memory-type key required to reuse a pre-bound `vk::Image` without
/// re-allocating or re-binding device memory.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ImagePoolKey {
    pub(crate) image_type: vk::ImageType,
    pub(crate) format: vk::Format,
    pub(crate) extent: [u32; 3],
    pub(crate) mip_levels: u32,
    pub(crate) array_layers: u32,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) tiling: vk::ImageTiling,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) flags: vk::ImageCreateFlags,
    pub(crate) sharing_concurrent: bool,
    pub(crate) mem_ty: u32,
}

impl ImagePoolKey {
    pub(crate) fn unbound(self) -> UnboundImageKey {
        UnboundImageKey {
            image_type: self.image_type,
            format: self.format,
            extent: self.extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            samples: self.samples,
            tiling: self.tiling,
            usage: self.usage,
            flags: self.flags,
            sharing_concurrent: self.sharing_concurrent,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ParkedEntry {
    key: ImagePoolKey,
    image: vk::Image,
    piece: crate::arena::Piece,
    is_vram: bool,
    parked_at: Instant,
}

#[derive(Default)]
struct PrecreatedStore {
    by_key: HashMap<UnboundImageKey, Vec<(vk::Image, vk::MemoryRequirements)>>,
    pending: HashMap<UnboundImageKey, usize>,
    total: usize,
    hits: u64,
    created: u64,
    shutting_down: bool,
}

impl PrecreatedStore {
    const PER_KEY_CAP: usize = 8;
    const MAX_TOTAL: usize = 1024;

    /// Reclaims one spare unbound image from the deepest idle bucket (`len > 2`) other than `keep`
    /// so active scene shapes can keep pre-creating once `MAX_TOTAL` is reached (#195).
    fn evict_one_excess(&mut self, keep: &UnboundImageKey) -> Option<vk::Image> {
        let victim_key = self
            .by_key
            .iter()
            .filter(|(k, v)| *k != keep && v.len() > 2)
            .max_by_key(|(_, v)| v.len())
            .map(|(k, _)| *k)?;
        let list = self.by_key.get_mut(&victim_key)?;
        let (img, _) = list.pop()?;
        if list.is_empty() {
            self.by_key.remove(&victim_key);
        }
        self.total = self.total.saturating_sub(1);
        Some(img)
    }

    fn pop(&mut self, key: &UnboundImageKey) -> (Option<(vk::Image, vk::MemoryRequirements)>, usize, Vec<vk::Image>) {
        let mut got = None;
        let mut rem = 0;
        let mut evicted = Vec::new();
        if let Some(list) = self.by_key.get_mut(key) {
            got = list.pop();
            rem = list.len();
            if list.is_empty() {
                self.by_key.remove(key);
            }
        }
        if got.is_some() {
            self.total = self.total.saturating_sub(1);
            self.hits += 1;
        }
        let inflight = self.pending.get(key).copied().unwrap_or(0);
        let have = rem + inflight;
        let want = Self::PER_KEY_CAP.saturating_sub(have);
        while !self.shutting_down && self.total + inflight >= Self::MAX_TOTAL && evicted.len() < want {
            let Some(victim) = self.evict_one_excess(key) else { break };
            evicted.push(victim);
        }
        let need = if self.shutting_down || self.total + inflight >= Self::MAX_TOTAL {
            0
        } else {
            want.min(Self::MAX_TOTAL.saturating_sub(self.total + inflight))
        };
        if need > 0 {
            *self.pending.entry(*key).or_insert(0) += need;
        }
        (got, need, evicted)
    }

    fn reserve_need(&mut self, key: UnboundImageKey, target: usize) -> (usize, Vec<vk::Image>) {
        if self.shutting_down {
            return (0, Vec::new());
        }
        let target = target.min(Self::PER_KEY_CAP);
        let ready = self.by_key.get(&key).map_or(0, Vec::len);
        let inflight = self.pending.get(&key).copied().unwrap_or(0);
        let want = target.saturating_sub(ready + inflight);
        let mut evicted = Vec::new();
        while self.total + inflight >= Self::MAX_TOTAL && evicted.len() < want {
            let Some(victim) = self.evict_one_excess(&key) else { break };
            evicted.push(victim);
        }
        let need = want.min(Self::MAX_TOTAL.saturating_sub(self.total + inflight));
        if need > 0 {
            *self.pending.entry(key).or_insert(0) += need;
        }
        (need, evicted)
    }

    fn finish_one(
        &mut self,
        key: UnboundImageKey,
        made: Option<(vk::Image, vk::MemoryRequirements)>,
    ) -> Option<vk::Image> {
        if let Some(p) = self.pending.get_mut(&key) {
            *p = p.saturating_sub(1);
            if *p == 0 {
                self.pending.remove(&key);
            }
        }
        let (image, req) = made?;
        if self.shutting_down
            || self.total >= Self::MAX_TOTAL
            || self.by_key.get(&key).map_or(0, Vec::len) >= Self::PER_KEY_CAP
        {
            return Some(image);
        }
        self.by_key.entry(key).or_default().push((image, req));
        self.total += 1;
        self.created += 1;
        None
    }

    fn drain_all_for_shutdown(&mut self) -> Vec<vk::Image> {
        self.shutting_down = true;
        self.pending.clear();
        self.total = 0;
        let mut out = Vec::new();
        for (_, list) in self.by_key.drain() {
            out.extend(list.into_iter().map(|(img, _)| img));
        }
        out
    }
}

enum PrecreateCmd {
    Make(UnboundImageKey, usize),
    Destroy(Vec<vk::Image>),
    Stop,
}

struct ImgPrecreator {
    store: Arc<Mutex<PrecreatedStore>>,
    tx: Option<mpsc::Sender<PrecreateCmd>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

/// Pre-bound `(vk::Image, arena::Piece, mem_ty)` pool with per-block byte accounting,
/// `memoryTypeBits` caching, live-image key tracking, and background unbound `VkImage` pre-creation.
#[derive(Default)]
pub(crate) struct ImgPool {
    mem_bits: HashMap<MemBitsKey, u32>,
    live_keys: HashMap<vk::Image, ImagePoolKey>,
    seq: u64,
    by_key: HashMap<ImagePoolKey, Vec<u64>>,
    entries: HashMap<u64, ParkedEntry>,
    lru: VecDeque<u64>,
    pooled_bytes_by_block: Vec<u64>,
    vram_bytes: u64,
    gtt_bytes: u64,
    count: usize,
    hits: u64,
    misses: u64,
    evicted: u64,
    expired: u64,
    max_bytes: u64,
    precreator: Option<ImgPrecreator>,
}

impl ImgPool {
    /// Maximum number of parked images retained across all keys.
    pub(crate) const MAX_IMAGES: usize = 2048;
    /// Maximum total parked memory (`192 MiB`) across VRAM and GTT entries on `> 8.2 GiB` GPUs.
    pub(crate) const MAX_BYTES: u64 = 192 << 20;
    /// Maximum idle duration before a parked entry is eligible for expiration.
    pub(crate) const TTL: Duration = Duration::from_secs(5);

    /// Scales the parked-image byte cap from usable device-local VRAM (`#503` Phase 2):
    /// `64 MiB` on `<= 6.2 GiB`, `96 MiB` on `<= 8.2 GiB`, and `192 MiB` otherwise (or `0`).
    ///
    /// INVARIANT (#503): `16 GiB` cards retain the exact `192 MiB` cap while `6–8 GiB` cards
    /// avoid parking up to `192 MiB` of retired images in VRAM under pressure.
    #[inline]
    pub(crate) fn max_bytes_for_vram(vram_bytes: u64) -> u64 {
        if vram_bytes == 0 {
            Self::MAX_BYTES
        } else if vram_bytes <= crate::arena::LOW_USABLE_VRAM_BYTES {
            64 << 20
        } else if vram_bytes <= (8_400 << 20) {
            96 << 20
        } else {
            Self::MAX_BYTES
        }
    }

    /// Creates an empty pool with an explicit parked-byte cap (`0` uses [`Self::MAX_BYTES`]).
    pub(crate) fn with_max_bytes(max_bytes: u64) -> Self {
        Self { max_bytes, ..Self::default() }
    }

    #[inline]
    pub(crate) fn max_bytes(&self) -> u64 {
        if self.max_bytes == 0 { Self::MAX_BYTES } else { self.max_bytes }
    }

    /// Starts the background `"vkback-imgmake"` worker thread that pre-creates unbound
    /// `(vk::Image, vk::MemoryRequirements)` handles off `vkback-live` (#195).
    pub(crate) fn start_precreator(&mut self, dev: ash::Device, async_fams: [u32; 2], async_len: usize) {
        if self.precreator.is_some() {
            return;
        }
        let store = Arc::new(Mutex::new(PrecreatedStore::default()));
        let store_bg = Arc::clone(&store);
        let (tx, rx) = mpsc::channel::<PrecreateCmd>();
        let worker = std::thread::Builder::new()
            .name("vkback-imgmake".into())
            .spawn(move || {
                let fams = &async_fams[..async_len];
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        PrecreateCmd::Stop => break,
                        PrecreateCmd::Destroy(imgs) => {
                            for img in imgs {
                                unsafe { dev.destroy_image(img, None); }
                            }
                        }
                        PrecreateCmd::Make(key, count) => {
                            let mut ci = vk::ImageCreateInfo::default()
                                .flags(key.flags)
                                .image_type(key.image_type)
                                .format(key.format)
                                .extent(vk::Extent3D {
                                    width: key.extent[0],
                                    height: key.extent[1],
                                    depth: key.extent[2],
                                })
                                .mip_levels(key.mip_levels)
                                .array_layers(key.array_layers)
                                .samples(key.samples)
                                .tiling(key.tiling)
                                .usage(key.usage)
                                .initial_layout(vk::ImageLayout::UNDEFINED);
                            if key.sharing_concurrent {
                                ci = ci
                                    .sharing_mode(vk::SharingMode::CONCURRENT)
                                    .queue_family_indices(fams);
                            }
                            for _ in 0..count {
                                let made = unsafe {
                                    dev.create_image(&ci, None).ok().map(|img| {
                                        let req = dev.get_image_memory_requirements(img);
                                        (img, req)
                                    })
                                };
                                let excess = {
                                    let mut g = store_bg.lock().unwrap_or_else(|e| e.into_inner());
                                    g.finish_one(key, made)
                                };
                                if let Some(extra) = excess {
                                    unsafe { dev.destroy_image(extra, None); }
                                }
                            }
                        }
                    }
                }
            })
            .ok();
        if worker.is_some() {
            self.precreator = Some(ImgPrecreator {
                store,
                tx: Some(tx),
                worker,
            });
        }
    }

    /// Pops a pre-created unbound `(vk::Image, vk::MemoryRequirements)` matching `key` if available,
    /// scheduling asynchronous background replenishment up to `PER_KEY_CAP`.
    pub(crate) fn take_precreated(
        &mut self,
        key: &UnboundImageKey,
    ) -> Option<(vk::Image, vk::MemoryRequirements)> {
        let pre = self.precreator.as_ref()?;
        let (got, need, evicted) = {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            g.pop(key)
        };
        if !evicted.is_empty()
            && let Some(tx) = pre.tx.as_ref()
        {
            let _ = tx.send(PrecreateCmd::Destroy(evicted));
        }
        if need > 0
            && let Some(tx) = pre.tx.as_ref()
            && tx.send(PrecreateCmd::Make(*key, need)).is_err()
        {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..need {
                let _ = g.finish_one(*key, None);
            }
        }
        got
    }

    /// Requests background pre-creation of up to `target` spare unbound `vk::Image` handles for `key`.
    pub(crate) fn request_precreate(&self, key: UnboundImageKey, target: usize) {
        let Some(pre) = self.precreator.as_ref() else { return };
        let (need, evicted) = {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            g.reserve_need(key, target)
        };
        if !evicted.is_empty()
            && let Some(tx) = pre.tx.as_ref()
        {
            let _ = tx.send(PrecreateCmd::Destroy(evicted));
        }
        if need > 0
            && let Some(tx) = pre.tx.as_ref()
            && tx.send(PrecreateCmd::Make(key, need)).is_err()
        {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..need {
                let _ = g.finish_one(key, None);
            }
        }
    }

    /// Returns `(precreated_hits, precreated_created, precreated_ready_now)`.
    pub(crate) fn precreator_stats(&self) -> (u64, u64, usize) {
        let Some(pre) = self.precreator.as_ref() else {
            return (0, 0, 0);
        };
        let g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
        (g.hits, g.created, g.total)
    }

    /// Stops `"vkback-imgmake"` and destroys all remaining unbound `vk::Image` handles so shutdown
    /// leaves zero leaked Vulkan handles.
    pub(crate) fn shutdown_precreator(&mut self, dev: &ash::Device) {
        let Some(mut pre) = self.precreator.take() else { return };
        {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            g.shutting_down = true;
        }
        if let Some(tx) = pre.tx.take() {
            let _ = tx.send(PrecreateCmd::Stop);
        }
        if let Some(w) = pre.worker.take() {
            let _ = w.join();
        }
        let remaining = {
            let mut g = pre.store.lock().unwrap_or_else(|e| e.into_inner());
            g.drain_all_for_shutdown()
        };
        for img in remaining {
            unsafe { dev.destroy_image(img, None); }
        }
    }

    /// Returns cached `memoryTypeBits` for `key`, if previously recorded.
    pub(crate) fn cached_mem_bits(&self, key: &MemBitsKey) -> Option<u32> {
        self.mem_bits.get(key).copied()
    }

    /// Caches `memoryTypeBits` for future image creations matching `key`.
    pub(crate) fn record_mem_bits(&mut self, key: MemBitsKey, bits: u32) {
        self.mem_bits.insert(key, bits);
    }

    /// Associates a live `image` with its [`ImagePoolKey`] so retirement can park it later.
    pub(crate) fn track_live(&mut self, image: vk::Image, key: ImagePoolKey) {
        self.live_keys.insert(image, key);
    }

    /// Removes and returns the [`ImagePoolKey`] for a retiring live `image`, if tracked.
    pub(crate) fn take_live_key(&mut self, image: vk::Image) -> Option<ImagePoolKey> {
        self.live_keys.remove(&image)
    }

    /// Returns the total bytes currently parked in arena block `blk`.
    pub(crate) fn pooled_bytes_in(&self, blk: usize) -> u64 {
        self.pooled_bytes_by_block.get(blk).copied().unwrap_or(0)
    }

    /// Returns total parked bytes backed by device-local VRAM.
    pub(crate) fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Returns total parked bytes across both VRAM and GTT pools.
    pub(crate) fn total_bytes(&self) -> u64 {
        self.vram_bytes.saturating_add(self.gtt_bytes)
    }

    /// Returns the number of currently parked images.
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// Returns cumulative pool counters `(hits, misses, evicted, expired)`.
    pub(crate) fn stats(&self) -> (u64, u64, u64, u64) {
        (self.hits, self.misses, self.evicted, self.expired)
    }

    /// Pops the most recently parked image matching `key` (LIFO for cache warmth), updating
    /// block and heap occupancy counters.
    ///
    /// Precondition / Postcondition: on `Some((image, piece))`, caller must invoke
    /// `arena.made(image, last_draw_serial)` to maintain O5 freshness tracking.
    pub(crate) fn take(&mut self, key: &ImagePoolKey) -> Option<(vk::Image, crate::arena::Piece)> {
        // INVARIANT (#195): LIFO pop maximizes cache warmth while remove_entry keeps
        // pooled_bytes_by_block, vram_bytes/gtt_bytes, and count exact (O7); caller must call
        // arena.made(image, last_draw_serial) (O5).
        let mut found = None;
        while let Some(ids) = self.by_key.get_mut(key) {
            let id = ids.pop();
            let empty = ids.is_empty();
            if empty {
                self.by_key.remove(key);
            }
            let Some(id) = id else { break };
            if let Some(entry) = self.remove_entry(id, false) {
                found = Some((entry.image, entry.piece));
                break;
            }
        }
        if found.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        found
    }

    /// Parks a retired `(image, piece)` under `key` at `now`, returning any oldest entries evicted
    /// to enforce [`Self::MAX_IMAGES`] and [`Self::MAX_BYTES`].
    ///
    /// If `piece.2 > Self::MAX_BYTES`, returns `vec![(image, piece)]` without pooling or evicting
    /// existing entries.
    ///
    /// Precondition (O5): caller guarantees `retire_serial <= done` and the backing block's
    /// `b.ready <= done`.
    pub(crate) fn park(
        &mut self,
        key: ImagePoolKey,
        image: vk::Image,
        piece: crate::arena::Piece,
        is_vram: bool,
        now: Instant,
    ) -> Vec<(vk::Image, crate::arena::Piece)> {
        // INVARIANT (#195, #503): Only park images whose retire_serial <= done and backing block
        // ready <= done (O5); oversized entries (> max_bytes) bypass the pool.
        let cap = self.max_bytes();
        let size = piece.2;
        if size > cap {
            return vec![(image, piece)];
        }

        let id = self.seq;
        self.seq += 1;

        let blk = piece.0;
        if blk >= self.pooled_bytes_by_block.len() {
            self.pooled_bytes_by_block.resize(blk + 1, 0);
        }
        // INVARIANT (#195): Every insert and removal updates pooled_bytes_by_block[piece.0] and
        // vram_bytes/gtt_bytes atomically so block-reclaim accounting never drifts (O7).
        self.pooled_bytes_by_block[blk] += size;
        if is_vram {
            self.vram_bytes += size;
        } else {
            self.gtt_bytes += size;
        }
        self.count += 1;

        self.entries.insert(
            id,
            ParkedEntry {
                key,
                image,
                piece,
                is_vram,
                parked_at: now,
            },
        );
        self.by_key.entry(key).or_default().push(id);
        self.lru.push_back(id);

        let mut evicted = Vec::new();
        while self.count > Self::MAX_IMAGES || self.total_bytes() > cap {
            let Some(oldest_id) = self.lru.pop_front() else {
                break;
            };
            if let Some(entry) = self.remove_entry(oldest_id, true) {
                self.evicted += 1;
                evicted.push((entry.image, entry.piece));
            }
        }
        evicted
    }

    /// Drains all parked entries whose age at `now` is at least [`Self::TTL`], oldest first.
    pub(crate) fn drain_expired(&mut self, now: Instant) -> Vec<(vk::Image, crate::arena::Piece)> {
        let mut drained = Vec::new();
        while let Some(&id) = self.lru.front() {
            let Some(entry) = self.entries.get(&id) else {
                self.lru.pop_front();
                continue;
            };
            if now.saturating_duration_since(entry.parked_at) < Self::TTL {
                break;
            }
            self.lru.pop_front();
            if let Some(removed) = self.remove_entry(id, true) {
                self.expired += 1;
                drained.push((removed.image, removed.piece));
            }
        }
        drained
    }

    /// Drains all parked entries belonging to arena block `blk`, leaving other blocks intact.
    pub(crate) fn drain_block(&mut self, blk: usize) -> Vec<(vk::Image, crate::arena::Piece)> {
        let ids: Vec<u64> = self
            .lru
            .iter()
            .copied()
            .filter(|id| self.entries.get(id).is_some_and(|e| e.piece.0 == blk))
            .collect();
        self.drain_ids(ids)
    }

    /// Drains all parked VRAM entries (`is_vram == true`), leaving GTT entries intact.
    pub(crate) fn drain_vram(&mut self) -> Vec<(vk::Image, crate::arena::Piece)> {
        let ids: Vec<u64> = self
            .lru
            .iter()
            .copied()
            .filter(|id| self.entries.get(id).is_some_and(|e| e.is_vram))
            .collect();
        self.drain_ids(ids)
    }

    /// Drains every parked entry from the pool and resets occupancy counters to zero.
    pub(crate) fn drain_all(&mut self) -> Vec<(vk::Image, crate::arena::Piece)> {
        let mut drained = Vec::with_capacity(self.count);
        while let Some(id) = self.lru.pop_front() {
            if let Some(entry) = self.entries.remove(&id) {
                drained.push((entry.image, entry.piece));
            }
        }
        self.by_key.clear();
        self.entries.clear();
        self.pooled_bytes_by_block.fill(0);
        self.vram_bytes = 0;
        self.gtt_bytes = 0;
        self.count = 0;
        drained
    }

    fn drain_ids(&mut self, ids: Vec<u64>) -> Vec<(vk::Image, crate::arena::Piece)> {
        let mut drained = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(entry) = self.remove_entry(id, true) {
                drained.push((entry.image, entry.piece));
            }
        }
        drained
    }

    fn remove_entry(&mut self, id: u64, prune_by_key: bool) -> Option<ParkedEntry> {
        let entry = self.entries.remove(&id)?;
        let size = entry.piece.2;
        self.count -= 1;
        if let Some(blk_bytes) = self.pooled_bytes_by_block.get_mut(entry.piece.0) {
            *blk_bytes = blk_bytes.saturating_sub(size);
        }
        if entry.is_vram {
            self.vram_bytes = self.vram_bytes.saturating_sub(size);
        } else {
            self.gtt_bytes = self.gtt_bytes.saturating_sub(size);
        }
        if prune_by_key && let Some(ids) = self.by_key.get_mut(&entry.key) {
            ids.retain(|&x| x != id);
            if ids.is_empty() {
                self.by_key.remove(&entry.key);
            }
        }
        Some(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn test_key(extent: [u32; 3], mem_ty: u32) -> ImagePoolKey {
        ImagePoolKey {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            extent,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            flags: vk::ImageCreateFlags::empty(),
            sharing_concurrent: false,
            mem_ty,
        }
    }

    #[test]
    fn key_hit_miss_and_reuse_updates_pooled_bytes_by_block() {
        let mut pool = ImgPool::default();
        let k1 = test_key([64, 64, 1], 0);
        let k2 = test_key([128, 128, 1], 1);
        let now = Instant::now();

        assert!(pool.take(&k1).is_none());
        assert_eq!(pool.stats(), (0, 1, 0, 0));

        let img1 = vk::Image::from_raw(1);
        let img2 = vk::Image::from_raw(2);
        let img3 = vk::Image::from_raw(3);
        let p1 = (0usize, 0, 4096);
        let p2 = (0usize, 4096, 4096);
        let p3 = (2usize, 0, 8192);

        assert!(pool.park(k1, img1, p1, true, now).is_empty());
        assert!(pool.park(k1, img2, p2, true, now).is_empty());
        assert!(pool.park(k2, img3, p3, false, now).is_empty());

        assert_eq!(pool.len(), 3);
        assert_eq!(pool.pooled_bytes_in(0), 8192);
        assert_eq!(pool.pooled_bytes_in(1), 0);
        assert_eq!(pool.pooled_bytes_in(2), 8192);
        assert_eq!(pool.vram_bytes(), 8192);
        assert_eq!(pool.total_bytes(), 16384);

        // LIFO reuse pops img2 first, then img1.
        assert_eq!(pool.take(&k1), Some((img2, p2)));
        assert_eq!(pool.pooled_bytes_in(0), 4096);
        assert_eq!(pool.vram_bytes(), 4096);
        assert_eq!(pool.total_bytes(), 12288);
        assert_eq!(pool.len(), 2);

        assert_eq!(pool.take(&k1), Some((img1, p1)));
        assert_eq!(pool.pooled_bytes_in(0), 0);
        assert_eq!(pool.vram_bytes(), 0);
        assert_eq!(pool.total_bytes(), 8192);
        assert_eq!(pool.len(), 1);

        assert!(pool.take(&k1).is_none());
        assert_eq!(pool.stats(), (2, 2, 0, 0));
    }

    #[test]
    fn caps_evict_oldest_at_512_images_and_192_mib() {
        let mut pool = ImgPool::default();
        let now = Instant::now();

        for i in 0..(ImgPool::MAX_IMAGES + 3) {
            let key = test_key([64 + (i as u32), 64, 1], 0);
            let img = vk::Image::from_raw((i + 1) as u64);
            let piece = (0usize, (i as u64) * 4096, 4096);
            let evicted = pool.park(key, img, piece, true, now);
            if i < ImgPool::MAX_IMAGES {
                assert!(evicted.is_empty());
            } else {
                let expected_idx = i - ImgPool::MAX_IMAGES + 1;
                assert_eq!(
                    evicted,
                    vec![(
                        vk::Image::from_raw(expected_idx as u64),
                        (0usize, ((expected_idx - 1) as u64) * 4096, 4096)
                    )]
                );
            }
        }
        assert_eq!(pool.len(), ImgPool::MAX_IMAGES);
        assert_eq!(pool.pooled_bytes_in(0), (ImgPool::MAX_IMAGES as u64) * 4096);
        assert_eq!(pool.stats(), (0, 0, 3, 0));

        // 192 MiB byte cap and oversized bypass.
        let mut byte_pool = ImgPool::default();
        const MIB: u64 = 1 << 20;
        let k_big = test_key([2048, 2048, 1], 0);
        for i in 0..3u64 {
            let img = vk::Image::from_raw(100 + i);
            assert!(
                byte_pool
                    .park(k_big, img, (1usize, i * 64 * MIB, 64 * MIB), true, now)
                    .is_empty()
            );
        }
        assert_eq!(byte_pool.total_bytes(), 192 * MIB);
        assert_eq!(byte_pool.stats(), (0, 0, 0, 0));

        // 4th 64 MiB entry pushes total over 192 MiB and evicts oldest (raw 100).
        let evicted = byte_pool.park(
            k_big,
            vk::Image::from_raw(103),
            (1usize, 3 * 64 * MIB, 64 * MIB),
            true,
            now,
        );
        assert_eq!(
            evicted,
            vec![(vk::Image::from_raw(100), (1usize, 0, 64 * MIB))]
        );
        assert_eq!(byte_pool.total_bytes(), 192 * MIB);
        assert_eq!(byte_pool.len(), 3);
        assert_eq!(byte_pool.stats(), (0, 0, 1, 0));

        // Single image > MAX_BYTES bypasses pool without evicting existing entries.
        let giant = vk::Image::from_raw(999);
        let giant_piece = (2usize, 0, ImgPool::MAX_BYTES + 1);
        assert_eq!(
            byte_pool.park(k_big, giant, giant_piece, true, now),
            vec![(giant, giant_piece)]
        );
        assert_eq!(byte_pool.len(), 3);
        assert_eq!(byte_pool.total_bytes(), 192 * MIB);
        assert_eq!(byte_pool.stats(), (0, 0, 1, 0));
    }

    #[test]
    fn ttl_expiration_and_drain_block_and_drain_vram() {
        let mut pool = ImgPool::default();
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t0 + Duration::from_secs(4);
        let t5 = t0 + ImgPool::TTL;

        let k_vram = test_key([32, 32, 1], 0);
        let k_gtt = test_key([32, 32, 1], 1);

        let i1 = vk::Image::from_raw(1);
        let i2 = vk::Image::from_raw(2);
        let i3 = vk::Image::from_raw(3);
        let i4 = vk::Image::from_raw(4);

        assert!(
            pool.park(k_vram, i1, (0usize, 0, 1024), true, t0)
                .is_empty()
        );
        assert!(
            pool.park(k_vram, i2, (1usize, 0, 2048), true, t1)
                .is_empty()
        );
        assert!(
            pool.park(k_vram, i3, (2usize, 0, 4096), true, t2)
                .is_empty()
        );
        assert!(
            pool.park(k_gtt, i4, (2usize, 4096, 8192), false, t2)
                .is_empty()
        );

        // Nothing expired yet before TTL.
        assert!(pool.drain_expired(t2).is_empty());
        // At +TTL (5s), only t0 entry (i1) has reached the TTL.
        assert_eq!(pool.drain_expired(t5), vec![(i1, (0usize, 0, 1024))]);
        assert_eq!(pool.pooled_bytes_in(0), 0);
        assert_eq!(pool.stats(), (0, 0, 0, 1));
        assert_eq!(pool.len(), 3);

        // Drain block 1 removes i2, leaving block 2 entries intact.
        assert_eq!(pool.drain_block(1), vec![(i2, (1usize, 0, 2048))]);
        assert_eq!(pool.pooled_bytes_in(1), 0);
        assert_eq!(pool.pooled_bytes_in(2), 12288);
        assert_eq!(pool.vram_bytes(), 4096);
        assert_eq!(pool.total_bytes(), 12288);

        // Drain VRAM removes i3, leaving GTT entry i4 intact.
        assert_eq!(pool.drain_vram(), vec![(i3, (2usize, 0, 4096))]);
        assert_eq!(pool.vram_bytes(), 0);
        assert_eq!(pool.total_bytes(), 8192);
        assert_eq!(pool.pooled_bytes_in(2), 8192);
        assert_eq!(pool.len(), 1);

        // Drain all empties the pool completely.
        assert_eq!(pool.drain_all(), vec![(i4, (2usize, 4096, 8192))]);
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.total_bytes(), 0);
        assert_eq!(pool.pooled_bytes_in(2), 0);
    }

    #[test]
    fn live_key_tracking_and_mem_bits_cache() {
        let mut pool = ImgPool::default();
        let mk1 = MemBitsKey {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::B8G8R8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
            samples: vk::SampleCountFlags::TYPE_1,
            sharing_concurrent: false,
        };
        let mk2 = MemBitsKey {
            sharing_concurrent: true,
            ..mk1
        };

        assert_eq!(pool.cached_mem_bits(&mk1), None);
        pool.record_mem_bits(mk1, 0b1010);
        assert_eq!(pool.cached_mem_bits(&mk1), Some(0b1010));
        assert_eq!(pool.cached_mem_bits(&mk2), None);
        pool.record_mem_bits(mk2, 0b0101);
        assert_eq!(pool.cached_mem_bits(&mk2), Some(0b0101));

        let img = vk::Image::from_raw(42);
        let key = test_key([256, 256, 1], 3);
        pool.track_live(img, key);
        assert_eq!(pool.take_live_key(img), Some(key));
        assert_eq!(pool.take_live_key(img), None);
    }

    #[test]
    fn precreated_store_pops_lifo_and_enforces_per_key_and_global_caps() {
        let mut st = PrecreatedStore::default();
        let uk = UnboundImageKey {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::BC7_UNORM_BLOCK,
            extent: [1024, 1024, 1],
            mip_levels: 11,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            flags: vk::ImageCreateFlags::MUTABLE_FORMAT,
            sharing_concurrent: true,
        };
        let req = vk::MemoryRequirements {
            size: 1 << 20,
            alignment: 65536,
            memory_type_bits: 0b11,
        };
        assert_eq!(st.reserve_need(uk, 4), (4, Vec::new()));
        assert_eq!(st.reserve_need(uk, 4), (0, Vec::new()));
        for i in 1..=4u64 {
            assert_eq!(st.finish_one(uk, Some((vk::Image::from_raw(i), req))), None);
        }
        assert_eq!(st.total, 4);
        assert_eq!(st.created, 4);

        let (got, need, evicted) = st.pop(&uk);
        assert!(evicted.is_empty());
        assert_eq!(got.map(|x| x.0), Some(vk::Image::from_raw(4)));
        assert_eq!(need, PrecreatedStore::PER_KEY_CAP - 3);
        assert_eq!(st.hits, 1);

        let drained = st.drain_all_for_shutdown();
        assert_eq!(drained.len(), 3);
        assert_eq!(st.total, 0);
        // Any late worker completion after shutdown returns the image for immediate destruction.
        assert_eq!(
            st.finish_one(uk, Some((vk::Image::from_raw(99), req))),
            Some(vk::Image::from_raw(99))
        );
    }

    #[test]
    fn img_pool_scales_max_bytes_for_low_vram_503() {
        const MIB: u64 = 1 << 20;
        assert_eq!(ImgPool::max_bytes_for_vram(0), 192 * MIB);
        assert_eq!(ImgPool::max_bytes_for_vram(4_096 * MIB), 64 * MIB);
        assert_eq!(ImgPool::max_bytes_for_vram(6_144 * MIB), 64 * MIB);
        assert_eq!(ImgPool::max_bytes_for_vram(8_192 * MIB), 96 * MIB);
        assert_eq!(ImgPool::max_bytes_for_vram(14_400 * MIB), 192 * MIB);

        let mut pool = ImgPool::with_max_bytes(ImgPool::max_bytes_for_vram(6_144 * MIB));
        let now = Instant::now();
        let key = test_key([1024, 1024, 1], 0);
        // Oversized (> 64 MiB) bypasses pool.
        let bypass = pool.park(key, vk::Image::from_raw(1), (0, 0, 65 * MIB), true, now);
        assert_eq!(bypass.len(), 1);
        assert_eq!(pool.total_bytes(), 0);
        // Two 40 MiB entries evict the oldest to stay <= 64 MiB.
        assert!(pool.park(key, vk::Image::from_raw(2), (0, 0, 40 * MIB), true, now).is_empty());
        let ev = pool.park(key, vk::Image::from_raw(3), (0, 40 * MIB, 40 * MIB), true, now);
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].0, vk::Image::from_raw(2));
        assert_eq!(pool.total_bytes(), 40 * MIB);
    }
}

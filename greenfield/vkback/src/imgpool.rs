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
//! - Pool residency is bounded by [`ImgPool::MAX_IMAGES`] (`512`), [`ImgPool::MAX_BYTES`]
//!   (`192 MiB`), and [`ImgPool::TTL`] (`3s`), with oldest-first eviction/expiration and LIFO
//!   per-key reuse on `take()`.

use ash::vk;
use std::collections::{HashMap, VecDeque};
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

#[derive(Clone, Copy, Debug)]
struct ParkedEntry {
    key: ImagePoolKey,
    image: vk::Image,
    piece: crate::arena::Piece,
    is_vram: bool,
    parked_at: Instant,
}

/// Pre-bound `(vk::Image, arena::Piece, mem_ty)` pool with per-block byte accounting,
/// `memoryTypeBits` caching, and live-image key tracking.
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
}

impl ImgPool {
    /// Maximum number of parked images retained across all keys.
    pub(crate) const MAX_IMAGES: usize = 512;
    /// Maximum total parked memory (`192 MiB`) across VRAM and GTT entries.
    pub(crate) const MAX_BYTES: u64 = 192 << 20;
    /// Maximum idle duration before a parked entry is eligible for expiration.
    pub(crate) const TTL: Duration = Duration::from_secs(3);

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
        loop {
            let (id, empty) = match self.by_key.get_mut(key) {
                Some(ids) => {
                    let popped = ids.pop();
                    (popped, ids.is_empty())
                }
                None => break,
            };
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
        // INVARIANT (#195): Only park images whose retire_serial <= done and backing block
        // ready <= done (O5); oversized entries (> MAX_BYTES) bypass the pool.
        let size = piece.2;
        if size > Self::MAX_BYTES {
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
        while self.count > Self::MAX_IMAGES || self.total_bytes() > Self::MAX_BYTES {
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
        let t2 = t0 + Duration::from_secs(2);
        let t3 = t0 + Duration::from_secs(3);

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

        // Nothing expired yet at +2s.
        assert!(pool.drain_expired(t2).is_empty());
        // At +3s, only t0 entry (i1) has reached the 3s TTL.
        assert_eq!(pool.drain_expired(t3), vec![(i1, (0usize, 0, 1024))]);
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
}

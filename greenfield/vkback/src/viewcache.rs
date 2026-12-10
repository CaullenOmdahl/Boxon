//! View-identity descriptor blob cache (`#197`), owned exclusively by `vkback-live`.
//!
//! # Ownership & Threading
//! `ViewBlobCache` is owned single-threaded by `vkback-live`'s descriptor prep path (no locks or
//! cross-thread sharing). Keying by view identity (`words: [u32; 3]`) rather than title slot
//! address lets ring-buffer `r.addr` rotations reuse resolved descriptor blobs without calling
//! `ViewTable` resolution, `umem::locate_span`, or `vkGetDescriptorEXT`.
//!
//! # Layout
//! - **Dense table (`table_blobs`)**: `O(1)` `Vec<Option<CachedViewEntry>>` indexed by
//!   `words[1]` for `ViewTable` entries (`kind == 0`).
//! - **Placed map (`placed_blobs`)**: secondary `FxMap<u64, CachedViewEntry>` keyed by the
//!   62-bit `(shape_id, addr)` payload encoded in `words[1..=2]` for placed views (`kind == 2`).
//!
//! # Invalidation (`#197`)
//! Every `ViewBlobCache::lookup` enforces:
//! 1. `words[0] == frame::views::VIEW_TAG` and `kind` in `{0, 2}`.
//! 2. Exact `words[2]` generation match (`ViewForget` bumps the table generation).
//! 3. `CachedKind::Tex`: `tex_epoch` matches AND `resource == 0 || !gone_ids.contains(&resource)`.
//! 4. `CachedKind::Sampler`: `sampler_epoch` matches.

use crate::fx::{FxMap, FxSet};

/// Largest descriptor any binding writes (RDNA2 RADV: sampled image 64 bytes; RDNA4: 32).
pub(crate) const DESC_MAX: usize = 64;

/// A descriptor blob (at most [`DESC_MAX`] bytes), without a heap allocation per descriptor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blob {
    pub(crate) data: [u8; DESC_MAX],
    pub(crate) len: usize,
}

impl Blob {
    /// Creates a zero-initialized descriptor blob of `len` bytes (`len <= DESC_MAX`).
    pub(crate) fn new(len: u64) -> Blob {
        assert!(len <= DESC_MAX as u64, "descriptor of {len} bytes");
        Blob { data: [0; DESC_MAX], len: len as usize }
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.data[..self.len]
    }
}

impl std::ops::DerefMut for Blob {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.data[..self.len]
    }
}

// INVARIANT (#197): Must match `frame::views::{KIND_SHIFT, GENERATIONS, PLACED}`
// (`greenfield/frame/src/views.rs` keeps those constants private to `frame`).
const KIND_SHIFT: u32 = 30;
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const KIND_TABLE: u32 = 0;
const KIND_PLACED: u32 = 2;

/// Cached descriptor payload and metadata for one resolved view identity.
#[derive(Clone, Debug)]
pub(crate) enum CachedKind {
    /// Texture / buffer view descriptor (`SRV` when `srv == true`, `UAV` otherwise).
    Tex {
        srv: bool,
        resource: u64,
        image: ash::vk::Image,
        blob: Blob,
        known_placed: bool,
    },
    /// Sampler descriptor blob.
    Sampler {
        blob: Blob,
    },
}

/// Generation- and epoch-tagged cache entry stored inside [`ViewBlobCache`].
#[derive(Clone)]
pub(crate) struct CachedViewEntry {
    // Named `generation` because `gen` is a reserved keyword in Rust 2024.
    generation: u32,
    tex_epoch: u64,
    sampler_epoch: u64,
    kind: CachedKind,
}

/// View-identity descriptor blob cache (`#197`) for `vkback-live`.
#[derive(Default)]
pub(crate) struct ViewBlobCache {
    table_blobs: Vec<Option<CachedViewEntry>>,
    placed_blobs: FxMap<u64, CachedViewEntry>,
}

impl ViewBlobCache {
    /// Creates an empty [`ViewBlobCache`].
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn placed_payload(words: [u32; 3]) -> u64 {
        ((words[2] & GENERATIONS) as u64) << 32 | words[1] as u64
    }

    #[inline]
    fn insert_table(&mut self, idx: u32, entry: CachedViewEntry) {
        let i = idx as usize;
        if self.table_blobs.len() <= i {
            self.table_blobs.resize(i + 1, None);
        }
        self.table_blobs[i] = Some(entry);
    }

    /// Looks up a cached descriptor for `words` if its generation, epoch, and resource liveness
    /// match the caller's current state.
    ///
    /// Returns `None` for non-`VIEW_TAG` words, unsupported view kinds, generation mismatches
    /// (`ViewForget`), epoch mismatches, or resources listed in `gone_ids`.
    #[inline]
    pub(crate) fn lookup(
        &self,
        words: [u32; 3],
        tex_epoch: u64,
        sampler_epoch: u64,
        gone_ids: &FxSet<u64>,
    ) -> Option<&CachedKind> {
        if words[0] != frame::views::VIEW_TAG {
            return None;
        }
        let entry = match words[2] >> KIND_SHIFT {
            KIND_TABLE => self.table_blobs.get(words[1] as usize)?.as_ref()?,
            KIND_PLACED => self.placed_blobs.get(&Self::placed_payload(words))?,
            _ => return None,
        };
        // INVARIANT (#197): `ViewForget` bumps `words[2]`; never serve a stale generation.
        if entry.generation != words[2] {
            return None;
        }
        match &entry.kind {
            // INVARIANT (#197): Texture entries must match `tex_epoch` and their non-zero
            // `resource` ID must not have been destroyed (`gone_ids`).
            CachedKind::Tex { resource, .. } => {
                if entry.tex_epoch == tex_epoch && (*resource == 0 || !gone_ids.contains(resource)) {
                    Some(&entry.kind)
                } else {
                    None
                }
            }
            // INVARIANT (#197): Sampler entries must match `sampler_epoch`.
            CachedKind::Sampler { .. } => {
                if entry.sampler_epoch == sampler_epoch {
                    Some(&entry.kind)
                } else {
                    None
                }
            }
        }
    }

    /// Inserts or updates a cached texture descriptor for `words` (`kind == 0` table or
    /// `kind == 2` placed).
    ///
    /// No-op if `words[0] != frame::views::VIEW_TAG` or `kind` is neither `0` nor `2`.
    // reason: one view-cache insert; the arguments are the independent cache-key fields.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_tex(
        &mut self,
        words: [u32; 3],
        tex_epoch: u64,
        srv: bool,
        resource: u64,
        image: ash::vk::Image,
        blob: Blob,
        known_placed: bool,
    ) {
        if words[0] != frame::views::VIEW_TAG {
            return;
        }
        let kind = words[2] >> KIND_SHIFT;
        if kind != KIND_TABLE && kind != KIND_PLACED {
            return;
        }
        let entry = CachedViewEntry {
            generation: words[2],
            tex_epoch,
            sampler_epoch: 0,
            kind: CachedKind::Tex { srv, resource, image, blob, known_placed },
        };
        if kind == KIND_TABLE {
            self.insert_table(words[1], entry);
        } else {
            self.placed_blobs.insert(Self::placed_payload(words), entry);
        }
    }

    /// Inserts or updates a cached sampler descriptor for `words` (`kind == 0` table entry).
    ///
    /// No-op if `words[0] != frame::views::VIEW_TAG` or `kind != 0`.
    pub(crate) fn insert_sampler(
        &mut self,
        words: [u32; 3],
        sampler_epoch: u64,
        blob: Blob,
    ) {
        if words[0] != frame::views::VIEW_TAG || (words[2] >> KIND_SHIFT) != KIND_TABLE {
            return;
        }
        let entry = CachedViewEntry {
            generation: words[2],
            tex_epoch: 0,
            sampler_epoch,
            kind: CachedKind::Sampler { blob },
        };
        self.insert_table(words[1], entry);
    }

    /// Clears all cached table and placed descriptor entries.
    pub(crate) fn clear(&mut self) {
        self.table_blobs.clear();
        self.placed_blobs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fx::FxNew;
    use ash::vk::{self, Handle};
    use frame::views::VIEW_TAG;

    fn make_blob(len: usize, seed: u8) -> Blob {
        let mut b = Blob::new(len as u64);
        for (i, byte) in b.iter_mut().enumerate() {
            *byte = seed.wrapping_add((i as u8).wrapping_mul(13));
        }
        b
    }

    fn placed_words(shape_id: u64, addr: u64) -> [u32; 3] {
        let payload = (shape_id << 40) | (addr & ((1u64 << 40) - 1));
        [VIEW_TAG, payload as u32, (KIND_PLACED << KIND_SHIFT) | ((payload >> 32) as u32 & GENERATIONS)]
    }

    #[test]
    fn ring_buffer_slot_rotation_hits_same_view_blob() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let words = [VIEW_TAG, 42, 7];
        let image = vk::Image::from_raw(0x1122_3344);
        let blob = make_blob(32, 0x3A);

        cache.insert_tex(words, 10, true, 0x9001, image, blob, false);

        // Simulate ring-buffer slot rotations (`r.addr` changes across frames/draws, same `words`).
        let rotating_addrs: [u64; 4] = [0x1000_0000, 0x1000_0400, 0x1000_0800, 0x1000_0C00];
        for _addr in rotating_addrs {
            match cache.lookup(words, 10, 99, &gone) {
                Some(CachedKind::Tex { srv: true, resource: 0x9001, image: got_img, blob: got_blob, known_placed: false }) => {
                    assert_eq!(*got_img, image);
                    assert_eq!(&**got_blob, &*blob);
                }
                other => panic!("expected ring-buffer hit, got {other:?}"),
            }
        }
    }

    #[test]
    fn view_forget_generation_bump_invalidates_table_entry() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let blob1 = make_blob(32, 0x11);
        let blob2 = make_blob(32, 0x22);

        cache.insert_tex([VIEW_TAG, 5, 1], 1, true, 0x100, vk::Image::from_raw(1), blob1, false);
        assert!(cache.lookup([VIEW_TAG, 5, 1], 1, 0, &gone).is_some());

        // `ViewForget` bumps generation from 1 -> 2.
        assert!(cache.lookup([VIEW_TAG, 5, 2], 1, 0, &gone).is_none());

        // Re-populating at generation 2 succeeds and returns the new blob.
        cache.insert_tex([VIEW_TAG, 5, 2], 1, false, 0x200, vk::Image::from_raw(2), blob2, false);
        match cache.lookup([VIEW_TAG, 5, 2], 1, 0, &gone) {
            Some(CachedKind::Tex { srv: false, resource: 0x200, blob, .. }) => {
                assert_eq!(&**blob, &*blob2);
            }
            other => panic!("expected updated generation hit, got {other:?}"),
        }
    }

    #[test]
    fn gone_ids_invalidates_destroyed_resource() {
        let mut cache = ViewBlobCache::new();
        let mut gone = FxSet::new();
        let words = [VIEW_TAG, 12, 3];
        cache.insert_tex(words, 4, true, 0xDEAD_BEEF, vk::Image::from_raw(7), make_blob(32, 1), false);
        assert!(cache.lookup(words, 4, 0, &gone).is_some());

        gone.insert(0xDEAD_BEEF);
        assert!(cache.lookup(words, 4, 0, &gone).is_none());

        // `resource == 0` is never filtered by `gone_ids`.
        let zero_words = [VIEW_TAG, 13, 1];
        cache.insert_tex(zero_words, 4, true, 0, vk::Image::from_raw(8), make_blob(32, 2), false);
        gone.insert(0);
        assert!(cache.lookup(zero_words, 4, 0, &gone).is_some());
    }

    #[test]
    fn tex_epoch_invalidates_tex_but_not_sampler() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let tex_words = [VIEW_TAG, 0, 1];
        let samp_words = [VIEW_TAG, 1, 1];

        cache.insert_tex(tex_words, 10, true, 0x55, vk::Image::from_raw(9), make_blob(32, 3), false);
        cache.insert_sampler(samp_words, 20, make_blob(16, 4));

        assert!(cache.lookup(tex_words, 10, 20, &gone).is_some());
        assert!(cache.lookup(tex_words, 10, 999, &gone).is_some());
        assert!(cache.lookup(tex_words, 11, 20, &gone).is_none());
        assert!(cache.lookup(samp_words, 11, 20, &gone).is_some());
    }

    #[test]
    fn sampler_epoch_invalidates_sampler_only() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let samp_words = [VIEW_TAG, 8, 2];
        let blob = make_blob(16, 0x77);

        cache.insert_sampler(samp_words, 30, blob);
        match cache.lookup(samp_words, 0, 30, &gone) {
            Some(CachedKind::Sampler { blob: got }) => assert_eq!(&**got, &*blob),
            other => panic!("expected sampler hit, got {other:?}"),
        }
        assert!(cache.lookup(samp_words, 0, 31, &gone).is_none());
    }

    #[test]
    fn placed_view_hits_and_invalidates_on_tex_epoch_and_clear() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let words = placed_words(3, 0x12_3456_0000);
        let other_addr = placed_words(3, 0x12_3456_1000);
        let other_shape = placed_words(4, 0x12_3456_0000);
        let image = vk::Image::from_raw(0xCAFE);
        let blob = make_blob(64, 0x55);

        cache.insert_tex(words, 7, true, 0x888, image, blob, true);
        match cache.lookup(words, 7, 0, &gone) {
            Some(CachedKind::Tex { known_placed: true, image: got_img, blob: got_blob, .. }) => {
                assert_eq!(*got_img, image);
                assert_eq!(&**got_blob, &*blob);
            }
            other => panic!("expected placed hit, got {other:?}"),
        }
        assert!(cache.lookup(other_addr, 7, 0, &gone).is_none());
        assert!(cache.lookup(other_shape, 7, 0, &gone).is_none());
        assert!(cache.lookup(words, 8, 0, &gone).is_none());

        cache.clear();
        assert!(cache.lookup(words, 7, 0, &gone).is_none());
    }

    #[test]
    fn rdna2_64_byte_descriptor_blob_preserved_and_invalid_kinds_ignored() {
        let mut cache = ViewBlobCache::new();
        let gone = FxSet::new();
        let words = [VIEW_TAG, 99, 1];
        let mut blob = Blob::new(DESC_MAX as u64);
        for i in 0..DESC_MAX {
            blob[i] = (i as u8) ^ 0xA5;
        }

        cache.insert_tex(words, 1, false, 0x77, vk::Image::from_raw(77), blob, false);
        match cache.lookup(words, 1, 0, &gone) {
            Some(CachedKind::Tex { blob: got, .. }) => {
                assert_eq!(got.len, 64);
                assert_eq!(&**got, &*blob);
            }
            other => panic!("expected 64B blob hit, got {other:?}"),
        }

        // Non-VIEW_TAG, inline CBV (`kind == 1`), and placed sampler are safely ignored.
        let bad_tag = [0, 0, 1];
        let cbv_kind = [VIEW_TAG, 0, 1 << KIND_SHIFT];
        let placed = placed_words(1, 0x1000);
        cache.insert_tex(bad_tag, 1, true, 1, vk::Image::null(), blob, false);
        cache.insert_tex(cbv_kind, 1, true, 1, vk::Image::null(), blob, false);
        cache.insert_sampler(placed, 1, blob);
        assert!(cache.lookup(bad_tag, 1, 0, &gone).is_none());
        assert!(cache.lookup(cbv_kind, 1, 0, &gone).is_none());
        assert!(cache.lookup(placed, 1, 0, &gone).is_none());
    }
}

//! 64 KiB page-granularity direct-GPU pinning table ([`DirectBufferPins`]) for `#194`.
//!
//! # Ownership & Threading
//! Owned exclusively by `VulkanBackend` (`vkback-live` thread); all mutations (`pin_linear_image`,
//! `unpin_linear_image`, `pin_transient`, `pin_range`, `unpin_range`) happen on the renderer thread
//! before `umem::Memory` demotion passes (`Present`) inspect `is_range_pinned`.
//!
//! # Obligations
//! - **Hard pins (`linear_images`)**: `make_linear_in_place` textures bind a chunk's raw
//!   `VkDeviceMemory` directly without sparse `Window` indirection, so they stay pinned across
//!   draws and retirement until `vkDestroyImage` in `retire()`/`Drop` (`O5`).
//! - **Live descriptor & D3D12 buffer pins**: Live slot buffer addresses (`view_addr`) and
//!   D3D12 buffer objects (`buffers`) are scanned by the stepped demotion planner (`demote::step_vram_demotion`, started at most once every 60 presents)
//!   at zero per-slot hot-path cost (`#194`).
//! - **Transient frame-ring pins (`transient_rings`)**: Per-draw/dispatch GPU accesses (VB/IB,
//!   `ExecuteIndirect`, root buffers, RTAS inputs, copies, readbacks) pin 1 MiB pages into a
//!   4-frame sliding ring advanced at `Present` so dynamic GPU work outlives demotion scans.

use crate::fx::{HashSet as FxSet, FxMap};

/// 64 KiB sparse-page shift (`1 << 16`), matching `umem` sparse bindings and `Lookup` units.
pub(crate) const PIN_PAGE_SHIFT: u32 = 16;
/// 1 MiB transient-ring page shift (`1 << 20`) so dynamic draw/copy ranges mark 1–2 entries max.
pub(crate) const TRANSIENT_PAGE_SHIFT: u32 = 20;

/// Tracks 64 KiB (hard/range) and 1 MiB (transient) title address pages pinned against `umem`
/// `DEVICE_LOCAL -> GTT` demotion.
#[derive(Default)]
pub(crate) struct DirectBufferPins {
    /// 64 KiB page index -> total active hard/range pin refcount (`linear_images`, `texback`).
    pages: FxMap<u64, u32>,
    /// Raw `VkImage` handle -> `(addr, len)` hard pins for linear-in-place textures until `retire()`.
    linear_images: FxMap<u64, (u64, u64)>,
    /// 4-frame sliding window of transient 1 MiB page pins cleared on [`Self::advance_frame`].
    transient_rings: [FxSet<u64>; 4],
    /// Active write ring slot `[0..4)` for the current frame.
    transient_idx: usize,
}

impl DirectBufferPins {
    #[inline]
    fn page_bounds_shift(addr: u64, len: u64, shift: u32) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let first = addr >> shift;
        let last = addr.saturating_add(len - 1) >> shift;
        Some((first, last))
    }

    /// Increments 64 KiB pin refcounts for every page intersecting `[addr, addr + len)`.
    pub(crate) fn pin_range(&mut self, addr: u64, len: u64) {
        let Some((first, last)) = Self::page_bounds_shift(addr, len, PIN_PAGE_SHIFT) else {
            return;
        };
        for p in first..=last {
            *self.pages.entry(p).or_insert(0) += 1;
        }
    }

    /// Decrements 64 KiB pin refcounts for every page intersecting `[addr, addr + len)`.
    pub(crate) fn unpin_range(&mut self, addr: u64, len: u64) {
        let Some((first, last)) = Self::page_bounds_shift(addr, len, PIN_PAGE_SHIFT) else {
            return;
        };
        for p in first..=last {
            if let Some(cnt) = self.pages.get_mut(&p) {
                if *cnt <= 1 {
                    self.pages.remove(&p);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }

    /// Pins `[addr, addr + len)` in the current frame's 1 MiB transient 4-frame ring (for VB/IB,
    /// `ExecuteIndirect`, RTAS, root buffers, copies, and readbacks).
    #[inline]
    pub(crate) fn pin_transient(&mut self, addr: u64, len: u64) {
        if addr == 0 {
            return;
        }
        let Some((first, last)) = Self::page_bounds_shift(addr, len.max(1), TRANSIENT_PAGE_SHIFT) else {
            return;
        };
        let ring = &mut self.transient_rings[self.transient_idx];
        for p in first..=last {
            ring.insert(p);
        }
    }

    /// Advances the 4-frame transient pin ring by one frame, expiring the oldest ring slot.
    pub(crate) fn advance_frame(&mut self) {
        self.transient_idx = (self.transient_idx + 1) & 3;
        self.transient_rings[self.transient_idx].clear();
    }

    /// Snapshot of every hard/range-pinned 64 KiB page as a 64 KiB-aligned byte address
    /// (`idx << PIN_PAGE_SHIFT`), excluding `transient_rings` (dynamic draw/copy reads), for
    /// `srvshadow`'s exclusion set (#312).
    pub(crate) fn page_snapshot(&self) -> Vec<u64> {
        self.pages.keys().map(|&idx| idx << PIN_PAGE_SHIFT).collect()
    }

    /// Number of distinct hard/range-pinned 64 KiB pages (change-detection stamp for
    /// `VulkanBackend::desc_ctx`, #312).
    pub(crate) fn hard_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Returns `true` if any page intersecting `[addr, addr + len)` is pinned (hard, range, or transient).
    #[cfg(test)]
    pub(crate) fn is_range_pinned(&self, addr: u64, len: u64) -> bool {
        if !self.pages.is_empty()
            && let Some((first, last)) = Self::page_bounds_shift(addr, len, PIN_PAGE_SHIFT)
            && (first..=last).any(|p| self.pages.contains_key(&p))
        {
            return true;
        }
        if let Some((t_first, t_last)) = Self::page_bounds_shift(addr, len, TRANSIENT_PAGE_SHIFT) {
            return (t_first..=t_last)
                .any(|p| self.transient_rings.iter().any(|r| r.contains(&p)));
        }
        false
    }

    /// Hard-pins the raw backing range of a linear-in-place `vk::Image` until `retire()`.
    pub(crate) fn pin_linear_image(&mut self, image: ash::vk::Image, addr: u64, len: u64) {
        let key = ash::vk::Handle::as_raw(image);
        if let Some((old_addr, old_len)) = self.linear_images.insert(key, (addr, len)) {
            self.unpin_range(old_addr, old_len);
        }
        self.pin_range(addr, len);
    }

    /// Releases any linear-in-place hard pin when `image` is destroyed in `retire()` / `Drop`.
    pub(crate) fn unpin_linear_image(&mut self, image: ash::vk::Image) {
        let key = ash::vk::Handle::as_raw(image);
        if let Some((addr, len)) = self.linear_images.remove(&key) {
            self.unpin_range(addr, len);
        }
    }

    /// Number of distinct 64 KiB pages currently pinned (diagnostics & tests).
    #[allow(dead_code)]
    pub(crate) fn pinned_pages(&self) -> usize {
        self.pages.len()
    }

    /// Returns all currently pinned `(start, len)` intervals across hard/range 64 KiB pins and
    /// active 4-frame 1 MiB transient rings (`#194`).
    pub(crate) fn pinned_intervals(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(
            self.pages.len() + self.transient_rings.iter().map(|r| r.len()).sum::<usize>(),
        );
        for &p in self.pages.keys() {
            out.push((p << PIN_PAGE_SHIFT, 1u64 << PIN_PAGE_SHIFT));
        }
        let mut seen_transient = FxSet::default();
        for ring in &self.transient_rings {
            for &tp in ring {
                if seen_transient.insert(tp) {
                    out.push((tp << TRANSIENT_PAGE_SHIFT, 1u64 << TRANSIENT_PAGE_SHIFT));
                }
            }
        }
        out
    }

    /// Raw `(addr, len)` of every linear-in-place `vk::Image` hard pin bound directly to raw chunk
    /// `VkDeviceMemory` (which must never move chunks, `#194`), in no particular order.
    ///
    /// INVARIANT (#232): callers that test many ranges (the 60-present demotion scan) merge these
    /// once (`demote::merge_intervals`) and binary-search them; a per-range linear scan over every
    /// hard pin cost 31-41 ms of `present()` every 60 frames (~14.8k pins x ~1.4k mappings).
    pub(crate) fn linear_image_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.linear_images.values().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn pin_range_and_unpin_range_track_64k_pages_with_refcounts() {
        let mut pins = DirectBufferPins::default();
        pins.pin_range(0x10_0000, 0x2_0000); // pages 0x10, 0x11
        pins.pin_range(0x11_8000, 0x1_0000); // pages 0x11, 0x12
        assert_eq!(pins.pinned_pages(), 3);
        assert!(pins.is_range_pinned(0x11_0000, 0x1000));

        pins.unpin_range(0x10_0000, 0x2_0000);
        assert!(!pins.is_range_pinned(0x10_0000, 0x1000));
        assert!(pins.is_range_pinned(0x11_0000, 0x1000), "overlapping pin on page 0x11 must remain");
        assert_eq!(pins.pinned_pages(), 2);

        pins.unpin_range(0x11_8000, 0x1_0000);
        assert!(!pins.is_range_pinned(0x11_0000, 0x2_0000));
        assert_eq!(pins.pinned_pages(), 0);
    }

    #[test]
    fn linear_image_hard_pin_survives_until_retire_unpin() {
        let mut pins = DirectBufferPins::default();
        let img = ash::vk::Image::from_raw(0x1234);
        pins.pin_linear_image(img, 0x9_0000_0000, 0x4_0000);
        assert!(pins.is_range_pinned(0x9_0000_0000, 0x4_0000));
        assert_eq!(pins.pinned_pages(), 4);

        pins.unpin_linear_image(img);
        assert!(!pins.is_range_pinned(0x9_0000_0000, 0x4_0000));
        assert_eq!(pins.pinned_pages(), 0);
    }

    #[test]
    fn transient_pin_survives_three_frames_and_expires_on_fourth() {
        let mut pins = DirectBufferPins::default();
        pins.pin_transient(0xA_0000_0000, 0x2_0000);
        for frame in 0..3 {
            assert!(
                pins.is_range_pinned(0xA_0000_0000, 0x2_0000),
                "transient pin must stay active across frame advance {frame}"
            );
            pins.advance_frame();
        }
        assert!(pins.is_range_pinned(0xA_0000_0000, 0x2_0000));
        pins.advance_frame();
        assert!(!pins.is_range_pinned(0xA_0000_0000, 0x2_0000));
    }

    #[test]
    fn page_snapshot_returns_byte_addresses_and_excludes_transient_rings_312() {
        let mut pins = DirectBufferPins::default();
        pins.pin_range(0x1234_0000, 0x1_0000);
        pins.pin_transient(0x5600_0000, 0x2_0000);
        let snap = pins.page_snapshot();
        assert_eq!(snap, vec![0x1234_0000u64]);
        assert_eq!(pins.hard_page_count(), 1);
    }
}

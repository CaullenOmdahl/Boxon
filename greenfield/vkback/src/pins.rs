//! 64 KiB page-granularity direct-GPU pinning table ([`DirectBufferPins`]) for `#194`.
//!
//! # Ownership & Threading
//! Owned exclusively by `VulkanBackend` (`vkback-live` thread); all mutations (`pin_linear_image`,
//! `unpin_linear_image`, `set_slot_pin`) happen on the renderer thread before `umem::Memory`
//! demotion passes (`Present`) inspect `is_range_pinned`.
//!
//! # Obligations
//! - **Hard pins (`linear_images`)**: `make_linear_in_place` textures bind a chunk's raw
//!   `VkDeviceMemory` directly without sparse `Window` indirection, so they stay pinned across
//!   draws and retirement until `vkDestroyImage` in `retire()`/`Drop` (`O5`).
//! - **Persistent slot pins (`slot_pins`)**: Buffer descriptors resolved into `slot_cache` can
//!   persist indefinitely without re-running `descjob`/`bufview`, so slot pins use persistent
//!   per-slot tracking (no TTL expiry) updated only on overwrite/reset/null (`#194`).

use crate::fx::FxMap;

/// 64 KiB sparse-page shift (`1 << 16`), matching `umem` sparse bindings and `Lookup` units.
pub(crate) const PIN_PAGE_SHIFT: u32 = 16;

/// Tracks 64 KiB title address pages pinned against `umem` `DEVICE_LOCAL -> GTT` demotion.
#[derive(Default)]
pub(crate) struct DirectBufferPins {
    /// 64 KiB page index -> total active pin refcount (hard + persistent slot pins).
    pages: FxMap<u64, u32>,
    /// Persistent per-slot buffer pin `(addr, len)` covering live `slot_cache` descriptors.
    slot_pins: FxMap<u32, (u64, u64)>,
    /// Raw `VkImage` handle -> `(addr, len)` hard pins for linear-in-place textures until `retire()`.
    linear_images: FxMap<u64, (u64, u64)>,
}

impl DirectBufferPins {
    #[inline]
    fn page_bounds(addr: u64, len: u64) -> Option<(u64, u64)> {
        if len == 0 {
            return None;
        }
        let first = addr >> PIN_PAGE_SHIFT;
        let last = addr.saturating_add(len - 1) >> PIN_PAGE_SHIFT;
        Some((first, last))
    }

    /// Increments pin refcounts for every 64 KiB page intersecting `[addr, addr + len)`.
    pub(crate) fn pin_range(&mut self, addr: u64, len: u64) {
        let Some((first, last)) = Self::page_bounds(addr, len) else {
            return;
        };
        for p in first..=last {
            *self.pages.entry(p).or_insert(0) += 1;
        }
    }

    /// Decrements pin refcounts for every 64 KiB page intersecting `[addr, addr + len)`.
    pub(crate) fn unpin_range(&mut self, addr: u64, len: u64) {
        let Some((first, last)) = Self::page_bounds(addr, len) else {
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

    /// Returns `true` if any 64 KiB page intersecting `[addr, addr + len)` is pinned.
    #[allow(dead_code)]
    pub(crate) fn is_range_pinned(&self, addr: u64, len: u64) -> bool {
        let Some((first, last)) = Self::page_bounds(addr, len) else {
            return false;
        };
        (first..=last).any(|p| self.pages.contains_key(&p))
    }

    /// Sets or clears the persistent buffer pin associated with descriptor slot `slot`.
    pub(crate) fn set_slot_pin(&mut self, slot: u32, range: Option<(u64, u64)>) {
        match range {
            Some((addr, len)) if len > 0 => {
                if self.slot_pins.get(&slot).copied() == Some((addr, len)) {
                    return;
                }
                if let Some((old_addr, old_len)) = self.slot_pins.insert(slot, (addr, len)) {
                    self.unpin_range(old_addr, old_len);
                }
                self.pin_range(addr, len);
            }
            _ => {
                if let Some((old_addr, old_len)) = self.slot_pins.remove(&slot) {
                    self.unpin_range(old_addr, old_len);
                }
            }
        }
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
    fn slot_pin_persists_until_overwritten_or_nulled() {
        let mut pins = DirectBufferPins::default();
        pins.set_slot_pin(42, Some((0x7_0000_0000, 0x2_0000)));
        assert!(pins.is_range_pinned(0x7_0000_0000, 0x1000));
        assert!(pins.is_range_pinned(0x7_0001_0000, 0x1000));

        // Same slot value is a no-op; overwriting moves the pin to the new range.
        pins.set_slot_pin(42, Some((0x7_0000_0000, 0x2_0000)));
        pins.set_slot_pin(42, Some((0x8_0000_0000, 0x1_0000)));
        assert!(!pins.is_range_pinned(0x7_0000_0000, 0x2_0000));
        assert!(pins.is_range_pinned(0x8_0000_0000, 0x1000));

        // Nulling clears the slot's pin.
        pins.set_slot_pin(42, None);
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
}

//! Unordered (storage) views of colour textures, as boxon-gpu-vk makes them
//! (descriptor/host.rs:4021-4060 `fits`, resource.rs:2556-2560).
use crate::*;

impl VulkanBackend {
    /// Pure format-property query for whether an image with `UNORDERED` needs `EXTENDED_USAGE` for storage views.
    pub(crate) fn storage_needs_extended_usage_ro(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        desc: &ResourceDesc,
        f: vk::Format,
        own: vk::FormatFeatureFlags,
    ) -> bool {
        const UNORDERED: u32 = 4;
        desc.flags & UNORDERED != 0
            && !own.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            && fmt::linear_of(f).is_some_and(|l| Self::storage_ok_ro(instance, phys, l))
    }

    pub(crate) fn storage_ok_ro(instance: &ash::Instance, phys: vk::PhysicalDevice, f: vk::Format) -> bool {
        unsafe { instance.get_physical_device_format_properties(phys, f) }
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    }

    /// Read-only version of [`Self::uav_key`] safe for parallel slot-prep workers (`&mut self` free).
    pub(crate) fn uav_key_ro(
        instance: &ash::Instance,
        phys: vk::PhysicalDevice,
        key: ViewKey,
        image_fmt: vk::Format,
        desc: &ResourceDesc,
    ) -> Option<ViewKey> {
        let key = ViewKey { fmt: fmt::linear_of(key.fmt).unwrap_or(key.fmt), ..key };
        if !Self::storage_ok_ro(instance, phys, key.fmt) {
            return None;
        }
        let own = unsafe { instance.get_physical_device_format_properties(phys, image_fmt) }.optimal_tiling_features;
        let image_storage = (desc.flags & 4 != 0)
            && (own.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
                || Self::storage_needs_extended_usage_ro(instance, phys, desc, image_fmt, own));
        image_storage.then_some(key)
    }

    /// Whether an image the title allows unordered access to (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    /// needs `EXTENDED_USAGE` for its storage views: its own format cannot be stored to, but its linear
    /// twin can (sRGB). boxon-gpu-vk makes such textures typeless with plain UNORM unordered views
    /// (resource.rs:2556-2560), because D3D12 has no other way; Vulkan names it directly, as
    /// vkd3d-proton does (resource.c:1068-1070, `vkd3d_format_needs_extended_usage`): the image keeps
    /// its format, with STORAGE usage that only views in a storable format use.
    pub(crate) fn storage_needs_extended_usage(&self, desc: &ResourceDesc, f: vk::Format, own: vk::FormatFeatureFlags) -> bool {
        Self::storage_needs_extended_usage_ro(&self.d.instance, self.d.phys, desc, f, own)
    }

    /// The view an unordered view of a colour image `image_fmt` is made as, as boxon-gpu-vk's `fits`:
    /// sRGB in its linear twin (descriptor/host.rs:4021-4027); `None` (a null slot, noted) for a format
    /// the device cannot store to (host.rs:4029-4039 `typed_store`: "the slot stays null, its writes
    /// dropped") or an image made without storage usage (a storage descriptor of it would be invalid;
    /// `make_image` gives it STORAGE as `storage_needs_extended_usage` says).
    pub(crate) fn uav_key(&mut self, key: ViewKey, image_fmt: vk::Format, desc: &ResourceDesc) -> Option<ViewKey> {
        let out_fmt = fmt::linear_of(key.fmt).unwrap_or(key.fmt);
        let key = ViewKey { fmt: out_fmt, ..key };
        let feats = |b: &Self, f| unsafe { b.d.instance.get_physical_device_format_properties(b.d.phys, f) }.optimal_tiling_features;
        if !feats(self, key.fmt).contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
            let f = key.fmt;
            self.note("unordered view in a format the device cannot store to (null, as boxon-gpu-vk typed_store)", || format!("{f:?} of {image_fmt:?}"));
            return None;
        }
        let own = feats(self, image_fmt);
        let image_storage = (desc.flags & 4 != 0)
            && (own.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
                || self.storage_needs_extended_usage(desc, image_fmt, own));
        if !image_storage {
            let f = key.fmt;
            self.note("unordered view of an image made without storage usage (null)", || format!("{f:?} of {image_fmt:?}"));
            return None;
        }
        Some(key)
    }
}

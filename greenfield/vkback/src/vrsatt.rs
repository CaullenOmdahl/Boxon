//! The Tier-2 shading-rate image as a pass attachment (#214): `RSSetShadingRateImage` -> the
//! `R8_UINT` view `VkRenderingFragmentShadingRateAttachmentInfoKHR` takes.
//!
//! Ownership: `VulkanBackend` (the renderer thread). The serial recorder resolves the view when the
//! title binds the image (`Backend::set_shading_rate_image`); the parallel path resolves it in
//! Stage 1 (`live/execpar.rs`, `PreVrsImage`), because a worker cannot create views. Both store the
//! result in `ListRec::vrs_att`, so a draw reads it the same way on either path (rule 7). The view
//! has the `FRAGMENT_SHADING_RATE_ATTACHMENT` usage only and lives in `Resources::attach_cache`
//! (freed with its image, `attach_of`). The pass takes it at `vkCmdBeginRendering`
//! (`dev::vrs::begin_pass`); the image stays in `GENERAL` like every image of the backend.

use crate::dev::vrs::{self, VrsAtt};
use crate::*;

impl VulkanBackend {
    /// The shading-rate attachment of the title resource `resource` (`0`: none bound), or `None`
    /// when no image is bound or the device cannot use it. A bound image the device cannot use is
    /// counted (`vrs::STATS::image_rejected`) and the draws run without it (full rate beyond the
    /// pipeline rate): never a failure, so the parallel path never falls back to serial for it.
    ///
    /// Postcondition: `Some` only for an image made with the attachment usage
    /// ([`vrs::image_eligible`]), so `vkCreateImageView` with that usage is valid.
    pub(crate) fn vrs_attachment(&mut self, resource: u64) -> Option<VrsAtt> {
        if resource == 0 || !self.d.vrs.attachment_rate {
            return None;
        }
        let caps = self.d.vrs;
        let Some(img) = self.res.images.get(&resource) else {
            vrs::bump(&vrs::STATS.image_rejected);
            self.note("shading-rate image has no image object", || format!("{resource:#x}"));
            return None;
        };
        if !vrs::image_eligible(&img.desc, img.fmt, &caps) {
            vrs::bump(&vrs::STATS.image_rejected);
            let (fl, fmt, dim) = (img.desc.flags, img.fmt, img.desc.dimension);
            self.note("shading-rate image is not an R8_UINT 2D UAV texture", || format!("{resource:#x} format {fmt:?} dimension {dim} flags {fl:#x}"));
            return None;
        }
        let (image, ext) = (img.image, vk::Extent2D { width: img.desc.width as u32, height: img.desc.height });
        let key = (ViewKey { image, ty: vk::ImageViewType::TYPE_2D, fmt: vk::Format::R8_UINT, mip: 0, mips: 1, layer: 0, layers: 1, min_lod: 0, comps: 0 }, vk::ImageAspectFlags::COLOR.as_raw() | vrs::VIEW_KEY_BIT);
        if let Some(&view) = self.res.attach_cache.get(&key) {
            return Some(VrsAtt { view, ext });
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8_UINT)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))
            .push_next(&mut usage);
        match unsafe { self.d.dev.create_image_view(&ci, None) } {
            Ok(view) => {
                self.res.attach_cache.insert(key, view);
                self.res.attach_of.entry(image).or_default().push(key);
                Some(VrsAtt { view, ext })
            }
            Err(e) => {
                vrs::bump(&vrs::STATS.image_rejected);
                self.fail("shading-rate image view not made", || format!("{resource:#x}: {e}"));
                None
            }
        }
    }
}

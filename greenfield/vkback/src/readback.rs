//! Readbacks of images for the replay tools (vk-replay): colour and stencil contents.
use crate::*;

impl VulkanBackend {
    pub fn read_image(&mut self, id: u64) -> Result<(Vec<u8>, ResourceDesc), String> {
        let img = self.res.images.get(&id).ok_or("no such image")?;
        let ext = match img.desc.dimension {
            4 => (img.desc.width as u32, img.desc.height, u32::from(img.desc.depth_or_array)),
            _ => (img.desc.width as u32, img.desc.height.max(1), 1),
        };
        let bpp = if img.depth { if img.fmt == vk::Format::D16_UNORM { 2 } else { 4 } } else { img.bpp };
        let size = ext.0 as u64 * ext.1 as u64 * ext.2 as u64 * img.layers as u64 * bpp as u64;
        let st = self.d.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(img.fmt, false)).layer_count(img.layers))
            .image_extent(vk::Extent3D { width: ext.0, height: ext.1, depth: ext.2 });
        let image = img.image;
        let opt_layout = img.opt_layout;
        let desc = img.desc;
        self.one_shot_timed(|cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]);
            if opt_layout {
                let to_src = crate::optlayout::to_transfer_src(image);
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src)));
            }
            self.vk.cmd_copy_image_to_buffer(cb, image, crate::optlayout::transfer_src_layout(opt_layout), st.buf, &[region]);
            if opt_layout {
                let to_rest = crate::optlayout::from_transfer_src(image);
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
            }
        })?;
        let mut out = vec![0u8; size as usize];
        unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), size as usize) };
        self.d.free_buf(st);
        Ok((out, desc))
    }

    /// Stencil plane of a depth/stencil image (mip 0, layer 0), one byte per texel.
    pub fn read_stencil(&mut self, id: u64) -> Result<Vec<u8>, String> {
        let img = self.res.images.get(&id).ok_or("no such image")?;
        if !fmt::has_stencil(img.fmt) {
            return Err("no stencil".into());
        }
        let (w, h) = (img.desc.width as u32, img.desc.height);
        let size = u64::from(w) * u64::from(h);
        let st = self.d.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::STENCIL).layer_count(1))
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        let image = img.image;
        self.one_shot_timed(|cb| unsafe {
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ);
            self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[b], &[], &[]);
            self.vk.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, st.buf, &[region]);
        })?;
        let mut out = vec![0u8; size as usize];
        unsafe { std::ptr::copy_nonoverlapping(st.ptr, out.as_mut_ptr(), size as usize) };
        self.d.free_buf(st);
        Ok(out)
    }
}

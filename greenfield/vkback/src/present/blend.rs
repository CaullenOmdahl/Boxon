//! The overlay's blend draw: one quad over the panel's rectangle in the swapchain image, its pixels
//! read from the panel buffer by device address (blend.frag), blended premultiplied (ONE,
//! ONE_MINUS_SRC_ALPHA) over what the image holds (the held frame). No descriptors, no vertex
//! buffer; dynamic rendering into a view of the swapchain image.
use ash::vk;

/// SPIR-V of blend.vert/blend.frag, compiled by build.rs.
mod spv {
    include!(concat!(env!("OUT_DIR"), "/blend_spv.rs"));
}

/// The push constants of blend.vert/blend.frag: `rect` (NDC), the panel's address, its origin in
/// the image and its width in pixels; `pq_white` > 0 on an HDR10 swapchain (#217: `hdr::SDR_REFERENCE_WHITE_NITS` / 10000
/// nits, the panel is written as PQ at paper white).
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    rect: [f32; 4],
    addr: [u32; 2],
    origin: [i32; 2],
    width: u32,
    pq_white: f32,
    inv_scale: [f32; 2],
    src_max: [u32; 2],
}

pub struct Blend {
    dev: ash::Device,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    /// One view per swapchain image.
    views: Vec<vk::ImageView>,
    /// Paper white / 10000 on an HDR10 swapchain, else 0 (#217).
    pq_white: f32,
}

impl Blend {
    /// For swapchain `images` of `format`; `pq_white` > 0 for an HDR10 (ST.2084) swapchain (#217).
    pub fn new(
        dev: &ash::Device,
        images: &[vk::Image],
        format: vk::Format,
        pq_white: f32,
    ) -> Result<Blend, String> {
        unsafe {
            let range = vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, offset: 0, size: std::mem::size_of::<Push>() as u32 };
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(std::slice::from_ref(&range)), None).map_err(|e| format!("blend layout: {e}"))?;
            let mut b = Blend { dev: dev.clone(), layout, pipe: vk::Pipeline::null(), views: vec![], pq_white };
            let vs = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv::VERT), None).map_err(|e| e.to_string())?;
            let fs = match dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv::FRAG), None) {
                Ok(m) => m,
                Err(e) => {
                    dev.destroy_shader_module(vs, None);
                    return Err(e.to_string());
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
            let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let att = vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(true)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(std::slice::from_ref(&att));
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let formats = [format];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vp)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .color_blend_state(&cb)
                .dynamic_state(&dy)
                .layout(layout)
                .push_next(&mut rendering);
            let r = dev.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None);
            dev.destroy_shader_module(vs, None);
            dev.destroy_shader_module(fs, None);
            b.pipe = r.map_err(|(_, e)| format!("blend pipeline: {e}"))?[0];
            for &img in images {
                let vci = vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(super::color_range());
                b.views.push(dev.create_image_view(&vci, None).map_err(|e| format!("blend view: {e}"))?);
            }
            Ok(b)
        }
    }

    /// Records the panel (`addr`: its pixels, `pw` x `ph` at `(x, y)`) blended over swapchain image
    /// `idx` (`dst`, `ew` x `eh`), which is in TRANSFER_DST_OPTIMAL after a transfer write and is
    /// left so.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record(&self, cb: vk::CommandBuffer, idx: usize, dst: vk::Image, (ew, eh): (u32, u32), addr: u64, (x, y, pw, ph): (u32, u32, u32, u32)) {
        // SAFETY: forwarded directly to `record_with_pq_white` with default paper white.
        unsafe {
            self.record_with_pq_white(cb, idx, dst, (ew, eh), addr, (x, y, pw, ph), None);
        }
    }

    /// Like [`Blend::record`], overriding `pq_white` when `pq_white_override` is `Some` on an
    /// HDR10 swapchain (`self.pq_white > 0.0`) so external overlays honor user-configured `ui_nits`
    /// (#339). Built-in overlays pass `None` to keep `self.pq_white`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_with_pq_white(
        &self,
        cb: vk::CommandBuffer,
        idx: usize,
        dst: vk::Image,
        (ew, eh): (u32, u32),
        addr: u64,
        (x, y, pw, ph): (u32, u32, u32, u32),
        pq_white_override: Option<f32>,
    ) {
        // SAFETY: 1:1 source-to-destination blend forwarded to `record_scaled_with_pq_white`.
        unsafe {
            self.record_scaled_with_pq_white(
                cb,
                idx,
                dst,
                (ew, eh),
                addr,
                (x, y, pw, ph),
                (pw, ph),
                pq_white_override,
            );
        }
    }

    /// Like [`Blend::record_with_pq_white`], scaling a `(src_w, src_h)` premultiplied RGBA8 panel
    /// buffer into destination rectangle `(x, y, pw, ph)` on swapchain `(ew, eh)` (#400).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record_scaled_with_pq_white(
        &self,
        cb: vk::CommandBuffer,
        idx: usize,
        dst: vk::Image,
        (ew, eh): (u32, u32),
        addr: u64,
        (x, y, pw, ph): (u32, u32, u32, u32),
        (src_w, src_h): (u32, u32),
        pq_white_override: Option<f32>,
    ) {
        if pw == 0 || ph == 0 || src_w == 0 || src_h == 0 || ew == 0 || eh == 0 {
            return;
        }
        let d = &self.dev;
        let range = super::color_range();
        let to_att = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image(dst)
            .subresource_range(range);
        let back = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(dst)
            .subresource_range(range);
        let area = vk::Rect2D { offset: vk::Offset2D { x: x as i32, y: y as i32 }, extent: vk::Extent2D { width: pw, height: ph } };
        let att = vk::RenderingAttachmentInfo::default().image_view(self.views[idx]).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let ri = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(std::slice::from_ref(&att));
        let ndc = |v: u32, size: u32| v as f32 / size as f32 * 2.0 - 1.0;
        let eff_pq_white = if self.pq_white > 0.0 {
            pq_white_override
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(self.pq_white)
        } else {
            0.0
        };
        let inv_scale = if src_w == pw && src_h == ph {
            [1.0, 1.0]
        } else {
            [src_w as f32 / pw as f32, src_h as f32 / ph as f32]
        };
        let push = Push {
            rect: [ndc(x, ew), ndc(y, eh), ndc(x + pw, ew), ndc(y + ph, eh)],
            addr: [addr as u32, (addr >> 32) as u32],
            origin: [x as i32, y as i32],
            width: src_w,
            pq_white: eff_pq_white,
            inv_scale,
            src_max: [src_w.saturating_sub(1), src_h.saturating_sub(1)],
        };
        // SAFETY: `Push` is repr(C), plain data.
        let bytes = unsafe { std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), std::mem::size_of::<Push>()) };
        unsafe {
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[], &[], &[to_att]);
            d.cmd_begin_rendering(cb, &ri);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.pipe);
            d.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: ew as f32, height: eh as f32, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cb, 0, &[area]);
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            d.cmd_draw(cb, 4, 1, 0, 0);
            d.cmd_end_rendering(cb);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[back]);
        }
    }
}

impl Drop for Blend {
    /// The caller made sure no present uses it any more (the device is idle: `recreate`, `Drop`).
    fn drop(&mut self) {
        unsafe {
            for v in self.views.drain(..) {
                self.dev.destroy_image_view(v, None);
            }
            if self.pipe != vk::Pipeline::null() {
                self.dev.destroy_pipeline(self.pipe, None);
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
        }
    }
}


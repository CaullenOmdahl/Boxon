//! The present downscale: the title's finished frame (3840x2160 R8G8B8A8_UNORM) shrunk into the
//! letterboxed window rectangle by a compute AREA filter (shaders/present_scale.comp) instead of
//! one bilinear `vkCmdBlitImage`, which reads 2x2 source pixels per output pixel and so skips
//! source pixels at any shrink above 2x (aliasing, shimmer at fences and foliage).
//!
//! The filter writes into an intermediate image of ours, sized to the letterbox rectangle (the
//! swapchain image need not support STORAGE); present.rs then copies it 1:1 into the swapchain
//! image (and the held copy) at the letterbox offset. This runs after the title's finished,
//! console-parity output: it changes how that picture is shrunk for the window, not what the title
//! renders.
//!
//! With a `PresentX` UI plane (#216) the same dispatch composites it over the scene, and the scene is
//! sharpened (RCAS) before that, never the UI; what the shader is told (flags, plane rectangles,
//! alpha mode, output transfer) is built by `compose.rs`, the model this file only records.
//!
//! Transfer function (rule 6): the title's SDR output is display-encoded (sRGB-like) values in a
//! UNORM image, and the old blit passed those numbers straight to the UNORM swapchain. The filter
//! and the UI composite run in linear light: UNORM planes are decoded with the sRGB curve first,
//! `_SRGB` formats are decoded by the sampler, and the result is encoded once at the end
//! (`encode_output`, the one transfer-function site). The piecewise sRGB curve is used
//! as the stand-in for the console's display gamma; the error against a pure 2.2 or 2.4 power is
//! a fraction of an 8-bit step after the averaging and does not change the shape of the result.
//! Float sources are taken as already linear and averaged as they are (the old blit passed them
//! through unchanged too; no float source has been presented so far). A 10-bit source of an SDR
//! title is treated like UNORM (sRGB values) and counted in the log line.
//!
//! HDR10 (#217): a title told HDR10 presents PQ (10-bit) or scRGB (float) frames, decoded by the
//! shader to absolute linear BT.2020; on an HDR10 swapchain the output is ST.2084 PQ written by a
//! second pipeline (`present_scale_hdr`, the same shader built with `PRESENT_HDR`) into an `rgba16f`
//! intermediate, blitted 1:1 into the 10-bit swapchain (a blit converts float to UNORM; the values
//! are PQ code values already). An SDR frame keeps the `rgba8` pipeline and intermediate unchanged.
//!
//! INVARIANT (#217): the HDR pipeline is built only when the swapchain is HDR10 ([`Scale::ensure_hdr`],
//! from `Presenter::recreate` and `prepare`), never in [`Scale::new`]. An SDR run therefore never
//! builds it, and a failure of that variant alone cannot cost the SDR compositor (and with it the
//! UI plane and the linear-light filter); see [`Pipes`] and `scale::tests`.
//!
//! Build input: shaders/present_scale.spv is gitignored like the other .spv files; make it with
//! `glslc --target-env=vulkan1.2 shaders/present_scale.comp -o shaders/present_scale.spv` (the loop in
//! brief-common.md compiles every shaders/*.comp the same way).
//!
//! The A/B switch `VKB_PRESENT_BLIT` (the old bilinear blit for every shrink) was removed in the merge
//! (rule 28): the user played the filtered picture on their own screen (test-1129b, 2026-11-29), its
//! removal condition. The blit stays for what the filter does not cover (same size, enlargement, a
//! source it cannot read, a filter that could not be made).
use super::compose::Push;
use crate::dev::Dev;
use ash::vk;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present_scale.spv"));
const SPV_HDR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/present_scale_hdr.spv"));

/// The compositor's compute pipelines: the SDR one, made with the [`Scale`], and the HDR (PQ,
/// `rgba16f`) one, made on demand. Generic over the handle so the build order and failure handling
/// are tested without a device.
///
/// INVARIANT (#217): constructing the set builds the SDR variant only, and a failed HDR build leaves
/// the SDR variant usable (`scale::tests::an_hdr_pipeline_failure_never_costs_the_sdr_compositor`).
#[derive(Debug)]
struct Pipes<P: Copy> {
    sdr: P,
    hdr: Option<P>,
}

impl<P: Copy> Pipes<P> {
    /// The SDR variant only; `build(false)` is its build.
    fn new(build: &mut dyn FnMut(bool) -> Result<P, String>) -> Result<Self, String> {
        Ok(Pipes {
            sdr: build(false)?,
            hdr: None,
        })
    }

    /// The HDR variant, built on the first call (`build(true)`); a failure is returned and leaves the
    /// set as it was, so it is tried again on the next swapchain.
    fn ensure_hdr(
        &mut self,
        build: &mut dyn FnMut(bool) -> Result<P, String>,
    ) -> Result<P, String> {
        if let Some(h) = self.hdr {
            return Ok(h);
        }
        let h = build(true)?;
        self.hdr = Some(h);
        Ok(h)
    }

    /// The variant for a frame; the HDR one only once made.
    fn pick(&self, pq: bool) -> Option<P> {
        if pq { self.hdr } else { Some(self.sdr) }
    }
}

/// The intermediate's format: `rgba16f` for PQ output (#217), else `rgba8` (#216, unchanged).
pub fn inter_format(pq_out: bool) -> vk::Format {
    if pq_out {
        vk::Format::R16G16B16A16_SFLOAT
    } else {
        vk::Format::R8G8B8A8_UNORM
    }
}

struct Inter {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
    w: u32,
    h: u32,
    fmt: vk::Format,
}

pub struct Scale {
    dev: ash::Device,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// The SDR pipeline, and the `PRESENT_HDR` build (rgba16f output) for PQ frames once made (#217).
    pipes: Option<Pipes<vk::Pipeline>>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    inter: Option<Inter>,
    /// The view of the source frame in the descriptor set, replaced every present (the image
    /// handle may be a new image; the previous present is done before the next one records).
    src_view: vk::ImageView,
    /// Optional Plane 1 overlay view (replaced every present alongside `src_view`).
    over_view: vk::ImageView,
    queries: vk::QueryPool,
    period_ns: f64,
    /// Both timestamps of the last recorded frame are written (and not read yet).
    pending: bool,
    /// (samples, sum ms, max ms) of the recorded section since the last log line.
    stats: (u32, f64, f64),
}

/// Whether the shader can read an image of `fmt` (sampled, optimal tiling); how its values hold
/// light is `compose::encoding`.
pub fn sampleable(d: &Dev, fmt: vk::Format) -> bool {
    let f = unsafe { d.instance.get_physical_device_format_properties(d.phys, fmt) }.optimal_tiling_features;
    f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
}

impl Scale {
    pub fn new(d: &Dev) -> Result<Scale, String> {
        let e = |what: &str, x: vk::Result| format!("present scale {what}: {x}");
        unsafe {
            let binds = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let mut s = Scale {
                dev: d.dev.clone(),
                set_layout: vk::DescriptorSetLayout::null(),
                layout: vk::PipelineLayout::null(),
                pipes: None,
                pool: vk::DescriptorPool::null(),
                set: vk::DescriptorSet::null(),
                inter: None,
                src_view: vk::ImageView::null(),
                over_view: vk::ImageView::null(),
                queries: vk::QueryPool::null(),
                period_ns: f64::from(d.instance.get_physical_device_properties(d.phys).limits.timestamp_period),
                pending: false,
                stats: (0, 0.0, 0.0),
            };
            // From here on Drop frees what was made.
            s.set_layout = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None).map_err(|x| e("set layout", x))?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(std::mem::size_of::<Push>() as u32)];
            let sl = [s.set_layout];
            s.layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sl).push_constant_ranges(&pr), None).map_err(|x| e("layout", x))?;
            let layout = s.layout;
            s.pipes = Some(Pipes::new(&mut |hdr| Self::build_pipeline(&d.dev, layout, hdr))?);
            let sizes = [
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(2),
                vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1),
            ];
            s.pool = d.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|x| e("pool", x))?;
            s.set = d.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(s.pool).set_layouts(&sl)).map_err(|x| e("set", x))?[0];
            s.queries = d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(|x| e("queries", x))?;
            Ok(s)
        }
    }

    /// One compute pipeline: the `PRESENT_HDR` build when `hdr`, else the SDR one.
    fn build_pipeline(dev: &ash::Device, layout: vk::PipelineLayout, hdr: bool) -> Result<vk::Pipeline, String> {
        let e = |what: &str, x: vk::Result| format!("present scale {what}: {x}");
        let spv = if hdr { SPV_HDR } else { SPV };
        let code: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        unsafe {
            let m = dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .map_err(|x| e("module", x))?;
            let ci = vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(m)
                        .name(c"main"),
                )
                .layout(layout);
            let p = dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
            dev.destroy_shader_module(m, None);
            Ok(p.map_err(|(_, x)| e("pipeline", x))?[0])
        }
    }

    /// Makes the HDR (PQ) pipeline if it is not yet (#217): called when the swapchain is HDR10, so an
    /// SDR run never builds it and its failure never reaches the SDR variant. Re-tried on every call
    /// until it succeeds.
    pub fn ensure_hdr(&mut self) -> Result<(), String> {
        let (dev, layout) = (self.dev.clone(), self.layout);
        self.pipes
            .as_mut()
            .ok_or_else(|| "present scale: no pipelines".to_owned())?
            .ensure_hdr(&mut |hdr| Self::build_pipeline(&dev, layout, hdr))
            .map(|_| ())
    }

    /// The intermediate image the filter writes (valid after `prepare`).
    pub fn image(&self) -> vk::Image {
        self.inter.as_ref().map_or(vk::Image::null(), |i| i.image)
    }

    /// Makes ready one frame: the intermediate for `bw` x `bh` in [`inter_format`]`(pq_out)` (made
    /// again when the size or format changed; the previous present is done, see `Presenter::show`), a
    /// view of `src` (and optional `over`) and the descriptors.
    // reason: one frame's prepare step; the arguments are its independent inputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare(
        &mut self,
        d: &Dev,
        cb: vk::CommandBuffer,
        src: vk::Image,
        fmt: vk::Format,
        src_layout: vk::ImageLayout,
        bw: u32,
        bh: u32,
        over: Option<(vk::Image, vk::Format, vk::ImageLayout)>,
        pq_out: bool,
    ) -> Result<(), String> {
        let ifmt = inter_format(pq_out);
        if pq_out {
            self.ensure_hdr()?;
        }
        unsafe {
            if self
                .inter
                .as_ref()
                .is_some_and(|i| (i.w, i.h, i.fmt) != (bw, bh, ifmt))
            {
                self.free_inter();
            }
            if self.inter.is_none() {
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(ifmt)
                    .extent(vk::Extent3D { width: bw, height: bh, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC);
                let image = d.dev.create_image(&ci, None).map_err(|e| format!("present scale image: {e}"))?;
                let mem = match d.alloc(d.dev.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
                    Ok(m) => m,
                    Err(e) => {
                        d.dev.destroy_image(image, None);
                        return Err(format!("present scale memory: {e}"));
                    }
                };
                let view = d
                    .dev
                    .bind_image_memory(image, mem, 0)
                    .map_err(|e| e.to_string())
                    .and_then(|()| {
                        d.dev
                            .create_image_view(&view_info(image, ifmt), None)
                            .map_err(|e| format!("present scale view: {e}"))
                    });
                let view = match view {
                    Ok(v) => v,
                    Err(e) => {
                        d.dev.destroy_image(image, None);
                        d.dev.free_memory(mem, None);
                        return Err(e);
                    }
                };
                self.inter = Some(Inter {
                    image,
                    mem,
                    view,
                    w: bw,
                    h: bh,
                    fmt: ifmt,
                });
                let b = vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image)
                    .subresource_range(super::color_range());
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &[b]);
            }
            if self.src_view != vk::ImageView::null() {
                d.dev.destroy_image_view(self.src_view, None);
                self.src_view = vk::ImageView::null();
            }
            if self.over_view != vk::ImageView::null() {
                d.dev.destroy_image_view(self.over_view, None);
                self.over_view = vk::ImageView::null();
            }
            self.src_view = d.dev.create_image_view(&view_info(src, fmt), None).map_err(|e| format!("present scale source view: {e}"))?;
            let mut over_layout = src_layout;
            if let Some((oimg, ofmt, olayout)) = over {
                self.over_view = d.dev.create_image_view(&view_info(oimg, ofmt), None).map_err(|e| format!("present scale overlay view: {e}"))?;
                over_layout = olayout;
            }
            let over_desc_view = if self.over_view != vk::ImageView::null() { self.over_view } else { self.src_view };
            let s = [vk::DescriptorImageInfo::default().image_view(self.src_view).image_layout(src_layout)];
            let o = [vk::DescriptorImageInfo::default().image_view(self.inter.as_ref().unwrap().view).image_layout(vk::ImageLayout::GENERAL)];
            let ov = [vk::DescriptorImageInfo::default().image_view(over_desc_view).image_layout(over_layout)];
            let w = [
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&s),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&o),
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(2).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ov),
            ];
            d.dev.update_descriptor_sets(&w, &[]);
            Ok(())
        }
    }

    /// Records the dispatch of one frame `p` (`compose::Frame::push`; after the barrier that makes the
    /// planes readable and `prepare` with the same planes and `pq_out`). A PQ frame (#217) takes the
    /// `rgba16f` pipeline.
    pub unsafe fn record(&self, cb: vk::CommandBuffer, p: &Push) {
        let (w, h) = (p.dst[0].max(0) as u32, p.dst[1].max(0) as u32);
        let pq = (p.flags >> super::compose::flags::OUT_TRANSFER_SHIFT) & 3
            == super::compose::Transfer::Pq as u32;
        // `prepare` made the HDR pipeline for a PQ frame (it fails, and the frame is not recorded, if it
        // cannot); the SDR one is the never-reached fallback.
        let pipe = self.pipes.as_ref().and_then(|p| p.pick(pq).or(Some(p.sdr)));
        debug_assert!(pipe.is_some(), "record without pipelines");
        let Some(pipe) = pipe else { return };
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            self.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(std::ptr::from_ref(p).cast::<u8>(), std::mem::size_of::<Push>()));
            self.dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
        }
    }

    /// The frame's GPU time section (barrier wait to the last copy) is two timestamps in `cb`.
    pub unsafe fn stamp_begin(&mut self, cb: vk::CommandBuffer) {
        unsafe {
            self.dev.cmd_reset_query_pool(cb, self.queries, 0, 2);
            self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, 0);
        }
    }

    pub unsafe fn stamp_end(&mut self, cb: vk::CommandBuffer) {
        unsafe { self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, self.queries, 1) };
        self.pending = true;
    }

    /// Reads the last frame's timestamps (call once its fence is signalled) and logs the average and
    /// the worst every 256 frames.
    pub fn collect(&mut self, log: &mut dyn FnMut(&str), what: &str) {
        if !std::mem::take(&mut self.pending) {
            return;
        }
        let mut t = [0u64; 2];
        let r = unsafe { self.dev.get_query_pool_results(self.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64) };
        if r.is_err() {
            return;
        }
        let ms = t[1].saturating_sub(t[0]) as f64 * self.period_ns / 1e6;
        self.stats.0 += 1;
        self.stats.1 += ms;
        self.stats.2 = self.stats.2.max(ms);
        if self.stats.0 >= 256 {
            log(&format!("vkback live: present {what} GPU time over {} frames: avg {:.3} ms, max {:.3} ms", self.stats.0, self.stats.1 / f64::from(self.stats.0), self.stats.2));
            self.stats = (0, 0.0, 0.0);
        }
    }

    fn free_inter(&mut self) {
        if let Some(i) = self.inter.take() {
            unsafe {
                self.dev.destroy_image_view(i.view, None);
                self.dev.destroy_image(i.image, None);
                self.dev.free_memory(i.mem, None);
            }
        }
    }
}

fn view_info(image: vk::Image, format: vk::Format) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(super::color_range())
}

impl Drop for Scale {
    /// The device is idle (Presenter's drop).
    fn drop(&mut self) {
        unsafe {
            self.free_inter();
            if self.src_view != vk::ImageView::null() {
                self.dev.destroy_image_view(self.src_view, None);
            }
            if self.over_view != vk::ImageView::null() {
                self.dev.destroy_image_view(self.over_view, None);
            }
            self.dev.destroy_query_pool(self.queries, None);
            self.dev.destroy_descriptor_pool(self.pool, None);
            if let Some(p) = self.pipes.take() {
                self.dev.destroy_pipeline(p.sdr, None);
                if let Some(h) = p.hdr {
                    self.dev.destroy_pipeline(h, None);
                }
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #217: an SDR run builds only the SDR pipeline, and the HDR variant failing (now or on every
    /// retry) never costs the SDR compositor; the HDR variant is made once, on demand.
    #[test]
    fn an_hdr_pipeline_failure_never_costs_the_sdr_compositor() {
        let built = std::cell::RefCell::new(Vec::new());
        // The HDR build is broken; the SDR one is fine.
        let mut build = |hdr: bool| {
            built.borrow_mut().push(hdr);
            if hdr {
                Err("module: out of memory".to_owned())
            } else {
                Ok(1u32)
            }
        };
        let mut p = Pipes::new(&mut build).expect("the SDR compositor is made");
        assert_eq!(*built.borrow(), [false], "only the SDR variant is built up front");
        assert_eq!((p.pick(false), p.pick(true)), (Some(1), None));
        assert!(p.ensure_hdr(&mut build).is_err());
        assert!(p.ensure_hdr(&mut build).is_err(), "retried, still failing");
        assert_eq!(
            (p.pick(false), p.pick(true)),
            (Some(1), None),
            "SDR frames still composite"
        );
        assert_eq!(*built.borrow(), [false, true, true]);
    }

    #[test]
    fn the_hdr_pipeline_is_built_once_when_first_needed() {
        let built = std::cell::RefCell::new(Vec::new());
        let mut build = |hdr: bool| {
            built.borrow_mut().push(hdr);
            Ok(if hdr { 2u32 } else { 1 })
        };
        let mut p = Pipes::new(&mut build).unwrap();
        assert_eq!(p.ensure_hdr(&mut build), Ok(2));
        assert_eq!(p.ensure_hdr(&mut build), Ok(2));
        assert_eq!((p.pick(false), p.pick(true)), (Some(1), Some(2)));
        assert_eq!(*built.borrow(), [false, true], "HDR built once");
    }

    /// The SDR variant failing is the compositor failing (the blit takes over, as before).
    #[test]
    fn a_failed_sdr_build_fails_the_compositor() {
        let mut build = |hdr: bool| if hdr { Ok(2u32) } else { Err("pipeline".to_owned()) };
        assert!(Pipes::new(&mut build).is_err());
    }
}

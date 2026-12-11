//! Runtime `VK_EXT_graphics_pipeline_library` fast-linking for unrecorded graphics PSOs (issue #60).
//!
//! Splits monolithic graphics pipelines into the four standard Vulkan library subsets
//! (`VERTEX_INPUT_INTERFACE`, `PRE_RASTERIZATION_SHADERS`, `FRAGMENT_SHADER`, `FRAGMENT_OUTPUT_INTERFACE`),
//! caches each library by its state/shader key in `GplCache`, and links them with
//! `VkPipelineLibraryCreateInfoKHR` when the device reports `graphicsPipelineLibraryFastLinking`.
//!
//! A fast-linked pipeline is a stand-in for a first draw (issue #262): the driver keeps the stages apart
//! (prologs, epilogs, no cross-stage optimization) and does not cache it. `pipejob` therefore takes a cached
//! monolithic pipeline when there is one, links here only when there is none, and then compiles the
//! monolithic one in the background and swaps it in. `GplCache` is shared by the renderer (reports) and the
//! pipeline workers; its maps are behind one mutex and its counters are atomics.
use crate::fmt;
use crate::pipejob::{self, Code, DEPTH_CLIP_EXT, DYNAMIC, DYNAMIC_INPUT, Gfx, Job, strides_dynamic};
use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether runtime GPL fast-linking is active (`dev_gpl_fast` and `VKB_GPL != 0`).
pub fn enabled(dev_gpl_fast: bool) -> bool {
    dev_gpl_fast && crate::envc!("VKB_GPL").map_or(true, |v| v != "0")
}

#[derive(Default)]
struct GplMaps {
    vi: HashMap<[u8; 16], vk::Pipeline>,
    pre_rast: HashMap<[u8; 16], vk::Pipeline>,
    frag: HashMap<[u8; 16], vk::Pipeline>,
    frag_out: HashMap<[u8; 16], vk::Pipeline>,
}

/// Whether fast-linked graphics pipelines are replaced by optimized ones (`VKB_GPL_UPGRADE != 0`).
/// Off, a run fast-links before it looks for a cached monolithic pipeline and keeps the linked one, as
/// before #262.
// ab (#262): owner vkback; reason: the live A/B of draw GPU time on one binary and one pipeline cache;
// removal: with the #262 verdict (kept on if the draw time moves, the whole path reverted if not).
fn upgrade_enabled() -> bool {
    crate::envc!("VKB_GPL_UPGRADE").map_or(true, |v| v != "0")
}

/// Thread-safe cache of compiled `VK_EXT_graphics_pipeline_library` subsets for the lifetime of a `VulkanBackend`.
#[derive(Default)]
pub struct GplCache {
    maps: Mutex<GplMaps>,
    hits: [AtomicU64; 4],
    misses: [AtomicU64; 4],
    linked: AtomicU64,
    fallbacks: AtomicU64,
    /// Fast links are upgraded (`upgrade_enabled`, read when the backend is made).
    pub(crate) upgrade: bool,
    /// Draw pipelines found optimized in the pipeline cache, fast links queued for an upgrade, upgrades
    /// swapped in, upgrade compiles that failed (the linked pipeline stays).
    pub(crate) cached: AtomicU64,
    pub(crate) queued: AtomicU64,
    pub(crate) swapped: AtomicU64,
    pub(crate) upgrade_failed: AtomicU64,
}

impl GplCache {
    /// The live backend's cache: upgrades on unless `VKB_GPL_UPGRADE=0`.
    pub(crate) fn from_env() -> Self {
        Self { upgrade: upgrade_enabled(), ..Default::default() }
    }

    /// The periodic report's part on the draw pipelines (`pipewait::hold_report`).
    pub(crate) fn upgrade_report(&self) -> String {
        if !self.upgrade {
            return "gfx pipelines: fast-link only (VKB_GPL_UPGRADE=0)".to_owned();
        }
        format!(
            "gfx pipelines: optimized from cache {}, fast-linked {}, swapped to optimized {}, optimized compiles failed {}",
            self.cached.load(Relaxed),
            self.queued.load(Relaxed),
            self.swapped.load(Relaxed),
            self.upgrade_failed.load(Relaxed)
        )
    }

    /// Destroys all cached library pipelines (must be called after pipeline workers have joined).
    pub fn destroy(&self, dev: &ash::Device) {
        let mut guard = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        let m = &mut *guard;
        for map in [&mut m.vi, &mut m.pre_rast, &mut m.frag, &mut m.frag_out] {
            for (_, p) in map.drain() {
                unsafe { dev.destroy_pipeline(p, None) };
            }
        }
    }

    pub fn summary(&self) -> String {
        let (h0, h1, h2, h3) = (
            self.hits[0].load(Relaxed),
            self.hits[1].load(Relaxed),
            self.hits[2].load(Relaxed),
            self.hits[3].load(Relaxed),
        );
        let (m0, m1, m2, m3) = (
            self.misses[0].load(Relaxed),
            self.misses[1].load(Relaxed),
            self.misses[2].load(Relaxed),
            self.misses[3].load(Relaxed),
        );
        format!(
            "gpl: linked {}, fallbacks {}, hits/misses vi={h0}/{m0} pre={h1}/{m1} frag={h2}/{m2} out={h3}/{m3}",
            self.linked.load(Relaxed),
            self.fallbacks.load(Relaxed)
        )
    }

    fn get_or_make<F>(
        &self,
        dev: &ash::Device,
        kind: usize,
        key: [u8; 16],
        make_fn: F,
    ) -> Result<vk::Pipeline, String>
    where
        F: FnOnce() -> Result<vk::Pipeline, String>,
    {
        {
            let m = self.maps.lock().unwrap_or_else(|e| e.into_inner());
            let map = match kind {
                0 => &m.vi,
                1 => &m.pre_rast,
                2 => &m.frag,
                _ => &m.frag_out,
            };
            if let Some(&p) = map.get(&key) {
                self.hits[kind].fetch_add(1, Relaxed);
                return Ok(p);
            }
        }
        self.misses[kind].fetch_add(1, Relaxed);
        let built = make_fn()?;
        let mut m = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        let map = match kind {
            0 => &mut m.vi,
            1 => &mut m.pre_rast,
            2 => &mut m.frag,
            _ => &mut m.frag_out,
        };
        if let Some(&existing) = map.get(&key) {
            unsafe { dev.destroy_pipeline(built, None) };
            Ok(existing)
        } else {
            map.insert(key, built);
            Ok(built)
        }
    }
}

fn hash_vi_key(gx: &Gfx) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(&(gx.vbinds.len() as u32).to_le_bytes());
    for b in &gx.vbinds {
        h.update(&b.binding.to_le_bytes());
        h.update(&b.stride.to_le_bytes());
        h.update(&b.input_rate.as_raw().to_le_bytes());
    }
    h.update(&(gx.vattrs.len() as u32).to_le_bytes());
    for a in &gx.vattrs {
        h.update(&a.location.to_le_bytes());
        h.update(&a.binding.to_le_bytes());
        h.update(&a.format.as_raw().to_le_bytes());
        h.update(&a.offset.to_le_bytes());
    }
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

fn hash_pre_rast_key(job: &Job, gx: &Gfx, is_mesh: bool, depth_clip_ext: bool) -> Option<[u8; 16]> {
    let g = &gx.g;
    let mut h = blake3::Hasher::new();
    h.update(&[u8::from(is_mesh), u8::from(depth_clip_ext)]);
    h.update(&job.sampler_key);
    let mut count = 0u32;
    for (st, code, w) in &job.stages {
        if *st == vk::ShaderStageFlags::FRAGMENT {
            continue;
        }
        let Code::Db(_, cstage, chash) = code else { return None };
        count += 1;
        h.update(&st.as_raw().to_le_bytes());
        h.update(&pipejob::stage_size(*st, *w).unwrap_or(0).to_le_bytes());
        h.update(cstage.as_bytes());
        h.update(b":");
        h.update(chash.as_bytes());
    }
    h.update(&count.to_le_bytes());
    h.update(&[u8::from(g.depth_clip), u8::from(g.front_ccw)]);
    h.update(&g.fill_mode.to_le_bytes());
    h.update(&g.cull_mode.to_le_bytes());
    h.update(&g.depth_bias.to_le_bytes());
    h.update(&g.slope_scaled_bias.to_bits().to_le_bytes());
    h.update(&g.depth_bias_clamp.to_bits().to_le_bytes());
    h.update(&g.conservative.to_le_bytes());
    Some(h.finalize().as_bytes()[..16].try_into().unwrap())
}

fn hash_frag_key(job: &Job, gx: &Gfx, uses: &crate::pipestate::SpirvUses, dual: bool) -> Option<[u8; 16]> {
    let g = &gx.g;
    let mut h = blake3::Hasher::new();
    h.update(&job.sampler_key);
    let mut has_ps = false;
    for (st, code, w) in &job.stages {
        if *st != vk::ShaderStageFlags::FRAGMENT {
            continue;
        }
        let Code::Db(_, cstage, chash) = code else { return None };
        has_ps = true;
        h.update(&pipejob::stage_size(*st, *w).unwrap_or(0).to_le_bytes());
        h.update(cstage.as_bytes());
        h.update(b":");
        h.update(chash.as_bytes());
    }
    h.update(&[
        u8::from(has_ps),
        u8::from(dual),
        u8::from(g.alpha_to_coverage && !uses.writes_sample_mask),
        u8::from(g.depth_enable),
        u8::from(g.depth_bounds),
        u8::from(g.stencil_enable),
        g.stencil_read_mask,
        g.stencil_write_mask,
    ]);
    h.update(&g.samples.to_le_bytes());
    h.update(&g.sample_mask.to_le_bytes());
    h.update(&g.depth_format.to_le_bytes());
    h.update(&g.depth_write_mask.to_le_bytes());
    h.update(&g.depth_func.to_le_bytes());
    for f in g.stencil_faces {
        for v in f {
            h.update(&v.to_le_bytes());
        }
    }
    Some(h.finalize().as_bytes()[..16].try_into().unwrap())
}

fn hash_frag_out_key(gx: &Gfx, uses: &crate::pipestate::SpirvUses, dual: bool) -> [u8; 16] {
    let g = &gx.g;
    let mut h = blake3::Hasher::new();
    h.update(&[
        u8::from(dual),
        u8::from(g.independent_blend),
        u8::from(g.alpha_to_coverage && !uses.writes_sample_mask),
    ]);
    h.update(&g.rt_count.to_le_bytes());
    h.update(&g.depth_format.to_le_bytes());
    h.update(&g.samples.to_le_bytes());
    h.update(&g.sample_mask.to_le_bytes());
    for i in 0..g.rt_count as usize {
        h.update(&g.rt_formats[i].to_le_bytes());
        let b = if g.independent_blend { &g.blend[i] } else { &g.blend[0] };
        h.update(&[u8::from(b.blend_enable), b.write_mask]);
        h.update(&b.src.to_le_bytes());
        h.update(&b.dst.to_le_bytes());
        h.update(&b.op.to_le_bytes());
        h.update(&b.src_alpha.to_le_bytes());
        h.update(&b.dst_alpha.to_le_bytes());
        h.update(&b.op_alpha.to_le_bytes());
    }
    h.finalize().as_bytes()[..16].try_into().unwrap()
}

/// Attempts to construct a graphics pipeline by fast-linking cached GPL subsets.
/// Returns `None` if unsupported or if any driver call fails so the caller falls back to monolithic `make_gfx`.
pub fn try_make_gfx(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    gpl: &GplCache,
    job: &Job,
    gx: &Gfx,
    sci: &[vk::PipelineShaderStageCreateInfo],
    uses: &crate::pipestate::SpirvUses,
) -> Option<Result<vk::Pipeline, String>> {
    if uses.interlock || sci.is_empty() || sci.iter().any(|s| s.stage == vk::ShaderStageFlags::GEOMETRY) {
        return None;
    }
    let g = &gx.g;
    if !(2..=3).contains(&g.fill_mode) || !(1..=3).contains(&g.cull_mode) {
        return None;
    }
    let is_mesh = sci.iter().any(|x| x.stage == vk::ShaderStageFlags::MESH_EXT);
    let dual = crate::spv_pass::dualsrc::is_dual_source(&g.blend[0]);
    let depth_clip_ext = DEPTH_CLIP_EXT.load(Relaxed);

    let pre_key = hash_pre_rast_key(job, gx, is_mesh, depth_clip_ext)?;
    let frag_key = hash_frag_key(job, gx, uses, dual)?;
    let out_key = hash_frag_out_key(gx, uses, dual);
    let flags = vk::PipelineCreateFlags::LIBRARY_KHR | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;

    let vi_lib = if !is_mesh {
        let vi_key = hash_vi_key(gx);
        match gpl.get_or_make(dev, 0, vi_key, || {
            let mut lib_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let vi = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&gx.vbinds)
                .vertex_attribute_descriptions(&gx.vattrs);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let mut dyn_states = DYNAMIC_INPUT.to_vec();
            if strides_dynamic(gx.vbinds.len()) {
                dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
            let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let ci = vk::GraphicsPipelineCreateInfo::default()
                .flags(flags)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .dynamic_state(&dy)
                .push_next(&mut lib_info);
            unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }
                .map(|p| p[0])
                .map_err(|(_, e)| format!("gpl vi: {e}"))
        }) {
            Ok(p) => Some(p),
            Err(_) => {
                gpl.fallbacks.fetch_add(1, Relaxed);
                return None;
            }
        }
    } else {
        None
    };

    let pre_lib = match gpl.get_or_make(dev, 1, pre_key, || {
        let mut lib_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let pre_stages: Vec<_> = sci
            .iter()
            .copied()
            .filter(|s| s.stage != vk::ShaderStageFlags::FRAGMENT)
            .collect();
        let vp = vk::PipelineViewportStateCreateInfo::default();
        let (clamp, mut clip_info) = pipejob::depth_clip(g.depth_clip, depth_clip_ext);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(clamp)
            .polygon_mode(if g.fill_mode == 2 { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
            .cull_mode(match g.cull_mode { 2 => vk::CullModeFlags::FRONT, 3 => vk::CullModeFlags::BACK, _ => vk::CullModeFlags::NONE })
            .front_face(if g.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
            .depth_bias_enable(g.depth_bias != 0 || g.slope_scaled_bias != 0.0)
            .depth_bias_constant_factor(g.depth_bias as f32)
            .depth_bias_clamp(g.depth_bias_clamp)
            .depth_bias_slope_factor(g.slope_scaled_bias)
            .line_width(1.0);
        let mut cons = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
            .extra_primitive_overestimation_size(0.0);
        let rs = if g.conservative != 0 { rs.push_next(&mut cons) } else { rs };
        let rs = match clip_info.as_mut() { Some(c) => rs.push_next(c), None => rs };
        // INVARIANT (#214): the fragment shading rate is dynamic in the library that owns it (listed in the
        // pre-rasterization and the fragment shader library: a state a library does not use is ignored), so the
        // linked pipeline has it as the `make_gfx` one does (`pipejob::VRS_DYNAMIC`).
        let mut dyn_states = vec![vk::DynamicState::VIEWPORT_WITH_COUNT, vk::DynamicState::SCISSOR_WITH_COUNT];
        if pipejob::VRS_DYNAMIC.load(Relaxed) {
            dyn_states.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
        }
        let dy =vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&pre_stages)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .dynamic_state(&dy)
            .layout(job.layout)
            .push_next(&mut lib_info);
        unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }
            .map(|p| p[0])
            .map_err(|(_, e)| format!("gpl pre: {e}"))
    }) {
        Ok(p) => p,
        Err(_) => {
            gpl.fallbacks.fetch_add(1, Relaxed);
            return None;
        }
    };

    let dfmt = if g.depth_format != 0 {
        fmt::dxgi(g.depth_format, true).map_or(vk::Format::UNDEFINED, |f| f.0)
    } else {
        vk::Format::UNDEFINED
    };
    let a2c = g.alpha_to_coverage && !uses.writes_sample_mask;
    let mask = [g.sample_mask];
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(g.samples.max(1)))
        .sample_mask(&mask)
        .alpha_to_coverage_enable(a2c);

    let frag_lib = match gpl.get_or_make(dev, 2, frag_key, || {
        let mut lib_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
        let frag_stages: Vec<_> = sci
            .iter()
            .copied()
            .filter(|s| s.stage == vk::ShaderStageFlags::FRAGMENT)
            .collect();
        let cmp = |n: u32| vk::CompareOp::from_raw(n.saturating_sub(1) as i32);
        let sop = |n: u32| vk::StencilOp::from_raw(n.saturating_sub(1) as i32);
        let face = |f: &[u32; 4]| {
            vk::StencilOpState::default()
                .fail_op(sop(f[0]))
                .depth_fail_op(sop(f[1]))
                .pass_op(sop(f[2]))
                .compare_op(cmp(f[3]))
                .compare_mask(u32::from(g.stencil_read_mask))
                .write_mask(u32::from(g.stencil_write_mask))
        };
        let depth_bounds = g.depth_bounds && fmt::is_depth(dfmt);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(g.depth_enable)
            .depth_write_enable(g.depth_write_mask != 0)
            .depth_compare_op(cmp(g.depth_func))
            .depth_bounds_test_enable(depth_bounds)
            .stencil_test_enable(g.stencil_enable)
            .front(face(&g.stencil_faces[0]))
            .back(face(&g.stencil_faces[1]));
        let mut dyn_states = vec![
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BOUNDS,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        if pipejob::VRS_DYNAMIC.load(Relaxed) {
            dyn_states.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut ri = vk::PipelineRenderingCreateInfo::default()
            .depth_attachment_format(if fmt::is_depth(dfmt) { dfmt } else { vk::Format::UNDEFINED })
            .stencil_attachment_format(if fmt::has_stencil(dfmt) { dfmt } else { vk::Format::UNDEFINED });
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&frag_stages)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .dynamic_state(&dy)
            .layout(job.layout)
            .push_next(&mut lib_info)
            .push_next(&mut ri);
        unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }
            .map(|p| p[0])
            .map_err(|(_, e)| format!("gpl frag: {e}"))
    }) {
        Ok(p) => p,
        Err(_) => {
            gpl.fallbacks.fetch_add(1, Relaxed);
            return None;
        }
    };

    let out_lib = match gpl.get_or_make(dev, 3, out_key, || {
        let mut lib_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
        let mut cfmt = vec![];
        let mut att = vec![];
        for i in 0..g.rt_count as usize {
            let f = fmt::dxgi(g.rt_formats[i], false).map_or(vk::Format::UNDEFINED, |f| f.0);
            cfmt.push(f);
            if dual && i > 0 {
                att.push(vk::PipelineColorBlendAttachmentState::default());
                continue;
            }
            let b = if g.independent_blend { &g.blend[i] } else { &g.blend[0] };
            let mut a = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::from_raw(u32::from(b.write_mask)));
            if b.blend_enable {
                a = a
                    .blend_enable(true)
                    .src_color_blend_factor(fmt::blend_factor(b.src))
                    .dst_color_blend_factor(fmt::blend_factor(b.dst))
                    .color_blend_op(fmt::blend_op(b.op))
                    .src_alpha_blend_factor(fmt::blend_factor(b.src_alpha))
                    .dst_alpha_blend_factor(fmt::blend_factor(b.dst_alpha))
                    .alpha_blend_op(fmt::blend_op(b.op_alpha));
            }
            att.push(a);
        }
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let dyn_states = [vk::DynamicState::BLEND_CONSTANTS];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut ri = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&cfmt)
            .depth_attachment_format(if fmt::is_depth(dfmt) { dfmt } else { vk::Format::UNDEFINED })
            .stencil_attachment_format(if fmt::has_stencil(dfmt) { dfmt } else { vk::Format::UNDEFINED });
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .push_next(&mut lib_info)
            .push_next(&mut ri);
        unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }
            .map(|p| p[0])
            .map_err(|(_, e)| format!("gpl out: {e}"))
    }) {
        Ok(p) => p,
        Err(_) => {
            gpl.fallbacks.fetch_add(1, Relaxed);
            return None;
        }
    };

    let mut libs = Vec::with_capacity(4);
    if let Some(vi) = vi_lib {
        libs.push(vi);
    }
    libs.push(pre_lib);
    libs.push(frag_lib);
    libs.push(out_lib);

    let mut link_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
    let _dyn_unused = &DYNAMIC;
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .layout(job.layout)
        .push_next(&mut link_info);
    match unsafe { dev.create_graphics_pipelines(cache, &[ci], None) } {
        Ok(p) => {
            gpl.linked.fetch_add(1, Relaxed);
            Some(Ok(p[0]))
        }
        Err(_) => {
            gpl.fallbacks.fetch_add(1, Relaxed);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipestate::SpirvUses;

    fn sample_job(sampler_key: [u8; 16], ps_hash: &str) -> Job {
        Job {
            id: 1,
            n: 1,
            stages: vec![
                (vk::ShaderStageFlags::VERTEX, Code::Words(vec![]), None),
                (vk::ShaderStageFlags::FRAGMENT, Code::Words(vec![]), None),
            ],
            layout: vk::PipelineLayout::null(),
            sampler_key,
            gfx: Some(Gfx {
                g: frame::gfx::GraphicsState::parse(&[0u8; 488]).unwrap(),
                vbinds: vec![],
                vattrs: vec![],
            }),
        }
        .with_db_hashes("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", ps_hash)
    }

    trait WithDbHashes {
        fn with_db_hashes(self, vs: &str, ps: &str) -> Self;
    }
    impl WithDbHashes for Job {
        fn with_db_hashes(mut self, vs: &str, ps: &str) -> Self {
            self.stages[0].1 = Code::Db(
                crate::shader::Tools::offline(
                    crate::shader::Containers::Dir(std::path::PathBuf::new()),
                    std::path::PathBuf::new(),
                    std::path::PathBuf::new(),
                    std::path::PathBuf::new(),
                ),
                "vertex".to_owned(),
                vs.to_owned(),
            );
            self.stages[1].1 = Code::Db(
                crate::shader::Tools::offline(
                    crate::shader::Containers::Dir(std::path::PathBuf::new()),
                    std::path::PathBuf::new(),
                    std::path::PathBuf::new(),
                    std::path::PathBuf::new(),
                ),
                "pixel".to_owned(),
                ps.to_owned(),
            );
            self
        }
    }

    #[test]
    fn gpl_library_keys_are_deterministic_and_sensitive_to_state() {
        let j1 = sample_job([1; 16], "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        let j2 = sample_job([2; 16], "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        let j3 = sample_job([1; 16], "cccccccccccccccccccccccccccccccc");
        let gx1 = j1.gfx.as_ref().unwrap();
        let uses = SpirvUses::default();

        assert_eq!(hash_vi_key(gx1), hash_vi_key(gx1));
        assert_eq!(hash_pre_rast_key(&j1, gx1, false, true), hash_pre_rast_key(&j1, gx1, false, true));
        assert_ne!(hash_pre_rast_key(&j1, gx1, false, true), hash_pre_rast_key(&j2, gx1, false, true));
        assert_ne!(hash_frag_key(&j1, gx1, &uses, false), hash_frag_key(&j3, gx1, &uses, false));
        assert_ne!(hash_frag_key(&j1, gx1, &uses, false), hash_frag_key(&j2, gx1, &uses, false));
        assert_eq!(hash_frag_out_key(gx1, &uses, false), hash_frag_out_key(gx1, &uses, false));
        assert_ne!(hash_frag_out_key(gx1, &uses, false), hash_frag_out_key(gx1, &uses, true));
        let mut j_depth = sample_job([1; 16], "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        j_depth.gfx.as_mut().unwrap().g.depth_format = 40;
        assert_ne!(
            hash_frag_out_key(gx1, &uses, false),
            hash_frag_out_key(j_depth.gfx.as_ref().unwrap(), &uses, false)
        );
    }
}

//! Pipelines made off the submit thread, and the pipeline cache on disk.
//!
//! Mirrors the host GPU backend (pipeline/make.rs): a first use queues the pipeline for
//! the workers and waits for it; unlike a half-second budget, the draw or dispatch
//! waits until it is made (pipewait.rs: no drops). Everything a worker needs is owned
//! by its [`Job`]: SPIR-V, the layout (made on the submit thread, cheap) and the graphics state
//! with its vertex input already worked out.
//!
//! Every stage of these (the title's) pipelines gets the same required subgroup size and buffer
//! robustness chain (`stage_infos`; `dev/robust.rs`, #263).
//!
//! Graphics pipelines with `VK_EXT_graphics_pipeline_library` (issue #262): a draw's job takes the
//! optimized (monolithic) pipeline from the cache when it is there ([`make_draw`]); else it is
//! fast-linked, published at once, and its job queued again for the optimized compile, which one worker
//! at a time does when no draw or warm-up job waits. The renderer swaps the result in between draws
//! (`pipewait::collect_made`). Everything made with nothing to upgrade it (inline, offline) is optimized
//! ([`make`], [`make_seeded`]).
//!
//! The `VkPipelineCache` is shared by the workers (it is internally synchronised) and saved to
//! `~/.cache/boxon/vkback/` (`$XDG_CACHE_HOME` first); the driver checks that saved data
//! belongs to this device and driver and ignores it otherwise.
use ash::vk;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// The graphics part of a job.
pub struct Gfx {
    pub g: frame::gfx::GraphicsState,
    pub vbinds: Vec<vk::VertexInputBindingDescription>,
    pub vattrs: Vec<vk::VertexInputAttributeDescription>,
}

/// One pipeline to make: `id` (the title's pipeline object) and `n` (which request, so a result
/// for an object that went meanwhile is recognised).
pub struct Job {
    pub id: u64,
    pub n: u64,
    /// Each stage with its SPIR-V and the wave sizes its DXIL asks for (`shader::Waves`, for
    /// [`subgroup_size`]; `None` for the rectangle geometry stage and caches made before them).
    pub stages: Vec<(vk::ShaderStageFlags, Code, Option<crate::shader::Waves>)>,
    pub layout: vk::PipelineLayout,
    pub sampler_key: [u8; 16],
    pub gfx: Option<Gfx>,
}

/// Pipelines made whose shaders use fragment shader interlock, and those whose alpha to coverage
/// was turned off because the pixel shader writes the sample mask (`pipestate::spirv_uses`).
pub static INTERLOCK_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static A2C_OFF_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Graphics pipelines made with conservative rasterization (since the start).
pub static CONSERVATIVE_PIPES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Dual-source graphics pipelines made (spv_pass/dualsrc.rs), those whose pixel shader's second target was
/// moved to source 1, and those with outputs at Location 2 and up left in place (since the start).
pub static DUAL_SOURCE_PIPES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub type Done = (u64, u64, Result<vk::Pipeline, String>);

/// A stage's SPIR-V: in hand, or a translated shader's that the maker reads on its own thread
/// from the shader database (live: a read of the cache file, 200 KB on average and up to several
/// MB, took ~17 ms on the renderer thread, a cause of the world's frame spikes, greenfield/main-cpu
/// g5; and SPIR-V read ahead for every queued pipeline would sit in memory).
pub enum Code {
    Words(Vec<u32>),
    /// In memory and shared (a rectangle geometry stage, `shader::Mem`).
    Shared(std::sync::Arc<Vec<u32>>),
    /// The translation of console shader (stage, hash): `Tools::code`.
    Db(crate::shader::Tools, String, String),
}

impl Code {
    fn words(&self) -> Result<std::borrow::Cow<'_, [u32]>, String> {
        match self {
            Code::Words(w) => Ok(std::borrow::Cow::Borrowed(w)),
            Code::Shared(w) => Ok(std::borrow::Cow::Borrowed(w)),
            // Whole words with the magic number, or an error (then the row is removed and counted,
            // and the shader translated again at its next need).
            Code::Db(tools, stage, hash) => tools.code(stage, hash).map(std::borrow::Cow::Owned),
        }
    }
}

/// Compute stages made with 64 lanes because their cache had no wave sizes (`Translated::waves`
/// `None`, a cache from before gpu-3), and those made with the size vkd3d-proton would pick.
pub static WAVES_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WAVE32_STAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The required subgroup size of a stage, 0 lanes = none (`None`).
/// Mesh and task stages keep 64 lanes: RADV compiles mesh shaders as wave64 anyway
/// (vkback-descriptors-and-hangs.md, `api_subgroup_size 64`), and the choice below was only
/// measured for compute. Graphics stages ask for none (as before).
pub(crate) fn stage_size(st: vk::ShaderStageFlags, waves: Option<crate::shader::Waves>) -> Option<u32> {
    // AGENTS.md rule 29: a compute stage runs at the wave size the console ran it ([`console_size`]),
    // never forced against a declaration. The A/B switch VKB_WAVES (64, vkd3d, driver) and its bisect
    // list VKB_WAVES_ONLY were removed in the instance-node merge (2026-11-29, rule 28): their removal
    // condition was met (interior scenes light correctly at console sizes with the structure builder on).
    match st {
        vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT => Some(64),
        vk::ShaderStageFlags::COMPUTE => match waves {
            Some(w) => {
                let n = console_size(w);
                if n == 32 {
                    WAVE32_STAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Some(n)
            }
            // (counted, reported with the pipeline counts: a cache made before the wave sizes were kept)
            None => {
                WAVES_UNKNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(64)
            }
        },
        _ => None,
    }
}

/// The subgroup size the console ran a compute stage with: what its `[WaveSize]` declares (resolved
/// as vkd3d-proton resolves a declared size; a range it leaves to the driver gets 64), else 64
/// lanes, the console's default for programs without one. No heuristic: dxil-spirv's guess put
/// console 64-lane programs on 32 lanes and darkened interior lighting (84ccf3e7, bisect3).
/// INVARIANT (#196): Shaders requiring console 64-lane cross-lane semantics or >32-thread wave-shared
/// LDS already carry an explicit `[WaveSize(64)]` (`w.min == 64`) from `vkshader`. When `w.min == 0`
/// and `dxil-spirv` reports `w.heuristic_max == 32` (all <= 32-thread groups), run at native 32 lanes
/// instead of half-empty Wave64 waves.
pub fn console_size(w: crate::shader::Waves) -> u32 {
    if w.min == 0 {
        return if w.heuristic_max == 32 { 32 } else { 64 };
    }
    subgroup_size(crate::shader::Waves { heuristic_min: 0, heuristic_max: 0, ..w }, true).unwrap_or(64)
}

/// The subgroup size vkd3d-proton requires for a compute stage on a device with waves of 32 to 64
/// lanes (RDNA), `None` where it requires none and lets the driver choose. Mirrors
/// vkd3d-shader dxil.c:1713-1765 (`promote_wave_size_heuristics`: with no `[WaveSize]`,
/// dxil-spirv's heuristic maximum, else minimum, becomes the preferred size) and state.c:3195-3283
/// (`vkd3d_setup_shader_stage`: only for shaders with subgroup operations or a `[WaveSize]`; the
/// preferred size if the device has it; a range the device exceeds clamped to its top on AMD).
/// Left out: the wave64-only and Intel branches and the app quirks (no such device or app here).
/// Where vkd3d-proton requires nothing, RADV chooses (64 lanes for this title's 64-thread groups,
/// `<scratch>/gpu3/sh/stats-w0`).
pub fn subgroup_size(w: crate::shader::Waves, subgroups: bool) -> Option<u32> {
    const LANES_MIN: u32 = 32;
    const LANES_MAX: u32 = 64;
    let mut preferred = w.preferred;
    if w.min == 0 {
        if w.heuristic_max != 0 && LANES_MAX > w.heuristic_max && LANES_MIN <= w.heuristic_max {
            preferred = w.heuristic_max;
        } else if w.heuristic_min != 0 && LANES_MAX >= w.heuristic_min && LANES_MIN < w.heuristic_min {
            preferred = w.heuristic_min;
        }
    }
    let max = if w.max == 0 { w.min } else { w.max };
    if !(subgroups || w.min != 0) {
        return None;
    }
    if preferred != 0 && (LANES_MIN..=LANES_MAX).contains(&preferred) {
        Some(preferred)
    } else if max != 0 && max < LANES_MIN {
        None
    } else if w.min != 0 && (w.min > LANES_MIN || max < LANES_MAX) {
        Some(max.min(LANES_MAX))
    } else {
        None
    }
}

/// Makes the optimized pipeline of `job` (any thread): a graphics one is monolithic.
pub fn make(dev: &ash::Device, cache: vk::PipelineCache, job: &Job) -> Result<vk::Pipeline, String> {
    timed(|| make_with_gpl(dev, cache, None, job, vk::PipelineCreateFlags::empty())).map(|(p, _)| p)
}

/// Makes the pipeline a draw waits for: the optimized one if the pipeline cache holds it, else a fast
/// link where `gpl` is given. True: it is a fast link to be replaced by [`make`]'s (never with
/// `VKB_GPL_UPGRADE=0`).
// INVARIANT (#262): only a caller that queues the upgrade (the workers) may ask for a fast link.
pub(crate) fn make_draw(dev: &ash::Device, cache: vk::PipelineCache, gpl: Option<&crate::gpl::GplCache>, job: &Job) -> Result<(vk::Pipeline, bool), String> {
    let (p, how) = timed(|| make_with_gpl(dev, cache, gpl.map(|g| (g, g.upgrade)), job, vk::PipelineCreateFlags::empty()))?;
    let upgrade = gpl.is_some_and(|g| g.upgrade);
    if upgrade && how == Origin::Cached && let Some(g) = gpl {
        g.cached.fetch_add(1, Ordering::Relaxed);
    }
    Ok((p, upgrade && how == Origin::Linked))
}

/// For the pipeline caches (`vk-store bake-pipelines`, the store's warm-up): the libraries a later
/// miss links from, then the optimized pipeline a recorded draw finds there.
// INVARIANT (#262): a warmed or baked cache holds the monolithic graphics pipeline, never only the
// libraries: the driver does not cache a fast link, so it alone leaves every recorded draw unoptimized.
pub fn make_seeded(dev: &ash::Device, cache: vk::PipelineCache, gpl: Option<&crate::gpl::GplCache>, job: &Job) -> Result<vk::Pipeline, String> {
    if job.gfx.is_some()
        && let Some(g) = gpl
        // A failure here is the optimized compile's to report.
        && let Ok((linked, _)) = make_with_gpl(dev, cache, Some((g, false)), job, vk::PipelineCreateFlags::empty())
    {
        unsafe { dev.destroy_pipeline(linked, None) };
    }
    make(dev, cache, job)
}

/// Counts a make in the frame recorder.
fn timed<T>(f: impl FnOnce() -> T) -> T {
    let t0 = std::time::Instant::now();
    let r = f();
    crate::frec::add(crate::frec::C::PipeN, 1);
    crate::frec::add(crate::frec::C::PipeUs, t0.elapsed().as_micros() as u64);
    r
}

/// [`make`] with extra creation flags for a compute pipeline (the offline cost tool's capture
/// flags, vk-xlcost): the same SPIR-V patches and subgroup sizes as a run.
pub fn make_with(dev: &ash::Device, cache: vk::PipelineCache, job: &Job, extra: vk::PipelineCreateFlags) -> Result<vk::Pipeline, String> {
    make_with_gpl(dev, cache, None, job, extra).map(|(p, _)| p)
}

/// Where a pipeline came from: the cache (optimized, nothing compiled), a fast link, or a compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    Cached,
    Linked,
    Compiled,
}

/// The order a graphics pipeline with libraries is made in. `cached` is asked only with `probe`; a
/// `link` of `None` (not linkable) falls back to `compile`.
// INVARIANT (#262): cached optimized, then fast link, then compile. Linking first would leave every
// baked or upgraded pipeline in the cache unused, because linking always succeeds.
fn pick_gfx<P>(
    probe: bool,
    cached: impl FnOnce() -> Option<P>,
    link: impl FnOnce() -> Option<Result<P, String>>,
    compile: impl FnOnce() -> Result<P, String>,
) -> Result<(P, Origin), String> {
    if probe && let Some(p) = cached() {
        return Ok((p, Origin::Cached));
    }
    match link() {
        Some(r) => r.map(|p| (p, Origin::Linked)),
        None => compile().map(|p| (p, Origin::Compiled)),
    }
}

/// The pipeline of `job`; `gpl` (a graphics job's libraries, and whether to ask the cache for the
/// optimized pipeline first) allows a fast link.
fn make_with_gpl(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    gpl: Option<(&crate::gpl::GplCache, bool)>,
    job: &Job,
    extra: vk::PipelineCreateFlags,
) -> Result<(vk::Pipeline, Origin), String> {
    unsafe {
        let mut modules = vec![];
        let mut uses = crate::pipestate::SpirvUses::default();
        for (stage, code, _) in &job.stages {
            let code_of = code;
            let mut code = match code.words() {
                Ok(c) => c,
                Err(e) => {
                    for m in modules {
                        dev.destroy_shader_module(m, None);
                    }
                    return Err(e);
                }
            };
            // Globally coherent accesses run in the device scope, as on the console (spv_pass/coherent.rs).
            crate::spv_pass::coherent::device_scope(&mut code);
            // Dual-source blending: SV_Target1 is blend source 1 (spv_pass/dualsrc.rs, vkd3d-proton state.c:3154).
            if *stage == vk::ShaderStageFlags::FRAGMENT && job.gfx.as_ref().is_some_and(|g| crate::spv_pass::dualsrc::is_dual_source(&g.g.blend[0])) {
                let a = crate::spv_pass::dualsrc::apply(&mut code);
                use std::sync::atomic::Ordering::Relaxed;
                DUAL_SOURCE_PIPES[0].fetch_add(1, Relaxed);
                DUAL_SOURCE_PIPES[1].fetch_add(a.moved as u64, Relaxed);
                DUAL_SOURCE_PIPES[2].fetch_add(u64::from(a.higher > 0), Relaxed);
            }
            // VKB_VALDUMP: every intermediate value of one pixel shader (spv_pass/valdump.rs, debug).
            if *stage == vk::ShaderStageFlags::FRAGMENT
                && let Code::Db(_, _, hash) = code_of {
                    crate::spv_pass::valdump::maybe_patch(&mut code, hash);
                }
            let u = crate::pipestate::spirv_uses(&code);
            uses.interlock |= u.interlock;
            uses.subgroups |= u.subgroups;
            uses.writes_sample_mask |= u.writes_sample_mask && *stage == vk::ShaderStageFlags::FRAGMENT;
            // INVARIANT (#215): after the scan above, so the prologue's own SampleMask output does not
            // read as the title's (it would turn alpha to coverage off). The title's 2x2 quad sample
            // mask is read from the push block's last words (`spv_pass/quadmask.rs`), one variant per
            // sample count, none per mask value; pushed all ones when the setting is off.
            if *stage == vk::ShaderStageFlags::FRAGMENT
                && let Some(g) = job.gfx.as_ref() {
                    crate::spv_pass::quadmask::apply(&mut code, g.g.samples.max(1));
                }
            match dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) {
                Ok(m) => modules.push(m),
                Err(e) => {
                    for m in modules {
                        dev.destroy_shader_module(m, None);
                    }
                    return Err(e.to_string());
                }
            }
        }
        let mut sizes: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo> = job.stages.iter().map(|(st, _c, w)| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(stage_size(*st, *w).unwrap_or(0))).collect();
        // INVARIANT (#263): chained per stage, so compute, monolithic graphics and the shader-carrying GPL
        // libraries (`gpl.rs` copies these stage infos) all compile with the same robustness.
        let lowered = crate::dev::robust::LOWERED.load(std::sync::atomic::Ordering::Relaxed);
        let mut robust = vec![crate::dev::robust::stage_info(lowered); job.stages.len()];
        let sci = stage_infos(job.stages.iter().map(|(st, _, _)| *st), &modules, &mut sizes, &mut robust);
        let r = match &job.gfx {
            Some(g) => {
                let compile = || make_gfx(dev, cache, g, &sci, job.layout, &uses, extra);
                match gpl.filter(|_| extra.is_empty()) {
                    None => compile().map(|p| (p, Origin::Compiled)),
                    Some((libs, probe)) => pick_gfx(
                        probe,
                        // pipelineCreationCacheControl (required by Vulkan 1.3, enabled with the device's
                        // 1.3 features): fails instead of compiling when the cache does not hold it.
                        || make_gfx(dev, cache, g, &sci, job.layout, &uses, vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED).ok(),
                        || crate::gpl::try_make_gfx(dev, cache, libs, job, g, &sci, &uses),
                        compile,
                    ),
                }
            }
            None => {
                let ci = vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | extra).stage(sci[0]).layout(job.layout);
                dev.create_compute_pipelines(cache, &[ci], None).map(|p| (p[0], Origin::Compiled)).map_err(|(_, e)| format!("compute pipeline: {e}"))
            }
        };
        for m in modules {
            dev.destroy_shader_module(m, None);
        }
        if uses.interlock && r.is_ok() {
            INTERLOCK_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if lowered && r.is_ok() {
            crate::dev::robust::PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }
}

/// The shader stage infos of a pipeline: each stage's module with its required subgroup size (`sizes`,
/// 0 = none) and its buffer robustness (`robust`, `None` = the device default; `dev/robust.rs`) chained.
/// The three slices are parallel to `stages`.
fn stage_infos<'a>(
    stages: impl Iterator<Item = vk::ShaderStageFlags>,
    modules: &[vk::ShaderModule],
    sizes: &'a mut [vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>],
    robust: &'a mut [Option<vk::PipelineRobustnessCreateInfoEXT<'static>>],
) -> Vec<vk::PipelineShaderStageCreateInfo<'a>> {
    stages
        .zip(modules)
        .zip(sizes.iter_mut().zip(robust.iter_mut()))
        .map(|((st, m), (sz, rob))| {
            let mut ci = vk::PipelineShaderStageCreateInfo::default().stage(st).module(*m).name(c"main");
            if sz.required_subgroup_size != 0 {
                ci = ci.push_next(sz);
            }
            if let Some(rob) = rob.as_mut() {
                ci = ci.push_next(rob);
            }
            ci
        })
        .collect()
}

/// Dynamic state of every graphics pipeline, recorded at each draw (`pipestate::ListState::record`).
/// Viewports and scissors with their counts (viewport.rs, command.c:8406). Depth write enable and the
/// stencil write mask are dynamic as in vkd3d-proton (state.c:4764,
/// command.c:8481-8493): the bound DSV's read-only flags turn them off.
pub const DYNAMIC: [vk::DynamicState; 7] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::BLEND_CONSTANTS,
    vk::DynamicState::DEPTH_BOUNDS,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::STENCIL_WRITE_MASK,
];
/// Dynamic input assembly state of pipelines with a vertex stage (a mesh pipeline must not have it,
/// VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065). Primitive restart is dynamic as in
/// vkd3d-proton (state.c:4807, set per draw at command.c:8542): it depends on the topology.
pub const DYNAMIC_INPUT: [vk::DynamicState; 2] = [vk::DynamicState::PRIMITIVE_TOPOLOGY, vk::DynamicState::PRIMITIVE_RESTART_ENABLE];

/// `VK_KHR_fragment_shading_rate` is enabled on the device (`dev::init_vrs`): every graphics pipeline then has
/// `VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR` and each draw records it (`pipestate::ListState::record`).
/// Off for a device without the extension, where no shading-rate command is ever recorded.
// INVARIANT (#214): this flag, the pipelines' dynamic state and the per-draw `vkCmdSetFragmentShadingRateKHR` are one
// contract. A pipeline made without the state must never see the command (invalid usage), and a pipeline with it
// must have the command recorded before its first draw (the value is undefined until set): `record` sets it
// whenever it is given a `Resolved` rate, and the callers give one exactly when this flag is on (`draw_vrs`).
pub static VRS_DYNAMIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The graphics pipeline's dynamic states: [`DYNAMIC`], the input assembly ones of a pipeline with a vertex
/// stage (`mesh` false), the vertex binding strides (`strides`) and the fragment shading rate (`vrs`: the
/// device has it). The one place that lists them for `make_gfx`.
pub fn dynamic_states(mesh: bool, strides: bool, vrs: bool) -> Vec<vk::DynamicState> {
    let mut s = DYNAMIC.to_vec();
    if !mesh {
        s.extend(DYNAMIC_INPUT);
    }
    if strides {
        s.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
    }
    if vrs {
        s.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
    }
    s
}

/// Whether a graphics pipeline with `bindings` vertex buffer bindings has their strides as dynamic
/// state (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE): one with vertex inputs. The one place that
/// says so, for the pipeline's creation and for the vertex bind cache, which must bind again after
/// a pipeline without it (`pipestate::DynSet::pipeline`).
pub fn strides_dynamic(bindings: usize) -> bool {
    bindings > 0
}

/// VK_EXT_depth_clip_enable is on (umem's device, `Dev::from_umem`): pipelines clamp depth always and
/// clip by DepthClipEnable, as vkd3d-proton (state.c:3772-3782); else depth clamp stands in for "no
/// clip" (state.c:3742), which also leaves depth unclamped where the title clips.
pub static DEPTH_CLIP_EXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The rasterizer's depth clamp and, with the extension, its depth clip info for DepthClipEnable `clip`.
pub(crate) fn depth_clip(clip: bool, ext: bool) -> (bool, Option<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'static>>) {
    if ext {
        (true, Some(vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(clip)))
    } else {
        (!clip, None)
    }
}

fn make_gfx(dev: &ash::Device, cache: vk::PipelineCache, gx: &Gfx, sci: &[vk::PipelineShaderStageCreateInfo], layout: vk::PipelineLayout, uses: &crate::pipestate::SpirvUses, extra: vk::PipelineCreateFlags) -> Result<vk::Pipeline, String> {
    use crate::fmt;
    let g = &gx.g;
    let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&gx.vbinds).vertex_attribute_descriptions(&gx.vattrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    // Counts set per draw (VIEWPORT_WITH_COUNT, viewport.rs), as vkd3d-proton (state.c dynamic viewports).
    let vp = vk::PipelineViewportStateCreateInfo::default();
    // D3D12_COMPARISON_FUNC 1..=8 and D3D12_STENCIL_OP 1..=8 map to Vulkan's 0..=7. Compare 0 is
    // D3D12_COMPARISON_FUNC_NONE (d3d12.h, for a disabled test) and a stencil op of 0 passes while
    // stencil is off; anything else D3D12 does not define: a rule-32 error, passed on as before.
    let cmp = |n: u32| {
        if n > 8 {
            umem::loud::fail("pipeline comparison function outside D3D12's 0..8", || format!("vkback: value {n}"));
        }
        vk::CompareOp::from_raw(n.saturating_sub(1) as i32)
    };
    let sop = |n: u32| {
        if n > 8 || (n == 0 && g.stencil_enable) {
            umem::loud::fail("pipeline stencil op outside D3D12's 1..8", || format!("vkback: value {n}"));
        }
        vk::StencilOp::from_raw(n.saturating_sub(1) as i32)
    };
    if !(2..=3).contains(&g.fill_mode) {
        umem::loud::fail("pipeline fill mode outside D3D12's 2..3 (solid)", || format!("vkback: value {}", g.fill_mode));
    }
    if !(1..=3).contains(&g.cull_mode) {
        umem::loud::fail("pipeline cull mode outside D3D12's 1..3 (none)", || format!("vkback: value {}", g.cull_mode));
    }
    let (clamp, mut clip_info) = depth_clip(g.depth_clip, DEPTH_CLIP_EXT.load(std::sync::atomic::Ordering::Relaxed));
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
    // ConservativeRaster ON: overestimate, no extra size, as vkd3d-proton rs_conservative_info_from_d3d12
    // (state.c:3757-3770). `host_state` has turned it off where the device lacks the extension.
    let mut cons = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
        .extra_primitive_overestimation_size(0.0);
    let rs = if g.conservative != 0 { rs.push_next(&mut cons) } else { rs };
    let rs = match clip_info.as_mut() {
        Some(c) => rs.push_next(c),
        None => rs,
    };
    // Alpha to coverage and the sample mask (host GPU pipeline/host.rs passes BlendState.AlphaToCoverageEnable
    // and SampleMask to vkd3d-proton, which sets them at state.c:4600 and 4636). Alpha to coverage goes off when
    // the pixel shader writes the sample mask (vkd3d-proton state.c:5092-5094). One mask word: at most 32 samples.
    let a2c = g.alpha_to_coverage && !uses.writes_sample_mask;
    let mask = [g.sample_mask];
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(g.samples.max(1))).sample_mask(&mask).alpha_to_coverage_enable(a2c);
    let face = |f: &[u32; 4]| {
        vk::StencilOpState::default().fail_op(sop(f[0])).depth_fail_op(sop(f[1])).pass_op(sop(f[2])).compare_op(cmp(f[3])).compare_mask(u32::from(g.stencil_read_mask)).write_mask(u32::from(g.stencil_write_mask))
    };
    let dfmt = if g.depth_format != 0 {
        fmt::dxgi(g.depth_format, true).map_or_else(
            || {
                umem::loud::fail("pipeline depth format not mapped (made without depth)", || format!("vkback: DXGI format {}", g.depth_format));
                vk::Format::UNDEFINED
            },
            |f| f.0,
        )
    } else {
        vk::Format::UNDEFINED
    };
    // The depth bounds test (host GPU c96b4f2b, pipeline/host.rs `graphics_depth_bounds_pipeline`): only with a
    // depth aspect to test, as vkd3d-proton state.c:5585-5590 turns it off for formats without one.
    let depth_bounds = g.depth_bounds && fmt::is_depth(dfmt);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(g.depth_enable)
        .depth_write_enable(g.depth_write_mask != 0)
        .depth_compare_op(cmp(g.depth_func))
        .depth_bounds_test_enable(depth_bounds)
        .stencil_test_enable(g.stencil_enable)
        .front(face(&g.stencil_faces[0]))
        .back(face(&g.stencil_faces[1]));
    let mut cfmt = vec![];
    let mut att = vec![];
    // Dual-source blending writes render target 0 only: vkd3d-proton zeroes the other targets' blend
    // state and keeps only RT 0 active (state.c:5670-5679), so they are not written (spv_pass/dualsrc.rs).
    let dual = crate::spv_pass::dualsrc::is_dual_source(&g.blend[0]);
    for i in 0..g.rt_count as usize {
        let f = fmt::dxgi(g.rt_formats[i], false).map_or_else(
            || {
                if g.rt_formats[i] != 0 {
                    umem::loud::fail("pipeline render target format not mapped (target not written)", || format!("vkback: target {i} DXGI format {}", g.rt_formats[i]));
                }
                vk::Format::UNDEFINED
            },
            |f| f.0,
        );
        cfmt.push(f);
        if dual && i > 0 {
            att.push(vk::PipelineColorBlendAttachmentState::default());
            continue;
        }
        let b = if g.independent_blend { &g.blend[i] } else { &g.blend[0] };
        let mut a = vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::from_raw(u32::from(b.write_mask)));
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
    let is_mesh = sci.iter().any(|x| x.stage == vk::ShaderStageFlags::MESH_EXT);
    let dyn_states = dynamic_states(is_mesh, strides_dynamic(gx.vbinds.len()), VRS_DYNAMIC.load(std::sync::atomic::Ordering::Relaxed));
    let dy =vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&cfmt).depth_attachment_format(if fmt::is_depth(dfmt) { dfmt } else { vk::Format::UNDEFINED }).stencil_attachment_format(if fmt::has_stencil(dfmt) { dfmt } else { vk::Format::UNDEFINED });
    let mut ci = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | extra).stages(sci);
    if !is_mesh {
        ci = ci.vertex_input_state(&vi).input_assembly_state(&ia);
    }
    let ci = ci.viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cb).dynamic_state(&dy).layout(layout).push_next(&mut ri);
    let made = unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }.map(|p| p[0]).map_err(|(_, e)| format!("graphics pipeline: {e}"));
    // Counted once made, not by a cache probe that did not find it.
    if made.is_ok() {
        if g.conservative != 0 {
            CONSERVATIVE_PIPES.fetch_add(1, Ordering::Relaxed);
        }
        if g.alpha_to_coverage && uses.writes_sample_mask {
            A2C_OFF_PIPES.fetch_add(1, Ordering::Relaxed);
        }
    }
    made
}

/// The workers: jobs in, results out (with a condition variable for whoever waits).
pub struct Workers {
    queue: Arc<(Mutex<Queues>, Condvar)>,
    pub done: Arc<(Mutex<Vec<Done>>, Condvar)>,
    upgraded: Arc<Upgrades>,
    /// Threads made (`all`): the most that may work at once.
    pub all: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

const AMD_VENDOR_ID: u32 = 0x1002;
const WIN_AMD_BUSY_CAP: usize = 4;
static VENDOR_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn init_vendor_id(vendor_id: u32) {
    VENDOR_ID.store(vendor_id, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn compute_busy_threads(cores: usize, play: usize, is_windows: bool, vendor_id: u32, env_override: bool) -> usize {
    let base = cores.saturating_sub(2).max(play);
    if is_windows && vendor_id == AMD_VENDOR_ID && !env_override {
        base.clamp(1, WIN_AMD_BUSY_CAP)
    } else {
        base
    }
}

/// Pipeline workers during play (`VKB_PIPE_THREADS`, tune, default 3): few, beside the title's own
/// threads. While the renderer waits for pipelines (a draw's wait, the compile hold) or the store's
/// warm-up is starting recorded pipelines, every worker works ([`busy_threads`]: all cores but
/// two), as the user asked (2026-11-27: the precompile used 3 of 16 cores while the game waited).
pub fn play_threads() -> usize {
    crate::envc!("VKB_PIPE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1)
}

/// Workers while loading or waiting for pipelines: all cores but two (at least the play count),
/// capped on Windows AMD drivers (`0x1002`) unless `VKB_PIPE_THREADS` overrides it.
pub fn busy_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    compute_busy_threads(
        cores,
        play_threads(),
        cfg!(windows),
        VENDOR_ID.load(std::sync::atomic::Ordering::Relaxed),
        crate::envc!("VKB_PIPE_THREADS").is_ok(),
    )
}

/// Optimized pipelines for fast-linked ones (`id`, `n` of the request that was linked), apart from
/// `done` so that nothing waits for them.
// INVARIANT (#262): the renderer takes these at a present or between draws and must not block there:
// one atomic load while there is nothing, `try_lock` while a worker is putting one in.
#[derive(Default)]
struct Upgrades {
    ready: AtomicBool,
    out: Mutex<Vec<Done>>,
}

impl Upgrades {
    fn push(&self, d: Done) {
        let mut v = self.out.lock().unwrap_or_else(|e| e.into_inner());
        v.push(d);
        self.ready.store(true, Ordering::Release);
    }

    /// What is there, never waiting: none while the lock is held (they stay for the next look).
    fn take(&self) -> Vec<Done> {
        if !self.ready.load(Ordering::Acquire) {
            return Vec::new();
        }
        let Ok(mut v) = self.out.try_lock() else { return Vec::new() };
        self.ready.store(false, Ordering::Relaxed);
        std::mem::take(&mut *v)
    }
}

/// Jobs not taken yet: those a draw waits for go first, the warm-up's after them (a draw that
/// wants a pipeline still queued for the warm-up moves it forward, `promote`), the optimized
/// compiles of fast-linked pipelines last, plus active worker tracking so `promote` can inherit
/// priority when a frame stalls on an in-flight worker.
#[derive(Default)]
struct Queues {
    urgent: std::collections::VecDeque<Job>,
    warm: std::collections::VecDeque<Job>,
    upgrade: std::collections::VecDeque<Job>,
    /// A worker is on an upgrade.
    upgrading: bool,
    inflight: std::collections::HashMap<u64, (u32, bool)>,
    closed: bool,
    /// Workers with an index below this take jobs; the others wait ([`Workers::set_active`]).
    active: usize,
}

impl Queues {
    /// The next job and whether it is an upgrade.
    // INVARIANT (#262): upgrades run only with nothing else queued and one at a time, so the other
    // workers stay free for a draw's miss (a compile cannot be interrupted).
    fn next_job(&mut self) -> Option<(Job, bool)> {
        if let Some(j) = self.urgent.pop_front().or_else(|| self.warm.pop_front()) {
            return Some((j, false));
        }
        if self.upgrading {
            return None;
        }
        let j = self.upgrade.pop_front()?;
        self.upgrading = true;
        Some((j, true))
    }

    // INVARIANT (#262): never a store warm-up job: `store_warm_made` destroys its layout as soon as it
    // is made, and an upgrade compiles with that layout.
    fn queue_upgrade(&mut self, job: Job) {
        if !self.closed && !crate::shaderstore::is_warm_id(job.id) {
            self.upgrade.push_back(job);
        }
    }

    /// No more jobs. Upgrades not started are dropped: the run is ending.
    fn close(&mut self) {
        self.closed = true;
        self.upgrade.clear();
    }
}

fn current_worker_tid() -> u32 {
    #[cfg(target_os = "linux")]
    {
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn set_worker_nice(tid: u32, nice: i32) {
    #[cfg(target_os = "linux")]
    if tid != 0 {
        unsafe {
            let _ = libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, nice as libc::c_int);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (tid, nice);
}

struct InflightGuard<'a> {
    queue: &'a Mutex<Queues>,
    id: u64,
    tid: u32,
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        let boosted = {
            let mut q = umem::lockwait::lock(self.queue).unwrap_or_else(|e| e.into_inner());
            q.inflight.remove(&self.id).is_some_and(|(_, b)| b)
        };
        if boosted {
            set_worker_nice(self.tid, 0);
        }
    }
}

impl Workers {
    /// `all` threads, `active` of them taking jobs at first.
    pub fn new(dev: &ash::Device, cache: vk::PipelineCache, gpl: Option<Arc<crate::gpl::GplCache>>, all: usize, active: usize) -> Workers {
        let all = all.max(1);
        let queue: Arc<(Mutex<Queues>, Condvar)> = Arc::new((Mutex::new(Queues { active: active.clamp(1, all), ..Default::default() }), Condvar::new()));
        let done: Arc<(Mutex<Vec<Done>>, Condvar)> = Arc::default();
        let upgraded: Arc<Upgrades> = Arc::default();
        let mut handles = Vec::with_capacity(all);
        for i in 0..all {
            let (dev, queue, done, upgraded, gpl) = (dev.clone(), queue.clone(), done.clone(), upgraded.clone(), gpl.clone());
            if let Ok(h) = std::thread::Builder::new().name(format!("vkback-pipe{i}")).spawn(move || {
                let my_tid = current_worker_tid();
                loop {
                    let (job, upgrade) = {
                        let mut q = umem::lockwait::lock(&queue.0).unwrap_or_else(|e| e.into_inner());
                        loop {
                            if q.closed && q.urgent.is_empty() && q.warm.is_empty() {
                                return;
                            }
                            if i < q.active
                                && let Some((j, upgrade)) = q.next_job() {
                                    // No draw waits for an upgrade: nothing to promote.
                                    if !upgrade {
                                        q.inflight.insert(j.id, (my_tid, false));
                                    }
                                    break (j, upgrade);
                                }
                            q = queue.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    if upgrade {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make_with_gpl(&dev, cache, None, &job, vk::PipelineCreateFlags::empty()).map(|(p, _)| p)))
                            .unwrap_or_else(|_| Err("pipeline make panicked".into()));
                        upgraded.push((job.id, job.n, r));
                        umem::lockwait::lock(&queue.0).unwrap_or_else(|e| e.into_inner()).upgrading = false;
                        queue.1.notify_all();
                        continue;
                    }
                    let (r, fast) = {
                        let _guard = InflightGuard { queue: &queue.0, id: job.id, tid: my_tid };
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match gpl.as_deref() {
                            // The store's warm-up is for the caches: nothing draws with its pipeline.
                            Some(g) if g.upgrade && crate::shaderstore::is_warm_id(job.id) => make_seeded(&dev, cache, Some(g), &job).map(|p| (p, false)),
                            g => make_draw(&dev, cache, g, &job),
                        }))
                        .unwrap_or_else(|_| Err("pipeline make panicked".into()))
                        .map_or_else(|e| (Err(e), false), |(p, fast)| (Ok(p), fast))
                    };
                    umem::lockwait::lock(&done.0).unwrap_or_else(|e| e.into_inner()).push((job.id, job.n, r));
                    done.1.notify_all();
                    // INVARIANT (#262): queued only after the linked pipeline is in `done`, so its upgrade
                    // can never reach the renderer before it (`collect_made` takes upgrades first).
                    if fast {
                        if let Some(g) = gpl.as_deref() {
                            g.queued.fetch_add(1, Ordering::Relaxed);
                        }
                        umem::lockwait::lock(&queue.0).unwrap_or_else(|e| e.into_inner()).queue_upgrade(job);
                        queue.1.notify_all();
                    }
                }
            }) {
                handles.push(h);
            }
        }
        Workers { queue, done, upgraded, all, handles }
    }

    /// How many workers take jobs from now on (1..=all); the others finish their job and wait.
    pub fn set_active(&self, n: usize) {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        let n = n.clamp(1, self.all);
        if q.active != n {
            q.active = n;
            drop(q);
            self.queue.1.notify_all();
        }
    }

    /// Jobs not taken by a worker yet (urgent, warm-up).
    pub fn queued(&self) -> (usize, usize) {
        let q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        (q.urgent.len(), q.warm.len())
    }

    /// Queues `job`: first in line when a draw waits for it (`urgent`), else behind those.
    // reason: the rejected job is handed back whole so the caller can run it inline.
    #[allow(clippy::result_large_err)]
    pub fn send(&self, job: Job, urgent: bool) -> Result<(), Job> {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return Err(job);
        }
        if urgent { q.urgent.push_back(job) } else { q.warm.push_back(job) }
        drop(q);
        // All: a waiting worker above the active count would take the wake-up and wait again.
        self.queue.1.notify_all();
        Ok(())
    }

    /// A draw waits for pipeline `id`: if the warm-up queued it and no worker took it yet, it
    /// goes first; if a worker is already compiling `id`, boost that worker's priority until done.
    pub fn promote(&self, id: u64) {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        if let Some(at) = q.warm.iter().position(|j| j.id == id) {
            let job = q.warm.remove(at).unwrap();
            q.urgent.push_back(job);
            return;
        }
        if let Some(&mut (tid, ref mut boosted)) = q.inflight.get_mut(&id)
            && !*boosted
            && tid != 0
        {
            *boosted = true;
            drop(q);
            set_worker_nice(tid, -5);
        }
    }

    /// Takes the finished results; waits up to `timeout` for one if there is none.
    pub fn take(&self, timeout: std::time::Duration) -> Vec<Done> {
        let (lock, cv) = &*self.done;
        let mut v = umem::lockwait::lock(lock).unwrap_or_else(|e| e.into_inner());
        if v.is_empty() && !timeout.is_zero() {
            v = cv.wait_timeout(v, timeout).unwrap_or_else(|e| e.into_inner()).0;
        }
        std::mem::take(&mut *v)
    }

    /// The optimized pipelines made since the last look, without waiting.
    pub(crate) fn take_upgraded(&self) -> Vec<Done> {
        self.upgraded.take()
    }

    /// No more jobs: the workers end when the queue is empty.
    pub fn close(&self) {
        umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner()).close();
        self.queue.1.notify_all();
    }

    /// Signals close and waits for all worker threads to exit.
    pub fn join(&mut self) {
        self.close();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ACCESS_DENIED};
        use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        const STILL_ACTIVE: u32 = 259;
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code = 0u32;
        let ok = unsafe { GetExitCodeProcess(h, &mut code) };
        unsafe { CloseHandle(h) };
        ok != 0 && code == STILL_ACTIVE
    }
}

/// Returns the 32-bit FNV-1a hash over all post-translation SPIR-V passes in `src/spv_pass/*.rs`
/// (computed at build time in `VKB_POST_SPV_HASH`), folded with [`crate::spv_pass::valdump::active_cache_salt`]
/// when `VKB_VALDUMP` is active.
pub(crate) fn post_translation_pass_hash() -> u32 {
    let base = u32::from_str_radix(env!("VKB_POST_SPV_HASH"), 16)
        .expect("build.rs emits 8-hex-digit VKB_POST_SPV_HASH");
    let salt = crate::spv_pass::valdump::active_cache_salt();
    if salt == 0 {
        base
    } else {
        let mut h = base ^ salt;
        h = h.wrapping_mul(0x0100_0193);
        h ^ (salt >> 16)
    }
}

/// INVARIANT (#171, #196): Fold the build-time `VKB_POST_SPV_HASH` (`src/spv_pass/*.rs`) and active
/// `VKB_VALDUMP` cache salt into the `VkPipelineCache` filename so adding or editing any post-translation
/// SPIR-V pass (or toggling `VKB_VALDUMP`) automatically starts a clean pipeline cache.
/// Where the pipeline cache of this device is kept.
pub fn cache_path(props: &vk::PhysicalDeviceProperties) -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(|v| resolve_host_path(PathBuf::from(v)).join("boxon"))
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| resolve_host_path(PathBuf::from(h)).join(".cache").join("boxon")));
    #[cfg(windows)]
    let base = base.or_else(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Boxon")));
    let base = base?;
    let uuid: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    let post = post_translation_pass_hash();
    Some(base.join("vkback").join(format!("pipelines-{:04x}-{:04x}-{uuid}-{post:08x}.bin", props.vendor_id, props.device_id)))
}

/// Removes the temporary files `save_cache` left when its process was killed mid-save
/// (`<cache>.tmp<pid>` whose pid is not running any more).
fn remove_stale_temps(path: &std::path::Path) {
    let (Some(dir), Some(stem)) = (path.parent(), path.file_stem().and_then(|s| s.to_str())) else { return };
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let prefix = format!("{stem}.tmp");
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(pid) = name.to_str().and_then(|n| n.strip_prefix(&prefix)).and_then(|p| p.parse::<u32>().ok()) else { continue };
        if !pid_alive(pid) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Above this the saved cache is not loaded: typical multi-thousand-pipeline caches already use ~300 MB, so 2 GiB
/// leaves ample headroom for extended play without re-introducing multi-GB RGP capture caches.
pub const MAX_CACHE_BYTES: u64 = 2 << 30;
pub const MAX_CACHE_BYTES_LOW_RAM: u64 = 512 << 20;

/// Returns the pipeline cache size cap for a system with `total_ram_bytes` host RAM, lowering
/// to 512 MiB on `<= 16 GiB` RAM machines so loading + driver copies do not exhaust memory.
#[inline]
pub fn max_cache_bytes_for_ram(total_ram_bytes: u64) -> u64 {
    if total_ram_bytes > 0 && total_ram_bytes <= (16 << 30) {
        MAX_CACHE_BYTES_LOW_RAM
    } else {
        MAX_CACHE_BYTES
    }
}

/// Detects physical host RAM via `/proc/meminfo` (on Linux) and returns the pipeline cache cap.
pub fn max_cache_bytes() -> u64 {
    let mem_kb = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("MemTotal:"))
                .and_then(|v| v.split_whitespace().next())
                .and_then(|n| n.parse::<u64>().ok())
        })
        .unwrap_or(0);
    max_cache_bytes_for_ram(mem_kb.saturating_mul(1024))
}

/// Why the shared pipeline cache must be neither loaded nor saved in this process, if it must not:
/// `mesa_vk_trace` is MESA_VK_TRACE (any value: RADV keeps shader IR in its pipelines for RGP, and saving would put
/// that into the shared file), `renderdoc` is ENABLE_VULKAN_RENDERDOC_CAPTURE (RenderDoc keeps a copy of
/// vkCreatePipelineCache's initial data for the whole run). Both are external switches, read here only.
pub fn cache_skip_reason(mesa_vk_trace: Option<&str>, renderdoc: Option<&str>) -> Option<&'static str> {
    if mesa_vk_trace.is_some() {
        return Some("MESA_VK_TRACE is set (RADV keeps shader IR for RGP)");
    }
    if renderdoc.is_some_and(|v| !v.is_empty() && v != "0") {
        return Some("ENABLE_VULKAN_RENDERDOC_CAPTURE is on (RenderDoc keeps a copy of the initial data)");
    }
    None
}

/// What `load_cache` did with the saved data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLoad {
    /// No path, or no file.
    Empty,
    Loaded(u64),
    /// Above `MAX_CACHE_BYTES`: not read, an empty cache instead.
    TooBig(u64),
    /// `cache_skip_reason` said so: not read, an empty cache instead.
    Skipped(&'static str),
}

/// A pipeline cache, with the saved data if there is any (the driver ignores data that is not its), unless
/// `skip` or the size limit says no.
pub fn load_cache(dev: &ash::Device, path: Option<&PathBuf>, skip: Option<&'static str>) -> (vk::PipelineCache, CacheLoad) {
    let mut how = CacheLoad::Empty;
    let mut data = Vec::new();
    if let Some(r) = skip {
        how = CacheLoad::Skipped(r);
    } else if let Some(p) = path {
        remove_stale_temps(p);
        let max_bytes = max_cache_bytes();
        match std::fs::metadata(p).map(|m| m.len()) {
            Ok(n) if n > max_bytes => how = CacheLoad::TooBig(n),
            Ok(_) => {
                if let Ok(d) = std::fs::read(p) {
                    how = CacheLoad::Loaded(d.len() as u64);
                    data = d;
                }
            }
            Err(_) => {}
        }
    }
    let ci = vk::PipelineCacheCreateInfo::default().initial_data(&data);
    let cache = unsafe { dev.create_pipeline_cache(&ci, None) }
        .or_else(|_| unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) })
        .unwrap_or(vk::PipelineCache::null());
    (cache, how)
}

/// Writes the cache's data to `path` (through a temporary file, so a run stopped meanwhile leaves
/// the old file). Returns the bytes written. The data is everything the cache holds, which includes every entry
/// `load_cache` read: the file only ever grows (entries of pipelines no run makes any more stay).
pub fn save_cache(dev: &ash::Device, cache: vk::PipelineCache, path: &PathBuf) -> Result<usize, String> {
    if cache == vk::PipelineCache::null() {
        return Ok(0);
    }
    let data = unsafe { dev.get_pipeline_cache_data(cache) }.map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&tmp, &data).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(data.len())
}

#[cfg(test)]
mod vrs_dynamic_tests {
    use super::*;

    /// The fragment shading rate is a dynamic state exactly where the device has VRS (#214), and costs
    /// the others nothing.
    #[test]
    fn dynamic_states_hold_the_shading_rate_only_with_vrs() {
        let has = |v: &[vk::DynamicState]| v.contains(&vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
        assert!(!has(&dynamic_states(false, true, false)));
        assert!(has(&dynamic_states(false, true, true)));
        assert!(has(&dynamic_states(true, false, true)), "mesh pipelines too");
        assert_eq!(dynamic_states(false, false, true).len(), dynamic_states(false, false, false).len() + 1);
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    /// The `sType`s chained on a stage info.
    fn chained(ci: &vk::PipelineShaderStageCreateInfo) -> Vec<vk::StructureType> {
        let mut out = vec![];
        let mut p = ci.p_next.cast::<vk::BaseInStructure>();
        // SAFETY: the chain points at the live structs `stage_infos` borrowed.
        while let Some(s) = unsafe { p.as_ref() } {
            out.push(s.s_type);
            p = s.p_next;
        }
        out
    }

    /// #263: the robustness struct joins every stage's chain beside the required subgroup size, and
    /// nothing is chained for it when the pipelines are not lowered.
    #[test]
    fn stages_chain_buffer_robustness_only_when_lowered() {
        let stages = [vk::ShaderStageFlags::MESH_EXT, vk::ShaderStageFlags::FRAGMENT];
        let modules = [vk::ShaderModule::null(); 2];
        let size = vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        let rob = vk::StructureType::PIPELINE_ROBUSTNESS_CREATE_INFO_EXT;
        for lowered in [false, true] {
            let mut sizes = [64, 0].map(|n| vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(n));
            let mut robust = [crate::dev::robust::stage_info(lowered); 2];
            let sci = super::stage_infos(stages.into_iter(), &modules, &mut sizes, &mut robust);
            assert_eq!(sci.len(), 2);
            let (mesh, frag) = (chained(&sci[0]), chained(&sci[1]));
            assert!(mesh.contains(&size) && !frag.contains(&size));
            assert_eq!((mesh.contains(&rob), frag.contains(&rob)), (lowered, lowered));
            assert_eq!(mesh.len(), 1 + usize::from(lowered));
            assert_eq!(frag.len(), usize::from(lowered));
        }
    }

    #[test]
    fn the_cache_lives_under_boxon_vkback_and_names_the_device() {
        let mut p = ash::vk::PhysicalDeviceProperties { vendor_id: 0x1002, device_id: 0x7550, ..Default::default() };
        p.pipeline_cache_uuid[0] = 0xab;
        let path = super::cache_path(&p).unwrap();
        let s = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
        assert!(s.contains("boxon/vkback/pipelines-1002-7550-ab00"), "{s}");
    }

    #[test]
    fn capture_tools_turn_the_shared_cache_off() {
        use super::cache_skip_reason as r;
        assert_eq!(r(None, None), None);
        assert_eq!(r(None, Some("0")), None);
        assert_eq!(r(None, Some("")), None);
        assert!(r(Some("rgp"), None).is_some());
        assert!(r(Some(""), None).is_some());
        assert!(r(None, Some("1")).is_some());
    }

    #[test]
    fn windows_amd_caps_busy_threads_unless_overridden() {
        assert_eq!(super::compute_busy_threads(16, 3, true, 0x1002, false), 4);
        assert_eq!(super::compute_busy_threads(16, 6, true, 0x1002, true), 14);
        assert_eq!(super::compute_busy_threads(16, 3, false, 0x1002, false), 14);
        assert_eq!(super::compute_busy_threads(16, 3, true, 0x10de, false), 14);
    }

    #[test]
    fn pipeline_cache_cap_scales_for_16gb_ram_hosts() {
        assert_eq!(super::max_cache_bytes_for_ram(16 << 30), super::MAX_CACHE_BYTES_LOW_RAM);
        assert_eq!(super::max_cache_bytes_for_ram(12 << 30), super::MAX_CACHE_BYTES_LOW_RAM);
        assert_eq!(super::max_cache_bytes_for_ram(32 << 30), super::MAX_CACHE_BYTES);
        assert_eq!(super::max_cache_bytes_for_ram(0), super::MAX_CACHE_BYTES);
    }
}

#[cfg(test)]
mod depth_clip_tests {
    use super::depth_clip;

    #[test]
    fn with_the_extension_depth_is_clamped_and_clipped_by_the_title() {
        let (clamp, info) = depth_clip(false, true);
        assert!(clamp);
        assert_eq!(info.unwrap().depth_clip_enable, ash::vk::FALSE);
        let (clamp, info) = depth_clip(true, true);
        assert!(clamp && info.unwrap().depth_clip_enable == ash::vk::TRUE);
        // Without it: clamp stands in for "no clip" (state.c:3742).
        assert!(depth_clip(false, false).0);
        assert!(depth_clip(true, false).1.is_none());
    }
}

#[cfg(test)]
mod wave_tests {
    use super::{console_size, subgroup_size};
    use crate::shader::Waves;

    fn w(wave: [u32; 3], hwave: [u32; 2]) -> Waves {
        Waves { min: wave[0], max: wave[1], preferred: wave[2], heuristic_min: hwave[0], heuristic_max: hwave[1] }
    }

    /// The numbers dxil-probe reports for the costliest dispatches of the settled cell
    /// (<scratch>/gpu3/sh, gpu-3 2026-11-27).
    #[test]
    fn picks_as_vkd3d_proton() {
        // 2dc364df (8x4 group, ballots): dxil-spirv suggests at most 32
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 32]), true), Some(32));
        // ... but only shaders with subgroup operations get a size (state.c:3195)
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 32]), false), None);
        // f22a76fc / df11dcd0: [WaveSize(32)] from boxon-vkshader
        assert_eq!(subgroup_size(w([32, 0, 0], [0, 0]), true), Some(32));
        assert_eq!(subgroup_size(w([32, 0, 0], [0, 0]), false), Some(32));
        // 4a05640e (64 threads, ballots) and 4115dd63 (none): the driver's choice
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 0]), true), None);
        assert_eq!(subgroup_size(w([0, 0, 0], [0, 0]), false), None);
        // SM 6.8 ranges: the preferred size, else the device's top within the range
        assert_eq!(subgroup_size(w([32, 64, 64], [0, 0]), true), Some(64));
        assert_eq!(subgroup_size(w([64, 128, 0], [0, 0]), true), Some(64));
        assert_eq!(subgroup_size(w([32, 64, 0], [0, 0]), true), None);
        // a [WaveSize] is not overridden by the heuristic
        assert_eq!(subgroup_size(w([64, 0, 0], [0, 32]), true), Some(64));
    }

    #[test]
    fn console_size_takes_the_declared_size_else_64() {
        // [WaveSize(32)]: 32, with or without a heuristic
        assert_eq!(console_size(w([32, 0, 0], [0, 0])), 32);
        assert_eq!(console_size(w([32, 0, 0], [0, 32])), 32);
        // no [WaveSize]: 32 when dxil-spirv's heuristic says 32 (<= 32-thread groups without [WaveSize(64)])
        assert_eq!(console_size(w([0, 0, 0], [0, 32])), 32);
        assert_eq!(console_size(w([64, 0, 0], [0, 32])), 64);
        assert_eq!(console_size(w([0, 0, 0], [0, 0])), 64);
        // ranges: as vkd3d resolves them, 64 where it leaves the choice to the driver
        assert_eq!(console_size(w([32, 64, 64], [0, 0])), 64);
        assert_eq!(console_size(w([32, 64, 0], [0, 0])), 64);
    }

    #[test]
    fn probe_line_gives_the_wave_sizes() {
        let line = r#"{"status":"ok","wg":[8,4,1],"wave":[32,0,0],"hwave":[0,32],"warn":"","res":{}}"#;
        assert_eq!(Waves::from_probe(line), Some(w([32, 0, 0], [0, 32])));
        assert_eq!(Waves::from_probe(r#"{"status":"fail"}"#), None);
    }

    #[test]
    fn inflight_guard_tracks_and_clears_boosted_worker() {
        use super::{InflightGuard, Mutex, Queues};
        let queue = Mutex::new(Queues::default());
        {
            let mut q = umem::lockwait::lock(&queue).unwrap();
            q.inflight.insert(42, (0, false));
            if let Some((_, b)) = q.inflight.get_mut(&42) {
                *b = true;
            }
        }
        {
            let _guard = InflightGuard { queue: &queue, id: 42, tid: 0 };
            assert_eq!(umem::lockwait::lock(&queue).unwrap().inflight.get(&42), Some(&(0, true)));
        }
        assert!(umem::lockwait::lock(&queue).unwrap().inflight.is_empty());
    }

    #[test]
    fn pipeline_cache_path_includes_post_translation_pass_hash() {
        let props = ash::vk::PhysicalDeviceProperties { vendor_id: 0x1002, device_id: 0x73bf, ..Default::default() };
        let path = super::cache_path(&props).unwrap();
        let name = path.file_name().unwrap().to_string_lossy();
        let suffix = format!("-{:08x}.bin", super::post_translation_pass_hash());
        assert!(name.starts_with("pipelines-1002-73bf-"), "{name}");
        assert!(name.ends_with(&suffix), "expected {suffix} in {name}");
    }
}

#[cfg(test)]
mod upgrade_tests {
    use super::*;
    use ash::vk::Handle;

    fn job(id: u64) -> Job {
        Job { id, n: id, stages: vec![], layout: vk::PipelineLayout::null(), sampler_key: [0; 16], gfx: None }
    }

    /// #262: the cache's optimized pipeline wins over a link, a link is the only thing to upgrade, and
    /// what cannot be linked is compiled.
    #[test]
    fn a_cached_pipeline_is_taken_before_a_link() {
        let none = || -> Option<u8> { None };
        let link = || Some(Ok(2u8));
        let compile = || -> Result<u8, String> { Ok(3) };
        assert_eq!(pick_gfx(true, || Some(1), link, compile), Ok((1, Origin::Cached)));
        assert_eq!(pick_gfx(true, none, link, compile), Ok((2, Origin::Linked)));
        assert_eq!(pick_gfx(true, none, none_link, compile), Ok((3, Origin::Compiled)));
        // Seeding libraries and VKB_GPL_UPGRADE=0: the cache is not asked.
        assert_eq!(pick_gfx(false, || -> Option<u8> { panic!("probed") }, link, compile), Ok((2, Origin::Linked)));
    }

    fn none_link() -> Option<Result<u8, String>> {
        None
    }

    #[test]
    fn upgrades_wait_for_draws_and_warm_up_and_run_one_at_a_time() {
        let mut q = Queues::default();
        q.queue_upgrade(job(1));
        q.queue_upgrade(job(2));
        q.warm.push_back(job(3));
        q.urgent.push_back(job(4));
        let next = |q: &mut Queues| q.next_job().map(|(j, u)| (j.id, u));
        assert_eq!(next(&mut q), Some((4, false)));
        assert_eq!(next(&mut q), Some((3, false)));
        assert_eq!(next(&mut q), Some((1, true)));
        assert_eq!(next(&mut q), None, "one upgrade at a time");
        q.urgent.push_back(job(5));
        assert_eq!(next(&mut q), Some((5, false)), "a draw's miss goes while an upgrade runs");
        q.upgrading = false;
        assert_eq!(next(&mut q), Some((2, true)));
    }

    /// #262: the warm-up's layout is gone once its pipeline is made.
    #[test]
    fn a_store_warm_up_job_is_never_upgraded() {
        let mut q = Queues::default();
        let id = crate::shaderstore::WARM_TAG | 1;
        assert!(crate::shaderstore::is_warm_id(id));
        q.queue_upgrade(job(id));
        assert!(q.next_job().is_none());
    }

    #[test]
    fn closing_drops_the_upgrades_not_started() {
        let mut q = Queues::default();
        q.queue_upgrade(job(1));
        q.close();
        q.queue_upgrade(job(2));
        assert!(q.next_job().is_none());
    }

    /// #262: the renderer's look never waits for a worker.
    #[test]
    fn taking_upgrades_never_blocks() {
        let u = Upgrades::default();
        assert!(u.take().is_empty());
        u.push((1, 1, Ok(vk::Pipeline::from_raw(7))));
        {
            let _worker = u.out.lock().unwrap();
            assert!(u.take().is_empty(), "held: left for the next look");
        }
        assert_eq!(u.take().len(), 1);
        assert!(u.take().is_empty());
    }
}

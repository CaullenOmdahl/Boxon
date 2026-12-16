//! Pipelines made off the submit thread, and the pipeline cache on disk.
//!
//! Mirrors the host GPU backend (pipeline/make.rs): a first use queues the pipeline for
//! the workers and waits for it; unlike a half-second budget, the draw or dispatch
//! waits until it is made (pipewait.rs: no drops). Everything a worker needs is owned
//! by its [`Job`]: SPIR-V, the layout (made on the submit thread, cheap) and the graphics state
//! with its vertex input already worked out.
//!
//! Every stage of these (the title's) pipelines gets the same required subgroup size and buffer
//! robustness chain (`stage_infos`; `dev/robust.rs`, #263). The subgroup size is what the title wants
//! (`stage_size_for`) checked against the device's `VkPhysicalDeviceSubgroupSizeControlProperties`
//! (`validate_size`, limits set by `Dev` at creation), never an invalid request.
//!
//! The `VkPipelineCache` is shared by the workers (it is internally synchronised) and saved to
//! `~/.cache/boxon/vkback/` (`$XDG_CACHE_HOME` first); the driver checks that saved data
//! belongs to this device and driver and ignores it otherwise.
//!
//! **Two-lane priority scheduling (`#485`):** [`Workers`] dispatches queued [`Job`]s in strict
//! [`Lane::Urgent`] > [`Lane::Background`] FIFO order with O(1) lazy-tombstone promotion by
//! pipeline `id` (`by_id`), plus one-time in-flight nice boosting guarded by `InflightGuard`.
use ash::vk;
use std::path::PathBuf;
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

/// The device's `VkPhysicalDeviceSubgroupSizeControlProperties` (`init_subgroup_limits`, set where the
/// device is made); `max == 0` until then, which [`stage_size`] reads as "not known: ask for what the
/// title wants" (the offline tools that never open a device).
static SG_MIN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SG_MAX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SG_STAGES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Required sizes changed because the device could not take them as asked, and stages that asked for
/// one the device cannot require at all (made without it, the driver chooses). Both are 0 on a device
/// that passes preflight (`umem::gpusel::Caps::missing`: 64 lanes on compute, task and mesh).
pub static SUBGROUP_CLAMPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SUBGROUP_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the device's required-subgroup-size range and stages (`Dev::new`, `Dev::from_umem`).
pub(crate) fn init_subgroup_limits(l: umem::gpusel::SubgroupLimits) {
    use std::sync::atomic::Ordering::Relaxed;
    SG_MIN.store(l.min, Relaxed);
    SG_STAGES.store(l.stages.as_raw(), Relaxed);
    SG_MAX.store(l.max, Relaxed);
}

fn subgroup_limits() -> Option<umem::gpusel::SubgroupLimits> {
    use std::sync::atomic::Ordering::Relaxed;
    let max = SG_MAX.load(Relaxed);
    (max != 0).then(|| umem::gpusel::SubgroupLimits { min: SG_MIN.load(Relaxed), max, stages: vk::ShaderStageFlags::from_raw(SG_STAGES.load(Relaxed)) })
}

/// The size a stage that wants `want` lanes may require on a device with `limits` (`None`: not known, take
/// `want`), as the pure rule behind [`stage_size`]: `want` when valid, the nearest valid size otherwise, and
/// 0 lanes = none when the stage cannot require a size at all.
///
/// INVARIANT (#gpu-preflight): a `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` is only chained for a
/// size the device reports (`minSubgroupSize..=maxSubgroupSize`, a power of two, the stage in
/// `requiredSubgroupSizeStages`); asking for 64 lanes on a 32-lane GPU is invalid usage (a crash or device
/// loss in the driver), not a slow path. Preflight keeps such a device out of the engine
/// (`gpusel::Caps::missing`); this keeps the tools and an explicit `BOXON_GPU` selection from emitting it.
/// `gpl.rs` hashes this value, so a cache key always names what was actually required.
pub(crate) fn validate_size(limits: Option<umem::gpusel::SubgroupLimits>, st: vk::ShaderStageFlags, want: u32) -> Option<u32> {
    let Some(l) = limits else { return Some(want) };
    match l.clamp(st, want) {
        Some(n) => {
            if n != want {
                SUBGROUP_CLAMPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(n)
        }
        None => {
            SUBGROUP_DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            None
        }
    }
}

/// The required subgroup size of a stage, 0 lanes = none (`None`), as the device allows it
/// ([`validate_size`] over [`stage_size_for`]).
pub(crate) fn stage_size(st: vk::ShaderStageFlags, waves: Option<crate::shader::Waves>) -> Option<u32> {
    let limits = subgroup_limits();
    stage_size_for(limits, st, waves).and_then(|n| validate_size(limits, st, n))
}

/// Active `(lanes_min, lanes_max)` wave bounds for [`stage_size_for`], [`console_size_for`], and
/// [`subgroup_size_for`] (`#497`).
///
/// // INVARIANT (#497): Devices supporting 64-lane engine waves (AMD RDNA2+ `32..=64`) and
/// // offline callers without a device (`None`) keep `(32, 64)` untouched; 32-lane GPUs
/// // (NVIDIA `32..=32`, Intel `8..=32`) use `(32, 32)` so engine stages request `32` cleanly
/// // without triggering spurious `SUBGROUP_CLAMPED` warnings.
fn effective_wave_bounds(limits: Option<umem::gpusel::SubgroupLimits>) -> (u32, u32) {
    match limits.and_then(|l| l.engine_wave_size()) {
        Some(umem::gpusel::ENGINE_SUBGROUP_WAVE32) => (umem::gpusel::ENGINE_SUBGROUP_WAVE32, umem::gpusel::ENGINE_SUBGROUP_WAVE32),
        _ => (umem::gpusel::ENGINE_SUBGROUP_WAVE32, umem::gpusel::ENGINE_SUBGROUP),
    }
}

/// The subgroup size a stage wants for a device with `limits` (`None`: default Wave64 bounds)
/// before [`validate_size`] checks what the device allows ([`stage_size`]).
/// Mesh and task stages use the device's engine wave size (`64` on RDNA2+, `32` on 32-lane GPUs).
/// Graphics stages ask for none (as before).
fn stage_size_for(limits: Option<umem::gpusel::SubgroupLimits>, st: vk::ShaderStageFlags, waves: Option<crate::shader::Waves>) -> Option<u32> {
    let (_, default_wave) = effective_wave_bounds(limits);
    // AGENTS.md rule 29: a compute stage runs at the wave size the console ran it ([`console_size_for`]),
    // never forced against a declaration. The A/B switch VKB_WAVES (64, vkd3d, driver) and its bisect
    // list VKB_WAVES_ONLY were removed in the instance-node merge (2026-11-29, rule 28): their removal
    // condition was met (interior scenes light correctly at console sizes with the structure builder on).
    match st {
        vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT => Some(default_wave),
        vk::ShaderStageFlags::COMPUTE => match waves {
            Some(w) => {
                let n = console_size_for(limits, w);
                if n == 32 {
                    WAVE32_STAGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Some(n)
            }
            // (counted, reported with the pipeline counts: a cache made before the wave sizes were kept)
            None => {
                WAVES_UNKNOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(default_wave)
            }
        },
        _ => None,
    }
}

/// The subgroup size the console ran a compute stage with, parameterized by the active device's
/// `limits` (`None`: default Wave64 bounds). On 64-lane devices (`max >= 64`), identical to
/// [`console_size`]; on 32-lane devices (`engine_wave_size() == Some(32)`), returns `32` cleanly.
///
/// INVARIANT (#196, #497): Shaders requiring console 64-lane cross-lane semantics or >32-thread
/// wave-shared LDS carry `[WaveSize(64)]` (`w.min == 64`) on Wave64 hosts. When `w.min == 0`
/// and `dxil-spirv` reports `w.heuristic_max == 32` (all <= 32-thread groups), run at native 32
/// lanes instead of half-empty Wave64 waves.
pub fn console_size_for(limits: Option<umem::gpusel::SubgroupLimits>, w: crate::shader::Waves) -> u32 {
    let (_, lanes_max) = effective_wave_bounds(limits);
    if w.min == 0 {
        return if lanes_max <= 32 || w.heuristic_max == 32 { 32 } else { 64 };
    }
    subgroup_size_for(limits, crate::shader::Waves { heuristic_min: 0, heuristic_max: 0, ..w }, true).unwrap_or(lanes_max)
}

/// [`console_size_for`] with default Wave64 (`32..=64`) bounds.
pub fn console_size(w: crate::shader::Waves) -> u32 {
    console_size_for(None, w)
}

/// The subgroup size vkd3d-proton requires for a compute stage on a device with `limits` (`None`:
/// RDNA `32..=64`), `None` where it requires none and lets the driver choose. Mirrors
/// vkd3d-shader dxil.c:1713-1765 (`promote_wave_size_heuristics`: with no `[WaveSize]`,
/// dxil-spirv's heuristic maximum, else minimum, becomes the preferred size) and state.c:3195-3283
/// (`vkd3d_setup_shader_stage`: only for shaders with subgroup operations or a `[WaveSize]`; the
/// preferred size if the device has it; a range the device exceeds clamped to its top).
pub fn subgroup_size_for(limits: Option<umem::gpusel::SubgroupLimits>, w: crate::shader::Waves, subgroups: bool) -> Option<u32> {
    let (lanes_min, lanes_max) = effective_wave_bounds(limits);
    let mut preferred = w.preferred;
    if w.min == 0 {
        if w.heuristic_max != 0 && lanes_max > w.heuristic_max && lanes_min <= w.heuristic_max {
            preferred = w.heuristic_max;
        } else if w.heuristic_min != 0 && lanes_max >= w.heuristic_min && lanes_min < w.heuristic_min {
            preferred = w.heuristic_min;
        }
    }
    let max = if w.max == 0 { w.min } else { w.max };
    if !(subgroups || w.min != 0) {
        return None;
    }
    if preferred != 0 && (lanes_min..=lanes_max).contains(&preferred) {
        Some(preferred)
    } else if max != 0 && max < lanes_min {
        None
    } else if w.min != 0 && (w.min > lanes_min || max < lanes_max) {
        Some(max.min(lanes_max))
    } else {
        None
    }
}

/// [`subgroup_size_for`] with default Wave64 (`32..=64`) bounds.
pub fn subgroup_size(w: crate::shader::Waves, subgroups: bool) -> Option<u32> {
    subgroup_size_for(None, w, subgroups)
}

/// Makes the pipeline of `job` (any thread).
pub fn make(dev: &ash::Device, cache: vk::PipelineCache, job: &Job) -> Result<vk::Pipeline, String> {
    make_gpl(dev, cache, None, job)
}

/// Makes the pipeline of `job`, using `gpl` fast-linking when enabled.
pub fn make_gpl(dev: &ash::Device, cache: vk::PipelineCache, gpl: Option<&crate::gpl::GplCache>, job: &Job) -> Result<vk::Pipeline, String> {
    let t0 = std::time::Instant::now();
    let r = make_with_gpl(dev, cache, gpl, job, vk::PipelineCreateFlags::empty());
    crate::frec::add(crate::frec::C::PipeN, 1);
    crate::frec::add(crate::frec::C::PipeUs, t0.elapsed().as_micros() as u64);
    r
}

/// [`make`] with extra creation flags for a compute or graphics pipeline (the offline cost tool's
/// capture flags, vk-xlcost): the same SPIR-V patches and subgroup sizes as a run.
pub fn make_with(dev: &ash::Device, cache: vk::PipelineCache, job: &Job, extra: vk::PipelineCreateFlags) -> Result<vk::Pipeline, String> {
    make_with_gpl(dev, cache, None, job, extra)
}

/// [`make_with`] with optional `VK_EXT_graphics_pipeline_library` fast-linking.
pub fn make_with_gpl(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    gpl: Option<&crate::gpl::GplCache>,
    job: &Job,
    extra: vk::PipelineCreateFlags,
) -> Result<vk::Pipeline, String> {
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
            // Rewrite memory_flat 2 GiB slice lookups to PhysicalStorageBuffer BDA (default on;
            // VKB_FLAT_BDA=0 opts out), BEFORE coherent::device_scope so coherent flat loads still
            // receive Volatile device scope.
            crate::spv_pass::flatbda::maybe_apply(&mut code);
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
                if extra.is_empty()
                    && let Some(gpl_cache) = gpl
                    && let Some(res) = crate::gpl::try_make_gfx(dev, cache, gpl_cache, job, g, &sci, &uses)
                {
                    res
                } else {
                    make_gfx(dev, cache, g, &sci, job.layout, &uses, extra)
                }
            }
            None => {
                let ci = vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | extra).stage(sci[0]).layout(job.layout);
                dev.create_compute_pipelines(cache, &[ci], None).map(|p| p[0]).map_err(|(_, e)| format!("compute pipeline: {e}"))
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

/// Opt-in `VK_EXT_device_generated_commands` graphics-pipeline bindability (`#468`).
///
/// INVARIANT (#468): Set before any graphics pipeline is compiled in `VulkanBackend::with_dev`
/// when `VKB_DGC=1` and the device supports DGC; chains `PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT`
/// on monolithic and GPL graphics pipelines (compute pipelines untouched). Always `false` when
/// `VKB_DGC` is off so default pipeline creation and cache keys stay byte-identical.
pub static PIPE_DGC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Count of graphics pipeline creations where `INDIRECT_BINDABLE` failed and fell back.
pub static PIPE_DGC_FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
    let rs = if g.conservative != 0 {
        CONSERVATIVE_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        rs.push_next(&mut cons)
    } else {
        rs
    };
    let rs = match clip_info.as_mut() {
        Some(c) => rs.push_next(c),
        None => rs,
    };
    // Alpha to coverage and the sample mask (host GPU pipeline/host.rs passes BlendState.AlphaToCoverageEnable
    // and SampleMask to vkd3d-proton, which sets them at state.c:4600 and 4636). Alpha to coverage goes off when
    // the pixel shader writes the sample mask (vkd3d-proton state.c:5092-5094). One mask word: at most 32 samples.
    let a2c = g.alpha_to_coverage && !uses.writes_sample_mask;
    if g.alpha_to_coverage && uses.writes_sample_mask {
        A2C_OFF_PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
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
    let base_flags = vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT | extra;
    let mut ci = vk::GraphicsPipelineCreateInfo::default().flags(base_flags).stages(sci);
    if !is_mesh {
        ci = ci.vertex_input_state(&vi).input_assembly_state(&ia);
    }
    let ci = ci.viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cb).dynamic_state(&dy).layout(layout).push_next(&mut ri);
    if PIPE_DGC.load(std::sync::atomic::Ordering::Relaxed) {
        let mut flags2 = crate::dgc::pipeline_flags2(base_flags);
        let ci_dgc = ci.push_next(&mut flags2);
        match unsafe { dev.create_graphics_pipelines(cache, &[ci_dgc], None) } {
            Ok(p) => return Ok(p[0]),
            Err(_) => {
                PIPE_DGC_FAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                PIPE_DGC.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    unsafe { dev.create_graphics_pipelines(cache, &[ci], None) }.map(|p| p[0]).map_err(|(_, e)| format!("graphics pipeline: {e}"))
}

/// The workers: jobs in, results out (with a condition variable for whoever waits).
pub struct Workers {
    queue: Arc<(Mutex<Queues>, Condvar)>,
    pub done: Arc<(Mutex<Vec<Done>>, Condvar)>,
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
    // INVARIANT (#268): from the placed domain when `BOXON_CCD` is active, not from the creating thread's mask.
    let cores = ccd::parallelism(ccd::Group::Offload).unwrap_or(4);
    compute_busy_threads(
        cores,
        play_threads(),
        cfg!(windows),
        VENDOR_ID.load(std::sync::atomic::Ordering::Relaxed),
        crate::envc!("VKB_PIPE_THREADS").is_ok(),
    )
}

/// Priority lane for queued Vulkan pipeline compilations (`#485`).
///
/// `Urgent` jobs (actively waited on by a live draw/dispatch) drain FIFO ahead of `Background`
/// jobs (store warm-up, warm list, probes, opt-in async PSO).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Urgent = 0,
    Background = 1,
}

impl Lane {
    #[inline]
    const fn from_urgent(urgent: bool) -> Self {
        if urgent { Self::Urgent } else { Self::Background }
    }

    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }
}

struct QueuedJob {
    lane: Lane,
    job: Job,
}

/// Jobs not taken yet: those a draw waits for (`Lane::Urgent`) go first, the warm-up's
/// (`Lane::Background`) after them (a draw that wants a pipeline still queued for the warm-up
/// promotes it in O(1) via `by_id`), plus active worker tracking so `promote` can inherit
/// priority when a frame stalls on an in-flight worker.
///
/// INVARIANT (#485): Strict Urgent-before-Background FIFO drain, O(1) idempotent promotion by
/// pipeline `id` with lazy tombstones (single claim per handle), in-flight nice boost once with
/// `InflightGuard` cleanup on normal exit and panic, and closed-send returning the rejected `Job`
/// unchanged without mutating any lane.
#[derive(Default)]
struct Queues {
    next_handle: u64,
    lanes: [std::collections::VecDeque<u64>; 2],
    slots: std::collections::HashMap<u64, QueuedJob>,
    /// Pipeline `Job::id` -> live queued handle for O(1) `promote`.
    by_id: std::collections::HashMap<u64, u64>,
    live_counts: [usize; 2],
    inflight: std::collections::HashMap<u64, (u32, bool)>,
    closed: bool,
    /// Workers with an index below this take jobs; the others wait ([`Workers::set_active`]).
    active: usize,
}

impl Queues {
    fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn queued_counts(&self) -> (usize, usize) {
        (self.live_counts[Lane::Urgent.idx()], self.live_counts[Lane::Background.idx()])
    }

    // reason: the rejected job is handed back whole so the caller can run it inline.
    #[allow(clippy::result_large_err)]
    fn push(&mut self, job: Job, lane: Lane) -> Result<(), Job> {
        if self.closed {
            return Err(job);
        }
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1);
        self.by_id.insert(job.id, handle);
        self.slots.insert(handle, QueuedJob { lane, job });
        self.lanes[lane.idx()].push_back(handle);
        self.live_counts[lane.idx()] += 1;
        Ok(())
    }

    /// Pops the next live job in strict `Urgent` -> `Background` FIFO order, skipping stale
    /// tombstones left behind by O(1) promotions.
    fn pop(&mut self) -> Option<Job> {
        for lane in [Lane::Urgent, Lane::Background] {
            while let Some(handle) = self.lanes[lane.idx()].pop_front() {
                if self.slots.get(&handle).is_some_and(|s| s.lane == lane) {
                    let slot = self.slots.remove(&handle).unwrap();
                    self.live_counts[lane.idx()] -= 1;
                    if self.by_id.get(&slot.job.id) == Some(&handle) {
                        self.by_id.remove(&slot.job.id);
                    }
                    return Some(slot.job);
                }
            }
        }
        None
    }

    /// Promotes a queued `Background` job for `id` to `Lane::Urgent` in O(1) via lazy tombstone.
    /// Returns `true` iff `id` was queued in `Background` and moved to `Urgent`.
    fn promote_queued(&mut self, id: u64) -> bool {
        let Some(&handle) = self.by_id.get(&id) else {
            return false;
        };
        let Some(slot) = self.slots.get_mut(&handle) else {
            return false;
        };
        if slot.lane == Lane::Urgent {
            return false;
        }
        self.live_counts[slot.lane.idx()] -= 1;
        slot.lane = Lane::Urgent;
        self.live_counts[Lane::Urgent.idx()] += 1;
        self.lanes[Lane::Urgent.idx()].push_back(handle);
        true
    }

    /// Marks an in-flight worker compiling `id` as boosted once and returns its OS tid for
    /// `set_worker_nice` (called outside the queue lock).
    fn promote_inflight(&mut self, id: u64) -> Option<u32> {
        if let Some(&mut (tid, ref mut boosted)) = self.inflight.get_mut(&id)
            && !*boosted
            && tid != 0
        {
            *boosted = true;
            return Some(tid);
        }
        None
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
        let mut handles = Vec::with_capacity(all);
        for i in 0..all {
            let (dev, queue, done, gpl) = (dev.clone(), queue.clone(), done.clone(), gpl.clone());
            if let Ok(h) = std::thread::Builder::new().name(format!("vkback-pipe{i}")).spawn(move || {
                // INVARIANT (#268): placed before any job, so the worker never runs on its creator's mask.
                ccd::pin(ccd::Group::Offload);
                let my_tid = current_worker_tid();
                loop {
                    let job = {
                        let mut q = umem::lockwait::lock(&queue.0).unwrap_or_else(|e| e.into_inner());
                        loop {
                            if q.closed && q.is_empty() {
                                return;
                            }
                            if i < q.active
                                && let Some(j) = q.pop() {
                                    q.inflight.insert(j.id, (my_tid, false));
                                    break j;
                                }
                            q = queue.1.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let r = {
                        let _guard = InflightGuard { queue: &queue.0, id: job.id, tid: my_tid };
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make_gpl(&dev, cache, gpl.as_deref(), &job)))
                            .unwrap_or_else(|_| Err("pipeline make panicked".into()))
                    };
                    umem::lockwait::lock(&done.0).unwrap_or_else(|e| e.into_inner()).push((job.id, job.n, r));
                    done.1.notify_all();
                }
            }) {
                handles.push(h);
            }
        }
        Workers { queue, done, all, handles }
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

    /// Jobs not taken by a worker yet (`Urgent`, `Background`), excluding stale tombstones.
    pub fn queued(&self) -> (usize, usize) {
        umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner()).queued_counts()
    }

    /// Queues `job`: in `Lane::Urgent` when a draw waits for it (`urgent`), else `Lane::Background`.
    // reason: the rejected job is handed back whole so the caller can run it inline.
    #[allow(clippy::result_large_err)]
    pub fn send(&self, job: Job, urgent: bool) -> Result<(), Job> {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        q.push(job, Lane::from_urgent(urgent))?;
        drop(q);
        // All: a waiting worker above the active count would take the wake-up and wait again.
        self.queue.1.notify_all();
        Ok(())
    }

    /// A draw waits for pipeline `id`: if the warm-up queued it and no worker took it yet, promote
    /// it to `Lane::Urgent` in O(1); if a worker is already compiling `id`, boost that worker's
    /// priority once until done.
    pub fn promote(&self, id: u64) {
        let mut q = umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner());
        if q.promote_queued(id) {
            drop(q);
            self.queue.1.notify_all();
            return;
        }
        if let Some(tid) = q.promote_inflight(id) {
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

    /// No more jobs: the workers end when the queue is empty.
    pub fn close(&self) {
        umem::lockwait::lock(&self.queue.0).unwrap_or_else(|e| e.into_inner()).closed = true;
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
    let salt = crate::spv_pass::valdump::active_cache_salt() ^ crate::spv_pass::flatbda::active_cache_salt();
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

    /// INVARIANT (#gpu-preflight): a required subgroup size is only ever one the device reports; 64 lanes on a
    /// 32-lane GPU becomes 32, and a stage the device lists no required sizes for asks for none.
    #[test]
    fn required_subgroup_size_is_validated_against_the_device() {
        use super::{validate_size, SUBGROUP_CLAMPED, SUBGROUP_DROPPED};
        use ash::vk::ShaderStageFlags as S;
        use std::sync::atomic::Ordering::Relaxed;
        use umem::gpusel::SubgroupLimits as L;
        let nv = Some(L { min: 32, max: 32, stages: L::ENGINE_STAGES });
        let intel = Some(L { min: 8, max: 32, stages: L::ENGINE_STAGES });
        let (c0, d0) = (SUBGROUP_CLAMPED.load(Relaxed), SUBGROUP_DROPPED.load(Relaxed));
        // Not known (no device opened): what the title wants, as before.
        assert_eq!(validate_size(None, S::COMPUTE, 64), Some(64));
        // RDNA takes both console sizes and mesh/task at 64 untouched.
        let rdna = Some(L::RDNA);
        assert_eq!((validate_size(rdna, S::COMPUTE, 64), validate_size(rdna, S::COMPUTE, 32), validate_size(rdna, S::MESH_EXT, 64), validate_size(rdna, S::TASK_EXT, 64)), (Some(64), Some(32), Some(64), Some(64)));
        assert_eq!((SUBGROUP_CLAMPED.load(Relaxed), SUBGROUP_DROPPED.load(Relaxed)), (c0, d0), "valid sizes are not counted");
        // A 32-lane device: 64 is invalid usage, so it is clamped (and counted).
        assert_eq!((validate_size(nv, S::COMPUTE, 64), validate_size(nv, S::MESH_EXT, 64), validate_size(intel, S::COMPUTE, 64), validate_size(nv, S::COMPUTE, 32)), (Some(32), Some(32), Some(32), Some(32)));
        assert_eq!(SUBGROUP_CLAMPED.load(Relaxed) - c0, 3);
        // A stage outside requiredSubgroupSizeStages asks for none (counted).
        let compute_only = Some(L { stages: S::COMPUTE, ..L::RDNA });
        assert_eq!(validate_size(compute_only, S::MESH_EXT, 64), None);
        assert_eq!(SUBGROUP_DROPPED.load(Relaxed) - d0, 1);
    }

    #[test]
    fn stage_size_wants_64_for_mesh_and_task_and_the_console_size_for_compute() {
        use super::stage_size_for;
        use ash::vk::ShaderStageFlags as S;
        use umem::gpusel::SubgroupLimits as L;
        for limits in [None, Some(L::RDNA)] {
            assert_eq!((stage_size_for(limits, S::MESH_EXT, None), stage_size_for(limits, S::TASK_EXT, None)), (Some(64), Some(64)));
            assert_eq!(stage_size_for(limits, S::FRAGMENT, None), None);
            assert_eq!(stage_size_for(limits, S::COMPUTE, Some(w([32, 0, 0], [0, 0]))), Some(32));
            assert_eq!(stage_size_for(limits, S::COMPUTE, None), Some(64));
        }
    }

    /// INVARIANT (#497): On 32-lane GPUs (NVIDIA `32..=32`, Intel `8..=32`), `stage_size_for`
    /// requests `32` cleanly for compute, mesh, and task stages so `validate_size` never triggers
    /// spurious `SUBGROUP_CLAMPED` or `SUBGROUP_DROPPED` warnings.
    #[test]
    fn wave32_devices_request_32_without_clamping_497() {
        use super::{console_size_for, stage_size_for, validate_size, SUBGROUP_CLAMPED, SUBGROUP_DROPPED};
        use ash::vk::ShaderStageFlags as S;
        use std::sync::atomic::Ordering::Relaxed;
        use umem::gpusel::SubgroupLimits as L;
        let nv = Some(L { min: 32, max: 32, stages: L::ENGINE_STAGES });
        let intel = Some(L { min: 8, max: 32, stages: L::ENGINE_STAGES });
        let (c0, d0) = (SUBGROUP_CLAMPED.load(Relaxed), SUBGROUP_DROPPED.load(Relaxed));
        for limits in [nv, intel] {
            for (st, waves) in [
                (S::MESH_EXT, None),
                (S::TASK_EXT, None),
                (S::COMPUTE, None),
                (S::COMPUTE, Some(w([0, 0, 0], [0, 0]))),
                (S::COMPUTE, Some(w([32, 0, 0], [0, 0]))),
                (S::COMPUTE, Some(w([64, 0, 0], [0, 0]))),
                (S::COMPUTE, Some(w([32, 64, 64], [0, 0]))),
            ] {
                let want = stage_size_for(limits, st, waves).expect("engine stage wants 32");
                assert_eq!(want, 32, "stage {st:?} waves {waves:?}");
                assert_eq!(validate_size(limits, st, want), Some(32));
            }
            assert_eq!(stage_size_for(limits, S::FRAGMENT, None), None);
            assert_eq!(console_size_for(limits, w([0, 0, 0], [0, 0])), 32);
            assert_eq!(console_size_for(limits, w([64, 0, 0], [0, 0])), 32);
        }
        assert_eq!((SUBGROUP_CLAMPED.load(Relaxed), SUBGROUP_DROPPED.load(Relaxed)), (c0, d0), "no spurious clamping on Wave32 devices");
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

    fn dummy_job(id: u64) -> super::Job {
        super::Job {
            id,
            n: 1,
            stages: Vec::new(),
            layout: ash::vk::PipelineLayout::null(),
            sampler_key: [0u8; 16],
            gfx: None,
        }
    }

    #[test]
    fn pipejob_promote_moves_warm_to_urgent_o1_and_notifies_485() {
        use super::{Lane, Queues};
        let mut q = Queues::default();
        for id in 1..=64u64 {
            assert!(q.push(dummy_job(id), Lane::Background).is_ok());
        }
        assert_eq!(q.queued_counts(), (0, 64));
        // Promote tail id from Background -> Urgent in O(1).
        assert!(q.promote_queued(64));
        assert_eq!(q.queued_counts(), (1, 63));
        // Idempotent on repeat promotion and missing id.
        assert!(!q.promote_queued(64));
        assert!(!q.promote_queued(999));

        // Urgent pops first, then remaining Background jobs FIFO, skipping the stale tombstone.
        let mut popped = Vec::with_capacity(64);
        while let Some(job) = q.pop() {
            popped.push(job.id);
        }
        let mut expected = vec![64u64];
        expected.extend(1..=63u64);
        assert_eq!(popped, expected);
        assert!(q.is_empty());
        assert_eq!(q.queued_counts(), (0, 0));

        // Closed queue returns the rejected Job unchanged without entering any lane.
        q.closed = true;
        let rejected = q.push(dummy_job(777), Lane::Urgent).expect_err("closed queue must return Err(job)");
        assert_eq!(rejected.id, 777);
        assert!(q.is_empty());
        assert_eq!(q.queued_counts(), (0, 0));
    }

    #[test]
    fn pipejob_inflight_promote_boosts_once_and_guard_clears_485() {
        use super::{InflightGuard, Mutex, Queues};
        let queue = Mutex::new(Queues::default());
        {
            let mut q = umem::lockwait::lock(&queue).unwrap();
            q.inflight.insert(42, (12345, false));
            assert_eq!(q.promote_inflight(42), Some(12345));
            // Second promotion of the same in-flight pipeline is a no-op.
            assert_eq!(q.promote_inflight(42), None);
            assert_eq!(q.inflight.get(&42), Some(&(12345, true)));
        }
        // InflightGuard clears the entry even on panic unwind (use tid=0 so drop never signals a real OS tid).
        {
            let mut q = umem::lockwait::lock(&queue).unwrap();
            q.inflight.insert(99, (0, true));
        }
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = InflightGuard { queue: &queue, id: 99, tid: 0 };
            panic!("worker panic");
        }));
        assert!(panicked.is_err());
        assert!(!umem::lockwait::lock(&queue).unwrap().inflight.contains_key(&99));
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

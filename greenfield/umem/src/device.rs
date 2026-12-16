//! Vulkan device initialization, capability queries, memory budgets, and teardown for [`Memory`].
//!
//! `Memory::new` selects a physical device via `gpusel`, enables sparse binding + external memory
//! extensions (and renderer extensions when `Config::full_features` is set), discovers memory types
//! and heaps, and constructs the queues and sparse-bind timeline (`binds::Order`).
//!
//! Capability accessors are lock-free after construction; `budget` reads atomics (`held`/`used`)
//! plus `vkGetPhysicalDeviceMemoryProperties2`, while `stats` snapshots `Memory::state` and
//! `Order::pending`. `Drop` unmaps live CPU views, discards unsent binds, drains `Order`, and
//! destroys chunks, sparse windows, device, and instance.

use crate::lockwait;
use crate::lookup::{Lookup, PAGE};
use crate::derivatives::{self, ComputeDerivatives};
use crate::os;
use crate::{binds, bindlog, gpusel, hostcache::HostCache, memreport, Budget, Config, DgcCaps, Error, Kind, Memory, Result, State, Stats};
use ash::vk;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex};

/// Raw `VK_EXT_device_generated_commands` extension name (`ash 0.38` predates Vulkan 1.3.296, `#468`).
pub const DGC_EXT_NAME: &std::ffi::CStr = c"VK_EXT_device_generated_commands";
const DGC_STYPE_FEATURES: u32 = 1_000_572_000;
const DGC_STYPE_PROPERTIES: u32 = 1_000_572_001;

#[repr(C)]
pub struct RawDgcFeatures {
    pub s_type: u32,
    pub p_next: *mut std::ffi::c_void,
    pub device_generated_commands: vk::Bool32,
    pub dynamic_generated_pipeline_layout: vk::Bool32,
}

#[repr(C)]
struct RawDgcProperties {
    s_type: u32,
    p_next: *mut std::ffi::c_void,
    max_indirect_pipeline_count: u32,
    max_indirect_shader_object_count: u32,
    max_indirect_sequence_count: u32,
    max_indirect_commands_token_count: u32,
    max_indirect_commands_token_offset: u32,
    max_indirect_commands_indirect_stride: u32,
    supported_indirect_commands_input_modes: u32,
    supported_indirect_commands_shader_stages: u32,
    supported_indirect_commands_shader_stages_pipeline_binding: u32,
    supported_indirect_commands_shader_stages_shader_binding: u32,
    device_generated_commands_transform_feedback: vk::Bool32,
    device_generated_commands_multi_draw_indirect_count: vk::Bool32,
}

impl RawDgcFeatures {
    pub fn empty() -> Self {
        Self {
            s_type: DGC_STYPE_FEATURES,
            p_next: std::ptr::null_mut(),
            device_generated_commands: vk::FALSE,
            dynamic_generated_pipeline_layout: vk::FALSE,
        }
    }
}

impl RawDgcProperties {
    fn empty() -> Self {
        Self {
            s_type: DGC_STYPE_PROPERTIES,
            p_next: std::ptr::null_mut(),
            max_indirect_pipeline_count: 0,
            max_indirect_shader_object_count: 0,
            max_indirect_sequence_count: 0,
            max_indirect_commands_token_count: 0,
            max_indirect_commands_token_offset: 0,
            max_indirect_commands_indirect_stride: 0,
            supported_indirect_commands_input_modes: 0,
            supported_indirect_commands_shader_stages: 0,
            supported_indirect_commands_shader_stages_pipeline_binding: 0,
            supported_indirect_commands_shader_stages_shader_binding: 0,
            device_generated_commands_transform_feedback: vk::FALSE,
            device_generated_commands_multi_draw_indirect_count: vk::FALSE,
        }
    }
}

/// Queries `VK_EXT_device_generated_commands` physical-device properties (`#468`).
///
/// # Safety
/// `instance` and `pdev` must be valid Vulkan handles.
pub unsafe fn query_dgc_caps(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    dynamic_pipeline_layout: bool,
) -> DgcCaps {
    let mut props = RawDgcProperties::empty();
    let mut p2 = vk::PhysicalDeviceProperties2 {
        p_next: (&mut props as *mut RawDgcProperties).cast(),
        ..Default::default()
    };
    unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
    DgcCaps {
        supported: true,
        dynamic_pipeline_layout,
        multi_draw_indirect_count: props.device_generated_commands_multi_draw_indirect_count == vk::TRUE,
        max_indirect_sequence_count: props.max_indirect_sequence_count,
        max_indirect_commands_token_count: props.max_indirect_commands_token_count,
        max_indirect_commands_token_offset: props.max_indirect_commands_token_offset,
        max_indirect_commands_indirect_stride: props.max_indirect_commands_indirect_stride,
        supported_indirect_commands_shader_stages: props.supported_indirect_commands_shader_stages,
        supported_indirect_commands_input_modes: props.supported_indirect_commands_input_modes,
    }
}

/// Probes whether `pdev` supports `VK_EXT_device_generated_commands::deviceGeneratedCommands` (`#468`).
///
/// # Safety
/// `instance` and `pdev` must be valid Vulkan handles.
pub unsafe fn probe_dgc_feature(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> bool {
    let mut f = RawDgcFeatures::empty();
    let mut f2 = vk::PhysicalDeviceFeatures2 {
        p_next: (&mut f as *mut RawDgcFeatures).cast(),
        ..Default::default()
    };
    unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
    f.device_generated_commands == vk::TRUE
}

impl Memory {
    /// Initializes a Vulkan device, queues, sparse-bind ordering, and `umem` state for `cfg`.
    pub fn new(cfg: Config) -> Result<Memory> {
        unsafe {
            // INVARIANT (#508): Route through `crate::load_entry()` so broken Windows implicit
            // Vulkan layers (`VK_LAYER_AMD_switchable_graphics`) are disabled before `vkCreateInstance`.
            let entry = crate::load_entry()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            // full_features (a renderer on this device): the surface extensions too, so it can present.
            let iexts_avail = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
            let ihas = |n: &std::ffi::CStr| iexts_avail.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
            let mut iexts = vec![];
            if cfg.full_features {
                for n in os::instance_surface_exts() {
                    if ihas(n) { iexts.push(n.as_ptr()); }
                }
            }
            // The bind log names every VA range the device maps (bindlog.rs, VK_EXT_device_address_binding_report).
            let surface = !iexts.is_empty();
            // HDR10 output (#217): without VK_EXT_swapchain_colorspace a surface reports (and a swapchain
            // may use) only SRGB_NONLINEAR, so vkback's HDR10_ST2084 negotiation needs it on the instance.
            let swapchain_colorspace = surface && ihas(ash::ext::swapchain_colorspace::NAME);
            if swapchain_colorspace {
                iexts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
            }
            let debug_labels = std::env::var_os("VKB_DEBUG_LABELS").is_some_and(|v| v == "1");
            let va_report = bindlog::on() && ihas(ash::ext::debug_utils::NAME);
            let want_debug_utils = (va_report || debug_labels) && ihas(ash::ext::debug_utils::NAME);
            if want_debug_utils { iexts.push(ash::ext::debug_utils::NAME.as_ptr()); }
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&iexts), None)?;
            if va_report { bindlog::attach(&entry, &instance); }
            let pdevs = instance.enumerate_physical_devices()?;
            // The device (gpusel.rs, docs/gpu-selection.md): the list and the choice, logged once per Memory.
            let needs = gpusel::Needs::umem(cfg.full_features);
            let gpus: Vec<gpusel::GpuInfo> = pdevs.iter().map(|&p| gpusel::describe(&instance, p)).collect();
            for g in &gpus { (cfg.log)(&format!("gpu: {}", g.line(needs))); }
            let fail = |e: String| { (cfg.log)(&format!("gpu: ERROR {e}")); Error::Setup(e) };
            let sel = gpusel::Selector::parse_setting(cfg.gpu.clone().or_else(gpusel::env_selector).as_deref()).map_err(fail)?;
            let choice = gpusel::choose(&gpus, sel.as_ref(), needs).map_err(fail)?;
            (cfg.log)(&format!("gpu: using {}", choice.explain(&gpus, sel.as_ref(), needs)));
            let pdev = pdevs[choice.index];
            let gpu_type = gpus[choice.index].kind;
            let vendor_id = gpus[choice.index].vendor_id;
            let subgroup_limits = gpus[choice.index].caps.subgroup;
            let avail = instance.enumerate_device_extension_properties(pdev)?;
            let has = |n: &std::ffi::CStr| avail.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
            let mut exts = vec![];
            // INVARIANT (#480): External memory extensions enabled here must stay in lockstep with
            // `gpusel::Caps::missing` and `os_unix.rs`/`os_win.rs`: Unix uses fd + dma-buf, Windows
            // uses `VK_EXT_external_memory_host`.
            #[cfg(unix)]
            {
                for need in [ash::khr::external_memory_fd::NAME, ash::ext::external_memory_dma_buf::NAME] {
                    if !has(need) { return Err(Error::Setup(format!("missing device extension {need:?}"))); }
                    exts.push(need.as_ptr());
                }
            }
            #[cfg(windows)]
            {
                if !has(ash::ext::external_memory_host::NAME) {
                    return Err(Error::Setup("missing device extension \"VK_EXT_external_memory_host\"".into()));
                }
                exts.push(ash::ext::external_memory_host::NAME.as_ptr());
            }
            let has_budget = has(ash::ext::memory_budget::NAME);
            if has_budget { exts.push(ash::ext::memory_budget::NAME.as_ptr()); }
            let va_report = va_report && has(ash::ext::device_address_binding_report::NAME);
            if va_report { exts.push(ash::ext::device_address_binding_report::NAME.as_ptr()); }
            let mut vaf = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default().report_address_binding(va_report);
            let qf = instance.get_physical_device_queue_family_properties(pdev).iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER)
                    || q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or(Error::Setup("no graphics queue".into()))? as u32;
            let mut sup12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut sup = vk::PhysicalDeviceFeatures2::default().push_next(&mut sup12);
            instance.get_physical_device_features2(pdev, &mut sup);
            let sparse_ok = {
                let f = instance.get_physical_device_features(pdev);
                f.sparse_binding == vk::TRUE && f.sparse_residency_buffer == vk::TRUE
            };
            let capture_replay = sup12.buffer_device_address_capture_replay == vk::TRUE;
            // Timeline semaphores: sparse binds are ordered on the GPU (`binds`).
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
                .buffer_device_address_capture_replay(capture_replay).timeline_semaphore(true);
            let prio = [1.0f32];
            let prio2 = [1.0f32, 1.0f32];
            let prio3 = [1.0f32, 1.0f32, 1.0f32];
            let prio4 = [1.0f32, 1.0f32, 1.0f32, 1.0f32];
            let qfs = instance.get_physical_device_queue_family_properties(pdev);
            // Binds go through their own queue (a compute family if there is one),
            // so they never need the caller's queue.
            let bind_qf = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)).map(|i| i as u32);
            let transfer_qf = qfs.iter().enumerate().position(|(i, q)| {
                let idx = i as u32;
                idx != qf
                    && Some(idx) != bind_qf
                    && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    && !q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            }).map(|i| i as u32);
            let mut qci = vec![vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            if let Some(b) = bind_qf {
                let n = qfs[b as usize].queue_count;
                // INVARIANT (#264): Queue indices on `bind_qf` are assigned deterministically:
                // 0 = sparse_queue, 1 = present_queue, 2 = async fill compute_queue,
                // 3 = dedicated title compute queue (`title_compute_queue`) when `queue_count >= 4`.
                let p: &[f32] = match bind_family_queue_request(n) {
                    4 => &prio4,
                    3 => &prio3,
                    2 => &prio2,
                    _ => &prio,
                };
                qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(b).queue_priorities(p));
            }
            if let Some(t) = transfer_qf {
                qci.push(vk::DeviceQueueCreateInfo::default().queue_family_index(t).queue_priorities(&prio));
            }
            let feats = vk::PhysicalDeviceFeatures::default()
                .sparse_binding(sparse_ok).sparse_residency_buffer(sparse_ok);
            let compute_derivatives = if cfg.full_features { ComputeDerivatives::query(&instance, pdev) } else { ComputeDerivatives::default() };
            let hdr_metadata = cfg.full_features
                && surface
                && swapchain_colorspace
                && has(ash::khr::swapchain::NAME)
                && has(ash::ext::hdr_metadata::NAME);
            let (device, gpl_ok, present_wait, ray_query, hic_ok, fsr_ok, prob_ok, mprio_ok, dgc_ok, dgc_dyn_pl) = if cfg.full_features {
                let mut g11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut g12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut g13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
                let mut quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
                let mut maxrec = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
                let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                let mut descbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
                let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
                let mut minlod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
                let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
                let mut depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
                let mut border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
                let mut gpl_feat = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
                let mut exts = exts.clone();
                let mut g2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut g11).push_next(&mut g12).push_next(&mut g13);
                if has(ash::ext::mesh_shader::NAME) { exts.push(ash::ext::mesh_shader::NAME.as_ptr()); g2 = g2.push_next(&mut mesh); }
                if has(ash::khr::fragment_shader_barycentric::NAME) { exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr()); g2 = g2.push_next(&mut bary); }
                if has(ash::khr::shader_quad_control::NAME) { exts.push(ash::khr::shader_quad_control::NAME.as_ptr()); g2 = g2.push_next(&mut quad); }
                if has(ash::khr::shader_maximal_reconvergence::NAME) { exts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr()); g2 = g2.push_next(&mut maxrec); }
                if has(ash::khr::swapchain::NAME) && surface { exts.push(ash::khr::swapchain::NAME.as_ptr()); }
                // HDR10 mastering metadata on the swapchain (vkSetHdrMetadataEXT, #217); optional.
                if hdr_metadata {
                    exts.push(ash::ext::hdr_metadata::NAME.as_ptr());
                }
                if has(ash::ext::descriptor_buffer::NAME) { exts.push(ash::ext::descriptor_buffer::NAME.as_ptr()); g2 = g2.push_next(&mut descbuf); }
                if has(ash::ext::robustness2::NAME) { exts.push(ash::ext::robustness2::NAME.as_ptr()); g2 = g2.push_next(&mut rob2); }
                // Sized index buffer binds (vkCmdBindIndexBuffer2KHR), as vkd3d-proton requires it (device.c:2653):
                // without a size an index view reads on to its buffer object's end (spans review #6).
                if has(ash::khr::maintenance5::NAME) { exts.push(ash::khr::maintenance5::NAME.as_ptr()); g2 = g2.push_next(&mut m5); }
                // ResourceMinLODClamp of texture SRVs (VkImageViewMinLodCreateInfoEXT), as vkd3d-proton maps it
                // (resource.c vkd3d_setup_texture_view): streamed textures clamp sampling above levels not loaded yet.
                if has(ash::ext::image_view_min_lod::NAME) { exts.push(ash::ext::image_view_min_lod::NAME.as_ptr()); g2 = g2.push_next(&mut minlod); }
                // Fragment shader interlock: rasterizer ordered views (`boxon-vkshader` makes the console's
                // ordered sections into them, the hair cards), as vkd3d-proton enables it (device.c:133, 1587) and
                // reports ROVs with pixel and sample interlock (device.c:9306).
                if has(ash::ext::fragment_shader_interlock::NAME) { exts.push(ash::ext::fragment_shader_interlock::NAME.as_ptr()); g2 = g2.push_next(&mut interlock); }
                // Conservative rasterization (D3D12 ConservativeRaster), as vkd3d-proton enables it (device.c:112) and
                // applies it per pipeline (state.c:3757-3770). No feature struct.
                if has(ash::ext::conservative_rasterization::NAME) { exts.push(ash::ext::conservative_rasterization::NAME.as_ptr()); }
                // Depth clip apart from depth clamp (D3D12 DepthClipEnable; D3D always clamps), as vkd3d-proton
                // enables it (device.c) and applies it per pipeline (state.c:3772-3782).
                if has(ash::ext::depth_clip_enable::NAME) { exts.push(ash::ext::depth_clip_enable::NAME.as_ptr()); g2 = g2.push_next(&mut depth_clip); }
                // Border colours other than the three standard ones (heap samplers' BorderColor), as vkd3d-proton
                // (resource.c:8505-8540, without format).
                if has(ash::ext::custom_border_color::NAME) { exts.push(ash::ext::custom_border_color::NAME.as_ptr()); g2 = g2.push_next(&mut border); }
                let want_present_wait = surface
                    && has(ash::khr::swapchain::NAME)
                    && has(ash::khr::present_id::NAME)
                    && has(ash::khr::present_wait::NAME);
                let mut pid_feat = vk::PhysicalDevicePresentIdFeaturesKHR::default();
                let mut pwait_feat = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
                if want_present_wait {
                    exts.push(ash::khr::present_id::NAME.as_ptr());
                    exts.push(ash::khr::present_wait::NAME.as_ptr());
                    g2 = g2.push_next(&mut pid_feat).push_next(&mut pwait_feat);
                }
                // Graphics pipeline library: fast-link unrecorded graphics PSOs from cached shader libraries.
                let want_gpl = has(ash::khr::pipeline_library::NAME) && has(ash::ext::graphics_pipeline_library::NAME);
                if want_gpl {
                    exts.push(ash::khr::pipeline_library::NAME.as_ptr());
                    exts.push(ash::ext::graphics_pipeline_library::NAME.as_ptr());
                    g2 = g2.push_next(&mut gpl_feat);
                }
                // Hardware ray tracing (VK_KHR_ray_query + VK_KHR_acceleration_structure + VK_KHR_deferred_host_operations).
                let want_rt = has(ash::khr::deferred_host_operations::NAME)
                    && has(ash::khr::acceleration_structure::NAME)
                    && has(ash::khr::ray_query::NAME);
                let mut accel_feat = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut rq_feat = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                if want_rt {
                    exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
                    exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
                    exts.push(ash::khr::ray_query::NAME.as_ptr());
                    g2 = g2.push_next(&mut accel_feat).push_next(&mut rq_feat);
                }
                // Direct host-to-image uploads for non-target CPU-detiled textures (#224).
                let want_hic = has(ash::ext::host_image_copy::NAME);
                let mut hic_feat = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
                if want_hic {
                    exts.push(ash::ext::host_image_copy::NAME.as_ptr());
                    g2 = g2.push_next(&mut hic_feat);
                }
                // Variable rate shading (#214): `RSSetShadingRate` (pipeline + primitive rates) and the Tier-2
                // shading-rate image (attachment rate), as vkd3d-proton enables it (device.c). Optional: a device
                // without it runs every draw at full rate (vkback `dev/vrs.rs`).
                let want_fsr = has(ash::khr::fragment_shading_rate::NAME);
                let mut fsr_feat = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
                if want_fsr {
                    exts.push(ash::khr::fragment_shading_rate::NAME.as_ptr());
                    g2 = g2.push_next(&mut fsr_feat);
                }
                // Per-pipeline robustness (#263): vkback may lower its title pipelines' uniform and storage buffer
                // robustness per pipeline (vkback `dev/robust.rs`). The device-wide behaviour is unchanged.
                let want_prob = has(ash::ext::pipeline_robustness::NAME);
                let mut prob_feat = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
                if want_prob {
                    exts.push(ash::ext::pipeline_robustness::NAME.as_ptr());
                    g2 = g2.push_next(&mut prob_feat);
                }
                // Kernel/TTM VRAM residency priority hints (#453): lets umem and vkback tag hot
                // render targets / RTAS / descriptor buffers above cold streamed textures.
                let want_mprio = has(ash::ext::memory_priority::NAME);
                let mut mprio_feat = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
                if want_mprio {
                    exts.push(ash::ext::memory_priority::NAME.as_ptr());
                    g2 = g2.push_next(&mut mprio_feat);
                }
                // Device-generated commands (#468): opt-in draw coalescing in vkback (`VKB_DGC=1`).
                // Requires VK_KHR_maintenance5 (PipelineCreateFlags2 / BufferUsageFlags2).
                let want_dgc = has(DGC_EXT_NAME)
                    && has(ash::khr::maintenance5::NAME)
                    && probe_dgc_feature(&instance, pdev);
                let mut dgc_feat = RawDgcFeatures::empty();
                if want_dgc {
                    exts.push(DGC_EXT_NAME.as_ptr());
                }
                // INVARIANT (#266): dxil-probe emits SPV_KHR_compute_shader_derivatives (mesh shaders' quad
                // operations), so the renderer's device enables the extension wherever it is offered; where it is
                // not, translation is told so (vkback `shader::derivative_args`) from this same query.
                let mut derivs = compute_derivatives.features();
                if compute_derivatives.enabled() { exts.push(derivatives::NAME.as_ptr()); g2 = g2.push_next(&mut derivs); }
                // Every queried feature stays on, robustBufferAccess included: robustBufferAccess2 requires it
                // (VUID-VkPhysicalDeviceRobustness2FeaturesEXT-robustBufferAccess2-04000), and vkd3d-proton
                // enables both (device.c:2625 requires robustness2; it never turns robustBufferAccess off).
                // Device memory by owner (UMEM_MEMREPORT=1, diagnostics; memreport.rs): full_features devices only.
                let report = memreport::enabled() && has(ash::ext::device_memory_report::NAME) && {
                    let mut f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
                    instance.get_physical_device_features2(pdev, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f));
                    f.device_memory_report == vk::TRUE
                };
                let mut report_f = vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT::default();
                if report { exts.push(ash::ext::device_memory_report::NAME.as_ptr()); g2 = g2.push_next(&mut report_f); }
                // INVARIANT (#468): Prepend raw `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`
                // after all ash `.push_next()` calls so `g2` chains it into both
                // `get_physical_device_features2` and `create_device`.
                if want_dgc {
                    dgc_feat.p_next = g2.p_next;
                    g2.p_next = (&mut dgc_feat as *mut RawDgcFeatures).cast();
                }
                instance.get_physical_device_features2(pdev, &mut g2);
                let mut report_ci = vk::DeviceDeviceMemoryReportCreateInfoEXT::default().pfn_user_callback(Some(memreport::callback));
                let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut g2);
                if va_report { dci = dci.push_next(&mut vaf); }
                if report { dci = dci.push_next(&mut report_ci); }
                let dev = instance.create_device(pdev, &dci, None)?;
                let gpl_ok = want_gpl && gpl_feat.graphics_pipeline_library == vk::TRUE;
                let pwait_ok = want_present_wait
                    && pid_feat.present_id == vk::TRUE
                    && pwait_feat.present_wait == vk::TRUE;
                let rt_ok = want_rt
                    && accel_feat.acceleration_structure == vk::TRUE
                    && rq_feat.ray_query == vk::TRUE;
                let hic_ok = want_hic && hic_feat.host_image_copy == vk::TRUE;
                let fsr_ok = want_fsr
                    && (fsr_feat.pipeline_fragment_shading_rate == vk::TRUE
                        || fsr_feat.primitive_fragment_shading_rate == vk::TRUE
                        || fsr_feat.attachment_fragment_shading_rate == vk::TRUE);
                let prob_ok = want_prob && prob_feat.pipeline_robustness == vk::TRUE;
                let mprio_ok = want_mprio && mprio_feat.memory_priority == vk::TRUE;
                let dgc_ok = want_dgc && dgc_feat.device_generated_commands == vk::TRUE;
                let dgc_dyn_pl = dgc_ok && dgc_feat.dynamic_generated_pipeline_layout == vk::TRUE;
                (dev, gpl_ok, pwait_ok, rt_ok, hic_ok, fsr_ok, prob_ok, mprio_ok, dgc_ok, dgc_dyn_pl)
            } else {
                let mut dci = vk::DeviceCreateInfo::default()
                    .enabled_features(&feats).queue_create_infos(&qci).enabled_extension_names(&exts).push_next(&mut f12);
                if va_report { dci = dci.push_next(&mut vaf); }
                (instance.create_device(pdev, &dci, None)?, false, false, false, false, false, false, false, false, false)
            };
            let mut ext = os::create_ext_dev(&instance, &device);

            // INVARIANT (#490): Windows WDDM rejects arbitrary unreserved high-canonical
            // `opaqueCaptureAddress` values and uses driver-assigned sparse window VAs, so
            // `capture_replay` is required only on Unix where pinned `BIAS_REQUEST` windows are
            // used. Sparse binding + residency remain mandatory on all platforms.
            if !sparse_ok || (!cfg!(windows) && !capture_replay) {
                return Err(Error::Setup("umem needs sparse binding + capture replay (the title windows)".into()));
            }
            let sparse_queue = match bind_qf {
                Some(b) => device.get_device_queue(b, 0),
                None => return Err(Error::Setup("no queue family for sparse binds".into())),
            };
            let present_queue = bind_qf
                .filter(|&b| qfs[b as usize].queue_count >= 2)
                .map(|b| (device.get_device_queue(b, 1), b));
            let compute_queue = bind_qf
                .filter(|&b| qfs[b as usize].queue_count >= 3 && qfs[b as usize].queue_flags.contains(vk::QueueFlags::COMPUTE))
                .map(|b| (device.get_device_queue(b, 2), b));
            let (title_compute_queue, title_compute_queue_dedicated) = match bind_qf.and_then(|b| {
                let props = &qfs[b as usize];
                title_compute_queue_slot(props.queue_count, props.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|(slot, dedicated)| ((device.get_device_queue(b, slot), b), dedicated))
            }) {
                Some((q, dedicated)) => (Some(q), dedicated),
                None => (None, false),
            };
            let transfer_queue = transfer_qf.map(|t| (device.get_device_queue(t, 0), t));
            let order = binds::Order::new(&device)?;
            let mp = instance.get_physical_device_memory_properties(pdev);
            type F = vk::MemoryPropertyFlags;
            let find = |want: F, not: F| crate::gpusel::find_memory_type(&mp, want, not);
            let types = [
                crate::gpusel::vram_kind_type(&mp),
                find(F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::DEVICE_LOCAL),
                find(F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL | F::HOST_CACHED),
            ];
            os::probe_device(&device, &mut ext, &types);
            let heaps = types.map(|t| t.map(|t| mp.memory_types[t as usize].heap_index).unwrap_or(0));
            #[cfg(windows)]
            let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut p11 = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11);
            if gpl_ok {
                p2 = p2.push_next(&mut gpl_props);
            }
            #[cfg(windows)]
            {
                p2 = p2.push_next(&mut host_props);
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            let sparse_address_space_size = p2.properties.limits.sparse_address_space_size;
            let pinned_va = crate::window_opaque_capture_address(
                0,
                sparse_address_space_size,
                capture_replay,
                cfg!(windows),
            )
            .is_some();
            let gpl_fast = gpl_ok && gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
            #[cfg(windows)]
            if host_props.min_imported_host_pointer_alignment == 0
                || host_props.min_imported_host_pointer_alignment > os::WIN_GRAN
            {
                return Err(Error::Setup(format!(
                    "VK_EXT_external_memory_host min alignment {} exceeds 64 KiB",
                    host_props.min_imported_host_pointer_alignment
                )));
            }
            let dgc_caps = if dgc_ok {
                query_dgc_caps(&instance, pdev, dgc_dyn_pl)
            } else {
                DgcCaps::default()
            };
            let max_bo = cfg.max_bo.min(p11.max_memory_allocation_size) / PAGE * PAGE;
            let mut cfg = cfg;
            gpusel::clamp_vram_limit_for_device(&mp, gpu_type, &mut cfg);
            Ok(Memory {
                cfg, _entry: entry, instance, pdev, gpu_type, vendor_id, subgroup_limits, device, ext, queue_family: qf, has_budget, capture_replay, sparse_address_space_size, pinned_va: pinned_va.into(), gpl_fast, present_wait, ray_query, swapchain_colorspace, hdr_metadata, debug_utils: want_debug_utils, host_image_copy: hic_ok, fragment_shading_rate: fsr_ok, pipeline_robustness: prob_ok, memory_priority: mprio_ok, dgc_caps, compute_derivatives, sparse_queue, present_queue, compute_queue, title_compute_queue, title_compute_queue_dedicated, transfer_queue, order, device_bias: 0.into(),
                types, heaps, max_bo, lookup: Lookup::new(), state: Mutex::new(State::new()), idle: Condvar::new(),
                held: Default::default(), used: Default::default(), host_cache: HostCache::new(),
                map_gen: 1.into(), migrate_dma: Mutex::new(None), migrate_submits: 0.into(),
            })
        }
    }

    pub fn device(&self) -> &ash::Device { &self.device }
    pub fn instance(&self) -> &ash::Instance { &self.instance }
    pub fn queue_family(&self) -> u32 { self.queue_family }
    pub fn present_queue(&self) -> Option<(vk::Queue, u32)> { self.present_queue }
    pub fn compute_queue(&self) -> Option<(vk::Queue, u32)> { self.compute_queue }
    /// Compute queue for title `kind == 2` async compute lists (`#264`): dedicated `(bind_qf, 3)`
    /// when `queue_count >= 4`, else shared `(bind_qf, 2)` when `queue_count == 3`.
    pub fn title_compute_queue(&self) -> Option<(vk::Queue, u32)> { self.title_compute_queue }
    /// True when [`Self::title_compute_queue`] is a dedicated hardware queue distinct from
    /// [`Self::compute_queue`].
    pub fn title_compute_queue_dedicated(&self) -> bool { self.title_compute_queue_dedicated }
    pub fn transfer_queue(&self) -> Option<(vk::Queue, u32)> { self.transfer_queue }
    /// Distinct queue family indices for `VK_SHARING_MODE_CONCURRENT` buffer creation across the
    /// primary graphics family and the async compute family (`#264`).
    #[inline]
    pub fn buffer_sharing_families(&self) -> ([u32; 2], usize) {
        buffer_sharing_families_for(
            self.queue_family,
            self.title_compute_queue.or(self.compute_queue).map(|(_, f)| f),
        )
    }
    /// `device address = title address + device_bias()` for every mapped byte in the title window
    /// (and across all windows when [`Self::has_pinned_windows`] is `true`; 0 until the first window is made).
    pub fn device_bias(&self) -> u64 {
        self.device_bias.load(Relaxed)
    }
    /// `true` when sparse windows use pinned `BIAS_REQUEST` opaque capture addresses (Unix/RADV),
    /// `false` when the driver assigns sparse window VAs (Windows WDDM or narrow `sparseAddressSpaceSize`, `#490`).
    pub fn has_pinned_windows(&self) -> bool {
        self.pinned_va.load(Relaxed)
    }
    /// Reported `VkPhysicalDeviceLimits::sparseAddressSpaceSize` for the selected GPU (`#490`).
    pub fn sparse_address_space_size(&self) -> u64 {
        self.sparse_address_space_size
    }
    /// Monotonically increases whenever any title-to-GPU mapping is added, overwritten, or carved.
    pub fn map_gen(&self) -> u64 {
        self.map_gen.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn has_capture_replay(&self) -> bool { self.capture_replay }
    /// `VK_EXT_graphics_pipeline_library` enabled with `graphicsPipelineLibraryFastLinking`.
    pub fn has_gpl_fast(&self) -> bool { self.gpl_fast }
    /// `VK_KHR_present_id` + `VK_KHR_present_wait` enabled with device features active.
    pub fn has_present_wait(&self) -> bool { self.present_wait }
    /// `VK_EXT_swapchain_colorspace` enabled on the instance (HDR10 surface formats can be listed and used, #217).
    pub fn has_swapchain_colorspace(&self) -> bool {
        self.swapchain_colorspace
    }
    /// `VK_EXT_hdr_metadata` enabled on the device (`vkSetHdrMetadataEXT`, #217).
    pub fn has_hdr_metadata(&self) -> bool {
        self.hdr_metadata
    }
    /// `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` enabled with device features active.
    pub fn has_ray_query(&self) -> bool { self.ray_query }
    /// `VK_EXT_debug_utils` enabled on the Vulkan instance (for command-buffer region labels).
    pub fn has_debug_utils(&self) -> bool { self.debug_utils }
    /// `VK_EXT_host_image_copy` enabled with `hostImageCopy` feature active (#224).
    pub fn has_host_image_copy(&self) -> bool { self.host_image_copy }
    /// `VK_KHR_fragment_shading_rate` enabled with at least one of its three features on (#214).
    pub fn has_fragment_shading_rate(&self) -> bool { self.fragment_shading_rate }
    /// `VK_EXT_pipeline_robustness` enabled with its `pipelineRobustness` feature (full_features, #263):
    /// only then may a pipeline on this device chain `VkPipelineRobustnessCreateInfoEXT`.
    pub fn has_pipeline_robustness(&self) -> bool { self.pipeline_robustness }
    /// `VK_EXT_memory_priority` enabled with its `memoryPriority` feature (full_features, #453):
    /// only then may `vkAllocateMemory` chain `VkMemoryPriorityAllocateInfoEXT`.
    pub fn has_memory_priority(&self) -> bool { self.memory_priority }
    /// `VK_EXT_device_generated_commands` device capabilities (`full_features`, `#468`).
    pub fn dgc_caps(&self) -> DgcCaps { self.dgc_caps }
    /// What of `VK_KHR_compute_shader_derivatives` this device was made with (all off without
    /// `full_features`): translation for it takes this (#266).
    pub fn compute_derivatives(&self) -> ComputeDerivatives { self.compute_derivatives }
    /// Subgroup size control limits reported by the selected physical device (`#497`).
    pub fn subgroup_limits(&self) -> gpusel::SubgroupLimits { self.subgroup_limits }
    /// PCI vendor ID of the selected physical device (`0x1002` for AMD, `0x10de` for NVIDIA, etc.).
    pub fn vendor_id(&self) -> u32 { self.vendor_id }
    /// True when the selected physical device is AMD (`vendor_id == gpusel::VENDOR_AMD`, `#497`).
    pub fn is_rdna(&self) -> bool { self.vendor_id == gpusel::VENDOR_AMD }
    /// Combined host shader translation profile (`ComputeDerivatives`, `SubgroupLimits`, `is_rdna`)
    /// matching `derivatives::profile_of_selected_gpu()` (`#497`).
    pub fn host_shader_profile(&self) -> derivatives::HostShaderProfile {
        derivatives::HostShaderProfile {
            derivatives: self.compute_derivatives,
            subgroup: self.subgroup_limits,
            is_rdna: self.is_rdna(),
        }
    }
    /// Whether the Vulkan driver supports host-pointer aliasing (`MapViewOfFile3` / `dma-buf` `mmap`).
    pub fn supports_host_alias(&self) -> bool { os::supports_host_alias(self) }
    /// VK_EXT_conservative_rasterization enabled (full_features and offered: no feature struct).
    pub fn has_conservative(&self) -> bool {
        self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::conservative_rasterization::NAME)))
    }
    /// VK_EXT_image_view_min_lod enabled with its `minLod` feature (full_features, offered and supported).
    pub fn has_min_lod(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::image_view_min_lod::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.min_lod == vk::TRUE
        }
    }

    /// VK_EXT_depth_clip_enable enabled with its `depthClipEnable` feature (full_features, offered and supported).
    pub fn has_depth_clip_enable(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::depth_clip_enable::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.depth_clip_enable == vk::TRUE
        }
    }

    /// VK_EXT_custom_border_color enabled with customBorderColors and customBorderColorWithoutFormat.
    pub fn has_custom_border_color(&self) -> bool {
        let offered = self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::ext::custom_border_color::NAME)));
        offered && {
            let mut f = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
            unsafe { self.instance.get_physical_device_features2(self.pdev, &mut f2) };
            f.custom_border_colors == vk::TRUE && f.custom_border_color_without_format == vk::TRUE
        }
    }

    /// VK_KHR_maintenance5 enabled on the device (full_features and offered by it).
    pub fn has_maintenance5(&self) -> bool {
        self.cfg.full_features && unsafe { self.instance.enumerate_device_extension_properties(self.pdev) }
            .is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::maintenance5::NAME)))
    }
    pub fn physical_device(&self) -> vk::PhysicalDevice { self.pdev }
    /// Physical device classification (`Discrete`, `Integrated`, etc.).
    pub fn gpu_type(&self) -> gpusel::GpuType { self.gpu_type }
    /// True on unified-memory APUs / integrated GPUs (`vk::PhysicalDeviceType::INTEGRATED_GPU`,
    /// `#362`), where `Kind::Vram` and `Kind::Gtt` share the same physical DRAM.
    pub fn is_uma(&self) -> bool { self.gpu_type.is_uma() }
    pub fn memory_type(&self, k: Kind) -> Option<u32> { self.types[k.index()] }
    pub fn has_kind(&self, k: Kind) -> bool { self.types[k.index()].is_some() }
    /// Returns a snapshot of allocation, lookup, and sparse-bind counters.
    pub fn stats(&self) -> Stats {
        let mut s = lockwait::lock(&self.state).unwrap().stats;
        let pb = lockwait::lock(&self.order.pending).unwrap();
        s.bind_flushes = pb.bind_flushes;
        s.binds_queued = pb.binds_queued;
        s.binds_sent = pb.binds_sent;
        Stats { lookup_busy: self.lookup.busy_answers(), ..s }
    }
    pub fn lookup_table(&self) -> &Lookup { &self.lookup }

    pub(crate) fn log(&self, s: &str) { (self.cfg.log)(s) }

    /// Returns the heap budget and `held`/`used` byte counts for `kind`.
    pub fn budget(&self, kind: Kind) -> Budget {
        let mut b = self.heap_budget(kind);
        b.held = self.held[kind.index()].load(Relaxed);
        b.used = self.used[kind.index()].load(Relaxed);
        b
    }

    fn heap_budget(&self, kind: Kind) -> Budget {
        let (mp, bud) = self.memory_props_and_budget();
        crate::gpusel::heap_budget_of(
            &mp,
            self.has_budget.then_some(&bud),
            self.heaps[kind.index()],
        )
    }

    /// The device's real VRAM heap (the largest `DEVICE_LOCAL` heap, `gpusel::local_heap_budget`)
    /// and its budget: what the `auto` streaming budget tiers from (vkback `streambudget`, #272).
    /// `held`/`used` are `0`. `None` when the device has no device-local heap.
    ///
    /// INVARIANT (#272): not `budget(Kind::Vram)`. That is the heap of the first
    /// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type, a ~256 MiB BAR heap on cards without
    /// resizable BAR; on a ReBAR card both are the same heap and return the same numbers.
    pub fn local_heap_budget(&self) -> Option<(u32, Budget)> {
        let (mp, bud) = self.memory_props_and_budget();
        crate::gpusel::local_heap_budget(&mp, self.has_budget.then_some(&bud))
    }

    /// Effective GPU memory pool budget (`gpusel::effective_gpu_budget`, `#362`): identical to
    /// [`Self::local_heap_budget`] on discrete GPUs, and combines the `DEVICE_LOCAL` carve-out with
    /// the unified GTT heap on `INTEGRATED_GPU` APUs without double-counting single-heap UMA
    /// drivers. `held`/`used` are `0`.
    pub fn effective_gpu_budget(&self) -> Option<(u32, Budget)> {
        let (mp, bud) = self.memory_props_and_budget();
        crate::gpusel::effective_gpu_budget(&mp, self.has_budget.then_some(&bud), self.gpu_type)
    }

    /// The budget of the heap the physical VRAM line reads (vkback `residency::over_line`,
    /// `device_local_pressure`, `vram_has_safety_floor`): [`Self::effective_gpu_budget`] (largest
    /// `DEVICE_LOCAL` heap on discrete GPUs; unified pool on `INTEGRATED_GPU`, `#362`), falling
    /// back to `Kind::Vram`'s heap only on a device without one (`gpusel::physical_line_budget_for`).
    /// `held`/`used` are `0`.
    ///
    /// INVARIANT (#272, #362): the same heap/pool the `auto` streaming budget is sized from and the
    /// one the arena places streamed textures in; not `budget(Kind::Vram)`, a ~256 MiB BAR heap on
    /// cards without resizable BAR, and not a small BIOS carve-out on high-RAM APUs.
    pub fn physical_line_budget(&self) -> Budget {
        let (mp, bud) = self.memory_props_and_budget();
        crate::gpusel::physical_line_budget_for(
            &mp,
            self.has_budget.then_some(&bud),
            self.heaps[Kind::Vram.index()],
            self.gpu_type,
        )
    }

    /// One `vkGetPhysicalDeviceMemoryProperties2` (with `VK_EXT_memory_budget` chained; its output
    /// is all zeros when the extension is not enabled, and callers then ignore it).
    fn memory_props_and_budget(
        &self,
    ) -> (
        vk::PhysicalDeviceMemoryProperties,
        vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static>,
    ) {
        let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mp = unsafe {
            let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut bud);
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut p2);
            p2.memory_properties
        };
        (mp, bud)
    }

    /// Would one more buffer object of `size` fit the policy for `kind` (accounting for
    /// `pending` bytes already allocated outside `state` and not yet entered into `held`)?
    pub(crate) fn can_grow_pending(&self, kind: Kind, size: u64, pending: u64) -> bool {
        if kind != Kind::Vram { return true; }
        if let Some(l) = self.cfg.vram_limit {
            if self.held[0].load(Relaxed) + pending + size > l { return false; }
        }
        let b = self.heap_budget(kind);
        b.heap_budget.saturating_sub(b.heap_usage) >= size + self.cfg.vram_headroom
    }

    pub(crate) fn can_grow(&self, kind: Kind, size: u64) -> bool {
        self.can_grow_pending(kind, size, 0)
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        unsafe {
            let mut st = lockwait::lock(&self.state).unwrap();
            for (&s, m) in st.maps.iter() { os::map_none(s, m.len); }
            // Queued binds name the windows and chunks: they run (or are dropped) before those go.
            {
                let mut pb = lockwait::lock(&self.order.pending).unwrap();
                pb.pending.clear();
                pb.pending_ranges.clear();
            }
            self.open_all_gates();
            self.drop_unsent(); self.set_reader_timeline(vk::Semaphore::null()); self.set_async_reader_timeline(vk::Semaphore::null()); self.set_compute_reader_timeline(vk::Semaphore::null());
            self.device.device_wait_idle().ok();
            let ids: Vec<u32> = st.chunks.keys().copied().collect();
            for id in ids { self.destroy_chunk(&mut st, id); }
            self.device.device_wait_idle().ok();
            self.reap_all();
            for (_, w) in st.windows.drain() { self.device.destroy_buffer(w.buffer, None); }
            if let Some(dma) = self.migrate_dma.get_mut().unwrap().take() {
                dma.destroy(&self.device);
            }
            self.order.destroy(&self.device);
            drop(st);
            self.device.destroy_device(None);
            bindlog::detach(&self.instance);
            self.instance.destroy_instance(None);
        }
    }
}

/// Number of queues requested on `bind_qf` (`#264`): up to 4 (`sparse`, `present`, async fill
/// `compute_queue`, and dedicated `title_compute_queue`).
#[inline]
pub(crate) fn bind_family_queue_request(available: u32) -> u32 {
    available.clamp(1, 4)
}

/// Selects the queue index and dedication flag for title async compute lists on `bind_qf` (`#264`).
/// Returns `Some((3, true))` when `available >= 4`, `Some((2, false))` when `available == 3`
/// (shared with `compute_queue`), and `None` otherwise or when the family lacks `COMPUTE`.
#[inline]
pub(crate) fn title_compute_queue_slot(available: u32, has_compute: bool) -> Option<(u32, bool)> {
    if !has_compute {
        return None;
    }
    if available >= 4 {
        Some((3, true))
    } else if available == 3 {
        Some((2, false))
    } else {
        None
    }
}

/// Deduplicates the primary graphics family and optional async compute family for `CONCURRENT`
/// buffer creation (`#264`).
#[inline]
pub(crate) fn buffer_sharing_families_for(primary: u32, compute_qf: Option<u32>) -> ([u32; 2], usize) {
    match compute_qf {
        Some(f) if f != primary => ([primary, f], 2),
        _ => ([primary, 0], 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_family_queue_slots_handle_1_to_4_queues_264() {
        assert_eq!(bind_family_queue_request(1), 1);
        assert_eq!(bind_family_queue_request(2), 2);
        assert_eq!(bind_family_queue_request(3), 3);
        assert_eq!(bind_family_queue_request(4), 4);
        assert_eq!(bind_family_queue_request(8), 4);

        assert_eq!(title_compute_queue_slot(4, true), Some((3, true)));
        assert_eq!(title_compute_queue_slot(3, true), Some((2, false)));
        assert_eq!(title_compute_queue_slot(2, true), None);
        assert_eq!(title_compute_queue_slot(4, false), None);

        assert_eq!(buffer_sharing_families_for(0, Some(1)), ([0, 1], 2));
        assert_eq!(buffer_sharing_families_for(0, Some(0)), ([0, 0], 1));
        assert_eq!(buffer_sharing_families_for(0, None), ([0, 0], 1));
    }
}

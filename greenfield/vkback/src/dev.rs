//! Vulkan instance/device with every feature RADV offers (the title's shaders
//! need bindless arrays, BDA, the memory model, typed UAV access).
pub mod robust;
pub mod rtcaps;
pub mod vrs;

use ash::{Device, Entry, Instance, vk};
use umem::derivatives::ComputeDerivatives;

/// Device-level `VK_EXT_host_image_copy` dispatch handle and queried layout/memory caps (#224).
pub struct HostImageCopy {
    pub ext: ash::ext::host_image_copy::Device,
    /// `VkPhysicalDeviceHostImageCopyPropertiesEXT::identicalMemoryTypeRequirements`.
    pub identical_memory_types: bool,
    /// True when either `identical_memory_types` is true or a `DEVICE_LOCAL | HOST_VISIBLE`
    /// ReBAR heap (`>= 1 GiB`) exists so `HOST_TRANSFER_EXT` images do not starve a 256 MiB BAR.
    pub vram_safe: bool,
}

pub struct Dev {
    pub entry: Entry,
    pub instance: Instance,
    pub phys: vk::PhysicalDevice,
    pub dev: Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub present_queue: Option<(vk::Queue, u32)>,
    pub compute_queue: Option<(vk::Queue, u32)>,
    /// Dedicated (or shared fallback) compute queue for title `kind == 2` lists when
    /// `VKB_COMPUTE_QUEUE=1` (`#264`).
    pub title_compute_queue: Option<(vk::Queue, u32)>,
    /// Renderer-thread command pool for real command buffers on [`Self::title_compute_queue`].
    pub title_compute_pool: Option<vk::CommandPool>,
    /// True when [`Self::title_compute_queue`] is a dedicated hardware queue distinct from
    /// [`Self::compute_queue`].
    pub title_compute_dedicated: bool,
    pub transfer_queue: Option<(vk::Queue, u32)>,
    /// Dedicated timeline semaphore + command pool/queue for async transfer/compute handoff (`VKB_ASYNC_QUEUES`).
    pub async_timeline: vk::Semaphore,
    pub async_pool: Option<(vk::CommandPool, vk::Queue, u32)>,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub pool: vk::CommandPool,
    pub name: String,
    /// The device's limits (buffer view ranges and offset alignments: `VulkanBackend::view_range`).
    pub limits: vk::PhysicalDeviceLimits,
    /// VK_KHR_maintenance5 when the device has it enabled: index buffers are bound with their size.
    pub m5: Option<ash::khr::maintenance5::Device>,
    /// VK_EXT_image_view_min_lod's `minLod` is enabled: views carry ResourceMinLODClamp (`view_for`).
    pub min_lod: bool,
    /// The `depthBounds` feature (enabled with every other feature the device offers).
    pub depth_bounds: bool,
    /// VK_EXT_conservative_rasterization is enabled (umem's device; the replay tools' own device has
    /// it off): pipelines with ConservativeRaster get it (`pipestate::host_state`, `pipejob::make_gfx`).
    pub conservative: bool,
    /// VK_EXT_custom_border_color is enabled with customBorderColorWithoutFormat (umem's device): heap
    /// samplers with other border colours get them (`viewdesc::border_color`).
    pub custom_border: bool,
    /// DXR 1.1 acceleration-structure and ray-query capabilities.
    pub ray_query: rtcaps::RayQueryCapabilities,
    /// Tier-1 / Tier-2 Variable Rate Shading (`VK_KHR_fragment_shading_rate`) capabilities.
    pub vrs: vrs::VrsCaps,
    /// `vkCmdSetFragmentShadingRateKHR` dispatch, present exactly when `vrs.any()` (`init_vrs`).
    pub fsr: Option<ash::khr::fragment_shading_rate::Device>,
    /// `VK_EXT_graphics_pipeline_library` enabled with `graphicsPipelineLibraryFastLinking`.
    pub gpl_fast: bool,
    /// `VK_KHR_present_id` + `VK_KHR_present_wait` enabled for scanout pacing.
    pub present_wait: bool,
    /// `VK_EXT_swapchain_colorspace` enabled on the instance: the presenter may ask for and use the
    /// `HDR10_ST2084_EXT` colour space (#217, `hdr::pick_surface_format`).
    pub swapchain_colorspace: bool,
    /// `VK_EXT_hdr_metadata` dispatch when enabled: the presenter sets the HDR10 mastering metadata
    /// on an HDR10 swapchain (#217, `hdr::metadata`).
    pub hdr_metadata: Option<ash::ext::hdr_metadata::Device>,
    /// `VK_EXT_debug_utils` device handle when `VKB_DEBUG_LABELS=1` and supported (#226).
    pub debug_utils: Option<ash::ext::debug_utils::Device>,
    /// `VK_EXT_host_image_copy` handle and layout/memory safety capabilities (#224).
    pub host_image_copy: Option<HostImageCopy>,
    /// `VK_EXT_memory_priority` enabled with `memoryPriority` feature active (#453).
    pub memory_priority: bool,
    /// `VK_EXT_device_generated_commands` dispatch table and caps (#468).
    pub dgc: Option<std::sync::Arc<crate::dgc::DgcDevice>>,
    /// PCI vendor ID of the physical device (e.g. `0x1002` for AMD).
    pub vendor_id: u32,
    /// What of `VK_KHR_compute_shader_derivatives` the device was made with (#266).
    pub compute_derivatives: ComputeDerivatives,
    /// Per-format Vulkan properties cache to avoid repeated driver ioctls during image creation (#195).
    fmt_props: std::sync::RwLock<std::collections::HashMap<vk::Format, vk::FormatProperties>>,
    /// Per-format cache for `VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT` on `OPTIMAL` images (#224).
    fmt_host_transfer: std::sync::RwLock<std::collections::HashMap<vk::Format, bool>>,
    /// The memory layer that owns the device (keeps it alive).
    pub keep: Option<std::sync::Arc<umem::Memory>>,
}

unsafe fn probe_host_image_copy(
    instance: &Instance,
    phys: vk::PhysicalDevice,
    dev: &Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    enabled: bool,
) -> Option<HostImageCopy> {
    if !enabled {
        return None;
    }
    let mut hic_props = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hic_props);
    unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
    let count = hic_props.copy_dst_layout_count;
    if count == 0 {
        return None;
    }
    let identical_memory_types = hic_props.identical_memory_type_requirements == vk::TRUE;
    let mut dst_layouts = vec![vk::ImageLayout::UNDEFINED; count as usize];
    let mut hic_props2 = vk::PhysicalDeviceHostImageCopyPropertiesEXT {
        copy_dst_layout_count: count,
        p_copy_dst_layouts: dst_layouts.as_mut_ptr(),
        ..Default::default()
    };
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hic_props2);
    unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
    let len = (hic_props2.copy_dst_layout_count as usize).min(dst_layouts.len());
    if !dst_layouts[..len].contains(&vk::ImageLayout::GENERAL) {
        return None;
    }
    let rebar_vram = (0..mem.memory_type_count as usize).any(|i| {
        let mt = mem.memory_types[i];
        let heap = mem.memory_heaps.get(mt.heap_index as usize);
        mt.property_flags.contains(
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) && heap.is_some_and(|h| {
            h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && h.size >= (1 << 30)
        })
    });
    Some(HostImageCopy {
        ext: ash::ext::host_image_copy::Device::new(instance, dev),
        identical_memory_types,
        vram_safe: identical_memory_types || rebar_vram,
    })
}

impl Drop for Dev {
    fn drop(&mut self) {
        unsafe {
            if let Some(cpool) = self.title_compute_pool.take() {
                self.dev.destroy_command_pool(cpool, None);
            }
            if let Some((apool, _, _)) = self.async_pool.take() {
                self.dev.destroy_command_pool(apool, None);
            }
            if self.async_timeline != vk::Semaphore::null() {
                self.dev.destroy_semaphore(self.async_timeline, None);
            }
        }
    }
}

pub struct Buf {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: u64,
    pub addr: u64,
}

/// Whether the physical device offers the extension `name`.
fn has_ext(instance: &Instance, phys: vk::PhysicalDevice, name: &std::ffi::CStr) -> bool {
    unsafe { instance.enumerate_device_extension_properties(phys) }.is_ok_and(|v| v.iter().any(|e| e.extension_name_as_c_str() == Ok(name)))
}

/// Probes `VK_KHR_fragment_shading_rate` and, when the device was created with it (`enabled`),
/// publishes the result for the pipelines (`pipejob::VRS_DYNAMIC`: every graphics pipeline made
/// from now on has the fragment shading rate as dynamic state). A device without the extension
/// (or created without it) gets `VrsCaps::default()` and no dispatch table: every draw runs at full
/// rate and no VRS command is ever recorded (#214).
///
/// # Safety
/// `instance`, `phys` and `dev` must be valid and belong together.
unsafe fn init_vrs(instance: &Instance, phys: vk::PhysicalDevice, dev: &Device, enabled: bool) -> (vrs::VrsCaps, Option<ash::khr::fragment_shading_rate::Device>) {
    // SAFETY: valid handles (the caller's contract).
    let caps = if enabled { unsafe { vrs::VrsCaps::probe(instance, phys, |ext| has_ext(instance, phys, ext)) } } else { vrs::VrsCaps::default() };
    crate::pipejob::VRS_DYNAMIC.store(caps.any(), std::sync::atomic::Ordering::Relaxed);
    let fsr = caps.any().then(|| ash::khr::fragment_shading_rate::Device::new(instance, dev));
    (caps, fsr)
}

impl Dev {
    pub fn new() -> Result<Dev, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            // INVARIANT (#508): Always load Vulkan via `umem::load_entry()` so broken Windows
            // implicit layers (`VK_LAYER_AMD_switchable_graphics`) are disabled before `vkCreateInstance`.
            let entry = umem::load_entry().map_err(|e| e.to_string())?;
            let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
            let want_debug_labels = crate::envc!("VKB_DEBUG_LABELS").is_ok_and(|v| v == "1");
            let has_debug_utils = want_debug_labels
                && entry
                    .enumerate_instance_extension_properties(None)
                    .is_ok_and(|v| v.iter().any(|x| x.extension_name_as_c_str() == Ok(ash::ext::debug_utils::NAME)));
            let mut iexts = Vec::new();
            if has_debug_utils {
                iexts.push(ash::ext::debug_utils::NAME.as_ptr());
            }
            let instance = entry
                .create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&iexts), None)
                .map_err(e)?;
            // The device: `BOXON_GPU` names one (PCI address, UUID, a piece of the name), else the first
            // discrete GPU able to render, else an able integrated one (umem gpusel.rs, docs/gpu-selection.md).
            let pdevs = instance.enumerate_physical_devices().map_err(e)?;
            let needs = umem::gpusel::Needs::RENDERER;
            let gpus: Vec<umem::gpusel::GpuInfo> = pdevs.iter().map(|&p| umem::gpusel::describe(&instance, p)).collect();
            for g in &gpus {
                eprintln!("vkback: gpu: {}", g.line(needs));
            }
            let sel = umem::gpusel::Selector::parse_setting(umem::gpusel::env_selector().as_deref())?;
            let choice = umem::gpusel::choose(&gpus, sel.as_ref(), needs)?;
            eprintln!("vkback: gpu: using {}", choice.explain(&gpus, sel.as_ref(), needs));
            let phys = pdevs[choice.index];
            let props = instance.get_physical_device_properties(phys);
            let vendor_id = props.vendor_id;
            crate::pipejob::init_vendor_id(vendor_id);
            crate::pipejob::init_subgroup_limits(umem::gpusel::SubgroupLimits::query(&instance, phys));
            let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let family = instance
                .get_physical_device_queue_family_properties(phys)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER))
                .ok_or("no queue family")? as u32;
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut dbf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
            let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut m5f = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
            // Pipeline statistics and the compiled code of a pipeline (the offline cost tool, vk-xlcost):
            // RADV only keeps them for pipelines made with the capture flags, so the other tools pay nothing.
            let mut pexf = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
            let has_pex = has_ext(&instance, phys, ash::khr::pipeline_executable_properties::NAME);
            let has_m5 = has_ext(&instance, phys, ash::khr::maintenance5::NAME);
            let want_rt = crate::config_overlay::rt_enabled()
                && has_ext(&instance, phys, ash::khr::deferred_host_operations::NAME)
                && has_ext(&instance, phys, ash::khr::acceleration_structure::NAME)
                && has_ext(&instance, phys, ash::khr::ray_query::NAME);
            let mut accel_f = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut rq_f = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let has_hic = has_ext(&instance, phys, ash::ext::host_image_copy::NAME);
            let mut hic_f = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
            // Variable rate shading (#214): every feature the device offers, as the umem device.
            let has_fsr = has_ext(&instance, phys, ash::khr::fragment_shading_rate::NAME);
            let mut fsr_f = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
            // Per-pipeline buffer robustness (#263, `dev/robust.rs`): enabled when offered, used only on request.
            let has_prob = has_ext(&instance, phys, ash::ext::pipeline_robustness::NAME);
            let mut prob_f = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
            // Kernel/TTM VRAM residency priority hints (#453).
            let has_mprio = has_ext(&instance, phys, ash::ext::memory_priority::NAME);
            let mut mprio_f = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
            // Device-generated commands (#468): enable when offered with maintenance5 so unit/GPU
            // tests and live runs share the same device capabilities.
            let want_dgc = has_m5
                && has_ext(&instance, phys, umem::DGC_EXT_NAME)
                && umem::probe_dgc_feature(&instance, phys);
            let mut dgc_f = umem::RawDgcFeatures::empty();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13).push_next(&mut dbf).push_next(&mut rob2).push_next(&mut mesh);
            if has_m5 {
                f2 = f2.push_next(&mut m5f);
            }
            if has_pex {
                f2 = f2.push_next(&mut pexf);
            }
            if want_rt {
                f2 = f2.push_next(&mut accel_f).push_next(&mut rq_f);
            }
            if has_hic {
                f2 = f2.push_next(&mut hic_f);
            }
            if has_fsr {
                f2 = f2.push_next(&mut fsr_f);
            }
            if has_prob {
                f2 = f2.push_next(&mut prob_f);
            }
            if has_mprio {
                f2 = f2.push_next(&mut mprio_f);
            }
            // INVARIANT (#266): as umem's device (`Memory::new`): the tools build pipelines from the same
            // translations, which use SPV_KHR_compute_shader_derivatives.
            let compute_derivatives = ComputeDerivatives::query(&instance, phys);
            let mut derivs = compute_derivatives.features();
            if compute_derivatives.enabled() {
                f2 = f2.push_next(&mut derivs);
            }
            if want_dgc {
                dgc_f.p_next = f2.p_next;
                f2.p_next = (&mut dgc_f as *mut umem::RawDgcFeatures).cast();
            }
            instance.get_physical_device_features2(phys, &mut f2);
            // Kept on: robustBufferAccess2 requires it (as umem's full_features device, which notes why).
            let prio = [1.0f32];
            let q = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
            let mut exts = vec![ash::ext::descriptor_buffer::NAME.as_ptr(), ash::ext::robustness2::NAME.as_ptr(), ash::ext::mesh_shader::NAME.as_ptr()];
            if has_m5 {
                exts.push(ash::khr::maintenance5::NAME.as_ptr());
            }
            if has_pex {
                exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr());
            }
            if want_rt {
                exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
                exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
                exts.push(ash::khr::ray_query::NAME.as_ptr());
            }
            if has_hic {
                exts.push(ash::ext::host_image_copy::NAME.as_ptr());
            }
            if has_fsr {
                exts.push(ash::khr::fragment_shading_rate::NAME.as_ptr());
            }
            if has_prob {
                exts.push(ash::ext::pipeline_robustness::NAME.as_ptr());
            }
            if has_mprio {
                exts.push(ash::ext::memory_priority::NAME.as_ptr());
            }
            if compute_derivatives.enabled() {
                exts.push(umem::derivatives::NAME.as_ptr());
            }
            if want_dgc {
                exts.push(umem::DGC_EXT_NAME.as_ptr());
            }
            let ci = vk::DeviceCreateInfo::default().queue_create_infos(&q).enabled_extension_names(&exts).push_next(&mut f2);
            let dev = instance.create_device(phys, &ci, None).map_err(e)?;
            let queue = dev.get_device_queue(family, 0);
            let pool = dev
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(e)?;
            let mem = instance.get_physical_device_memory_properties(phys);
            let limits = props.limits;
            crate::arena::init_device_limits(device_local_vram_bytes(&mem), limits.max_memory_allocation_count);
            let m5 = has_m5.then(|| ash::khr::maintenance5::Device::new(&instance, &dev));
            let depth_bounds = instance.get_physical_device_features(phys).depth_bounds == vk::TRUE;
            let mut ray_query = rtcaps::RayQueryCapabilities::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            if !want_rt || !crate::config_overlay::rt_enabled() {
                ray_query = rtcaps::RayQueryCapabilities::default();
            }
            let (vrs, fsr) = init_vrs(&instance, phys, &dev, true);
            robust::init(has_prob && prob_f.pipeline_robustness == vk::TRUE);
            let debug_utils = has_debug_utils.then(|| ash::ext::debug_utils::Device::new(&instance, &dev));
            let host_image_copy = probe_host_image_copy(
                &instance,
                phys,
                &dev,
                &mem,
                has_hic && hic_f.host_image_copy == vk::TRUE,
            );
            let memory_priority = has_mprio && mprio_f.memory_priority == vk::TRUE;
            let dgc = if want_dgc && dgc_f.device_generated_commands == vk::TRUE {
                let caps = umem::query_dgc_caps(&instance, phys, dgc_f.dynamic_generated_pipeline_layout == vk::TRUE);
                crate::dgc::DgcDevice::load(&instance, &dev, caps)
            } else {
                None
            };
            let (async_timeline, async_pool) = init_async_queue(&dev, None);
            Ok(Dev { entry, instance, phys, dev, queue, family, present_queue: None, compute_queue: None, title_compute_queue: None, title_compute_pool: None, title_compute_dedicated: false, transfer_queue: None, async_timeline, async_pool, mem, pool, name, limits, m5, min_lod: false, depth_bounds, conservative: false, custom_border: false, ray_query, vrs, fsr, gpl_fast: false, present_wait: false, swapchain_colorspace: false, hdr_metadata: None, debug_utils, host_image_copy, memory_priority, dgc, vendor_id, compute_derivatives, fmt_props: Default::default(), fmt_host_transfer: Default::default(), keep: None })
        }
    }

    /// Shares umem's instance and device (created with `full_features`).
    pub fn from_umem(m: std::sync::Arc<umem::Memory>) -> Result<Dev, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            // INVARIANT (#508): Always load Vulkan via `umem::load_entry()` so broken Windows
            // implicit layers (`VK_LAYER_AMD_switchable_graphics`) are disabled before `vkCreateInstance`.
            let entry = umem::load_entry().map_err(|e| e.to_string())?;
            let instance = m.instance().clone();
            let dev = m.device().clone();
            let phys = m.physical_device();
            let family = m.queue_family();
            let props = instance.get_physical_device_properties(phys);
            let vendor_id = props.vendor_id;
            crate::pipejob::init_vendor_id(vendor_id);
            crate::pipejob::init_subgroup_limits(umem::gpusel::SubgroupLimits::query(&instance, phys));
            let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let queue = dev.get_device_queue(family, 0);
            let pool = dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(e)?;
            let mem = instance.get_physical_device_memory_properties(phys);
            let limits = props.limits;
            // INVARIANT (#503): Size arena blocks, staging rings, and pools from usable
            // device-local budget (`physical_line_budget().heap_budget`, falling back to raw
            // `heap_size` when `VK_EXT_memory_budget` reports 0) so 8 GiB cards with ~5.8-6.2 GiB
            // OS-usable VRAM engage low-VRAM block/ring caps while 16 GiB cards stay unchanged.
            let phys_bud = m.physical_line_budget().heap_budget;
            let effective_vram = if phys_bud > 0 {
                phys_bud
            } else {
                device_local_vram_bytes(&mem)
            };
            crate::arena::init_device_limits(effective_vram, limits.max_memory_allocation_count);
            let m5 = m.has_maintenance5().then(|| ash::khr::maintenance5::Device::new(&instance, &dev));
            let min_lod = m.has_min_lod();
            let conservative = m.has_conservative();
            let custom_border = m.has_custom_border_color();
            crate::pipejob::DEPTH_CLIP_EXT.store(m.has_depth_clip_enable(), std::sync::atomic::Ordering::Relaxed);
            let depth_bounds = instance.get_physical_device_features(phys).depth_bounds == vk::TRUE;
            let present_queue = m.present_queue();
            let compute_queue = m.compute_queue();
            let (title_compute_queue, title_compute_pool, title_compute_dedicated) = init_title_compute_queue(
                &dev,
                m.title_compute_queue(),
                m.title_compute_queue_dedicated(),
            );
            let transfer_queue = m.transfer_queue();
            let mut ray_query = rtcaps::RayQueryCapabilities::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            if !m.has_ray_query() || !crate::config_overlay::rt_enabled() {
                ray_query = rtcaps::RayQueryCapabilities::default();
            }
            let (vrs, fsr) = init_vrs(&instance, phys, &dev, m.has_fragment_shading_rate());
            robust::init(m.has_pipeline_robustness());
            let gpl_fast = m.has_gpl_fast();
            let present_wait = m.has_present_wait();
            let swapchain_colorspace = m.has_swapchain_colorspace();
            let hdr_metadata = m
                .has_hdr_metadata()
                .then(|| ash::ext::hdr_metadata::Device::new(&instance, &dev));
            let debug_utils = (crate::envc!("VKB_DEBUG_LABELS").is_ok_and(|v| v == "1") && m.has_debug_utils())
                .then(|| ash::ext::debug_utils::Device::new(&instance, &dev));
            let host_image_copy = probe_host_image_copy(&instance, phys, &dev, &mem, m.has_host_image_copy());
            let memory_priority = m.has_memory_priority();
            let dgc = crate::dgc::DgcDevice::load(&instance, &dev, m.dgc_caps());
            let (async_timeline, async_pool) = init_async_queue(&dev, compute_queue);
            let compute_derivatives = m.compute_derivatives();
            Ok(Dev { entry, instance, phys, dev, queue, family, present_queue, compute_queue, title_compute_queue, title_compute_pool, title_compute_dedicated, transfer_queue, async_timeline, async_pool, mem, pool, name, limits, m5, min_lod, depth_bounds, conservative, custom_border, ray_query, vrs, fsr, gpl_fast, present_wait, swapchain_colorspace, hdr_metadata, debug_utils, host_image_copy, memory_priority, dgc, vendor_id, compute_derivatives, fmt_props: Default::default(), fmt_host_transfer: Default::default(), keep: Some(m) })
        }
    }

    /// Returns `true` when optional `VK_EXT_debug_utils` command-buffer region labels are enabled (#226).
    #[inline]
    pub fn has_debug_labels(&self) -> bool {
        self.debug_utils.is_some()
    }

    /// Opens a `VK_EXT_debug_utils` region label on `cb` when [`Self::has_debug_labels`] is true.
    ///
    /// # Safety
    /// `cb` must be a valid recording primary command buffer belonging to `self.dev`.
    #[inline]
    pub unsafe fn begin_label(&self, cb: vk::CommandBuffer, name: &std::ffi::CStr, color: [f32; 4]) {
        if let Some(du) = &self.debug_utils {
            let info = vk::DebugUtilsLabelEXT::default().label_name(name).color(color);
            unsafe { du.cmd_begin_debug_utils_label(cb, &info) };
        }
    }

    /// Closes the current `VK_EXT_debug_utils` region label on `cb` when [`Self::has_debug_labels`] is true.
    ///
    /// # Safety
    /// `cb` must be a valid recording primary command buffer belonging to `self.dev` with a matching
    /// open debug label.
    #[inline]
    pub unsafe fn end_label(&self, cb: vk::CommandBuffer) {
        if let Some(du) = &self.debug_utils {
            unsafe { du.cmd_end_debug_utils_label(cb) };
        }
    }

    /// Assigns a `VK_EXT_debug_utils` object label to `handle` when [`Self::has_debug_labels`]
    /// is true (`#484`). No-op when debug labels are disabled, `handle == 0`, or `name` is empty.
    ///
    /// // INVARIANT (#484): Never allocates or invokes Vulkan unless `VKB_DEBUG_LABELS=1` enabled
    /// // `self.debug_utils`.
    #[inline]
    pub fn set_object_name(&self, handle: u64, ty: vk::ObjectType, name: &str) {
        let Some(du) = &self.debug_utils else { return };
        if handle == 0 || name.is_empty() {
            return;
        }
        let cstr = match std::ffi::CString::new(name) {
            Ok(c) => c,
            Err(_) => {
                let sanitized: Vec<u8> = name.bytes().map(|b| if b == 0 { b'_' } else { b }).collect();
                match std::ffi::CString::new(sanitized) {
                    Ok(c) => c,
                    Err(_) => return,
                }
            }
        };
        let mut info = vk::DebugUtilsObjectNameInfoEXT::default().object_name(&cstr);
        info.object_type = ty;
        info.object_handle = handle;
        // SAFETY: `handle` is a live Vulkan object of type `ty` owned by `self.dev`, and `cstr`
        // outlives the synchronous `vkSetDebugUtilsObjectNameEXT` call.
        unsafe {
            let _ = du.set_debug_utils_object_name(&info);
        }
    }

    pub fn find_mem(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want))
    }

    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags, bda: bool) -> Result<vk::DeviceMemory, String> {
        let ty = self.find_mem(req.memory_type_bits, want).ok_or("no memory type")?;
        // INVARIANT (#453): Tag dedicated device-local buffers/images (descriptors, RTAS, targets)
        // at priority 0.9 when VK_EXT_memory_priority is active so kernel/TTM keeps them resident
        // ahead of cold streamed texture blocks (0.3).
        let is_pure_vram = want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            && !want.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        self.alloc_mem_type(req, ty, bda, is_pure_vram.then_some(0.9))
    }

    /// Allocates `req.size` bytes on explicit memory type `ty`, optionally enabling device address
    /// and `VK_EXT_memory_priority` (`#453`, `#503` Phase 5 own-memory GTT target demotion).
    pub(crate) fn alloc_mem_type(
        &self,
        req: vk::MemoryRequirements,
        ty: u32,
        bda: bool,
        priority: Option<f32>,
    ) -> Result<vk::DeviceMemory, String> {
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(priority.unwrap_or(0.5));
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        if bda {
            ai = ai.push_next(&mut fl);
        }
        if self.memory_priority && priority.is_some() {
            ai = ai.push_next(&mut prio);
        }
        unsafe { self.dev.allocate_memory(&ai, None).map_err(|e| format!("allocate_memory {} B: {e}", req.size)) }
    }

    /// A buffer; `host` = mapped and host visible (staging/readback), else device local.
    #[track_caller]
    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buf, String> {
        unsafe {
            let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = self.create_shared_buffer(size.max(4), usage, vk::BufferCreateFlags::empty()).map_err(|e| e.to_string())?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let want = if host {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            } else {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            };
            let _tag = { let loc = std::panic::Location::caller(); umem::memreport::enabled().then(|| umem::memreport::tag_default(umem::memreport::at(loc, if host { "vkback buffer host" } else { "vkback buffer device" }))) };
            let mem = self.alloc(req, want, true)?;
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(|e| e.to_string())?;
            let ptr = if host { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string())? as *mut u8 } else { std::ptr::null_mut() };
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Buf { buf, mem, ptr, size, addr })
        }
    }

    /// A mapped readback buffer in host-cached memory where the device has it (CPU reads at memory
    /// speed; the plain `buffer(.., true)` takes the first host-visible type, write-combined on RADV,
    /// whose reads are uncached), else as `buffer(.., true)`.
    #[track_caller]
    pub fn buffer_readback(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<Buf, String> {
        unsafe {
            let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = self.create_shared_buffer(size.max(4), usage, vk::BufferCreateFlags::empty()).map_err(|e| e.to_string())?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let cached = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED;
            let want = if self.find_mem(req.memory_type_bits, cached).is_some() { cached } else { vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT };
            let _tag = { let loc = std::panic::Location::caller(); umem::memreport::enabled().then(|| umem::memreport::tag_default(umem::memreport::at(loc, "vkback buffer readback"))) };
            let mem = match self.alloc(req, want, true) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(buf, None);
                    return Err(e);
                }
            };
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(|e| e.to_string())?;
            let ptr = self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string())? as *mut u8;
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Buf { buf, mem, ptr, size, addr })
        }
    }

    /// A mapped buffer in VRAM through the BAR (device local + host visible): GPU reads stay off PCIe.
    #[track_caller]
    pub fn buffer_bar(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<Buf, String> {
        unsafe {
            let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = self.create_shared_buffer(size.max(4), usage, vk::BufferCreateFlags::empty()).map_err(|e| e.to_string())?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let _tag = { let loc = std::panic::Location::caller(); umem::memreport::enabled().then(|| umem::memreport::tag_default(umem::memreport::at(loc, "vkback buffer bar"))) };
            let mem = self.alloc(req, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, true)?;
            self.dev.bind_buffer_memory(buf, mem, 0).map_err(|e| e.to_string())?;
            let ptr = self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(|e| e.to_string())? as *mut u8;
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Buf { buf, mem, ptr, size, addr })
        }
    }

    pub fn free_buf(&self, b: Buf) {
        unsafe {
            self.dev.destroy_buffer(b.buf, None);
            self.dev.free_memory(b.mem, None);
        }
    }

    /// Records with `f`, submits and waits.
    pub fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        unsafe {
            let cb = self
                .dev
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1))
                .map_err(|e| e.to_string())?[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            f(cb);
            self.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let cbs = [cb];
            self.submit(&cbs, None, vk::Fence::null()).map_err(|e| e.to_string())?;
            let _q = queue_lock();
            self.dev.queue_wait_idle(self.queue).map_err(|e| e.to_string())?;
            self.dev.free_command_buffers(self.pool, &cbs);
        }
        Ok(())
    }
}

impl Dev {
    /// Submits `cbs` to the device queue (`submit_on`).
    pub fn submit(&self, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
        submit_on(&self.dev, self.queue, self.keep.as_deref(), cbs, signal, fence)
    }
}

/// Every submission to the device queue goes here. With umem owning the device, it waits for the
/// sparse binds queued before it and publishes the timeline value it signals, so umem's unbinds wait for
/// it (`umem::Memory::queue_submit`, the port of vkd3d-proton's sparse flush on the queue timeline,
/// command.c:26335-26385; boxon-gpu-vk tiles.rs keeps UpdateTileMappings on the queue for the same reason).
pub fn submit_on(dev: &Device, queue: vk::Queue, mem: Option<&umem::Memory>, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
    submit_on_wait(dev, queue, mem, cbs, None, signal, fence)
}

/// Like [`submit_on`], with an optional timeline semaphore wait ordered ahead of `cbs` on `queue`.
pub fn submit_on_wait(
    dev: &Device,
    queue: vk::Queue,
    mem: Option<&umem::Memory>,
    cbs: &[vk::CommandBuffer],
    wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
    signal: Option<(vk::Semaphore, u64)>,
    fence: vk::Fence,
) -> ash::prelude::VkResult<()> {
    if let Some(w) = wait {
        submit_on_waits(dev, queue, mem, cbs, &[w], signal, fence)
    } else {
        submit_on_waits(dev, queue, mem, cbs, &[], signal, fence)
    }
}

/// Like [`submit_on`], with zero or more timeline semaphore waits ordered ahead of `cbs` on `queue`
/// (used for `async_timeline` fill handoff and `#264` `compute_timeline` cross-queue waits).
pub fn submit_on_waits(
    dev: &Device,
    queue: vk::Queue,
    mem: Option<&umem::Memory>,
    cbs: &[vk::CommandBuffer],
    waits: &[(vk::Semaphore, u64, vk::PipelineStageFlags)],
    signal: Option<(vk::Semaphore, u64)>,
    fence: vk::Fence,
) -> ash::prelude::VkResult<()> {
    let _q = queue_lock();
    if !waits.is_empty() {
        let mut w_sems = Vec::with_capacity(waits.len());
        let mut w_vals = Vec::with_capacity(waits.len());
        let mut w_stages = Vec::with_capacity(waits.len());
        for &(ws, wv, wst) in waits {
            w_sems.push(ws);
            w_vals.push(wv);
            w_stages.push(wst);
        }
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&w_vals);
        let si = vk::SubmitInfo::default()
            .wait_semaphores(&w_sems)
            .wait_dst_stage_mask(&w_stages)
            .push_next(&mut tsi);
        unsafe { dev.queue_submit(queue, &[si], vk::Fence::null()) }?;
    }
    match mem {
        Some(m) => m.queue_submit(queue, cbs, signal, fence),
        None => {
            let (ss, sv) = match signal { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sv);
            unsafe { dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(cbs).signal_semaphores(&ss).push_next(&mut tsi)], fence) }
        }
    }
}

/// The device queue is shared by vkback's renderer, its submission thread and umem's copies
/// (vkback-unix `gpu_run`, title threads): Vulkan wants submissions to one queue serialised.
static QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Held while submitting to (or presenting on, or waiting idle for) the device queue.
pub fn queue_lock() -> std::sync::MutexGuard<'static, ()> {
    umem::lockwait::lock(&QUEUE).unwrap_or_else(|p| p.into_inner())
}

impl Dev {
    /// Creates a `VkBuffer` shared `CONCURRENT` across the graphics and async compute families
    /// whenever a distinct compute family exists (`#264`).
    ///
    /// # Safety
    /// Caller must ensure `self.dev` is valid and `size > 0`.
    pub unsafe fn create_shared_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::BufferCreateFlags,
    ) -> ash::prelude::VkResult<vk::Buffer> {
        // INVARIANT (#264): Buffers carry no DCC and are shared `CONCURRENT` across graphics +
        // compute families so title async compute lists access descriptor/staging/indirect/BDA
        // buffers without queue-family ownership transfers.
        let (fams, fam_len) = self.async_families_buf();
        let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage).flags(flags);
        if fam_len > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&fams[..fam_len]);
        }
        unsafe { self.dev.create_buffer(&ci, None) }
    }

    /// True when the dedicated async compute queue + timeline handoff pool is active.
    pub fn async_active(&self) -> bool {
        self.async_pool.is_some()
    }

    /// True when title `kind == 2` async compute queue routing is enabled (`VKB_COMPUTE_QUEUE=1`)
    /// and a compute queue + command pool were acquired (`#264`).
    pub fn title_compute_active(&self) -> bool {
        self.title_compute_queue.is_some() && self.title_compute_pool.is_some()
    }

    /// Returns `(pool, queue_family_index)` for title `kind == 2` compute recording when active (`#264`).
    pub fn title_compute_tape_target(&self) -> Option<(vk::CommandPool, u32)> {
        match (self.title_compute_pool, self.title_compute_queue) {
            (Some(pool), Some((_, fam))) => Some((pool, fam)),
            _ => None,
        }
    }

    /// Distinct queue family indices allowed to access streamed images when async queues are active.
    pub fn async_families(&self) -> Vec<u32> {
        let comp_qf = self
            .title_compute_queue
            .map(|(_, f)| f)
            .or_else(|| self.async_pool.map(|(_, _, f)| f));
        dedup_queue_families(self.family, comp_qf)
    }

    /// Stack-allocated distinct queue families for image/buffer creation (`imgmake`, `twin`, buffers)
    /// without per-resource heap allocation.
    #[inline]
    pub fn async_families_buf(&self) -> ([u32; 2], usize) {
        let comp_qf = self
            .title_compute_queue
            .map(|(_, f)| f)
            .or_else(|| self.async_pool.map(|(_, _, f)| f));
        match comp_qf {
            Some(f) if f != self.family => ([self.family, f], 2),
            _ => ([self.family, 0], 1),
        }
    }

    /// Cached physical device format properties (#195).
    #[inline]
    pub fn format_props(&self, fmt: vk::Format) -> vk::FormatProperties {
        if let Some(&p) = self.fmt_props.read().unwrap_or_else(|e| e.into_inner()).get(&fmt) {
            return p;
        }
        let p = unsafe { self.instance.get_physical_device_format_properties(self.phys, fmt) };
        self.fmt_props.write().unwrap_or_else(|e| e.into_inner()).insert(fmt, p);
        p
    }

    /// Returns `true` when `fmt` supports `VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT`
    /// on `OPTIMAL`-tiling images and the device has `VK_EXT_host_image_copy` active (#224).
    #[inline]
    pub fn format_host_image_transfer(&self, fmt: vk::Format) -> bool {
        if self.host_image_copy.as_ref().is_none_or(|h| !h.vram_safe) {
            return false;
        }
        if let Some(&ok) = self.fmt_host_transfer.read().unwrap_or_else(|e| e.into_inner()).get(&fmt) {
            return ok;
        }
        let mut fp3 = vk::FormatProperties3::default();
        let mut fp2 = vk::FormatProperties2::default().push_next(&mut fp3);
        unsafe { self.instance.get_physical_device_format_properties2(self.phys, fmt, &mut fp2) };
        let ok = fp3.optimal_tiling_features.contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT);
        self.fmt_host_transfer.write().unwrap_or_else(|e| e.into_inner()).insert(fmt, ok);
        ok
    }

    /// Submits `cbs` onto the dedicated async compute queue (under its own queue mutex,
    /// without blocking `dev::QUEUE`) with timeline wait/signal handoff.
    pub fn submit_async_timeline(
        &self,
        cbs: &[vk::CommandBuffer],
        wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
        signal_val: u64,
    ) -> ash::prelude::VkResult<()> {
        let Some((_, queue, _)) = self.async_pool else {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        submit_async_timeline_on(
            &self.dev,
            queue,
            self.async_timeline,
            self.keep.as_deref(),
            cbs,
            wait,
            signal_val,
        )
    }
}

/// Submits `cbs` onto the dedicated async compute `queue` with `umem` sparse-bind and
/// optional timeline wait ordering, signalling `(async_timeline, signal_val)`.
pub(crate) fn submit_async_timeline_on(
    dev: &Device,
    queue: vk::Queue,
    async_timeline: vk::Semaphore,
    keep: Option<&umem::Memory>,
    cbs: &[vk::CommandBuffer],
    wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
    signal_val: u64,
) -> ash::prelude::VkResult<()> {
    let bind_w = keep.and_then(|m| m.bind_wait());
    let _aq = umem::lockwait::lock(&ASYNC_QUEUE).unwrap_or_else(|p| p.into_inner());
    let (mut ws, mut wv, mut wst) = (Vec::new(), Vec::new(), Vec::new());
    if let Some((s, v, st)) = wait {
        ws.push(s);
        wv.push(v);
        wst.push(st);
    }
    if let Some((bs, bv)) = bind_w {
        ws.push(bs);
        wv.push(bv);
        wst.push(vk::PipelineStageFlags::ALL_COMMANDS);
    }
    let ss = [async_timeline];
    let sv = [signal_val];
    let mut tsi = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&wv)
        .signal_semaphore_values(&sv);
    let si = vk::SubmitInfo::default()
        .wait_semaphores(&ws)
        .wait_dst_stage_mask(&wst)
        .command_buffers(cbs)
        .signal_semaphores(&ss)
        .push_next(&mut tsi);
    unsafe { dev.queue_submit(queue, &[si], vk::Fence::null()) }?;
    if let Some(m) = keep {
        m.async_reader_submitted(signal_val);
    }
    Ok(())
}

/// Dedicated mutex for `Dev::title_compute_queue` when it holds its own `(bind_qf, 3)` slot (`#264`).
/// When sharing `(bind_qf, 2)` with `fill.rs` (`title_compute_dedicated == false`), submissions lock
/// `ASYNC_QUEUE` instead so two threads never submit to the same `VkQueue` concurrently.
static TITLE_COMPUTE_QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Submits title `kind == 2` compute command buffers onto `Dev::title_compute_queue` with `umem`
/// sparse-bind ordering and an optional graphics-timeline wait, signaling `(compute_timeline,
/// signal_val)` and publishing `compute_reader_submitted(signal_val)` to `umem::Order` (`#264`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit_title_compute_on_wait(
    dev: &Device,
    queue: vk::Queue,
    dedicated: bool,
    compute_timeline: vk::Semaphore,
    keep: Option<&umem::Memory>,
    cbs: &[vk::CommandBuffer],
    wait: Option<(vk::Semaphore, u64, vk::PipelineStageFlags)>,
    signal_val: u64,
) -> ash::prelude::VkResult<()> {
    let bind_w = keep.and_then(|m| m.bind_wait());
    let _guard = if dedicated {
        umem::lockwait::lock(&TITLE_COMPUTE_QUEUE).unwrap_or_else(|p| p.into_inner())
    } else {
        umem::lockwait::lock(&ASYNC_QUEUE).unwrap_or_else(|p| p.into_inner())
    };
    let (mut ws, mut wv, mut wst) = (Vec::new(), Vec::new(), Vec::new());
    if let Some((s, v, st)) = wait {
        ws.push(s);
        wv.push(v);
        wst.push(st);
    }
    if let Some((bs, bv)) = bind_w {
        ws.push(bs);
        wv.push(bv);
        wst.push(vk::PipelineStageFlags::ALL_COMMANDS);
    }
    let ss = [compute_timeline];
    let sv = [signal_val];
    let mut tsi = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&wv)
        .signal_semaphore_values(&sv);
    let si = vk::SubmitInfo::default()
        .wait_semaphores(&ws)
        .wait_dst_stage_mask(&wst)
        .command_buffers(cbs)
        .signal_semaphores(&ss)
        .push_next(&mut tsi);
    unsafe { dev.queue_submit(queue, &[si], vk::Fence::null()) }?;
    if let Some(m) = keep {
        m.compute_reader_submitted(signal_val);
    }
    Ok(())
}

fn init_async_queue(
    dev: &Device,
    compute_queue: Option<(vk::Queue, u32)>,
) -> (vk::Semaphore, Option<(vk::CommandPool, vk::Queue, u32)>) {
    let mut st = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let async_timeline = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut st), None) }
        .unwrap_or(vk::Semaphore::null());
    // Async compute queue offload (`VKB_ASYNC_QUEUES=0` opts out): ordered behind prior
    // main-queue submissions via `queue_call`, with `umem` sparse-bind/async-reader waits and
    // dual-timeline `fill_ring` retirement (issue #102).
    let enabled = !crate::envc!("VKB_ASYNC_QUEUES").is_ok_and(|v| v == "0");
    // Require a compute-capable queue because `record_fill_phases` runs compute detile dispatches
    // before buffer-to-image copies; transfer-only queues cannot dispatch compute shaders.
    let pool = if enabled && async_timeline != vk::Semaphore::null() {
        compute_queue.and_then(|(q, f)| {
            unsafe {
                dev.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(f)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            }
            .ok()
            .map(|p| (p, q, f))
        })
    } else {
        None
    };
    (async_timeline, pool)
}

/// Kill switch for title `kind == 2` async compute queue routing (`#264`).
/// Defaults to `false` (`VKB_COMPUTE_QUEUE=0`) during bring-up until Phase 4 live A/B verifies
/// zero faults and measurable overlap gains.
pub fn compute_queue_enabled() -> bool {
    crate::envc!("VKB_COMPUTE_QUEUE").is_ok_and(|v| v == "1")
}

fn init_title_compute_queue(
    dev: &Device,
    queue: Option<(vk::Queue, u32)>,
    dedicated: bool,
) -> (Option<(vk::Queue, u32)>, Option<vk::CommandPool>, bool) {
    if !compute_queue_enabled() {
        return (None, None, false);
    }
    let Some((q, f)) = queue else {
        return (None, None, false);
    };
    let pool = unsafe {
        dev.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(f)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    }
    .ok();
    match pool {
        Some(p) => (Some((q, f)), Some(p), dedicated),
        None => (None, None, false),
    }
}

fn dedup_queue_families(primary: u32, async_qf: Option<u32>) -> Vec<u32> {
    match async_qf {
        Some(f) if f != primary => vec![primary, f],
        _ => vec![primary],
    }
}

static ASYNC_QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device_local_vram_bytes(mem: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    mem.memory_heaps[..mem.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .sum()
}

#[cfg(test)]
mod tests {
    #[test]
    fn async_queue_families_deduplicates_primary_family() {
        assert_eq!(super::dedup_queue_families(0, None), vec![0]);
        assert_eq!(super::dedup_queue_families(0, Some(0)), vec![0]);
        assert_eq!(super::dedup_queue_families(0, Some(1)), vec![0, 1]);
    }
}

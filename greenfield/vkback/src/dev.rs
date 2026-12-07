//! Vulkan instance/device with every feature RADV offers (the title's shaders
//! need bindless arrays, BDA, the memory model, typed UAV access).
pub mod rtcaps;
pub mod vrs;

use ash::{Device, Entry, Instance, vk};

pub struct Dev {
    pub entry: Entry,
    pub instance: Instance,
    pub phys: vk::PhysicalDevice,
    pub dev: Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub present_queue: Option<(vk::Queue, u32)>,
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
    /// `VK_EXT_graphics_pipeline_library` enabled with `graphicsPipelineLibraryFastLinking`.
    pub gpl_fast: bool,
    /// The memory layer that owns the device (keeps it alive).
    pub keep: Option<std::sync::Arc<umem::Memory>>,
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

impl Dev {
    pub fn new() -> Result<Dev, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            let entry = umem::load_entry().map_err(|e| e.to_string())?;
            let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).map_err(e)?;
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
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13).push_next(&mut dbf).push_next(&mut rob2).push_next(&mut mesh);
            if has_m5 {
                f2 = f2.push_next(&mut m5f);
            }
            if has_pex {
                f2 = f2.push_next(&mut pexf);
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
            let ray_query = rtcaps::RayQueryCapabilities::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            let vrs = vrs::VrsCaps::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            Ok(Dev { entry, instance, phys, dev, queue, family, present_queue: None, mem, pool, name, limits, m5, min_lod: false, depth_bounds, conservative: false, custom_border: false, ray_query, vrs, gpl_fast: false, keep: None })
        }
    }

    /// Shares umem's instance and device (created with `full_features`).
    pub fn from_umem(m: std::sync::Arc<umem::Memory>) -> Result<Dev, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        unsafe {
            let entry = umem::load_entry().map_err(|e| e.to_string())?;
            let instance = m.instance().clone();
            let dev = m.device().clone();
            let phys = m.physical_device();
            let family = m.queue_family();
            let name = instance.get_physical_device_properties(phys).device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let queue = dev.get_device_queue(family, 0);
            let pool = dev
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(e)?;
            let mem = instance.get_physical_device_memory_properties(phys);
            let limits = instance.get_physical_device_properties(phys).limits;
            crate::arena::init_device_limits(device_local_vram_bytes(&mem), limits.max_memory_allocation_count);
            let m5 = m.has_maintenance5().then(|| ash::khr::maintenance5::Device::new(&instance, &dev));
            let min_lod = m.has_min_lod();
            let conservative = m.has_conservative();
            let custom_border = m.has_custom_border_color();
            crate::pipejob::DEPTH_CLIP_EXT.store(m.has_depth_clip_enable(), std::sync::atomic::Ordering::Relaxed);
            let depth_bounds = instance.get_physical_device_features(phys).depth_bounds == vk::TRUE;
            let present_queue = m.present_queue();
            let ray_query = rtcaps::RayQueryCapabilities::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            let vrs = vrs::VrsCaps::probe(&instance, phys, |ext| has_ext(&instance, phys, ext));
            let gpl_fast = m.has_gpl_fast();
            Ok(Dev { entry, instance, phys, dev, queue, family, present_queue, mem, pool, name, limits, m5, min_lod, depth_bounds, conservative, custom_border, ray_query, vrs, gpl_fast, keep: Some(m) })
        }
    }

    pub fn find_mem(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want))
    }

    pub fn alloc(&self, req: vk::MemoryRequirements, want: vk::MemoryPropertyFlags, bda: bool) -> Result<vk::DeviceMemory, String> {
        let ty = self.find_mem(req.memory_type_bits, want).ok_or("no memory type")?;
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        if bda {
            ai = ai.push_next(&mut fl);
        }
        unsafe { self.dev.allocate_memory(&ai, None).map_err(|e| format!("allocate_memory {} B: {e}", req.size)) }
    }

    /// A buffer; `host` = mapped and host visible (staging/readback), else device local.
    #[track_caller]
    pub fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buf, String> {
        unsafe {
            let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(usage), None).map_err(|e| e.to_string())?;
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
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(usage), None).map_err(|e| e.to_string())?;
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
            let buf = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size.max(4)).usage(usage), None).map_err(|e| e.to_string())?;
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
    let _q = queue_lock();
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

fn device_local_vram_bytes(mem: &vk::PhysicalDeviceMemoryProperties) -> u64 {
    mem.memory_heaps[..mem.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .sum()
}

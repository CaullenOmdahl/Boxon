//! Multi-stage headless Vulkan GPU benchmark for `boxon-gui` Auto-Tune (#483).
//!
//! # Architecture & Threading
//! - Dynamically loads `libvulkan.so.1` / `vulkan-1.dll` via [`ash::Entry::load`] with zero
//!   link-time Vulkan dependency; returns `None` cleanly (< 5 ms) when Vulkan is unavailable.
//! - Intended to run on a dedicated background worker thread (`boxon-autotune`), reporting
//!   per-stage status strings via `on_progress` so the Slint UI stays responsive.
//! - Uses Vulkan GPU timestamp queries (`vkCmdWriteTimestamp` + `timestamp_period`) rather than
//!   host wall-clock around `vkQueueWaitIdle` so driver submission overhead never skews results.
//!
//! # Stages
//! 1. **Sustained Compute + Clock Warmup** (>= 500 ms warmup, >= 800 ms timed FMA dispatches).
//! 2. **True VRAM Bandwidth** (LLC-exceeding `src + dst` streaming buffers, 512 MiB on >= 4 GiB GPUs).
//! 3. **Raster & Texture Fillrate** (offscreen 1024x1024 renderpass with 8-tap anisotropic sampling).
//! 4. **Optional RT / BVH Traversal** (when `VK_KHR_ray_query` + `VK_KHR_acceleration_structure`
//!    are supported: synthetic 2,048-triangle BLAS + 4-instance TLAS ray-query sweep).
//! 5. **Host→GPU Staging Upload** (64 MiB host-visible staging buffer copied via `vkCmdCopyBuffer`).

use std::ffi::{CStr, CString};
use std::time::{Duration, Instant};

use ash::vk;

use crate::gpu::MeasuredGpuProbe;
use crate::gpu_bench_spv::{
    BENCH_COMPUTE_SPIRV, BENCH_RASTER_FRAG_SPIRV, BENCH_RASTER_VERT_SPIRV, BENCH_RT_SPIRV,
    BENCH_VRAM_BW_SPIRV,
};

/// 4 MiB compute working set = 262,144 `vec4` elements = 4,096 workgroups of 64 threads.
const COMPUTE_BUF_BYTES: u64 = 4 * 1024 * 1024;
const COMPUTE_INVOCATIONS: u64 = COMPUTE_BUF_BYTES / 16;
const COMPUTE_WORKGROUPS_X: u32 = (COMPUTE_INVOCATIONS / 64) as u32;
const COMPUTE_DISPATCHES_PER_SUBMIT: u32 = 8;
/// 64 iterations * 5 `vec4` FMAs * 8 FLOPs/`vec4`-FMA = 2,560 FLOPs/invocation.
const COMPUTE_FLOPS_PER_INVOCATION: f64 = 2_560.0;

/// 16 B read from `src` + 16 B write to `dst` = 32 B/invocation in `BENCH_VRAM_BW_SPIRV`.
const VRAM_BYTES_PER_INVOCATION: f64 = 32.0;
/// 2D compute grid width (`workgroups_x <= 65535`, Vulkan 1.0 guaranteed minimum).
const VRAM_WG_X: u32 = 4096;

/// Offscreen raster target dimensions and draws per submit.
const RASTER_DIM: u32 = 1024;
const RASTER_TEX_DIM: u32 = 512;
const RASTER_DRAWS_PER_SUBMIT: u32 = 16;

/// RT ray-query grid (512x512 threads * 4 rays/thread = 1,048,576 rays/dispatch).
const RT_GRID_DIM: u32 = 512;
const RT_RAYS_PER_THREAD: u64 = 4;
const RT_DISPATCHES_PER_SUBMIT: u32 = 4;
const RT_BLAS_GRID_N: u32 = 32; // 32x32 quads = 2,048 triangles
const RT_TLAS_INSTANCES: usize = 4;

/// Maximum host->GPU staging upload buffer size (64 MiB).
const UPLOAD_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Selects the per-buffer size (bytes) for Stage 2 VRAM bandwidth (`src` and `dst` each receive
/// this size, so total streaming working set is `2 * ret`).
///
/// INVARIANT (#483): On GPUs with >= 4 GiB VRAM, total working set is 512 MiB (256 MiB src +
/// 256 MiB dst), exceeding modern L2 / Infinity Cache (4–128 MiB) so Stage 2 measures true VRAM
/// bandwidth rather than on-die cache bandwidth.
pub(crate) fn select_vram_bench_half_bytes(device_local_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    if device_local_bytes >= 4 * GIB {
        256 * MIB
    } else if device_local_bytes >= 2 * GIB {
        128 * MIB
    } else if device_local_bytes >= GIB {
        64 * MIB
    } else {
        16 * MIB
    }
}

/// Converts a pair of raw Vulkan GPU timestamps into elapsed seconds using `timestamp_period`
/// (nanoseconds per tick) and `timestamp_valid_bits`. Returns `None` on invalid/non-positive delta.
pub(crate) fn timestamp_delta_secs(
    start_ts: u64,
    end_ts: u64,
    timestamp_period_ns: f32,
    valid_bits: u32,
) -> Option<f64> {
    if valid_bits == 0 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
        return None;
    }
    let mask = if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    let delta_ticks = (end_ts & mask).wrapping_sub(start_ts & mask) & mask;
    if delta_ticks == 0 {
        return None;
    }
    let secs = (delta_ticks as f64) * (timestamp_period_ns as f64) * 1e-9;
    (secs.is_finite() && secs > 0.0).then_some(secs)
}

fn cstr_from_i8(buf: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
    (0..count)
        .find(|&i| {
            (type_bits & (1u32 << i)) != 0
                && mem_props.memory_types[i].property_flags.contains(required)
        })
        .map(|i| i as u32)
}

fn find_mem_type_fallback(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    preferred: vk::MemoryPropertyFlags,
) -> Option<u32> {
    find_mem_type(mem_props, type_bits, preferred).or_else(|| {
        let count = (mem_props.memory_type_count as usize).min(mem_props.memory_types.len());
        (0..count)
            .find(|&i| (type_bits & (1u32 << i)) != 0)
            .map(|i| i as u32)
    })
}

struct BufAlloc {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

impl BufAlloc {
    unsafe fn create(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        usage: vk::BufferUsageFlags,
        preferred_mem: vk::MemoryPropertyFlags,
        require_exact_mem: bool,
        device_address: bool,
    ) -> Option<Self> {
        let ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let buffer = unsafe { device.create_buffer(&ci, None) }.ok()?;
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let mem_idx = if require_exact_mem {
            find_mem_type(mem_props, reqs.memory_type_bits, preferred_mem)
        } else {
            find_mem_type_fallback(mem_props, reqs.memory_type_bits, preferred_mem)
        };
        let Some(memory_type_index) = mem_idx else {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        let mut alloc_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type_index);
        if device_address {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe {
                device.free_memory(memory, None);
                device.destroy_buffer(buffer, None);
            }
            return None;
        }
        Some(Self {
            buffer,
            memory,
            size,
        })
    }

    unsafe fn destroy(self, device: &ash::Device) {
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

struct BenchCtx {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    query_pool: Option<vk::QueryPool>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    timestamp_period_ns: f32,
    timestamp_valid_bits: u32,
    has_graphics: bool,
    sampler_anisotropy: bool,
    rt_enabled: bool,
    rt_supported: bool,
    vrs_supported: bool,
    device_local_bytes: u64,
    usable_vram_mb: u64,
}

impl Drop for BenchCtx {
    fn drop(&mut self) {
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(qp) = self.query_pool {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Environment variable that disables the broken OEM `VK_LAYER_AMD_switchable_graphics`
/// implicit Vulkan 1.2 layer on Windows hybrid-GPU laptops (`#508`).
#[cfg(any(windows, test))]
pub(crate) const DISABLE_AMD_SWITCHABLE_LAYER_ENV: &str =
    "DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1";

/// Sets [`DISABLE_AMD_SWITCHABLE_LAYER_ENV`] to `"1"` only when absent from the environment,
/// preserving explicit user overrides (e.g. `=0`).
#[cfg(any(windows, test))]
fn apply_disable_broken_windows_vk_layers_in<F, G>(get: F, set: G)
where
    F: FnOnce(&str) -> Option<std::ffi::OsString>,
    G: FnOnce(&str, &str),
{
    // INVARIANT (#508): Never overwrite an explicit user setting (such as `=0`); only set `=1`
    // when the variable is absent from the environment.
    if get(DISABLE_AMD_SWITCHABLE_LAYER_ENV).is_none() {
        set(DISABLE_AMD_SWITCHABLE_LAYER_ENV, "1");
    }
}

/// Disables known-broken Windows OEM implicit Vulkan layers before `vulkan-1.dll` /
/// `vkCreateInstance` initializes (`#508`).
///
/// No-op on non-Windows targets.
pub(crate) fn disable_broken_windows_vk_layers() {
    #[cfg(windows)]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            apply_disable_broken_windows_vk_layers_in(
                |k| std::env::var_os(k),
                |k, v| {
                    // SAFETY: Guarded by `Once` and invoked at startup (`main`) and before
                    // `ash::Entry::load()` so no concurrent Vulkan loader readers race on
                    // `DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1`.
                    unsafe { std::env::set_var(k, v) };
                },
            );
        });
    }
}

impl BenchCtx {
    fn create(gpu_selector: Option<&str>) -> Option<Self> {
        // INVARIANT (#508): Disable `VK_LAYER_AMD_switchable_graphics` on Windows when unset
        // before loading `vulkan-1.dll` / creating a `VkInstance`.
        disable_broken_windows_vk_layers();
        // SAFETY: Dynamically loads the platform Vulkan loader (`libvulkan.so.1` / `vulkan-1.dll`).
        let entry = unsafe { ash::Entry::load() }.ok()?;
        let app_name = CString::new("boxon-gpu-bench").ok()?;
        let engine_name = CString::new("boxon").ok()?;

        // Request Vulkan 1.2 when available so RT ray_query / buffer_device_address can run;
        // fall back cleanly to Vulkan 1.0 on older loaders/drivers.
        // SAFETY: Vulkan entry is loaded and all `VkInstanceCreateInfo` pointers remain valid for the call.
        let instance_api = unsafe { entry.try_enumerate_instance_version() }
            .ok()
            .flatten()
            .map(|v| {
                if v >= vk::API_VERSION_1_2 {
                    vk::API_VERSION_1_2
                } else {
                    vk::API_VERSION_1_0
                }
            })
            .unwrap_or(vk::API_VERSION_1_0);

        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(1)
            .engine_name(&engine_name)
            .engine_version(1)
            .api_version(instance_api);
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: Vulkan entry is loaded and all `VkInstanceCreateInfo` pointers remain valid for the call.
        let instance = unsafe { entry.create_instance(&inst_ci, None) }.ok()?;

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        let phys_devs = match unsafe { instance.enumerate_physical_devices() } {
            Ok(d) if !d.is_empty() => d,
            _ => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { instance.destroy_instance(None) };
                return None;
            }
        };

        let selector_norm = gpu_selector
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        struct Candidate {
            phys: vk::PhysicalDevice,
            qfam_idx: u32,
            has_graphics: bool,
            timestamp_period_ns: f32,
            timestamp_valid_bits: u32,
            rank: u8,
            rt_supported: bool,
            vrs_supported: bool,
            has_rt_ext_set: bool,
            has_mem_budget: bool,
        }

        let mut best: Option<Candidate> = None;
        for phys in phys_devs {
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let qfams = unsafe { instance.get_physical_device_queue_family_properties(phys) };
            // Prefer a universal GRAPHICS | COMPUTE queue so Stage 3 raster can run on the same queue.
            let q_choice = qfams
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    q.queue_count > 0
                        && q.queue_flags
                            .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
                .map(|(i, q)| (i as u32, true, q.timestamp_valid_bits))
                .or_else(|| {
                    qfams
                        .iter()
                        .enumerate()
                        .find(|(_, q)| {
                            q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        })
                        .map(|(i, q)| (i as u32, false, q.timestamp_valid_bits))
                });
            let Some((qfam_idx, has_graphics, timestamp_valid_bits)) = q_choice else {
                continue;
            };

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let props = unsafe { instance.get_physical_device_properties(phys) };
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let exts = unsafe { instance.enumerate_device_extension_properties(phys) }
                .unwrap_or_default();
            let has_ext = |target: &CStr| {
                exts.iter().any(|e| {
                    // SAFETY: Vulkan guarantees `extension_name` is a NUL-terminated ASCII C string.
                    unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
                        .to_bytes()
                        == target.to_bytes()
                })
            };
            // INVARIANT (#500): `cfg.gpu_selector` stores PCI bus IDs (e.g. `0000:0c:00.0`) from
            // Linux DRM sysfs / dxil-probe alongside optional name substrings. Query
            // `VK_EXT_pci_bus_info` before ranking so multi-GPU selections match the chosen adapter.
            let pci_bus = if instance_api >= vk::API_VERSION_1_1
                && props.api_version >= vk::API_VERSION_1_1
                && has_ext(ash::ext::pci_bus_info::NAME)
            {
                let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
                // SAFETY: `props2` and `pci` are valid for the duration of the Vulkan 1.1+ call,
                // and `VK_EXT_pci_bus_info` is advertised by `phys`.
                unsafe { instance.get_physical_device_properties2(phys, &mut props2) };
                Some((pci.pci_domain, pci.pci_bus, pci.pci_device, pci.pci_function))
            } else {
                None
            };
            let device_name = cstr_from_i8(&props.device_name);
            let rank = if let Some(ref sel) = selector_norm {
                if selector_matches_device(sel, &device_name, pci_bus) {
                    3
                } else if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    2
                } else {
                    1
                }
            } else if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                2
            } else {
                1
            };

            if best.as_ref().is_some_and(|b| b.rank >= rank) {
                continue;
            }

            let has_accel = has_ext(ash::khr::acceleration_structure::NAME);
            let has_ray_query = has_ext(ash::khr::ray_query::NAME);
            let has_rt_pipe = has_ext(ash::khr::ray_tracing_pipeline::NAME);
            let has_deferred = has_ext(ash::khr::deferred_host_operations::NAME);
            let has_vrs = has_ext(ash::khr::fragment_shading_rate::NAME);
            let has_mem_budget = has_ext(ash::ext::memory_budget::NAME);

            best = Some(Candidate {
                phys,
                qfam_idx,
                has_graphics,
                timestamp_period_ns: props.limits.timestamp_period,
                timestamp_valid_bits,
                rank,
                rt_supported: has_accel && (has_ray_query || has_rt_pipe),
                vrs_supported: has_vrs,
                has_rt_ext_set: instance_api >= vk::API_VERSION_1_2
                    && props.api_version >= vk::API_VERSION_1_2
                    && has_accel
                    && has_ray_query
                    && has_deferred,
                has_mem_budget,
            });
        }

        let Some(cand) = best else {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { instance.destroy_instance(None) };
            return None;
        };

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let feats = unsafe { instance.get_physical_device_features(cand.phys) };
        let sampler_anisotropy = feats.sampler_anisotropy == vk::TRUE;
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(cand.phys) };
        let heap_count = (mem_props.memory_heap_count as usize).min(mem_props.memory_heaps.len());
        let device_local_bytes: u64 = mem_props.memory_heaps[..heap_count]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .sum();

        let usable_vram_mb = if cand.has_mem_budget && instance_api >= vk::API_VERSION_1_1 {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { instance.get_physical_device_memory_properties2(cand.phys, &mut props2) };
            let avail: u64 = (0..heap_count)
                .filter(|&i| {
                    mem_props.memory_heaps[i]
                        .flags
                        .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                })
                .map(|i| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
                .sum();
            let mb = avail / (1024 * 1024);
            if mb > 0 {
                mb
            } else {
                device_local_bytes / (1024 * 1024)
            }
        } else {
            device_local_bytes / (1024 * 1024)
        };

        // Check RT features via PhysicalDeviceFeatures2 when Vulkan 1.2 + RT extensions are present.
        let mut can_enable_rt = false;
        if cand.has_rt_ext_set {
            let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut bda)
                .push_next(&mut accel)
                .push_next(&mut rq);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { instance.get_physical_device_features2(cand.phys, &mut f2) };
            can_enable_rt = bda.buffer_device_address == vk::TRUE
                && accel.acceleration_structure == vk::TRUE
                && rq.ray_query == vk::TRUE;
        }

        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(cand.qfam_idx)
            .queue_priorities(&prio)];
        let enabled_core_feats =
            vk::PhysicalDeviceFeatures::default().sampler_anisotropy(sampler_anisotropy);

        let (device, rt_enabled) = if can_enable_rt {
            let rt_exts = [
                ash::khr::acceleration_structure::NAME.as_ptr(),
                ash::khr::ray_query::NAME.as_ptr(),
                ash::khr::deferred_host_operations::NAME.as_ptr(),
            ];
            let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
                .buffer_device_address(true);
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&rt_exts)
                .enabled_features(&enabled_core_feats)
                .push_next(&mut bda)
                .push_next(&mut accel)
                .push_next(&mut rq);
            // SAFETY: Physical device, queue family index, and extension/feature pointers are valid for the live instance.
            match unsafe { instance.create_device(cand.phys, &dci, None) } {
                Ok(dev) => (dev, true),
                Err(_) => {
                    // Fallback to plain core device without RT extensions.
                    let plain_dci = vk::DeviceCreateInfo::default()
                        .queue_create_infos(&qci)
                        .enabled_features(&enabled_core_feats);
                    // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                    match unsafe { instance.create_device(cand.phys, &plain_dci, None) } {
                        Ok(dev) => (dev, false),
                        Err(_) => {
                            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                            unsafe { instance.destroy_instance(None) };
                            return None;
                        }
                    }
                }
            }
        } else {
            let plain_dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_features(&enabled_core_feats);
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            match unsafe { instance.create_device(cand.phys, &plain_dci, None) } {
                Ok(dev) => (dev, false),
                Err(_) => {
                    // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                    unsafe { instance.destroy_instance(None) };
                    return None;
                }
            }
        };

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let queue = unsafe { device.get_device_queue(cand.qfam_idx, 0) };
        let cp_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(cand.qfam_idx);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let cmd_pool = match unsafe { device.create_command_pool(&cp_ci, None) } {
            Ok(p) => p,
            Err(_) => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return None;
            }
        };

        let query_pool = if cand.timestamp_valid_bits > 0
            && cand.timestamp_period_ns.is_finite()
            && cand.timestamp_period_ns > 0.0
        {
            let qp_ci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { device.create_query_pool(&qp_ci, None) }.ok()
        } else {
            None
        };

        Some(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            query_pool,
            mem_props,
            timestamp_period_ns: cand.timestamp_period_ns,
            timestamp_valid_bits: cand.timestamp_valid_bits,
            has_graphics: cand.has_graphics,
            sampler_anisotropy,
            rt_enabled,
            rt_supported: cand.rt_supported,
            vrs_supported: cand.vrs_supported,
            device_local_bytes,
            usable_vram_mb,
        })
    }

    /// Submits a recorded command buffer once and returns elapsed seconds measured via GPU
    /// timestamps (`vkCmdWriteTimestamp`) when available, falling back to wall-clock only if
    /// the queue family reports `timestamp_valid_bits == 0`.
    unsafe fn submit_and_time(&self, cmd: vk::CommandBuffer) -> Option<(f64, bool)> {
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        let t0 = Instant::now();
        // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
        unsafe {
            self.device.queue_submit(self.queue, &submit, vk::Fence::null()).ok()?;
            self.device.queue_wait_idle(self.queue).ok()?;
        }
        let wall_secs = t0.elapsed().as_secs_f64();

        if let Some(qp) = self.query_pool {
            let mut ts = [0u64; 2];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let res = unsafe {
                self.device.get_query_pool_results(
                    qp,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            };
            if res.is_ok()
                && let Some(gpu_secs) = timestamp_delta_secs(
                    ts[0],
                    ts[1],
                    self.timestamp_period_ns,
                    self.timestamp_valid_bits,
                )
            {
                return Some((gpu_secs, true));
            }
        }
        (wall_secs.is_finite() && wall_secs > 0.0).then_some((wall_secs, false))
    }

    /// Runs a warmup phase (`warmup_min`) followed by a GPU-timestamped measurement phase
    /// (`measure_min`..`measure_cap`). Returns `(submits_measured, total_gpu_secs, used_gpu_ts)`.
    unsafe fn run_timed_loop(
        &self,
        cmd: vk::CommandBuffer,
        warmup_min: Duration,
        measure_min: Duration,
        measure_cap: Duration,
    ) -> Option<(u32, f64, bool)> {
        // Warmup loop: wake GPU clocks and caches without counting toward throughput.
        let warm_start = Instant::now();
        let mut warm_iters = 0u32;
        while warm_iters == 0 || (warm_start.elapsed() < warmup_min && warm_iters < 512) {
            // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
            unsafe { self.submit_and_time(cmd) }?;
            warm_iters += 1;
        }

        // Timed measurement loop accumulating per-submit GPU timestamp durations.
        let wall_start = Instant::now();
        let mut submits = 0u32;
        let mut total_secs = 0.0f64;
        let mut all_gpu_ts = self.query_pool.is_some();
        while submits < 2048 {
            // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
            let (secs, used_ts) = unsafe { self.submit_and_time(cmd) }?;
            total_secs += secs;
            all_gpu_ts &= used_ts;
            submits += 1;
            let wall = wall_start.elapsed();
            if wall >= measure_min || wall >= measure_cap {
                break;
            }
        }
        if submits == 0 || !total_secs.is_finite() || total_secs <= 0.0 {
            return None;
        }
        Some((submits, total_secs, all_gpu_ts))
    }

    unsafe fn alloc_cmd_buf(&self) -> Option<vk::CommandBuffer> {
        let ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        unsafe { self.device.allocate_command_buffers(&ai) }
            .ok()
            .and_then(|v| v.into_iter().next())
    }

    unsafe fn free_cmd_buf(&self, cmd: vk::CommandBuffer) {
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe { self.device.free_command_buffers(self.cmd_pool, &[cmd]) };
    }

    unsafe fn create_shader(&self, words: &[u32]) -> Option<vk::ShaderModule> {
        let ci = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        unsafe { self.device.create_shader_module(&ci, None) }.ok()
    }

    /// Stage 1: Clock warmup (>= 500 ms) + sustained FP32 FMA compute throughput via GPU timestamps.
    unsafe fn stage_compute(&self) -> Option<(f64, bool)> {
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let buf = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                COMPUTE_BUF_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                false,
            )
        }?;
        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        let shader = match unsafe { self.create_shader(BENCH_COMPUTE_SPIRV) } {
            Some(s) => s,
            None => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { buf.destroy(&self.device) };
                return None;
            }
        };

        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let dsl = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
        }
        .ok();
        let Some(dsl) = dsl else {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe {
                self.device.destroy_shader_module(shader, None);
                buf.destroy(&self.device);
            }
            return None;
        };
        let dsls = [dsl];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let pipe_layout = unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls),
                None,
            )
        }
        .ok();
        let Some(pipe_layout) = pipe_layout else {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe {
                self.device.destroy_descriptor_set_layout(dsl, None);
                self.device.destroy_shader_module(shader, None);
                buf.destroy(&self.device);
            }
            return None;
        };

        let stage_ci = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage_ci)
            .layout(pipe_layout)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let pipe = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
        }
        .ok()
        .and_then(|v| v.into_iter().next());

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let desc_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .ok();

        let result = (|| {
            let pipe = pipe?;
            let desc_pool = desc_pool?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let desc_set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&dsls),
                )
            }
            .ok()?
            .into_iter()
            .next()?;

            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info)];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { self.device.update_descriptor_sets(&write, &[]) };

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let cmd = unsafe { self.alloc_cmd_buf() }?;
            let bi = vk::CommandBufferBeginInfo::default();
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let rec_ok = unsafe {
                self.device.begin_command_buffer(cmd, &bi).is_ok() && {
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_reset_query_pool(cmd, qp, 0, 2);
                        self.device
                            .cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    }
                    self.device
                        .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipe_layout,
                        0,
                        &[desc_set],
                        &[],
                    );
                    for _ in 0..COMPUTE_DISPATCHES_PER_SUBMIT {
                        self.device.cmd_dispatch(cmd, COMPUTE_WORKGROUPS_X, 1, 1);
                    }
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            qp,
                            1,
                        );
                    }
                    self.device.end_command_buffer(cmd).is_ok()
                }
            };
            let out = if rec_ok {
                // INVARIANT (#483): Warm GPU clocks >= 500 ms before measuring sustained compute.
                // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
                let (submits, secs, used_ts) = unsafe {
                    self.run_timed_loop(
                        cmd,
                        Duration::from_millis(500),
                        Duration::from_millis(800),
                        Duration::from_millis(1500),
                    )
                }?;
                let total_flops = (submits as f64)
                    * (COMPUTE_DISPATCHES_PER_SUBMIT as f64)
                    * (COMPUTE_INVOCATIONS as f64)
                    * COMPUTE_FLOPS_PER_INVOCATION;
                let gflops = (total_flops / secs / 1e9 * 10.0).round() / 10.0;
                Some((gflops, used_ts))
            } else {
                None
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(cmd) };
            out
        })();

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(dp) = desc_pool {
                self.device.destroy_descriptor_pool(dp, None);
            }
            if let Some(p) = pipe {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_pipeline_layout(pipe_layout, None);
            self.device.destroy_descriptor_set_layout(dsl, None);
            self.device.destroy_shader_module(shader, None);
            buf.destroy(&self.device);
        }
        result
    }

    /// Stage 2: True VRAM streaming bandwidth across LLC-exceeding `src` + `dst` device-local buffers.
    unsafe fn stage_vram_bandwidth(&self) -> Option<(f64, u32, bool)> {
        let half_bytes = select_vram_bench_half_bytes(self.device_local_bytes);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let src = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                half_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                false,
            )
        }?;
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let dst = match unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                half_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                false,
            )
        } {
            Some(b) => b,
            None => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { src.destroy(&self.device) };
                return None;
            }
        };

        let invocations = half_bytes / 16;
        let total_wg = (invocations / 64) as u32;
        let wg_x = VRAM_WG_X.min(total_wg.max(1));
        let wg_y = (total_wg / wg_x).max(1);
        let effective_invocations = (wg_x as u64) * (wg_y as u64) * 64;

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let shader = unsafe { self.create_shader(BENCH_VRAM_BW_SPIRV) };
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let dsl = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .ok();
        let pipe_layout = dsl.and_then(|d| {
            let dsls = [d];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe {
                self.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls),
                    None,
                )
            }
            .ok()
        });
        let pipe = match (shader, pipe_layout) {
            (Some(s), Some(pl)) => {
                let stage_ci = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(s)
                    .name(c"main");
                let ci = [vk::ComputePipelineCreateInfo::default()
                    .stage(stage_ci)
                    .layout(pl)];
                // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
                unsafe {
                    self.device
                        .create_compute_pipelines(vk::PipelineCache::null(), &ci, None)
                }
                .ok()
                .and_then(|v| v.into_iter().next())
            }
            _ => None,
        };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(2)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let desc_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .ok();

        let result = (|| {
            let dsl = dsl?;
            let pipe_layout = pipe_layout?;
            let pipe = pipe?;
            let desc_pool = desc_pool?;
            let dsls = [dsl];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let desc_set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&dsls),
                )
            }
            .ok()?
            .into_iter()
            .next()?;

            let src_info = [vk::DescriptorBufferInfo::default()
                .buffer(src.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let dst_info = [vk::DescriptorBufferInfo::default()
                .buffer(dst.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&dst_info),
            ];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let cmd = unsafe { self.alloc_cmd_buf() }?;
            let bi = vk::CommandBufferBeginInfo::default();
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let rec_ok = unsafe {
                self.device.begin_command_buffer(cmd, &bi).is_ok() && {
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_reset_query_pool(cmd, qp, 0, 2);
                        self.device
                            .cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    }
                    self.device
                        .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        pipe_layout,
                        0,
                        &[desc_set],
                        &[],
                    );
                    self.device.cmd_dispatch(cmd, wg_x, wg_y, 1);
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            qp,
                            1,
                        );
                    }
                    self.device.end_command_buffer(cmd).is_ok()
                }
            };
            let out = if rec_ok {
                // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
                let (submits, secs, used_ts) = unsafe {
                    self.run_timed_loop(
                        cmd,
                        Duration::from_millis(150),
                        Duration::from_millis(800),
                        Duration::from_millis(1500),
                    )
                }?;
                let total_bytes =
                    (submits as f64) * (effective_invocations as f64) * VRAM_BYTES_PER_INVOCATION;
                let gbps = (total_bytes / secs / 1e9 * 10.0).round() / 10.0;
                let working_set_mb = ((half_bytes * 2) / (1024 * 1024)) as u32;
                Some((gbps, working_set_mb, used_ts))
            } else {
                None
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(cmd) };
            out
        })();

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(dp) = desc_pool {
                self.device.destroy_descriptor_pool(dp, None);
            }
            if let Some(p) = pipe {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(pl) = pipe_layout {
                self.device.destroy_pipeline_layout(pl, None);
            }
            if let Some(d) = dsl {
                self.device.destroy_descriptor_set_layout(d, None);
            }
            if let Some(s) = shader {
                self.device.destroy_shader_module(s, None);
            }
            dst.destroy(&self.device);
            src.destroy(&self.device);
        }
        result
    }

    /// Stage 3: Offscreen raster + 8-tap anisotropic texture sampling fillrate (GPix/s).
    unsafe fn stage_raster_fillrate(&self) -> Option<(f64, bool)> {
        if !self.has_graphics {
            return None;
        }
        let create_image_2d = |dim: u32, usage: vk::ImageUsageFlags| -> Option<(vk::Image, vk::DeviceMemory, vk::ImageView)> {
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: dim,
                    height: dim,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let img = unsafe { self.device.create_image(&ci, None) }.ok()?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let reqs = unsafe { self.device.get_image_memory_requirements(img) };
            let mem_idx = find_mem_type_fallback(
                &self.mem_props,
                reqs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(reqs.size)
                .memory_type_index(mem_idx);
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            let mem = match unsafe { self.device.allocate_memory(&alloc, None) } {
                Ok(m) => m,
                Err(_) => {
                    // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                    unsafe { self.device.destroy_image(img, None) };
                    return None;
                }
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            if unsafe { self.device.bind_image_memory(img, mem, 0) }.is_err() {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe {
                    self.device.free_memory(mem, None);
                    self.device.destroy_image(img, None);
                }
                return None;
            }
            let view_ci = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let view = match unsafe { self.device.create_image_view(&view_ci, None) } {
                Ok(v) => v,
                Err(_) => {
                    // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                    unsafe {
                        self.device.free_memory(mem, None);
                        self.device.destroy_image(img, None);
                    }
                    return None;
                }
            };
            Some((img, mem, view))
        };

        let (rt_img, rt_mem, rt_view) =
            create_image_2d(RASTER_DIM, vk::ImageUsageFlags::COLOR_ATTACHMENT)?;
        let (tex_img, tex_mem, tex_view) = match create_image_2d(
            RASTER_TEX_DIM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        ) {
            Some(t) => t,
            None => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe {
                    self.device.destroy_image_view(rt_view, None);
                    self.device.destroy_image(rt_img, None);
                    self.device.free_memory(rt_mem, None);
                }
                return None;
            }
        };

        // Upload deterministic checkerboard pattern to `tex_img` and transition to SHADER_READ_ONLY.
        let tex_bytes = (RASTER_TEX_DIM as u64) * (RASTER_TEX_DIM as u64) * 4;
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let staging = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                tex_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                true,
                false,
            )
        };
        let upload_ok = if let Some(ref st) = staging {
            if let Ok(ptr) =
                // SAFETY: Mapped host-visible buffer pointer is valid and non-overlapping for the requested byte length.
                unsafe { self.device.map_memory(st.memory, 0, tex_bytes, vk::MemoryMapFlags::empty()) }
            {
                // SAFETY: Mapped host-visible buffer pointer is valid and non-overlapping for the requested byte length.
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), tex_bytes as usize) };
                for (i, chunk) in slice.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let x = (i as u32) % RASTER_TEX_DIM;
                    let y = (i as u32) / RASTER_TEX_DIM;
                    let checker = (((x >> 4) ^ (y >> 4)) & 1) as u8 * 255;
                    chunk[0] = checker;
                    chunk[1] = (x & 0xff) as u8;
                    chunk[2] = (y & 0xff) as u8;
                    chunk[3] = 255;
                }
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { self.device.unmap_memory(st.memory) };
            }
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            if let Some(cmd) = unsafe { self.alloc_cmd_buf() } {
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
                let ok = unsafe {
                    self.device.begin_command_buffer(cmd, &bi).is_ok() && {
                        let sub = vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let to_dst = [vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .image(tex_img)
                            .subresource_range(sub)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &to_dst,
                        );
                        let region = [vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: RASTER_TEX_DIM,
                                height: RASTER_TEX_DIM,
                                depth: 1,
                            })];
                        self.device.cmd_copy_buffer_to_image(
                            cmd,
                            st.buffer,
                            tex_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &region,
                        );
                        let to_read = [vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .image(tex_img)
                            .subresource_range(sub)
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                        self.device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &to_read,
                        );
                        self.device.end_command_buffer(cmd).is_ok()
                    }
                };
                let submitted = ok
                    // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
                    && unsafe {
                        let cmds = [cmd];
                        let sub = [vk::SubmitInfo::default().command_buffers(&cmds)];
                        self.device
                            .queue_submit(self.queue, &sub, vk::Fence::null())
                            .is_ok()
                            && self.device.queue_wait_idle(self.queue).is_ok()
                    };
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { self.free_cmd_buf(cmd) };
                submitted
            } else {
                false
            }
        } else {
            false
        };
        if let Some(st) = staging {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { st.destroy(&self.device) };
        }

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let sampler = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(self.sampler_anisotropy)
                    .max_anisotropy(if self.sampler_anisotropy { 16.0 } else { 1.0 }),
                None,
            )
        }
        .ok();

        let att = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let render_pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&att)
                    .subpasses(&subpass),
                None,
            )
        }
        .ok();
        let framebuffer = render_pass.and_then(|rp| {
            let views = [rt_view];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe {
                self.device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(rp)
                        .attachments(&views)
                        .width(RASTER_DIM)
                        .height(RASTER_DIM)
                        .layers(1),
                    None,
                )
            }
            .ok()
        });

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let vert = unsafe { self.create_shader(BENCH_RASTER_VERT_SPIRV) };
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let frag = unsafe { self.create_shader(BENCH_RASTER_FRAG_SPIRV) };
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let dsl = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
        }
        .ok();
        let pipe_layout = dsl.and_then(|d| {
            let dsls = [d];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe {
                self.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls),
                    None,
                )
            }
            .ok()
        });
        let pipe = match (vert, frag, pipe_layout, render_pass) {
            (Some(vs), Some(fs), Some(pl), Some(rp)) => {
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(vs)
                        .name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(fs)
                        .name(c"main"),
                ];
                let vi = vk::PipelineVertexInputStateCreateInfo::default();
                let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
                    .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let vp = [vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: RASTER_DIM as f32,
                    height: RASTER_DIM as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }];
                let sc = [vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: RASTER_DIM,
                        height: RASTER_DIM,
                    },
                }];
                let vps = vk::PipelineViewportStateCreateInfo::default()
                    .viewports(&vp)
                    .scissors(&sc);
                let rast = vk::PipelineRasterizationStateCreateInfo::default()
                    .polygon_mode(vk::PolygonMode::FILL)
                    .cull_mode(vk::CullModeFlags::NONE)
                    .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                    .line_width(1.0);
                let ms = vk::PipelineMultisampleStateCreateInfo::default()
                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default()
                    .attachments(&blend_att);
                let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages)
                    .vertex_input_state(&vi)
                    .input_assembly_state(&ia)
                    .viewport_state(&vps)
                    .rasterization_state(&rast)
                    .multisample_state(&ms)
                    .color_blend_state(&blend)
                    .layout(pl)
                    .render_pass(rp)
                    .subpass(0)];
                // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
                unsafe {
                    self.device
                        .create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None)
                }
                .ok()
                .and_then(|v| v.into_iter().next())
            }
            _ => None,
        };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)];
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let desc_pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .ok();

        let result = (|| {
            if !upload_ok {
                return None;
            }
            let sampler = sampler?;
            let rp = render_pass?;
            let fb = framebuffer?;
            let dsl = dsl?;
            let pl = pipe_layout?;
            let pipe = pipe?;
            let dp = desc_pool?;
            let dsls = [dsl];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let desc_set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&dsls),
                )
            }
            .ok()?
            .into_iter()
            .next()?;

            let img_info = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(tex_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info)];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { self.device.update_descriptor_sets(&write, &[]) };

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let cmd = unsafe { self.alloc_cmd_buf() }?;
            let bi = vk::CommandBufferBeginInfo::default();
            let rp_bi = vk::RenderPassBeginInfo::default()
                .render_pass(rp)
                .framebuffer(fb)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: RASTER_DIM,
                        height: RASTER_DIM,
                    },
                });
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let rec_ok = unsafe {
                self.device.begin_command_buffer(cmd, &bi).is_ok() && {
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_reset_query_pool(cmd, qp, 0, 2);
                        self.device
                            .cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    }
                    self.device
                        .cmd_begin_render_pass(cmd, &rp_bi, vk::SubpassContents::INLINE);
                    self.device
                        .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pl,
                        0,
                        &[desc_set],
                        &[],
                    );
                    for _ in 0..RASTER_DRAWS_PER_SUBMIT {
                        self.device.cmd_draw(cmd, 3, 1, 0, 0);
                    }
                    self.device.cmd_end_render_pass(cmd);
                    if let Some(qp) = self.query_pool {
                        self.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            qp,
                            1,
                        );
                    }
                    self.device.end_command_buffer(cmd).is_ok()
                }
            };
            let out = if rec_ok {
                // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
                let (submits, secs, used_ts) = unsafe {
                    self.run_timed_loop(
                        cmd,
                        Duration::from_millis(150),
                        Duration::from_millis(800),
                        Duration::from_millis(1500),
                    )
                }?;
                let pixels_per_submit =
                    (RASTER_DIM as f64) * (RASTER_DIM as f64) * (RASTER_DRAWS_PER_SUBMIT as f64);
                let gpix_s = ((submits as f64) * pixels_per_submit / secs / 1e9 * 10.0).round() / 10.0;
                Some((gpix_s, used_ts))
            } else {
                None
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(cmd) };
            out
        })();

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(dp) = desc_pool {
                self.device.destroy_descriptor_pool(dp, None);
            }
            if let Some(p) = pipe {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(pl) = pipe_layout {
                self.device.destroy_pipeline_layout(pl, None);
            }
            if let Some(d) = dsl {
                self.device.destroy_descriptor_set_layout(d, None);
            }
            if let Some(f) = frag {
                self.device.destroy_shader_module(f, None);
            }
            if let Some(v) = vert {
                self.device.destroy_shader_module(v, None);
            }
            if let Some(fb) = framebuffer {
                self.device.destroy_framebuffer(fb, None);
            }
            if let Some(rp) = render_pass {
                self.device.destroy_render_pass(rp, None);
            }
            if let Some(s) = sampler {
                self.device.destroy_sampler(s, None);
            }
            self.device.destroy_image_view(tex_view, None);
            self.device.destroy_image(tex_img, None);
            self.device.free_memory(tex_mem, None);
            self.device.destroy_image_view(rt_view, None);
            self.device.destroy_image(rt_img, None);
            self.device.free_memory(rt_mem, None);
        }
        result
    }

    /// Stage 4: Optional RT / BVH traversal probe using `VK_KHR_acceleration_structure` + `GL_EXT_ray_query`.
    unsafe fn stage_rt_traversal(&self) -> Option<(f64, bool)> {
        if !self.rt_enabled {
            return None;
        }
        let accel_ext = ash::khr::acceleration_structure::Device::new(&self.instance, &self.device);

        // Build a synthetic 32x32-quad (2,048-triangle) procedural mesh for the BLAS.
        let n = RT_BLAS_GRID_N;
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(((n + 1) * (n + 1)) as usize);
        for y in 0..=n {
            for x in 0..=n {
                let fx = (x as f32 / n as f32) * 2.0 - 1.0;
                let fy = (y as f32 / n as f32) * 2.0 - 1.0;
                let fz = ((x ^ y) & 1) as f32 * 0.05;
                verts.push([fx, fy, fz]);
            }
        }
        let mut indices: Vec<u32> = Vec::with_capacity((n * n * 6) as usize);
        let stride = n + 1;
        for y in 0..n {
            for x in 0..n {
                let i0 = y * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }
        let tri_count = (indices.len() / 3) as u32;
        let v_bytes = std::mem::size_of_val(verts.as_slice()) as u64;
        let i_bytes = std::mem::size_of_val(indices.as_slice()) as u64;

        let upload_bda_buf = |data: &[u8], usage: vk::BufferUsageFlags| -> Option<(BufAlloc, u64)> {
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let alloc = unsafe {
                BufAlloc::create(
                    &self.device,
                    &self.mem_props,
                    data.len() as u64,
                    usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    true,
                    true,
                )
            }?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            if let Ok(ptr) = unsafe {
                self.device
                    .map_memory(alloc.memory, 0, alloc.size, vk::MemoryMapFlags::empty())
            } {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
                    self.device.unmap_memory(alloc.memory);
                }
            } else {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { alloc.destroy(&self.device) };
                return None;
            }
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let addr = unsafe {
                self.device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(alloc.buffer))
            };
            Some((alloc, addr))
        };

        // SAFETY: Mapped host-visible buffer pointer is valid and non-overlapping for the requested byte length.
        let vert_raw = unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), v_bytes as usize) };
        // SAFETY: Mapped host-visible buffer pointer is valid and non-overlapping for the requested byte length.
        let idx_raw = unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), i_bytes as usize) };
        let (v_buf, v_addr) = upload_bda_buf(
            vert_raw,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )?;
        let (i_buf, i_addr) = match upload_bda_buf(
            idx_raw,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        ) {
            Some(x) => x,
            None => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { v_buf.destroy(&self.device) };
                return None;
            }
        };

        let blas_tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: v_addr,
            })
            .vertex_stride(12)
            .max_vertex((verts.len() - 1) as u32)
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR {
                device_address: i_addr,
            });
        let blas_geom = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                triangles: blas_tri,
            })];
        let blas_bgi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geom);
        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        unsafe {
            accel_ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &blas_bgi,
                &[tri_count],
                &mut blas_sizes,
            );
        }

        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let blas_buf = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                blas_sizes.acceleration_structure_size.max(256),
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                true,
            )
        };
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let blas_scratch = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                blas_sizes.build_scratch_size.max(256),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                true,
            )
        };

        let mut blas_handle = vk::AccelerationStructureKHR::null();
        let mut tlas_handle = vk::AccelerationStructureKHR::null();
        let mut tlas_buf: Option<BufAlloc> = None;
        let mut tlas_scratch: Option<BufAlloc> = None;
        let mut inst_buf: Option<BufAlloc> = None;
        let mut out_buf: Option<BufAlloc> = None;
        let mut shader: Option<vk::ShaderModule> = None;
        let mut dsl: Option<vk::DescriptorSetLayout> = None;
        let mut pipe_layout: Option<vk::PipelineLayout> = None;
        let mut pipe: Option<vk::Pipeline> = None;
        let mut desc_pool: Option<vk::DescriptorPool> = None;

        let result = (|| {
            let blas_b = blas_buf.as_ref()?;
            let blas_sc = blas_scratch.as_ref()?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            blas_handle = unsafe {
                accel_ext.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(blas_b.buffer)
                        .size(blas_sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
            }
            .ok()?;

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let blas_sc_addr = unsafe {
                self.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(blas_sc.buffer),
                )
            };
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let build_cmd = unsafe { self.alloc_cmd_buf() }?;
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let blas_built = unsafe {
                self.device.begin_command_buffer(build_cmd, &bi).is_ok() && {
                    let bgi = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(blas_handle)
                        .geometries(&blas_geom)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: blas_sc_addr,
                        })];
                    let range = [vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: tri_count,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    }];
                    let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
                    accel_ext.cmd_build_acceleration_structures(build_cmd, &bgi, &ranges);
                    self.device.end_command_buffer(build_cmd).is_ok()
                }
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            } && unsafe {
                let cmds = [build_cmd];
                let sub = [vk::SubmitInfo::default().command_buffers(&cmds)];
                self.device
                    .queue_submit(self.queue, &sub, vk::Fence::null())
                    .is_ok()
                    && self.device.queue_wait_idle(self.queue).is_ok()
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(build_cmd) };
            if !blas_built {
                return None;
            }

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let blas_addr = unsafe {
                accel_ext.get_acceleration_structure_device_address(
                    &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                        .acceleration_structure(blas_handle),
                )
            };

            // Stack 4 instances of the BLAS along Z so rays traverse multi-node TLAS + BLAS.
            let mut instances = Vec::with_capacity(RT_TLAS_INSTANCES);
            for k in 0..RT_TLAS_INSTANCES {
                let z = (k as f32) * 0.6;
                let mat = vk::TransformMatrixKHR {
                    matrix: [
                        1.0, 0.0, 0.0, 0.0, //
                        0.0, 1.0, 0.0, 0.0, //
                        0.0, 0.0, 1.0, z,
                    ],
                };
                instances.push(vk::AccelerationStructureInstanceKHR {
                    transform: mat,
                    instance_custom_index_and_mask: vk::Packed24_8::new(k as u32, 0xFF),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                        0,
                        vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                    ),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                        device_handle: blas_addr,
                    },
                });
            }
            // SAFETY: Mapped host-visible buffer pointer is valid and non-overlapping for the requested byte length.
            let inst_raw = unsafe {
                std::slice::from_raw_parts(
                    instances.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(instances.as_slice()),
                )
            };
            let (ib, inst_addr) = upload_bda_buf(
                inst_raw,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            )?;
            inst_buf = Some(ib);

            let tlas_geom = [vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                        .array_of_pointers(false)
                        .data(vk::DeviceOrHostAddressConstKHR {
                            device_address: inst_addr,
                        }),
                })];
            let tlas_bgi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&tlas_geom);
            let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe {
                accel_ext.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &tlas_bgi,
                    &[RT_TLAS_INSTANCES as u32],
                    &mut tlas_sizes,
                );
            }
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            tlas_buf = unsafe {
                BufAlloc::create(
                    &self.device,
                    &self.mem_props,
                    tlas_sizes.acceleration_structure_size.max(256),
                    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                    true,
                )
            };
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            tlas_scratch = unsafe {
                BufAlloc::create(
                    &self.device,
                    &self.mem_props,
                    tlas_sizes.build_scratch_size.max(256),
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                    true,
                )
            };
            let tb = tlas_buf.as_ref()?;
            let ts = tlas_scratch.as_ref()?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            tlas_handle = unsafe {
                accel_ext.create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(tb.buffer)
                        .size(tlas_sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                    None,
                )
            }
            .ok()?;

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let ts_addr = unsafe {
                self.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(ts.buffer),
                )
            };
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let tlas_cmd = unsafe { self.alloc_cmd_buf() }?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let tlas_built = unsafe {
                self.device.begin_command_buffer(tlas_cmd, &bi).is_ok() && {
                    let bgi = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(tlas_handle)
                        .geometries(&tlas_geom)
                        .scratch_data(vk::DeviceOrHostAddressKHR {
                            device_address: ts_addr,
                        })];
                    let range = [vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: RT_TLAS_INSTANCES as u32,
                        primitive_offset: 0,
                        first_vertex: 0,
                        transform_offset: 0,
                    }];
                    let ranges: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
                    accel_ext.cmd_build_acceleration_structures(tlas_cmd, &bgi, &ranges);
                    self.device.end_command_buffer(tlas_cmd).is_ok()
                }
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            } && unsafe {
                let cmds = [tlas_cmd];
                let sub = [vk::SubmitInfo::default().command_buffers(&cmds)];
                self.device
                    .queue_submit(self.queue, &sub, vk::Fence::null())
                    .is_ok()
                    && self.device.queue_wait_idle(self.queue).is_ok()
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(tlas_cmd) };
            if !tlas_built {
                return None;
            }

            let out_bytes = (RT_GRID_DIM as u64) * (RT_GRID_DIM as u64) * 16;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            out_buf = unsafe {
                BufAlloc::create(
                    &self.device,
                    &self.mem_props,
                    out_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    false,
                    false,
                )
            };
            let ob = out_buf.as_ref()?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            shader = unsafe { self.create_shader(BENCH_RT_SPIRV) };
            let sh = shader?;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            dsl = unsafe {
                self.device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .ok();
            let d = dsl?;
            let dsls = [d];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            pipe_layout = unsafe {
                self.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls),
                    None,
                )
            }
            .ok();
            let pl = pipe_layout?;
            let stage_ci = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sh)
                .name(c"main");
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            pipe = unsafe {
                self.device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage_ci)
                        .layout(pl)],
                    None,
                )
            }
            .ok()
            .and_then(|v| v.into_iter().next());
            let p = pipe?;
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1),
            ];
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            desc_pool = unsafe {
                self.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            }
            .ok();
            let dp = desc_pool?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let desc_set = unsafe {
                self.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&dsls),
                )
            }
            .ok()?
            .into_iter()
            .next()?;

            let as_handles = [tlas_handle];
            let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&as_handles);
            let out_info = [vk::DescriptorBufferInfo::default()
                .buffer(ob.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let mut w_as = vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut as_write);
            w_as.descriptor_count = 1;
            let w_buf = vk::WriteDescriptorSet::default()
                .dst_set(desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&out_info);
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            unsafe { self.device.update_descriptor_sets(&[w_as, w_buf], &[]) };

            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let cmd = unsafe { self.alloc_cmd_buf() }?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let rec_ok = unsafe {
                self.device
                    .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .is_ok()
                    && {
                        if let Some(qp) = self.query_pool {
                            self.device.cmd_reset_query_pool(cmd, qp, 0, 2);
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                qp,
                                0,
                            );
                        }
                        self.device
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p);
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            pl,
                            0,
                            &[desc_set],
                            &[],
                        );
                        for _ in 0..RT_DISPATCHES_PER_SUBMIT {
                            self.device
                                .cmd_dispatch(cmd, RT_GRID_DIM / 8, RT_GRID_DIM / 8, 1);
                        }
                        if let Some(qp) = self.query_pool {
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                1,
                            );
                        }
                        self.device.end_command_buffer(cmd).is_ok()
                    }
            };
            let out = if rec_ok {
                // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
                let (submits, secs, used_ts) = unsafe {
                    self.run_timed_loop(
                        cmd,
                        Duration::from_millis(120),
                        Duration::from_millis(600),
                        Duration::from_millis(1200),
                    )
                }?;
                let rays_per_submit = (RT_GRID_DIM as f64)
                    * (RT_GRID_DIM as f64)
                    * (RT_RAYS_PER_THREAD as f64)
                    * (RT_DISPATCHES_PER_SUBMIT as f64);
                let grays_s = ((submits as f64) * rays_per_submit / secs / 1e9 * 100.0).round() / 100.0;
                Some((grays_s, used_ts))
            } else {
                None
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(cmd) };
            out
        })();

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            if let Some(dp) = desc_pool {
                self.device.destroy_descriptor_pool(dp, None);
            }
            if let Some(p) = pipe {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(pl) = pipe_layout {
                self.device.destroy_pipeline_layout(pl, None);
            }
            if let Some(d) = dsl {
                self.device.destroy_descriptor_set_layout(d, None);
            }
            if let Some(s) = shader {
                self.device.destroy_shader_module(s, None);
            }
            if let Some(b) = out_buf {
                b.destroy(&self.device);
            }
            if tlas_handle != vk::AccelerationStructureKHR::null() {
                accel_ext.destroy_acceleration_structure(tlas_handle, None);
            }
            if let Some(b) = tlas_scratch {
                b.destroy(&self.device);
            }
            if let Some(b) = tlas_buf {
                b.destroy(&self.device);
            }
            if let Some(b) = inst_buf {
                b.destroy(&self.device);
            }
            if blas_handle != vk::AccelerationStructureKHR::null() {
                accel_ext.destroy_acceleration_structure(blas_handle, None);
            }
            if let Some(b) = blas_scratch {
                b.destroy(&self.device);
            }
            if let Some(b) = blas_buf {
                b.destroy(&self.device);
            }
            i_buf.destroy(&self.device);
            v_buf.destroy(&self.device);
        }
        result
    }

    /// Stage 5: Host->GPU staging copy bandwidth (`vkCmdCopyBuffer` from host-visible to device-local).
    unsafe fn stage_host_upload(&self) -> Option<(f64, bool)> {
        let half_bytes = select_vram_bench_half_bytes(self.device_local_bytes);
        let copy_bytes = UPLOAD_MAX_BYTES.min(half_bytes);
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let staging = unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                copy_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                true,
                false,
            )
        }?;
        // Touch staging pages once so OS demand-paging does not pollute the first copy.
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        if let Ok(ptr) = unsafe {
            self.device
                .map_memory(staging.memory, 0, copy_bytes, vk::MemoryMapFlags::empty())
        } {
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe {
                std::ptr::write_bytes(ptr.cast::<u8>(), 0x5Au8, copy_bytes as usize);
                self.device.unmap_memory(staging.memory);
            }
        }
        // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
        let dst = match unsafe {
            BufAlloc::create(
                &self.device,
                &self.mem_props,
                copy_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
                false,
            )
        } {
            Some(b) => b,
            None => {
                // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
                unsafe { staging.destroy(&self.device) };
                return None;
            }
        };

        let result = (|| {
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let cmd = unsafe { self.alloc_cmd_buf() }?;
            // SAFETY: Vulkan instance/device and referenced child handles are live and satisfy spec preconditions.
            let rec_ok = unsafe {
                self.device
                    .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                    .is_ok()
                    && {
                        if let Some(qp) = self.query_pool {
                            self.device.cmd_reset_query_pool(cmd, qp, 0, 2);
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                qp,
                                0,
                            );
                        }
                        let region = [vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: copy_bytes,
                        }];
                        self.device
                            .cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &region);
                        if let Some(qp) = self.query_pool {
                            self.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                1,
                            );
                        }
                        self.device.end_command_buffer(cmd).is_ok()
                    }
            };
            let out = if rec_ok {
                // SAFETY: Command buffer is validly recorded and not in flight; queue and query pool belong to `self.device`.
                let (submits, secs, used_ts) = unsafe {
                    self.run_timed_loop(
                        cmd,
                        Duration::from_millis(120),
                        Duration::from_millis(600),
                        Duration::from_millis(1200),
                    )
                }?;
                let gbps = ((submits as f64) * (copy_bytes as f64) / secs / 1e9 * 10.0).round() / 10.0;
                Some((gbps, used_ts))
            } else {
                None
            };
            // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
            unsafe { self.free_cmd_buf(cmd) };
            out
        })();

        // SAFETY: All GPU work on this queue has completed (`queue_wait_idle`), and handles are destroyed in reverse dependency order.
        unsafe {
            let _ = self.device.queue_wait_idle(self.queue);
            dst.destroy(&self.device);
            staging.destroy(&self.device);
        }
        result
    }
}

/// Executes the full multi-stage headless Vulkan benchmark on the selected adapter, emitting
/// human-readable progress strings via `on_progress`. Returns `None` cleanly if Vulkan cannot
/// be loaded or no compute-capable adapter is available.
pub(crate) fn run_vulkan_benchmark(
    gpu_selector: Option<&str>,
    on_progress: &mut dyn FnMut(&str),
) -> Option<MeasuredGpuProbe> {
    on_progress("Initializing headless Vulkan benchmark…");
    let ctx = BenchCtx::create(gpu_selector)?;

    let total_stages = if ctx.rt_enabled { 5 } else { 4 };
    let mut stage_idx = 1u32;

    on_progress(&format!(
        "Stage {stage_idx}/{total_stages}: Clock warmup & sustained compute…"
    ));
    // SAFETY: BenchCtx owns a live Vulkan device, queue, and command pool for the duration of the stage.
    let (compute_gflops, ts_compute) = unsafe { ctx.stage_compute() }?;

    stage_idx += 1;
    let vram_mb_est = ((select_vram_bench_half_bytes(ctx.device_local_bytes) * 2) / (1024 * 1024)) as u32;
    on_progress(&format!(
        "Stage {stage_idx}/{total_stages}: True VRAM bandwidth ({vram_mb_est} MiB streaming)…"
    ));
    // SAFETY: BenchCtx owns a live Vulkan device, queue, and command pool for the duration of the stage.
    let (bandwidth_gbps, vram_bench_mb, ts_vram) = unsafe { ctx.stage_vram_bandwidth() }?;

    stage_idx += 1;
    on_progress(&format!(
        "Stage {stage_idx}/{total_stages}: Raster & anisotropic texture fillrate…"
    ));
    // SAFETY: BenchCtx owns a live Vulkan device, queue, and command pool for the duration of the stage.
    let (raster_gpix_s, ts_raster) = unsafe { ctx.stage_raster_fillrate() }.unwrap_or((0.0, true));

    let (rt_grays_s, ts_rt) = if ctx.rt_enabled {
        stage_idx += 1;
        on_progress(&format!(
            "Stage {stage_idx}/{total_stages}: Ray-tracing BVH traversal…"
        ));
        // SAFETY: BenchCtx owns a live Vulkan device, queue, and command pool for the duration of the stage.
        unsafe { ctx.stage_rt_traversal() }.unwrap_or((0.0, true))
    } else {
        (0.0, true)
    };

    stage_idx += 1;
    on_progress(&format!(
        "Stage {stage_idx}/{total_stages}: Host→GPU staging upload bandwidth…"
    ));
    // SAFETY: BenchCtx owns a live Vulkan device, queue, and command pool for the duration of the stage.
    let (upload_gbps, ts_upload) = unsafe { ctx.stage_host_upload() }.unwrap_or((0.0, true));

    Some(MeasuredGpuProbe {
        compute_gflops,
        bandwidth_gbps,
        raster_gpix_s,
        upload_gbps,
        rt_grays_s,
        vram_bench_mb,
        usable_vram_mb: ctx.usable_vram_mb,
        used_gpu_timestamps: ts_compute && ts_vram && ts_raster && ts_rt && ts_upload,
        rt_supported: ctx.rt_supported,
        vrs_supported: ctx.vrs_supported,
        measured: true,
        elapsed_ms: 0,
    })
}

/// Returns `true` when a normalized (trimmed, lowercase) `gpu_selector` matches either the
/// adapter's Vulkan device name or its `VK_EXT_pci_bus_info` address (`dddd:bb:dd.f` or `bb:dd.f`).
fn selector_matches_device(
    selector_norm: &str,
    device_name: &str,
    pci_bus: Option<(u32, u32, u32, u32)>,
) -> bool {
    let sel = selector_norm.trim().to_ascii_lowercase();
    if sel.is_empty() {
        return false;
    }
    let name_lower = device_name.to_ascii_lowercase();
    if name_lower == sel || name_lower.contains(sel.as_str()) {
        return true;
    }
    if let Some((domain, bus, device, function)) = pci_bus {
        let full = format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}");
        let short = format!("{bus:02x}:{device:02x}.{function:x}");
        if sel == full || sel == short {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_selector_matches_pci_bus_id_and_device_name_500() {
        let pci = Some((0u32, 0x0c, 0x00, 0));
        assert!(selector_matches_device(
            "0000:0c:00.0",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            pci,
        ));
        assert!(selector_matches_device(
            "0000:0C:00.0",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            pci,
        ));
        assert!(selector_matches_device(
            "0c:00.0",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            pci,
        ));
        assert!(selector_matches_device(
            "rx 6800",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            None,
        ));
        assert!(!selector_matches_device(
            "0000:03:00.0",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            pci,
        ));
        assert!(!selector_matches_device(
            "",
            "AMD Radeon RX 6800 (RADV NAVI21)",
            pci,
        ));
    }

    #[test]
    fn vram_bench_working_set_exceeds_llc_on_discrete_gpus_483() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        // 16 GiB / 8 GiB / 4 GiB discrete GPUs use 256 MiB src + 256 MiB dst = 512 MiB working set
        // (well above 128 MiB Infinity Cache / 96 MiB L2).
        assert_eq!(select_vram_bench_half_bytes(16 * GIB) * 2, 512 * MIB);
        assert_eq!(select_vram_bench_half_bytes(8 * GIB) * 2, 512 * MIB);
        assert_eq!(select_vram_bench_half_bytes(4 * GIB) * 2, 512 * MIB);
        // Smaller GPUs scale down safely without OOM.
        assert_eq!(select_vram_bench_half_bytes(2 * GIB) * 2, 256 * MIB);
        assert_eq!(select_vram_bench_half_bytes(GIB) * 2, 128 * MIB);
        assert_eq!(select_vram_bench_half_bytes(512 * MIB) * 2, 32 * MIB);
    }

    #[test]
    fn timestamp_delta_handles_wraparound_and_invalid_inputs_483() {
        // 1000 ticks at 10 ns/tick = 10 us = 1e-5 s.
        let secs = timestamp_delta_secs(100, 1100, 10.0, 64).unwrap();
        assert!((secs - 1e-5).abs() < 1e-12);

        // 36-bit timestamp wraparound.
        let max36 = (1u64 << 36) - 1;
        let wrap = timestamp_delta_secs(max36 - 9, 90, 1.0, 36).unwrap();
        assert!((wrap - 100e-9).abs() < 1e-15);

        // Invalid inputs return None cleanly.
        assert!(timestamp_delta_secs(100, 100, 10.0, 64).is_none());
        assert!(timestamp_delta_secs(100, 200, 0.0, 64).is_none());
        assert!(timestamp_delta_secs(100, 200, 10.0, 0).is_none());
        assert!(timestamp_delta_secs(100, 200, f32::NAN, 64).is_none());
    }

    #[test]
    fn disable_broken_windows_vk_layers_sets_default_and_preserves_override_508() {
        let mut applied: Option<(String, String)> = None;
        apply_disable_broken_windows_vk_layers_in(
            |_| None,
            |k, v| applied = Some((k.to_owned(), v.to_owned())),
        );
        assert_eq!(
            applied,
            Some((DISABLE_AMD_SWITCHABLE_LAYER_ENV.to_owned(), "1".to_owned()))
        );

        let mut overridden: Option<(String, String)> = None;
        apply_disable_broken_windows_vk_layers_in(
            |k| {
                assert_eq!(k, DISABLE_AMD_SWITCHABLE_LAYER_ENV);
                Some(std::ffi::OsString::from("0"))
            },
            |k, v| overridden = Some((k.to_owned(), v.to_owned())),
        );
        assert!(
            overridden.is_none(),
            "explicit user value `=0` must not be overwritten"
        );
    }
}

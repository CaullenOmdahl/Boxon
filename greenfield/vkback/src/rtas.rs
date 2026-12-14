//! Host hardware ray-tracing acceleration structure (`VK_KHR_acceleration_structure`) manager:
//! immutable BLAS deduplication/sharing, TLAS instance descriptor packing, scratch-buffer alignment,
//! overlapping-build UAV barriers, timeline-deferred destruction, and console BVH lifting helpers.

pub mod bvh_extract;
pub mod gpu_build;
pub mod live_build;
pub(crate) mod live_util;

use ash::vk;
use std::collections::HashMap;

/// Runtime gate for hardware ray-query / RTAS lifting (`VK_KHR_acceleration_structure` +
/// `VK_KHR_ray_query`), **opt-in since v0.9.0**: `BOXON_HW_RT=1` (or `VKB_HW_RT=1`) turns it on;
/// unset, `0`, or `BOXON_RT=0` runs the software BVH traversal path. This gate never touches the
/// title's ray tracing (`config_overlay::rt_enabled`, `BOXON_RT`), which stays on by default: the
/// software path still traces every ray, it only skips the RTAS builds and `OpRayQueryKHR`.
///
/// INVARIANT (v0.9.0 `BOXON_HW_RT` default): the default (`0`) must agree in every consumer that
/// keys on it: `vkshader::hw_rt_lift_enabled` (the translation fingerprint), `shader::apply_rt_env`
/// (`translate-dir` / `vk-store warm` child env), the launcher's `plan.env` and `WarmStamp`, and
/// `tools/run-env.sh`. Guarded by `hw_rt_default_is_off_and_opt_in_is_clean`.
pub fn hw_rt_enabled() -> bool {
    hw_rt_from(
        crate::config_overlay::rt_enabled(),
        crate::envc!("VKB_HW_RT").ok(),
        crate::envc!("BOXON_HW_RT").ok(),
    )
}

/// [`hw_rt_enabled`]'s decision from the title-RT gate and the two switches' values: an explicit
/// off in either wins, else an explicit on in either, else off. Pure, for testing.
fn hw_rt_from(rt_enabled: bool, vkb: Option<&str>, boxon: Option<&str>) -> bool {
    if !rt_enabled {
        return false;
    }
    let parsed = [vkb, boxon].map(|v| v.and_then(boxon_vkshader::emit::parse_hw_rt_switch));
    !parsed.contains(&Some(false)) && parsed.contains(&Some(true))
}

#[cfg(test)]
mod hw_rt_gate_tests {
    use super::hw_rt_from;

    #[test]
    fn hw_rt_default_is_off_and_opt_in_is_clean() {
        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): unset -> software BVH traversal.
        assert!(!hw_rt_from(true, None, None), "default is off");
        assert!(!hw_rt_from(true, Some("garbage"), Some("")), "unparsable values stay off");
        for on in ["1", "true", "On"] {
            assert!(hw_rt_from(true, None, Some(on)), "BOXON_HW_RT={on} opts in");
            assert!(hw_rt_from(true, Some(on), None), "VKB_HW_RT={on} opts in");
        }
        assert!(!hw_rt_from(true, Some("0"), Some("1")), "an explicit off wins");
        assert!(!hw_rt_from(true, Some("1"), Some("off")), "an explicit off wins");
        assert!(!hw_rt_from(false, None, Some("1")), "BOXON_RT=0 disables hardware RT too");
    }
}

/// Lookup key for immutable BLAS deduplication across draw/dispatch instances.
///
/// Static geometry with identical guest virtual address, byte span, and content hash shares a
/// single host `VkAccelerationStructureKHR` BLAS rather than rebuilding per TLAS instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlasKey {
    pub guest_va: u64,
    pub byte_len: u64,
    pub content_hash: u64,
    pub allow_update: bool,
}

/// Host BLAS allocation record tracked by [`RtasPool`].
#[derive(Clone, Copy, Debug)]
pub struct BlasEntry {
    pub accel: vk::AccelerationStructureKHR,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: u64,
    pub size_bytes: u64,
    pub immutable: bool,
    pub last_used_frame: u64,
}

/// Guest TLAS instance parameters lowered into `VkAccelerationStructureInstanceKHR`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TlasInstanceDesc {
    pub transform: [f32; 12],
    pub instance_custom_index: u32,
    pub mask: u8,
    pub sbt_record_offset: u32,
    pub flags: vk::GeometryInstanceFlagsKHR,
    pub blas_device_address: u64,
}

impl TlasInstanceDesc {
    /// Packs into Vulkan's 64-byte `VkAccelerationStructureInstanceKHR` layout.
    pub fn pack_vk_instance(&self) -> vk::AccelerationStructureInstanceKHR {
        vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: self.transform },
            instance_custom_index_and_mask: vk::Packed24_8::new(self.instance_custom_index & 0x00ff_ffff, self.mask),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                self.sbt_record_offset & 0x00ff_ffff,
                self.flags.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: self.blas_device_address,
            },
        }
    }
}

/// Returns a `VkMemoryBarrier2` synchronizing overlapping acceleration-structure scratch writes
/// against subsequent builds and ray-query shader reads (`COMPUTE_SHADER` / `FRAGMENT_SHADER`).
pub fn scratch_uav_barrier() -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
        .dst_access_mask(
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags2::SHADER_READ,
        )
}

/// Triangle vertex-stream descriptor used to populate a host Vulkan BLAS geometry build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlasBuildInput {
    pub vertex_device_addr: u64,
    pub vertex_count: u32,
    pub vertex_stride: u64,
    pub triangle_count: u32,
    pub allow_update: bool,
}

/// Builds a `VK_GEOMETRY_TYPE_TRIANGLES_KHR` (`R32G32B32_SFLOAT`, `OPAQUE`) geometry and build-range
/// pair for a bottom-level acceleration structure.
pub fn blas_triangle_geometry(
    input: &BlasBuildInput,
) -> (vk::AccelerationStructureGeometryKHR<'static>, vk::AccelerationStructureBuildRangeInfoKHR) {
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: input.vertex_device_addr,
        })
        .vertex_stride(input.vertex_stride)
        .max_vertex(input.vertex_count.saturating_sub(1))
        .index_type(vk::IndexType::NONE_KHR);
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
        .primitive_count(input.triangle_count);
    (geom, range)
}

/// Builds a `VK_GEOMETRY_TYPE_TRIANGLES_KHR` geometry and build-range pair from raw guest stream
/// parameters (vertex format/address/stride, optional index buffer, optional 3x4 transform matrix).
#[allow(clippy::too_many_arguments)]
pub(crate) fn blas_triangle_geometry_raw(
    vertex_format: vk::Format,
    vertex_device_addr: u64,
    vertex_stride: u64,
    vertex_count: u32,
    index_type: vk::IndexType,
    index_device_addr: u64,
    transform_device_addr: u64,
    triangle_count: u32,
    flags: vk::GeometryFlagsKHR,
) -> (vk::AccelerationStructureGeometryKHR<'static>, vk::AccelerationStructureBuildRangeInfoKHR) {
    let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vertex_format)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertex_device_addr,
        })
        .vertex_stride(vertex_stride)
        .max_vertex(vertex_count.saturating_sub(1))
        .index_type(index_type);
    if index_type != vk::IndexType::NONE_KHR {
        triangles = triangles.index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: index_device_addr,
        });
    }
    if transform_device_addr != 0 {
        triangles = triangles.transform_data(vk::DeviceOrHostAddressConstKHR {
            device_address: transform_device_addr,
        });
    }
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(flags)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
        .primitive_count(triangle_count);
    (geom, range)
}

/// Builds a `VK_GEOMETRY_TYPE_INSTANCES_KHR` geometry and build-range pair referencing an array of
/// `VkAccelerationStructureInstanceKHR` structs in device memory for a TLAS build.
pub fn tlas_instance_geometry(
    instance_buffer_addr: u64,
    instance_count: u32,
) -> (vk::AccelerationStructureGeometryKHR<'static>, vk::AccelerationStructureBuildRangeInfoKHR) {
    let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR {
            device_address: instance_buffer_addr,
        });
    let geom = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
        .primitive_count(instance_count);
    (geom, range)
}

/// Records `vkCmdBuildAccelerationStructuresKHR` on `cb` followed by `scratch_uav_barrier()` so
/// subsequent overlapping scratch builds and ray-query shader reads observe the finished AS writes.
///
/// # Safety
/// All Vulkan handles, device addresses (dst AS, scratch buffer, geometry/instance buffers), and
/// synchronization state inside `build_info` / `ranges` must be valid for `cb`'s queue.
pub unsafe fn record_as_build_with_barrier(
    dev: &ash::Device,
    accel_fn: &ash::khr::acceleration_structure::Device,
    cb: vk::CommandBuffer,
    build_info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    ranges: &[vk::AccelerationStructureBuildRangeInfoKHR],
) {
    let barrier = [scratch_uav_barrier()];
    let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
    unsafe {
        accel_fn.cmd_build_acceleration_structures(cb, std::slice::from_ref(build_info), &[ranges]);
        dev.cmd_pipeline_barrier2(cb, &dep);
    }
}

/// Cumulative RTAS pool counters for telemetry and frame inspection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtasStats {
    pub blas_hits: u64,
    pub blas_misses: u64,
    pub blas_evictions: u64,
    pub tlas_builds: u64,
    pub scratch_barriers: u64,
}

/// Active guest ray-tracing structure SRV slot binding recorded via `write_structure_view`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructureViewBinding {
    pub slot: u32,
    pub guest_va: u64,
    pub last_seen_frame: u64,
    pub tlas_device_address: u64,
}

/// Live telemetry collected from intercepted `XboxBvhBuilder.dll` calls (`bvh_hook`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtasHookTelemetry {
    pub tlas_builds: u64,
    pub blas_builds: u64,
    pub blas_rehydrates: u64,
    pub copies: u64,
    pub total_instances: u64,
    pub total_geoms: u64,
    pub total_tris: u64,
    pub seen_tlas_vas: Vec<u64>,
    pub seen_vf_if: Vec<(u32, u32)>,
}

/// Host pool managing immutable BLAS sharing, guest structure-view tracking, and timeline-deferred cleanup.
#[derive(Debug, Default)]
pub struct RtasPool {
    immutable_blas: HashMap<BlasKey, BlasEntry>,
    structure_views: HashMap<u32, StructureViewBinding>,
    guest_tlas: HashMap<u64, u64>,
    desc_layout: Option<(u64, u64, u32)>,
    slot_tlas: HashMap<u32, gpu_build::BuiltAs>,
    retired: Vec<(crate::state::TimelineEpoch, vk::AccelerationStructureKHR, vk::Buffer, vk::DeviceMemory)>,
    pub(crate) live: live_build::LiveRtasState,
    pub scratch_min_alignment: u64,
    pub stats: RtasStats,
    pub hook: RtasHookTelemetry,
}

impl RtasPool {
    pub fn new(scratch_min_alignment: u64) -> Self {
        Self {
            scratch_min_alignment: scratch_min_alignment.max(128),
            ..Self::default()
        }
    }

    /// Queries the physical device's minimum AS scratch offset alignment, clamped to at least 128 bytes.
    pub fn query_min_scratch_alignment(instance: &ash::Instance, phys: vk::PhysicalDevice) -> u64 {
        let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
        unsafe { instance.get_physical_device_properties2(phys, &mut p2) };
        u64::from(as_props.min_acceleration_structure_scratch_offset_alignment).max(128)
    }

    /// Records or clears an active guest ray-tracing structure SRV slot binding (`guest_va != 0`).
    pub fn register_structure_view(&mut self, slot: u32, guest_va: u64, frame: u64) {
        if guest_va == 0 {
            self.structure_views.remove(&slot);
        } else {
            let prev_tlas = self.structure_views.get(&slot).map_or(0, |b| b.tlas_device_address);
            self.structure_views.insert(
                slot,
                StructureViewBinding {
                    slot,
                    guest_va,
                    last_seen_frame: frame,
                    tlas_device_address: prev_tlas,
                },
            );
        }
    }

    /// Attempts to lift a committed guest BVH window (`mem_slice`) for `slot` into a live host
    /// Vulkan `TLAS`, caching any immutable BLAS and retiring superseded slot TLAS handles on
    /// `retire_timeline`.
    // reason: one lift step over the already-gathered RTAS context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_lift_guest_structure(
        &mut self,
        d: &crate::dev::Dev,
        accel_fn: &ash::khr::acceleration_structure::Device,
        slot: u32,
        guest_va: u64,
        mem_slice: &[u8],
        frame: u64,
        retire_timeline: u64,
    ) -> Option<u64> {
        if !hw_rt_enabled() || !d.ray_query.is_supported() || mem_slice.len() < 64 {
            return None;
        }
        let digest = blake3::hash(mem_slice);
        let content_hash = u64::from_le_bytes(digest.as_bytes()[..8].try_into().ok()?);
        let key = BlasKey {
            guest_va,
            byte_len: mem_slice.len() as u64,
            content_hash,
            allow_update: false,
        };
        let built = match unsafe {
            gpu_build::lift_console_bvh_to_tlas(d, accel_fn, self, key, mem_slice, 5, frame, retire_timeline)
        } {
            Ok(Some(tlas)) => tlas,
            _ => return None,
        };
        let addr = built.device_address;
        if let Some(old) = self.slot_tlas.insert(slot, built) {
            self.queue_retire(retire_timeline, old.accel, old.buffer, old.memory);
        }
        if let Some(binding) = self.structure_views.get_mut(&slot) {
            binding.tlas_device_address = addr;
        }
        Some(addr)
    }

    pub(crate) fn set_desc_layout(&mut self, boff: u64, dsz: u64, count: u32) {
        self.desc_layout = (dsz > 0 && count > 0).then_some((boff, dsz, count));
    }

    pub(crate) fn desc_layout(&self) -> Option<(u64, u64, u32)> {
        self.desc_layout
    }

    /// Associates `guest_va` with `tlas_device_address` and returns the structure-view slots
    /// bound to `guest_va` whose TLAS device address actually changed.
    pub(crate) fn register_guest_tlas(&mut self, guest_va: u64, tlas_device_address: u64) -> Vec<u32> {
        if guest_va == 0 || tlas_device_address == 0 {
            self.guest_tlas.remove(&guest_va);
            return Vec::new();
        }
        self.guest_tlas.insert(guest_va, tlas_device_address);
        let mut changed = Vec::new();
        for b in self.structure_views.values_mut() {
            if b.guest_va == guest_va && b.tlas_device_address != tlas_device_address {
                b.tlas_device_address = tlas_device_address;
                changed.push(b.slot);
            }
        }
        changed
    }

    pub(crate) fn clear_structure_view(&mut self, slot: u32) -> bool {
        self.structure_views.remove(&slot).is_some()
    }

    pub(crate) fn structure_views_map(&self) -> &HashMap<u32, StructureViewBinding> {
        &self.structure_views
    }

    pub(crate) fn replace_tlas_address(&mut self, old_da: u64, new_da: u64) -> Vec<u32> {
        if old_da == 0 || old_da == new_da {
            return Vec::new();
        }
        for da in self.guest_tlas.values_mut() {
            if *da == old_da {
                *da = new_da;
            }
        }
        let mut slots = Vec::new();
        for b in self.structure_views.values_mut() {
            if b.tlas_device_address == old_da {
                b.tlas_device_address = new_da;
                slots.push(b.slot);
            }
        }
        slots
    }

    pub(crate) fn slots_for_guest_tlas(&self, guest_va: u64) -> Vec<u32> {
        self.structure_views
            .values()
            .filter(|b| b.guest_va == guest_va)
            .map(|b| b.slot)
            .collect()
    }

    pub(crate) fn tlas_address_for(&self, guest_va: u64) -> Option<u64> {
        self.guest_tlas.get(&guest_va).copied()
    }

    pub fn note_build(&mut self, kind: u8, dst_va: u64, as_type: u32, num_descs: u32, _instances_va: u64, geoms: &[u8]) {
        for chunk in geoms.as_chunks::<56>().0.iter() {
            let index_fmt = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let vertex_fmt = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
            let index_count = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
            let vertex_count = u32::from_le_bytes(chunk[20..24].try_into().unwrap());
            let tris = if index_count > 0 { index_count / 3 } else { vertex_count / 3 };
            self.hook.total_tris += u64::from(tris);
            let pair = (vertex_fmt, index_fmt);
            if self.hook.seen_vf_if.len() < 16 && !self.hook.seen_vf_if.contains(&pair) {
                self.hook.seen_vf_if.push(pair);
            }
        }
        if as_type == 0 {
            self.hook.tlas_builds += 1;
            self.hook.total_instances += u64::from(num_descs);
            if dst_va != 0 && self.hook.seen_tlas_vas.len() < 16 && !self.hook.seen_tlas_vas.contains(&dst_va) {
                self.hook.seen_tlas_vas.push(dst_va);
            }
        } else if as_type == 1 {
            if kind == 1 {
                self.hook.blas_rehydrates += 1;
            } else {
                self.hook.blas_builds += 1;
            }
            self.hook.total_geoms += u64::from(num_descs);
        }
    }

    pub fn note_copy(&mut self, _dst_va: u64, _src_va: u64, _mode: u32) {
        self.hook.copies += 1;
    }

    pub fn telemetry_summary(&self) -> Option<String> {
        let h = &self.hook;
        let ls = &self.live.stats;
        if h.tlas_builds == 0 && h.blas_builds == 0 && h.blas_rehydrates == 0 && h.copies == 0 {
            return None;
        }
        Some(format!(
            "rtas hook: tlas={} (insts={}, vas={:x?}), blas={} (geoms={}, tris={}), rehydrate={}, copies={}, fmts(vf,if)={:?}; host blas={}/{} upd={} (skip fmt={} unmap={} oom={}), tlas={} (insts map={} unmap={} zero={}, skip_unmap={}, slots={})",
            h.tlas_builds,
            h.total_instances,
            h.seen_tlas_vas,
            h.blas_builds,
            h.total_geoms,
            h.total_tris,
            h.blas_rehydrates,
            h.copies,
            h.seen_vf_if,
            ls.host_blas_built,
            ls.host_blas_reused,
            ls.host_blas_updated,
            ls.host_blas_skipped_fmt,
            ls.host_blas_skipped_unmapped,
            ls.host_blas_skipped_oom,
            ls.host_tlas_built,
            ls.tlas_inst_mapped,
            ls.tlas_inst_unmapped,
            ls.tlas_inst_zero,
            ls.host_tlas_skipped_unmapped,
            ls.tlas_slots_updated,
        ))
    }

    /// Number of currently tracked non-null guest structure SRV slots.
    pub fn active_structure_views(&self) -> usize {
        self.structure_views.len()
    }

    /// Whether the active device has `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` enabled
    /// and runtime config permits hardware ray tracing.
    pub fn is_supported(dev: &crate::dev::Dev) -> bool {
        hw_rt_enabled() && dev.ray_query.is_supported()
    }

    /// Aligns a scratch allocation `size` up to `alignment` (power of two, minimum 1).
    pub fn align_scratch(size: u64, alignment: u64) -> u64 {
        let align = alignment.max(1);
        let mask = align - 1;
        debug_assert!(align.is_power_of_two(), "scratch alignment must be a power of two");
        (size + mask) & !mask
    }

    /// Looks up a cached immutable BLAS device address, refreshing `last_used_frame` on hit.
    /// Updatable BLAS requests (`allow_update == true`) always miss the shared immutable cache.
    pub fn lookup_immutable(&mut self, key: BlasKey, frame: u64) -> Option<u64> {
        if key.allow_update {
            self.stats.blas_misses += 1;
            return None;
        }
        if let Some(entry) = self.immutable_blas.get_mut(&key) {
            entry.last_used_frame = frame;
            self.stats.blas_hits += 1;
            Some(entry.device_address)
        } else {
            self.stats.blas_misses += 1;
            None
        }
    }

    /// Inserts an immutable BLAS entry into the deduplication table. Ignored for updatable BLAS.
    pub fn insert_immutable(&mut self, key: BlasKey, entry: BlasEntry) {
        if key.allow_update || !entry.immutable {
            return;
        }
        self.immutable_blas.insert(key, entry);
    }

    /// Number of currently cached immutable BLAS entries.
    pub fn cached_blas_count(&self) -> usize {
        self.immutable_blas.len()
    }

    /// Evicts cached immutable BLAS entries unused for more than `max_age_frames` and queues their
    /// handles for deferred timeline destruction at `retire_timeline`.
    pub fn evict_stale(&mut self, current_frame: u64, max_age_frames: u64, retire_timeline: u64) -> Vec<BlasEntry> {
        let mut stale_keys = Vec::new();
        for (&k, v) in &self.immutable_blas {
            if current_frame.saturating_sub(v.last_used_frame) > max_age_frames {
                stale_keys.push(k);
            }
        }
        let mut evicted = Vec::with_capacity(stale_keys.len());
        for k in stale_keys {
            if let Some(entry) = self.immutable_blas.remove(&k) {
                self.retired.push((crate::state::TimelineEpoch::gfx_only(retire_timeline), entry.accel, entry.buffer, entry.memory));
                self.stats.blas_evictions += 1;
                evicted.push(entry);
            }
        }
        evicted
    }

    /// Queues an ad-hoc/per-frame acceleration structure for destruction once `completed.gfx >= retire_timeline`.
    pub fn queue_retire(
        &mut self,
        retire_timeline: u64,
        accel: vk::AccelerationStructureKHR,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) {
        self.queue_retire_epoch(crate::state::TimelineEpoch::gfx_only(retire_timeline), accel, buffer, memory);
    }

    /// Queues an ad-hoc/per-frame acceleration structure (e.g. superseded TLAS or dynamic BLAS)
    /// for destruction once `completed` reaches `retire_epoch` (`#264`).
    pub(crate) fn queue_retire_epoch(
        &mut self,
        retire_epoch: crate::state::TimelineEpoch,
        accel: vk::AccelerationStructureKHR,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) {
        self.retired.push((retire_epoch, accel, buffer, memory));
    }

    /// Destroys all retired acceleration structures whose `(gfx, comp)` timeline epoch has completed.
    ///
    /// # Safety
    /// Caller must ensure both timelines in `completed` have genuinely completed on the GPU.
    pub(crate) unsafe fn destroy_retired(
        &mut self,
        dev: &ash::Device,
        accel_fn: &ash::khr::acceleration_structure::Device,
        completed: crate::state::TimelineEpoch,
    ) {
        let mut remaining = Vec::new();
        for item in self.retired.drain(..) {
            if item.0.is_reached(completed) {
                unsafe {
                    if item.1 != vk::AccelerationStructureKHR::null() {
                        accel_fn.destroy_acceleration_structure(item.1, None);
                    }
                    if item.2 != vk::Buffer::null() {
                        dev.destroy_buffer(item.2, None);
                    }
                    if item.3 != vk::DeviceMemory::null() {
                        dev.free_memory(item.3, None);
                    }
                }
            } else {
                remaining.push(item);
            }
        }
        self.retired = remaining;
    }

    /// Destroys all cached immutable BLAS entries and pending retired handles on backend shutdown.
    ///
    /// # Safety
    /// Device must already be idle (`wait_gpu` completed) before calling.
    pub unsafe fn destroy_all(
        &mut self,
        dev: &ash::Device,
        accel_fn: &ash::khr::acceleration_structure::Device,
    ) {
        for (_, tlas) in self.slot_tlas.drain() {
            unsafe { tlas.destroy(dev, accel_fn) };
        }
        for (_, entry) in self.immutable_blas.drain() {
            unsafe {
                if entry.accel != vk::AccelerationStructureKHR::null() {
                    accel_fn.destroy_acceleration_structure(entry.accel, None);
                }
                if entry.buffer != vk::Buffer::null() {
                    dev.destroy_buffer(entry.buffer, None);
                }
                if entry.memory != vk::DeviceMemory::null() {
                    dev.free_memory(entry.memory, None);
                }
            }
        }
        unsafe { self.live.destroy_all(dev, accel_fn) };
        unsafe { self.destroy_retired(dev, accel_fn, crate::state::TimelineEpoch::MAX) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry(addr: u64, frame: u64, immutable: bool) -> BlasEntry {
        BlasEntry {
            accel: vk::AccelerationStructureKHR::null(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            device_address: addr,
            size_bytes: 4096,
            immutable,
            last_used_frame: frame,
        }
    }

    #[test]
    fn immutable_blas_cache_shares_and_skips_updatable() {
        let mut pool = RtasPool::new(256);
        let static_key = BlasKey {
            guest_va: 0x8000_1000,
            byte_len: 16_384,
            content_hash: 0xdead_beef_cafe_babe,
            allow_update: false,
        };
        assert_eq!(pool.lookup_immutable(static_key, 1), None);
        pool.insert_immutable(static_key, dummy_entry(0x1000_0000, 1, true));
        assert_eq!(pool.lookup_immutable(static_key, 5), Some(0x1000_0000));
        assert_eq!(pool.stats.blas_hits, 1);
        assert_eq!(pool.stats.blas_misses, 1);

        let dynamic_key = BlasKey { allow_update: true, ..static_key };
        pool.insert_immutable(dynamic_key, dummy_entry(0x2000_0000, 5, true));
        assert_eq!(pool.lookup_immutable(dynamic_key, 6), None);
        assert_eq!(pool.cached_blas_count(), 1);
    }

    #[test]
    fn evict_stale_retires_old_entries_only() {
        let mut pool = RtasPool::new(256);
        let k_old = BlasKey { guest_va: 0x1000, byte_len: 64, content_hash: 1, allow_update: false };
        let k_fresh = BlasKey { guest_va: 0x2000, byte_len: 64, content_hash: 2, allow_update: false };
        pool.insert_immutable(k_old, dummy_entry(0x1110, 10, true));
        pool.insert_immutable(k_fresh, dummy_entry(0x2220, 95, true));

        let evicted = pool.evict_stale(100, 30, 42);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].device_address, 0x1110);
        assert_eq!(pool.cached_blas_count(), 1);
        assert_eq!(pool.retired.len(), 1);
        assert_eq!(pool.retired[0].0, crate::state::TimelineEpoch::gfx_only(42));
        assert_eq!(pool.stats.blas_evictions, 1);
    }

    #[test]
    fn scratch_uav_barrier_synchronizes_overlapping_builds() {
        let barrier = scratch_uav_barrier();
        assert!(barrier.src_stage_mask.contains(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR));
        assert!(barrier.src_access_mask.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR));
        assert!(barrier.dst_stage_mask.contains(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR));
        assert!(barrier.dst_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(barrier.dst_access_mask.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR));
        assert!(barrier.dst_access_mask.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR));
    }

    #[test]
    fn tlas_instance_packing_encodes_custom_index_and_mask() {
        let desc = TlasInstanceDesc {
            transform: [
                1.0, 0.0, 0.0, 10.0,
                0.0, 1.0, 0.0, 20.0,
                0.0, 0.0, 1.0, 30.0,
            ],
            instance_custom_index: 0x12_3456,
            mask: 0xFF,
            sbt_record_offset: 3,
            flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
            blas_device_address: 0x4000_8000,
        };
        let packed = desc.pack_vk_instance();
        assert_eq!(packed.transform.matrix[3], 10.0);
        assert_eq!(unsafe { packed.acceleration_structure_reference.device_handle }, 0x4000_8000);
        assert_eq!(packed.instance_custom_index_and_mask.low_24(), 0x12_3456);
        assert_eq!(packed.instance_custom_index_and_mask.high_8(), 0xff);
        assert_eq!(packed.instance_shader_binding_table_record_offset_and_flags.low_24(), 3);
        assert_eq!(
            packed.instance_shader_binding_table_record_offset_and_flags.high_8(),
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8
        );
    }

    #[test]
    fn align_scratch_handles_power_of_two_and_zero() {
        assert_eq!(RtasPool::align_scratch(0, 256), 0);
        assert_eq!(RtasPool::align_scratch(1, 256), 256);
        assert_eq!(RtasPool::align_scratch(256, 256), 256);
        assert_eq!(RtasPool::align_scratch(257, 128), 384);
    }

    #[test]
    fn blas_and_tlas_geometry_descriptors_match_vulkan_spec() {
        let blas_in = BlasBuildInput {
            vertex_device_addr: 0x8000_0000,
            vertex_count: 150,
            vertex_stride: 12,
            triangle_count: 50,
            allow_update: false,
        };
        let (b_geom, b_range) = blas_triangle_geometry(&blas_in);
        assert_eq!(b_geom.geometry_type, vk::GeometryTypeKHR::TRIANGLES);
        assert_eq!(b_geom.flags, vk::GeometryFlagsKHR::OPAQUE);
        assert_eq!(b_range.primitive_count, 50);
        unsafe {
            assert_eq!(b_geom.geometry.triangles.vertex_format, vk::Format::R32G32B32_SFLOAT);
            assert_eq!(b_geom.geometry.triangles.vertex_stride, 12);
            assert_eq!(b_geom.geometry.triangles.max_vertex, 149);
            assert_eq!(b_geom.geometry.triangles.vertex_data.device_address, 0x8000_0000);
        }

        let (t_geom, t_range) = tlas_instance_geometry(0x9000_0000, 12);
        assert_eq!(t_geom.geometry_type, vk::GeometryTypeKHR::INSTANCES);
        assert_eq!(t_range.primitive_count, 12);
        unsafe {
            assert_eq!(t_geom.geometry.instances.array_of_pointers, vk::FALSE);
            assert_eq!(t_geom.geometry.instances.data.device_address, 0x9000_0000);
        }
    }

    #[test]
    fn structure_view_tracking_registers_updates_and_clears() {
        let mut pool = RtasPool::new(256);
        assert_eq!(pool.active_structure_views(), 0);
        pool.register_structure_view(42, 0xd_605a_9300, 10);
        pool.register_structure_view(43, 0xd_5f60_f700, 10);
        assert_eq!(pool.active_structure_views(), 2);
        pool.register_structure_view(42, 0xd_7000_0000, 12);
        assert_eq!(pool.active_structure_views(), 2);
        pool.register_structure_view(42, 0, 13);
        assert_eq!(pool.active_structure_views(), 1);
        assert!(pool.clear_structure_view(43));
        assert!(!pool.clear_structure_view(43));
        assert_eq!(pool.active_structure_views(), 0);
    }

    #[test]
    fn guest_tlas_and_desc_layout_roundtrip() {
        let mut pool = RtasPool::new(256);
        assert_eq!(pool.desc_layout(), None);
        pool.set_desc_layout(0x4000, 16, 4096);
        assert_eq!(pool.desc_layout(), Some((0x4000, 16, 4096)));

        assert_eq!(pool.tlas_address_for(0xdead_beef), None);
        assert!(pool.register_guest_tlas(0xdead_beef, 0x1_0000_0000).is_empty());
        assert_eq!(pool.tlas_address_for(0xdead_beef), Some(0x1_0000_0000));
        pool.register_structure_view(7, 0xdead_beef, 1);
        assert_eq!(pool.slots_for_guest_tlas(0xdead_beef), vec![7]);
        assert_eq!(pool.register_guest_tlas(0xdead_beef, 0x1_0000_0000), vec![7]);
        assert_eq!(pool.register_guest_tlas(0xdead_beef, 0x1_0000_0000), Vec::<u32>::new());
        assert_eq!(pool.register_guest_tlas(0xdead_beef, 0x2_0000_0000), vec![7]);
        assert!(pool.register_guest_tlas(0xdead_beef, 0).is_empty());
        assert_eq!(pool.tlas_address_for(0xdead_beef), None);
    }

    #[test]
    fn hook_telemetry_tracks_tlas_blas_rehydrate_and_copy() {
        let mut pool = RtasPool::new(256);
        assert!(pool.telemetry_summary().is_none());

        pool.note_build(0, 0xda1f_a9a00, 0, 128, 0xdead_0000, &[]);
        let mut geom = [0u8; 56];
        geom[8..12].copy_from_slice(&57u32.to_le_bytes());
        geom[12..16].copy_from_slice(&6u32.to_le_bytes());
        geom[16..20].copy_from_slice(&300u32.to_le_bytes());
        geom[20..24].copy_from_slice(&120u32.to_le_bytes());
        pool.note_build(0, 0x8000_0000, 1, 1, 0, &geom);
        pool.note_build(1, 0x8000_1000, 1, 2, 0, &[]);
        pool.note_copy(0x9000_0000, 0xda1f_a9a00, 0);

        assert_eq!(pool.hook.tlas_builds, 1);
        assert_eq!(pool.hook.total_instances, 128);
        assert_eq!(pool.hook.blas_builds, 1);
        assert_eq!(pool.hook.blas_rehydrates, 1);
        assert_eq!(pool.hook.total_geoms, 3);
        assert_eq!(pool.hook.total_tris, 100);
        assert_eq!(pool.hook.copies, 1);
        assert_eq!(pool.hook.seen_tlas_vas, vec![0xda1f_a9a00]);
        assert_eq!(pool.hook.seen_vf_if, vec![(6, 57)]);
        let line = pool.telemetry_summary().unwrap();
        assert!(line.contains("rtas hook: tlas=1 (insts=128"));
        assert!(line.contains("blas=1 (geoms=3, tris=100), rehydrate=1, copies=1"));
    }
}

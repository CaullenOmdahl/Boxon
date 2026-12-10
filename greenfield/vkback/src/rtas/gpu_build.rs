//! Vulkan GPU acceleration-structure builders (`VK_KHR_acceleration_structure`) turning
//! extracted console BVH triangle meshes into host BLAS/TLAS objects and verifying inline
//! hardware `VK_KHR_ray_query` execution.

use crate::dev::Dev;
use crate::rtas::bvh_extract::{BVH_MAX_NODES_DEFAULT, extract_console_bvh};
use crate::rtas::{
    BlasEntry, BlasKey, RtasPool, TlasInstanceDesc, blas_triangle_geometry,
    record_as_build_with_barrier, tlas_instance_geometry,
};
use ash::vk;

/// Owning GPU handle bundle returned by [`build_blas_from_triangles`] / [`build_tlas_from_instances`].
#[derive(Clone, Copy, Debug)]
pub struct BuiltAs {
    pub accel: vk::AccelerationStructureKHR,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: u64,
    pub size_bytes: u64,
}

impl BuiltAs {
    /// Destroys the Vulkan acceleration structure and frees its backing buffer/memory.
    ///
    /// # Safety
    /// GPU work referencing this acceleration structure must have completed.
    pub unsafe fn destroy(self, dev: &ash::Device, accel_fn: &ash::khr::acceleration_structure::Device) {
        unsafe {
            if self.accel != vk::AccelerationStructureKHR::null() {
                accel_fn.destroy_acceleration_structure(self.accel, None);
            }
            if self.buffer != vk::Buffer::null() {
                dev.destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                dev.free_memory(self.memory, None);
            }
        }
    }
}

/// Allocates and builds a static/updatable bottom-level acceleration structure (`BLAS`) on `d`
/// from flat object-space triangle vertices (`[[f32; 3]; 3]`).
///
/// # Safety
/// `d` and `accel_fn` must come from the same active logical device with
/// `VK_KHR_acceleration_structure` enabled.
pub unsafe fn build_blas_from_triangles(
    d: &Dev,
    accel_fn: &ash::khr::acceleration_structure::Device,
    scratch_align: u64,
    triangles: &[[[f32; 3]; 3]],
    allow_update: bool,
) -> Result<BuiltAs, String> {
    if triangles.is_empty() {
        return Err("cannot build BLAS from 0 triangles".into());
    }
    let vert_count = triangles.len() * 3;
    let byte_len = (vert_count * std::mem::size_of::<[f32; 3]>()) as u64;
    let vbuf = d.buffer(
        byte_len,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        true,
    )?;
    // SAFETY: `vbuf.ptr` is host-visible and mapped for `byte_len` bytes.
    unsafe {
        let mut dst = std::slice::from_raw_parts_mut(vbuf.ptr as *mut [f32; 3], vert_count);
        let mut out_i = 0;
        for tri in triangles {
            dst[out_i] = tri[0];
            dst[out_i + 1] = tri[1];
            dst[out_i + 2] = tri[2];
            out_i += 3;
        }
        let _ = &mut dst;
    }

    let (geom, range) = blas_triangle_geometry(&crate::rtas::BlasBuildInput {
        vertex_device_addr: vbuf.addr,
        vertex_count: vert_count as u32,
        vertex_stride: std::mem::size_of::<[f32; 3]>() as u64,
        triangle_count: triangles.len() as u32,
        allow_update,
    });
    let flags = if allow_update {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
    } else {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
    };

    let build_result = unsafe {
        build_as_common(
            d,
            accel_fn,
            scratch_align,
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            flags,
            geom,
            range,
        )
    };
    d.free_buf(vbuf);
    build_result
}

/// Allocates and builds a top-level acceleration structure (`TLAS`) on `d` referencing one or more
/// `TlasInstanceDesc` descriptors.
///
/// # Safety
/// `d`, `accel_fn`, and every `blas_device_address` inside `instances` must be valid on `d`'s
/// device, and all referenced BLAS builds must already be visible to `ACCELERATION_STRUCTURE_BUILD_KHR`.
pub unsafe fn build_tlas_from_instances(
    d: &Dev,
    accel_fn: &ash::khr::acceleration_structure::Device,
    scratch_align: u64,
    instances: &[TlasInstanceDesc],
) -> Result<BuiltAs, String> {
    if instances.is_empty() {
        return Err("cannot build TLAS from 0 instances".into());
    }
    let elem_bytes = std::mem::size_of::<vk::AccelerationStructureInstanceKHR>();
    let byte_len = (instances.len() * elem_bytes) as u64;
    let ibuf = d.buffer(
        byte_len,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        true,
    )?;
    // SAFETY: `ibuf.ptr` is host-visible and mapped for `byte_len` bytes.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(
            ibuf.ptr as *mut vk::AccelerationStructureInstanceKHR,
            instances.len(),
        );
        for (idx, desc) in instances.iter().enumerate() {
            dst[idx] = desc.pack_vk_instance();
        }
    }

    let (geom, range) = tlas_instance_geometry(ibuf.addr, instances.len() as u32);
    let build_result = unsafe {
        build_as_common(
            d,
            accel_fn,
            scratch_align,
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE,
            geom,
            range,
        )
    };
    d.free_buf(ibuf);
    build_result
}

unsafe fn build_as_common(
    d: &Dev,
    accel_fn: &ash::khr::acceleration_structure::Device,
    scratch_align: u64,
    ty: vk::AccelerationStructureTypeKHR,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    geom: vk::AccelerationStructureGeometryKHR<'static>,
    range: vk::AccelerationStructureBuildRangeInfoKHR,
) -> Result<BuiltAs, String> {
    let geoms = [geom];
    let mut size_query = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(ty)
        .flags(flags)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geoms);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        accel_fn.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &size_query,
            &[range.primitive_count],
            &mut sizes,
        );
    }

    let as_buf = d.buffer(
        sizes.acceleration_structure_size.max(256),
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        false,
    )?;
    let align = scratch_align.max(128);
    let scratch = match d.buffer(
        sizes.build_scratch_size.max(256) + align,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        false,
    ) {
        Ok(b) => b,
        Err(e) => {
            d.free_buf(as_buf);
            return Err(e);
        }
    };
    let scratch_addr = RtasPool::align_scratch(scratch.addr, align);

    let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(as_buf.buf)
        .size(sizes.acceleration_structure_size)
        .ty(ty);
    let accel = match unsafe { accel_fn.create_acceleration_structure(&as_ci, None) } {
        Ok(a) => a,
        Err(e) => {
            d.free_buf(scratch);
            d.free_buf(as_buf);
            return Err(format!("create_acceleration_structure: {e}"));
        }
    };

    size_query = size_query
        .dst_acceleration_structure(accel)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_addr,
        });
    let ranges = [range];
    let submit_res = d.one_shot(|cb| unsafe {
        record_as_build_with_barrier(&d.dev, accel_fn, cb, &size_query, &ranges);
    });
    d.free_buf(scratch);
    if let Err(e) = submit_res {
        unsafe { accel_fn.destroy_acceleration_structure(accel, None) };
        d.free_buf(as_buf);
        return Err(e);
    }

    let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
        .acceleration_structure(accel);
    let device_address = unsafe { accel_fn.get_acceleration_structure_device_address(&addr_info) };

    Ok(BuiltAs {
        accel,
        buffer: as_buf.buf,
        memory: as_buf.mem,
        device_address,
        size_bytes: sizes.acceleration_structure_size,
    })
}

/// Lifts a console BVH byte slice (`mem`, `root_ptr`) through [`extract_console_bvh`] and [`RtasPool`]
/// into a host Vulkan `TLAS`, reusing cached immutable BLAS instances on hits. Returns `Ok(None)`
/// when the console BVH contains no extractable finite triangles.
///
/// # Safety
/// `d` and `accel_fn` must belong to the same initialized device.
// reason: one lift step over the already-gathered RTAS context.
#[allow(clippy::too_many_arguments)]
pub unsafe fn lift_console_bvh_to_tlas(
    d: &Dev,
    accel_fn: &ash::khr::acceleration_structure::Device,
    pool: &mut RtasPool,
    key: BlasKey,
    mem: &[u8],
    root_ptr: u32,
    frame: u64,
    retire_timeline: u64,
) -> Result<Option<BuiltAs>, String> {
    let align = pool.scratch_min_alignment;
    let blas_addr = if let Some(cached) = pool.lookup_immutable(key, frame) {
        cached
    } else {
        let extracted = extract_console_bvh(mem, root_ptr, BVH_MAX_NODES_DEFAULT);
        if extracted.triangles.is_empty() {
            return Ok(None);
        }
        let blas = unsafe {
            build_blas_from_triangles(d, accel_fn, align, &extracted.triangles, key.allow_update)?
        };
        let addr = blas.device_address;
        if key.allow_update {
            pool.queue_retire(retire_timeline, blas.accel, blas.buffer, blas.memory);
        } else {
            pool.insert_immutable(
                key,
                BlasEntry {
                    accel: blas.accel,
                    buffer: blas.buffer,
                    memory: blas.memory,
                    device_address: addr,
                    size_bytes: blas.size_bytes,
                    immutable: true,
                    last_used_frame: frame,
                },
            );
        }
        addr
    };

    let inst = TlasInstanceDesc {
        transform: [
            1.0, 0.0, 0.0, 0.0, // row 0
            0.0, 1.0, 0.0, 0.0, // row 1
            0.0, 0.0, 1.0, 0.0, // row 2
        ],
        instance_custom_index: 0,
        mask: 0xff,
        sbt_record_offset: 0,
        flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE,
        blas_device_address: blas_addr,
    };
    let tlas = unsafe { build_tlas_from_instances(d, accel_fn, align, &[inst])? };
    pool.stats.tlas_builds += 1;
    pool.stats.scratch_barriers += 1;
    Ok(Some(tlas))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtas::bvh_extract::BVH_NONE;

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_vertex(buf: &mut [u8], base: usize, slot: usize, v: [f32; 3]) {
        for (c, &val) in v.iter().enumerate() {
            write_u32(buf, base + (slot * 3 + c) * 4, val.to_bits());
        }
    }

    fn build_synthetic_console_bvh_at_z2() -> (Vec<u8>, u32) {
        // block 0..2 (128B): kind-5 32-bit box node pointing to triangle leaf @ block 2 (kind 0).
        // block 2    (64B):  triangle leaf at z = 2.0 covering origin (0, 0).
        let mut mem = vec![0u8; 64 * 3];
        let root_ptr = 5u32; // block 0, kind 5
        let tri_ptr = 2u32 << 3; // block 2, kind 0

        write_u32(&mut mem, 0, tri_ptr);
        write_u32(&mut mem, 4, BVH_NONE);
        write_u32(&mut mem, 8, BVH_NONE);
        write_u32(&mut mem, 12, BVH_NONE);

        write_vertex(&mut mem, 2 * 64, 0, [-1.0, -1.0, 2.0]);
        write_vertex(&mut mem, 2 * 64, 1, [1.0, -1.0, 2.0]);
        write_vertex(&mut mem, 2 * 64, 2, [0.0, 1.0, 2.0]);
        write_u32(&mut mem, 2 * 64 + 60, 0x0909_0909);
        (mem, root_ptr)
    }

    fn compile_ray_query_test_spirv() -> Vec<u32> {
        let src = r#"
#version 460
#extension GL_EXT_ray_query : require

layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;

struct RayResult {
    uint status;
    float t;
    float u;
    float v;
};

layout(std430, set = 0, binding = 1) writeonly buffer OutBuf {
    RayResult results[3];
};

void trace_one(uint idx, vec3 origin, vec3 dir) {
    // Finite + bounds guard mirroring vkshader/src/emit/rayquery.rs
    if (any(isnan(origin)) || any(isinf(origin)) || any(isnan(dir)) || any(isinf(dir)) || dot(dir, dir) == 0.0) {
        results[idx] = RayResult(0u, 10.0, 0.0, 0.0);
        return;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, u_tlas, gl_RayFlagsOpaqueEXT, 0xFFu, origin, 0.0, dir, 10.0);
    uint steps = 0u;
    while (rayQueryProceedEXT(rq)) {
        steps += 1u;
        if (steps >= 4096u) {
            rayQueryTerminateEXT(rq);
            break;
        }
    }
    uint st = rayQueryGetIntersectionTypeEXT(rq, true);
    if (st != gl_RayQueryCommittedIntersectionNoneEXT) {
        float t = rayQueryGetIntersectionTEXT(rq, true);
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        results[idx] = RayResult(1u, t, bary.x, bary.y);
    } else {
        results[idx] = RayResult(0u, 10.0, 0.0, 0.0);
    }
}

void main() {
    trace_one(0u, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0));
    trace_one(1u, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0));
    float zero = 0.0;
    float nan_val = zero / zero;
    trace_one(2u, vec3(nan_val, 0.0, 0.0), vec3(0.0, 0.0, 1.0));
}
"#;
        let tmp = std::env::temp_dir().join(format!("vkback_rq_test_{}.comp", std::process::id()));
        let spv = std::env::temp_dir().join(format!("vkback_rq_test_{}.spv", std::process::id()));
        std::fs::write(&tmp, src).expect("write temp glsl");
        let out = std::process::Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-o"])
            .arg(&spv)
            .arg(&tmp)
            .output()
            .expect("invoke glslc");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "glslc failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&spv).expect("read compiled spv");
        let _ = std::fs::remove_file(&spv);
        bytes
            .as_chunks::<4>().0.iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    struct GpuRayResult {
        status: u32,
        t: f32,
        u: f32,
        v: f32,
    }

    #[test]
    #[ignore = "GPU"]
    fn gpu_radv_blas_tlas_and_ray_query_end_to_end() {
        let d = Dev::new().expect("Dev::new on host GPU");
        assert!(
            RtasPool::is_supported(&d),
            "expected VK_KHR_ray_query + VK_KHR_acceleration_structure support on host GPU ({}): {:?}",
            d.name,
            d.ray_query.check()
        );
        let accel_fn = ash::khr::acceleration_structure::Device::new(&d.instance, &d.dev);
        let align = RtasPool::query_min_scratch_alignment(&d.instance, d.phys);
        let mut pool = RtasPool::new(align);

        let (mem, root_ptr) = build_synthetic_console_bvh_at_z2();
        let key = BlasKey {
            guest_va: 0x1_0000_0000,
            byte_len: mem.len() as u64,
            content_hash: 0x5555_aaaa_1234_5678,
            allow_update: false,
        };

        // First lift: builds immutable BLAS + TLAS.
        let tlas1 = unsafe {
            lift_console_bvh_to_tlas(&d, &accel_fn, &mut pool, key, &mem, root_ptr, 1, 1)
                .expect("lift #1 succeeds")
                .expect("lift #1 produced TLAS")
        };
        assert_ne!(tlas1.device_address, 0);
        assert_eq!(pool.cached_blas_count(), 1);
        assert_eq!(pool.stats.blas_misses, 1);
        assert_eq!(pool.stats.blas_hits, 0);

        // Second lift: reuses cached immutable BLAS, rebuilds TLAS.
        let tlas2 = unsafe {
            lift_console_bvh_to_tlas(&d, &accel_fn, &mut pool, key, &mem, root_ptr, 2, 2)
                .expect("lift #2 succeeds")
                .expect("lift #2 produced TLAS")
        };
        assert_eq!(pool.cached_blas_count(), 1);
        assert_eq!(pool.stats.blas_misses, 1);
        assert_eq!(pool.stats.blas_hits, 1);
        unsafe { tlas1.destroy(&d.dev, &accel_fn) };

        // Dispatch live GL_EXT_ray_query compute shader against `tlas2`.
        let spv = compile_ray_query_test_spirv();
        let out_bytes = (std::mem::size_of::<GpuRayResult>() * 3) as u64;
        let out_buf = d
            .buffer(out_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)
            .expect("out buffer");
        unsafe { std::ptr::write_bytes(out_buf.ptr, 0, out_bytes as usize) };

        unsafe {
            let shader = d
                .dev
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None)
                .expect("shader module");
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
            let dsl = d
                .dev
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .expect("dsl");
            let pipe_layout = d
                .dev
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]),
                    None,
                )
                .expect("pipeline layout");
            let entry = std::ffi::CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(&entry);
            let cp_ci = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipe_layout);
            let pipe = d
                .dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_ci], None)
                .expect("compute pipeline")[0];

            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 1,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                },
            ];
            let dp = d
                .dev
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .expect("descriptor pool");
            let dset = d
                .dev
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(dp)
                        .set_layouts(&[dsl]),
                )
                .expect("allocate descriptor set")[0];

            let as_handles = [tlas2.accel];
            let mut write_as = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&as_handles);
            let w0 = vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .push_next(&mut write_as);
            let buf_info = [vk::DescriptorBufferInfo::default()
                .buffer(out_buf.buf)
                .offset(0)
                .range(out_bytes)];
            let w1 = vk::WriteDescriptorSet::default()
                .dst_set(dset)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&buf_info);
            d.dev.update_descriptor_sets(&[w0, w1], &[]);

            d.one_shot(|cb| {
                d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe_layout,
                    0,
                    &[dset],
                    &[],
                );
                d.dev.cmd_dispatch(cb, 1, 1, 1);
            })
            .expect("one_shot ray query dispatch");

            let got = std::slice::from_raw_parts(out_buf.ptr as *const GpuRayResult, 3);
            assert_eq!(got[0].status, 1, "expected triangle hit for ray 0: {got:?}");
            assert!((got[0].t - 2.0).abs() < 1e-3, "expected hit distance t=2.0: {got:?}");
            assert_eq!(got[1].status, 0, "expected miss for backward ray 1: {got:?}");
            assert_eq!(got[2].status, 0, "expected NaN-guarded miss for ray 2: {got:?}");

            d.dev.destroy_descriptor_pool(dp, None);
            d.dev.destroy_pipeline(pipe, None);
            d.dev.destroy_pipeline_layout(pipe_layout, None);
            d.dev.destroy_descriptor_set_layout(dsl, None);
            d.dev.destroy_shader_module(shader, None);
            d.free_buf(out_buf);
            tlas2.destroy(&d.dev, &accel_fn);
            pool.destroy_all(&d.dev, &accel_fn);
        }
    }

    fn compile_dbuf_ray_query_test_spirv(use_const0: bool, use_nonuniform: bool) -> Vec<u32> {
        let idx_expr = if use_const0 {
            "0u"
        } else if use_nonuniform {
            "nonuniformEXT(as_slot)"
        } else {
            "as_slot"
        };
        let src = format!(r#"
#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 1) in;
layout(push_constant) uniform PC {{ uint as_slot; uint out_slot; }};
layout(set = 0, binding = 7) uniform accelerationStructureEXT u_as[];

struct RayResult {{
    uint status;
    float t;
    float u;
    float v;
}};

layout(std430, set = 0, binding = 4) writeonly buffer OutBuf {{
    RayResult results[3];
}} u_out[];

void main() {{
    vec3 origins[3] = vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));
    vec3 dirs[3] = vec3[3](vec3(0.0, 0.0, 1.0), vec3(0.0, 0.0, -1.0), vec3(0.0, 0.0, 1.0));
    for (uint i = 0u; i < 3u; ++i) {{
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, u_as[{idx_expr}], gl_RayFlagsOpaqueEXT, 0xFFu, origins[i], 0.0, dirs[i], 10.0);
        uint steps = 0u;
        while (rayQueryProceedEXT(rq)) {{
            steps += 1u;
            if (steps >= 4096u) {{
                rayQueryTerminateEXT(rq);
                break;
            }}
        }}
        uint st = rayQueryGetIntersectionTypeEXT(rq, true);
        if (st != gl_RayQueryCommittedIntersectionNoneEXT) {{
            float t = rayQueryGetIntersectionTEXT(rq, true);
            vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
            u_out[out_slot].results[i] = RayResult(1u, t, bary.x, bary.y);
        }} else {{
            u_out[out_slot].results[i] = RayResult(0u, 10.0, 0.0, 0.0);
        }}
    }}
}}
"#);
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let uniq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("vkback_dbuf_rq_{}_{}.comp", std::process::id(), uniq));
        let spv = std::env::temp_dir().join(format!("vkback_dbuf_rq_{}_{}.spv", std::process::id(), uniq));
        std::fs::write(&tmp, src).expect("write temp glsl");
        let out = std::process::Command::new("glslc")
            .args(["--target-env=vulkan1.3", "-O", "-o"])
            .arg(&spv)
            .arg(&tmp)
            .output()
            .expect("invoke glslc");
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "glslc failed: {}", String::from_utf8_lossy(&out.stderr));
        let bytes = std::fs::read(&spv).expect("read compiled spv");
        let _ = std::fs::remove_file(&spv);
        bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    #[test]
    #[ignore = "GPU"]
    fn gpu_radv_descriptor_buffer_ray_query() {
        let d = Dev::new().expect("Dev::new on host GPU");
        assert!(RtasPool::is_supported(&d));
        let accel_fn = ash::khr::acceleration_structure::Device::new(&d.instance, &d.dev);
        let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
        let align = RtasPool::query_min_scratch_alignment(&d.instance, d.phys);
        let mut pool = RtasPool::new(align);

        let (mem, root_ptr) = build_synthetic_console_bvh_at_z2();
        let key = BlasKey {
            guest_va: 0x1_0000_0000,
            byte_len: mem.len() as u64,
            content_hash: 0x5555_aaaa_1234_5678,
            allow_update: false,
        };
        let tlas = unsafe {
            lift_console_bvh_to_tlas(&d, &accel_fn, &mut pool, key, &mem, root_ptr, 1, 1)
                .expect("lift succeeds")
                .expect("tlas created")
        };

        let heap_slots = crate::RAW_TWIN.max(64);
        let layout = crate::layout::make(&d, heap_slots).expect("layout::make");
        let [l0, _] = layout.sets;
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        let as_dsz = props.acceleration_structure_descriptor_size as u64;
        let ssbo_dsz = props.storage_buffer_descriptor_size as u64;
        let as_boff = unsafe { dbx.get_descriptor_set_layout_binding_offset(l0, crate::layout::AS_BINDING) };
        let ssbo_boff = unsafe { dbx.get_descriptor_set_layout_binding_offset(l0, 4) };
        let size0 = unsafe { dbx.get_descriptor_set_layout_size(l0) };
        let dbuf0 = d.buffer(size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST, false).expect("dbuf0");
        let dbuf1 = d.buffer(2048 * props.sampler_descriptor_size as u64, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST, false).expect("dbuf1");

        let valid_blob = crate::bufview::as_blob(&dbx, as_dsz, tlas.device_address);
        let null_blob = crate::bufview::as_blob(&dbx, as_dsz, 0);
        eprintln!(
            "dbuf0={:#x} size0={size0} as_boff={as_boff} as_dsz={as_dsz} ssbo_boff={ssbo_boff} ssbo_dsz={ssbo_dsz} tlas_da={:#x} valid_blob={:02x?} null_blob={:02x?}",
            dbuf0.addr, tlas.device_address, &valid_blob[..], &null_blob[..]
        );

        let out_bytes = (std::mem::size_of::<GpuRayResult>() * 3) as u64;
        let out_buf = d.buffer(out_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true).expect("out_buf");
        let mut ssbo_blob = vec![0u8; ssbo_dsz as usize];
        let addr_info = vk::DescriptorAddressInfoEXT::default().address(out_buf.addr).range(out_bytes);
        let ssbo_get = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &addr_info });
        unsafe { dbx.get_descriptor(&ssbo_get, &mut ssbo_blob) };

        let spv_const0 = compile_dbuf_ray_query_test_spirv(true, false);
        let spv_uniform = compile_dbuf_ray_query_test_spirv(false, false);
        let spv_nonuniform = compile_dbuf_ray_query_test_spirv(false, true);
        unsafe {
            d.one_shot(|cb| {
                d.dev.cmd_fill_buffer(cb, dbuf0.buf, as_boff, as_dsz * 8, 0);
                let fill_b = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[fill_b]));
                d.dev.cmd_update_buffer(cb, dbuf0.buf, as_boff, &valid_blob);
                d.dev.cmd_update_buffer(cb, dbuf0.buf, as_boff + as_dsz, &null_blob);
                d.dev.cmd_update_buffer(cb, dbuf0.buf, ssbo_boff, &ssbo_blob);
                let b = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT | vk::AccessFlags2::MEMORY_READ);
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[b]));
            }).expect("init dbuf0");

            let entry = std::ffi::CString::new("main").unwrap();
            let make_pipe = |spv: &[u32]| {
                let shader = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None).expect("shader");
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(&entry);
                let pipe = d.dev.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(layout.pipe)],
                    None,
                ).expect("pipeline")[0];
                (shader, pipe)
            };
            let run_case = |label: &str, pipe: vk::Pipeline, as_slot: u32| {
                std::ptr::write_bytes(out_buf.ptr, 0, out_bytes as usize);
                let res = d.one_shot(|cb| {
                    let infos = [
                        vk::DescriptorBufferBindingInfoEXT::default().address(dbuf0.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                        vk::DescriptorBufferBindingInfoEXT::default().address(dbuf1.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                    ];
                    d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    dbx.cmd_bind_descriptor_buffers(cb, &infos);
                    dbx.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, layout.pipe, 0, &[0, 1], &[0, 0]);
                    let pc = [as_slot, 0u32];
                    let pc_bytes: &[u8] = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
                    d.dev.cmd_push_constants(cb, layout.pipe, vk::ShaderStageFlags::ALL, 0, pc_bytes);
                    d.dev.cmd_dispatch(cb, 1, 1, 1);
                });
                let got = std::slice::from_raw_parts(out_buf.ptr as *const GpuRayResult, 3).to_vec();
                eprintln!("{label} (slot={as_slot}): res={res:?} got={got:?}");
                (res, got)
            };

            let (s0, p0) = make_pipe(&spv_const0);
            let (s1, p1) = make_pipe(&spv_uniform);
            let (s2, p2) = make_pipe(&spv_nonuniform);

            for (label, p) in [("const0 valid", p0), ("uniform valid", p1), ("nonuniform valid", p2)] {
                let (res, got) = run_case(label, p, 0);
                res.expect(label);
                assert_eq!(got[0].status, 1, "{label} hit status: {got:?}");
                assert!((got[0].t - 2.0).abs() < 1e-3, "{label} hit t: {got:?}");
                assert_eq!(got[1].status, 0, "{label} miss status: {got:?}");
            }
            let (res_null, got_null) = run_case("uniform null", p1, 1);
            res_null.expect("uniform null");
            assert_eq!(got_null[0].status, 0, "null AS should miss: {got_null:?}");

            for (s, p) in [(s0, p0), (s1, p1), (s2, p2)] {
                d.dev.destroy_pipeline(p, None);
                d.dev.destroy_shader_module(s, None);
            }
            d.dev.destroy_pipeline_layout(layout.pipe, None);
            d.dev.destroy_descriptor_set_layout(layout.sets[0], None);
            d.dev.destroy_descriptor_set_layout(layout.sets[1], None);
            d.free_buf(out_buf);
            d.free_buf(dbuf0);
            d.free_buf(dbuf1);
            tlas.destroy(&d.dev, &accel_fn);
            pool.destroy_all(&d.dev, &accel_fn);
        }
    }

    #[test]
    #[ignore = "GPU"]
    fn gpu_radv_umem_descriptor_buffer_ray_query() {
        let m = std::sync::Arc::new(
            umem::Memory::new(umem::Config {
                full_features: true,
                vram_headroom: 512 << 20,
                ..Default::default()
            })
            .expect("umem::Memory::new"),
        );
        let d = Dev::from_umem(m).expect("Dev::from_umem");
        assert!(RtasPool::is_supported(&d));
        let accel_fn = ash::khr::acceleration_structure::Device::new(&d.instance, &d.dev);
        let dbx = ash::ext::descriptor_buffer::Device::new(&d.instance, &d.dev);
        let align = RtasPool::query_min_scratch_alignment(&d.instance, d.phys);
        let mut pool = RtasPool::new(align);

        let (mem, root_ptr) = build_synthetic_console_bvh_at_z2();
        let key = BlasKey {
            guest_va: 0x1_0000_0000,
            byte_len: mem.len() as u64,
            content_hash: 0x5555_aaaa_1234_5678,
            allow_update: false,
        };
        let tlas = unsafe {
            lift_console_bvh_to_tlas(&d, &accel_fn, &mut pool, key, &mem, root_ptr, 1, 1)
                .expect("lift succeeds")
                .expect("tlas created")
        };

        let heap_slots = crate::RAW_TWIN.max(64);
        let layout = crate::layout::make(&d, heap_slots).expect("layout::make");
        let [l0, _] = layout.sets;
        let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        let as_dsz = props.acceleration_structure_descriptor_size as u64;
        let ssbo_dsz = props.storage_buffer_descriptor_size as u64;
        let as_boff = unsafe { dbx.get_descriptor_set_layout_binding_offset(l0, crate::layout::AS_BINDING) };
        let ssbo_boff = unsafe { dbx.get_descriptor_set_layout_binding_offset(l0, 4) };
        let size0 = unsafe { dbx.get_descriptor_set_layout_size(l0) };
        let dbuf0 = d.buffer_bar(size0, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST).expect("dbuf0 bar");
        let dbuf1 = d.buffer_bar(2048 * props.sampler_descriptor_size as u64, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_DST).expect("dbuf1 bar");

        let slot = 1_500_000u32;
        let valid_blob = crate::bufview::as_blob(&dbx, as_dsz, tlas.device_address);
        let out_bytes = (std::mem::size_of::<GpuRayResult>() * 3) as u64;
        let out_buf = d.buffer(out_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true).expect("out_buf");
        let mut ssbo_blob = vec![0u8; ssbo_dsz as usize];
        let addr_info = vk::DescriptorAddressInfoEXT::default().address(out_buf.addr).range(out_bytes);
        let ssbo_get = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &addr_info });
        unsafe { dbx.get_descriptor(&ssbo_get, &mut ssbo_blob) };

        unsafe {
            std::ptr::write_bytes(dbuf0.ptr.add(as_boff as usize + slot as usize * as_dsz as usize), 0, as_dsz as usize);
            std::ptr::copy_nonoverlapping(valid_blob.as_ptr(), dbuf0.ptr.add(as_boff as usize + slot as usize * as_dsz as usize), valid_blob.len());
            std::ptr::copy_nonoverlapping(ssbo_blob.as_ptr(), dbuf0.ptr.add(ssbo_boff as usize), ssbo_blob.len());
            std::ptr::write_bytes(out_buf.ptr, 0, out_bytes as usize);
        }

        let spv = compile_dbuf_ray_query_test_spirv(false, false);
        unsafe {
            let shader = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv), None).expect("shader");
            let entry = std::ffi::CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(&entry);
            let pipe = d.dev.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(layout.pipe)],
                None,
            ).expect("pipeline")[0];

            d.one_shot(|cb| {
                let infos = [
                    vk::DescriptorBufferBindingInfoEXT::default().address(dbuf0.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                    vk::DescriptorBufferBindingInfoEXT::default().address(dbuf1.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                ];
                d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                dbx.cmd_bind_descriptor_buffers(cb, &infos);
                dbx.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, layout.pipe, 0, &[0, 1], &[0, 0]);
                let pc = [slot, 0u32];
                let pc_bytes: &[u8] = std::slice::from_raw_parts(pc.as_ptr() as *const u8, 8);
                d.dev.cmd_push_constants(cb, layout.pipe, vk::ShaderStageFlags::ALL, 0, pc_bytes);
                d.dev.cmd_dispatch(cb, 1, 1, 1);
            }).expect("umem direct dbuf ray_query");
            let got = std::slice::from_raw_parts(out_buf.ptr as *const GpuRayResult, 3);
            eprintln!("umem direct dbuf (slot={slot}): {got:?}");
            assert_eq!(got[0].status, 1, "expected hit: {got:?}");

            d.dev.destroy_pipeline(pipe, None);
            d.dev.destroy_shader_module(shader, None);
            d.dev.destroy_pipeline_layout(layout.pipe, None);
            d.dev.destroy_descriptor_set_layout(layout.sets[0], None);
            d.dev.destroy_descriptor_set_layout(layout.sets[1], None);
            d.free_buf(out_buf);
            d.free_buf(dbuf0);
            d.free_buf(dbuf1);
            tlas.destroy(&d.dev, &accel_fn);
            pool.destroy_all(&d.dev, &accel_fn);
        }
    }
}

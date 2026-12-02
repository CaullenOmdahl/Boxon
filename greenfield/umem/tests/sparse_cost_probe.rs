//! Probe: what does RADV's vkQueueBindSparse cost per SparseMemoryBind, and per page?
//! umem's flushes took ~40 us per bind in the streaming dip (streaming.md, hand-off 3); whether
//! merging adjacent binds into one (`binds.rs`, UMEM_BIND_MERGE) saves that cost depends on it
//! being per bind rather than per page. Runs 64 x 64 KiB binds against 1 x 4 MiB of the same
//! memory, and the matching unbinds, on umem's sparse family (1). `cargo test --release -p umem
//! --test sparse_cost_probe -- --ignored --nocapture`.
use ash::vk;
use std::time::Instant;

#[test]
#[ignore = "GPU probe, prints timings"]
fn bind_cost_per_bind_against_per_page() {
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pdev = *inst.enumerate_physical_devices().unwrap().iter()
            .find(|p| inst.get_physical_device_properties(**p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).unwrap();
        let qfs = inst.get_physical_device_queue_family_properties(pdev);
        let fam = (0..qfs.len() as u32).filter(|&i| qfs[i as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)).nth(1)
            .unwrap_or(0);
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(fam).queue_priorities(&prio)];
        let feats = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let dev = inst.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&feats), None).unwrap();
        const CHUNK: u64 = 4 << 20;
        const PIECE: u64 = 64 << 10;
        const ROUNDS: u64 = 64;
        // A 64 GiB buffer like umem's windows; the measured binds go above `BG_END`, the
        // background ranges (64 KiB pieces with 64 KiB gaps, so none merge) below it.
        const BG_END: u64 = 32 << 30;
        let buf = dev.create_buffer(&vk::BufferCreateInfo::default().size(64 << 30)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER), None).unwrap();
        let req = dev.get_buffer_memory_requirements(buf);
        let mp = inst.get_physical_device_memory_properties(pdev);
        let ty = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0).unwrap();
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(CHUNK).memory_type_index(ty), None).unwrap();
        let q = dev.get_device_queue(fam, 0);
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let run = |binds: &[vk::SparseMemoryBind]| -> f64 {
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(binds)];
            let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
            let t = Instant::now();
            dev.queue_bind_sparse(q, &info, fence).unwrap();
            let call = t.elapsed().as_secs_f64() * 1e3;
            dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            dev.reset_fences(&[fence]).unwrap();
            call
        };
        let pieces = |off: u64, memory: vk::DeviceMemory| -> Vec<vk::SparseMemoryBind> {
            (0..CHUNK / PIECE).map(|i| vk::SparseMemoryBind { resource_offset: off + i * PIECE, size: PIECE, memory,
                memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { i * PIECE }, flags: vk::SparseMemoryBindFlags::empty() }).collect()
        };
        let whole = |off: u64, memory: vk::DeviceMemory| vec![vk::SparseMemoryBind { resource_offset: off, size: CHUNK, memory,
            memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }];
        let null = vk::DeviceMemory::null();
        let mut bg = 0u64;
        for target in [0u64, 4096, 32768, 131072] {
            while bg < target {
                let n = (target - bg).min(1024);
                let v: Vec<_> = (bg..bg + n).map(|i| vk::SparseMemoryBind { resource_offset: i * 2 * PIECE, size: PIECE, memory: mem,
                    memory_offset: (i % (CHUNK / PIECE)) * PIECE, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                run(&v);
                bg += n;
            }
            assert!(bg * 2 * PIECE <= BG_END);
            let (mut pb, mut pu, mut wb, mut wu) = (0.0, 0.0, 0.0, 0.0);
            for r in 0..ROUNDS {
                let (a, b) = (BG_END + 2 * r * CHUNK, BG_END + (2 * r + 1) * CHUNK);
                pb += run(&pieces(a, mem));
                pu += run(&pieces(a, null));
                wb += run(&whole(b, mem));
                wu += run(&whole(b, null));
            }
            let n = ROUNDS as f64;
            println!("  family {fam}, {bg} ranges bound already: per call, 64 x 64 KiB: bind {:.3} ms, unbind {:.3} ms; 1 x 4 MiB: bind {:.3} ms, unbind {:.3} ms",
                pb / n, pu / n, wb / n, wu / n);
        }
        dev.device_wait_idle().unwrap();
        dev.destroy_fence(fence, None);
        dev.destroy_buffer(buf, None);
        dev.free_memory(mem, None);
        dev.destroy_device(None);
        inst.destroy_instance(None);
    }
}

#[test]
#[ignore = "GPU probe, prints timings"]
fn bind_cost_is_per_buffer() {
    // stream-spikes 2026-11-29: does a bind's O(ranges) cost count the ranges of its own buffer or of the device
    // (all sparse buffers)? Background ranges go into buffer A only; the same 64 binds into the gaps in the middle of A
    // (title-like: between bound ranges) and into an empty buffer B are timed. If B stays cheap with A full, the cost is
    // per buffer and smaller windows (umem WIN_SHIFT) cut it.
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pdev = *inst.enumerate_physical_devices().unwrap().iter()
            .find(|p| inst.get_physical_device_properties(**p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).unwrap();
        let qfs = inst.get_physical_device_queue_family_properties(pdev);
        let fam = (0..qfs.len() as u32).filter(|&i| qfs[i as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)).nth(1)
            .unwrap_or(0);
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(fam).queue_priorities(&prio)];
        let feats = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let dev = inst.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&feats), None).unwrap();
        const CHUNK: u64 = 4 << 20;
        const PIECE: u64 = 64 << 10;
        let mk = || dev.create_buffer(&vk::BufferCreateInfo::default().size(64 << 30)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER), None).unwrap();
        let (a, b) = (mk(), mk());
        let req = dev.get_buffer_memory_requirements(a);
        let mp = inst.get_physical_device_memory_properties(pdev);
        let ty = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0).unwrap();
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(CHUNK).memory_type_index(ty), None).unwrap();
        let q = dev.get_device_queue(fam, 0);
        let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let run = |buf: vk::Buffer, binds: &[vk::SparseMemoryBind]| -> f64 {
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(binds)];
            let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
            let t = Instant::now();
            dev.queue_bind_sparse(q, &info, fence).unwrap();
            let call = t.elapsed().as_secs_f64() * 1e3;
            dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            dev.reset_fences(&[fence]).unwrap();
            call
        };
        // 64 pieces into the gaps (odd slots) around slot `mid`, then unbound again.
        let gaps = |mid: u64, memory: vk::DeviceMemory| -> Vec<vk::SparseMemoryBind> {
            (0..64u64).map(|i| vk::SparseMemoryBind { resource_offset: (mid + 2 * i + 1) * PIECE, size: PIECE, memory,
                memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { (i % (CHUNK / PIECE)) * PIECE }, flags: vk::SparseMemoryBindFlags::empty() }).collect()
        };
        let null = vk::DeviceMemory::null();
        let mut bg = 0u64;
        for target in [0u64, 32768, 131072] {
            while bg < target {
                let n = (target - bg).min(1024);
                let v: Vec<_> = (bg..bg + n).map(|i| vk::SparseMemoryBind { resource_offset: i * 2 * PIECE, size: PIECE, memory: mem,
                    memory_offset: (i % (CHUNK / PIECE)) * PIECE, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                run(a, &v);
                bg += n;
            }
            let mid = 2 * (bg / 2);
            let (mut ab, mut au, mut bb, mut bu) = (0.0, 0.0, 0.0, 0.0);
            for r in 0..16u64 {
                let m = mid.saturating_sub(4096) + r * 128;
                ab += run(a, &gaps(m, mem)); au += run(a, &gaps(m, null));
                bb += run(b, &gaps(m, mem)); bu += run(b, &gaps(m, null));
            }
            // Rebinding ranges that are bound already (background slots, even) to other memory offsets, and back.
            let (mut rb, mut ru) = (0.0, 0.0);
            for r in 0..16u64 {
                let m = mid.saturating_sub(4096) + r * 128;
                let v: Vec<_> = (0..64u64).map(|i| vk::SparseMemoryBind { resource_offset: (m + 2 * i) * PIECE, size: PIECE, memory: mem,
                    memory_offset: ((i + 7) % (CHUNK / PIECE)) * PIECE, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                rb += run(a, &v);
                let v: Vec<_> = (0..64u64).map(|i| vk::SparseMemoryBind { resource_offset: (m + 2 * i) * PIECE, size: PIECE, memory: null,
                    memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                ru += run(a, &v);
                let v: Vec<_> = (0..64u64).map(|i| vk::SparseMemoryBind { resource_offset: (m + 2 * i) * PIECE, size: PIECE, memory: mem,
                    memory_offset: ((m + 2 * i) / 2 % (CHUNK / PIECE)) * PIECE, flags: vk::SparseMemoryBindFlags::empty() }).collect();
                run(a, &v);
            }
            println!("  {bg} ranges bound in A: 64 bound ranges rebound to other memory {:.3} ms, the same unbound {:.3} ms", rb / 16.0, ru / 16.0);
            println!("  {bg} ranges bound in A: 64 binds into A's middle gaps {:.3} ms, unbinds {:.3} ms; the same into empty B {:.3} ms, unbinds {:.3} ms",
                ab / 16.0, au / 16.0, bb / 16.0, bu / 16.0);
        }
        dev.device_wait_idle().unwrap();
        dev.destroy_fence(fence, None);
        dev.destroy_buffer(a, None);
        dev.destroy_buffer(b, None);
        dev.free_memory(mem, None);
        dev.destroy_device(None);
        inst.destroy_instance(None);
    }
}

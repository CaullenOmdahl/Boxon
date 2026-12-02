//! Probe: does vkQueueBindSparse block its caller while the bind waits on a semaphore?
//! umem's binds wait on the renderer's timeline (GPU work in flight, `binds.rs`); if the call
//! itself waited on the CPU, every title unview would stall for the GPU's latency.
use ash::vk;
use std::time::{Duration, Instant};

#[test]
fn bind_sparse_with_a_pending_wait_returns_at_once() {
    unsafe {
        let entry = umem::load_entry().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pdev = *inst.enumerate_physical_devices().unwrap().iter()
            .find(|p| inst.get_physical_device_properties(**p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).unwrap();
        let qfs = inst.get_physical_device_queue_family_properties(pdev);
        let fams: Vec<u32> = (0..qfs.len() as u32).filter(|&i| qfs[i as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)).collect();
        let prio = [1.0f32];
        let qci: Vec<_> = fams.iter().map(|&f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let feats = vk::PhysicalDeviceFeatures::default().sparse_binding(true).sparse_residency_buffer(true);
        let dev = inst.create_device(pdev, &vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&feats).push_next(&mut f12), None).unwrap();
        let buf = dev.create_buffer(&vk::BufferCreateInfo::default().size(1 << 20)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER), None).unwrap();
        let req = dev.get_buffer_memory_requirements(buf);
        let mp = inst.get_physical_device_memory_properties(pdev);
        let ty = (0..mp.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0).unwrap();
        let mem = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(65536).memory_type_index(ty), None).unwrap();
        for &f in &fams {
            let q = dev.get_device_queue(f, 0);
            let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let sem = dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None).unwrap();
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let binds = [vk::SparseMemoryBind { resource_offset: 0, size: 65536, memory: mem, memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() }];
            let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&binds)];
            let (sems, vals) = ([sem], [1u64]);
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&vals);
            let info = [vk::BindSparseInfo::default().wait_semaphores(&sems).buffer_binds(&bi).push_next(&mut tsi)];
            // The host signals after 300 ms from another thread (a call that waits returns only then).
            let d2 = dev.clone();
            let signaller = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                d2.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(sem).value(1)).unwrap();
            });
            let t = Instant::now();
            dev.queue_bind_sparse(q, &info, fence).unwrap();
            let call = t.elapsed();
            dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            let done = t.elapsed();
            signaller.join().unwrap();
            println!("  family {f} ({:?}): vkQueueBindSparse returned after {:.1} ms, bind done after {:.1} ms",
                qfs[f as usize].queue_flags, call.as_secs_f64() * 1e3, done.as_secs_f64() * 1e3);
            dev.destroy_fence(fence, None);
            dev.destroy_semaphore(sem, None);
        }
        dev.device_wait_idle().unwrap();
        dev.destroy_buffer(buf, None);
        dev.free_memory(mem, None);
        dev.destroy_device(None);
        inst.destroy_instance(None);
    }
}

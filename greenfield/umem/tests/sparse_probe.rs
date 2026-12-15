//! Probe: sparse buffers with a replay address as the title-address-shaped GPU window.
mod common;
use ash::vk;
use common::*;
use std::time::Instant;
use umem::*;

const BIAS: u64 = 0xffff_a000_0000_0000;

unsafe fn sparse_buffer(h: &Harness, size: u64, want: u64) -> std::result::Result<(vk::Buffer, u64), String> {
    let d = h.mem.device();
    let mut bcap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
    if want != 0 {
        flags |= vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
    }
    let mut ci = vk::BufferCreateInfo::default().size(size)
        .flags(flags)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER);
    if want != 0 { ci = ci.push_next(&mut bcap); }
    let b = d.create_buffer(&ci, None).map_err(|e| format!("create sparse buffer ({} MiB): {e:?}", size >> 20))?;
    let da = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b));
    Ok((b, da))
}

unsafe fn bind(h: &Harness, buf: vk::Buffer, at: u64, mem: vk::DeviceMemory, moff: u64, len: u64) -> std::result::Result<(), String> {
    let d = h.mem.device();
    let binds = [vk::SparseMemoryBind { resource_offset: at, size: len, memory: mem, memory_offset: moff, flags: vk::SparseMemoryBindFlags::empty() }];
    let bi = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&binds)];
    let info = [vk::BindSparseInfo::default().buffer_binds(&bi)];
    let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
    let r = d.queue_bind_sparse(h.queue, &info, fence).map_err(|e| format!("bind: {e:?}"));
    if r.is_ok() { d.wait_for_fences(&[fence], true, u64::MAX).unwrap(); }
    d.destroy_fence(fence, None);
    r
}

#[test]
fn sparse_window_aliases_title_pages() {
    let h = harness(small_cfg());
    let props = unsafe { h.mem.instance().get_physical_device_properties(h.mem.physical_device()) };
    println!("  sparse_address_space_size {:#x}", props.limits.sparse_address_space_size);
    unsafe {
        let mut p11 = vk::PhysicalDeviceMaintenance4Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11);
        h.mem.instance().get_physical_device_properties2(h.mem.physical_device(), &mut p2);
        println!("  maxBufferSize {:#x}", p11.max_buffer_size);
        for (want, size) in [(BIAS + 0x10_0000_0000u64, 64 * MIB), (BIAS + 0x10_0000_0000, 4 * GIB), (BIAS + 0x20_0000_0000, 64 * GIB), (BIAS + 0x40_0000_0000, 1024 * GIB), (BIAS + 0x3_0000_0000, GIB)] {
            match sparse_buffer(&h, size, want) {
                Ok((b, da)) => { println!("  sparse buffer {} MiB want {want:#x} -> {da:#x} {}", size >> 20, if da == want { "EXACT" } else { "DIFFERENT" }); h.mem.device().destroy_buffer(b, None); }
                Err(e) => println!("  {e} (want {want:#x})"),
            }
        }
        // real aliasing test: one commit at a plain title address, two sparse windows showing it.
        let w = window(64 * MIB);
        let kind = Kind::GttCached;
        let blk = h.mem.commit(kind, w, 4 * MIB).unwrap();
        let ext = blk.extents[0];
        let req = h.mem.device().get_buffer_memory_requirements({
            let (b, _) = sparse_buffer(&h, MIB, 0).unwrap(); b });
        println!("  sparse buffer alignment {} KiB, memory_type_bits {:#x}, block memory_offset {:#x}", req.alignment >> 10, req.memory_type_bits, ext.memory_offset);
        let t1 = BIAS + 0x10_0000_0000u64;
        let t2 = BIAS + 0x20_0000_0000u64;
        let (s1, a1) = if h.mem.has_pinned_windows() {
            sparse_buffer(&h, GIB, t1).or_else(|_| sparse_buffer(&h, GIB, 0)).unwrap()
        } else {
            sparse_buffer(&h, GIB, 0).unwrap()
        };
        let (s2, a2) = if h.mem.has_pinned_windows() {
            sparse_buffer(&h, GIB, t2).or_else(|_| sparse_buffer(&h, GIB, 0)).unwrap()
        } else {
            sparse_buffer(&h, GIB, 0).unwrap()
        };
        println!("  windows at {a1:#x} and {a2:#x}");
        // window 1: page 0..4 MiB shows the block; window 2: block pages 64K..128K at offset 128 MiB, whole block at 0
        bind(&h, s1, 0, ext.memory, ext.memory_offset, 4 * MIB).unwrap();
        bind(&h, s2, 0, ext.memory, ext.memory_offset, 4 * MIB).unwrap();
        bind(&h, s2, 128 * MIB, ext.memory, ext.memory_offset + 64 * KIB, 64 * KIB).unwrap();
        // CPU writes at w; GPU copies from window 1 to window 2 at another offset; and fills through window 2
        for i in 0..1024 { wr(w + i * 4, 0xAB00_0000 + i as u32); }
        h.gpu(|d, cb| d.cmd_copy_buffer(cb, s1, s2, &[vk::BufferCopy { src_offset: 0, dst_offset: 2 * MIB, size: 4096 }]));
        println!("  GPU copy window1 -> window2: CPU sees {}", rd(w + 2 * MIB as usize + 40) == 0xAB00_000A);
        h.gpu(|d, cb| d.cmd_fill_buffer(cb, s2, 128 * MIB, 4096, 0x5151_5151));
        println!("  GPU fill via re-pointed window (block +64K at 128 MiB): CPU sees {}", rd(w + 64 * KIB as usize) == 0x5151_5151);
        // rebind (re-point) timing
        let n = 200;
        let t = Instant::now();
        for i in 0..n { bind(&h, s2, 128 * MIB, ext.memory, ext.memory_offset + (i % 32) * 64 * KIB, 64 * KIB).unwrap(); }
        println!("  vkQueueBindSparse 64 KiB + wait: {:.1} us each", t.elapsed().as_secs_f64() * 1e6 / n as f64);
        // unbound read: bind nothing at 512 MiB, GPU copy from there must not hang
        // 4 KiB granularity bind?
        match bind(&h, s2, 200 * MIB + 4096, ext.memory, ext.memory_offset, 4096) { Ok(_) => println!("  4 KiB sparse bind: accepted"), Err(e) => println!("  4 KiB sparse bind: {e}") }
        h.mem.device().device_wait_idle().unwrap();
        h.mem.device().destroy_buffer(s1, None);
        h.mem.device().destroy_buffer(s2, None);
        h.mem.decommit(&blk).unwrap();
    }
}

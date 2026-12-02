#![cfg(unix)]
//! Probe: can a block's device address equal its title CPU address?
mod common;
use ash::vk;
use common::*;
use umem::*;

struct Got { mem: vk::DeviceMemory, buf: vk::Buffer, da: u64, fd: i32 }

/// Allocate exportable (or imported from fd) memory with a requested opaque address.
unsafe fn alloc_at(h: &Harness, kind: Kind, size: u64, want: u64, import_fd: Option<i32>) -> std::result::Result<Got, String> {
    let d = h.mem.device();
    let ty = h.mem.memory_type(kind).unwrap();
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS | vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY);
    let mut cap = vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(want);
    let mut exp = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut imp = vk::ImportMemoryFdInfoKHR::default().handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty)
        .push_next(&mut flags).push_next(&mut cap);
    if let Some(fd) = import_fd { imp = imp.fd(libc::dup(fd)); info = info.push_next(&mut imp); } else { info = info.push_next(&mut exp); }
    let mem = d.allocate_memory(&info, None).map_err(|e| format!("allocate: {e:?}"))?;
    let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut bcap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
    let buf = d.create_buffer(&vk::BufferCreateInfo::default().size(size)
        .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
        .push_next(&mut ext).push_next(&mut bcap), None).map_err(|e| format!("buffer: {e:?}"))?;
    d.bind_buffer_memory(buf, mem, 0).map_err(|e| format!("bind: {e:?}"))?;
    let da = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
    let fdx = ash::khr::external_memory_fd::Device::new(h.mem.instance(), d);
    let fd = if import_fd.is_none() {
        fdx.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(mem).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)).unwrap()
    } else { -1 };
    Ok(Got { mem, buf, da, fd })
}
unsafe fn free(h: &Harness, g: &Got) {
    h.mem.device().destroy_buffer(g.buf, None);
    h.mem.device().free_memory(g.mem, None);
    if g.fd >= 0 { libc::close(g.fd); }
}

const BIAS: u64 = 0xffff_a000_0000_0000;
#[test]
fn probe_identity_exact() { probe(0); }
#[test]
fn probe_identity_biased() { probe(BIAS); }

fn probe(bias: u64) {
    println!("  === bias {bias:#x}");
    let h = harness(small_cfg());
    println!("  capture/replay feature: {}", h.mem.has_capture_replay());
    assert!(h.mem.has_capture_replay());
    unsafe {
        let plain = alloc_at(&h, Kind::GttCached, 64 * MIB, 0, None).unwrap();
        println!("  RADV's own VA for a 64 MiB BO (opaque 0): {:#x}", plain.da);
        free(&h, &plain);
        for kind in Kind::ALL {
            for (want, size) in [(0x3_0000_0000u64, 64 * MIB), (0x10_0000_0000, 64 * MIB), (0x10_0000_0000 + GIB, GIB),
                                 (0x7f_0000_0000, 256 * MIB), (0x1000_0000, 16 * MIB), (0x3f_0000_0000_u64, 64 * MIB)] {
                match alloc_at(&h, kind, size, bias.wrapping_add(want), None) {
                    Ok(g) => { println!("  {kind:?} want {want:#x} size {} MiB -> got {:#x} {}", size >> 20, g.da, if g.da == bias.wrapping_add(want) { "EXACT" } else { "DIFFERENT" }); free(&h, &g); }
                    Err(e) => println!("  {kind:?} want {want:#x} size {} MiB -> {e}", size >> 20),
                }
            }
        }
        let base = 0x10_0000_0000u64;
        let mut gs = Vec::new();
        for i in 0..3 {
            match alloc_at(&h, Kind::GttCached, 64 * MIB, bias + base + i * 64 * MIB, None) {
                Ok(g) => { println!("  neighbour {i}: {:#x}", g.da); gs.push(g); }
                Err(e) => println!("  neighbour {i}: {e}"),
            }
        }
        match alloc_at(&h, Kind::GttCached, 64 * MIB, bias + base + 32 * MIB, None) {
            Ok(g) => { println!("  overlapping request: got {:#x}", g.da); free(&h, &g); }
            Err(e) => println!("  overlapping request: {e}"),
        }
        match alloc_at(&h, Kind::GttCached, 64 * MIB, bias + base, None) {
            Ok(g) => { println!("  same address twice: got {:#x}", g.da); free(&h, &g); }
            Err(e) => println!("  same address twice: {e}"),
        }
        if let Some(g0) = gs.first() {
            let second = 0x20_0000_0000u64;
            match alloc_at(&h, Kind::GttCached, 64 * MIB, bias + second, Some(g0.fd)) {
                Ok(g) => {
                    println!("  import of same dma-buf at second address {second:#x}: got {:#x}", g.da);
                    let p = libc::mmap(std::ptr::null_mut(), 64 << 20, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, g0.fd, 0) as usize;
                    h.gpu(|d, cb| d.cmd_fill_buffer(cb, g.buf, 4096, 4096, 0xfeedbeef));
                    println!("  GPU fill through second address visible on first mapping: {}", rd(p + 4096) == 0xfeedbeef);
                    libc::munmap(p as *mut _, 64 << 20);
                    free(&h, &g);
                }
                Err(e) => println!("  import at second address: {e}"),
            }
            match alloc_at(&h, Kind::GttCached, 64 * MIB, bias + base + 8 * MIB, Some(g0.fd)) {
                Ok(g) => { println!("  import overlapping first block's VA: got {:#x}", g.da); free(&h, &g); }
                Err(e) => println!("  import overlapping first block's VA: {e}"),
            }
        }
        for g in &gs { free(&h, g); }
    }
}

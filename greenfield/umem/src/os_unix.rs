//! Unix (`mmap` + `dma-buf`) platform backend for `umem`.

use crate::lookup::PAGE;
use crate::{memreport, os_err, Error, Kind, Memory, Prot, RawChunk, Result};
use ash::vk;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

#[derive(Clone, Copy)]
struct MappedChunk {
    ptr: *mut libc::c_void,
    len: usize,
}
unsafe impl Send for MappedChunk {}
unsafe impl Sync for MappedChunk {}

fn chunk_maps() -> &'static RwLock<HashMap<i32, MappedChunk>> {
    static MAPS: OnceLock<RwLock<HashMap<i32, MappedChunk>>> = OnceLock::new();
    MAPS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Inserts a newly mapped `MappedChunk` for `fd` if absent; returns `Some(mapped)` if another
/// thread raced and populated `fd` first so the caller can `munmap` it after dropping the lock.
fn insert_cached_mapping(fd: i32, mapped: MappedChunk) -> Option<MappedChunk> {
    // INVARIANT (#458): Never call libc::munmap while holding chunk_maps().write(); return any
    // losing concurrent mapping so unmapping happens unlocked.
    let mut w = chunk_maps().write().unwrap_or_else(|e| e.into_inner());
    match w.entry(fd) {
        std::collections::hash_map::Entry::Occupied(_) => Some(mapped),
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(mapped);
            None
        }
    }
}

/// Ensures a persistent read-only `MAP_SHARED` mapping exists for dma-buf `fd` and runs `f` with
/// a shared read guard held so `release_handle` cannot `munmap` concurrently (#198).
unsafe fn with_cached_mapping<T>(
    fd: i32,
    off: u64,
    len: usize,
    f: impl FnOnce(*const u8) -> T,
) -> Option<T> {
    let end = usize::try_from(off).ok()?.checked_add(len)?;
    {
        let g = chunk_maps().read().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = g.get(&fd) {
            if end <= m.len {
                return Some(f((m.ptr as *const u8).add(off as usize)));
            }
            return None;
        }
    }
    let sz = libc::lseek(fd, 0, libc::SEEK_END);
    if sz <= 0 {
        return None;
    }
    let map_len = usize::try_from(sz).ok()?;
    if end > map_len {
        return None;
    }
    let p = libc::mmap(
        std::ptr::null_mut(),
        map_len,
        libc::PROT_READ,
        libc::MAP_SHARED,
        fd,
        0,
    );
    if p == libc::MAP_FAILED {
        return None;
    }
    if let Some(dup) = insert_cached_mapping(fd, MappedChunk { ptr: p, len: map_len }) {
        libc::munmap(dup.ptr, dup.len);
    }
    let g = chunk_maps().read().unwrap_or_else(|e| e.into_inner());
    let m = g.get(&fd)?;
    (end <= m.len).then(|| f((m.ptr as *const u8).add(off as usize)))
}

pub(crate) type ExtDev = ash::khr::external_memory_fd::Device;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OsHandle(pub(crate) i32);

impl OsHandle {
    pub(crate) fn dummy() -> Self { Self(-1) }
    pub(crate) fn can_alias(&self) -> bool { self.0 >= 0 }
    pub(crate) fn needs_sync_reap(&self) -> bool { false }
    #[cfg(test)]
    pub(crate) fn fake(id: i32) -> Self { Self(id) }
}

pub(crate) fn prot_bits(p: Prot) -> i32 {
    match p {
        Prot::None => libc::PROT_NONE,
        Prot::Read => libc::PROT_READ,
        Prot::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
    }
}

pub(crate) unsafe fn load_entry() -> Result<ash::Entry> {
    ash::Entry::load().map_err(|e| Error::Setup(format!("vulkan loader: {e}")))
}

pub(crate) fn instance_surface_exts() -> [&'static std::ffi::CStr; 2] {
    [ash::khr::surface::NAME, ash::khr::xcb_surface::NAME]
}

pub(crate) fn create_ext_dev(instance: &ash::Instance, device: &ash::Device) -> ExtDev {
    ash::khr::external_memory_fd::Device::new(instance, device)
}

pub(crate) fn probe_device(_device: &ash::Device, _ext: &mut ExtDev, _types: &[Option<u32>; 3]) {}

pub(crate) fn supports_host_alias(_mem: &Memory) -> bool { true }

pub(crate) unsafe fn map_view(handle: &OsHandle, off: u64, len: u64, at: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys mmap");
    let p = libc::mmap(at as *mut _, len as usize, prot_bits(prot),
        libc::MAP_SHARED | libc::MAP_FIXED, handle.0, off as libc::off_t);
    if p == libc::MAP_FAILED { return Err(os_err()); }
    Ok(())
}

/// Replace `[at, at+len)` by an inaccessible reservation.
pub(crate) unsafe fn map_none(at: usize, len: u64) {
    let _t = crate::span!("sys map_none");
    libc::mmap(at as *mut _, len as usize, libc::PROT_NONE,
        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE, -1, 0);
}

/// Coalesces contiguous or overlapping `(at, len)` reservation ranges into sorted minimal spans.
pub(crate) fn merge_none_ranges(ranges: &[(usize, u64)]) -> Vec<(usize, u64)> {
    let mut v: Vec<(usize, u64)> = ranges.iter().copied().filter(|r| r.1 > 0).collect();
    v.sort_unstable_by_key(|r| r.0);
    let mut out: Vec<(usize, u64)> = Vec::with_capacity(v.len());
    for (at, len) in v {
        if let Some(last) = out.last_mut() {
            let last_end = last.0.saturating_add(last.1 as usize);
            if at <= last_end {
                let end = last_end.max(at.saturating_add(len as usize));
                last.1 = (end - last.0) as u64;
                continue;
            }
        }
        out.push((at, len));
    }
    out
}

/// Replaces multiple `[at, at+len)` ranges with `PROT_NONE` reservations using coalesced `mmap`
/// syscalls, returning the number of `mmap` calls issued.
pub(crate) unsafe fn map_none_coalesced(ranges: &[(usize, u64)]) -> usize {
    let merged = merge_none_ranges(ranges);
    for &(at, len) in &merged {
        unsafe { map_none(at, len) };
    }
    merged.len()
}

/// Maps multiple `(at, len, handle, off)` views while coalescing adjacent runs backed by the same
/// dma-buf fd and contiguous offset before invoking `map_view`, returning the syscall count.
#[allow(dead_code)]
pub(crate) unsafe fn map_views_coalesced(pieces: &[(usize, u64, &OsHandle, u64)], prot: Prot) -> Result<usize> {
    let mut grouped: Vec<(usize, u64, &OsHandle, u64)> = Vec::with_capacity(pieces.len());
    for &(at, len, handle, off) in pieces {
        if len == 0 {
            continue;
        }
        if let Some(last) = grouped.last_mut() {
            if last.2 .0 == handle.0
                && last.0.saturating_add(last.1 as usize) == at
                && last.3.saturating_add(last.1) == off
            {
                last.1 += len;
                continue;
            }
        }
        grouped.push((at, len, handle, off));
    }
    for &(at, len, handle, off) in &grouped {
        unsafe { map_view(handle, off, len, at, prot)? };
    }
    Ok(grouped.len())
}

pub(crate) unsafe fn protect_range(at: usize, len: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys mprotect");
    if libc::mprotect(at as *mut _, len, prot_bits(prot)) != 0 {
        return Err(os_err());
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn copy_from_wc_sse41(src: *const u8, dst: *mut u8, len: usize) {
    use core::arch::x86_64::{__m128i, _mm_storeu_si128, _mm_stream_load_si128};
    let mut off = 0usize;
    let lead = ((16 - (src as usize & 15)) & 15).min(len);
    if lead > 0 {
        unsafe { std::ptr::copy_nonoverlapping(src, dst, lead) };
        off = lead;
    }
    while off + 64 <= len {
        let s0 = unsafe { _mm_stream_load_si128(src.add(off) as *const __m128i as *mut __m128i) };
        let s1 = unsafe { _mm_stream_load_si128(src.add(off + 16) as *const __m128i as *mut __m128i) };
        let s2 = unsafe { _mm_stream_load_si128(src.add(off + 32) as *const __m128i as *mut __m128i) };
        let s3 = unsafe { _mm_stream_load_si128(src.add(off + 48) as *const __m128i as *mut __m128i) };
        unsafe {
            _mm_storeu_si128(dst.add(off) as *mut __m128i, s0);
            _mm_storeu_si128(dst.add(off + 16) as *mut __m128i, s1);
            _mm_storeu_si128(dst.add(off + 32) as *mut __m128i, s2);
            _mm_storeu_si128(dst.add(off + 48) as *mut __m128i, s3);
        }
        off += 64;
    }
    while off + 16 <= len {
        let s = unsafe { _mm_stream_load_si128(src.add(off) as *const __m128i as *mut __m128i) };
        unsafe { _mm_storeu_si128(dst.add(off) as *mut __m128i, s) };
        off += 16;
    }
    if off < len {
        unsafe { std::ptr::copy_nonoverlapping(src.add(off), dst.add(off), len - off) };
    }
}

unsafe fn copy_from_wc(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len >= 64 && std::arch::is_x86_feature_detected!("sse4.1") {
        unsafe { copy_from_wc_sse41(src, dst, len) };
        return;
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

pub(crate) unsafe fn read_backing(handle: &OsHandle, off: u64, out: &mut [u8]) -> Result<()> {
    let _t = crate::span!("sys read_backing");
    if handle.0 >= 0
        && with_cached_mapping(handle.0, off, out.len(), |src| {
            copy_from_wc(src, out.as_mut_ptr(), out.len());
        })
        .is_some()
    {
        return Ok(());
    }
    let (base, pre) = (off / PAGE * PAGE, (off % PAGE) as usize);
    let p = libc::mmap(std::ptr::null_mut(), out.len() + pre, libc::PROT_READ,
        libc::MAP_SHARED, handle.0, base as libc::off_t);
    if p == libc::MAP_FAILED { return Err(os_err()); }
    copy_from_wc((p as *const u8).add(pre), out.as_mut_ptr(), out.len());
    libc::munmap(p, out.len() + pre);
    Ok(())
}

pub(crate) unsafe fn hash_sample(handle: &OsHandle, off: u64, len: usize) -> Option<u64> {
    if handle.0 >= 0 {
        if let Some(h) = with_cached_mapping(handle.0, off, len, |src| crate::content_hash(src, len)) {
            return Some(h);
        }
    }
    let (base, pre) = (off / PAGE * PAGE, (off % PAGE) as usize);
    let p = libc::mmap(std::ptr::null_mut(), len + pre, libc::PROT_READ,
        libc::MAP_SHARED, handle.0, base as libc::off_t);
    if p == libc::MAP_FAILED { return None; }
    let h = crate::content_hash((p as *const u8).add(pre), len);
    libc::munmap(p, len + pre);
    Some(h)
}

pub(crate) unsafe fn release_handle(handle: OsHandle) {
    if handle.0 >= 0 {
        let removed = {
            let mut w = chunk_maps().write().unwrap_or_else(|e| e.into_inner());
            w.remove(&handle.0)
        };
        if let Some(m) = removed {
            libc::munmap(m.ptr, m.len);
        }
        libc::close(handle.0);
    }
}

/// Reserve address space (PROT_NONE). With `at`, exactly there or fail.
pub fn reserve(at: Option<usize>, len: u64) -> Result<usize> {
    let (hint, extra) = match at { Some(a) => (a, libc::MAP_FIXED_NOREPLACE), None => (0, 0) };
    let p = unsafe {
        libc::mmap(hint as *mut _, len as usize, libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | extra, -1, 0)
    };
    if p == libc::MAP_FAILED { return Err(os_err()); }
    if let Some(a) = at {
        if p as usize != a {
            unsafe { libc::munmap(p, len as usize) };
            return Err(Error::Overlap);
        }
    }
    Ok(p as usize)
}

pub(crate) fn now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub(crate) fn abort_process() {
    // SIGKILL, not abort(): under Wine a SIGABRT on a thread of the unix library goes into Wine's
    // own signal handler, which may turn it into an exception the title catches and runs on.
    unsafe {
        libc::kill(libc::getpid(), libc::SIGKILL);
    }
}

pub(crate) fn is_committed_private(_addr: usize, _len: u64) -> bool {
    false
}

pub(crate) fn check_cpu_view_range(_addr: usize, _len: u64, _off: u64) -> Result<()> {
    Ok(())
}

pub(crate) fn needs_64k_suballoc() -> bool {
    false
}

pub(crate) unsafe fn make_chunk(mem: &Memory, kind: Kind, size: u64) -> Result<RawChunk> {
    let _t = crate::span!("vk new_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    let ty = mem.types[kind.index()].ok_or(Error::NoMemoryType(kind))?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut exp = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    // INVARIANT (#453): Tag VRAM title-memory chunks at priority 0.7 (above cold streamed
    // textures at 0.3, below persistent targets/RTAS/descriptors at 0.9) when VK_EXT_memory_priority is active.
    let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.7);
    let mut ai = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(ty)
        .push_next(&mut exp)
        .push_next(&mut flags);
    if mem.has_memory_priority() && kind == Kind::Vram {
        ai = ai.push_next(&mut prio);
    }
    let memory = mem.device.allocate_memory(&ai, None)
        .map_err(|e| if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY
            { Error::OutOfMemory(kind) } else { e.into() })?;
    let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    use vk::BufferUsageFlags as U;
    let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER
        | U::UNIFORM_BUFFER | U::VERTEX_BUFFER | U::INDEX_BUFFER | U::INDIRECT_BUFFER
        | U::STORAGE_TEXEL_BUFFER | U::UNIFORM_TEXEL_BUFFER;
    if mem.has_ray_query() {
        usage |= U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    // INVARIANT (#264): Chunk backing buffers are `CONCURRENT` across graphics + compute families
    // so unmapped-window / direct chunk buffer accesses from async compute lists need no QFOT.
    let (fams, fam_len) = mem.buffer_sharing_families();
    let mut bci = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .push_next(&mut ext);
    if fam_len > 1 {
        bci = bci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&fams[..fam_len]);
    }
    let buffer = match mem.device.create_buffer(&bci, None) {
        Ok(b) => b,
        Err(e) => { mem.device.free_memory(memory, None); return Err(e.into()); }
    };
    let req = mem.device.get_buffer_memory_requirements(buffer);
    let fail = |e: Error| { mem.device.destroy_buffer(buffer, None); mem.device.free_memory(memory, None); e };
    if req.memory_type_bits & (1 << ty) == 0 { return Err(fail(Error::NoMemoryType(kind))); }
    if let Err(e) = mem.device.bind_buffer_memory(buffer, memory, 0) { return Err(fail(e.into())); }
    let da = mem.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
    let fd = match mem.ext.get_memory_fd(&vk::MemoryGetFdInfoKHR::default().memory(memory)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)) {
        Ok(fd) => fd,
        Err(e) => return Err(fail(e.into())),
    };
    Ok(RawChunk { memory, buffer, handle: OsHandle(fd), device_address: da, mem_type: ty })
}

pub(crate) unsafe fn make_external_chunk(_mem: &Memory, _kind: Kind, _addr: usize, _len: u64) -> Result<RawChunk> {
    Err(Error::Invalid("external non-section chunk unsupported on unix"))
}

pub(crate) unsafe fn make_private_placeholder_chunk(_mem: &Memory, _kind: Kind, _addr: usize, _len: u64, _prot: Prot) -> Result<RawChunk> {
    Err(Error::Invalid("private placeholder fallback only on windows"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_none_ranges_coalesces_adjacent_pages_to_one_span() {
        const P: usize = 64 * 1024;
        let ranges = [(0x10_0000 + 2 * P, P as u64), (0x10_0000, P as u64), (0x10_0000 + P, P as u64), (0x10_0000 + 3 * P, P as u64)];
        assert_eq!(merge_none_ranges(&ranges), vec![(0x10_0000, 4 * P as u64)]);
    }

    #[test]
    fn copy_from_wc_handles_unaligned_and_varied_lengths() {
        let mut src_buf = vec![0u8; 2048];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xff) as u8;
        }
        let mut dst_buf = vec![0u8; 2048];
        for src_off in [0usize, 1, 7, 13, 15] {
            for dst_off in [0usize, 3, 9] {
                for len in [0usize, 7, 15, 16, 17, 63, 64, 65, 1000] {
                    dst_buf.fill(0);
                    unsafe {
                        copy_from_wc(
                            src_buf.as_ptr().add(src_off),
                            dst_buf.as_mut_ptr().add(dst_off),
                            len,
                        );
                    }
                    assert_eq!(
                        &dst_buf[dst_off..dst_off + len],
                        &src_buf[src_off..src_off + len],
                        "src_off={src_off} dst_off={dst_off} len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn cached_read_backing_maps_once_and_unmaps_on_release() {
        let fd = unsafe { libc::memfd_create(c"umem_read_test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        let mut data = vec![0u8; 8192];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xff) as u8;
        }
        unsafe {
            assert_eq!(libc::ftruncate(fd, data.len() as libc::off_t), 0);
            assert_eq!(libc::pwrite(fd, data.as_ptr().cast(), data.len(), 0), data.len() as isize);
        }
        let h = OsHandle(fd);
        let mut out = vec![0u8; 512];
        unsafe {
            read_backing(&h, 4096 - 128, &mut out).unwrap();
        }
        assert_eq!(&out[..], &data[4096 - 128..4096 - 128 + 512]);
        assert!(chunk_maps().read().unwrap().contains_key(&fd));
        unsafe {
            release_handle(h);
        }
        assert!(!chunk_maps().read().unwrap().contains_key(&fd));
    }

    #[test]
    fn insert_cached_mapping_returns_duplicate_for_unlocked_unmap_458() {
        let fake_fd = -458_001;
        let first = MappedChunk { ptr: 0x1000 as *mut libc::c_void, len: 4096 };
        let dup = MappedChunk { ptr: 0x2000 as *mut libc::c_void, len: 4096 };
        assert!(insert_cached_mapping(fake_fd, first).is_none());
        let returned = insert_cached_mapping(fake_fd, dup)
            .expect("losing concurrent mapping must be returned for unlocked munmap");
        assert_eq!(returned.ptr, dup.ptr);
        assert_eq!(returned.len, dup.len);
        let removed = chunk_maps().write().unwrap().remove(&fake_fd).unwrap();
        assert_eq!(removed.ptr, first.ptr);
    }
}

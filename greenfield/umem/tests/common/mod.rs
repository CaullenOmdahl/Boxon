#![allow(dead_code)]
use ash::vk;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use umem::*;

static GPU_TESTS: Mutex<()> = Mutex::new(());
static NEXT: AtomicUsize = AtomicUsize::new(0);

pub struct Harness {
    pub mem: std::mem::ManuallyDrop<std::sync::Arc<Memory>>,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    _guard: MutexGuard<'static, ()>,
}

pub fn harness(cfg: Config) -> Harness {
    let guard = GPU_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    let mem = Memory::new(cfg).expect("Memory::new");
    let d = mem.device();
    let queue = unsafe { d.get_device_queue(mem.queue_family(), 0) };
    let pool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(mem.queue_family()), None).unwrap() };
    Harness { mem: std::mem::ManuallyDrop::new(std::sync::Arc::new(mem)), queue, pool, _guard: guard }
}

pub fn small_cfg() -> Config {
    Config { chunk_size: 16 * MIB, vram_headroom: 256 * MIB, log: std::sync::Arc::new(|s| println!("    [log] {s}")), ..Default::default() }
}

/// A fresh 64 GiB-aligned reserved window of `len` bytes at a fixed address.
pub fn window(len: u64) -> usize {
    let n = NEXT.fetch_add(1, Ordering::SeqCst);
    let at = 0x2000_0000_0000usize + n * 0x10_0000_0000 + (std::process::id() as usize % 64) * 0x1000_0000_0000 / 64;
    reserve(Some(at), len).expect("reserve window")
}

impl Harness {
    pub fn gpu<F: FnOnce(&ash::Device, vk::CommandBuffer)>(&self, f: F) {
        let d = self.mem.device();
        unsafe {
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            f(d, cb);
            let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(), &[mb], &[], &[]);
            d.end_command_buffer(cb).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            // As every reader of title memory: after the binds queued so far (`Memory::bind_wait`).
            let w = self.mem.bind_wait();
            let (ws, wv, st) = match w { Some((s, v)) => (vec![s], vec![v], vec![vk::PipelineStageFlags::ALL_COMMANDS]), None => (vec![], vec![], vec![]) };
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv);
            let cbs = [cb];
            d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).push_next(&mut tsi)], fence).unwrap();
            d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &[cb]);
        }
    }
    /// GPU copy between two CPU addresses, resolved through gpu_address_of.
    pub fn copy(&self, src: usize, dst: usize, len: u64) {
        let (sb, so, _) = self.mem.gpu_address_of(src).expect("src");
        let (db, d_o, _) = self.mem.gpu_address_of(dst).expect("dst");
        self.gpu(|d, cb| unsafe {
            d.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: so, dst_offset: d_o, size: len }]);
        });
    }
    pub fn fill(&self, dst: usize, len: u64, v: u32) {
        let (db, d_o, _) = self.mem.gpu_address_of(dst).expect("dst");
        self.gpu(|d, cb| unsafe { d.cmd_fill_buffer(cb, db, d_o, len, v) });
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        unsafe {
            self.mem.device().device_wait_idle().ok();
            self.mem.device().destroy_command_pool(self.pool, None);
            let mem = std::mem::ManuallyDrop::take(&mut self.mem);
            // Wait for any transient `Weak::upgrade()` in `umem-binds` to finish before releasing `_guard`
            // so `Memory::drop` destroys its sparse windows before the next test creates one.
            while std::sync::Arc::strong_count(&mem) > 1 {
                std::thread::yield_now();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            drop(mem);
        }
    }
}

pub unsafe fn rd(a: usize) -> u32 { std::ptr::read_volatile(a as *const u32) }
pub unsafe fn wr(a: usize, v: u32) { std::ptr::write_volatile(a as *mut u32, v) }

/// Is the first byte at `a` readable (without faulting)? Uses write(2) to a pipe on Unix,
/// or `VirtualQuery` on Windows.
#[cfg(unix)]
pub fn readable(a: usize) -> bool {
    unsafe {
        let mut fds = [0i32; 2];
        libc::pipe(fds.as_mut_ptr());
        let r = libc::write(fds[1], a as *const _, 1);
        libc::close(fds[0]);
        libc::close(fds[1]);
        r == 1
    }
}

#[cfg(windows)]
pub fn readable(a: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY,
        PAGE_READWRITE, PAGE_WRITECOPY,
    };
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(
            a as *const std::ffi::c_void,
            &mut mbi,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        ) == 0
        {
            return false;
        }
        mbi.State == MEM_COMMIT
            && (mbi.Protect & PAGE_GUARD) == 0
            && (mbi.Protect
                & (PAGE_READONLY
                    | PAGE_READWRITE
                    | PAGE_WRITECOPY
                    | PAGE_EXECUTE_READ
                    | PAGE_EXECUTE_READWRITE
                    | PAGE_EXECUTE_WRITECOPY))
                != 0
    }
}

/// Like `window`, but strictly below `1 << TITLE_ADDRESS_BITS` (2^37 = 128 GiB) so tests share
/// the title window instead of colliding on per-view `DEVICE_ADDRESS_CAPTURE_REPLAY` addresses.
pub fn window_low(len: u64) -> usize {
    const SLOTS: usize = 60;
    const BASE: usize = 0x2_0000_0000;
    const STRIDE: usize = 0x8000_0000;
    let limit = (1usize << TITLE_ADDRESS_BITS) - len as usize;
    let start_slot = (NEXT.fetch_add(1, Ordering::SeqCst) + (std::process::id() as usize % SLOTS)) % SLOTS;
    for i in 0..SLOTS {
        let at = BASE + ((start_slot + i) % SLOTS) * STRIDE;
        if at <= limit {
            if let Ok(a) = reserve(Some(at), len) {
                return a;
            }
        }
    }
    panic!("window_low: no free slot below {:#x} for len {len:#x}", 1usize << TITLE_ADDRESS_BITS);
}

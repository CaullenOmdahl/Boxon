//! Shared `umem` Wine unix-call operations (`OP_HELLO..=OP_LAST_ERROR`) used by both
//! `umem-unix` (`libumem_unix.so`) and `vkback-bridge` (`libvkback_unix.so` / in-process bridge).
//!
//! # Ownership & Threading
//! - Process-global [`Memory`] is initialized once via [`init_with`] (serialized by `INIT`) and
//!   stored in `MEM` as an `Arc<Memory>`, outliving all calls for the lifetime of the process.
//! - `BLOCKS` (`HashMap<u64, Block>`) and `GPU` (the shared transfer `vk::Queue` + `vk::CommandPool`)
//!   are mutex-guarded, and all public `extern "C"` call entries catch panics before returning across
//!   the FFI/Wine boundary.
//! - Callers pass `*mut Call` pointers whose memory and string/slice arguments remain valid for the
//!   duration of each call.

use ash::vk;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};
use umem::{Block, Config, Error, Kind, Memory, Pool, Prot};

include!("../../codes.rs");

/// Signature of a Wine unix-call entry point (`NTSTATUS (*)(void *args)`).
pub type Entry = extern "C" fn(*mut c_void) -> i32;

/// Queue submission hook used by [`gpu_copy_with`] and [`gpu_fill_with`] so `vkback-bridge` can
/// route command-buffer submission through `vkback::dev::submit_on` while `umem-unix` submits
/// directly via [`Memory::queue_submit`].
pub type SubmitFn =
    fn(&ash::Device, vk::Queue, &Memory, &[vk::CommandBuffer], vk::Fence) -> ash::prelude::VkResult<()>;

struct Gpu {
    queue: vk::Queue,
    pool: vk::CommandPool,
}

static MEM: OnceLock<Arc<Memory>> = OnceLock::new();
static BLOCKS: Mutex<Option<HashMap<u64, Block>>> = Mutex::new(None);
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());
static INIT: Mutex<()> = Mutex::new(());

fn kind_of(v: u64) -> Option<Kind> {
    Some(match v {
        0 => Kind::Vram,
        1 => Kind::GttCached,
        2 => Kind::GttWriteCombined,
        _ => return None,
    })
}

fn kind_code(k: Kind) -> u64 {
    match k {
        Kind::Vram => 0,
        Kind::GttCached => 1,
        Kind::GttWriteCombined => 2,
    }
}

fn prot_of(v: u64) -> Prot {
    match v {
        0 => Prot::None,
        1 => Prot::Read,
        _ => Prot::ReadWrite,
    }
}

fn fail(e: Error) -> i64 {
    set_last_error(format!("{e}"));
    match e {
        Error::Invalid(_) => -22,
        Error::Overlap => -17,
        Error::UnknownBlock => -2,
        Error::NoMemoryType(_) => -19,
        Error::OutOfMemory(_) => -12,
        Error::Vulkan(r) => -1000 + r.as_raw() as i64,
        Error::Os(e) => -(e.raw_os_error().unwrap_or(5) as i64),
        Error::Setup(_) => -5,
    }
}

/// Records the process-wide last error string returned by [`last_error`].
pub fn set_last_error(msg: impl Into<String>) {
    *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = msg.into();
}

/// Returns the initialized [`Memory`] instance, if [`init_with`] has succeeded.
pub fn mem() -> Option<&'static Memory> {
    MEM.get().map(|a| &**a)
}

/// Returns a reference to the initialized `Arc<Memory>`, if [`init_with`] has succeeded.
pub fn mem_arc() -> Option<&'static Arc<Memory>> {
    MEM.get()
}

/// Runs `f` against `args` (interpreted as `&mut Call`) and the initialized [`Memory`].
///
/// # Preconditions
/// `args` must be a valid, aligned, non-null pointer to [`Call`] for the duration of the call.
///
/// # Postconditions
/// Catches any panic inside `f`, stores the resulting status (or `-999` on panic, `-1001` if
/// uninitialized) into `c.ret`, and returns `0` so Rust unwinding never crosses into Wine.
pub fn entry(args: *mut c_void, f: impl FnOnce(&mut Call, &'static Memory) -> i64) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match mem() {
        Some(m) => f(c, m),
        None => {
            set_last_error("not initialised");
            -1001
        }
    }));
    c.ret = r.unwrap_or(-999);
    0
}

fn blocks() -> std::sync::MutexGuard<'static, Option<HashMap<u64, Block>>> {
    let mut g = BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    if g.is_none() {
        *g = Some(HashMap::new());
    }
    g
}

/// Reads `len` bytes of UTF-8 at `at` in this process, returning `None` when `at == 0`.
///
/// # Preconditions
/// When `at != 0`, `at` must point to at least `len` readable bytes kept alive for the call.
pub fn pe_text(at: u64, len: u64) -> Option<String> {
    if at == 0 {
        return None;
    }
    // SAFETY: the PE side passes a pointer to `len` bytes it keeps alive for the call.
    let b = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
    Some(String::from_utf8_lossy(b).into_owned())
}

/// `OP_HELLO` implementation parameterized by the caller's call-table length `op_count`.
///
/// Writes host pid (`o[0]`), host tid (`o[1]`), and `op_count` (`o[2]`), and sets `ret = 0`.
pub fn hello_with(args: *mut c_void, op_count: usize) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    {
        c.o[0] = unsafe { libc::getpid() } as u64;
        c.o[1] = unsafe { libc::syscall(libc::SYS_gettid) } as u64;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
        c.o[0] = unsafe { GetCurrentProcessId() } as u64;
        c.o[1] = unsafe { GetCurrentThreadId() } as u64;
    }
    c.o[2] = op_count as u64;
    c.ret = 0;
    0
}

/// `OP_CREATE_BO`: allocates a raw amdgpu buffer object and exports a dma-buf fd on Unix (`-38` on Windows).
pub extern "C" fn create_bo(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    unsafe {
        static DRI: OnceLock<i32> = OnceLock::new();
        let dri = *DRI.get_or_init(|| {
            libc::open(
                c"/dev/dri/renderD128".as_ptr(),
                libc::O_RDWR | libc::O_CLOEXEC,
            )
        });
        if dri < 0 {
            c.ret = -(*libc::__errno_location() as i64);
            return 0;
        }
        let mut create: [u64; 4] = [c.a[1], 4096, c.a[0], if c.a[0] == 4 { 1 } else { 0 }];
        let mut r =
            libc::ioctl(dri, 0xC020_6440u32 as libc::c_ulong as _, create.as_mut_ptr()) as i64;
        if r == 0 {
            let mut prime: [u32; 3] = [create[0] as u32, 0x80002, 0xffff_ffff];
            r = libc::ioctl(dri, 0xC00C_642Du32 as libc::c_ulong as _, prime.as_mut_ptr()) as i64;
            if r == 0 {
                r = prime[2] as i32 as i64;
            }
        }
        c.ret = r;
    }
    #[cfg(windows)]
    {
        c.ret = -38;
    }
    0
}

/// `OP_MAP_FD`: `mmap`s a dma-buf fd at a fixed address on Unix (`-38` on Windows).
pub extern "C" fn map_fd(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    unsafe {
        let p = libc::mmap(
            c.a[3] as *mut c_void,
            c.a[2] as usize,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            c.a[0] as i32,
            c.a[1] as libc::off_t,
        );
        c.ret = if p == libc::MAP_FAILED {
            -(*libc::__errno_location() as i64)
        } else {
            p as i64
        };
    }
    #[cfg(windows)]
    {
        c.ret = -38;
    }
    0
}

/// `OP_CLOSE_FD`: closes a host file descriptor on Unix (`-38` on Windows).
pub extern "C" fn close_fd(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    {
        c.ret = unsafe { libc::close(c.a[0] as i32) } as i64;
    }
    #[cfg(windows)]
    {
        c.ret = -38;
    }
    0
}

/// `OP_INIT` implementation parameterized by `full_features` and a post-initialization hook `on_ready`.
///
/// Serializes first-time initialization of `MEM` and `GPU`. If already initialized, returns the
/// existing `device_bias` in `o[0]` without invoking `on_ready`.
// reason: `Config` is filled conditionally from the PE-side argument block, field by field.
#[allow(clippy::field_reassign_with_default)]
pub fn init_with(
    args: *mut c_void,
    full_features: bool,
    on_ready: impl FnOnce(&Arc<Memory>),
) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let _g = INIT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(m) = MEM.get() {
        c.o[0] = m.device_bias();
        c.ret = 0;
        return 0;
    }
    let mut cfg = Config::default();
    cfg.full_features = full_features;
    // The GPU selector the PE side resolved (OP_INIT a4/a5); None: umem reads BOXON_GPU (gpusel.rs).
    cfg.gpu = pe_text(c.a[4], c.a[5]);
    if c.a[1] != 0 {
        cfg.vram_limit = Some(c.a[1]);
    }
    if c.a[2] != 0 {
        cfg.chunk_size = c.a[2];
    }
    cfg.log = Arc::new(|s| eprintln!("umem: {s}"));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Memory::new(cfg)));
    c.ret = match r {
        Ok(Ok(m)) => {
            unsafe {
                let d = m.device();
                let pool = d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(m.queue_family())
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                );
                let pool = match pool {
                    Ok(p) => p,
                    Err(e) => {
                        c.ret = fail(e.into());
                        return 0;
                    }
                };
                let queue = d.get_device_queue(m.queue_family(), 0);
                *GPU.lock().unwrap_or_else(|p| p.into_inner()) = Some(Gpu { queue, pool });
            }
            c.o[1] = m.has_capture_replay() as u64;
            c.o[0] = m.device_bias();
            let _ = MEM.set(Arc::new(m));
            if let Some(m) = MEM.get() {
                on_ready(m);
            }
            0
        }
        Ok(Err(e)) => fail(e),
        Err(_) => -999,
    };
    0
}

fn out_block(c: &mut Call, b: &Block) {
    c.o[0] = b.id;
    c.o[1] = kind_code(b.kind);
    c.o[2] = b.device_address();
    c.o[3] = vk::Handle::as_raw(b.buffer());
    c.o[4] = vk::Handle::as_raw(b.memory());
    c.o[5] = b.extents[0].buffer_offset;
}

/// `OP_COMMIT`: commits a backing [`Block`] of the requested [`Kind`] and protection.
pub extern "C" fn commit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else {
            return -22;
        };
        match m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])) {
            Ok(b) => {
                out_block(c, &b);
                blocks().as_mut().unwrap().insert(b.id, b);
                0
            }
            Err(e) => fail(e),
        }
    })
}

/// `OP_COMMIT_ATTR`: commits a [`Block`] matching Xbox allocation attributes (or returns `1` if CPU-only).
pub extern "C" fn commit_attr(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = Kind::from_xbox_attributes(c.a[0] as u32) else {
            return 1;
        };
        match m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])) {
            Ok(b) => {
                out_block(c, &b);
                blocks().as_mut().unwrap().insert(b.id, b);
                0
            }
            Err(e) => fail(e),
        }
    })
}

/// `OP_VIEW`: maps a slice of an existing [`Block`] at a title address.
pub extern "C" fn view(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_ref().unwrap().get(&c.a[0]) {
            Some(b) => b.clone(),
            None => return fail(Error::UnknownBlock),
        };
        m.view(&b, c.a[1], c.a[2], c.a[3] as usize)
            .map_or_else(fail, |_| 0)
    })
}

/// `OP_UNVIEW`: unviews `[a0, a0 + a1)` or, when `a2 & 1 != 0`, records a failed PE remap in
/// `umem::timeline::left_by_failed_remap` without unviewing.
pub extern "C" fn unview(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        // INVARIANT (a810e05): `a2 & 1` notifies `umem::timeline` of a failed PE-side remap
        // leaving `[a0, a0 + a1)` unmapped without invoking `m.unview`.
        if c.a[2] & 1 != 0 {
            umem::timeline::left_by_failed_remap(c.a[0], c.a[1]);
            return 0;
        }
        m.unview(c.a[0] as usize, c.a[1]).map_or_else(fail, |_| 0)
    })
}

/// `OP_DECOMMIT`: removes and decommits the [`Block`] identified by `a0`.
pub extern "C" fn decommit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_mut().unwrap().remove(&c.a[0]) {
            Some(b) => b,
            None => return fail(Error::UnknownBlock),
        };
        m.decommit(&b).map_or_else(fail, |_| 0)
    })
}

/// `OP_PROTECT`: updates page protection for `[a0, a0 + a1)`.
pub extern "C" fn protect(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.protect(c.a[0] as usize, c.a[1], prot_of(c.a[2]))
            .map_or_else(fail, |_| 0)
    })
}

/// `OP_POOL_CREATE`: creates a sparse [`Pool`] and returns its handle in `o[0]`.
pub extern "C" fn pool_create(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else {
            return -22;
        };
        match m.create_pool(k, c.a[1], c.a[2]) {
            Ok(p) => {
                c.o[0] = p.0;
                0
            }
            Err(e) => fail(e),
        }
    })
}

/// `OP_POOL_VIEW`: maps single or batched CPU/GPU-only pool views according to `a[5]` flags.
pub extern "C" fn pool_view(args: *mut c_void) -> i32 {
    // a[4]: 0 = the pool's kind for chunks this view backs, else kind code + 1 (`pool_view_as`).
    // a[5] bits: `POOL_VIEW_HOST_RANGE`, `POOL_VIEW_GPU_ONLY`, `POOL_VIEW_GPU_ONLY_BATCH`,
    // `POOL_VIEW_CPU_BATCH` (`a[1] = *const GpuPoolOp`, `a[2] = count`).
    entry(args, |c, m| {
        let gpu_batch = c.a[5] & POOL_VIEW_GPU_ONLY_BATCH != 0;
        let cpu_batch = c.a[5] & POOL_VIEW_CPU_BATCH != 0;
        let cpu_only = c.a[5] & POOL_VIEW_CPU_ONLY != 0;
        if gpu_batch && cpu_batch || cpu_only && (gpu_batch || c.a[5] & POOL_VIEW_GPU_ONLY != 0) {
            return -22;
        }
        if gpu_batch || cpu_batch {
            let n = c.a[2] as usize;
            if n == 0 {
                return 0;
            }
            let ptr = c.a[1] as *const GpuPoolOp;
            if ptr.is_null() {
                return -22;
            }
            let raw = unsafe { std::slice::from_raw_parts(ptr, n) };
            let ops: Vec<(u64, u64, usize, Option<Kind>)> = raw
                .iter()
                .map(|op| {
                    (
                        op.offset,
                        op.len,
                        op.at as usize,
                        op.want.checked_sub(1).and_then(kind_of),
                    )
                })
                .collect();
            let r = if gpu_batch {
                m.pool_view_gpu_only_batch(Pool(c.a[0]), &ops)
            } else {
                m.pool_view_cpu_batch(Pool(c.a[0]), &ops, c.a[5] & POOL_VIEW_HOST_RANGE != 0, cpu_only)
            };
            return r.map_or_else(fail, |_| 0);
        }
        if c.a[5] & POOL_VIEW_HOST_RANGE != 0 {
            m.host_range(c.a[3] as usize, c.a[2]);
        }
        let want = c.a[4].checked_sub(1).and_then(kind_of);
        let r = if c.a[5] & POOL_VIEW_GPU_ONLY != 0 {
            m.pool_view_gpu_only(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        } else if cpu_only {
            m.pool_view_cpu_only(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        } else {
            m.pool_view_as(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        };
        r.map_or_else(fail, |_| 0)
    })
}

/// `OP_POOL_RELEASE`: releases backing chunks over `[a1, a1 + a2)` in pool `a0`.
pub extern "C" fn pool_release(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.pool_release(Pool(c.a[0]), c.a[1], c.a[2])
            .map_or_else(fail, |_| 0)
    })
}

/// `OP_POOL_DESTROY`: destroys pool `a0`.
pub extern "C" fn pool_destroy(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.destroy_pool(Pool(c.a[0])).map_or_else(fail, |_| 0)
    })
}

/// `OP_POOL_KIND`: returns the backing chunk's kind code at offset `a1` in pool `a0`, or `-1`.
pub extern "C" fn pool_kind(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.pool_chunk_kind(Pool(c.a[0]), c.a[1])
            .map_or(-1, |k| kind_code(k) as i64)
    })
}

/// `OP_LOCATE`: resolves a CPU address `a0` to its `VkBuffer`, offset, device address, and remaining bytes.
pub extern "C" fn locate(args: *mut c_void) -> i32 {
    entry(args, |c, m| match m.locate(c.a[0] as usize) {
        Some(l) => {
            c.o[0] = vk::Handle::as_raw(l.buffer);
            c.o[1] = l.offset;
            c.o[2] = l.device_address;
            c.o[3] = l.remaining;
            0
        }
        None => 1,
    })
}

/// `OP_STATS`: returns spill/chunk counters and `device_bias`.
pub extern "C" fn stats(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let s = m.stats();
        c.o[0] = s.spills;
        c.o[1] = s.chunks_created;
        c.o[2] = s.chunks_freed;
        c.o[3] = m.device_bias();
        0
    })
}

/// `OP_BUDGET`: returns memory budget and usage counters for kind `a0`.
pub extern "C" fn budget(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else {
            return -22;
        };
        let b = m.budget(k);
        c.o[0] = b.heap_budget;
        c.o[1] = b.heap_usage;
        c.o[2] = b.held;
        c.o[3] = b.used;
        0
    })
}

/// Default [`SubmitFn`] that submits directly via [`Memory::queue_submit`].
pub fn default_submit(
    _dev: &ash::Device,
    queue: vk::Queue,
    mem: &Memory,
    cbs: &[vk::CommandBuffer],
    fence: vk::Fence,
) -> ash::prelude::VkResult<()> {
    mem.queue_submit(queue, cbs, None, fence)
}

/// Record and run one command buffer on the shared queue (serialised: queues need external sync).
fn gpu_run(
    m: &Memory,
    submit: SubmitFn,
    f: impl FnOnce(&ash::Device, vk::CommandBuffer),
) -> std::result::Result<(), Error> {
    let g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    let g = g.as_ref().ok_or(Error::Setup("no gpu context".into()))?;
    let d = m.device();
    unsafe {
        let cb = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(g.pool)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        f(d, cb);
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ);
        d.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
        d.end_command_buffer(cb)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        // After the binds queued so far (umem orders its sparse binds on the GPU, umem/src/binds.rs).
        let r = submit(d, g.queue, m, &[cb], fence)
            .and_then(|_| d.wait_for_fences(&[fence], true, u64::MAX));
        d.destroy_fence(fence, None);
        d.free_command_buffers(g.pool, &[cb]);
        r?;
    }
    Ok(())
}

/// `OP_GPU_COPY` implementation parameterized by queue submission function `submit`.
pub fn gpu_copy_with(args: *mut c_void, submit: SubmitFn) -> i32 {
    entry(args, |c, m| {
        let (Some(s), Some(d)) = (m.locate(c.a[0] as usize), m.locate(c.a[1] as usize)) else {
            return fail(Error::Invalid("address not mapped"));
        };
        if s.remaining < c.a[2] || d.remaining < c.a[2] {
            return fail(Error::Invalid("range crosses mapping"));
        }
        gpu_run(m, submit, |dev, cb| unsafe {
            dev.cmd_copy_buffer(
                cb,
                s.buffer,
                d.buffer,
                &[vk::BufferCopy {
                    src_offset: s.offset,
                    dst_offset: d.offset,
                    size: c.a[2],
                }],
            );
        })
        .map_or_else(fail, |_| 0)
    })
}

/// `OP_GPU_FILL` implementation parameterized by queue submission function `submit`.
pub fn gpu_fill_with(args: *mut c_void, submit: SubmitFn) -> i32 {
    entry(args, |c, m| {
        let Some(d) = m.locate(c.a[0] as usize) else {
            return fail(Error::Invalid("address not mapped"));
        };
        if d.remaining < c.a[1] {
            return fail(Error::Invalid("range crosses mapping"));
        }
        gpu_run(m, submit, |dev, cb| unsafe {
            dev.cmd_fill_buffer(cb, d.buffer, d.offset, c.a[1], c.a[2] as u32);
        })
        .map_or_else(fail, |_| 0)
    })
}

/// `OP_LAST_ERROR`: copies the NUL-terminated last error string into caller buffer `(a0, a1)`.
pub extern "C" fn last_error(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let s = LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let n = s.len().min((c.a[1] as usize).saturating_sub(1));
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), c.a[0] as *mut u8, n);
        *(c.a[0] as *mut u8).add(n) = 0;
    }
    c.ret = n as i64;
    0
}

/// Builds the base [`UMEM_OP_COUNT`] dispatch table (`OP_HELLO..=OP_LAST_ERROR`), inserting the four
/// caller-supplied ops (`hello`, `init`, `gpu_copy`, `gpu_fill`) in their canonical `codes.rs` slots.
pub const fn umem_table(
    hello: Entry,
    init: Entry,
    gpu_copy: Entry,
    gpu_fill: Entry,
) -> [Entry; UMEM_OP_COUNT] {
    [
        hello,
        create_bo,
        map_fd,
        close_fd,
        init,
        commit,
        commit_attr,
        view,
        unview,
        decommit,
        protect,
        pool_create,
        pool_view,
        pool_release,
        pool_destroy,
        pool_kind,
        locate,
        stats,
        budget,
        gpu_copy,
        gpu_fill,
        last_error,
    ]
}

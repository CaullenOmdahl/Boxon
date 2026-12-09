//! The Linux (unix) side of the Wine unix library: umem plus its own Vulkan device,
//! living in the Wine process, and vkback rendering the title's GPU calls live on that same
//! device (`OP_LIVE_EVENTS`, a renderer thread; see `vkback::live`). A superset of umem-unix:
//! `BOXON_UMEM_SO` may name this library instead. Loaded by the PE side through
//! `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)`; Wine looks up the exported table
//! `__wine_unix_call_funcs` and the PE side calls entries through
//! `__wine_unix_call_dispatcher(handle, code, args)`. An entry is `NTSTATUS (*)(void *args)`.
//! All entries are thread safe and do not care which thread calls them.
use ash::vk;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use umem::{Block, Config, Error, Kind, Memory, Pool, Prot};

include!("../../codes.rs");

pub type Entry = extern "C" fn(*mut c_void) -> i32;

struct Gpu { queue: vk::Queue, pool: vk::CommandPool }

static MEM: OnceLock<std::sync::Arc<Memory>> = OnceLock::new();
static BLOCKS: Mutex<Option<HashMap<u64, Block>>> = Mutex::new(None);
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());
static INIT: Mutex<()> = Mutex::new(());

fn kind_of(v: u64) -> Option<Kind> {
    Some(match v { 0 => Kind::Vram, 1 => Kind::GttCached, 2 => Kind::GttWriteCombined, _ => return None })
}
fn kind_code(k: Kind) -> u64 { match k { Kind::Vram => 0, Kind::GttCached => 1, Kind::GttWriteCombined => 2 } }
fn prot_of(v: u64) -> Prot { match v { 0 => Prot::None, 1 => Prot::Read, _ => Prot::ReadWrite } }

fn fail(e: Error) -> i64 {
    *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = format!("{e}");
    match e {
        Error::Invalid(_) => -22,
        Error::Overlap => -17,
        Error::UnknownBlock => -2,
        Error::NoMemoryType(_) => -19,
        Error::OutOfMemory(_) => -12,
        Error::Vulkan(r) => -1000 - r.as_raw() as i64 * -1,
        Error::Os(e) => -(e.raw_os_error().unwrap_or(5) as i64),
        Error::Setup(_) => -5,
    }
}

fn mem() -> Option<&'static Memory> { MEM.get().map(|a| &**a) }

/// Run `f` with the call block; unwinding must not cross into Wine.
fn entry(args: *mut c_void, f: impl FnOnce(&mut Call, &'static Memory) -> i64) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match mem() {
        Some(m) => f(c, m),
        None => { *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = "not initialised".into(); -1001 }
    }));
    c.ret = r.unwrap_or(-999);
    0
}

fn blocks() -> std::sync::MutexGuard<'static, Option<HashMap<u64, Block>>> {
    let mut g = BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    if g.is_none() { *g = Some(HashMap::new()); }
    g
}

extern "C" fn hello(args: *mut c_void) -> i32 {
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
    c.o[2] = LIVE_OP_COUNT as u64;
    c.ret = 0;
    0
}

/// `len` bytes of UTF-8 at `at` in this process (a string the PE side passed), None for a null pointer.
fn pe_text(at: u64, len: u64) -> Option<String> {
    if at == 0 {
        return None;
    }
    // SAFETY: the PE side passes a pointer to `len` bytes it keeps alive for the call.
    let b = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
    Some(String::from_utf8_lossy(b).into_owned())
}

extern "C" fn create_bo(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    unsafe {
        static DRI: OnceLock<i32> = OnceLock::new();
        let dri = *DRI.get_or_init(|| libc::open(c"/dev/dri/renderD128".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC));
        if dri < 0 { c.ret = -(*libc::__errno_location() as i64); return 0; }
        let mut create: [u64; 4] = [c.a[1], 4096, c.a[0], if c.a[0] == 4 { 1 } else { 0 }];
        let mut r = libc::ioctl(dri, 0xC020_6440u32 as libc::c_ulong as _, create.as_mut_ptr()) as i64;
        if r == 0 {
            let mut prime: [u32; 3] = [create[0] as u32, 0x80002, 0xffff_ffff];
            r = libc::ioctl(dri, 0xC00C_642Du32 as libc::c_ulong as _, prime.as_mut_ptr()) as i64;
            if r == 0 { r = prime[2] as i32 as i64; }
        }
        c.ret = r;
    }
    #[cfg(windows)]
    {
        c.ret = -38;
    }
    0
}

extern "C" fn map_fd(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(unix)]
    unsafe {
        let p = libc::mmap(c.a[3] as *mut c_void, c.a[2] as usize, libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED, c.a[0] as i32, c.a[1] as libc::off_t);
        c.ret = if p == libc::MAP_FAILED { -(*libc::__errno_location() as i64) } else { p as i64 };
    }
    #[cfg(windows)]
    {
        c.ret = -38;
    }
    0
}

extern "C" fn close_fd(args: *mut c_void) -> i32 {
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

extern "C" fn init(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let _g = INIT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(m) = MEM.get() {
        c.o[0] = m.device_bias();
        c.ret = 0;
        return 0;
    }
    // VKB_PTRACE_ANY=1: any process of this user may attach (yama ptrace_scope 1 allows only
    // ancestors), so eu-stack/gdb can sample native stacks and read memory of a running title.
    #[cfg(unix)]
    if std::env::var_os("VKB_PTRACE_ANY").is_some() {
        unsafe { libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0) };
        // perf (`perf record -t <tid>`) needs the process dumpable: ptrace's read check.
        unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 1, 0, 0, 0) };
    }
    let mut cfg = Config::default();
    // vkback renders on this device: every feature, and the surface extensions.
    cfg.full_features = true;
    cfg.gpu = pe_text(c.a[4], c.a[5]); // None: umem reads BOXON_GPU
    if c.a[1] != 0 { cfg.vram_limit = Some(c.a[1]); }
    if c.a[2] != 0 { cfg.chunk_size = c.a[2]; }
    cfg.log = std::sync::Arc::new(|s| eprintln!("umem: {s}"));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Memory::new(cfg)));
    c.ret = match r {
        Ok(Ok(m)) => {
            unsafe {
                let d = m.device();
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default()
                    .queue_family_index(m.queue_family()).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None);
                let pool = match pool { Ok(p) => p, Err(e) => { c.ret = fail(e.into()); return 0; } };
                let queue = d.get_device_queue(m.queue_family(), 0);
                *GPU.lock().unwrap() = Some(Gpu { queue, pool });
            }
            c.o[1] = m.has_capture_replay() as u64;
            c.o[0] = m.device_bias();
            let _ = MEM.set(std::sync::Arc::new(m));
            // umem's bind sender (binds.rs `start_bind_sender`): sparse binds go out beside the renderer, not inside a submission.
            if let Some(m) = MEM.get() { m.start_bind_sender(); }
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

extern "C" fn commit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        match m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])) {
            Ok(b) => { out_block(c, &b); blocks().as_mut().unwrap().insert(b.id, b); 0 }
            Err(e) => fail(e),
        }
    })
}

extern "C" fn commit_attr(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = Kind::from_xbox_attributes(c.a[0] as u32) else { return 1 };
        match m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])) {
            Ok(b) => { out_block(c, &b); blocks().as_mut().unwrap().insert(b.id, b); 0 }
            Err(e) => fail(e),
        }
    })
}

extern "C" fn view(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_ref().unwrap().get(&c.a[0]) { Some(b) => b.clone(), None => return fail(Error::UnknownBlock) };
        m.view(&b, c.a[1], c.a[2], c.a[3] as usize).map_or_else(fail, |_| 0)
    })
}

extern "C" fn unview(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        if c.a[2] & 1 != 0 {
            umem::timeline::left_by_failed_remap(c.a[0], c.a[1]);
            return 0;
        }
        m.unview(c.a[0] as usize, c.a[1]).map_or_else(fail, |_| 0)
    })
}

extern "C" fn decommit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_mut().unwrap().remove(&c.a[0]) { Some(b) => b, None => return fail(Error::UnknownBlock) };
        m.decommit(&b).map_or_else(fail, |_| 0)
    })
}

extern "C" fn protect(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.protect(c.a[0] as usize, c.a[1], prot_of(c.a[2])).map_or_else(fail, |_| 0))
}

extern "C" fn pool_create(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        match m.create_pool(k, c.a[1], c.a[2]) { Ok(p) => { c.o[0] = p.0; 0 } Err(e) => fail(e) }
    })
}
extern "C" fn pool_view(args: *mut c_void) -> i32 {
    // a[4]: 0 = the pool's kind for chunks this view backs, else kind code + 1 (`pool_view_as`).
    // a[5] bits: `POOL_VIEW_HOST_RANGE`, `POOL_VIEW_GPU_ONLY`, `POOL_VIEW_GPU_ONLY_BATCH`,
    // `POOL_VIEW_CPU_BATCH` (`a[1] = *const GpuPoolOp`, `a[2] = count`).
    entry(args, |c, m| {
        let gpu_batch = c.a[5] & POOL_VIEW_GPU_ONLY_BATCH != 0;
        let cpu_batch = c.a[5] & POOL_VIEW_CPU_BATCH != 0;
        if gpu_batch && cpu_batch {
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
                .map(|op| (op.offset, op.len, op.at as usize, op.want.checked_sub(1).and_then(kind_of)))
                .collect();
            let r = if gpu_batch {
                m.pool_view_gpu_only_batch(Pool(c.a[0]), &ops)
            } else {
                m.pool_view_cpu_batch(Pool(c.a[0]), &ops, c.a[5] & POOL_VIEW_HOST_RANGE != 0)
            };
            return r.map_or_else(fail, |_| 0);
        }
        if c.a[5] & POOL_VIEW_HOST_RANGE != 0 {
            m.host_range(c.a[3] as usize, c.a[2]);
        }
        let want = c.a[4].checked_sub(1).and_then(kind_of);
        let r = if c.a[5] & POOL_VIEW_GPU_ONLY != 0 {
            m.pool_view_gpu_only(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        } else {
            m.pool_view_as(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        };
        r.map_or_else(fail, |_| 0)
    })
}
extern "C" fn pool_release(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.pool_release(Pool(c.a[0]), c.a[1], c.a[2]).map_or_else(fail, |_| 0))
}
extern "C" fn pool_destroy(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.destroy_pool(Pool(c.a[0])).map_or_else(fail, |_| 0))
}
extern "C" fn pool_kind(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.pool_chunk_kind(Pool(c.a[0]), c.a[1]).map_or(-1, |k| kind_code(k) as i64))
}

extern "C" fn locate(args: *mut c_void) -> i32 {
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

extern "C" fn stats(args: *mut c_void) -> i32 {
    entry(args, |c, m| { let s = m.stats(); c.o[0] = s.spills; c.o[1] = s.chunks_created; c.o[2] = s.chunks_freed; c.o[3] = m.device_bias(); 0 })
}
extern "C" fn budget(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        let b = m.budget(k);
        c.o[0] = b.heap_budget; c.o[1] = b.heap_usage; c.o[2] = b.held; c.o[3] = b.used;
        0
    })
}

/// Record and run one command buffer on the shared queue (serialised: queues need external sync).
fn gpu_run(m: &Memory, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> std::result::Result<(), Error> {
    let g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    let g = g.as_ref().ok_or(Error::Setup("no gpu context".into()))?;
    let d = m.device();
    unsafe {
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(g.pool).command_buffer_count(1))?[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        f(d, cb);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(), &[mb], &[], &[]);
        d.end_command_buffer(cb)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        // The renderer and its submission thread use the same queue; after umem's queued binds.
        let r = vkback::dev::submit_on(d, g.queue, Some(m), &[cb], None, fence);
        let r = r.and_then(|_| d.wait_for_fences(&[fence], true, u64::MAX));
        d.destroy_fence(fence, None);
        d.free_command_buffers(g.pool, &[cb]);
        r?;
    }
    Ok(())
}

extern "C" fn gpu_copy(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let (Some(s), Some(d)) = (m.locate(c.a[0] as usize), m.locate(c.a[1] as usize)) else { return fail(Error::Invalid("address not mapped")) };
        if s.remaining < c.a[2] || d.remaining < c.a[2] { return fail(Error::Invalid("range crosses mapping")); }
        gpu_run(m, |dev, cb| unsafe {
            dev.cmd_copy_buffer(cb, s.buffer, d.buffer, &[vk::BufferCopy { src_offset: s.offset, dst_offset: d.offset, size: c.a[2] }]);
        }).map_or_else(fail, |_| 0)
    })
}

extern "C" fn gpu_fill(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(d) = m.locate(c.a[0] as usize) else { return fail(Error::Invalid("address not mapped")) };
        if d.remaining < c.a[1] { return fail(Error::Invalid("range crosses mapping")); }
        gpu_run(m, |dev, cb| unsafe { dev.cmd_fill_buffer(cb, d.buffer, d.offset, c.a[1], c.a[2] as u32) }).map_or_else(fail, |_| 0)
    })
}

extern "C" fn last_error(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let s = LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let n = s.len().min((c.a[1] as usize).saturating_sub(1));
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), c.a[0] as *mut u8, n); *(c.a[0] as *mut u8).add(n) = 0; }
    c.ret = n as i64;
    0
}

const FUNCS: [Entry; LIVE_OP_COUNT] = [
    hello, create_bo, map_fd, close_fd, init, commit, commit_attr, view, unview, decommit, protect,
    pool_create, pool_view, pool_release, pool_destroy, pool_kind, locate, stats,
    budget, gpu_copy, gpu_fill, last_error, live_events, live_stats, live_done, live_guards, cpu_read_slow, live_window, live_remap, live_remaps, live_hotkey, live_frame, live_overlay,
    gpu_report,
];

/// `OP_GPU_REPORT`: the device list and the choice `init` would make (same needs: umem with vkback on it).
extern "C" fn gpu_report(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let sel = pe_text(c.a[2], c.a[3]).or_else(umem::gpusel::env_selector);
        let notes = forget_device_select();
        let devs = match umem::gpusel::list() {
            Ok(d) => d,
            Err(e) => {
                *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = e;
                return -5;
            }
        };
        let text = umem::gpusel::report(&devs, sel.as_deref(), umem::gpusel::Needs::umem(true), &notes, c.a[4] == 1);
        if c.a[0] != 0 && text.len() as u64 <= c.a[1] {
            // SAFETY: the PE side's buffer of a1 bytes, alive for the call.
            unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), c.a[0] as *mut u8, text.len()) };
        }
        text.len() as i64
    }));
    c.ret = r.unwrap_or(-999);
    0
}

/// Removes what makes Mesa's device-select layer hide or reorder devices (`DRI_PRIME`, also with `!`;
/// `MESA_VK_DEVICE_SELECT*`), so the report lists every device; one note per variable that was set.
fn forget_device_select() -> Vec<String> {
    // Kept for the process: a second report (the PE side's retry with a bigger buffer) finds them gone.
    static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut notes = NOTES.lock().unwrap_or_else(|p| p.into_inner());
    let names: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k == "DRI_PRIME" || k.starts_with("MESA_VK_DEVICE_SELECT"))
        .collect();
    for k in names {
        let v = std::env::var_os(&k).unwrap_or_default();
        std::env::remove_var(&k);
        notes.push(format!("{k}={} was set; ignored for this list (a run with it set may see fewer devices, in another order)", v.to_string_lossy()));
    }
    notes.clone()
}

pub const fn funcs_ptr() -> &'static [Entry; LIVE_OP_COUNT] {
    &FUNCS
}

pub fn dispatch(op: u32, call: *mut Call) -> i32 {
    if call.is_null() {
        return -1073741811;
    }
    match FUNCS.get(op as usize) {
        Some(f) => f(call.cast()),
        None => -1073741811,
    }
}

// ---- vkback live --------------------------------------------------------------------------

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static LIVE_TX: Mutex<Option<std::sync::mpsc::Sender<Vec<u8>>>> = Mutex::new(None);
static QUEUED: AtomicU64 = AtomicU64::new(0);
static HANDLED: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicBool = AtomicBool::new(false);

fn env_path(name: &str, default: std::path::PathBuf) -> std::path::PathBuf {
    std::env::var_os(name).map(Into::into).unwrap_or(default)
}

/// A line for vk.log and stderr, written by a thread of its own: the renderer's per-60-frames
/// summary (about 50 lines) written in place took hundreds of ms when the disk was busy
/// (greenfield/main-cpu g27/g28, latency trace).
fn log_line(s: &str) {
    static TX: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<String>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let _ = std::thread::Builder::new().name("vkback-log".into()).spawn(move || {
            use std::io::Write;
            let mut file = std::env::var_os("VKB_LIVE_LOG").and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
            while let Ok(line) = rx.recv() {
                let _ = writeln!(std::io::stderr(), "{line}");
                if let Some(f) = file.as_mut() {
                    let _ = writeln!(f, "{line}");
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|p| p.into_inner()).send(s.to_owned());
}

fn renderer(rx: std::sync::mpsc::Receiver<Vec<u8>>) {
    // umem comes up with the title's first GPU allocation, usually before any GPU call.
    let m = loop {
        if let Some(m) = MEM.get() {
            break m.clone();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    umem::set_warn_sink(Box::new(|s: &str| log_line(s)));
    vkback::hotkey::set_sink(Box::new(|s: &str| log_line(s)));
    let dir = env_path("VKB_LIVE_DIR", {
        #[cfg(unix)]
        { std::path::PathBuf::from("/tmp/vkback-live") }
        #[cfg(windows)]
        { std::env::temp_dir().join("vkback-live") }
    });
    let _ = std::fs::create_dir_all(&dir);
    // The translations live in the shader store (vkback shaderdb.rs: one SQLite file per translator
    // key, `<store>/db/`), read and written there directly: the run folder holds no shader cache
    // and no containers. Without a store (VKB_SHADER_STORE=0, a cold-cache run) the database is the
    // run's own, one file in its folder.
    // VKB_LIVE_CACHE names another folder for the translations databases (`vk-store warm` reads it
    // too). Owner: shader-db agent (2026-11-28; the variable is older, it named the run's cache
    // folder). Reason: a run with a cold translation cache that still has the store's containers
    // and recorded pipelines (the cold-cache test), and tests beside a store in use. Removal: not
    // planned (a path, not an A/B switch).
    let store = vkback::shaderstore::dir();
    let legacy = vkback::shaderstore::legacy_dir();
    let live_cache = std::env::var_os("VKB_LIVE_CACHE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let db_base = live_cache.clone().unwrap_or_else(|| store.as_deref().map_or_else(|| dir.join("shader-db"), vkback::shaderstore::db_base));
    // translate-dir (greenfield/vkback/translate, built with `diagnostics` for the loop limit) and
    // dxil-probe (greenfield/vkback/tools/probe.cpp): VKB_TRANSLATE_DIR / VKB_DXIL_PROBE, else
    // ~/.cache/boxon-vulkan/bin, $XDG_DATA_HOME/boxon/vkback (or ~/.local/share/boxon/vkback).
    let translate_dir: std::path::PathBuf = std::env::var_os("VKB_TRANSLATE_DIR")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .unwrap_or_else(|| vkback::shader::installed_tool("translate-dir").unwrap_or_else(|| vkback::shader::default_tool_path("translate-dir")));
    let probe: std::path::PathBuf = std::env::var_os("VKB_DXIL_PROBE")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .unwrap_or_else(|| vkback::shader::installed_tool("dxil-probe").unwrap_or_else(|| vkback::shader::default_tool_path("dxil-probe")));
    // The cache is kept per translator build and per value of every switch the translator reads
    // (translate-dir --fingerprint): `shader::cache_folder`, which `vk-store warm` uses too. No
    // key, no start: any fallback name would share one database between translators.
    let (folder, build) = match vkback::shader::cache_folder(&translate_dir, &probe) {
        Ok(k) => k,
        Err(e) => {
            log_line(&format!("vkback live: renderer did not start: no shader cache key: {e}"));
            eprintln!("vkback live: ERROR renderer did not start: no shader cache key: {e}");
            STOPPED.store(true, Relaxed);
            return;
        }
    };
    let db = vkback::shaderdb::tr_path(&db_base, &folder);
    let legacy_source = legacy.as_deref().map(vkback::shaderstore::source_path).filter(|p| p.is_file());
    let legacy_db = if live_cache.is_none() && store.is_some() {
        legacy.as_deref().map(|d| vkback::shaderdb::tr_path(&vkback::shaderstore::db_base(d), &folder)).filter(|p| p.is_file())
    } else {
        None
    };
    log_line(&format!("vkback live: translator {} (build {build}), shader cache {folder}: {}", translate_dir.display(), db.display()));
    // Opens no file here: the databases are read on the translation threads and written on the
    // writer thread this starts (vkback shaderdb.rs names the thread of every access).
    let tools = vkback::shader::Tools::live(store.as_deref().map(vkback::shaderstore::source_path), db, translate_dir, probe)
        .with_legacy(legacy_source, legacy_db);
    // Fail closed: a run without one of the tools gives a wrong picture that looks like a renderer
    // bug (rect-gs: the half-square grid, plan item 5), so the renderer refuses to start, loudly
    // in vk.log and on stderr (the run's log.txt), instead of a run that wastes its GPU minutes.
    let missing = tools.missing();
    if !missing.is_empty() {
        for l in &missing {
            log_line(&format!("vkback live: renderer did not start: {l}"));
            eprintln!("vkback live: ERROR renderer did not start: {l}");
        }
        STOPPED.store(true, Relaxed);
        return;
    }
    let heap_slots = std::env::var("VKB_HEAP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_245_184);
    let cfg = vkback::Config { tools, capture: dir.clone(), shaders: vec![], skip_upload: Default::default(), heap_slots, heap_addrs: Default::default() };
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<vkback::live::Live, String> {
        let dev = vkback::dev::Dev::from_umem(m.clone())?;
        let tm = vkback::tmem::TitleMemory::new(m.clone());
        let be = vkback::VulkanBackend::with_dev(cfg, dev, Some(tm))?;
        Ok(vkback::live::Live::new(be, Box::new(|s: &str| log_line(s))))
    }));
    let mut live = match made {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => {
            log_line(&format!("vkback live: renderer did not start: {e}"));
            STOPPED.store(true, Relaxed);
            return;
        }
        Err(_) => {
            log_line("vkback live: renderer panicked while starting");
            STOPPED.store(true, Relaxed);
            return;
        }
    };
    {
        // The title waits for our fences: nothing may be dropped, the title is the brake.
        live.lag_limit = u64::MAX;
        live.on_submit = Some(Box::new(|serial| {
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).submits.push_back((serial, std::time::Instant::now()));
            fence_state().1.notify_all();
        }));
        live.on_stamps = Some(Box::new(|serial, stamps| {
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).stamps.extend(stamps.into_iter().map(|s| (serial, s)));
        }));
        live.on_signal = Some(Box::new(|serial, fence, value| {
            SIGNALS.fetch_add(1, Relaxed);
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).signals.push_back((serial, fence, value));
            fence_state().1.notify_all();
        }));
        let dev = live.be.d.dev.clone();
        let timeline = live.be.timeline();
        std::thread::Builder::new().name("vkback-fences".into()).spawn(move || watcher(dev, timeline)).ok();
        log_line("vkback live: the title's fences are answered from the timeline");
    }
    log_line(&format!("vkback live: renderer up on {} (events from the title follow)", live.be.d.name));
    // The list stage on a thread of its own (vkback live/liststage.rs): the title's batches go through
    // it in order, the renderer gets them as `Decoded` and hands each back when it is done with it.
    let (dtx, drx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let (btx, brx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let Some(dec) = live.take_decoder() else { return };
    if let Err(e) = std::thread::Builder::new().name("vkback-decode".into()).spawn(move || decoder(dec, rx, dtx, brx)) {
        log_line(&format!("vkback live: renderer did not start: no thread for the list stage: {e}"));
        STOPPED.store(true, Relaxed);
        return;
    }
    loop {
        // A queue held behind a page-mapping copy goes on once it is mapped, also while no event
        // comes (vkback maporder.rs): an idle tick every 2 ms.
        let d = match drx.recv_timeout(std::time::Duration::from_millis(2)) {
            Ok(d) => d,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.poll_held())).is_err() {
                    log_line("vkback live: renderer panicked in its idle tick; it stops (the title goes on)");
                    STOPPED.store(true, Relaxed);
                    vkback::maporder::stop();
                    while let Ok(d) = drx.recv() {
                        QUEUED.fetch_sub(d.len() as u64, Relaxed);
                    }
                    return;
                }
                continue;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let n = d.len() as u64;
        live.lag = QUEUED.load(Relaxed).saturating_sub(n);
        vkback::lat::ev("bstart", n, live.lag);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.run(&d)));
        vkback::lat::ev("bend", n, 0);
        DRAWS.store(live.be.draws, Relaxed);
        DISPATCHES.store(live.be.dispatches, Relaxed);
        BUSY_US.store(live.busy_us, Relaxed);
        QUEUED.fetch_sub(n, Relaxed);
        HANDLED.fetch_add(1, Relaxed);
        let _ = btx.send(d);
        if r.is_err() {
            log_line("vkback live: renderer panicked on a batch; it stops (the title goes on)");
            STOPPED.store(true, Relaxed);
            vkback::maporder::stop();
            // Keep draining so the title never waits on us.
            while let Ok(d) = drx.recv() {
                QUEUED.fetch_sub(d.len() as u64, Relaxed);
            }
            return;
        }
    }
}

/// The list stage's thread: each batch of the title through `Decoder::decode`, on to the renderer;
/// the batches the renderer is done with come back for their buffers (`Decoder::reuse`).
fn decoder(mut dec: vkback::live::Decoder, rx: std::sync::mpsc::Receiver<Vec<u8>>, tx: std::sync::mpsc::Sender<vkback::live::Decoded>, back: std::sync::mpsc::Receiver<vkback::live::Decoded>) {
    while let Ok(b) = rx.recv() {
        let n = b.len() as u64;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while let Ok(d) = back.try_recv() {
                dec.reuse(d);
            }
            dec.decode(b)
        }));
        let sent = match r {
            Ok(d) => tx.send(d).is_ok(),
            Err(_) => {
                log_line("vkback live: the list stage panicked on a batch; the renderer stops (the title goes on)");
                false
            }
        };
        if !sent {
            // The renderer is gone, or this stage is: keep draining so the title never waits on us.
            STOPPED.store(true, Relaxed);
            QUEUED.fetch_sub(n, Relaxed);
            while let Ok(b) = rx.recv() {
                QUEUED.fetch_sub(b.len() as u64, Relaxed);
            }
            return;
        }
    }
}

extern "C" fn live_events(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if STOPPED.load(Relaxed) {
            return 1;
        }
        let data = unsafe { std::slice::from_raw_parts(c.a[0] as *const u8, c.a[1] as usize) }.to_vec();
        // Bounded: past 1 GiB queued the title waits (the renderer drops lists long before that).
        while QUEUED.load(Relaxed) > (1 << 30) && !STOPPED.load(Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut tx = LIVE_TX.lock().unwrap_or_else(|p| p.into_inner());
        if tx.is_none() {
            let (t, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new().name("vkback-live".into()).spawn(move || renderer(rx)).ok();
            *tx = Some(t);
        }
        QUEUED.fetch_add(data.len() as u64, Relaxed);
        vkback::frec::add(vkback::frec::C::RecvBytes, data.len() as u64);
        vkback::lat::ev("recv", data.len() as u64, QUEUED.load(Relaxed));
        let _ = tx.as_ref().unwrap().send(data);
        c.o[0] = QUEUED.load(Relaxed);
        0
    }));
    c.ret = r.unwrap_or(-999);
    0
}

/// A page-mapping copy registered, or about to be mapped (`OP_LIVE_REMAP`, vkback maporder.rs).
extern "C" fn live_remap(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let seq = c.a[0];
    c.ret = 0;
    match c.a[3] {
        REMAP_APPLYING => vkback::maporder::applied(seq),
        what => {
            let n = c.a[2] as usize;
            let ranges: Vec<(u64, u64)> = if n == 0 || c.a[1] == 0 {
                vec![]
            } else {
                let p = unsafe { std::slice::from_raw_parts(c.a[1] as *const u64, 2 * n) };
                p.chunks_exact(2).map(|r| (r[0], r[1])).collect()
            };
            // Deferred only while a renderer runs to release it.
            let deferred = what == REMAP_DEFERRED && LIVE_TX.lock().unwrap_or_else(|p| p.into_inner()).is_some() && !STOPPED.load(Relaxed);
            if !vkback::maporder::register(seq, ranges, deferred) || !deferred || what != REMAP_DEFERRED {
                c.ret = 1;
            }
        }
    }
    0
}

/// The PE remapper's wait for released page-mapping copies (`OP_LIVE_REMAPS`).
extern "C" fn live_remaps(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    if STOPPED.load(Relaxed) {
        vkback::maporder::stop();
    }
    let out = unsafe { std::slice::from_raw_parts_mut(c.a[0] as *mut u64, c.a[1] as usize) };
    c.ret = vkback::maporder::take_released(out, std::time::Duration::from_millis(c.a[2]), c.a[3]) as i64;
    0
}

fn fill_overlay_outputs(c: &mut Call) {
    c.o[0] = vkback::config_overlay::is_open() as u64;
    let (scale_bits, fps_limit, upscaler) = vkback::config_overlay::live_pe_outputs();
    c.o[1] = scale_bits;
    c.o[2] = fps_limit;
    c.o[3] = upscaler;
}

/// A hotkey went down on the PE side (`vkback::hotkey`): only counts a request, never waits.
extern "C" fn live_hotkey(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    vkback::hotkey::key(c.a[0] as u32);
    fill_overlay_outputs(c);
    c.ret = 0;
    0
}

/// Overlay navigation/toggle and live config sync (`OP_LIVE_OVERLAY`).
extern "C" fn live_overlay(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    match c.a[0] {
        1 => vkback::config_overlay::nav(c.a[1]),
        2 if c.a[1] != 0 && c.a[2] > 0 && c.a[2] <= 4096 => {
            let bytes = unsafe { std::slice::from_raw_parts(c.a[1] as *const u8, c.a[2] as usize) };
            if let Ok(s) = std::str::from_utf8(bytes) {
                vkback::config_overlay::set_storage_hint(s);
            }
        }
        _ => {}
    }
    fill_overlay_outputs(c);
    c.ret = 0;
    0
}

/// The PE side's note of a title present (`OP_LIVE_FRAME`, vkback frec.rs): stored, never waits.
extern "C" fn live_frame(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    // The Linux id of the title's presenting thread (this call runs on it): frames.py reads that
    // thread's CPU time from sched.txt.
    #[cfg(unix)]
    let tid = unsafe { libc::gettid() } as u64;
    #[cfg(windows)]
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    vkback::frec::pe_frame(c.a[0], [c.a[1], c.a[2], c.a[3], c.a[4], c.a[5], tid]);
    c.ret = 0;
    0
}

/// The title's window, to present into (`vkback::present`).
extern "C" fn live_window(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    log_line(&format!("vkback live: the title's window {:#x} is X window {:#x} (client {}x{})", c.a[1], c.a[0], c.a[2], c.a[3]));
    #[cfg(unix)]
    vkback::present::set_game_window(c.a[0]);
    #[cfg(windows)]
    vkback::present::set_game_window(c.a[1]);
    c.ret = 0;
    0
}

extern "C" fn cpu_read_slow(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.kinds_in(c.a[0] as usize, c.a[1]).iter().any(|k| matches!(k, Kind::Vram | Kind::GttWriteCombined)) as i64
    })
}

/// The ranges vkback wants guarded (`vkback::texwatch::GUARD_REQUESTS`).
extern "C" fn live_guards(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let out = c.a[0] as *mut u64;
    let v = vkback::texwatch::take_requests(c.a[1] as usize);
    for (i, &(a, n)) in v.iter().enumerate() {
        unsafe {
            *out.add(2 * i) = a;
            *out.add(2 * i + 1) = n;
        }
    }
    c.ret = v.len() as i64;
    0
}

extern "C" fn live_stats(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    c.o[0] = QUEUED.load(Relaxed);
    c.o[1] = HANDLED.load(Relaxed);
    c.o[2] = STOPPED.load(Relaxed) as u64;
    c.o[3] = DRAWS.load(Relaxed);
    c.o[4] = BUSY_US.load(Relaxed);
    c.o[5] = GPU_BUSY_US.load(Relaxed) | (DISPATCHES.load(Relaxed) << 40);
    c.ret = 0;
    0
}

// ---- standalone: fences from the timeline -----------------------------------------------------

static DRAWS: AtomicU64 = AtomicU64::new(0);
static SIGNALS: AtomicU64 = AtomicU64::new(0);
static REACHED: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static BUSY_US: AtomicU64 = AtomicU64::new(0);
/// Time with GPU work outstanding: the sum over submits of (done - max(submitted, previous done)).
static GPU_BUSY_US: AtomicU64 = AtomicU64::new(0);


#[derive(Default)]
struct Fences {
    /// Submits not seen done yet: (serial, when).
    submits: std::collections::VecDeque<(u64, std::time::Instant)>,
    /// Queue signals not reached yet: (serial, fence, value), in order.
    signals: std::collections::VecDeque<(u64, u64, u64)>,
    /// Reached, not yet handed to the title's side: (fence, value).
    ready: Vec<(u64, u64)>,
    /// Timestamps to write once the timeline reaches their serial (vkback `stamps`).
    stamps: std::collections::VecDeque<(u64, (u64, u8, u32, u64))>,
    done: u64,
}

fn fence_state() -> &'static (Mutex<Fences>, std::sync::Condvar) {
    static S: OnceLock<(Mutex<Fences>, std::sync::Condvar)> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Waits for each submit's serial on the timeline; moves the signals it reaches to `ready`.
fn watcher(dev: ash::Device, timeline: vk::Semaphore) {
    let (m, cv) = fence_state();
    let mut last_done = std::time::Instant::now();
    loop {
        let next = {
            let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                let done = f.done;
                // Timestamps of completed work first, then the fences behind it: the PE side writes
                // them (as the D3D12 path does when a list has run, with its clocks) before it moves
                // the fences that follow in `ready`. A stamp is the pair (DONE_STAMP_GPU or
                // DONE_STAMP_SYSTEM, address).
                while f.stamps.front().is_some_and(|s| s.0 <= done) {
                    let (_, (address, kind, count, stride)) = f.stamps.pop_front().unwrap();
                    let tag = if kind == 2 { DONE_STAMP_SYSTEM } else { DONE_STAMP_GPU };
                    for i in 0..u64::from(count) {
                        f.ready.push((tag, address + i * stride));
                    }
                }
                while f.signals.front().is_some_and(|s| s.0 <= done) {
                    let (_, fence, value) = f.signals.pop_front().unwrap();
                    REACHED.fetch_add(1, Relaxed);
                    f.ready.push((fence, value));
                }
                if !f.ready.is_empty() {
                    cv.notify_all();
                }
                if let Some(&(s, _)) = f.submits.front() {
                    break s;
                }
                f = cv.wait_timeout(f, std::time::Duration::from_millis(5)).unwrap_or_else(|p| p.into_inner()).0;
            }
        };
        let sems = [timeline];
        let vals = [next];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
        match unsafe { dev.wait_semaphores(&info, 50_000_000) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => continue,
            Err(e) => {
                log_line(&format!("vkback live: timeline wait failed ({e}); fences are answered at once from now on"));
                let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
                f.done = u64::MAX;
                f.submits.clear();
                continue;
            }
        }
        let now = std::time::Instant::now();
        let reached = unsafe { dev.get_semaphore_counter_value(timeline) }.unwrap_or(next).max(next);
        vkback::lat::ev("reached", reached, next);
        let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
        while let Some(&(s, at)) = f.submits.front() {
            if s > reached {
                break;
            }
            f.submits.pop_front();
            let from = at.max(last_done);
            GPU_BUSY_US.fetch_add(now.saturating_duration_since(from).as_micros() as u64, Relaxed);
            last_done = now;
        }
        f.done = f.done.max(reached);
        cv.notify_all();
    }
}

extern "C" fn live_done(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let (m, cv) = fence_state();
    let out = c.a[0] as *mut u64;
    let cap = c.a[1] as usize;
    let wait = std::time::Duration::from_millis(c.a[2]);
    let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
    if cap == 0 {
        // Counters: signals seen, reached, submits pending, last serial done.
        c.o[0] = SIGNALS.load(Relaxed);
        c.o[1] = REACHED.load(Relaxed);
        c.o[2] = f.submits.len() as u64;
        c.o[3] = f.done;
        c.o[4] = f.signals.len() as u64;
        c.ret = 0;
        return 0;
    }
    if f.ready.is_empty() {
        f = cv.wait_timeout(f, wait).unwrap_or_else(|p| p.into_inner()).0;
    }
    let n = f.ready.len().min(cap);
    if n > 0 {
        vkback::lat::ev("handed", n as u64, f.ready[0].0);
    }
    for (i, (fence, value)) in f.ready.drain(..n).enumerate() {
        unsafe {
            *out.add(2 * i) = fence;
            *out.add(2 * i + 1) = value;
        }
    }
    c.ret = n as i64;
    0
}

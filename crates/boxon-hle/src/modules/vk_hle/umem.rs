//! `BOXON_UMEM=1`: title GPU memory is GPU memory (greenfield, `umem`).
//!
//! The runtime's GPU-attribute allocations get a dma-buf buffer object (GTT, host cached) mapped over
//! the committed range, at the same address. The D3D12 path above reads and writes it through the
//! same CPU pointers as before. The Linux side is `libumem_unix.so` (umem + its own Vulkan device),
//! loaded into the Wine process by path (`BOXON_UMEM_SO`) through
//! `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)` and called through ntdll's
//! `__wine_unix_call_dispatcher`.
//!
//! Environment:
//! - On under Wine (`BOXON_UMEM`); `BOXON_UMEM_SO` the path of the .so
//!   (default `/tmp/libumem_unix.so`).
//! - Placement by the title's attributes (umem's kinds; dynamic `vram_limit` scaled by device VRAM).
//! - 8 GiB per allocation and 16 GiB in all: what
//!   is not taken stays ordinary memory.
//!
//! Write watching: umem's mappings are not in the kernel's write watch, so `boxon-gpu-vk` is told
//! ([`boxon_gpu_vk::title_umem_mapped`]) to guard these ranges like views (read-only blocks and
//! a fault handler) and not to ask `GetWriteWatch`.
//!
//! The physical page pool (always with umem): one umem pool (offset
//! space [`POOL_SPACE`], backed lazily in 64 MiB buffer objects)
//! holds the pages of every `XMemAllocatePhysicalPages` allocation, each at a chunk-aligned range of
//! offsets of its own ([`pool_alloc`]). The sections stay for Wine's bookkeeping: a view the title
//! maps is still a `MapViewOfFile3` view of its section (Wine and the guards keep seeing a mapped
//! view, VirtualProtect works on it), and the pool's pages are mapped over it at once
//! ([`pool_show`]); before Wine unmaps it, umem does ([`pool_hide`]). The section's own (file)
//! pages are never touched. Writes of ours to pages (DirectStorage, the GPU side's writes beside
//! the title's views) go through the pool's window, a reservation of [`POOL_SPACE`] bytes where
//! pool offset `o` is at `window + o` ([`pool_window`]). An allocation's range is released (its
//! buffer objects freed) when the last of its pages is freed and unmapped (its section is dropped);
//! no page is reused before, so new pages read zeros as on sections. Shaders reach pool pages
//! through umem's title window, where every GPU-visible title view is bound at its own address.
//! Views in CPU-only spaces (#236) and the pool's window (#260) are not bound.
//! 16 GiB at most: allocations past it stay on their sections. The title maps
//! nearly all its pages into views at load (7.1 GB within 20 s), and a GTT buffer object is resident from its
//! allocation, so lazy chunks save little: what the pool takes is RAM (sections were resident only where touched).
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The unix library's call codes and argument block: one definition for both sides (they were copied
/// here by hand until flatimpl renumbered them, 2026-11-29).
#[allow(dead_code)]
mod codes {
    include!("../../../../../greenfield/wine/codes.rs");
}
use codes::{
    Call, OP_BUDGET, OP_COMMIT_ATTR, OP_CPU_READ_SLOW, OP_DECOMMIT, OP_GPU_REPORT, OP_HELLO, OP_INIT, OP_LAST_ERROR,
    OP_POOL_CREATE, OP_POOL_KIND, OP_POOL_RELEASE, OP_POOL_VIEW, OP_STATS, OP_UNVIEW,
};
pub(crate) use codes::GpuPoolOp;

const MIB: u64 = 1 << 20;

struct Client {
    dispatch: boxon_gpu_vk::unixgate::Dispatcher,
    funcs: u64,
    max_alloc: u64,
    max_total: u64,
}

static CLIENT: OnceLock<Option<Client>> = OnceLock::new();

/// Per kind (VRAM, GTT cached, GTT write-combined): blocks, bytes.
static BLOCKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BYTES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ERRORS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static SKIPPED_BYTES: AtomicU64 = AtomicU64::new(0);
static PARTIAL: AtomicU64 = AtomicU64::new(0);

struct Mine {
    block: u64,
    len: usize,
    kind: usize,
}

fn mine() -> MutexGuard<'static, BTreeMap<usize, Mine>> {
    static M: Mutex<BTreeMap<usize, Mine>> = Mutex::new(BTreeMap::new());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

fn enabled_for(vulkan_backend: bool, umem_enabled_unless_zero: bool) -> bool {
    vulkan_backend && umem_enabled_unless_zero
}

/// Whether title GPU memory is umem's: active by default (`BOXON_UMEM=0` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled_for(
            true,
            boxon_core::env::enabled_unless_zero("BOXON_UMEM"),
        )
    })
}


fn client() -> Option<&'static Client> {
    CLIENT.get_or_init(|| if enabled() { load() } else { None }).as_ref()
}

/// Dynamic VRAM cap sentinel passed in `OP_INIT` (`a[1] = 0`).
///
/// INVARIANT (#312): Passing `0` lets `umem` size `Config::vram_limit` dynamically from the
/// active device's `DEVICE_LOCAL` VRAM heap (`gpusel::effective_vram_limit`: `max(3584 MiB,
/// vram - 4096 MiB)` on >= 12 GiB GPUs, keeping at least 4 GiB reserved for `vkback` arenas and
/// render targets, while clamping <= 2560 MiB on <= 10 GiB GPUs and <= 1536 MiB on <= 8 GiB GPUs).
const TITLE_VRAM_DYNAMIC: u64 = 0;

/// The GPU selector for the direct Vulkan engine (boxon-core `Config::gpu`: `BOXON_GPU`, else boxon.toml
/// `[gpu] device`), as the user wrote it: umem parses it on the unix side (greenfield/umem/src/gpusel.rs).
/// The one `boxon run` recorded at start, else the config read now.
fn configured_gpu() -> Option<String> {
    if let Some(recorded) = crate::recorded_gpu_selector() {
        return recorded;
    }
    match boxon_core::Config::load() {
        Ok(c) => c.gpu.map(|g| g.selector),
        Err(e) => {
            tracing::warn!("umem: config not read ({e:#}); GPU selector from BOXON_GPU only");
            boxon_core::env::var("BOXON_GPU").filter(|v| !v.trim().is_empty())
        }
    }
}

fn load() -> Option<Client> {
    let (dispatch, funcs) = boxon_gpu_vk::unixgate::open_vkback()?;
    let c = Client {
        dispatch,
        funcs,
        // Allocation caps (`BOXON_UMEM_MAX_ALLOC_MB` / `BOXON_UMEM_MAX_TOTAL_MB` defaults).
        max_alloc: 8192 * MIB,
        max_total: 16384 * MIB,
    };
    let mut init = Call::default();
    // umem binds every title byte into sparse windows at `title address + bias` (its only mode since flatimpl;
    // umem `BIAS_REQUEST`), so a range of title addresses is one GPU range whatever buffer objects back it, and
    // shaders read title memory by address through the title window. Without it a buffer view over two buffer
    // objects was cut where the first ends (vk39: 1.26M views over 4 MiB cut); it cost nothing (vk51 16.3 fps
    // against vk34 16.0 fps, geometry.md, round 4).
    init.a[1] = TITLE_VRAM_DYNAMIC;
    // The GPU (docs/gpu-selection.md): umem logs the device list and its choice; a selector naming a device
    // that cannot run the engine, or no able device at all, fails init with the reason (last_error).
    let gpu = configured_gpu();
    if let Some(g) = &gpu {
        init.a[4] = g.as_ptr() as u64;
        init.a[5] = g.len() as u64;
        // Libraries from before GPU selection report no table size and ignore a4/a5.
        if call(&c, OP_HELLO, &[]).o[2] == 0 {
            tracing::warn!(in_process = boxon_gpu_vk::unixgate::use_in_process(), selector = %g, "umem: this unix library predates GPU selection and ignores the GPU setting (rebuild and reinstall it)");
        }
    }
    // SAFETY: `init` and `gpu` outlive the synchronous call through `unixgate`.
    let st = unsafe { boxon_gpu_vk::unixgate::dispatch(c.dispatch, c.funcs, OP_INIT, (&raw mut init).cast()) };
    if st != 0 || init.ret != 0 {
        tracing::warn!(
            "{}",
            boxon_gpu_vk::unixgate::format_bridge_init_error(st, init.ret, &last_error(&c))
        );
        return None;
    }
    tracing::info!(
        in_process = boxon_gpu_vk::unixgate::use_in_process(),
        capture_replay = init.o[1],
        device_bias = %format!("{:#x}", init.o[0]),
        "umem: on (title GPU memory placed by umem by its attributes, dynamic VRAM limit from device heap)"
    );
    std::thread::Builder::new().name("umem-summary".into()).spawn(summary).ok();
    super::cpuprobe::start();
    Some(c)
}

/// The direct Vulkan engine's GPU list and the device it would choose for `selector` (None: the unix
/// side reads `BOXON_GPU`), as text or JSON (umem gpusel `report`), for `boxon config`.
pub fn gpu_report(selector: Option<&str>, json: bool) -> Result<String, String> {
    let Some((dispatch, funcs)) = boxon_gpu_vk::unixgate::open_vkback() else {
        return Err("the direct Vulkan unix bridge could not be opened".into());
    };
    let c = Client { dispatch, funcs, max_alloc: 0, max_total: 0 };
    let hello = call(&c, OP_HELLO, &[]);
    if hello.ret != 0 || hello.o[2] <= u64::from(OP_GPU_REPORT) {
        return Err("the Vulkan bridge has no GPU report (an older build, or umem-unix): rebuild and reinstall libvkback_unix.so".into());
    }
    let (sp, sl) = selector.map_or((0, 0), |s| (s.as_ptr() as u64, s.len() as u64));
    let mut cap = 16 * 1024;
    loop {
        let mut buf = vec![0u8; cap];
        let r = call(&c, OP_GPU_REPORT, &[buf.as_mut_ptr() as u64, cap as u64, sp, sl, u64::from(json)]);
        if r.ret < 0 {
            return Err(format!("GPU report failed ({}): {}", r.ret, last_error(&c)));
        }
        let n = r.ret as usize;
        if n <= cap {
            buf.truncate(n);
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
        cap = n;
    }
}

/// Returns `true` when any byte of `[at, at + len)` is backed by slow-CPU-read memory
/// (VRAM or write-combined GTT) according to `umem`, without emitting a warning (#220).
/// Returns `false` when `umem` is inactive or the range is cached host RAM.
pub(crate) fn is_cpu_read_slow(at: usize, len: usize) -> bool {
    let Some(Some(c)) = CLIENT.get() else { return false };
    call(c, OP_CPU_READ_SLOW, &[at as u64, len as u64]).ret == 1
}

/// The checked entry point for CPU reads of title memory by our own code (HLE): false when part
/// of `[at, at + len)` is VRAM or write-combined GTT (0.02-0.16 GB/s for the CPU), which the
/// caller should not read in place. Such reads are counted per caller, with a warning once per
/// caller per 5 s: "CPU read of VRAM: X MB by <caller>". True without umem (or with a unix
/// library that cannot tell: umem-unix).
pub(crate) fn cpu_read_ok(at: usize, len: usize, caller: &'static str) -> bool {
    let Some(Some(c)) = CLIENT.get() else { return true };
    if call(c, OP_CPU_READ_SLOW, &[at as u64, len as u64]).ret != 1 {
        return true;
    }
    static SLOW: Mutex<Vec<(&'static str, u64, Option<std::time::Instant>)>> = Mutex::new(Vec::new());
    let mut v = SLOW.lock().unwrap_or_else(|e| e.into_inner());
    let i = v.iter().position(|e| e.0 == caller).unwrap_or_else(|| {
        v.push((caller, 0, None));
        v.len() - 1
    });
    let e = &mut v[i];
    e.1 += len as u64;
    let now = std::time::Instant::now();
    if e.2.is_none_or(|t| now.duration_since(t).as_secs() >= 5) {
        tracing::warn!("CPU read of VRAM: {:.1} MB by {caller} (VRAM/write-combined GTT reads at 0.02-0.16 GB/s)", e.1 as f64 / MIB as f64);
        e.1 = 0;
        e.2 = Some(now);
    }
    false
}

fn call(c: &Client, op: u32, a: &[u64]) -> Call {
    let mut call = Call::default();
    call.a[..a.len()].copy_from_slice(a);
    // SAFETY: the dispatcher of ntdll with the table the library exported; `call` outlives it.
    let st = unsafe { boxon_gpu_vk::unixgate::dispatch(c.dispatch, c.funcs, op, (&raw mut call).cast()) };
    if st != 0 {
        call.ret = -0x1000_0000 - i64::from(st);
    }
    call
}

fn last_error(c: &Client) -> String {
    // 1 KiB: GPU selection errors name every device and what it lacks.
    let mut buf = [0u8; 1024];
    call(c, OP_LAST_ERROR, &[buf.as_mut_ptr() as u64, 1024]);
    String::from_utf8_lossy(&buf[..buf.iter().position(|&b| b == 0).unwrap_or(0)]).into_owned()
}

fn summary() {
    loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        let Some(Some(c)) = CLIENT.get() else { return };
        let s = call(c, OP_STATS, &[]);
        let kinds = ["vram", "gtt", "gtt-wc"];
        let per: Vec<String> = (0..3).map(|k| format!("{} {} blocks {} MB", kinds[k], BLOCKS[k].load(Ordering::Relaxed), BYTES[k].load(Ordering::Relaxed) / MIB)).collect();
        tracing::info!(
            "umem: {} | spills {} chunks {} (freed {}) | not taken {} ({} MB) partial decommits {} | errors {}",
            per.join(", "),
            s.o[0],
            s.o[1],
            s.o[2],
            SKIPPED.load(Ordering::Relaxed),
            SKIPPED_BYTES.load(Ordering::Relaxed) / MIB,
            PARTIAL.load(Ordering::Relaxed),
            ERRORS.load(Ordering::Relaxed),
        );
        if let Some(l) = super::memoutside::line() {
            tracing::info!("{l}");
        }
        if let Some(p) = POOL.get().and_then(Option::as_ref) {
            // What umem holds in use beyond our commits is the pool's backing (window included).
            let used: u64 = (0..3).map(|k| call(c, OP_BUDGET, &[k]).o[3]).sum();
            let commits: u64 = BYTES.iter().map(|b| b.load(Ordering::Relaxed)).sum();
            tracing::info!(
                "umem pool: {} allocations {} MB, backed {} MB | views shown {} hidden {} | window pages {} | pool errors {}",
                p.allocations.load(Ordering::Relaxed),
                p.allocated.load(Ordering::Relaxed) / MIB,
                used.saturating_sub(commits) / MIB,
                POOL_SHOWN.load(Ordering::Relaxed),
                POOL_HIDDEN.load(Ordering::Relaxed),
                POOL_WINDOWED.load(Ordering::Relaxed),
                POOL_ERRORS.load(Ordering::Relaxed),
            );
            // Placement census (row 5a): MB of pool pages per set of view-space classes they were shown in.
            tracing::info!(
                "umem pool pages by view space (cached CPU views over VRAM/WC chunks {} MB): {}",
                POOL_CPU_OVER_SLOW.load(Ordering::Relaxed) >> 20,
                super::viewspace::line()
            );
        }
    }
}

/// Blocks and bytes umem holds now (tested by `xmem`'s `umem_backs_gpu_allocations` test).
#[cfg(test)]
pub(crate) fn totals() -> (u64, u64) {
    (BLOCKS.iter().map(|b| b.load(Ordering::Relaxed)).sum(), BYTES.iter().map(|b| b.load(Ordering::Relaxed)).sum())
}

/// The title's allocation `[at, at + len)` is committed (read-write when `readwrite`, else with the
/// host protection `host`): put a buffer object under it if its attributes say GPU memory.
/// Returns whether umem took it.
pub(crate) fn commit_range(attributes: u32, host: u32, readwrite: bool, at: usize, len: usize) -> bool {
    let Some(c) = client() else { return false };
    let len64 = len as u64;
    if len < 64 << 10 || !at.is_multiple_of(4096) || !len.is_multiple_of(4096) {
        return false;
    }
    // CPU-only attributes are not ours (the call tells: ret 1), but test the sizes first.
    let total: u64 = BYTES.iter().map(|b| b.load(Ordering::Relaxed)).sum();
    if len64 > c.max_alloc || total + len64 > c.max_total {
        SKIPPED.fetch_add(1, Ordering::Relaxed);
        SKIPPED_BYTES.fetch_add(len64, Ordering::Relaxed);
        tracing::warn!(at = format_args!("{at:#x}"), mb = len64 / MIB, total_mb = total / MIB, "umem: allocation left ordinary (over the limits)");
        // The GPU can't see memory left ordinary (shaders read 0 there by address): rule 32.
        crate::loud::fail("umem: title allocation left ordinary, over our limits (GPU can't see it)", || format!("at {at:#x} len {len:#x} attributes {attributes:#x} total {total:#x}, limits {:#x}/{:#x}", c.max_alloc, c.max_total));
        return false;
    }
    let prot = if readwrite {
        2
    } else {
        match host {
            0 | 1 => 0, // PAGE_NOACCESS
            2 => 1,     // PAGE_READONLY
            _ => 2,
        }
    };
    let r = call(c, OP_COMMIT_ATTR, &[u64::from(attributes), at as u64, len64, prot]);
    match r.ret {
        0 => {
            let kind = (r.o[1] as usize).min(2);
            BLOCKS[kind].fetch_add(1, Ordering::Relaxed);
            BYTES[kind].fetch_add(len64, Ordering::Relaxed);
            mine().insert(at, Mine { block: r.o[0], len, kind });
            boxon_gpu_vk::title_umem_mapped(at, len, true);
            // What the guards knew of the range is stale.
            boxon_gpu_vk::title_memory_remapped(at, len);
            true
        }
        1 => {
            super::memoutside::cpu_only(at, len);
            false
        }
        e => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(at = format_args!("{at:#x}"), mb = len64 / MIB, ret = e, error = %last_error(c), "umem: commit failed, the allocation stays ordinary");
            false
        }
    }
}

/// A remap of the title's failed after the old pages were taken away: `[at, at + len)` is left
/// without pages (those of it mapped before the failure are mapped). Counted (`memoutside`) and
/// told to umem's timeline (`OP_UNVIEW` a2 bit 0; it unviews nothing).
pub(crate) fn remap_failed(at: usize, len: usize) {
    super::memoutside::remap_failed(len);
    let Some(Some(c)) = CLIENT.get() else { return };
    call(c, OP_UNVIEW, &[at as u64, len as u64, 1]);
}

/// Whether `at` lies in a block umem committed for the title (`commit_range`): the GPU sees it.
pub(crate) fn backs(at: usize) -> bool {
    mine().range(..=at).next_back().is_some_and(|(&s, b)| at < s + b.len)
}

/// The title frees (`release`) or decommits `[at, at + len)` (len 0: from `at` to the end of its
/// allocation). Called before Wine does it: a release gives the buffer object back, a decommit of
/// part of one only drops the mapping of that part.
/// Memory of ours the title's lists hand out and its shaders read at the same address
/// (`boxon_gpu_vk`'s upload arenas, committed read-write by the caller): CPU-write-only
/// (`allocate_upload`, zero CPU reads) and GPU-read every frame (constants, RT instance
/// descriptors). Placed in ReBAR VRAM (`0x2404`, `umem::Kind::Vram`), automatically spilling to
/// `GttWriteCombined` if `vram_limit` or `vram_headroom` is reached. False: it stays ordinary memory.
pub(crate) fn commit_upload(at: usize, len: usize) -> bool {
    // INVARIANT (#312): `boxon_gpu_vk` upload arenas are CPU-write-only and GPU-read every frame;
    // use `GPU_WRITE_COMBINE` (`0x2404` -> `umem::Kind::Vram` ReBAR, spilling to `GttWriteCombined`)
    // instead of `GPU_CACHED` (`0x2004`) so constant/descriptor fetches stay off PCIe.
    const GPU_WRITE_COMBINE: u32 = 0x2404;
    /// PAGE_READWRITE.
    const READWRITE: u32 = 4;
    commit_range(GPU_WRITE_COMBINE, READWRITE, true, at, len)
}

pub(crate) fn free_range(at: usize, len: usize, release: bool) {
    let Some(Some(c)) = CLIENT.get() else { return };
    let mut m = mine();
    if release {
        if let Some(b) = m.remove(&at) {
            drop(m);
            // Told first: after the release the address may be other memory's.
            boxon_gpu_vk::title_memory_unmapping(at, b.len);
            boxon_gpu_vk::title_umem_mapped(at, b.len, false);
            let r = call(c, OP_DECOMMIT, &[b.block]);
            if r.ret != 0 {
                ERRORS.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(at = format_args!("{at:#x}"), ret = r.ret, error = %last_error(c), "umem: decommit failed");
            }
            BLOCKS[b.kind].fetch_sub(1, Ordering::Relaxed);
            BYTES[b.kind].fetch_sub(b.len as u64, Ordering::Relaxed);
        }
        return;
    }
    // A decommit inside a block: the mapping of that part goes (Wine puts anonymous memory there).
    let hit = m.range(..=at).next_back().map(|(&s, b)| (s, b.len)).filter(|&(s, l)| at < s + l);
    if let Some((s, blen)) = hit {
        let end = if len == 0 { s + blen } else { (at + len).min(s + blen) };
        if len != 0 && at + len > s + blen {
            // Only the first block's part is unviewed; later blocks in the range stay mapped (rule 32).
            crate::loud::fail("umem: partial decommit past the end of its block (rest of the range not unviewed)", || format!("at {at:#x} len {len:#x}, block {s:#x}+{blen:#x}"));
        }
        drop(m);
        PARTIAL.fetch_add(1, Ordering::Relaxed);
        let r = call(c, OP_UNVIEW, &[at as u64, (end - at) as u64]);
        if r.ret != 0 {
            ERRORS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Pool offsets (bytes) the page pool spans; its window reserves as much address space.
const POOL_SPACE: u64 = 64 << 30;

struct PagePool {
    id: u64,
    chunk: u64,
    window: usize,
    max: u64,
    /// Free ranges of offsets: start -> bytes.
    free: Mutex<BTreeMap<u64, u64>>,
    allocated: AtomicU64,
    allocations: AtomicU64,
}

static POOL: OnceLock<Option<PagePool>> = OnceLock::new();
static POOL_SHOWN: AtomicU64 = AtomicU64::new(0);
static POOL_HIDDEN: AtomicU64 = AtomicU64::new(0);
static POOL_WINDOWED: AtomicU64 = AtomicU64::new(0);
static POOL_ERRORS: AtomicU64 = AtomicU64::new(0);
/// Bytes of cached CPU views shown over pool chunks in VRAM or GTT write-combined (`pool_place_by_space`).
static POOL_CPU_OVER_SLOW: AtomicU64 = AtomicU64::new(0);

/// Whether the page pool is umem's (`BOXON_UMEM_POOL` default when umem is enabled).
pub(crate) fn pool_enabled() -> bool {
    enabled()
}

fn page_pool() -> Option<&'static PagePool> {
    POOL.get_or_init(|| if pool_enabled() { client().and_then(create_pool) } else { None }).as_ref()
}

fn create_pool(c: &Client) -> Option<PagePool> {
    // 64 MiB chunks (`BOXON_UMEM_POOL_CHUNK_MB` default) keep per-submit BO count low.
    let chunk = 64 * MIB;
    // GTT cached; chunks first shown through a write-combined space go to VRAM ([`pool_show`]).
    let kind = 1;
    let r = call(c, OP_POOL_CREATE, &[kind, POOL_SPACE, chunk]);
    if r.ret != 0 {
        tracing::warn!(ret = r.ret, error = %last_error(c), "umem: no page pool, the pages stay on sections");
        return None;
    }
    let window = reserve_window(POOL_SPACE as usize)?;
    tracing::info!(chunk_mb = chunk / MIB, window = format_args!("{window:#x}"), "umem: the page pool is umem's");
    Some(PagePool {
        id: r.o[0],
        chunk,
        window,
        // Pool allocation cap (`BOXON_UMEM_POOL_MAX_MB` default).
        max: 16384 * MIB,
        free: Mutex::new(BTreeMap::from([(0, POOL_SPACE)])),
        allocated: AtomicU64::new(0),
        allocations: AtomicU64::new(0),
    })
}

/// Address space of ours for the pool's window, above the title's 40 bits where the host allows.
fn reserve_window(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
        MemExtendedParameterAddressRequirements, PAGE_NOACCESS, VirtualAlloc, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let in_proc = boxon_gpu_vk::unixgate::use_in_process();
    let alloc_flags = if in_proc {
        MEM_RESERVE | MEM_RESERVE_PLACEHOLDER
    } else {
        MEM_RESERVE
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 41) as *mut c_void,
        HighestEndingAddress: 0x7fef_ffff_ffff_usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a plain reservation; the parameter outlives the call.
    let mut at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            len,
            alloc_flags,
            PAGE_NOACCESS,
            &mut parameter,
            1,
        )
    } as usize;
    if at == 0 {
        tracing::info!(error = %std::io::Error::last_os_error(), "umem: the pool's window not above 2^41, anywhere then");
        at = if in_proc {
            // SAFETY: fallback placeholder reservation without address constraint.
            (unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    len,
                    alloc_flags,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            }) as usize
        } else {
            // SAFETY: as above.
            (unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) }) as usize
        };
    }
    if at == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "umem: no address space for the page pool's window");
        return None;
    }
    Some(at)
}

/// Pool offsets for an allocation of `bytes` of pages: a range of whole chunks no other
/// allocation has. `None`: the allocation stays on its section (no pool, over the limit, full).
pub(crate) fn pool_alloc(bytes: usize) -> Option<u64> {
    let p = page_pool()?;
    let len = (bytes as u64).div_ceil(p.chunk) * p.chunk;
    let mut free = p.free.lock().unwrap_or_else(|e| e.into_inner());
    if p.allocated.load(Ordering::Relaxed) + len > p.max {
        tracing::warn!(
            mb = len / MIB,
            allocated_mb = p.allocated.load(Ordering::Relaxed) / MIB,
            "umem: physical pages left on a section (over BOXON_UMEM_POOL_MAX_MB)"
        );
        return None;
    }
    let Some((&start, &have)) = free.iter().find(|&(_, &have)| have >= len) else {
        tracing::warn!(mb = len / MIB, "umem: physical pages left on a section (no pool offsets left)");
        return None;
    };
    free.remove(&start);
    if have > len {
        free.insert(start + len, have - len);
    }
    p.allocated.fetch_add(len, Ordering::Relaxed);
    super::viewspace::allocated(start, len);
    let n = p.allocations.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 64 {
        tracing::info!(mb = len / MIB, offset_mb = start / MIB, allocations = n, "umem: physical pages in the pool");
    }
    Some(start)
}

/// The allocation at pool offset `start` (`bytes` of pages) is gone: no page of it is the title's
/// nor mapped where the title sees it. Its buffer objects go (the window's views of them too) and
/// its offsets are free again.
pub(crate) fn pool_free(start: u64, bytes: usize) {
    let (Some(p), Some(Some(c))) = (POOL.get().and_then(Option::as_ref), CLIENT.get()) else { return };
    let len = (bytes as u64).div_ceil(p.chunk) * p.chunk;
    let r = call(c, OP_POOL_RELEASE, &[p.id, start, len]);
    if r.ret != 0 {
        POOL_ERRORS.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(ret = r.ret, error = %last_error(c), "umem: pool release failed (the offsets stay taken)");
        return;
    }
    let mut free = p.free.lock().unwrap_or_else(|e| e.into_inner());
    p.allocated.fetch_sub(len, Ordering::Relaxed);
    p.allocations.fetch_sub(1, Ordering::Relaxed);
    let (mut s, mut l) = (start, len);
    if let Some((&ps, &pl)) = free.range(..s).next_back()
        && ps + pl == s
    {
        free.remove(&ps);
        (s, l) = (ps, pl + l);
    }
    if let Some(nl) = free.remove(&(start + len)) {
        l += nl;
    }
    free.insert(s, l);
}

/// Pool bytes `[offset, offset + len)` shown at `at`, over what is mapped there. False if umem
/// refused.
pub(crate) fn pool_show(offset: u64, len: usize, at: usize) -> bool {
    pool_view(offset, len, at, false, false)
}

/// [`pool_show`] for the GPU alone: umem binds the pages at `at` and maps nothing for the CPU (a view in
/// one of the title's GPU-only spaces, xmem `gpu_only_space`).
pub(crate) fn pool_show_gpu_only(offset: u64, len: usize, at: usize) -> bool {
    pool_view(offset, len, at, false, true)
}

/// Returns `true` when intentional process shutdown is active (#513).
#[inline]
fn shutdown_in_progress(live_shutting_down: bool, gate_closed: bool) -> bool {
    live_shutting_down || gate_closed
}

/// Parks a still-running title thread quietly during intentional process shutdown (#513) so it
/// never observes a refused `unixgate` call (`ERROR_INVALID_HANDLE`) and trips `int3`
/// (`0x80000003`) while `lifecycle::end()` finishes draining and calls `TerminateProcess(0)`.
fn park_if_shutting_down() {
    // INVARIANT (#513): Paired with `lifecycle::end()` -> `mark_shutting_down()` +
    // `unixgate::close()` and `boxon-loader/src/crash.rs`.
    if shutdown_in_progress(
        boxon_core::live_config::is_shutting_down(),
        boxon_gpu_vk::unixgate::closed(),
    ) {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    }
}

/// Applies a batch of GPU-only pool ops (`offset == u64::MAX`: unview `[at, at + len)`;
/// otherwise view `[offset, offset + len)` at `at`) in a single Wine->Unix call.
pub(crate) fn pool_gpu_only_batch(ops: &[codes::GpuPoolOp]) -> bool {
    if ops.is_empty() {
        return true;
    }
    park_if_shutting_down();
    let (Some(p), Some(Some(c))) = (POOL.get().and_then(Option::as_ref), CLIENT.get()) else { return false };
    let r = call(c, OP_POOL_VIEW, &[p.id, ops.as_ptr() as u64, ops.len() as u64, 0, 0, codes::POOL_VIEW_GPU_ONLY_BATCH]);
    let n_unmaps = ops.iter().filter(|op| op.offset == u64::MAX).count() as u64;
    let n_maps = ops.len() as u64 - n_unmaps;
    if n_unmaps > 0 {
        POOL_HIDDEN.fetch_add(n_unmaps, Ordering::Relaxed);
    }
    if r.ret != 0 {
        park_if_shutting_down();
        POOL_ERRORS.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(count = ops.len(), ret = r.ret, error = %last_error(c), "umem: pool GPU-only batch failed");
        return false;
    }
    if n_maps > 0 {
        POOL_SHOWN.fetch_add(n_maps, Ordering::Relaxed);
    }
    true
}

/// Applies a batch of CPU-mapped pool ops (`offset == u64::MAX`: unview `[at, at + len)`;
/// otherwise view `[offset, offset + len)` at `at`) in a single Wine->Unix call.
///
/// Ops in the title's CPU-only view spaces go in a call of their own with `POOL_VIEW_CPU_ONLY` (#236, not
/// bound in the title window: [`cpu_only_at`]). INVARIANT (#236): the split keeps every address's order,
/// because the class is a property of the address (the title's view spaces do not overlap): all ops on one
/// address land in the same call, in their order.
pub(crate) fn pool_cpu_batch(ops: &[codes::GpuPoolOp], own: bool) -> bool {
    if own {
        return pool_cpu_batch_with(ops, true, false);
    }
    let (cpu_only, rest): (Vec<codes::GpuPoolOp>, Vec<codes::GpuPoolOp>) =
        ops.iter().copied().partition(|op| cpu_only_at(op.at as usize, op.len as usize));
    if cpu_only.is_empty() {
        return pool_cpu_batch_with(ops, false, false);
    }
    let a = pool_cpu_batch_with(&rest, false, false);
    let b = pool_cpu_batch_with(&cpu_only, false, true);
    a && b
}

/// `[at, at + len)` lies in one of the title's CPU-only view spaces (console protection without a GPU bit,
/// viewspace `CPU_CACHED`): the console's GPU cannot address it, so umem maps it for the CPU and does not bind
/// it in the title window (#236; 42% of the cutscene's sparse binds and unbinds on the outside save).
fn cpu_only_at(at: usize, len: usize) -> bool {
    super::viewspace::cpu_only(at, len)
}

fn pool_cpu_batch_with(ops: &[codes::GpuPoolOp], own: bool, cpu_only: bool) -> bool {
    if ops.is_empty() {
        return true;
    }
    park_if_shutting_down();
    let (Some(p), Some(Some(c))) = (POOL.get().and_then(Option::as_ref), CLIENT.get()) else { return false };
    let flags = codes::POOL_VIEW_CPU_BATCH
        | if own { codes::POOL_VIEW_HOST_RANGE } else { 0 }
        | if cpu_only { codes::POOL_VIEW_CPU_ONLY } else { 0 };
    let r = call(c, OP_POOL_VIEW, &[p.id, ops.as_ptr() as u64, ops.len() as u64, 0, 0, flags]);
    let n_unmaps = ops.iter().filter(|op| op.offset == u64::MAX).count() as u64;
    let n_maps = ops.len() as u64 - n_unmaps;
    if n_unmaps > 0 {
        POOL_HIDDEN.fetch_add(n_unmaps, Ordering::Relaxed);
    }
    if r.ret != 0 {
        park_if_shutting_down();
        POOL_ERRORS.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(count = ops.len(), ret = r.ret, error = %last_error(c), "umem: pool CPU batch failed");
        return false;
    }
    if n_maps > 0 {
        POOL_SHOWN.fetch_add(n_maps, Ordering::Relaxed);
        // Cache chunk kind lookups per 64 MiB chunk within the batch to avoid per-op Unix calls.
        let mut chunk_kinds: Vec<(u64, i64)> = Vec::new();
        for op in ops {
            if op.offset == u64::MAX || op.len == 0 {
                continue;
            }
            let class = super::viewspace::class_at(op.at as usize);
            if class & (super::viewspace::CPU_CACHED | super::viewspace::BOTH_CACHED) == 0 {
                continue;
            }
            let mut lo = op.offset;
            let end = op.offset + op.len;
            while lo < end {
                let cidx = lo / p.chunk;
                let hi = end.min((cidx + 1) * p.chunk);
                let k = match chunk_kinds.iter().find(|&&(idx, _)| idx == cidx) {
                    Some(&(_, k)) => k,
                    None => {
                        let k = call(c, OP_POOL_KIND, &[p.id, lo]).ret;
                        chunk_kinds.push((cidx, k));
                        k
                    }
                };
                if k == 0 || k == 2 {
                    POOL_CPU_OVER_SLOW.fetch_add(hi - lo, Ordering::Relaxed);
                }
                lo = hi;
            }
        }
    }
    true
}

/// Constructs a `GpuPoolOp` for a pool view run, computing `want` from `viewspace::class_at`.
pub(crate) fn pool_map_op(offset: u64, len: usize, at: usize) -> codes::GpuPoolOp {
    let class = super::viewspace::class_at(at);
    let want = if class & super::viewspace::WRITE_COMBINED != 0 { 1 } else { 0 };
    codes::GpuPoolOp { offset, len: len as u64, at: at as u64, want }
}

/// Constructs a `GpuPoolOp` for a pool unview run.
pub(crate) fn pool_unmap_op(at: usize, len: usize) -> codes::GpuPoolOp {
    codes::GpuPoolOp { offset: u64::MAX, len: len as u64, at: at as u64, want: 0 }
}

/// Constructs a `GpuPoolOp` for a GPU-only view run, computing `want` from `viewspace::class_at`.
pub(crate) fn gpu_only_map_op(offset: u64, len: usize, at: usize) -> codes::GpuPoolOp {
    pool_map_op(offset, len, at)
}

/// Constructs a `GpuPoolOp` for a GPU-only unview run.
pub(crate) fn gpu_only_unmap_op(at: usize, len: usize) -> codes::GpuPoolOp {
    pool_unmap_op(at, len)
}

/// [`pool_show`]; `own`: `at` is in our window ([`pool_window`]), never a title address, so umem does
/// not take a view there past the title window for a rule-32 error (umem `host_range`).
fn pool_view(offset: u64, len: usize, at: usize, own: bool, gpu_only: bool) -> bool {
    park_if_shutting_down();
    let (Some(p), Some(Some(c))) = (POOL.get().and_then(Option::as_ref), CLIENT.get()) else { return false };
    let class = super::viewspace::class_at(at);
    // Placed by space (`BOXON_UMEM_POOL_PLACE=space`, [`TITLE_VRAM_DYNAMIC`]): a chunk first shown through a write-combined space is backed in VRAM
    // (spilling to GTT write-combined); every other chunk keeps the pool's kind. Why write-combined only: on x86 a page is not
    // mapped write-combined and cached at once (the console's CPU is x86 too), so a page the title shows
    // write-combined has no cached CPU view, and the title does not read it (uncached reads are slow there too).
    // A GPU-only view proves nothing: the census (placement b1) found 5.0 of the 6.2 GB pool allocation shown
    // GPU-only AND through the cached CPU spaces (0x4, 0x2004), and the 768 MB allocation shown only write-combined.
    let want = if class & super::viewspace::WRITE_COMBINED != 0 { 1 } else { 0 };
    // A view in a CPU-only space is not bound in the title window (#236, [`cpu_only_at`]).
    let cpu_only = !own && !gpu_only && cpu_only_at(at, len);
    let flags = if own { codes::POOL_VIEW_HOST_RANGE } else { 0 }
        | if gpu_only { codes::POOL_VIEW_GPU_ONLY } else { 0 }
        | if cpu_only { codes::POOL_VIEW_CPU_ONLY } else { 0 };
    let r = call(c, OP_POOL_VIEW, &[p.id, offset, len as u64, at as u64, want, flags]);
    if r.ret == 0 && class & (super::viewspace::CPU_CACHED | super::viewspace::BOTH_CACHED) != 0 {
        // A cached CPU view over a chunk in VRAM or write-combined GTT: the title's CPU reads there are
        // 0.02-0.16 GB/s. Counted and logged in the summary (rule 5).
        let k = call(c, OP_POOL_KIND, &[p.id, offset]).ret;
        if k == 0 || k == 2 {
            POOL_CPU_OVER_SLOW.fetch_add(len as u64, Ordering::Relaxed);
        }
    }
    if r.ret != 0 {
        park_if_shutting_down();
        POOL_ERRORS.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(at = format_args!("{at:#x}"), offset, len, ret = r.ret, error = %last_error(c), "umem: pool view failed");
        return false;
    }
    POOL_SHOWN.fetch_add(1, Ordering::Relaxed);
    true
}

/// `[at, at + len)` shows pool pages no more (before Wine unmaps the view there): an
/// inaccessible reservation, as Wine leaves it.
pub(crate) fn pool_hide(at: usize, len: usize) {
    park_if_shutting_down();
    let Some(Some(c)) = CLIENT.get() else { return };
    let r = call(c, OP_UNVIEW, &[at as u64, len as u64]);
    if r.ret != 0 {
        park_if_shutting_down();
        POOL_ERRORS.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(at = format_args!("{at:#x}"), len, ret = r.ret, error = %last_error(c), "umem: pool unview failed");
    }
    POOL_HIDDEN.fetch_add(1, Ordering::Relaxed);
}

/// Striped mutexes for [`pool_window`]'s slow path, keyed by `chunk_idx % 64`.
static WINDOW_STRIPES: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

/// Where our own writes reach pool bytes `[offset, offset + len)` (offset 64 KiB aligned): the
/// window, which shows them from now on. `section_start` and `section_len` bound the `Section`'s
/// own `[section_start, section_start + section_len)` range so chunk-aligned expansion stays within
/// its allocation. `missing(page)` says whether the window does not show the 64 KiB page yet (page
/// numbers count from pool offset 0), `mark(page)` that it does now. `None` if umem refused.
///
/// INVARIANT (#260): the window is for our CPU writes. umem does not bind it for the GPU (`own` ->
/// `POOL_VIEW_HOST_RANGE`), so a window address must never reach a shader or be turned into
/// `bias + address`; a GPU copy goes through umem's `locate`, which names the chunk's own buffer.
pub(crate) fn pool_window(
    offset: u64,
    len: usize,
    section_start: u64,
    section_len: usize,
    missing: impl Fn(u64) -> bool,
    mark: impl Fn(u64),
) -> Option<usize> {
    let p = POOL.get().and_then(Option::as_ref)?;
    pool_window_with(
        offset,
        len,
        section_start,
        section_len,
        p.chunk,
        p.window,
        missing,
        mark,
        super::viewspace::windowed,
        |ops| {
            if !pool_cpu_batch(ops, true) {
                return false;
            }
            let pages: u64 = ops.iter().map(|op| op.len / (64 << 10)).sum();
            POOL_WINDOWED.fetch_add(pages, Ordering::Relaxed);
            true
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn pool_window_with(
    offset: u64,
    len: usize,
    section_start: u64,
    section_len: usize,
    chunk_size: u64,
    window_base: usize,
    missing: impl Fn(u64) -> bool,
    mark: impl Fn(u64),
    mut on_windowed: impl FnMut(u64, u64),
    mut apply_batch: impl FnMut(&[codes::GpuPoolOp]) -> bool,
) -> Option<usize> {
    const PAGE: u64 = 64 << 10;
    let req_first = offset / PAGE;
    let req_end = (offset + len as u64).div_ceil(PAGE);
    if !(req_first..req_end).any(&missing) {
        return Some(window_base + offset as usize);
    }

    // Expand to the intersecting pool-chunk-aligned span(s), clamped to this section's range.
    let section_end = section_start + section_len as u64;
    let c_first = (req_first * PAGE) / chunk_size;
    let c_last = (req_end * PAGE - 1) / chunk_size;
    let exp_start = (c_first * chunk_size).max(section_start);
    let exp_end = ((c_last + 1) * chunk_size).min(section_end);
    let first = exp_start / PAGE;
    let end = exp_end.div_ceil(PAGE);

    // Acquire stripe mutexes in ascending index order to prevent deadlock on multi-chunk spans.
    let mut stripes: Vec<usize> = (c_first..=c_last).map(|c| (c % 64) as usize).collect();
    stripes.sort_unstable();
    stripes.dedup();
    let _guards: Vec<_> = stripes
        .iter()
        .map(|&s| WINDOW_STRIPES[s].lock().unwrap_or_else(|e| e.into_inner()))
        .collect();

    // Re-check under the stripe lock(s) before issuing any batch.
    let mut page = first;
    let mut runs = Vec::new();
    while page < end {
        if !missing(page) {
            page += 1;
            continue;
        }
        let run = (page..end).take_while(|&q| missing(q)).count() as u64;
        if run > 0 {
            runs.push((page, run));
            page += run;
        }
    }
    if !runs.is_empty() {
        let ops: Vec<codes::GpuPoolOp> = runs
            .iter()
            .map(|&(pg, r)| codes::GpuPoolOp {
                offset: pg * PAGE,
                len: r * PAGE,
                at: (window_base + (pg * PAGE) as usize) as u64,
                want: 0,
            })
            .collect();
        if !apply_batch(&ops) {
            return None;
        }
        for &(pg, r) in &runs {
            on_windowed(pg, r);
            for q in pg..pg + r {
                mark(q);
            }
        }
    }
    Some(window_base + offset as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn enabled_depends_on_vulkan_backend_and_umem_toggle_not_wine() {
        assert!(enabled_for(true, true));
        assert!(!enabled_for(true, false));
        assert!(!enabled_for(false, true));
        assert!(!enabled_for(false, false));
    }

    #[test]
    fn pool_window_expands_to_chunk_and_dedups_concurrent_threads() {
        const PAGE: usize = 64 << 10;
        const CHUNK: u64 = 64 << 20;
        const PAGES_PER_CHUNK: usize = (CHUNK as usize) / PAGE;
        // 1.5 chunks so the second chunk tests clamping to section_len.
        let total_pages = PAGES_PER_CHUNK + PAGES_PER_CHUNK / 2;
        let section_start = 4 * CHUNK;
        let section_len = total_pages * PAGE;
        let bitmap: Box<[AtomicU64]> = (0..total_pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        let first_pg = section_start / PAGE as u64;
        let bit = |q: u64| {
            let p = (q - first_pg) as usize;
            (&bitmap[p / 64], 1u64 << (p % 64))
        };
        let batch_calls = AtomicUsize::new(0);
        let windowed_pages = AtomicUsize::new(0);
        let window_base = 0x2000_0000_0000usize;

        std::thread::scope(|s| {
            for t in 0..16usize {
                let batch_calls = &batch_calls;
                let windowed_pages = &windowed_pages;
                s.spawn(move || {
                    // Hammer distinct 64 KiB pages inside the first chunk concurrently.
                    let off = section_start + (t * 17 % PAGES_PER_CHUNK) as u64 * PAGE as u64;
                    let got = pool_window_with(
                        off,
                        PAGE,
                        section_start,
                        section_len,
                        CHUNK,
                        window_base,
                        |q| {
                            let (w, b) = bit(q);
                            w.load(Ordering::Acquire) & b == 0
                        },
                        |q| {
                            let (w, b) = bit(q);
                            w.fetch_or(b, Ordering::AcqRel);
                        },
                        |_, r| {
                            windowed_pages.fetch_add(r as usize, Ordering::Relaxed);
                        },
                        |ops| {
                            assert_eq!(ops.len(), 1);
                            assert_eq!(ops[0].offset, section_start);
                            assert_eq!(ops[0].len, CHUNK);
                            assert_eq!(ops[0].at, (window_base + section_start as usize) as u64);
                            batch_calls.fetch_add(1, Ordering::Relaxed);
                            true
                        },
                    );
                    assert_eq!(got, Some(window_base + off as usize));
                });
            }
        });

        assert_eq!(batch_calls.load(Ordering::Relaxed), 1, "16 concurrent threads invoke batch once");
        assert_eq!(windowed_pages.load(Ordering::Relaxed), PAGES_PER_CHUNK);
        for p in 0..PAGES_PER_CHUNK {
            assert_ne!(bitmap[p / 64].load(Ordering::Acquire) & (1u64 << (p % 64)), 0);
        }
        // Second chunk is half-sized: verify clamping to section_len.
        let second_off = section_start + CHUNK + 3 * PAGE as u64;
        let got = pool_window_with(
            second_off,
            PAGE,
            section_start,
            section_len,
            CHUNK,
            window_base,
            |q| {
                let (w, b) = bit(q);
                w.load(Ordering::Acquire) & b == 0
            },
            |q| {
                let (w, b) = bit(q);
                w.fetch_or(b, Ordering::AcqRel);
            },
            |_, r| {
                windowed_pages.fetch_add(r as usize, Ordering::Relaxed);
            },
            |ops| {
                assert_eq!(ops.len(), 1);
                assert_eq!(ops[0].offset, section_start + CHUNK);
                assert_eq!(ops[0].len, (PAGES_PER_CHUNK / 2) as u64 * PAGE as u64);
                batch_calls.fetch_add(1, Ordering::Relaxed);
                true
            },
        );
        assert_eq!(got, Some(window_base + second_off as usize));
        assert_eq!(batch_calls.load(Ordering::Relaxed), 2);
        assert_eq!(windowed_pages.load(Ordering::Relaxed), total_pages);
        for p in 0..total_pages {
            assert_ne!(bitmap[p / 64].load(Ordering::Acquire) & (1u64 << (p % 64)), 0);
        }
    }

    #[test]
    fn shutdown_in_progress_triggers_on_shutdown_flag_or_closed_unixgate_513() {
        assert!(!shutdown_in_progress(false, false));
        assert!(shutdown_in_progress(true, false));
        assert!(shutdown_in_progress(false, true));
        assert!(shutdown_in_progress(true, true));
    }
}


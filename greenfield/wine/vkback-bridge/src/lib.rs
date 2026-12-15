//! The Linux (unix) side of the Wine unix library: umem plus its own Vulkan device,
//! living in the Wine process, and vkback rendering the title's GPU calls live on that same
//! device (`OP_LIVE_EVENTS`, a renderer thread; see `vkback::live`). A superset of umem-unix:
//! `BOXON_UMEM_SO` may name this library instead. Loaded by the PE side through
//! `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)`; Wine looks up the exported table
//! `__wine_unix_call_funcs` and the PE side calls entries through
//! `__wine_unix_call_dispatcher(handle, code, args)`. An entry is `NTSTATUS (*)(void *args)`.
//! All entries are thread safe and do not care which thread calls them.
use ash::vk;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use umem::Kind;
use umem_ops::{
    DONE_STAMP_GPU, DONE_STAMP_SYSTEM, REMAP_APPLYING, REMAP_DEFERRED, entry, mem_arc, pe_text,
    set_last_error, umem_table,
};

pub use umem_ops::{Call, Entry, LIVE_OP_COUNT, UMEM_OP_COUNT};

/// Sender to wake `vkback-live` immediately when `vkback-remaps` completes a deferred remap (#210).
static WAKE_TX: OnceLock<std::sync::mpsc::Sender<vkback::live::Decoded>> = OnceLock::new();

extern "C" fn hello(args: *mut c_void) -> i32 {
    umem_ops::hello_with(args, LIVE_OP_COUNT)
}

extern "C" fn init(args: *mut c_void) -> i32 {
    // VKB_PTRACE_ANY=1: any process of this user may attach (yama ptrace_scope 1 allows only
    // ancestors), so eu-stack/gdb can sample native stacks and read memory of a running title.
    #[cfg(unix)]
    if mem_arc().is_none() && std::env::var_os("VKB_PTRACE_ANY").is_some() {
        unsafe { libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0) };
        // perf (`perf record -t <tid>`) needs the process dumpable: ptrace's read check.
        unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 1, 0, 0, 0) };
    }
    // vkback renders on this device: every feature, and the surface extensions.
    umem_ops::init_with(args, true, |m| {
        // umem's bind sender (binds.rs `start_bind_sender`): sparse binds go out beside the renderer, not inside a submission.
        m.start_bind_sender();
    })
}

fn vkback_submit(
    dev: &ash::Device,
    queue: vk::Queue,
    mem: &umem::Memory,
    cbs: &[vk::CommandBuffer],
    fence: vk::Fence,
) -> ash::prelude::VkResult<()> {
    // The renderer and its submission thread use the same queue; after umem's queued binds.
    vkback::dev::submit_on(dev, queue, Some(mem), cbs, None, fence)
}

extern "C" fn gpu_copy(args: *mut c_void) -> i32 {
    umem_ops::gpu_copy_with(args, vkback_submit)
}

extern "C" fn gpu_fill(args: *mut c_void) -> i32 {
    umem_ops::gpu_fill_with(args, vkback_submit)
}

const fn live_table(
    base: [Entry; UMEM_OP_COUNT],
    tail: [Entry; LIVE_OP_COUNT - UMEM_OP_COUNT],
) -> [Entry; LIVE_OP_COUNT] {
    let mut out = [base[0]; LIVE_OP_COUNT];
    let mut i = 0;
    while i < UMEM_OP_COUNT {
        out[i] = base[i];
        i += 1;
    }
    let mut j = 0;
    while j < LIVE_OP_COUNT - UMEM_OP_COUNT {
        out[UMEM_OP_COUNT + j] = tail[j];
        j += 1;
    }
    out
}

const FUNCS: [Entry; LIVE_OP_COUNT] = live_table(
    umem_table(hello, init, gpu_copy, gpu_fill),
    [
        live_events,
        live_stats,
        live_done,
        live_guards,
        cpu_read_slow,
        live_window,
        live_remap,
        live_remaps,
        live_hotkey,
        live_frame,
        live_overlay,
        gpu_report,
        live_demote_take,
        umem_migrate,
        live_hdr,
    ],
);

/// `OP_LIVE_HDR` (#217): what the title is told by `XDisplayTryEnableHdrMode` (`vkback::hdr`).
extern "C" fn live_hdr(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let a = vkback::hdr::title_query();
    log_line(&format!(
        "vkback live: HDR mode asked: result {} ({})",
        a.result, a.reason
    ));
    c.o[0] = u64::from(a.result);
    for (o, v) in c.o[1..4].iter_mut().zip(a.info) {
        *o = u64::from(v.to_bits());
    }
    c.ret = 0;
    0
}

/// `OP_GPU_REPORT`: the device list and the choice `init` would make (same needs: umem with vkback on it).
extern "C" fn gpu_report(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let sel = pe_text(c.a[2], c.a[3]).or_else(umem::gpusel::env_selector);
        let notes = forget_device_select();
        let devs = match umem::gpusel::list() {
            Ok(d) => d,
            Err(e) => {
                set_last_error(e);
                return -5;
            }
        };
        let text = umem::gpusel::report(&devs, sel.as_deref(), umem::gpusel::Needs::umem(true), &notes, c.a[4] == 1);
        // #217: whether this display offers HDR10 (boxon-gui disables forced HDR10 without it).
        let text = vkback::hdr::annotate_report(&text, c.a[4] == 1, &vkback::hdr::display_probe());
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

/// Returns a static reference to the `vkback-bridge` unix-call dispatch table (`LIVE_OP_COUNT`).
pub const fn funcs_ptr() -> &'static [Entry; LIVE_OP_COUNT] {
    &FUNCS
}

/// Dispatches unix-call opcode `op` against `call`, returning `-1073741811` (`STATUS_INVALID_PARAMETER`)
/// if `call` is null or `op` is out of range.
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

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::atomic::Ordering::Relaxed;

static LIVE_TX: Mutex<Option<std::sync::mpsc::Sender<Vec<u8>>>> = Mutex::new(None);
static QUEUED: AtomicU64 = AtomicU64::new(0);
static HANDLED: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicBool = AtomicBool::new(false);
static MIGRATE_WANTED: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct MigrateState {
    live_active: bool,
    waiting: usize,
    parked: bool,
}

struct MigrateSync {
    mu: Mutex<MigrateState>,
    cv_parked: std::sync::Condvar,
    cv_resume: std::sync::Condvar,
}

fn migrate_sync() -> &'static MigrateSync {
    static S: OnceLock<MigrateSync> = OnceLock::new();
    S.get_or_init(|| MigrateSync {
        mu: Mutex::new(MigrateState::default()),
        cv_parked: std::sync::Condvar::new(),
        cv_resume: std::sync::Condvar::new(),
    })
}

struct LiveActiveGuard;

impl Drop for LiveActiveGuard {
    fn drop(&mut self) {
        let sync = migrate_sync();
        let mut st = sync.mu.lock().unwrap_or_else(|p| p.into_inner());
        st.live_active = false;
        st.parked = false;
        sync.cv_parked.notify_all();
    }
}

/// Acquires a renderer quiescence hold (`OP_UMEM_MIGRATE` mode `2`),
/// returning `true` when an active `vkback-live` session was parked (`#194`, `O5`).
fn migrate_pause_begin() -> bool {
    let sync = migrate_sync();
    let mut st = sync.mu.lock().unwrap_or_else(|p| p.into_inner());
    if !st.live_active || STOPPED.load(Relaxed) {
        return false;
    }
    st.waiting += 1;
    MIGRATE_WANTED.fetch_add(1, Ordering::Release);
    if let Some(wtx) = WAKE_TX.get() {
        let _ = wtx.send(vkback::live::Decoded::empty());
    }
    while !st.parked && st.live_active && !STOPPED.load(Relaxed) {
        st = sync
            .cv_parked
            .wait_timeout(st, std::time::Duration::from_millis(2))
            .unwrap_or_else(|p| p.into_inner())
            .0;
        if !st.parked {
            if let Some(wtx) = WAKE_TX.get() {
                let _ = wtx.send(vkback::live::Decoded::empty());
            }
        }
    }
    true
}

/// Releases a renderer quiescence hold acquired by [`migrate_pause_begin`].
fn migrate_pause_end() {
    let sync = migrate_sync();
    let mut st = sync.mu.lock().unwrap_or_else(|p| p.into_inner());
    st.waiting = st.waiting.saturating_sub(1);
    MIGRATE_WANTED.fetch_sub(1, Ordering::Release);
    if st.waiting == 0 {
        sync.cv_resume.notify_all();
    }
}

fn service_migrate_pause(live: &mut vkback::live::Live) {
    // INVARIANT (#194): Flush setup + held batches and drain `vkback-submit` before parking so
    // `umem::Order::sync_values()` observes 100% of submitted GPU writes when `migrate_submit`
    // records its copy (`OP_UMEM_MIGRATE` mode 4). INVARIANT (#235): a demotion's caller may resume
    // the renderer after that submit (placed-texture sources and dead target backings take no GPU
    // writes); a compaction's keeps it parked until `migrate_complete` (mode 5).
    live.be.flush_setup();
    live.be.flush_held();
    live.be.drain_submits();
    let sync = migrate_sync();
    let mut st = sync.mu.lock().unwrap_or_else(|p| p.into_inner());
    if st.waiting == 0 {
        return;
    }
    st.parked = true;
    sync.cv_parked.notify_all();
    while st.waiting > 0 && !STOPPED.load(Relaxed) {
        st = sync.cv_resume.wait(st).unwrap_or_else(|p| p.into_inner());
    }
    st.parked = false;
}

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
            ccd::pin(ccd::Group::Offload);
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
    // INVARIANT (#268): `vkback-live` is created lazily from a title-side call, so it inherits that thread's mask;
    // it places itself (explicitly, "no restriction" included) before anything else, then says once where.
    ccd::pin(ccd::Group::Renderer);
    ccd::announce(log_line);
    // umem comes up with the title's first GPU allocation, usually before any GPU call.
    let m = loop {
        if let Some(m) = mem_arc() {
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
    // INVARIANT (#266, #497): translations are keyed and made for what umem's device was created
    // with (compute derivatives, subgroup limits, and RDNA vendor flag).
    let host_profile = m.host_shader_profile();
    let (folder, build) = match vkback::shader::cache_folder_for_profile(&translate_dir, &probe, host_profile) {
        Ok(k) => k,
        Err(e) => {
            log_line(&format!("vkback live: renderer did not start: no shader cache key: {e}"));
            eprintln!("vkback live: ERROR renderer did not start: no shader cache key: {e}");
            STOPPED.store(true, Relaxed);
            return;
        }
    };
    let db = vkback::shaderdb::tr_path(&db_base, &folder);
    log_line(&format!("vkback live: translator {} (build {build}), shader cache {folder}: {}", translate_dir.display(), db.display()));
    // Opens no file here: the databases are read on the translation threads and written on the
    // writer thread this starts (vkback shaderdb.rs names the thread of every access).
    let tools = vkback::shader::Tools::live(store.as_deref().map(vkback::shaderstore::source_path), db, translate_dir, probe)
        .with_host_profile(host_profile);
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
        live.on_compute_submit = Some(Box::new(|serial| {
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).compute_submits.push_back((serial, std::time::Instant::now()));
            fence_state().1.notify_all();
        }));
        live.on_compute_signal = Some(Box::new(|serial, fence, value| {
            SIGNALS.fetch_add(1, Relaxed);
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).compute_signals.push_back((serial, fence, value));
            fence_state().1.notify_all();
        }));
        let dev = live.be.d.dev.clone();
        let timeline = live.be.timeline();
        let compute_timeline = live.be.compute_timeline();
        std::thread::Builder::new().name("vkback-fences".into()).spawn(move || watcher(dev, timeline, compute_timeline)).ok();
        log_line("vkback live: the title's fences are answered from the timeline");
    }
    log_line(&format!("vkback live: renderer up on {} (events from the title follow)", live.be.d.name));
    // The list stage on a thread of its own (vkback live/liststage.rs): the title's batches go through
    // it in order, the renderer gets them as `Decoded` and hands each back when it is done with it.
    let (dtx, drx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let _ = WAKE_TX.set(dtx.clone());
    let (btx, brx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let Some(dec) = live.take_decoder() else { return };
    if let Err(e) = std::thread::Builder::new().name("vkback-decode".into()).spawn(move || decoder(dec, rx, dtx, brx)) {
        log_line(&format!("vkback live: renderer did not start: no thread for the list stage: {e}"));
        STOPPED.store(true, Relaxed);
        return;
    }
    let _live_active = {
        let sync = migrate_sync();
        let mut st = sync.mu.lock().unwrap_or_else(|p| p.into_inner());
        st.live_active = true;
        LiveActiveGuard
    };
    loop {
        if MIGRATE_WANTED.load(Ordering::Acquire) != 0 {
            service_migrate_pause(&mut live);
        }
        // A queue held behind a page-mapping copy goes on once it is mapped, also while no event
        // comes (vkback maporder.rs): an idle tick every 2 ms.
        let d = match drx.recv_timeout(std::time::Duration::from_millis(2)) {
            Ok(d) => d,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if MIGRATE_WANTED.load(Ordering::Acquire) != 0 {
                    service_migrate_pause(&mut live);
                }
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
        if d.is_empty() {
            if MIGRATE_WANTED.load(Ordering::Acquire) != 0 {
                service_migrate_pause(&mut live);
            }
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.poll_held())).is_err() {
                log_line("vkback live: renderer panicked on remap wakeup; it stops (the title goes on)");
                STOPPED.store(true, Relaxed);
                vkback::maporder::stop();
                while let Ok(d) = drx.recv() {
                    QUEUED.fetch_sub(d.len() as u64, Relaxed);
                }
                return;
            }
            continue;
        }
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
    ccd::pin(ccd::Group::Renderer);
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
                p.as_chunks::<2>().0.iter().map(|r| (r[0], r[1])).collect()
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
    let prev_done = vkback::maporder::done_seq();
    let out = unsafe { std::slice::from_raw_parts_mut(c.a[0] as *mut u64, c.a[1] as usize) };
    c.ret = vkback::maporder::take_released(out, std::time::Duration::from_millis(c.a[2]), c.a[3]) as i64;
    if c.a[3] > prev_done {
        if let Some(wtx) = WAKE_TX.get() {
            let _ = wtx.send(vkback::live::Decoded::empty());
        }
    }
    0
}

fn fill_overlay_outputs(c: &mut Call) {
    let open_bit = u64::from(vkback::config_overlay::is_open());
    let quit_bit = u64::from(vkback::config_overlay::quit_requested()) << 1;
    c.o[0] = open_bit | quit_bit;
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
        3 => vkback::config_overlay::set_scale_hook_available(c.a[1] != 0),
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
    vkback::frec::pe_frame(c.a[0], vkback::frec::pe_words([c.a[1], c.a[2], c.a[3], c.a[4], c.a[5]], tid));
    fill_overlay_outputs(c);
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

/// `OP_LIVE_DEMOTE_TAKE`: drains pending clean-texture `(start, len)` demotion ranges (#194).
extern "C" fn live_demote_take(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let out = c.a[0] as *mut u64;
    let v = vkback::demote::take_demote_requests(c.a[1] as usize);
    for (i, &(a, n)) in v.iter().enumerate() {
        unsafe {
            *out.add(2 * i) = a;
            *out.add(2 * i + 1) = n;
        }
    }
    c.ret = v.len() as i64;
    0
}

/// A migration batch submitted by `OP_UMEM_MIGRATE` mode 4 and not yet completed (mode 5), one per
/// class (`0` demote, `1` compact), with when it was submitted (`#235`).
type PendingMigration = Option<(umem::MigrationTicket, std::time::Instant)>;
static PENDING_MIGRATIONS: Mutex<[PendingMigration; 2]> = Mutex::new([None, None]);

/// Reads `count` `(start, len)` pairs from the PE side's array at `ptr`.
///
/// # Safety
/// `ptr` must point at `2 * count` readable `u64`s (the PE caller's array outlives the call).
unsafe fn migrate_requests(ptr: u64, count: u64, to: Kind) -> Vec<umem::MigrateRequest> {
    let pairs = unsafe { std::slice::from_raw_parts(ptr as *const u64, 2 * count as usize) };
    pairs.as_chunks::<2>().0.iter().map(|p| (p[0] as usize, p[1], to)).collect()
}

/// `OP_UMEM_MIGRATE` (`#194`, batched `#235`), by `a2`:
///
/// - `2` begin a renderer pause (`ret = 1|0`, held or not), `3` end it (when `a0 != 0`).
/// - `4` **submit** a batch: `a0` = pointer to `u64[2 * a1]` `(start, len)` pairs, `a3` = class
///   (`0` demote to `Kind::GttWriteCombined`, `1` compact into denser VRAM chunks). Plans, claims and
///   freezes every range and submits one DMA command buffer for all of them, without waiting for it
///   (`umem::Memory::migrate_submit`). `ret` = bytes the batch copies (`0`: nothing to do), negative on
///   error. The caller holds the renderer pause (`2`) across this call.
/// - `5` **complete** the class's batch (`a3`): waits its one fence, rebinds and retires per range
///   (`umem::Memory::migrate_complete`), records the demoted ranges for `TexWatch`. `ret` = bytes
///   moved, negative on error. The caller may have ended the pause (`3`) before this, for either
///   class: a compaction was rebound at submit with its binds gated on the GPU behind the copy and
///   the CPU views' move, which this call opens (`#235`).
///
/// INVARIANT (#194): Batched PE callers acquire `a2 == 2` *before* `title_memory_remapping()`
/// (`MAPPING.write()`) so `vkback-remaps` never deadlocks behind `MAPPING.write()` while
/// `vkback-live` waits on `maporder::wait_done`.
///
/// INVARIANT (#235): the per-range path (one submit, fence wait, rebind and retire per range, with
/// the pause held throughout) is gone; both classes go through submit then complete.
extern "C" fn umem_migrate(args: *mut c_void) -> i32 {
    let c_head = unsafe { &mut *(args as *mut Call) };
    // Lat trace (`VKB_LAT`, frames.py): `migpause <us waited for the renderer to park> <held>`,
    // `migend 0 0`, then per batch `migsub <bytes> <us to plan, claim, freeze and submit>`,
    // `migwait <us blocked on the copy's fence> <ranges moved>` and `migrate <bytes moved> <us from
    // submit to done>` (#232, #235: where demotion batches stall).
    match c_head.a[2] {
        2 => {
            let t0 = std::time::Instant::now();
            let held = migrate_pause_begin();
            vkback::lat::ev("migpause", t0.elapsed().as_micros() as u64, u64::from(held));
            c_head.ret = i64::from(held);
            return 0;
        }
        3 => {
            if c_head.a[0] != 0 {
                migrate_pause_end();
            }
            vkback::lat::ev("migend", 0, 0);
            c_head.ret = 0;
            return 0;
        }
        _ => {}
    }
    let mode = c_head.a[2];
    let class = (c_head.a[3] & 1) as usize;
    entry(args, |c, m| match mode {
        4 => {
            let t0 = std::time::Instant::now();
            let to = if class == 1 { Kind::Vram } else { Kind::GttWriteCombined };
            // SAFETY: the PE caller's pair array holds `a1` pairs and outlives this call.
            let reqs = unsafe { migrate_requests(c.a[0], c.a[1], to) };
            let mut slots = PENDING_MIGRATIONS.lock().unwrap_or_else(|p| p.into_inner());
            if slots[class].is_some() {
                set_last_error("a migration batch of this class is already in flight");
                return -1;
            }
            match m.migrate_submit(&reqs) {
                Ok(ticket) => {
                    let bytes = ticket.bytes();
                    vkback::lat::ev("migsub", bytes, t0.elapsed().as_micros() as u64);
                    slots[class] = Some((ticket, t0));
                    bytes as i64
                }
                Err(e) => {
                    set_last_error(e.to_string());
                    -1
                }
            }
        }
        5 => {
            let taken = PENDING_MIGRATIONS.lock().unwrap_or_else(|p| p.into_inner())[class].take();
            let Some((ticket, t0)) = taken else {
                set_last_error("no migration batch in flight to complete");
                return -1;
            };
            match m.migrate_complete(ticket) {
                Ok(batch) => {
                    vkback::lat::ev("migwait", batch.wait_us, batch.migrated.len() as u64);
                    vkback::lat::ev("migrate", batch.stats.bytes_migrated, t0.elapsed().as_micros() as u64);
                    for &(start, len) in &batch.migrated {
                        vkback::demote::record_demoted(start as u64, len);
                    }
                    batch.stats.bytes_migrated as i64
                }
                Err(e) => {
                    vkback::lat::ev("migrate", 0, t0.elapsed().as_micros() as u64);
                    set_last_error(e.to_string());
                    -1
                }
            }
        }
        _ => {
            set_last_error("OP_UMEM_MIGRATE: unknown mode");
            -1
        }
    })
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
    /// Submits not seen done yet on the graphics timeline: (serial, when).
    submits: std::collections::VecDeque<(u64, std::time::Instant)>,
    /// Queue signals not reached yet on the graphics timeline: (serial, fence, value), in order.
    signals: std::collections::VecDeque<(u64, u64, u64)>,
    /// Submits not seen done yet on the title compute timeline (`#264`): (serial, when).
    compute_submits: std::collections::VecDeque<(u64, std::time::Instant)>,
    /// Queue signals not reached yet on the title compute timeline (`#264`): (serial, fence, value).
    compute_signals: std::collections::VecDeque<(u64, u64, u64)>,
    /// Reached, not yet handed to the title's side: (fence, value).
    ready: Vec<(u64, u64)>,
    /// Timestamps to write once the timeline reaches their serial (vkback `stamps`).
    stamps: std::collections::VecDeque<(u64, (u64, u8, u32, u64))>,
    done: u64,
    compute_done: u64,
}

impl Fences {
    /// Moves completed stamps and graphics/compute fence signals into `self.ready` (`#264`).
    fn drain_completed(&mut self) -> usize {
        let mut reached = 0usize;
        let done = self.done;
        while self.stamps.front().is_some_and(|s| s.0 <= done) {
            let (_, (address, kind, count, stride)) = self.stamps.pop_front().unwrap();
            let tag = if kind == 2 { DONE_STAMP_SYSTEM } else { DONE_STAMP_GPU };
            for i in 0..u64::from(count) {
                self.ready.push((tag, address + i * stride));
            }
        }
        while self.signals.front().is_some_and(|s| s.0 <= done) {
            let (_, fence, value) = self.signals.pop_front().unwrap();
            reached += 1;
            self.ready.push((fence, value));
        }
        let cdone = self.compute_done;
        while self.compute_signals.front().is_some_and(|s| s.0 <= cdone) {
            let (_, fence, value) = self.compute_signals.pop_front().unwrap();
            reached += 1;
            self.ready.push((fence, value));
        }
        reached
    }
}

fn fence_state() -> &'static (Mutex<Fences>, std::sync::Condvar) {
    static S: OnceLock<(Mutex<Fences>, std::sync::Condvar)> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Waits for each submit's serial on the graphics and title-compute timelines (`#264`); moves the
/// signals it reaches to `ready`.
fn watcher(dev: ash::Device, timeline: vk::Semaphore, compute_timeline: vk::Semaphore) {
    let (m, cv) = fence_state();
    let mut last_done = std::time::Instant::now();
    loop {
        let (next_gfx, next_comp) = {
            let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                let reached = f.drain_completed();
                if reached > 0 {
                    REACHED.fetch_add(reached as u64, Relaxed);
                }
                if !f.ready.is_empty() {
                    cv.notify_all();
                }
                let ng = f.submits.front().map(|&(s, _)| s);
                let nc = f.compute_submits.front().map(|&(s, _)| s);
                if ng.is_some() || nc.is_some() {
                    break (ng, nc);
                }
                f = cv.wait_timeout(f, std::time::Duration::from_millis(5)).unwrap_or_else(|p| p.into_inner()).0;
            }
        };
        let mut sems = [vk::Semaphore::null(); 2];
        let mut vals = [0u64; 2];
        let mut nsems = 0usize;
        if let Some(s) = next_gfx {
            sems[nsems] = timeline;
            vals[nsems] = s;
            nsems += 1;
        }
        if let Some(s) = next_comp {
            if compute_timeline != vk::Semaphore::null() {
                sems[nsems] = compute_timeline;
                vals[nsems] = s;
                nsems += 1;
            }
        }
        let flags = if nsems > 1 { vk::SemaphoreWaitFlags::ANY } else { vk::SemaphoreWaitFlags::empty() };
        let info = vk::SemaphoreWaitInfo::default()
            .flags(flags)
            .semaphores(&sems[..nsems])
            .values(&vals[..nsems]);
        match unsafe { dev.wait_semaphores(&info, 50_000_000) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => continue,
            Err(e) => {
                log_line(&format!("vkback live: timeline wait failed ({e}); fences are answered at once from now on"));
                let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
                f.done = u64::MAX;
                f.compute_done = u64::MAX;
                f.submits.clear();
                f.compute_submits.clear();
                continue;
            }
        }
        let now = std::time::Instant::now();
        let reached_gfx = if let Some(ng) = next_gfx {
            let r = unsafe { dev.get_semaphore_counter_value(timeline) }.unwrap_or(0);
            if r >= ng {
                vkback::lat::ev("reached", r, ng);
            }
            r
        } else {
            0
        };
        let reached_comp = if next_comp.is_some() && compute_timeline != vk::Semaphore::null() {
            unsafe { dev.get_semaphore_counter_value(compute_timeline) }.unwrap_or(0)
        } else {
            0
        };
        let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
        while let Some(&(s, at)) = f.submits.front() {
            if s > reached_gfx {
                break;
            }
            f.submits.pop_front();
            let from = at.max(last_done);
            GPU_BUSY_US.fetch_add(now.saturating_duration_since(from).as_micros() as u64, Relaxed);
            last_done = now;
        }
        while let Some(&(s, at)) = f.compute_submits.front() {
            if s > reached_comp {
                break;
            }
            f.compute_submits.pop_front();
            let from = at.max(last_done);
            GPU_BUSY_US.fetch_add(now.saturating_duration_since(from).as_micros() as u64, Relaxed);
            last_done = now;
        }
        f.done = f.done.max(reached_gfx);
        f.compute_done = f.compute_done.max(reached_comp);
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

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_MU: Mutex<()> = Mutex::new(());

    /// `#235`: the PE side's `(start, len)` pair array becomes one request per pair with the
    /// class's destination, in order.
    #[test]
    fn migrate_requests_decode_pairs_with_the_class_destination_235() {
        let pairs: [u64; 6] = [0x1000_0000, 0x10_0000, 0x2000_0000, 0x4_0000, 0x3000_0000, 0x1_0000];
        // SAFETY: `pairs` holds three pairs and outlives the call.
        let demote = unsafe { migrate_requests(pairs.as_ptr() as u64, 3, Kind::GttWriteCombined) };
        assert_eq!(
            demote,
            vec![
                (0x1000_0000, 0x10_0000, Kind::GttWriteCombined),
                (0x2000_0000, 0x4_0000, Kind::GttWriteCombined),
                (0x3000_0000, 0x1_0000, Kind::GttWriteCombined),
            ]
        );
        // SAFETY: as above, two of the three pairs.
        let compact = unsafe { migrate_requests(pairs.as_ptr() as u64, 2, Kind::Vram) };
        assert_eq!(compact.len(), 2);
        assert!(compact.iter().all(|r| r.2 == Kind::Vram));
    }

    #[test]
    fn umem_migrate_explicit_pause_and_resume_modes_handshake_cleanly() {
        let _serial = TEST_MU.lock().unwrap_or_else(|p| p.into_inner());
        STOPPED.store(false, Relaxed);
        {
            let sync = migrate_sync();
            sync.mu.lock().unwrap().live_active = true;
        }
        let worker = std::thread::spawn(|| {
            while MIGRATE_WANTED.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            let sync = migrate_sync();
            let mut st = sync.mu.lock().unwrap();
            st.parked = true;
            sync.cv_parked.notify_all();
            while st.waiting > 0 {
                st = sync.cv_resume.wait(st).unwrap();
            }
            st.parked = false;
            st.live_active = false;
        });

        let mut pause_call = Call::default();
        pause_call.a[2] = 2;
        assert_eq!(umem_migrate((&raw mut pause_call).cast()), 0);
        assert_eq!(pause_call.ret, 1);
        assert_eq!(MIGRATE_WANTED.load(Ordering::Acquire), 1);

        let mut resume_call = Call::default();
        resume_call.a[0] = pause_call.ret as u64;
        resume_call.a[2] = 3;
        assert_eq!(umem_migrate((&raw mut resume_call).cast()), 0);
        worker.join().unwrap();
        assert_eq!(MIGRATE_WANTED.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fences_drain_completed_tracks_gfx_and_compute_independently_264() {
        let mut f = Fences::default();
        f.signals.push_back((5, 0x100, 1));
        f.compute_signals.push_back((3, 0x200, 7));
        assert_eq!(f.drain_completed(), 0);
        assert!(f.ready.is_empty());

        // Compute completes before graphics: compute fence releases immediately while graphics stays queued.
        f.compute_done = 3;
        assert_eq!(f.drain_completed(), 1);
        assert_eq!(f.ready, vec![(0x200, 7)]);
        assert_eq!(f.signals.len(), 1);
        assert!(f.compute_signals.is_empty());

        // Graphics completes next: graphics fence releases.
        f.done = 5;
        assert_eq!(f.drain_completed(), 1);
        assert_eq!(f.ready, vec![(0x200, 7), (0x100, 1)]);
        assert!(f.signals.is_empty());
    }
}

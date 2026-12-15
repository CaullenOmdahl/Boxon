//! Live driver: the title's GPU calls as they happen (the recorder's event
//! stream, handed over in batches by the Wine side), replayed on
//! [`VulkanBackend`] the way [`frame::replay::Replayer`] replays a capture.
//!
//! Differences to the capture replay, all because the title is running:
//! - Title memory is real: umem maps the title's GPU heaps, so buffers,
//!   root views and indirect arguments are reached in place. Render target
//!   records come with the calls that read them; textures are read from this process's memory
//!   (`process_vm_readv` on ourselves, so an unmapped address is an error,
//!   not a crash).
//! - The view table is boxon-gpu-vk's own: its changes come as events (`ViewEntry`,
//!   `ViewShape`, `ViewForget`), sent under its lock, so in stream order [`ViewTable`]
//!   resolves a slot's words as boxon-gpu-vk's `view_at` does at that point.
//! - Shader containers come in the pipelines' CREATE events; they are kept in memory
//!   for the translator and handed to the shader store's writer as they arrive.
//! - Lists that would run while the driver lags behind the title (more than
//!   `lag_limit` bytes of events queued) are dropped (`dropped_lists`): state
//!   and objects are still followed.
use crate::VulkanBackend;
use frame::backend::*;
use frame::d3d::*;
use frame::decode::{self, Call, Create};
use frame::objects::{Kind, ObjectTable};
use frame::scan::SlotRead;
use frame::texture::{self, TexKey, TextureInfo};
use frame::views::{Resolved, TargetRecord, ViewTable};
use crate::fx::{FxNew, HashMap};
use std::sync::{Arc, Mutex};
use boxrec::event::{Entry, Event, Parsed};
mod execpar;
mod cmdstream;
mod liststage;
mod slots;
mod storestart;
mod present;
mod planes;
mod queuehook;
mod queuesync;
pub use execpar::LIST_THREADS;
pub use liststage::{Decoded, Decoder};
use liststage::{ClosedList, Item, SyncStep};

/// A job run in order on the container thread.
type ContainerJob = Box<dyn FnOnce() + Send>;
/// Standalone queue-signal hook: `(serial, fence, value)`.
type SignalHook = Box<dyn FnMut(u64, u64, u64) + Send>;
/// Standalone stamp-rewrite hook: the serial and the `(u64, u8, u32, u64)` stamp records.
type StampsHook = Box<dyn FnMut(u64, Vec<(u64, u8, u32, u64)>) + Send>;

/// Runs container jobs in order on one thread (`event_inner`, pipeline creations): the title's
/// containers are hashed there (`shaderstore::write_created`). The thread touches no file.
fn container_queue(job: ContainerJob) {
    static TX: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<ContainerJob>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<ContainerJob>();
        let _ = std::thread::Builder::new().name("vkback-containers".into()).spawn(move || {
            while let Ok(j) = rx.recv() {
                // A panic in one job must not end the thread: every later shader's container
                // would never be known and its pipelines would wait for good (xlate.rs).
                crate::xlate::guarded("container hashing", j);
            }
        });
        Mutex::new(tx)
    });
    let _ = umem::lockwait::lock(tx).unwrap_or_else(|p| p.into_inner()).send(job);
}

/// The mark on a slot read the PE side left out (boxon-gpu-vk `record::DEDUPED`).
const DEDUPED: u64 = 1 << 63;

#[derive(Clone, Copy)]
struct Rec {
    seq: u64,
    args_off: u32,
    args_len: u32,
    slots_off: u32,
    slots_len: u32,
    targets_off: u32,
    entry: u16,
    targets_len: u16,
}
const _: () = assert!(std::mem::size_of::<Rec>() == 32);
const _: () = assert!(!std::mem::needs_drop::<Rec>());

/// A list's wait for a memory value (`WaitValue`, `WaitValue64`), as boxon-gpu-vk's `ValueWait`.
#[derive(Clone, Copy, Debug)]
struct ValueWait {
    address: u64,
    op: u32,
    value: u64,
    wide: bool,
}

impl ValueWait {
    /// boxon-gpu-vk `ValueWait::holds_for`: comparison codes 1 never .. 7 greater-or-equal, any
    /// other code counts as met.
    fn holds_for(&self, v: u64) -> bool {
        let (v, r) = if self.wide { (v, self.value) } else { (v & 0xFFFF_FFFF, self.value & 0xFFFF_FFFF) };
        match self.op {
            1 => false,
            2 => v < r,
            3 => v == r,
            4 => v <= r,
            5 => v > r,
            6 => v != r,
            7 => v >= r,
            _ => true,
        }
    }
}

/// What a queue holds behind a wait not yet met (boxon-gpu-vk `queue::Held`): parts of lists cut at
/// their value waits, signals and fence waits, in the order the queue was given them.
enum Held {
    Part { list: u64, src: std::sync::Arc<ClosedList>, cut: Cut, gate: Vec<ValueWait> },
    Signal { fence: u64, value: u64 },
    Wait { fence: u64, value: u64 },
    /// A page-mapping copy (`CopyPageMappingsBatchX`) by its event number: a queue operation on the
    /// console, applied once the queue gets there (maporder.rs).
    /// `released`: handed to the submission thread to release (when, and the renderer's own time
    /// for it); from then on the queue waits until the remapper is done.
    Remap { seq: u64, released: Option<std::time::Instant> },
}

mod listcut;
use listcut::{cut_parts, Cut};

pub use crate::selfread::{peek_small, read_self};
use crate::selfread::UMEM;

/// What the texture provider needs of a resource object.
#[derive(Clone, Copy)]
struct ResMeta {
    desc: ResourceDesc,
    address: Option<u64>,
}

#[derive(Default, Debug)]
pub struct LiveStats {
    pub events: u64,
    pub bytes: u64,
    pub creates: u64,
    pub calls: u64,
    pub lists_run: u64,
    pub dropped_lists: u64,
    pub executes: u64,
    pub presents: u64,
    pub shown: u64,
    pub decode_errors: u64,
    pub targets_unresolved: u64,
    pub textures_uploaded: u64,
    pub textures_empty: u64,
    /// Slots written again after a texture-room refusal (`VulkanBackend::retry_slots`).
    pub slots_retried: u64,
}

pub struct Live {
    pub be: VulkanBackend,
    objects: ObjectTable,
    /// boxon-gpu-vk's view table, from its events.
    table: ViewTable,
    /// The list stage (liststage.rs) while it runs on this thread (`batch`); `take_decoder` moves it
    /// to a thread of its own, which then feeds `run`.
    decoder: Option<Decoder>,
    slot_cache: crate::slotcache::SlotCache,
    /// Slots nulled by a supersede, with the words they held then (`forget_slots`,
    /// `VulkanBackend::supersede_placed`): at most one entry per slot.
    stale_words: HashMap<u64, [u32; 3]>,
    /// Monotonic generation incremented whenever `stale_words` records a new supersede.
    stale_gen: u64,
    /// View-table events: (applied, did not parse).
    table_events: [u64; 2],
    created: crate::fx::FxSet<(u64, u64)>,
    /// Ids whose latest object is made in the backend and not gone (`obj`'s fast path).
    known: crate::fx::FxSet<u64>,
    shaders_known: usize,
    meta: Arc<Mutex<HashMap<u64, ResMeta>>>,
    pub stats: LiveStats,
    /// Events queued behind the one being handled (set by the caller): lists are dropped above `lag_limit`.
    pub lag: u64,
    pub lag_limit: u64,
    frame_started: std::time::Instant,
    last_log: std::time::Instant,
    frame_ms: Vec<f64>,
    /// Telemetry lines of the last 60-present window still to write, one per present (`#232`):
    /// 2 = the texture-life line next, 1 = the memory line next, 0 = none.
    tele_deferred: u8,
    gpu_ms: f64,
    pub log: Box<dyn FnMut(&str) + Send>,
    /// Standalone (`BOXON_VKBACK=2`): called with (serial, fence, value) at each graphics queue signal;
    /// the fence is reached when the graphics timeline passes `serial`.
    pub on_signal: Option<SignalHook>,
    /// Standalone: called with the serial of each graphics submit.
    pub on_submit: Option<Box<dyn FnMut(u64) + Send>>,
    /// Standalone (`#264`): called with (comp_serial, fence, value) at each compute queue signal.
    pub on_compute_signal: Option<SignalHook>,
    /// Standalone (`#264`): called with the serial of each title compute submit.
    pub on_compute_submit: Option<Box<dyn FnMut(u64) + Send>>,
    /// Standalone: timestamps to write again once the timeline reaches the serial.
    pub on_stamps: Option<StampsHook>,
    /// Renderer time spent on batches (µs), for the per-frame line.
    pub busy_us: u64,
    /// The last graphics timeline serial handed to `on_submit`.
    reported_serial: u64,
    /// The last title compute timeline serial handed to `on_compute_submit` (`#264`).
    reported_compute_serial: u64,
    /// Last `maporder::done_seq()` observed by `Live::run` so completed remaps release held queues promptly (#210).
    last_remap_done: u64,
    /// The lost device was logged and its work freed.
    lost_handled: bool,
    /// Value waits whose memory could not be read (counted as met).
    value_unreadable: std::cell::Cell<u64>,
    /// What each queue holds behind a wait.
    held: HashMap<u64, std::collections::VecDeque<Held>>,
    /// Per fence: the highest value signalled so far, by a queue signal submitted in vkback's
    /// order or by the CPU.
    // INVARIANT (#264): cross-queue fence and label-write semaphore dependencies are tracked in
    // `qsync` (`live/queuesync.rs`) so `kind == 2` compute queues synchronize cleanly with graphics.
    fence_values: HashMap<u64, u64>,
    /// Cross-queue timeline semaphore graph (`#264`: `last_submit`, `fence_points`, `label_writes`,
    /// `pending_waits`).
    qsync: queuesync::QueueSync,
    /// Holds made, waits passed unmet at a present.
    pub wait_stats: (u64, u64),
    /// While `<VKB_LIVE_SHOT>.trace` exists: every list call of the next frame goes to `<shot>.trace.txt`.
    trace: Option<std::fs::File>,
    /// The texture the frame's last barrier hands to the display (layout 31): what the title
    /// presents. The Present call's own resource is not the image drawn to (live2-d).
    present_hint: Option<u64>,
    /// Distinct textures transitioned to layout 31 (PRESENT) since the last present, in order.
    /// In 2-plane mode (Series S), Plane 0 is the 3D scene and Plane 1 is the UI overlay.
    present_planes: Vec<u64>,
    /// Whether the 2-plane composition log line has been emitted.
    logged_two_plane: bool,
    /// The `PresentX` plane-parameter log lines (#216, `planes::PlaneProbe`).
    plane_probe: planes::PlaneProbe,
    /// Closed-loop Dynamic Profile governor runtime adapter (#211; inactive unless opted in).
    governor: crate::governor::LiveGovernor,
    rdc_on: bool,
    /// `<shot>.toggle`: runtime switches set mid-run (switches.rs).
    toggles: crate::switches::Toggles,
    /// `<shot>.gpuprof`: 1 while the profiled frame records (gpuprof.rs).
    gpuprof: bool,
    /// Frame flight recorder (frec.rs): one record per present.
    frec: crate::frec::Rec,
    /// The frame gpuprof records now was started by the `VKB_FREC_ARM` window.
    frec_window: bool,
    /// Event counts since the last profile line (slot read, list call, view table, other call, replayed slot reads, replayed list calls).
    ev_counts: [u64; 9],
    /// Left-out slot reads checked (`BOXON_VKBACK_DEDUPE=check`): seen, would have written,
    /// would have touched a depth twin.
    dedupe_check: [u64; 3],
}

/// RenderDoc's in-app API (1.6), if its layer is loaded into this process.
fn rdc_api() -> Option<*const *const std::ffi::c_void> {
    static API: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let a = *API.get_or_init(|| unsafe {
        #[cfg(unix)]
        let get = {
            let lib = libc::dlopen(c"librenderdoc.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
            if lib.is_null() {
                return 0;
            }
            libc::dlsym(lib, c"RENDERDOC_GetAPI".as_ptr())
        };
        #[cfg(windows)]
        let get = {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            let lib = GetModuleHandleA(c"renderdoc.dll".as_ptr().cast());
            if lib.is_null() {
                return 0;
            }
            match GetProcAddress(lib, c"RENDERDOC_GetAPI".as_ptr().cast()) {
                Some(p) => p as *mut std::ffi::c_void,
                None => return 0,
            }
        };
        if get.is_null() {
            return 0;
        }
        let get: extern "C" fn(i32, *mut *mut std::ffi::c_void) -> i32 = std::mem::transmute(get);
        let mut api = std::ptr::null_mut();
        if get(10600, &mut api) == 1 { api as usize } else { 0 }
    });
    (a != 0).then_some(a as *const *const std::ffi::c_void)
}

fn rdc_template(path: &str) -> bool {
    let Some(api) = rdc_api() else { return false };
    let c = std::ffi::CString::new(path).unwrap();
    unsafe {
        let f: extern "C" fn(*const std::ffi::c_char) = std::mem::transmute(*api.add(11));
        f(c.as_ptr());
    }
    true
}

/// Start (19) or End (21) FrameCapture on the device of `instance`.
fn rdc_call(slot: usize, instance: ash::vk::Instance) {
    let Some(api) = rdc_api() else { return };
    use ash::vk::Handle;
    unsafe {
        // RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE: the dispatch table pointer.
        let dev = *(instance.as_raw() as *const *mut std::ffi::c_void);
        let f: extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void) -> u32 = std::mem::transmute(*api.add(slot));
        f(dev, std::ptr::null_mut());
    }
}

impl Live {
    /// F9 (hotkey.rs `Action::Mark`) at this present: the marker line, the screenshot of the frame shown
    /// next (present.rs), and the mark's number when RenderDoc's layer is loaded (`present` starts its capture).
    fn mark(&mut self) -> Option<u32> {
        let rdc = rdc_api().is_some() && !self.rdc_on && crate::envc!("VKB_LIVE_SHOT").is_ok();
        let (n, line) = crate::hotkey::mark_line(self.stats.presents, self.frame_started, rdc)?;
        (self.log)(&line);
        self.be.pipes.hold.window.mark_next(n, self.stats.presents);
        rdc.then_some(n)
    }

    pub fn new(mut be: VulkanBackend, log: Box<dyn FnMut(&str) + Send>) -> Live {
        // The frame decoders' rule-32 errors (short struct reads) go where vkback's do.
        let _ = frame::rd::FAIL.set(|kind, detail| {
            umem::loud::fail(kind, || detail);
        });
        if let Some(t) = be.tm.as_ref() {
            let _ = UMEM.set(t.m.clone());
        }
        let meta: Arc<Mutex<HashMap<u64, ResMeta>>> = Arc::default();
        let m2 = meta.clone();
        be.set_texture_provider(Box::new(move |k| provide(&m2, k)));
        be.live = true;
        // #234: the TLAS instance ring is made here, not at the first TLAS build (live_slab.rs).
        if be.accel_fn.is_some() && crate::rtas::hw_rt_enabled()
            && let Err(e) = be.rtas.live.prewarm_inst_ring(&be.d) {
                be.note("TLAS instance ring not made at start (made at the first build)", || e);
            }
        if crate::envc!("VKB_MARKS").is_err() {
            be.marks_on = false;
        }
        // The live switch VKB_NO_RTBUILD (structure builder off) was removed in the instance-node merge
        // (2026-11-29, rule 28): the builder is needed (lit interiors, f267950f). vk-replay keeps it while
        // recordings use the recording arena, where the builder does not work yet.
        be.debug_ops(false);
        crate::watch::start();
        be.use_direct_descriptors();
        be.lat_init();
        crate::submit::boost_thread_priority();
        be.start_submitter();
        be.start_img_precreator();
        be.warm_init();
        let mut live = Live {
            be,
            objects: ObjectTable::default(),
            table: ViewTable::default(),
            decoder: Some(Decoder::default()),
            slot_cache: Default::default(),
            stale_words: Default::default(),
            stale_gen: 0,
            table_events: [0; 2],
            created: Default::default(),
            known: Default::default(),
            shaders_known: 0,
            meta,
            stats: LiveStats::default(),
            lag: 0,
            lag_limit: 64 << 20,
            frame_started: std::time::Instant::now(),
            last_log: std::time::Instant::now(),
            frame_ms: vec![],
            tele_deferred: 0,
            gpu_ms: 0.0,
            log,
            on_signal: None,
            on_submit: None,
            on_compute_signal: None,
            on_compute_submit: None,
            on_stamps: None,
            busy_us: 0,
            reported_serial: 0,
            reported_compute_serial: 0,
            last_remap_done: 0,
            lost_handled: false,
            value_unreadable: std::cell::Cell::new(0),
            held: HashMap::new(),
            fence_values: HashMap::new(),
            qsync: queuesync::QueueSync::new(),
            wait_stats: (0, 0),
            trace: None,
            present_hint: None,
            present_planes: Vec::new(),
            logged_two_plane: false,
            plane_probe: planes::PlaneProbe::default(),
            governor: crate::governor::LiveGovernor::default(),
            rdc_on: false,
            toggles: Default::default(),
            gpuprof: false,
            frec: crate::frec::Rec::new(),
            frec_window: false,
            ev_counts: [0; 9],
            dedupe_check: [0; 3],
        };
        live.store_start();
        live
    }

    /// Handles a batch: events as in `events.bin` (kind u8, seq u64, len u32, payload). The list
    /// stage runs here too (tools and tests; the game moves it to its own thread, `take_decoder`).
    pub fn batch(&mut self, b: &[u8]) {
        let Some(mut dec) = self.decoder.take() else {
            (self.log)("vkback live: batch() after take_decoder(): the batch is left out");
            return;
        };
        let d = dec.decode(b.to_vec());
        self.run(&d);
        dec.reuse(d);
        self.decoder = Some(dec);
    }

    /// The list stage, to run on another thread: its `Decoded` batches go to `run`, in order, and
    /// back to `Decoder::reuse` afterwards.
    pub fn take_decoder(&mut self) -> Option<Decoder> {
        self.decoder.take()
    }

    /// Handles a batch that went through the list stage.
    pub fn run(&mut self, d: &Decoded) {
        let started = crate::tick::Tick::now();
        self.stats.bytes += d.bytes.len() as u64;
        self.stats.events += d.counts[0];
        self.stats.calls += d.counts[1];
        self.ev_counts[0] += d.counts[2];
        self.ev_counts[1] += d.counts[3];
        self.be.pf_add("aside: list stage of the events (liststage.rs, on its own thread: not the renderer's time)", d.took);
        if self.be.held_failed() {
            // The device is gone: nothing more is recorded or allocated. Queue signals are still
            // answered (the watcher's timeline wait fails and answers everything), so the title
            // runs on without a GPU and the run ends on its own terms.
            if !self.lost_handled {
                self.lost_handled = true;
                // Remaps are not waited for any more (the remapper maps what is left in order).
                crate::maporder::stop();
                (self.log)(&format!("vkback live: DEVICE LOST at present {}; the renderer stops recording and frees its work (issues: {:?})", self.stats.presents, self.be.issues.iter().filter(|(k, _)| k.contains("lost") || k.contains("failed")).collect::<Vec<_>>()));
                self.be.release_after_loss();
            }
            self.answer_signals(d);
            self.busy_us += started.elapsed().as_micros() as u64;
            return;
        }
        // Latency trace: a batch over 30 ms gets its profile split (what it spent the time on).
        let before = crate::lat::on().then(|| self.be.prof_snap());
        // Timed per batch, not per event (a timer per event cost more than many events).
        let t0 = crate::tick::Tick::now();
        for i in &d.items {
            self.item(&d.bytes, i);
        }
        self.poll_completed_remaps();
        self.be.pf("live: all events (total, includes the rest)", t0);
        if let Some(before) = before {
            let took = started.elapsed();
            if took > std::time::Duration::from_millis(30) {
                let mut parts = crate::lat::prof_delta(&before, &self.be.prof_snap());
                parts.retain(|p| p.0 > 0.5);
                let text: Vec<String> = parts.iter().take(8).map(|(ms, k, n)| format!("{k}={ms:.1}ms/{n}")).collect();
                crate::lat::ev_text("slowbatch", &format!("{:.1}ms {}", took.as_secs_f64() * 1e3, text.join(" | ")));
            }
        }
        self.busy_us += started.elapsed().as_micros() as u64;
    }

    /// After a lost device: only the queue signals of a batch, handed to the watcher as reached.
    fn answer_signals(&mut self, d: &Decoded) {
        for i in &d.items {
            let Item::Event { kind, seq, at } = i else { continue };
            let e = Event { kind: *kind, seq: *seq, payload: &d.bytes[at.clone()] };
            if let Parsed::Call { entry, this, args } = e.parse()
                && entry == Entry::Signal as u16
                    && let Ok(rec) = decode::decode_call(entry, this, args)
                        && let Call::Signal { fence, value } = rec.call {
                            let serial = self.be.submitted_serial();
                            if let Some(f) = self.on_signal.as_mut() {
                                f(serial, fence, value);
                            }
                        }
        }
    }

    fn item(&mut self, bytes: &[u8], i: &Item) {
        match i {
            Item::Event { kind, seq, at } => self.event(Event { kind: *kind, seq: *seq, payload: &bytes[at.clone()] }),
            Item::Execute { seq, at, slots, lists } => {
                if let Parsed::Call { entry, this, args } = (Event { kind: boxrec::event::CALL, seq: *seq, payload: &bytes[at.clone()] }).parse() {
                    self.call(*seq, entry, this, args, slots, lists);
                }
            }
        }
        self.poll_completed_remaps();
    }

    /// Releases any queue held behind a completed deferred `CopyPageMappingsBatchX` as soon as
    /// `maporder::done_seq()` advances, even mid-batch (#210).
    #[inline]
    fn poll_completed_remaps(&mut self) {
        if !self.held.is_empty() {
            let done = crate::maporder::done_seq();
            if done != self.last_remap_done {
                self.last_remap_done = done;
                self.release(None);
                self.report_submitted();
            }
        }
    }

    fn event(&mut self, e: Event<'_>) {
        // Timed by kind where an event can be long: creations, releases, title-memory writes.
        let label = match e.kind {
            boxrec::event::CREATE => Some("live: ev create (objects, pipelines)"),
            boxrec::event::GONE => Some("live: ev gone (destroy)"),
            boxrec::event::WRITTEN => Some("live: ev title memory written (texture watch)"),
            _ => None,
        };
        let t0 = label.map(|_| crate::tick::Tick::now());
        self.event_inner(e);
        if let (Some(l), Some(t0)) = (label, t0) {
            self.be.pf(l, t0);
        }
    }

    fn event_inner(&mut self, e: Event<'_>) {
        let demoted = crate::demote::take_demoted();
        if !demoted.is_empty() {
            self.be.refresh_demoted_texwatch(&demoted);
        }
        if e.kind == boxrec::event::WRITTEN {
            self.be.title_written(&crate::texwatch::parse_written(e.payload));
            return;
        }
        match e.parse() {
            Parsed::Create { entry, this, made, addresses, args } => {
                self.stats.creates += 1;
                match decode::decode_create(entry, this, made, addresses, args) {
                    Ok(c) => {
                        if let Create::Pipeline { shaders, graphics } = &c.create {
                            let t0 = crate::tick::Tick::now();
                            // Hashed on a thread of their own (a burst of creations with new shaders
                            // took 150-230 ms here, g31/g32) and kept in memory; the translation
                            // that reads a container is queued later, at the pipeline's first use.
                            // The shader store's writer gets each new container and state blob
                            // (shaderstore.rs).
                            let jobs: Vec<(String, Vec<u8>)> = shaders.iter().map(|(stage, code)| (stage.to_string(), code.to_vec())).collect();
                            let state = graphics.map(|b| (crate::shaderstore::hash16(b), b.to_vec()));
                            if let Some((h, _)) = &state {
                                self.be.sstore.created(c.made, *h);
                            }
                            let (tools, record) = (self.be.cfg.tools.clone(), self.be.sstore.dir().is_some());
                            container_queue(Box::new(move || crate::shaderstore::write_created(&tools, record, jobs, state)));
                            self.be.pf("live: create: shader containers (queued)", t0);
                        }
                        self.objects.create(e.seq, &c);
                        self.known.remove(&c.made);
                        // INVARIANT (#172): Clear `gone_ids` on live object creation before slot reads observe the recycled ID.
                        self.be.res.gone_ids.remove(&c.made);
                        // A descriptor heap goes to the backend when it is made, not at its first bind:
                        // boxon-gpu-vk sends the slots the title writes from its creation on
                        // (`descriptor::sent`), and the backend refuses a slot of a heap it does not know
                        // (51 such writes in heapsync/hs1, the heap's creations).
                        if let Create::DescriptorHeap { .. } = &c.create {
                            self.obj(c.made, e.seq);
                        }
                        // The table's shader list grew: the backend's view of it too.
                        self.sync_shaders();
                        if let Create::Pipeline { .. } = &c.create
                            && let Some(Kind::Pipeline(p)) = self.objects.get(c.made, e.seq).map(|o| &o.kind) {
                                let p = p.clone();
                                let t0 = crate::tick::Tick::now();
                                self.be.warm_title_created(c.made, &p);
                                self.be.pf("live: create: warm-up key", t0);
                            }
                        if let Some(o) = self.objects.get(c.made, e.seq) {
                            match &o.kind {
                                Kind::Heap { .. } => {
                                    if let Some(a) = o.addresses.first() {
                                        self.be.cfg.heap_addrs.insert(o.id, *a);
                                    }
                                }
                                Kind::Resource(r) => {
                                    if let Some(desc) = r.desc {
                                        let address = r.address.or(o.addresses.first().copied()).or_else(|| r.heap.and_then(|(h, off)| self.be.cfg.heap_addrs.get(&h).map(|b| b + off)));
                                        umem::lockwait::lock(&self.meta).unwrap().insert(o.id, ResMeta { desc, address });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Err(_) => self.stats.decode_errors += 1,
                }
            }
            Parsed::Gone(id) => {
                self.be.warm_gone(id);
                self.be.sstore.gone(id);
                self.known.remove(&id);
                if self.objects.get(id, e.seq).is_some_and(|o| self.created.remove(&(id, o.created))) {
                    self.be.destroy_object(id);
                }
                self.objects.gone(e.seq, id);
                umem::lockwait::lock(&self.meta).unwrap().remove(&id);
            }
            // (An Execute comes with its slots and lists: `item`.)
            Parsed::Call { entry, this, args } => self.call(e.seq, entry, this, args, &[], &[]),
            _ => {}
        }
    }

    /// A call that is not a list's (those stay in the list stage, liststage.rs). `slots`, `lists`: an
    /// Execute's (`Item::Execute`).
    fn call(&mut self, seq: u64, entry: u16, this: u64, args: &[u8], slots: &[SlotRead], lists: &[Option<Arc<ClosedList>>]) {
        let t0 = crate::tick::Tick::now();
        let Ok(rec) = decode::decode_call(entry, this, args) else {
            self.stats.decode_errors += 1;
            return;
        };
        if let Call::PipelineBuilder { pipeline, builder } = rec.call {
            self.be.set_builder(pipeline, builder);
            return;
        }
        if let Call::RtasBuild { kind, dst_va, src_va, flags, as_type, num_descs, instances_va, geoms, .. } = rec.call {
            self.be.handle_rtas_build(kind, dst_va, src_va, flags, as_type, num_descs, instances_va, &geoms);
            self.be.pf(if as_type == 0 { "live: call RtasBuild (TLAS)" } else { "live: call RtasBuild (BLAS)" }, t0);
            return;
        }
        if let Call::RtasCopy { dst_va, src_va, mode, .. } = rec.call {
            self.be.handle_rtas_copy(dst_va, src_va, mode);
            self.be.pf("live: call RtasCopy", t0);
            return;
        }
        if let Call::SetName { utf16 } = rec.call {
            let name = decode::decode_utf16le(utf16);
            self.objects.set_name(seq, this, name.as_deref());
            self.be.set_name(this, name.as_deref());
            return;
        }
        if matches!(rec.call, Call::ViewEntry { .. } | Call::ViewShape { .. } | Call::ViewForget { .. }) {
            let entry_idx = match &rec.call {
                Call::ViewEntry { i, .. } => Some(*i),
                _ => None,
            };
            let shape_idx = match &rec.call {
                Call::ViewShape { number, .. } => Some(*number),
                _ => None,
            };
            let ok = self.table.apply(&rec.call);
            if ok {
                if let Some(n) = shape_idx
                    && let Some(&(u, ref r, _)) = self.table.shapes.get(n as usize)
                {
                    self.be.prewarm_placed_resource_words(u, r);
                }
                if let Some(i) = entry_idx
                    && let Some((frame::views::View::Placed { unordered, resource, desc }, _)) =
                        self.table.entries.get(i as usize)
                {
                    let (u, r, d) = (*unordered, *resource, *desc);
                    self.be.prewarm_placed_resource_words(u, &r);
                    if !u {
                        self.be.prewarm_placed_entry(&r, &d, self.lag <= self.lag_limit);
                    }
                }
            }
            self.table_events[usize::from(!ok)] += 1;
            self.ev_counts[2] += 1;
            self.be.pf("live: ev view table (decode+apply)", t0);
            return;
        }
        self.ev_counts[3] += 1;
        self.be.tick(seq);
        let label = match &rec.call {
            Call::Execute { .. } => "live: call Execute (incl. run_list, submit)",
            Call::Signal { .. } => "live: call Signal",
            Call::Wait { .. } => "live: call Wait",
            Call::FenceSignal { .. } => "live: call FenceSignal",
            Call::Present { .. } => "live: call Present (incl. present())",
            // Counted, not timed: ~18,000 a frame in the world holding under 0.5 ms of work, while
            // their timers cost more than that (perf-2 p7/p12: 1.13 M of the 2.1 M timed sections
            // per 60 presents). Their time stays inside "live: all events".
            _ => "",
        };
        if label.is_empty() {
            self.call_inner(seq, this, &rec.call, slots, lists);
            self.be.hot_counts.inc_call_other();
        } else {
            let t0 = crate::tick::Tick::now();
            self.call_inner(seq, this, &rec.call, slots, lists);
            self.be.pf(label, t0);
        }
        // Every serial the timeline will reach goes to the fence watcher, whoever submitted it:
        // an Execute, the setup work a present flushes (`flush_setup`), anything else. A queue
        // signal waits for the last serial; one the watcher never heard of was reached only
        // once a later Execute's serial was (2026-11-26: the boot stalled for good when the
        // title waited for that signal before submitting more).
        self.report_submitted();
    }

    /// Publishes any newly submitted GPU serial and queued timestamps to the fence watcher (#210).
    #[inline]
    fn report_submitted(&mut self) {
        let serial = self.be.submitted_serial();
        // The timestamps of what this call submitted go first: the watcher writes them before it
        // moves any fence behind `serial`.
        if !self.be.stamps.is_empty() {
            let stamps = std::mem::take(&mut self.be.stamps);
            if let Some(f) = self.on_stamps.as_mut() {
                f(serial, stamps);
            }
        }
        if serial > self.reported_serial {
            self.reported_serial = serial;
            if let Some(f) = self.on_submit.as_mut() {
                f(serial);
            }
        }
        let cserial = self.be.compute_submitted_serial();
        if cserial > self.reported_compute_serial {
            self.reported_compute_serial = cserial;
            if let Some(f) = self.on_compute_submit.as_mut() {
                f(cserial);
            }
        }
    }

    fn call_inner(&mut self, seq: u64, this: u64, call: &Call, slots: &[SlotRead], recs: &[Option<Arc<ClosedList>>]) {
        match call {
            Call::Execute { lists } => {
                // Each list's recording as closed when the Execute came (liststage.rs), by its place in `lists`.
                let closed = |i: usize| recs.get(i).and_then(|r| r.as_ref());
                crate::lat::ev("exec", seq, lists.len() as u64);
                self.stats.executes += 1;
                self.obj(this, seq);
                // The slots boxon-gpu-vk brought its host heaps up to date with before the
                // submission (`resync_title_writes`, slots picked by index: no table read names
                // them), as the D3D12 path's sync_heaps does.
                let mut active_tables = Vec::new();
                for r in recs.iter().flatten() {
                    active_tables.extend_from_slice(&r.root_tables);
                }
                self.be.set_active_root_tables(&active_tables);
                self.be.take_paced_slots();
                self.be.index_slots_begin();
                self.slot_reads_coalesced(slots, seq, true);
                // Slots written again from title memory (`Live::retry_slot_reads`).
                let retry = self.retry_slot_reads();
                self.stats.slots_retried += retry.len() as u64;
                self.slot_reads(&retry, seq);
                self.be.index_slots_end();
                self.be.set_active_root_tables(&[]);
                let drop = self.lag > self.lag_limit;
                // Textures whose memory was written since: filled again ahead of these lists.
                if !drop {
                    self.be.refresh_dirty();
                    if !self.be.desc.uncache.is_empty() {
                        self.forget_slots();
                    }
                }
                let t = crate::tick::Tick::now();
                if !drop && (self.held.get(&this).is_some_and(|h| !h.is_empty()) || self.lists_wait(recs)) {
                    // boxon-gpu-vk `submit_cut`: the lists are given to the queue part by part,
                    // each part behind the value waits it starts at.
                    self.wait_stats.0 += 1;
                    if self.wait_stats.0 <= 4 {
                        (self.log)(&format!("vkback live: queue {this:#x} holds a submission of {} lists behind waits", lists.len()));
                    }
                    for (i, &l) in lists.iter().enumerate() {
                        if self.obj(l, seq).is_none() {
                            continue;
                        }
                        let Some(v) = closed(i).cloned() else { continue };
                        let parts = cut_parts(&v, &v.args_buf, l);
                        let q = self.held.entry(this).or_default();
                        for (gate, cut) in parts {
                            q.push_back(Held::Part { list: l, src: v.clone(), cut, gate });
                        }
                    }
                    self.release(None);
                } else {
                    let mut ran_pairs: Vec<(u64, &Arc<ClosedList>)> = Vec::with_capacity(lists.len());
                    for (i, &l) in lists.iter().enumerate() {
                        // A list stays executable (the title submits some lists again without recording them anew).
                        let Some(v) = closed(i) else { continue };
                        if drop {
                            self.stats.dropped_lists += 1;
                            continue;
                        }
                        if self.trace.is_none() && v.is_skippable() {
                            continue;
                        }
                        if self.obj(l, seq).is_none() {
                            continue;
                        }
                        ran_pairs.push((l, v));
                    }
                    if !ran_pairs.is_empty() {
                        let prefer_compute = self.prefer_compute_queue(this);
                        let list_refs: Vec<&Arc<ClosedList>> = ran_pairs.iter().map(|&(_, v)| v).collect();
                        self.collect_cross_label_waits(this, &list_refs);
                        if prefer_compute {
                            self.be.begin_compute_recording();
                        }
                        self.run_whole_lists(&ran_pairs);
                        if prefer_compute {
                            self.be.end_compute_recording();
                        }
                        let ran: Vec<u64> = ran_pairs.iter().map(|&(l, _)| l).collect();
                        self.submit_recorded(
                            this,
                            &ran,
                            prefer_compute,
                            ran_pairs.iter().flat_map(|&(_, v)| v.label_writes.iter().copied()),
                        );
                        let waits = self.census_list_waits(ran_pairs.iter().map(|&(_, v)| v));
                        self.census_submit(this, &waits, ran_pairs.iter().flat_map(|&(_, v)| v.label_writes.iter().copied()));
                    }
                }
                self.gpu_ms += t.elapsed().as_secs_f64() * 1e3;
                crate::lat::ev("execd", seq, self.be.submitted_serial());
            }
            Call::Signal { fence, value } => {
                self.obj(*fence, seq);
                if self.held.get(&this).is_some_and(|h| !h.is_empty()) {
                    self.held.entry(this).or_default().push_back(Held::Signal { fence: *fence, value: *value });
                } else {
                    self.signal_now(this, *fence, *value);
                }
                self.release(None);
            }
            Call::Wait { fence, value } => {
                self.obj(*fence, seq);
                self.be.wait(this, *fence, *value);
                // boxon-gpu-vk `queue::wait`: what the queue is given next is held until the fence
                // gets there.
                if self.held.get(&this).is_some_and(|h| !h.is_empty()) || self.fence_values.get(fence).copied().unwrap_or(0) < *value {
                    self.held.entry(this).or_default().push_back(Held::Wait { fence: *fence, value: *value });
                } else {
                    self.qsync.on_fence_wait(this, *fence, *value, true);
                    self.census_wait(this, *fence, *value);
                }
            }
            Call::CopyPageMappingsRanges { .. } => {
                // boxon-gpu-vk `queue::copy_page_mappings`: what the queue holds runs first; the queue
                // holds what comes after it until it is mapped (`release`, `remap_front`).
                self.held.entry(this).or_default().push_back(Held::Remap { seq, released: None });
                self.release(None);
            }
            Call::FenceSignal { value } => {
                self.be.fence_signal(this, *value);
                self.census_cpu_signal(this, *value);
                self.qsync.record_cpu_signal(this, *value);
                let v = self.fence_values.entry(this).or_insert(0);
                *v = (*v).max(*value);
                self.release(None);
            }
            Call::Present { resources, plane_params, .. } => {
                // boxon-gpu-vk: what a queue still holds at a present runs now, whatever it waits
                // for (a wait is not kept across frames).
                let t0 = crate::tick::Tick::now();
                self.release(Some(this));
                self.be.pf("present: release what queues hold behind waits", t0);
                crate::lat::ev("present", self.stats.presents + 1, 0);
                // The presenter's blit and vkQueuePresent follow the frame's work on the submission
                // thread (`queue_call`); the renderer does not wait for it.
                self.be.flush_held();
                self.stats.presents += 1;
                for &r in resources {
                    self.obj(r, seq);
                }
                let t0 = crate::tick::Tick::now();
                self.present(resources, plane_params.as_ref());
                self.be.pf("present: total of present()", t0);
                crate::lat::ev("shown", self.stats.presents, 0);
                let t0 = crate::tick::Tick::now();
                crate::lat::flush();
                self.be.pf("lat: trace written (VKB_LAT)", t0);
            }
            Call::CreateSrv { resource, .. } | Call::CreateRtv { resource, .. } | Call::CreateDsv { resource, .. } => {
                if *resource != 0 {
                    self.obj(*resource, seq);
                }
            }
            Call::CreateUav { resource, counter, .. } => {
                for r in [*resource, *counter] {
                    if r != 0 {
                        self.obj(r, seq);
                    }
                }
            }
            _ => {}
        }
    }

    /// The remap at the front of `queue` (everything the queue was given before it is recorded and
    /// handed to the submission thread). A deferred one (maporder.rs) is released on the submission
    /// thread right after those submissions went to the GPU queue (so umem's bind flush waits for
    /// them), and the queue holds everything after it until the remapper is done: the console's order
    /// queued earlier (console queue order). The renderer goes on with other queues meanwhile (not ordered against it on the
    /// console either); signals behind it, and other queues' waits on them, come after it. `all` (a
    /// present): waits for it. Whether it is done (popped).
    fn remap_front(&mut self, queue: u64, all: bool) -> bool {
        let Some(&Held::Remap { seq, released }) = self.held.get(&queue).and_then(|h| h.front()) else { return true };
        match released {
            None if crate::maporder::is_deferred(seq) => {
                let t0 = crate::tick::Tick::now();
                crate::lat::ev("rmhand", seq, 0);
                self.be.queue_call(Box::new(move || crate::maporder::release(seq)));
                self.be.pf("live: remap in queue order: handed to the submission thread", t0);
                if let Some(Held::Remap { released, .. }) = self.held.get_mut(&queue).and_then(|h| h.front_mut()) {
                    *released = Some(std::time::Instant::now());
                }
                return self.remap_front(queue, all);
            }
            None => {}
            Some(at) => {
                if !crate::maporder::is_done(seq) {
                    if !all {
                        return false;
                    }
                    let t0 = crate::tick::Tick::now();
                    if !crate::maporder::wait_done(seq) {
                        (self.log)(&format!("vkback live: ERROR page-mapping copy {seq} of queue {queue:#x} not done after 5 s; its queue goes on without it (map-order)"));
                    }
                    self.be.pf("live: remap in queue order: present waits for the remapper", t0);
                }
                let took = at.elapsed();
                crate::lat::ev("remap", seq, took.as_micros() as u64);
                crate::maporder::finished(took, |l| (self.log)(&format!("vkback live: page-mapping copy {seq} of queue {queue:#x}: {l}")));
            }
        }
        self.held.get_mut(&queue).and_then(|h| h.pop_front());
        crate::maporder::reached(seq);
        true
    }

    /// Runs what queues hold as far as it can (the renderer's idle tick: a remap may be done while no
    /// event comes, e.g. the title waits for a fence behind it).
    pub fn poll_held(&mut self) {
        if !self.held.is_empty() {
            self.last_remap_done = crate::maporder::done_seq();
            self.release(None);
            self.report_submitted();
        }
    }

    fn signal_now(&mut self, queue: u64, fence: u64, value: u64) {
        self.be.signal(queue, fence, value);
        self.census_signal(queue, fence, value);
        let (vk_kind, serial) =
            self.qsync.record_gpu_signal(queue, fence, value, self.be.submitted_serial());
        crate::lat::ev("signal", fence, serial);
        let v = self.fence_values.entry(fence).or_insert(0);
        *v = (*v).max(value);
        match vk_kind {
            crate::tape::QueueFamilyKind::Compute => {
                if let Some(f) = self.on_compute_signal.as_mut() {
                    f(serial, fence, value);
                }
            }
            crate::tape::QueueFamilyKind::Graphics => {
                if let Some(f) = self.on_signal.as_mut() {
                    f(serial, fence, value);
                }
            }
        }
    }

    /// Whether a leading remap on queue `q` must block `Present` on `pq`: true for the presenting
    /// queue itself, any queue holding GPU work behind the remap, or any queue holding a fence signal
    /// awaited by another queue. Independent async copy/remap queues finish asynchronously.
    fn remap_blocks_present(&self, q: u64, pq: u64) -> bool {
        if q == pq {
            return true;
        }
        let Some(h) = self.held.get(&q) else { return false };
        if h.iter().any(|x| matches!(x, Held::Part { .. })) {
            return true;
        }
        h.iter().any(|x| {
            let Held::Signal { fence, value } = *x else { return false };
            self.held.iter().any(|(&oq, oh)| {
                oq != q && oh.iter().any(|w| matches!(w, Held::Wait { fence: wf, value: wv } if *wf == fence && *wv <= value))
            })
        })
    }

    /// boxon-gpu-vk `queue::release_held`: runs what queues hold as far as their waits are met
    /// (`present_queue`: at a present, runs everything except independent async queue remaps), each
    /// queue's in order, until nothing moves.
    fn release(&mut self, present_queue: Option<u64>) {
        let all = present_queue.is_some();
        if self.held.values().all(|h| h.is_empty()) {
            return;
        }
        loop {
            let mut moved = false;
            let queues: Vec<u64> = self.held.keys().copied().collect();
            for q in queues {
                loop {
                    if matches!(self.held.get(&q).and_then(|h| h.front()), Some(Held::Remap { .. })) {
                        let wait = present_queue.is_some_and(|pq| self.remap_blocks_present(q, pq));
                        if !self.remap_front(q, wait) {
                            break;
                        }
                        moved = true;
                        continue;
                    }
                    let done_gfx = self.be.completed_serial();
                    let done_comp = self.be.compute_completed_serial();
                    let (ready, met_clean) = match self.held.get(&q).and_then(|h| h.front()) {
                        None => break,
                        Some(Held::Part { gate, .. }) => {
                            let gate = gate.clone();
                            let mut met = true;
                            for w in &gate {
                                if !self.value_met(w, done_gfx, done_comp) {
                                    met = false;
                                    break;
                                }
                            }
                            if !met && all {
                                self.wait_stats.1 += 1;
                                if self.wait_stats.1 <= 8 {
                                    (self.log)(&format!("vkback live: a wait for a memory value was not met at a present: queue {q:#x} runs on ({gate:x?})"));
                                }
                            }
                            (met || all, met)
                        }
                        Some(Held::Wait { fence, value }) => {
                            let met = self.fence_values.get(fence).copied().unwrap_or(0) >= *value;
                            (all || met, met)
                        }
                        Some(Held::Signal { .. }) => (true, true),
                        // Handled above.
                        Some(Held::Remap { .. }) => (false, false),
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                        Some(Held::Part { list, src, cut, gate }) => {
                            if met_clean {
                                self.record_gate_cross_waits(q, &gate, done_gfx, done_comp);
                            }
                            if cut.is_whole() {
                                let mut local_labels: HashMap<u64, u64> = src.label_writes.iter().copied().collect();
                                let mut batch: Vec<(u64, Arc<ClosedList>)> = vec![(list, src)];
                                loop {
                                    let next_gate = match self.held.get(&q).and_then(|h| h.front()) {
                                        Some(Held::Part { cut: c, gate: g, .. }) if c.is_whole() => g.clone(),
                                        _ => break,
                                    };
                                    let mut met = true;
                                    for w in &next_gate {
                                        if w.address != 0 && local_labels.get(&w.address).is_some_and(|&v| w.holds_for(v)) {
                                            continue;
                                        }
                                        if !self.value_met(w, done_gfx, done_comp) {
                                            met = false;
                                            break;
                                        }
                                    }
                                    if !met && !all {
                                        break;
                                    }
                                    if !met && all {
                                        self.wait_stats.1 += 1;
                                        if self.wait_stats.1 <= 8 {
                                            (self.log)(&format!("vkback live: a wait for a memory value was not met at a present: queue {q:#x} runs on ({next_gate:x?})"));
                                        }
                                    }
                                    if met {
                                        self.record_gate_cross_waits(q, &next_gate, done_gfx, done_comp);
                                    }
                                    if let Some(Held::Part { list: l2, src: s2, .. }) = self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                                        for &(a, v) in &s2.label_writes {
                                            local_labels.insert(a, v);
                                        }
                                        batch.push((l2, s2));
                                    }
                                }
                                let prefer_compute = self.prefer_compute_queue(q);
                                let refs: Vec<(u64, &Arc<ClosedList>)> = batch.iter().map(|(l, s)| (*l, s)).collect();
                                if prefer_compute {
                                    self.be.begin_compute_recording();
                                }
                                self.run_whole_lists(&refs);
                                if prefer_compute {
                                    self.be.end_compute_recording();
                                }
                                let ran_ids: Vec<u64> = batch.iter().map(|&(l, _)| l).collect();
                                self.submit_recorded(
                                    q,
                                    &ran_ids,
                                    prefer_compute,
                                    local_labels.iter().map(|(&a, &v)| (a, v)),
                                );
                                let waits = self.census_list_waits(batch.iter().map(|(_, s)| s));
                                self.census_submit(q, &waits, local_labels.iter().map(|(&a, &v)| (a, v)));
                            } else {
                                let prefer_compute = self.prefer_compute_queue(q);
                                if prefer_compute {
                                    self.be.begin_compute_recording();
                                }
                                self.run_list(list, &src, cut.picks());
                                if prefer_compute {
                                    self.be.end_compute_recording();
                                }
                                self.stats.lists_run += 1;
                                let writes = label_writes_of(list, cut.picks().map(|(i, _)| &src[i]), &src.args_buf);
                                self.submit_recorded(q, &[list], prefer_compute, writes.iter().copied());
                                let waits: Vec<_> = gate.iter().map(Into::into).collect();
                                self.census_submit(q, &waits, writes.iter().copied());
                            }
                        }
                        Some(Held::Signal { fence, value }) => self.signal_now(q, fence, value),
                        Some(Held::Wait { fence, value }) => {
                            self.qsync.on_fence_wait(q, fence, value, met_clean);
                            self.census_wait(q, fence, value);
                        }
                        Some(Held::Remap { .. }) | None => {}
                    }
                }
            }
            if !moved {
                break;
            }
        }
        self.held.retain(|_, h| !h.is_empty());
    }

    fn resolve(&self, words: [u32; 3]) -> Resolved {
        self.table.resolve(words)
    }

    /// The object alive now, made known to the backend on first use.
    /// Makes the object alive at `seq` in the backend if it is not yet; whether there is one.
    /// (Called for every object a list call names: no clone unless it is new.)
    fn obj(&mut self, id: u64, seq: u64) -> Option<()> {
        if id == 0 {
            return None;
        }
        // Made in the backend and not gone since: the common case, one Fx lookup.
        if self.known.contains(&id) {
            return Some(());
        }
        let o = self.objects.get(id, seq)?;
        let made_at = o.created;
        if !self.created.contains(&(id, o.created)) {
            let o = o.clone();
            self.created.insert((id, o.created));
            if let Kind::Resource(r) = &o.kind
                && r.desc.is_some_and(|d| !d.is_buffer()) {
                    self.stats.textures_uploaded += 1;
                }
            self.be.create_object(&o);
        }
        if o_latest_alive(&self.objects, id, made_at) {
            self.known.insert(id);
        }
        Some(())
    }

    /// The target at `handle` from the record the call read (`records`, sent with it; the slot
    /// itself may hold another record by the time the list runs).
    fn target(&mut self, records: &[(u64, [u8; TargetRecord::SIZE])], handle: u64, depth: bool, seq: u64) -> TargetRef {
        let parsed = records.iter().find(|(h, _)| *h == handle).and_then(|(_, rec)| TargetRecord::parse(rec));
        if let Some(t) = self.trace.as_mut() {
            use std::io::Write;
            let r = parsed.as_ref().map(|r| r.resource);
            let _ = writeln!(t, "    target {handle:#x} -> {r:x?} {:?}", r.and_then(|r| self.be.image_info(r)));
        }
        match parsed {
            Some(r) => {
                self.obj(r.resource, seq);
                TargetRef { handle, resource: r.resource, desc: r.described.then_some(r.desc), depth }
            }
            None => {
                self.stats.targets_unresolved += 1;
                TargetRef { handle, resource: 0, desc: None, depth }
            }
        }
    }

    /// The unordered access view a UAV clear names: the slot's `words` as the call carried them,
    /// resolved through the view table now (as a dispatch's slot reads are), with the view's
    /// resources made known to the backend.
    // INVARIANT (#213): a clear resolves the words it carries, never the slot's current content.
    fn uav(&mut self, handle: u64, words: Option<[u32; 3]>, resource: u64, seq: u64) -> UavRef {
        let words = words.unwrap_or([0; 3]);
        let resolved = if handle == 0 || words == [0; 3] { Resolved::NotAView(0) } else { self.resolve(words) };
        self.obj(resource, seq);
        if let Resolved::View(v) = &resolved {
            for r in v.resource_pair() {
                self.obj(r, seq);
            }
        }
        UavRef { handle, words, resource, resolved }
    }

    /// Runs `cl`'s calls in the order of `picks` (index, with its slot reads): a whole list, or
    /// a part of a cut one (`Cut::picks`).
    fn run_list(&mut self, list: u64, cl: &ClosedList, picks: impl Iterator<Item = (usize, bool)>) {
        let t0 = crate::tick::Tick::now();
        self.run_list_inner(list, cl, picks);
        self.be.pf("live: run_list (total)", t0);
    }
}

/// The GPU clock as the D3D12 path keeps it: 100 MHz ticks since the clock was first read.
pub fn gpu_clock() -> u64 {
    static START: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let now = monotonic_ns();
    (now - *START.get_or_init(|| now)) / 10
}

/// The title's QueryPerformanceCounter: Wine counts CLOCK_MONOTONIC_RAW in 100 ns ticks.
pub fn system_clock() -> u64 {
    #[cfg(unix)]
    {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut t) };
        t.tv_sec as u64 * 10_000_000 + t.tv_nsec as u64 / 100
    }
    #[cfg(windows)]
    {
        use std::sync::OnceLock;
        use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
        static FREQ: OnceLock<i64> = OnceLock::new();
        let freq = *FREQ.get_or_init(|| {
            let mut f = 0i64;
            unsafe { QueryPerformanceFrequency(&mut f) };
            f.max(1)
        });
        let mut qpc = 0i64;
        unsafe { QueryPerformanceCounter(&mut qpc) };
        ((qpc as u128 * 10_000_000) / freq as u128) as u64
    }
}

fn monotonic_ns() -> u64 {
    crate::lat::now_ns()
}

/// The texture provider: description from the CREATE event, contents detiled from title memory now.
fn provide(meta: &Mutex<HashMap<u64, ResMeta>>, k: &TexKey) -> Option<(TextureInfo, Option<Vec<u8>>)> {
    let (desc, address) = match k {
        TexKey::Object(id) => {
            let m = *umem::lockwait::lock(meta).unwrap().get(id)?;
            (m.desc, m.address)
        }
        TexKey::Placed { address, desc } => {
            let mut b = [0u8; 56];
            for (i, w) in desc.iter().enumerate() {
                b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            (ResourceDesc::parse(&b)?, Some(*address))
        }
    };
    let info = match (k, address) {
        // Placed textures come and go by the thousand with a few descriptions: the layout is built
        // once per description (1.3 ms each in tex-r13) and moved to the new address.
        (TexKey::Placed { desc: words, .. }, Some(at)) if at != 0 => {
            static INFOS: Mutex<Option<HashMap<[u32; 14], TextureInfo>>> = Mutex::new(None);
            let mut m = umem::lockwait::lock(&INFOS).unwrap_or_else(|e| e.into_inner());
            let m = m.get_or_insert_with(HashMap::new);
            let mut info = match m.get(words) {
                Some(i) => i.clone(),
                None => {
                    let i = TextureInfo::build(*k, desc, address, None, 0)?;
                    if m.len() >= 4096 {
                        m.clear();
                    }
                    m.insert(*words, i.clone());
                    i
                }
            };
            info.key = *k;
            info.address = address;
            if let texture::Source::TitleMemory { tiled_bytes, .. } = info.source {
                info.source = texture::Source::TitleMemory { address: at, tiled_bytes };
            }
            info
        }
        _ => TextureInfo::build(*k, desc, address, None, 0)?,
    };
    let contents = match info.source {
        texture::Source::TitleMemory { address, tiled_bytes } if tiled_bytes < (1 << 30) => {
            // umem memory: the GPU fills it (never a CPU read of VRAM or write-combined GTT, and
            // from GTT the GPU's detile is also far cheaper than the CPU's).
            if UMEM.get().is_some_and(|m| !m.kinds_in(address as usize, tiled_bytes).is_empty()) {
                return Some((info, None));
            }
            let mut tiled = vec![0u8; tiled_bytes as usize];
            if !read_self(address, &mut tiled) {
                return Some((info, None));
            }
            // (No "unchanged" shortcut keyed by the object: ids come back for new objects, whose
            // first upload must not be skipped. The refresh compares hashes itself.)
            info.detile_counted(&tiled)
        }
        _ => None,
    };
    Some((info, contents))
}


/// The bottom-of-pipe value writes of a list's calls, last value per address (timestamps aside).
/// Whether the latest object of `id` is the one made at `created` and not gone.
fn o_latest_alive(objects: &ObjectTable, id: u64, created: u64) -> bool {
    objects.latest(id).is_some_and(|o| o.gone.is_none() && o.created == created)
}

fn label_writes_of<'a>(list: u64, calls: impl Iterator<Item = &'a Rec>, args_buf: &[u8]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = vec![];
    for c in calls {
        if !matches!(Entry::from_u16(c.entry), Some(Entry::Write32 | Entry::Write64)) {
            continue;
        }
        let Ok(rec) = decode::decode_call(c.entry, list, liststage::args_of(args_buf, c)) else { continue };
        let w = match rec.call {
            Call::Write32 { address, value, .. } => (address, u64::from(value)),
            Call::Write64 { address, value, b: 0, .. } => (address, value),
            _ => continue,
        };
        out.retain(|x| x.0 != w.0);
        out.push(w);
    }
    out
}

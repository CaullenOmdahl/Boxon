//! vkback live (diagnostics builds under Wine): the title's GPU calls go, live, to vkback, the
//! Vulkan renderer running in the unix library that holds umem (`BOXON_UMEM_SO`, built from
//! `greenfield/wine/vkback-unix`). vkback runs the title's GPU work alone and answers its fences.
//!
//! The recorder (`crate::record`) makes the events, in the capture's own format, from process
//! start; instead of a file they go into a buffer handed to the unix side in batches: at each
//! queue call (Execute, Signal, Wait, Present) and at 8 MiB. The unix side copies a batch and
//! returns; its renderer thread replays it on the umem device and shows the title's present source
//! in the title's own window ([`send_window`]).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The unix/bridge library's call codes and argument block: one definition for both sides.
pub(crate) use crate::unixgate::codes;
use codes::{
    Call, DONE_STAMP_GPU, DONE_STAMP_SYSTEM, OP_LIVE_DEMOTE_TAKE, OP_LIVE_DONE, OP_LIVE_EVENTS,
    OP_LIVE_GUARDS, OP_LIVE_OVERLAY, OP_LIVE_STATS, OP_LIVE_WINDOW, OP_UMEM_MIGRATE,
};
/// Event kind (`boxrec::event::WRITTEN`): title memory written, (address, length) u64 pairs.
const WRITTEN: u8 = 9;
/// Buffered events go to the unix side at each queue call and whenever this much has gathered.
/// 256 KiB, not the 8 MiB it was: a frame's first submissions come after 3-7 MB of list
/// recording, and with one batch at the Execute the renderer's list stage (vkback
/// live/liststage.rs) began its 4-6 ms on them only then, with the renderer and the GPU idle
/// and the title waiting for that submission's result (cpu-perf-1, 2026-11-28: "list stage,
/// recv -> renderer start" ~4 ms a present). In pieces, the stage works while the title records.
const FLUSH_AT: usize = 256 << 10;
/// Timestamps written at completion so far.
static STAMPS: AtomicU64 = AtomicU64::new(0);

struct Client {
    dispatch: crate::unixgate::Dispatcher,
    funcs: u64,
}

/// `BOXON_VKBACK_FENCE_LOG=1` (standalone): every queue signal, CPU signal and fence the GPU
/// reached is logged, to find a fence the title waits for that never moves. Owner: vkback
/// (greenfield/main). Reason: live stalls (fixed by b4c1b1a3). Removal: once the
/// failed-submit stall is fixed and no run stalls on a fence for two weeks.
pub(crate) fn fence_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var("BOXON_VKBACK_FENCE_LOG").is_some_and(|v| !matches!(v.trim(), "" | "0")))
}

/// Standalone: a thread that takes the fences the GPU has reached from the unix side and sets
/// them (and the events waiting for them). Started with the first batch.
fn start_watcher() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("vkback-fences".into()).spawn(|| {
            let Some(c) = client() else { return };
            let mut pairs = vec![0u64; 2 * 256];
            loop {
                let mut call = Call::default();
                call.a[0] = pairs.as_mut_ptr() as u64;
                call.a[1] = 256;
                call.a[2] = 50;
                // SAFETY: the dispatcher of ntdll with the library's table; `call` and `pairs` outlive it.
                let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_DONE, (&raw mut call).cast()) };
                if st == crate::unixgate::ENDING {
                    return;
                }
                if st != 0 || call.ret < 0 {
                    tracing::warn!(status = st, ret = call.ret, "vkback live: no fences from the unix side; the watcher stops");
                    return;
                }
                for i in 0..call.ret as usize {
                    let (fence, value) = (pairs[2 * i], pairs[2 * i + 1]);
                    // A timestamp the GPU has passed: written now, with the D3D12 path's clocks,
                    // as that path writes it when the list has run (before the fences behind it).
                    if fence == DONE_STAMP_GPU || fence == DONE_STAMP_SYSTEM {
                        let what = if fence == DONE_STAMP_GPU { crate::queue::Written::GpuTimestamp } else { crate::queue::Written::SystemTimestamp };
                        if value != 0 {
                            what.write(value as *mut u8, 8);
                            STAMPS.fetch_add(1, Relaxed);
                        }
                        continue;
                    }
                    if fence_log() {
                        let now = crate::fence::completed(fence as crate::object::This);
                        tracing::info!(fence = format_args!("{fence:#x}"), value, now, "fence log: the GPU reached");
                    }
                    // Upload blocks of reset lists that waited for this signal are free again.
                    crate::upload::reached(fence as usize, value);
                    crate::fence::reach(fence as crate::object::This, value);
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(%e, "vkback live: no fence watcher");
        }
    });
}

/// Standalone: the unix side's counters (draws, renderer µs, GPU-busy µs, dispatches), totals.
pub(crate) fn counters() -> Option<[u64; 4]> {
    let c = client()?;
    let mut call = Call::default();
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_STATS, (&raw mut call).cast()) };
    (st == 0).then(|| [call.o[3], call.o[4], call.o[5] & ((1 << 40) - 1), call.o[5] >> 40])
}

/// The title's top-level window (boxon-hle lifecycle, at its creation); 0 = none yet.
static TITLE_WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn title_window_made(hwnd: usize) {
    TITLE_WINDOW.store(hwnd, Relaxed);
}

/// Standalone: hands the title window's X window to the unix side, which presents into it, when
/// it is new or changed. winex11 keeps it in the window property `__wine_x11_whole_window`
/// (winex11 window.c `whole_window_prop`) and makes it again on some style changes, so it is read
/// again once a second (a wineserver call). Only winex11 sets it: under winewayland nothing can be
/// shown, which is logged once.
fn send_window() {
    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, GetPropW};
    static SENT: AtomicU64 = AtomicU64::new(0);
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let hwnd = TITLE_WINDOW.load(Relaxed);
    if hwnd == 0 {
        if !WARNED.swap(true, Relaxed) {
            tracing::warn!("vkback live: the title presents before it made a window; nothing is shown until it has one");
        }
        return;
    }
    let in_process = crate::unixgate::use_in_process();
    let xid = if in_process {
        hwnd as u64
    } else {
        let name: Vec<u16> = "__wine_x11_whole_window\0".encode_utf16().collect();
        // SAFETY: a property read of the title's window; the name is NUL-terminated.
        let xid = unsafe { GetPropW(hwnd as HWND, name.as_ptr()) } as u64;
        if xid == 0 {
            if !WARNED.swap(true, Relaxed) {
                tracing::warn!(
                    hwnd = format_args!("{hwnd:#x}"),
                    "vkback live: the title's window has no X11 window (__wine_x11_whole_window unset; the winewayland driver?): vkback presents through winex11 only, so nothing is shown"
                );
            }
            return;
        }
        xid
    };
    if SENT.swap(xid, Relaxed) == xid {
        return;
    }
    let Some(c) = client() else { return };
    let mut rect = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    // SAFETY: as above; `rect` is ours.
    unsafe { GetClientRect(hwnd as HWND, &mut rect) };
    let mut call = Call { a: [xid, hwnd as u64, (rect.right - rect.left) as u64, (rect.bottom - rect.top) as u64, 0, 0], ..Default::default() };
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_WINDOW, (&raw mut call).cast()) };
    tracing::info!(hwnd = format_args!("{hwnd:#x}"), xid = format_args!("{xid:#x}"), status = st, "vkback live: the title's window handed to the unix side");
}

/// The packing of the frame note's words, shared with vkback's `frec` (the reader).
mod note {
    include!("../../../greenfield/wine/frame_note.rs");
}

/// The frame flight recorder's note of title present `frame` (vkback frec.rs, `OP_LIVE_FRAME`), on the
/// title's thread at its Present: one unix call that only stores five words (~1 us). Only once the live
/// path has loaded the library, as [`hotkey`].
pub(crate) fn frame_note(frame: u64) {
    // The title thread's CPU time is not taken here: GetThreadTimes under Wine moves in 10 ms ticks
    // (0 or multiples of 10 ms); greenfield/tools/frec/schedsamp.py samples every thread's
    // schedstat from outside instead (2026-11-29).
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let Some(Some(c)) = CLIENT.get() else { return };
    let now = std::time::Instant::now();
    let wall = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now).map_or(0, |t| now.duration_since(t).as_micros() as u64);
    let io = [0, 1].map(|i| crate::FRAME_IO[i].swap(0, Relaxed));
    // Shader translations that missed the PE side's cache since the last note: fresh shader work, which
    // exempts the frame from the 30 fps goal (user rule, 2026-11-29) and, with a warmed cache, is a
    // precompilation gap.
    static MISSES: AtomicU64 = AtomicU64::new(0);
    let misses = crate::shader_cache::counts().1;
    let fresh = misses.saturating_sub(MISSES.swap(misses, Relaxed));
    // What the title's mapping calls and DirectStorage entry points cost since the last note (#231), one
    // counter in the high half of each of the five words (frame_note.rs).
    let [map_us, map_lock_us, map_wr_us, remap_us] = std::array::from_fn(|i| crate::FRAME_MAP[i].swap(0, Relaxed));
    let ds_us = crate::FRAME_DS.swap(0, Relaxed);
    let pack = note::note_pack;
    let mut call = Call {
        a: [
            frame,
            pack(wall, map_us),
            pack(crate::FRAME_SYNC_US.swap(0, Relaxed), map_lock_us),
            pack(io[0], map_wr_us),
            pack(io[1] >> 10, remap_us),
            pack(fresh, ds_us),
        ],
        ..Default::default()
    };
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, codes::OP_LIVE_FRAME, (&raw mut call).cast()) };
    if st == 0 {
        sync_overlay_outputs(&call);
    }
    sync_scale_hook_capability(c);
}

/// Reports whether a live render-scale hook is installed to `vkback` (`OP_LIVE_OVERLAY`, cmd 3)
/// once on startup and whenever the capability transitions (`#211` Axis A capability gate).
fn sync_scale_hook_capability(c: &Client) {
    static SENT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let has = boxon_core::live_config::has_scale_hook();
    let tag = if has { 2 } else { 1 };
    if SENT.load(Relaxed) == tag {
        return;
    }
    let mut call = Call { a: [3, u64::from(has), 0, 0, 0, 0], ..Default::default() };
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_OVERLAY, (&raw mut call).cast()) };
    if st == 0 {
        SENT.store(tag, Relaxed);
    }
}

/// Standalone: at each present, once a second, the frame line in the host's format.
pub(crate) fn frame_presented() {
    struct Line {
        since: std::time::Instant,
        frames: u64,
        last: [u64; 4],
    }
    static LINE: Mutex<Option<Line>> = Mutex::new(None);
    let mut l = LINE.lock().unwrap_or_else(|e| e.into_inner());
    let line = l.get_or_insert_with(|| {
        send_window();
        Line { since: std::time::Instant::now(), frames: 0, last: counters().unwrap_or_default() }
    });
    line.frames += 1;
    let elapsed = line.since.elapsed();
    if elapsed < std::time::Duration::from_secs(1) {
        return;
    }
    send_window();
    let now = counters().unwrap_or_default();
    let frames = line.frames as f64;
    let d = |i: usize| now[i].saturating_sub(line.last[i]) as f64 / frames;
    let fps = frames / elapsed.as_secs_f64();
    let ms = elapsed.as_secs_f64() * 1000.0 / frames;
    tracing::info!(
        target: "boxon_gpu::host",
        "{fps:.1} fps, {ms:.1} ms/frame ({:.1} preparing: vkback recording and submitting; {:.1} on the GPU), {:.0} draws/frame, {:.0} dispatches/frame (vkback standalone)",
        d(1) / 1000.0,
        d(2) / 1000.0,
        d(0),
        d(3)
    );
    // What the heaps' sync sent (`descriptor::sent`), and its pages and slots: the host frame
    // line that says it does not run standalone.
    crate::descriptor::sync_line(frames);
    let mut call = Call::default();
    if let Some(c) = client() {
        // SAFETY: as in `send`; a1 = 0 asks for the counters.
        unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_DONE, (&raw mut call).cast()) };
    }
    let lw: Vec<u64> = LIVE_WAITS.iter().map(|a| a.swap(0, Relaxed)).collect();
    tracing::info!(
        "vkback standalone event stream since the last line: buffer waits {} ({:.1} ms), sending waits {} ({:.1} ms), cover prunings {} ({:.1} ms), write faults opened {}, blocks guarded again {}",
        lw[0], lw[1] as f64 / 1e6, lw[2], lw[3] as f64 / 1e6, lw[4], lw[5] as f64 / 1e6, lw[6], lw[7]
    );
    let po: Vec<u64> = PAGE_OPS.iter().map(|a| a.swap(0, Relaxed)).collect();
    tracing::info!(
        "vkback standalone page remaps since the last line: page ops {} (skipped, page already there: {}), CopyPageMappings calls {} pages {} (one page at many addresses: {})",
        po[0], po[1], po[2], po[3], po[4]
    );
    let w = |i: usize| crate::fence::WAITS[i].load(Relaxed);
    tracing::info!(
        "vkback standalone fences: queue signals {} reached {} (pending {}), submits pending {}, done serial {}; blocking waits {} ({} ms total), event waits {}; timestamps written at completion {}; repeated slot reads left out {}",
        call.o[0], call.o[1], call.o[4], call.o[2], call.o[3], w(0), w(1) / 1000, w(2), STAMPS.load(Relaxed), crate::record::DEDUPED_READS.load(Relaxed)
    );
    *line = Line { since: std::time::Instant::now(), frames: 0, last: now };
}

static CLIENT: OnceLock<Option<Client>> = OnceLock::new();

fn client() -> Option<&'static Client> {
    CLIENT
        .get_or_init(|| {
            crate::unixgate::open_vkback().map(|(dispatch, funcs)| Client { dispatch, funcs })
        })
        .as_ref()
}

static BUF: Mutex<Vec<u8>> = Mutex::new(Vec::new());
/// Taken batches (with their queue-call flag) and the emptied buffers kept for their room.
type TakenBatches = (std::collections::VecDeque<(Vec<u8>, bool)>, Vec<Vec<u8>>);

/// Batches taken from [`BUF`] (in sequence order: taken under its lock), not with the unix side
/// yet, and emptied buffers kept for their room.
static TAKEN: Mutex<TakenBatches> =
    Mutex::new((std::collections::VecDeque::new(), Vec::new()));
/// Held while taken batches go to the unix side, one after another in order.
static SENDING: Mutex<()> = Mutex::new(());
static SENT: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Since the last stats line, all threads: waits for [`BUF`] (count, ns), for [`SENDING`] (count, ns),
/// prunings of the live guards' cover map (count, ns; `watch::live`), write faults that opened a
/// guarded block (`watch` handler), blocks guarded again after a write (`live_take_written`).
/// Logged with the fences line.
pub(crate) static LIVE_WAITS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Since the last stats line: the title's page remaps (`crate::count_page_ops`).
pub(crate) static PAGE_OPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `m.lock()`, the wait (if it had to wait) counted in [`LIVE_WAITS`] at `at`, `at + 1`.
fn lock_counted<T>(m: &'static Mutex<T>, at: usize) -> std::sync::MutexGuard<'static, T> {
    if let Ok(g) = m.try_lock() {
        return g;
    }
    let began = std::time::Instant::now();
    let g = m.lock().unwrap_or_else(|e| e.into_inner());
    LIVE_WAITS[at].fetch_add(1, Relaxed);
    LIVE_WAITS[at + 1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    g
}

/// Appends events (numbered from `sequence`, under the buffer's lock so the order is the
/// sequence's); queue calls flush.
pub(crate) fn write(events: &[(u8, &[u8])], sequence: &AtomicU64) {
    write_then(events, sequence, None);
}

/// Appends a pre-packed batch of `count` non-queue list events `[kind: u8, len: u32 LE, payload]`
/// under a single [`BUF`] lock acquisition and a single `sequence` fetch-add.
pub(crate) fn write_packed(packed: &[u8], count: usize, sequence: &AtomicU64) {
    if count == 0 {
        return;
    }
    let mut b = lock_counted(&BUF, 0);
    let first = sequence.fetch_add(count as u64, Relaxed);
    b.reserve(packed.len() + count * 8);
    let mut pos = 0usize;
    for seq in (first..).take(count) {
        let kind = packed[pos];
        let len = u32::from_le_bytes(packed[pos + 1..pos + 5].try_into().unwrap()) as usize;
        let payload = &packed[pos + 5..pos + 5 + len];
        pos += 5 + len;
        b.push(kind);
        b.extend_from_slice(&seq.to_le_bytes());
        b.extend_from_slice(&(len as u32).to_le_bytes());
        b.extend_from_slice(payload);
    }
    debug_assert_eq!(pos, packed.len());
    if b.len() >= FLUSH_AT {
        hand_over(b, false);
    }
}

/// [`write`], with `then` called with the last event's sequence number under the buffer's lock,
/// before the batch can reach the unix side (the remap registration, `crate::maporder`).
pub(crate) fn write_then(events: &[(u8, &[u8])], sequence: &AtomicU64, then: Option<&mut dyn FnMut(u64)>) {
    let mut b = lock_counted(&BUF, 0);
    if !events.is_empty() {
        let extra: usize = events.iter().map(|(_, p)| 13 + p.len()).sum();
        b.reserve(extra);
    }
    let mut queue_call = false;
    let mut last = 0;
    let first_seq = if events.is_empty() {
        0
    } else {
        sequence.fetch_add(events.len() as u64, Relaxed)
    };
    for (&(kind, payload), seq) in events.iter().zip(first_seq..) {
        last = seq;
        b.push(kind);
        b.extend_from_slice(&seq.to_le_bytes());
        b.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        b.extend_from_slice(payload);
        if kind == crate::record::CALL && payload.len() >= 2 {
            let entry = u16::from_le_bytes([payload[0], payload[1]]);
            // Execute, Signal, Wait, Present; and CopyPageMappingsRanges (105), a queue operation the
            // renderer releases in queue order (maporder): it goes to the unix side at once.
            queue_call |= (100..=103).contains(&entry) || entry == crate::record::Entry::CopyPageMappingsRanges as u16;
        }
    }
    if let Some(then) = then {
        then(last);
    }
    if queue_call || b.len() >= FLUSH_AT {
        hand_over(b, queue_call);
    }
}

/// Sends what `b` (the locked [`BUF`]) holds. Split: the batch is queued in [`TAKEN`] under
/// [`BUF`] (so in sequence order), [`BUF`] is let go at once, and the batches queued so far go out
/// in order under [`SENDING`] while the other threads append. The call returns only once its batch
/// (and every one before it) is with the unix side, as before: a queue call's batch is there when
/// the title's call returns. (The whole hand-over under [`BUF`] made the title's five list-recording
/// threads wait 4-10 ms a frame each, twait t2; the A/B switch `BOXON_LIVE_SEND_SPLIT` was removed in
/// the merge, rule 28: [`BUF`] waits 52-55 -> 8 s per 45 s of stream-in, title-waits.md.)
fn hand_over(mut b: std::sync::MutexGuard<'_, Vec<u8>>, queue: bool) {
    if b.is_empty() {
        return;
    }
    {
        let mut t = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        let spare = t.1.pop().unwrap_or_default();
        let batch = std::mem::replace(&mut *b, spare);
        t.0.push_back((batch, queue));
    }
    drop(b);
    let sending = lock_counted(&SENDING, 2);
    loop {
        let next = TAKEN.lock().unwrap_or_else(|e| e.into_inner()).0.pop_front();
        let Some((mut batch, queue)) = next else { break };
        send(&mut batch, queue);
        let mut t = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        if t.1.len() < 4 {
            t.1.push(batch);
        }
    }
    drop(sending);
    drain_pending_demotions();
}

/// High bit of a `(start, len)` demotion request's `len`: the range is a VRAM compaction
/// (`vkback::demote::DEMOTE_VRAM_COMPACT_FLAG`), not a demotion to GTT.
const DEMOTE_VRAM_COMPACT_FLAG: u64 = 1u64 << 63;

/// Requests one planner scan hands over at most (vkback `demote::MAX_BATCH_RANGES`).
///
/// INVARIANT (#232): one drain takes a whole planner scan (32 ranges; a scan starts only once the
/// queue is empty). The scan is one batch (one DMA submit, one fence wait, #235), so splitting it
/// would only add waits.
const DEMOTE_CAP: usize = 32;

/// Starts the demotion of the clean placed-texture VRAM ranges and the chunk compactions the planner
/// queued (`#194`), off the title's send path (`#235`): takes the queued scan here (one cheap call)
/// and hands it to a `boxon-demote` thread that runs [`run_demotion`]. Never blocks the caller:
/// the 27-74 ms the first copy waits for the GPU frame in flight (and the per-range costs the batch
/// path no longer pays) used to stall the title's own send call 99-155 ms per scan.
///
/// One scan runs at a time (`DEMOTING`); a scan taken while another still runs waits in the
/// planner's queue.
fn drain_pending_demotions() {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DEMOTING: AtomicBool = AtomicBool::new(false);
    /// Clears `DEMOTING` when the demotion thread ends, however it ends.
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            DEMOTING.store(false, Ordering::Release);
        }
    }
    if DEMOTING.load(Ordering::Acquire) {
        return;
    }
    let Some(c) = client() else { return };
    let mut demote_pairs = [0u64; 2 * DEMOTE_CAP];
    let mut dcall = Call::default();
    dcall.a[0] = demote_pairs.as_mut_ptr() as u64;
    dcall.a[1] = DEMOTE_CAP as u64;
    // SAFETY: `c.dispatch`/`c.funcs` are the unix-call entry points this client was made with; the argument block outlives the call.
    let dst = unsafe {
        crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_DEMOTE_TAKE, (&raw mut dcall).cast())
    };
    if dst != 0 || dcall.ret <= 0 {
        return;
    }
    let count = (dcall.ret as usize).min(DEMOTE_CAP);
    let (demote, compact) = split_demotion_scan(&demote_pairs[..2 * count]);
    if DEMOTING.swap(true, Ordering::AcqRel) {
        // Another thread took the slot between the check and now: the pairs taken are dropped (the
        // planner re-scans), as a scan taken with no unix side would be.
        return;
    }
    let spawned = std::thread::Builder::new().name("boxon-demote".into()).spawn(move || {
        let _done = Done;
        run_demotion(c, &demote, &compact);
    });
    if let Err(e) = spawned {
        // (The closure, and with it `_done`, went with the failed spawn: clear the flag here.)
        DEMOTING.store(false, Ordering::Release);
        tracing::warn!(error = %e, "vkback live: demotion thread did not start; the scan is dropped");
    }
}

/// Splits a taken scan's flat `(start, len | flags)` pairs into the demotions and the compactions,
/// each as flat `(start, len)` pairs with the flag cleared, in queue order (`#235`).
fn split_demotion_scan(pairs: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let (mut demote, mut compact) = (Vec::new(), Vec::new());
    for p in pairs.as_chunks::<2>().0.iter() {
        let dst = if p[1] & DEMOTE_VRAM_COMPACT_FLAG != 0 { &mut compact } else { &mut demote };
        dst.push(p[0]);
        dst.push(p[1] & !DEMOTE_VRAM_COMPACT_FLAG);
    }
    (demote, compact)
}

/// One `OP_UMEM_MIGRATE` call: `(dispatch status, ret)`. `mode`: `2`/`3` pause begin/end, `4`/`5`
/// batch submit/complete (`a0`/`a1` the flat pairs and their count; `class` `0` demote, `1` compact).
fn migrate_call(c: &Client, mode: u64, a0: u64, a1: u64, class: u64) -> (i32, i64) {
    let mut call = Call::default();
    call.a[0] = a0;
    call.a[1] = a1;
    call.a[2] = mode;
    call.a[3] = class;
    // SAFETY: as in `drain_pending_demotions`: the dispatch entry points belong to this client; the
    // argument block outlives the call and a pair array in `a0` outlives it too.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_UMEM_MIGRATE, (&raw mut call).cast()) };
    (st, call.ret)
}

/// Submits one class's flat `(start, len)` pairs as one batch (`OP_UMEM_MIGRATE` mode 4) and
/// completes it (mode 5): one DMA submit and one fence wait for every range of the class. `between`
/// runs after the submit and before the wait. Whether the batch was submitted.
fn run_batch(c: &Client, class: u64, pairs: &[u64], between: impl FnOnce()) -> bool {
    if pairs.is_empty() {
        between();
        return false;
    }
    let (st, bytes) = migrate_call(c, 4, pairs.as_ptr() as u64, (pairs.len() / 2) as u64, class);
    if st != 0 || bytes < 0 {
        tracing::warn!(class, status = st, ret = bytes, "vkback live: migration batch was not submitted");
        between();
        return false;
    }
    between();
    let (st, moved) = migrate_call(c, 5, 0, 0, class);
    if st != 0 || moved < 0 {
        tracing::warn!(class, status = st, ret = moved, "vkback live: migration batch did not complete");
    }
    true
}

/// Runs one planner scan on the `boxon-demote` thread (`#194`, `#235`): the demotions, then the
/// compactions, each class as its own phase.
///
/// Order in a phase, and who waits for what:
/// 1. `OP_UMEM_MIGRATE` mode 2 parks `vkback-live` (`migpause`) before suspending watch guards.
/// 2. `migrate_begin` (`#231`) suspends the class's ranges' watch guards via `MigrationFreeze`
///    (dedicated `MIGRATING` + `Guards::migrating`, *without* acquiring `MAPPING.write()` so
///    unrelated `XMemMapPhysicalPages` and `vkback-remaps` calls never stall on `migwait`), then
///    the batch is **submitted**: planned, claimed, CPU views frozen, one DMA command buffer. A
///    compaction is also rebound there, its sparse binds gated on the GPU behind the copy and the
///    CPU views' move (`umem::Memory::migrate_submit`).
/// 3. The renderer is resumed (`migend`). The copy waits on the GPU for the frame in flight
///    (27-74 ms), which no one on the title's send path, mapping path, or renderer waits for.
///    INVARIANT (#235): demotion sources (placed-texture sources, dead target backings) take no GPU
///    writes, so nothing is lost between the copy and the rebind; compactions' live buffers are safe
///    because every submission after the pause runs behind their gated rebinds.
/// 4. The batch is **completed** on this thread: one fence wait, then rebind (demotions) or the CPU
///    views' move and the gate (compactions), and retire per range (retire only after the rebinds are
///    queued, `O5`/`O7`). Title threads that touch a migrating range wait on `MIGRATING` / umem's
///    per-range `Claim`; unrelated ranges run concurrently.
/// 5. Compactions start only after the demotions completed (their claims could otherwise collide).
fn run_demotion(c: &Client, demote: &[u64], compact: &[u64]) {
    run_phase(c, 0, demote);
    run_phase(c, 1, compact);
}

/// One class of a scan (`run_demotion`): pause, freeze and submit, resume, complete, unfreeze.
fn run_phase(c: &Client, class: u64, pairs: &[u64]) {
    /// Ends the renderer pause once, early or on drop.
    struct UnixPause<'a> {
        c: &'a Client,
        held: bool,
    }
    impl UnixPause<'_> {
        fn end(&mut self) {
            if std::mem::take(&mut self.held) {
                migrate_call(self.c, 3, 1, 0, 0);
            }
        }
    }
    impl Drop for UnixPause<'_> {
        fn drop(&mut self) {
            self.end();
        }
    }
    if pairs.is_empty() {
        return;
    }
    let (pst, held) = migrate_call(c, 2, 0, 0, 0);
    let mut pause = UnixPause { c, held: pst == 0 && held > 0 };

    let ranges: Vec<(usize, usize)> = pairs.as_chunks::<2>().0.iter().map(|p| (p[0] as usize, p[1] as usize)).collect();
    let _freeze = crate::watch::migrate_begin(&ranges);
    run_batch(c, class, pairs, || pause.end());
}

/// Texture writes for vkback (`crate::watch` live guards): takes the ranges vkback wants guarded,
/// then puts what was written since the last batch in front of this one, so its textures are
/// filled again before the batch's lists run.
fn written_first(c: &Client, b: &mut Vec<u8>, take_written: bool) {
    const CAP: usize = 1024;
    let mut pairs = vec![0u64; 2 * CAP];
    loop {
        let mut call = Call::default();
        call.a[0] = pairs.as_mut_ptr() as u64;
        call.a[1] = CAP as u64;
        // SAFETY: as in `send`; `pairs` holds `CAP` pairs.
        let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_GUARDS, (&raw mut call).cast()) };
        if st != 0 || call.ret <= 0 {
            break;
        }
        let n = call.ret as usize;
        let ranges: Vec<(u64, u64)> = (0..n).map(|i| (pairs[2 * i], pairs[2 * i + 1])).collect();
        crate::watch::live_guard(&ranges);
        if n < CAP {
            break;
        }
    }
    if !take_written {
        return;
    }
    let written = crate::watch::live_take_written();
    if written.is_empty() || b.len() < 13 {
        return;
    }
    // The sequence number of the batch's first event (the event does not name objects).
    let seq: [u8; 8] = b[1..9].try_into().unwrap();
    let mut head = Vec::with_capacity(13 + written.len() * 16);
    head.push(WRITTEN);
    head.extend_from_slice(&seq);
    head.extend_from_slice(&((written.len() * 16) as u32).to_le_bytes());
    for (s, e) in written {
        head.extend_from_slice(&(s as u64).to_le_bytes());
        head.extend_from_slice(&((e - s) as u64).to_le_bytes());
    }
    b.splice(0..0, head);
}

/// Page mappings in queue order (`crate::maporder`): registers remap `seq` with its destination
/// ranges (`what`: codes `REMAP_*`). Whether the unix side took it as deferred (false: map now).
pub(crate) fn remap(seq: u64, ranges: &[(u64, u64)], what: u64) -> bool {
    let Some(c) = client() else { return false };
    let flat: Vec<u64> = ranges.iter().flat_map(|&(a, n)| [a, n]).collect();
    let mut call = Call { a: [seq, flat.as_ptr() as u64, ranges.len() as u64, what, 0, 0], ..Default::default() };
    // SAFETY: as in `send`; `flat` outlives the call.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, codes::OP_LIVE_REMAP, (&raw mut call).cast()) };
    st == 0 && call.ret == 0 && what == codes::REMAP_DEFERRED
}

/// The remapper's wait (`OP_LIVE_REMAPS`): reports every number up to `done` mapped, then fills
/// `out` with released numbers (waiting up to `wait_ms`). None: no unix side, or it is ending.
pub(crate) fn remaps_released(out: &mut [u64], wait_ms: u64, done: u64) -> Option<usize> {
    let c = client()?;
    let mut call = Call { a: [out.as_mut_ptr() as u64, out.len() as u64, wait_ms, done, 0, 0], ..Default::default() };
    // SAFETY: as in `send`; `out` holds `a1` numbers.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, codes::OP_LIVE_REMAPS, (&raw mut call).cast()) };
    (st == 0 && call.ret >= 0).then_some(call.ret as usize)
}

fn sync_overlay_outputs(call: &Call) {
    boxon_core::live_config::set_overlay_open((call.o[0] & 1) != 0);
    if (call.o[0] & 2) != 0 {
        boxon_core::live_config::trigger_quit_hook();
    }
    if call.o[1] != 0 {
        boxon_core::live_config::set_live_render_scale(f32::from_bits(call.o[1] as u32));
    }
    if call.o[2] == u64::from(u32::MAX) {
        boxon_core::live_config::set_live_frame_interval_ns(None);
    } else {
        boxon_core::live_config::set_live_fps_limit(call.o[2] as u32);
    }
    if call.o[3] != 0 {
        boxon_core::live_config::set_upscaler_kind(call.o[3] as u32);
    }
}

/// A hotkey went down (`OP_LIVE_HOTKEY`): the unix side only counts it, so any thread may call this.
/// Only once the live path has loaded the library (the first event batch): this never loads it, so a run
/// whose `BOXON_UMEM_SO` is umem-unix (no live calls in its table) never calls past its table.
pub(crate) fn hotkey(vk: u8) {
    let Some(Some(c)) = CLIENT.get() else { return };
    let mut call = Call { a: [u64::from(vk), 0, 0, 0, 0, 0], ..Default::default() };
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, codes::OP_LIVE_HOTKEY, (&raw mut call).cast()) };
    if st == 0 {
        sync_overlay_outputs(&call);
    }
    tracing::info!(vk = format_args!("{vk:#x}"), status = st, "vkback live: hotkey sent");
}

/// The title's `XDisplayTryEnableHdrMode` as vkback answers it (`OP_LIVE_HDR`, #217): the
/// `XDisplayHdrModeResult` and the three `XDisplayHdrModeInfo` luminances (nits). Loads the unix library
/// if needed (the title may ask before its first GPU work); `None` when it is not there or predates the
/// call (`OP_HELLO` o2).
pub(crate) fn hdr_mode() -> Option<(u32, [f32; 3])> {
    let c = client()?;
    let mut hello = Call::default();
    // SAFETY: as in `send`.
    let st = unsafe {
        crate::unixgate::dispatch(
            c.dispatch,
            c.funcs,
            codes::OP_HELLO,
            (&raw mut hello).cast(),
        )
    };
    if st != 0 || hello.o[2] <= u64::from(codes::OP_LIVE_HDR) {
        tracing::warn!(
            status = st,
            entries = hello.o[2],
            "vkback live: the unix library has no HDR call (rebuild libvkback_unix.so): HDR stays off"
        );
        return None;
    }
    let mut call = Call::default();
    // SAFETY: as in `send`; OP_LIVE_HDR takes no inputs.
    let st = unsafe {
        crate::unixgate::dispatch(
            c.dispatch,
            c.funcs,
            codes::OP_LIVE_HDR,
            (&raw mut call).cast(),
        )
    };
    (st == 0 && call.ret == 0).then(|| {
        (
            call.o[0] as u32,
            [1, 2, 3].map(|i| f32::from_bits(call.o[i] as u32)),
        )
    })
}

/// Sends an overlay navigation/toggle action (`OP_LIVE_OVERLAY`, cmd 1) and syncs live config back.
pub(crate) fn overlay_nav(action: u64) -> bool {
    let Some(Some(c)) = CLIENT.get() else { return false };
    let mut call = Call { a: [1, action, 0, 0, 0, 0], ..Default::default() };
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_OVERLAY, (&raw mut call).cast()) };
    if st == 0 {
        sync_overlay_outputs(&call);
        (call.o[0] & 1) != 0
    } else {
        false
    }
}

/// Sends the title's storage directory hint (`OP_LIVE_OVERLAY`, cmd 2) so `vkback` can locate external config targets.
/// Returns `true` once the unix library was loaded and received the hint.
pub(crate) fn overlay_storage(path: &str) -> bool {
    let Some(Some(c)) = CLIENT.get() else { return false };
    let mut call = Call { a: [2, path.as_ptr() as u64, path.len() as u64, 0, 0, 0], ..Default::default() };
    // SAFETY: `path` outlives the synchronous unix call.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_OVERLAY, (&raw mut call).cast()) };
    if st == 0 {
        sync_overlay_outputs(&call);
        true
    } else {
        false
    }
}

/// Polls overlay open state and Tier 2 values (`OP_LIVE_OVERLAY`, cmd 0).
pub(crate) fn overlay_sync() {
    let Some(Some(c)) = CLIENT.get() else { return };
    let mut call = Call::default();
    // SAFETY: as in `send`.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_OVERLAY, (&raw mut call).cast()) };
    if st == 0 {
        sync_overlay_outputs(&call);
    }
}

/// Whether the unix side is there (vkback live runs the title's GPU work).
pub(crate) fn live() -> bool {
    client().is_some()
}

/// Hands what is buffered to the unix side.
pub(crate) fn flush() {
    hand_over(lock_counted(&BUF, 0), true);
}

fn send(b: &mut Vec<u8>, queue: bool) {
    if b.is_empty() {
        return;
    }
    let Some(c) = client() else {
        b.clear();
        return;
    };
    start_watcher();
    // Written blocks are guarded again (and the writes told) only with batches that end in a queue call,
    // as the D3D12 path asks per submission which pages were written (`writes`); writes still reach vkback
    // before the queue call that may read them (the notes go in front of that call's batch), and new ranges
    // vkback names are still guarded at every batch (`written_first`). Guarding again at every 256 KiB batch
    // made a block the title keeps writing fault several times a frame. The A/B switch
    // `BOXON_LIVE_REGUARD_AT_SUBMIT` was removed in the merge (rule 28; faults opening a block 227k -> 197k
    // per 45 s of stream-in, kept under rule 26, title-waits.md).
    written_first(c, b, queue);
    let mut call = Call::default();
    call.a[0] = b.as_ptr() as u64;
    call.a[1] = b.len() as u64;
    // SAFETY: the dispatcher of ntdll with the library's table; `call` and the buffer outlive it.
    let st = unsafe { crate::unixgate::dispatch(c.dispatch, c.funcs, OP_LIVE_EVENTS, (&raw mut call).cast()) };
    if st != 0 || call.ret != 0 {
        if REFUSED.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(status = st, ret = call.ret, "vkback live: the renderer refused events (stopped?)");
        }
    } else {
        SENT.fetch_add(b.len() as u64, Relaxed);
    }
    b.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `#235`: a taken scan splits into demotions and compactions in queue order, flag cleared, so each
    /// class is one batch (one DMA submit, one wait) instead of one call per range.
    #[test]
    fn split_demotion_scan_separates_the_classes_in_queue_order_and_clears_the_flag_235() {
        let scan = [
            0x1000_0000u64,
            0x10_0000,
            0x2000_0000,
            0x4_0000 | DEMOTE_VRAM_COMPACT_FLAG,
            0x3000_0000,
            0x8_0000,
            0x4000_0000,
            0x4_0000 | DEMOTE_VRAM_COMPACT_FLAG,
        ];
        let (demote, compact) = split_demotion_scan(&scan);
        assert_eq!(demote, vec![0x1000_0000, 0x10_0000, 0x3000_0000, 0x8_0000]);
        assert_eq!(compact, vec![0x2000_0000, 0x4_0000, 0x4000_0000, 0x4_0000]);
        assert_eq!(split_demotion_scan(&[]), (Vec::new(), Vec::new()));
    }

    #[test]
    fn a_scan_fits_the_demotion_cap_the_planner_queues_235() {
        // vkback `demote::MAX_BATCH_RANGES`: one drain takes a whole scan (`#232`).
        assert_eq!(DEMOTE_CAP, 32);
    }
}

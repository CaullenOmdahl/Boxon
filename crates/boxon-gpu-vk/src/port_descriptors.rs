//! Renderer port #2: the title's writes of descriptor records into its
//! shader-visible heap say which slots they wrote, and the per-frame look at
//! every changed heap page goes (on by default; `BOXON_PORT_DESCRIPTORS=0`
//! to disable; read in [`on`]).
//!
//! What the title does (<target exe>; `boxon-loader`'s
//! `descriptor_sites` has the code): its placed shader-visible view heap is
//! the memory of its frame allocator, which hands out the
//! draws' and dispatches' descriptor tables and much else (constants, list
//! nodes). The tables are filled one 32-byte record at a time by patched
//! descriptor stores; views made by our calls
//! (`Create*View`, `CopyDescriptors*`) are mirrored where they are made
//! (`descriptor::mirror`). What the layer did before: the write watch's
//! changed 64 KiB pages of the heap, every slot on them read and compared
//! with the one last seen (~290 pages, ~600,000 slots, 15-16 ms a frame of
//! the heap-sync thread, 5-7 of it asking the watch, run port1-3).
//!
//! What is done here: the six stores are patched (`descriptor_sites`) to set
//! a byte per slot and per 128 slots in maps of ours ([`MARKS`]), and our own
//! mirroring marks too; `descriptor::sync_heaps` takes the marked slots
//! ([`take`]) in place of the changed pages, and compares and makes only
//! those, as before.
//!
//! Correctness first, the fallback: once a frame a few of the pages the
//! write watch says were written ([`check_budget`], every
//! [`check_every`] frames asked) are looked at whole, as before; a slot found
//! with a new view record that no mark told of is made (so it is right from
//! then on) and counted, with the place in the title's code that last
//! faulted on its 64 KiB block when the guards saw one ([`faulted`]): a writer
//! the patches miss shows in the log. Records that are not views (the
//! allocator's other data) are made as before and counted apart.
//!
//! Assumption: a slot whose view record the title overwrote with other data
//! (not a view) and no mark told of keeps showing its old view on the host
//! until the fallback looks at its page; nothing reads such a slot as a
//! descriptor (the title wrote no descriptor there).

use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};

/// Whether renderer port #2 is on (default on; `BOXON_PORT_DESCRIPTORS=0` to disable).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #2.
    *ON.get_or_init(|| boxon_core::env::var("BOXON_PORT_DESCRIPTORS").is_none_or(|v| v.trim() != "0"))
}

/// What the patched stores read (`boxon_loader::descriptor_sites`,
/// `MARKS_LEN` bytes): the heap's first byte, its length (0: none), the map
/// of slots, the map of chunks of [`CHUNK`] slots.
#[repr(C)]
pub struct Marks {
    start: AtomicU64,
    len: AtomicU64,
    slots: AtomicPtr<AtomicU8>,
    chunks: AtomicPtr<AtomicU8>,
}

const _: () = assert!(size_of::<Marks>() == 32);

pub static MARKS: Marks = Marks {
    start: AtomicU64::new(0),
    len: AtomicU64::new(0),
    slots: AtomicPtr::new(std::ptr::null_mut()),
    chunks: AtomicPtr::new(std::ptr::null_mut()),
};

/// Slots a byte of the map of chunks stands for (4 KiB of records).
const CHUNK: usize = 128;

/// Where the stores' cells are, for `descriptor_sites::apply`.
pub fn marks_address() -> usize {
    std::ptr::from_ref(&MARKS) as usize
}

/// The title's image (base, size) and how many of its stores were patched.
static IMAGE: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// The `descriptor_sites` stub page `(start, len)`, for classifying in-flight store->mark races.
static STUB_RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Told by the launcher: `patched` of the title's record stores in the image
/// at `base` (`size` bytes) mark their slots.
pub fn hooked(base: usize, size: usize, patched: usize) {
    IMAGE[0].store(base, Relaxed);
    IMAGE[1].store(size, Relaxed);
    IMAGE[2].store(patched, Relaxed);
}

/// Told by the launcher: the `descriptor_sites` stub page lives at `[start, start + len)`.
pub fn set_stub_range(start: usize, len: usize) {
    STUB_RANGE[0].store(start, Relaxed);
    STUB_RANGE[1].store(len, Relaxed);
}

/// Whether [`take`] stands for the heap's changed pages: the switch is on and
/// the stores were patched.
fn working() -> bool {
    on() && IMAGE[2].load(Relaxed) > 0
}

/// The heap whose slots are marked: its slots, and the places in the title's
/// code that last faulted on each of its 64 KiB blocks.
struct Adopted {
    start: u64,
    count: usize,
    slots: &'static [AtomicU8],
    chunks: &'static [AtomicU8],
    writers: &'static [AtomicUsize],
}

static ADOPTED: std::sync::RwLock<Option<Adopted>> = std::sync::RwLock::new(None);

/// Passive observation state used when `port_descriptors` is enabled (`on()`) but no
/// stores are patched yet (`!working()`), so fault RIPs on the view heap can still be
/// collected to discover descriptor-copy store sites for future runs.
struct Observed {
    start: u64,
    len: u64,
    writers: &'static [AtomicUsize],
}

static OBSERVED: std::sync::RwLock<Option<Observed>> = std::sync::RwLock::new(None);
static DISCOVERED_RVAS: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());
static FLUSHED_DISCOVERED: AtomicUsize = AtomicUsize::new(0);
type DiscoveryHandler = Box<dyn Fn(&[usize]) + Send + Sync>;
static DISCOVERY_HANDLER: std::sync::Mutex<Option<DiscoveryHandler>> = std::sync::Mutex::new(None);

/// Registers a callback invoked periodically when new module RVAs writing descriptor
/// view records are observed at runtime.
pub fn set_discovery_handler(handler: DiscoveryHandler) {
    *DISCOVERY_HANDLER.lock().unwrap_or_else(|e| e.into_inner()) = Some(handler);
}

fn record_module_rip(rip: usize) {
    let (base, size) = (IMAGE[0].load(Relaxed), IMAGE[1].load(Relaxed));
    if size == 0 || rip < base || rip >= base.saturating_add(size) {
        return;
    }
    let (s, l) = (STUB_RANGE[0].load(Relaxed), STUB_RANGE[1].load(Relaxed));
    if l != 0 && rip >= s && rip < s.saturating_add(l) {
        return;
    }
    let rva = rip - base;
    let mut set = DISCOVERED_RVAS.lock().unwrap_or_else(|e| e.into_inner());
    set.insert(rva);
}

fn flush_discovered() {
    let rvas: Option<Vec<usize>> = {
        let set = DISCOVERED_RVAS.lock().unwrap_or_else(|e| e.into_inner());
        let len = set.len();
        (len > FLUSHED_DISCOVERED.load(Relaxed)).then(|| {
            FLUSHED_DISCOVERED.store(len, Relaxed);
            set.iter().copied().collect()
        })
    };
    if let Some(rvas) = rvas
        && let Some(handler) = DISCOVERY_HANDLER.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
    {
        handler(&rvas);
    }
}

/// A placed shader-visible view heap of `count` records at `start`: the
/// first such is the one whose slots are marked. Whether it is.
pub(crate) fn adopt(start: u64, count: u32) -> bool {
    if working() {
        return adopt_now(start, count);
    }
    if on() {
        observe_now(start, count);
    }
    false
}

fn observe_now(start: u64, count: u32) {
    let mut observed = OBSERVED.write().unwrap_or_else(|e| e.into_inner());
    if observed.is_some() {
        return;
    }
    let len = count as u64 * 32;
    let writers: &'static [AtomicUsize] =
        Box::leak((0..(count as usize * 32).div_ceil(1 << 16)).map(|_| AtomicUsize::new(0)).collect());
    *observed = Some(Observed { start, len, writers });
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        "renderer port 2: observing view heap fault RIPs for clean-room store discovery"
    );
}

fn adopt_now(start: u64, count: u32) -> bool {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.is_some() {
        tracing::info!(start = format_args!("{start:#x}"), count, "renderer port 2: another placed view heap, looked at by its pages as before");
        return false;
    }
    let count = count as usize;
    let leak = |n: usize| -> &'static [AtomicU8] { Box::leak((0..n).map(|_| AtomicU8::new(0)).collect()) };
    // (Never freed: a store of the title's may be marking while the heap
    // goes; a few MB at most.)
    let slots = leak(count);
    let chunks = leak(count.div_ceil(CHUNK));
    let writers: &'static [AtomicUsize] = Box::leak((0..(count * 32).div_ceil(1 << 16)).map(|_| AtomicUsize::new(0)).collect());
    MARKS.slots.store(slots.as_ptr().cast_mut(), Release);
    MARKS.chunks.store(chunks.as_ptr().cast_mut(), Release);
    MARKS.start.store(start, Release);
    // Last: a store that sees a length sees the rest.
    MARKS.len.store(count as u64 * 32, Release);
    *adopted = Some(Adopted { start, count, slots, chunks, writers });
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        stores = IMAGE[2].load(Relaxed),
        "renderer port 2: the title's view heap's slots are told by its record stores and our calls, not looked for on its pages (BOXON_PORT_DESCRIPTORS)"
    );
    true
}

/// The heap at `start` goes: nothing more is marked for it.
pub(crate) fn let_go(start: u64) {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.as_ref().is_some_and(|a| a.start == start) {
        MARKS.len.store(0, Release);
        *adopted = None;
        tracing::info!(start = format_args!("{start:#x}"), "renderer port 2: the marked view heap went");
    }
    drop(adopted);
    let mut observed = OBSERVED.write().unwrap_or_else(|e| e.into_inner());
    if observed.as_ref().is_some_and(|o| o.start == start) {
        *observed = None;
    }
}

/// Whether the heap at `start` is the one whose slots are marked.
pub(crate) fn adopted(start: u64) -> bool {
    ADOPTED.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|a| a.start == start)
}

/// Marks the slot at `handle` (a record our own calls wrote), if it is in the
/// marked heap.
#[inline]
pub(crate) fn mark(handle: u64) {
    let len = MARKS.len.load(Acquire);
    if len == 0 {
        return;
    }
    let at = handle.wrapping_sub(MARKS.start.load(Relaxed));
    if at >= len {
        return;
    }
    let slot = (at / 32) as usize;
    // SAFETY: the maps are leaked, as long as the length says.
    unsafe {
        (*MARKS.slots.load(Relaxed).add(slot)).store(1, Release);
        (*MARKS.chunks.load(Relaxed).add(slot / CHUNK)).store(1, Release);
    }
    MARKED_BY_US.fetch_add(1, Relaxed);
}

/// Whether slot `index`'s mark is set (told, not yet taken).
fn marked(a: &Adopted, index: u32) -> bool {
    a.slots.get(index as usize).is_some_and(|s| s.load(Acquire) != 0)
}

/// The marked slots of the heap at `start`, each mark cleared, as runs of
/// slots `(first, count)`; `None` if it is not the marked heap.
pub(crate) fn take(start: u64) -> Option<Vec<(u32, u32)>> {
    let began = std::time::Instant::now();
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let a = adopted.as_ref().filter(|a| a.start == start)?;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let mut n = 0u64;
    for (c, chunk) in a.chunks.iter().enumerate() {
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        // Cleared before its slots are read: a mark set meanwhile sets it again.
        chunk.swap(0, AcqRel);
        let first = c * CHUNK;
        for (i, slot) in a.slots[first..(first + CHUNK).min(a.count)].iter().enumerate() {
            if slot.load(Relaxed) == 0 || slot.swap(0, AcqRel) == 0 {
                continue;
            }
            let index = (first + i) as u32;
            n += 1;
            match runs.last_mut() {
                Some((at, len)) if *at + *len == index => *len += 1,
                _ => runs.push((index, 1)),
            }
        }
    }
    TAKEN[0].fetch_add(n, Relaxed);
    TAKEN[1].fetch_add(1, Relaxed);
    TAKEN[2].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    Some(runs)
}

std::thread_local! {
    static IN_PORT_COPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct InPortCopyGuard(bool);

impl InPortCopyGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_PORT_COPY.with(|c| c.replace(true));
        Self(prev)
    }
}

impl Drop for InPortCopyGuard {
    #[inline]
    fn drop(&mut self) {
        IN_PORT_COPY.with(|c| c.set(self.0));
    }
}

/// A write fault of the title's at `at` (from its instruction at `rip`),
/// if in the marked or observed heap: who wrote its block last, for [`missed`]
/// and runtime store discovery.
pub(crate) fn faulted(at: usize, rip: usize) {
    if IN_PORT_COPY.with(|c| c.get()) {
        return;
    }
    if MARKS.len.load(Relaxed) != 0 {
        let Ok(adopted) = ADOPTED.try_read() else { return };
        if let Some(a) = adopted.as_ref() {
            let off = (at as u64).wrapping_sub(a.start);
            if let Some(w) = a.writers.get((off >> 16) as usize) {
                w.store(rip, Relaxed);
            }
        }
        return;
    }
    if !on() {
        return;
    }
    let Ok(observed) = OBSERVED.try_read() else { return };
    if let Some(o) = observed.as_ref() {
        let off = (at as u64).wrapping_sub(o.start);
        if off < o.len
            && let Some(w) = o.writers.get((off >> 16) as usize)
        {
            w.store(rip, Relaxed);
        }
    }
}

/// Records the faulting instruction RVA when an unpatched view record write is
/// discovered via page-watch sync on the observed view heap.
pub(crate) fn observe_view_write(handle: u64) {
    let Ok(observed) = OBSERVED.try_read() else { return };
    let Some(o) = observed.as_ref() else { return };
    let off = handle.wrapping_sub(o.start);
    if off >= o.len {
        return;
    }
    if let Some(rip) = o.writers.get((off >> 16) as usize).map(|w| w.load(Relaxed))
        && rip != 0
    {
        record_module_rip(rip);
    }
}

/// Optional explicit override (`BOXON_PORT_DESCRIPTORS_EVERY=<frames>`).
fn check_every_override() -> Option<u64> {
    static N: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        boxon_core::env::var("BOXON_PORT_DESCRIPTORS_EVERY")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|n| n.max(1))
    })
}

/// Adaptive fallback write-watch cadence: starts at 8 frames, backs off to 32 then 64 frames
/// when draw-table misses stay zero, and immediately reverts to 8 if any table miss occurs
/// (unless overridden by `BOXON_PORT_DESCRIPTORS_EVERY`).
#[inline]
fn effective_check_every(override_val: Option<u64>, asks: u64, table_misses: u64) -> u64 {
    if let Some(n) = override_val {
        return n;
    }
    if table_misses > 0 || asks < 16 {
        8
    } else if asks < 32 {
        32
    } else {
        64
    }
}

/// Pages the fallback looks at a frame (`BOXON_PORT_DESCRIPTORS_CHECK=<pages>`,
/// 16 if not given; 0: none).
fn check_budget() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| boxon_core::env::var("BOXON_PORT_DESCRIPTORS_CHECK").and_then(|v| v.trim().parse().ok()).unwrap_or(16usize))
}

/// The fallback's pages: those the watch said were written, not looked at yet;
/// the frame it last asked in, the frame it last looked in, and ask count.
struct Fallback {
    pages: std::collections::BTreeSet<usize>,
    asked: u64,
    looked: u64,
    asks: u64,
    /// The page it goes on from (round the heap).
    next: usize,
}

static FALLBACK: std::sync::Mutex<Fallback> = std::sync::Mutex::new(Fallback {
    pages: std::collections::BTreeSet::new(),
    asked: 0,
    looked: 0,
    asks: 0,
    next: 0,
});

/// Whether to ask the write watch of the marked heap this frame.
pub(crate) fn ask_due(frame: u64) -> bool {
    let mut f = FALLBACK.lock().unwrap_or_else(|e| e.into_inner());
    let every = effective_check_every(check_every_override(), f.asks, MISSED_TABLED.load(Relaxed));
    if check_budget() == 0 || f.asked != 0 && frame < f.asked + every {
        return false;
    }
    f.asked = frame.max(1);
    f.asks = f.asks.saturating_add(1);
    true
}

/// What the watch said was written (byte ranges), for later.
pub(crate) fn asked(ranges: &[(usize, usize)]) {
    let mut f = FALLBACK.lock().unwrap_or_else(|e| e.into_inner());
    for &(from, to) in ranges {
        let mut page = from & !(crate::watch::PAGE - 1);
        while page < to {
            f.pages.insert(page);
            page += crate::watch::PAGE;
        }
    }
}

/// The pages to look at whole this frame (once a frame; none after).
pub(crate) fn to_check(frame: u64) -> Vec<usize> {
    let mut f = FALLBACK.lock().unwrap_or_else(|e| e.into_inner());
    if f.looked == frame {
        return Vec::new();
    }
    f.looked = frame;
    let mut out = Vec::new();
    while out.len() < check_budget() {
        let from = f.next;
        let Some(&page) = f.pages.range(from..).next().or_else(|| f.pages.iter().next()) else {
            break;
        };
        f.pages.remove(&page);
        f.next = page + crate::watch::PAGE;
        out.push(page);
    }
    CHECKED[0].fetch_add(out.len() as u64, Relaxed);
    out
}

#[inline]
pub fn should_warn_missed(all: u64) -> bool {
    all < 20 || all.is_power_of_two()
}

/// The fallback found slot `index` (at `handle`) with a new record: a view
/// record that no mark told of is counted and said.
pub(crate) fn missed(index: u32, handle: u64, view: bool, tabled: bool) {
    if !view {
        CHECKED[2].fetch_add(1, Relaxed);
        return;
    }
    if tabled {
        // A draw read it through a table lately: the draw makes it anyway.
        CHECKED[5].fetch_add(1, Relaxed);
        MISSED_TABLED.fetch_add(1, Relaxed);
    }
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref() else { return };
    if marked(a, index) {
        // Told, not taken yet.
        CHECKED[3].fetch_add(1, Relaxed);
        return;
    }
    // INVARIANT (#197): Spin briefly on `marked(a, index)` because patched stubs execute their
    // store instruction before publishing `MARKS.slots`/`MARKS.chunks`; catches in-flight windows.
    for _ in 0..64 {
        std::hint::spin_loop();
        if marked(a, index) {
            CHECKED[3].fetch_add(1, Relaxed);
            return;
        }
    }
    let kind = crate::descriptor::view_kind(handle);
    if kind == "stale" {
        // Stale/recycled table entries are not live views; do not count as a missed writer or reset
        // adaptive fallback cadence.
        CHECKED[2].fetch_add(1, Relaxed);
        return;
    }
    let _ = CHECKED[1].fetch_add(1, Relaxed);
    let all = MISSED_ALL.fetch_add(1, Relaxed);
    let kind_idx = match kind {
        "cbv" => 0,
        "srv" => 1,
        "uav" => 2,
        "sampler" => 3,
        "placed_srv" => 4,
        "placed_uav" => 5,
        _ => 6,
    };
    MISSED_KINDS[kind_idx].fetch_add(1, Relaxed);
    let rip = a.writers.get(((handle - a.start) >> 16) as usize).map_or(0, |w| w.load(Relaxed));
    record_module_rip(rip);
    let (base, size) = (IMAGE[0].load(Relaxed), IMAGE[1].load(Relaxed));
    let (s, l) = (STUB_RANGE[0].load(Relaxed), STUB_RANGE[1].load(Relaxed));
    let in_stub_range = l != 0 && rip >= s && rip < s.saturating_add(l);
    // INVARIANT (#173, #179): Any non-stub view miss proves an unpatched descriptor store is active;
    // reset `asks` so fallback scanning reverts from 64/32 frames back to 8 frames immediately.
    if !in_stub_range {
        FALLBACK.lock().unwrap_or_else(|e| e.into_inner()).asks = 0;
    }
    let writer = if in_stub_range {
        "port2_stub (in-flight store->mark race)".into()
    } else if rip >= base && rip < base.saturating_add(size) {
        format!("module+{:#x}", rip - base)
    } else if rip != 0 {
        format!("{rip:#x} (not the title's)")
    } else {
        "not known (no fault on its block)".into()
    };
    {
        let mut by = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
        *by.entry(writer.clone()).or_default() += 1;
    }
    if should_warn_missed(all) {
        tracing::warn!(
            slot = index,
            handle = format_args!("{handle:#x}"),
            kind,
            %writer,
            "renderer port 2: a view record in the title's heap that no store told of (found by the fallback; made now)"
        );
    }
}

/// Since the last line: the title's copies into the marked heap, records they marked.
static COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What the title's import of `name` (bound to `address`) is bound to: with
/// the switch, its `memcpy`, `memmove`, `RtlCopyMemory`, and `RtlMoveMemory`
/// mark the view records they copy into the heap (the fallback of run port2-2
/// found ~250 view records a frame on 16 pages that the six stores had not
/// told of, the last writers of their blocks the runtime's `memcpy` among them).
pub fn import(name: &str, address: usize) -> usize {
    let ours = match name {
        "memcpy" | "RtlCopyMemory" => copy as *const () as usize,
        "memmove" | "RtlMoveMemory" => shift as *const () as usize,
        _ => return address,
    };
    if !on() {
        return address;
    }
    ours
}

unsafe extern "system-unwind" fn copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: by the caller.
    unsafe { copied(to, from, n, false) }
}

unsafe extern "system-unwind" fn shift(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: by the caller.
    unsafe { copied(to, from, n, true) }
}

/// # Safety
/// `to` and `from` are valid for `n` bytes (non-overlapping unless `overlap`).
#[inline]
unsafe fn copied(to: *mut u8, from: *const u8, n: usize, overlap: bool) -> *mut u8 {
    let len = MARKS.len.load(Acquire);
    let non_empty = n > 0 && !to.is_null() && !from.is_null() && to.cast_const() != from;
    let mut touched = Vec::new();
    let mut inline_slots = [0usize; 8];
    let mut inline_len = 0usize;
    if non_empty && len != 0 && n >= 4 {
        let start = MARKS.start.load(Relaxed);
        let to_addr = to as u64;
        let (lo, hi) = (to_addr.max(start), to_addr.saturating_add(n as u64).min(start.saturating_add(len)));
        if lo < hi {
            COPIES[0].fetch_add(1, Relaxed);
            // Include the first slot even when `lo - start` is not 32-byte aligned, and mark
            // both new VIEW_TAG writes AND null/non-view overwrites of previously active VIEW_TAG slots.
            let mut slot = (lo - start) / 32;
            while start + slot * 32 + 4 <= start + len && start + slot * 32 < hi {
                let slot_off = start + slot * 32;
                let dst_at = to_addr.max(slot_off);
                let src_at = (from as u64).wrapping_add(slot_off - to_addr);
                let src_in_bounds = slot_off >= to_addr && slot_off + 4 <= to_addr.saturating_add(n as u64);
                let src_tag = src_in_bounds
                    // SAFETY: `src_at` is inside the copy's source (`src_in_bounds`); a 4-byte unaligned read.
                    && unsafe { (src_at as *const u32).read_unaligned() } == crate::descriptor::VIEW_TAG;
                let dst_tag = (slot_off == to_addr || (slot_off & 31) == 0)
                    && dst_at + 4 <= start + len
                    // SAFETY: `slot_off` is inside the destination range (`dst_at + 4 <= start + len`); a 4-byte unaligned read.
                    && unsafe { (slot_off as *const u32).read_unaligned() } == crate::descriptor::VIEW_TAG;
                if src_tag || dst_tag {
                    let s = slot as usize;
                    if inline_len < inline_slots.len() && touched.is_empty() {
                        inline_slots[inline_len] = s;
                        inline_len += 1;
                    } else {
                        if touched.is_empty() {
                            touched.extend_from_slice(&inline_slots[..inline_len]);
                            inline_len = 0;
                        }
                        touched.push(s);
                    }
                }
                slot += 1;
            }
        }
    }
    if non_empty {
        // Suppress `faulted()` attribution for write-watch faults triggered by this host copy.
        let _guard = InPortCopyGuard::enter();
        if overlap {
            // SAFETY: caller guarantees valid `n`-byte regions (may overlap).
            unsafe { std::ptr::copy(from, to, n) };
        } else {
            // SAFETY: caller guarantees valid non-overlapping `n`-byte regions.
            unsafe { std::ptr::copy_nonoverlapping(from, to, n) };
        }
    }
    // INVARIANT (#173, #179): Publish MARKS bits with Release AFTER bytes land in `to` so
    // concurrent `sync_heaps` + `take()` cannot clear marks before the copy completes.
    let marked = if touched.is_empty() { inline_len } else { touched.len() };
    if marked > 0 {
        if touched.is_empty() {
            for &s in &inline_slots[..inline_len] {
                mark_slot(s);
            }
        } else {
            for &s in &touched {
                mark_slot(s);
            }
        }
        COPIES[1].fetch_add(marked as u64, Relaxed);
    }
    to
}

/// Marks slot `slot` of the marked heap (in it: checked by the caller).
#[inline]
fn mark_slot(slot: usize) {
    // SAFETY: the maps are leaked, as long as the length says.
    unsafe {
        (*MARKS.slots.load(Relaxed).add(slot)).store(1, Release);
        (*MARKS.chunks.load(Relaxed).add(slot / CHUNK)).store(1, Release);
    }
}

/// Our own calls' marks since the last line.
static MARKED_BY_US: AtomicU64 = AtomicU64::new(0);
/// Since the last line: slots taken, takings, nanoseconds taking.
static TAKEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the last line, of the fallback: pages looked at whole, view records
/// no mark told of, other records changed (not views), view records told and
/// not taken yet; nanoseconds.
/// and of the view records no mark told of, those of draws' tables.
pub(crate) static CHECKED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Since the start: view records the fallback found that no mark told of.
static MISSED_ALL: AtomicU64 = AtomicU64::new(0);
/// Since the start: missed draw-table view records (`tabled == true`).
static MISSED_TABLED: AtomicU64 = AtomicU64::new(0);
/// Since the start: missed view records by view kind (`cbv`, `srv`, `uav`, `sampler`, `placed_srv`, `placed_uav`, `stale`).
static MISSED_KINDS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Since the start: the missed records by the place that last faulted on their block.
static WRITERS: std::sync::Mutex<std::collections::BTreeMap<String, u64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
/// Since the start: slots taken, of them marked by our calls; pages checked.
static ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// With the frame line: what port #2 did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    flush_discovered();
    let [taken, takings, ns] = [0, 1, 2].map(|i| TAKEN[i].swap(0, Relaxed));
    let ours = MARKED_BY_US.swap(0, Relaxed);
    let [pages, missed, other, pending, check_ns, tabled] = [0, 1, 2, 3, 4, 5].map(|i| CHECKED[i].swap(0, Relaxed));
    let copies = [0, 1].map(|i| COPIES[i].swap(0, Relaxed));
    ALL[0].fetch_add(taken, Relaxed);
    ALL[1].fetch_add(ours, Relaxed);
    ALL[2].fetch_add(pages, Relaxed);
    if !working() {
        let discovered = DISCOVERED_RVAS.lock().unwrap_or_else(|e| e.into_inner()).len();
        if discovered > 0 {
            tracing::info!(
                discovered,
                "renderer port 2 (BOXON_PORT_DESCRIPTORS=1): not working, no store of the title's was patched yet (observing view writers)"
            );
        } else {
            tracing::info!("renderer port 2 (BOXON_PORT_DESCRIPTORS=1): not working, no store of the title's was patched");
        }
        return;
    }
    let writers = {
        let by = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(&String, &u64)> = by.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        v.iter().take(6).map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
    };
    tracing::info!(
        "renderer port 2 (BOXON_PORT_DESCRIPTORS=1) per frame: {:.0} slots told (of them {:.0} marked by our calls, the rest by the title's {} patched stores) in {:.1} takings, {:.3} ms taking; \
         of the title's memcpy/memmove calls into the heap {:.0}, {:.0} records they marked; fallback: {:.1} pages looked at whole, {:.2} view records no store told of ({:.2} of them of draws' tables), {:.0} other records changed, {:.1} told and not taken yet, {:.2} ms; \
         since the start: {} slots told ({} by our calls), {} pages looked at, {} view records missed; by kind: cbv={} srv={} uav={} sampler={} placed_srv={} placed_uav={} stale={}; their writers: {}",
        taken as f64 / frames,
        ours as f64 / frames,
        IMAGE[2].load(Relaxed),
        takings as f64 / frames,
        ns as f64 / 1e6 / frames,
        copies[0] as f64 / frames,
        copies[1] as f64 / frames,
        pages as f64 / frames,
        missed as f64 / frames,
        tabled as f64 / frames,
        other as f64 / frames,
        pending as f64 / frames,
        check_ns as f64 / 1e6 / frames,
        ALL[0].load(Relaxed),
        ALL[1].load(Relaxed),
        ALL[2].load(Relaxed),
        MISSED_ALL.load(Relaxed),
        MISSED_KINDS[0].load(Relaxed),
        MISSED_KINDS[1].load(Relaxed),
        MISSED_KINDS[2].load(Relaxed),
        MISSED_KINDS[3].load(Relaxed),
        MISSED_KINDS[4].load(Relaxed),
        MISSED_KINDS[5].load(Relaxed),
        MISSED_KINDS[6].load(Relaxed),
        if writers.is_empty() { "none".into() } else { writers }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct StateGuard(u64);

    impl Drop for StateGuard {
        fn drop(&mut self) {
            let_go(self.0);
            set_stub_range(0, 0);
            hooked(0, 0, 0);
            *DISCOVERY_HANDLER.lock().unwrap_or_else(|e| e.into_inner()) = None;
            DISCOVERED_RVAS.lock().unwrap_or_else(|e| e.into_inner()).clear();
            FLUSHED_DISCOVERED.store(0, Relaxed);
        }
    }

    fn reset_counters() {
        MISSED_ALL.store(0, Relaxed);
        MISSED_TABLED.store(0, Relaxed);
        for c in &CHECKED {
            c.store(0, Relaxed);
        }
        for c in &COPIES {
            c.store(0, Relaxed);
        }
        for k in &MISSED_KINDS {
            k.store(0, Relaxed);
        }
        WRITERS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        DISCOVERED_RVAS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        FLUSHED_DISCOVERED.store(0, Relaxed);
        let mut f = FALLBACK.lock().unwrap_or_else(|e| e.into_inner());
        f.pages.clear();
        f.asked = 0;
        f.looked = 0;
        f.asks = 0;
        f.next = 0;
    }

    #[test]
    fn marks_layout_is_what_the_stores_read() {
        assert_eq!(size_of::<Marks>(), boxon_loader_marks_len());
        assert_eq!(std::mem::offset_of!(Marks, start), 0);
        assert_eq!(std::mem::offset_of!(Marks, len), 8);
        assert_eq!(std::mem::offset_of!(Marks, slots), 16);
        assert_eq!(std::mem::offset_of!(Marks, chunks), 24);
    }

    /// `boxon_loader::descriptor_sites::MARKS_LEN` (no dependency on the loader).
    fn boxon_loader_marks_len() -> usize {
        32
    }

    /// Slots marked as the stores mark them, and by our calls, come out once
    /// each, as runs; outside the heap nothing is marked.
    #[test]
    fn marked_slots_are_taken_once_as_runs() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let start = 0x1000_0000u64;
        let _guard = StateGuard(start);
        assert!(adopt_now(start, 1000));
        assert!(adopted(start) && !adopted(start + 32));
        let store = |slot: usize| {
            let a = ADOPTED.read().unwrap();
            let a = a.as_ref().unwrap();
            a.slots[slot].store(1, Release);
            a.chunks[slot / CHUNK].store(1, Release);
        };
        store(5);
        mark(start + 6 * 32 + 7);
        mark(start + 300 * 32);
        store(999);
        mark(start - 32);
        mark(start + 1000 * 32);
        assert_eq!(take(start).unwrap(), [(5, 2), (300, 1), (999, 1)]);
        assert_eq!(take(start).unwrap(), []);
        assert!(take(start + 32).is_none());
        let_go(start);
        mark(start + 5 * 32);
        assert!(take(start).is_none());
        assert_eq!(MARKS.len.load(Relaxed), 0);
    }

    #[test]
    fn import_hooks_copy_and_move_and_marks_view_records() {
        type CopyFn = unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8;
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_counters();

        assert_eq!(import("memset", 0xdead), 0xdead);
        let memcpy_ptr = import("memcpy", 0x1111);
        let rtl_copy_ptr = import("RtlCopyMemory", 0x2222);
        let memmove_ptr = import("memmove", 0x3333);
        let rtl_move_ptr = import("RtlMoveMemory", 0x4444);
        assert_ne!(memcpy_ptr, 0x1111);
        assert_eq!(rtl_copy_ptr, memcpy_ptr);
        assert_ne!(memmove_ptr, 0x3333);
        assert_eq!(rtl_move_ptr, memmove_ptr);
        assert_ne!(memcpy_ptr, memmove_ptr);

        let mut heap = vec![0u8; 32 * 200];
        let start = heap.as_ptr() as u64;
        let _guard = StateGuard(start);
        assert!(adopt_now(start, 200));

        // Non-overlapping copy via RtlCopyMemory / memcpy across 2 slots (one view, one non-view).
        let mut src = [0u8; 64];
        src[0..4].copy_from_slice(&crate::descriptor::VIEW_TAG.to_le_bytes());
        src[4..32].fill(0xaa);
        src[32..36].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        src[36..64].fill(0xbb);

        // SAFETY: `src` and `heap[10*32..12*32]` are valid non-overlapping regions.
        let copy_fn: CopyFn = unsafe { std::mem::transmute(rtl_copy_ptr) };
        // SAFETY: the offset is inside `heap`.
        let dst_ptr = unsafe { heap.as_mut_ptr().add(10 * 32) };
        // SAFETY: `copy_fn` is the hooked memory copy; `dst_ptr` and `src` are valid, disjoint regions of the sizes passed.
        let ret = unsafe { copy_fn(dst_ptr, src.as_ptr(), src.len()) };
        assert_eq!(ret, dst_ptr);
        assert_eq!(&heap[10 * 32..12 * 32], &src);
        assert_eq!(take(start).unwrap(), [(10, 1)]);

        // Overlapping forward move via RtlMoveMemory / memmove across chunk boundary (slots 130..132 -> 131..133).
        for (slot, byte) in [(130usize, 0x11u8), (131usize, 0x22u8)] {
            let off = slot * 32;
            heap[off..off + 4].copy_from_slice(&crate::descriptor::VIEW_TAG.to_le_bytes());
            heap[off + 4..off + 32].fill(byte);
        }
        // SAFETY: overlapping slices within `heap`, handled by `std::ptr::copy`.
        let move_fn: CopyFn = unsafe { std::mem::transmute(rtl_move_ptr) };
        // SAFETY: the offset is inside `heap`.
        let from_ptr = unsafe { heap.as_ptr().add(130 * 32) };
        // SAFETY: the offset is inside `heap`.
        let to_ptr = unsafe { heap.as_mut_ptr().add(131 * 32) };
        // SAFETY: `move_fn` handles overlap; both pointers are inside `heap` for 64 bytes.
        let ret = unsafe { move_fn(to_ptr, from_ptr, 64) };
        assert_eq!(ret, to_ptr);
        assert_eq!(&heap[131 * 32..131 * 32 + 4], &crate::descriptor::VIEW_TAG.to_le_bytes());
        assert!(heap[131 * 32 + 4..132 * 32].iter().all(|&b| b == 0x11));
        assert_eq!(&heap[132 * 32..132 * 32 + 4], &crate::descriptor::VIEW_TAG.to_le_bytes());
        assert!(heap[132 * 32 + 4..133 * 32].iter().all(|&b| b == 0x22));
        assert_eq!(take(start).unwrap(), [(131, 2)]);

        // Null / zero-length copies do not crash or mark anything.
        // SAFETY: a zero-length copy dereferences nothing.
        assert_eq!(unsafe { copy_fn(std::ptr::null_mut(), src.as_ptr(), 0) }, std::ptr::null_mut());
        assert_eq!(take(start).unwrap(), []);

        // Overwriting an existing VIEW_TAG slot with zeros must still mark the cleared slot.
        let zeros = [0u8; 32];
        // SAFETY: slot 10 of `heap` has 32 bytes, as long as `zeros`.
        let ret = unsafe { copy_fn(heap.as_mut_ptr().add(10 * 32), zeros.as_ptr(), zeros.len()) };
        // SAFETY: the offset is inside `heap`.
        assert_eq!(ret, unsafe { heap.as_mut_ptr().add(10 * 32) });
        assert_eq!(take(start).unwrap(), [(10, 1)]);
    }

    #[cfg(test)]
    fn write_cbv_slot(heap: &mut [u8], slot: usize) {
        let off = slot * 32;
        heap[off..off + 4].copy_from_slice(&crate::descriptor::VIEW_TAG.to_le_bytes());
        heap[off + 4..off + 8].copy_from_slice(&0x10000u32.to_le_bytes());
        heap[off + 8..off + 12].copy_from_slice(&0x4008_0000u32.to_le_bytes());
    }

    #[test]
    fn missed_uses_missed_all_across_line_resets_and_classifies_stub_range() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_counters();

        let mut heap = vec![0u8; 32 * 64];
        for i in 0..64 {
            write_cbv_slot(&mut heap, i);
        }
        let start = heap.as_ptr() as u64;
        let _guard = StateGuard(start);
        assert!(adopt_now(start, 64));

        let image_base = 0x7ff7_0000_0000usize;
        let image_size = 0x0800_0000usize;
        hooked(image_base, image_size, 6);

        let stub_base = 0x7ff6_ffff_0000usize;
        let stub_len = 0x1000usize;
        set_stub_range(stub_base, stub_len);

        // Classify stub-range writer before image/foreign classification.
        faulted(start as usize, stub_base + 0x120);
        missed(0, start, true, false);
        assert_eq!(MISSED_ALL.load(Relaxed), 1);
        assert_eq!(CHECKED[1].load(Relaxed), 1);
        assert_eq!(
            WRITERS
                .lock()
                .unwrap()
                .get("port2_stub (in-flight store->mark race)")
                .copied(),
            Some(1)
        );

        // `line()` resets CHECKED[1] but MISSED_ALL continues monotonically.
        line(1.0);
        assert_eq!(CHECKED[1].load(Relaxed), 0);
        assert_eq!(MISSED_ALL.load(Relaxed), 1);

        // Also verify module+offset writer classification.
        faulted(start as usize, image_base + 0x1234);
        missed(1, start + 32, true, false);
        assert_eq!(MISSED_ALL.load(Relaxed), 2);
        assert_eq!(WRITERS.lock().unwrap().get("module+0x1234").copied(), Some(1));

        // Drive past 20 misses with periodic `line()` resets; throttling uses MISSED_ALL.
        for i in 2..22u32 {
            if i % 5 == 0 {
                line(1.0);
                assert_eq!(CHECKED[1].load(Relaxed), 0);
            }
            missed(i, start + u64::from(i) * 32, true, false);
        }
        assert_eq!(MISSED_ALL.load(Relaxed), 22);
        assert!(!should_warn_missed(20));
        assert!(!should_warn_missed(21));
        assert!(!should_warn_missed(31));
        assert!(should_warn_missed(32));
        assert!(should_warn_missed(19));
        assert!(should_warn_missed(0));

        // Self-copies must not overwrite `writers` via `faulted()` while `InPortCopyGuard` is held.
        let before = WRITERS.lock().unwrap().get("module+0x1234").copied().unwrap_or(0);
        assert_eq!(before, 21);
        {
            let _in_copy = InPortCopyGuard::enter();
            faulted(start as usize, 0x6fff_0000_1234);
        }
        missed(2, start + 64, true, false);
        assert_eq!(
            WRITERS.lock().unwrap().get("module+0x1234").copied(),
            Some(before + 1)
        );
        assert!(WRITERS.lock().unwrap().keys().all(|k| !k.contains("0x6fff00001234")));
    }

    #[test]
    fn observed_heap_collects_writer_rvas_and_flushes_handler() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_counters();
        let heap = vec![0u8; 32 * 64];
        let start = heap.as_ptr() as u64;
        let _guard = StateGuard(start);

        let image_base = 0x7ff7_0000_0000usize;
        let image_size = 0x0800_0000usize;
        hooked(image_base, image_size, 0);
        assert!(!adopt(start, 64));
        assert!(!adopted(start));

        let flushed = std::sync::Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let flushed_cb = flushed.clone();
        set_discovery_handler(Box::new(move |rvas| {
            *flushed_cb.lock().unwrap() = rvas.to_vec();
        }));

        faulted(start as usize, image_base + 0x4560);
        observe_view_write(start + 32);
        line(1.0);
        assert_eq!(*flushed.lock().unwrap(), vec![0x4560]);
    }

    #[test]
    fn adaptive_check_every_backs_off_and_honors_table_misses_and_override() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_counters();

        assert_eq!(effective_check_every(None, 0, 0), 8);
        assert_eq!(effective_check_every(None, 15, 0), 8);
        assert_eq!(effective_check_every(None, 16, 0), 32);
        assert_eq!(effective_check_every(None, 31, 0), 32);
        assert_eq!(effective_check_every(None, 32, 0), 64);
        assert_eq!(effective_check_every(None, 100, 1), 8);
        assert_eq!(effective_check_every(Some(5), 100, 0), 5);
        assert_eq!(effective_check_every(Some(5), 100, 4), 5);

        // Drive ask_due through warmup (16 asks * 8 = frame 121 -> frame 153)
        let mut asked_frames = Vec::new();
        for frame in 1..=300u64 {
            if ask_due(frame) {
                asked_frames.push(frame);
            }
        }
        assert!(asked_frames.windows(2).take(15).all(|w| w[1] - w[0] == 8));
        assert_eq!(asked_frames[16] - asked_frames[15], 32);

        // Non-stub view miss resets `asks` so fallback scanning reverts to 8-frame cadence.
        let mut heap = vec![0u8; 32 * 8];
        write_cbv_slot(&mut heap, 0);
        let start = heap.as_ptr() as u64;
        let _guard = StateGuard(start);
        assert!(adopt_now(start, 8));
        hooked(0x7ff7_0000_0000, 0x1000_0000, 1);
        faulted(start as usize, 0x7ff7_0000_2000);
        missed(0, start, true, false);
        assert_eq!(FALLBACK.lock().unwrap().asks, 0);
    }

    #[test]
    fn missed_ignores_stale_views_and_catches_inflight_concurrent_mark() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_counters();

        let mut heap = vec![0u8; 32 * 8];
        write_cbv_slot(&mut heap, 1);
        let start = heap.as_ptr() as u64;
        let _guard = StateGuard(start);
        assert!(adopt_now(start, 8));
        hooked(0x7ff7_0000_0000, 0x1000_0000, 1);
        FALLBACK.lock().unwrap().asks = 20;

        // Slot 0 holds zeroes ("stale"): ignored without counting or resetting `asks`.
        missed(0, start, true, false);
        assert_eq!(MISSED_ALL.load(Relaxed), 0);
        assert_eq!(CHECKED[1].load(Relaxed), 0);
        assert_eq!(CHECKED[2].load(Relaxed), 1);
        assert_eq!(FALLBACK.lock().unwrap().asks, 20);

        // Concurrent thread marks slot 1 while `missed` is inside its in-flight spin window.
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let h1 = start + 32;
        let t = std::thread::spawn(move || {
            while !stop_bg.load(Relaxed) {
                mark(h1);
                std::thread::yield_now();
            }
        });
        std::thread::yield_now();
        missed(1, h1, true, false);
        stop.store(true, Relaxed);
        t.join().unwrap();
        assert_eq!(MISSED_ALL.load(Relaxed), 0);
        assert_eq!(CHECKED[3].load(Relaxed), 1);
    }
}

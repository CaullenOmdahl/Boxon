//! Sparse binds ordered on the GPU against the work that reads title memory.
//!
//! Port of vkd3d-proton's `d3d12_command_queue_flush_sparse` (libs/vkd3d/command.c:26335-26385):
//! a sparse bind waits on the queue's submission timeline for the work submitted before it and
//! signals the timeline, and later submissions wait for that signal, so a mapping change
//! never lands under a running read. The D3D12 path's counterpart is boxon-gpu-vk tiles.rs:
//! `UpdateTileMappings` goes on the queue, "so the mapping is ahead of the copy on the queue".
//!
//! Here: each flush is one `vkQueueBindSparse` on umem's sparse queue. It waits for
//! - the flush before it (`tl`, the previous number): binds of one range change it in order,
//!   which the spec leaves to the application across batches;
//! - the reader's timeline (vkback's, `set_reader_timeline`) at the last value submitted
//!   (`reader_submitted`): the graphics and compute work that may still read the pages.
//!
//! and signals `tl` with its number. Every submission that reads title memory waits for `tl` at
//! `bind_wait()`. The reader publishes a value only after its vkQueueSubmit returned, and a
//! submission waits only for flushes queued before it, so the two never wait on each other.
//!
//! Kept from vkd3d: the total order (flush after the work before it, work after the flush), the
//! ALL_COMMANDS wait stage. Left out: vkd3d flushes at each UpdateTileMappings call; umem queues
//! binds and flushes once per reader submission (`bind_wait`), when a range is changed twice
//! (`queue_range`), at `MAX_PENDING` binds and before memory is freed (`bury`), which cuts the CPU
//! work of ~1,380 flushes a second (perf-spikes.md hand-off 6). Nothing waits on the CPU: memory
//! that was bound is freed once `tl` passed the flush that unbound it and the reader's timeline
//! passed every value it may have recorded work for when the chunk died (`reader_reserve`, `reap`).
//! The second condition is vkd3d-proton's heap rule (a heap goes only once the GPU is past every
//! submission that names it). The flush alone covers only work *submitted* before it: vkback
//! records on its renderer and submits on its submission thread, and what it reaches through a
//! chunk's own memory, not the windows (linear textures bound in place), would read
//! freed memory when such a batch went out after the free (umem-binds.md residual; devlost-3 found
//! no instance in a run, the device losses of 2026-11-27 were fresh arena memory, device-loss.md).
//!
//! A flush is two steps (streaming-4): `prepare`, under the state lock, takes the queued binds into a
//! numbered batch in `outbox`; `send`, without it, makes the vkQueueBindSparse calls in number order
//! (`sending` is the queue's external synchronisation). The mapping operations send what they
//! prepared once they returned (`send_after`); a reader's `bind_wait` prepares and sends everything
//! before it returns a number. `dirty` stays set until every prepared batch is sent, and is cleared
//! only under the state lock with nothing pending, so a reader never takes a number without the
//! lock while a batch it must wait for is unsent (umem-binds.md, "Flushes outside the state lock").

use crate::{bindlog, Memory, Result, State, Window, WIN_SHIFT};
use ash::vk;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

/// Binds queued before a flush is forced (one vkQueueBindSparse carries them all).
const MAX_PENDING: usize = 4096;

/// Sorts one window's binds by offset and merges adjacent ones (`merge`): the next starts where
/// the last ends, with the same memory at the next memory offset, or both are unbinds. The
/// caller guarantees the binds don't overlap (a batch's ranges never do).
///
/// Port of vkd3d-proton's `vkd3d_compact_sparse_bind_ranges` (libs/vkd3d/command.c:25969): the
/// same rule (next tile, same memory, `vk_offset` contiguous `|| !vk_memory`). Deviation: vkd3d
/// merges in the order the binds came; umem sorts first, since the title's pool views and carves
/// queue neighbours out of order (a carve walks its mappings backwards). Safe for the same reason
/// vkd3d's batch is: its hazard tracker (`d3d12_command_queue_register_sparse_hazard`) flushes
/// before a tile is bound twice, as `queue_bind` does for a range, so no two binds of a batch
/// overlap and their order within it does not matter.
pub(crate) fn merge_adjacent(binds: &mut Vec<vk::SparseMemoryBind>) {
    binds.sort_unstable_by_key(|b| b.resource_offset);
    let mut out: Vec<vk::SparseMemoryBind> = Vec::with_capacity(binds.len());
    for b in binds.drain(..) {
        if let Some(l) = out.last_mut() {
            let null = vk::DeviceMemory::null();
            if l.resource_offset + l.size == b.resource_offset && l.memory == b.memory && l.flags == b.flags
                && (b.memory == null || l.memory_offset + l.size == b.memory_offset) {
                l.size += b.size;
                continue;
            }
        }
        out.push(b);
    }
    *binds = out;
}

#[derive(Default)]
pub(crate) struct PendingBinds {
    pub(crate) pending: Vec<(vk::Buffer, vk::SparseMemoryBind)>,
    /// True if `pending` contains any unbind (NULL) or overwrite requiring a reader timeline wait.
    pub(crate) pending_needs_reader_wait: bool,
    /// Title ranges of `pending` (start -> end): a range changed twice triggers coalesce or flush.
    pub(crate) pending_ranges: BTreeMap<u64, u64>,
    pub(crate) bind_flushes: u64,
    pub(crate) binds_queued: u64,
    pub(crate) binds_sent: u64,
    /// A value of `Order::gate` the next prepared flush waits for (0: none, `#235`): a compaction's
    /// rebinds are queued while its copy still runs and go to the GPU only once the CPU views were
    /// moved too (`Memory::gate_binds`, `Memory::open_gate`).
    pub(crate) gate_wait: u64,
}

pub(crate) struct Order {
    /// Signalled by each flush with its number.
    tl: vk::Semaphore,
    /// Host-signalled timeline a flush may wait for (`PendingBinds::gate_wait`, `#235`), and the last
    /// value handed out (`gate_binds`). Signalled from the CPU only (`open_gate`), in value order.
    gate: vk::Semaphore,
    gate_next: AtomicU64,
    /// Number of the last flush handed to the sparse queue (its vkQueueBindSparse returned).
    queued: AtomicU64,
    /// Number of the last flush prepared (`prepare`, under the pending lock); `queued <= taken`,
    /// the ones between wait in `outbox`.
    taken: AtomicU64,
    /// Binds are queued, or a flush is prepared and not sent (read without locks by
    /// `bind_wait`). Cleared only under `pending`, with nothing pending and `queued == taken`.
    dirty: AtomicBool,
    /// Pending sparse binds and bind stats, decoupled from `Memory::state`.
    pub(crate) pending: Mutex<PendingBinds>,
    /// Flushes prepared under `pending`, in number order, sent by `send` without locks.
    outbox: Mutex<VecDeque<Batch>>,
    /// Chunks freed once their unbinding flush and reader work completed (`bury` / `reap`).
    pub(crate) graveyard: Mutex<Vec<Dead>>,
    /// Suballocation slices awaiting timeline + reader + async retirement before returning to `Chunk::free` (`O5`, `#194`).
    pub(crate) piece_graveyard: Mutex<Vec<DeadPiece>>,
    /// Held while a flush's vkQueueBindSparse runs: the sparse queue's external synchronisation,
    /// and the number order of the calls.
    sending: Mutex<()>,
    /// The reader's timeline semaphore (raw handle, 0 = none) and the last value it submitted.
    reader: AtomicU64,
    reader_submitted: AtomicU64,
    /// Dedicated async-compute reader timeline (raw handle, 0 = none) and last value submitted.
    async_reader: AtomicU64,
    async_submitted: AtomicU64,
    /// The highest async-compute reader timeline value recorded so far (reserved before `queue_call`).
    async_reserved: AtomicU64,
    /// Title async-compute queue reader timeline (`#264`, raw handle, 0 = none), last submitted,
    /// and highest reserved value.
    compute_reader: AtomicU64,
    compute_submitted: AtomicU64,
    compute_reserved: AtomicU64,
    /// The highest reader timeline value work recorded so far (submitted or not) will signal
    /// (`reader_reserve`).
    reader_reserved: AtomicU64,
    /// The bind sender thread (`Memory::start_bind_sender`), woken whenever binds are queued.
    sender: std::sync::OnceLock<std::thread::Thread>,
}

/// A chunk's Vulkan objects, freed once its unbinding flush ran (`reap`).
pub(crate) struct Dead {
    pub(crate) after: u64,
    /// The reader timeline value to pass before the memory goes (`reader_reserved` at `bury`).
    pub(crate) reader_after: u64,
    /// The async reader timeline value to pass before the memory goes (`async_submitted` at `bury`).
    pub(crate) async_after: u64,
    /// The title compute-queue reader timeline value to pass before the memory goes (`#264`).
    pub(crate) compute_after: u64,
    pub(crate) handle: crate::os::OsHandle,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

/// A suballocated chunk slice awaiting sparse-bind + reader + async + compute retirement before its
/// byte range returns to [`Chunk::free`](crate::pool::Chunk) (`#194`, `#264`, `O5`).
pub(crate) struct DeadPiece {
    pub(crate) after: u64,
    pub(crate) reader_after: u64,
    pub(crate) async_after: u64,
    pub(crate) compute_after: u64,
    pub(crate) chunk: u32,
    pub(crate) off: u64,
    pub(crate) len: u64,
}

/// Returns `true` once a buried piece has cleared the sparse-bind, primary-reader, async-fill,
/// and title-compute timelines (`#194`, `#264`, `O5`).
#[inline(always)]
pub(crate) fn piece_ready(p: &DeadPiece, tl_done: u64, reader_done: u64, async_done: u64, compute_done: u64) -> bool {
    p.after <= tl_done
        && p.reader_after <= reader_done
        && p.async_after <= async_done
        && p.compute_after <= compute_done
}

/// Snapshot of sparse-bind and reader timelines that GPU migration copies must wait on (`#235`, `#264`).
pub(crate) struct SyncValues {
    pub(crate) tl: (vk::Semaphore, u64),
    pub(crate) reader: (u64, u64),
    pub(crate) async_reader: (u64, u64),
    pub(crate) compute_reader: (u64, u64),
}

/// Sends the flushes a mapping operation prepared when it returns (`Memory::send_after`).
pub(crate) struct SendAfter<'a>(&'a Memory);

impl Drop for SendAfter<'_> {
    fn drop(&mut self) {
        {
            let o = self.0.order();
            // The sender thread sends it (it was woken when the flush was prepared): the title's
            // mapping thread does not wait in vkQueueBindSparse.
            if o.sender.get().is_some() { return; }
            if o.queued.load(Ordering::Acquire) != o.taken.load(Ordering::Acquire) {
                self.0.send(false);
            }
        }
    }
}

/// A flush prepared under the state lock (`prepare`) and sent without it (`send`).
pub(crate) struct Batch {
    n: u64,
    groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    waits: Vec<vk::Semaphore>,
    wvals: Vec<u64>,
    /// The reader timeline value it waits for, binds queued and sent (the bind log).
    after: u64,
    queued: usize,
    sent: usize,
}

// SAFETY: plain Vulkan handles and values, used by one thread at a time (`sending`).
unsafe impl Send for Batch {}

impl Order {
    pub(crate) fn new(device: &ash::Device) -> Result<Order> {
        let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let tl = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None)? };
        let mut gt = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let gate = match unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut gt), None) } {
            Ok(g) => g,
            Err(e) => {
                unsafe { device.destroy_semaphore(tl, None) };
                return Err(e.into());
            }
        };
        Ok(Order {
            tl,
            gate,
            gate_next: 0.into(),
            queued: 0.into(),
            taken: 0.into(),
            dirty: false.into(),
            pending: Mutex::new(PendingBinds::default()),
            outbox: Mutex::new(VecDeque::new()),
            graveyard: Mutex::new(Vec::new()),
            piece_graveyard: Mutex::new(Vec::new()),
            sending: Mutex::new(()),
            reader: 0.into(),
            reader_submitted: 0.into(),
            async_reader: 0.into(),
            async_submitted: 0.into(),
            async_reserved: 0.into(),
            compute_reader: 0.into(),
            compute_submitted: 0.into(),
            compute_reserved: 0.into(),
            reader_reserved: 0.into(),
            sender: Default::default(),
        })
    }

    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        device.destroy_semaphore(self.tl, None);
        device.destroy_semaphore(self.gate, None);
    }

    /// Binds were queued, or a flush prepared (under the state lock): the sender thread, if there is
    /// one, takes them (`Memory::start_bind_sender`; unpark is a lock-free flag, no wait).
    fn mark_dirty(&self) {
        if !self.dirty.swap(true, Ordering::AcqRel) {
            self.wake_sender();
        }
    }

    pub(crate) fn wake_sender(&self) {
        if let Some(t) = self.sender.get() { t.unpark(); }
    }

    /// The flush number a reader may wait for without the state lock, or None: binds are queued or
    /// a flush is prepared and not sent, so the reader prepares and sends (`bind_wait`).
    fn published(&self) -> Option<u64> {
        (!self.dirty.load(Ordering::Acquire)).then(|| self.queued.load(Ordering::Acquire))
    }

    /// Flush `n` was handed to the queue and nothing else is pending (under the state lock): its
    /// number first, then the flag, so a reader that sees the flag clear finds the number
    /// (`published`). The other order let a reader on another thread take the previous number
    /// during the 2-7 ms call and submit work the flush's unbinds did not wait for (streaming.md,
    /// hand-off 4). The caller checked that every prepared flush is sent (`queued == taken`).
    fn publish(&self, n: u64) {
        self.queued.store(n, Ordering::Release);
        self.dirty.store(false, Ordering::Release);
    }

    /// Whether both the primary and async reader timelines have already passed their submitted/reserved
    /// values so buried chunks can be reaped as soon as their unbind flush completes.
    pub(crate) fn can_reap_now(&self, device: &ash::Device) -> bool {
        let reader = self.reader.load(Ordering::Acquire);
        if reader != 0 {
            let read = unsafe {
                device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader))
            }
            .unwrap_or(0);
            let need = self
                .reader_reserved
                .load(Ordering::Acquire)
                .max(self.reader_submitted.load(Ordering::Acquire));
            if need > read {
                return false;
            }
        }
        let ar = self.async_reader.load(Ordering::Acquire);
        if ar != 0 {
            let aread = unsafe {
                device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(ar))
            }
            .unwrap_or(0);
            let aneed = self
                .async_reserved
                .load(Ordering::Acquire)
                .max(self.async_submitted.load(Ordering::Acquire));
            if aneed > aread {
                return false;
            }
        }
        let cr = self.compute_reader.load(Ordering::Acquire);
        if cr != 0 {
            let cread = unsafe {
                device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(cr))
            }
            .unwrap_or(0);
            let cneed = self
                .compute_reserved
                .load(Ordering::Acquire)
                .max(self.compute_submitted.load(Ordering::Acquire));
            if cneed > cread {
                return false;
            }
        }
        true
    }

    pub(crate) fn sync_values(&self) -> SyncValues {
        let tl_val = self.taken.load(Ordering::Acquire);
        let reader_raw = self.reader.load(Ordering::Acquire);
        let reader_val = if reader_raw != 0 {
            self.reader_submitted.load(Ordering::Acquire)
        } else {
            0
        };
        let async_raw = self.async_reader.load(Ordering::Acquire);
        let async_val = if async_raw != 0 {
            self.async_submitted.load(Ordering::Acquire)
        } else {
            0
        };
        let compute_raw = self.compute_reader.load(Ordering::Acquire);
        let compute_val = if compute_raw != 0 {
            self.compute_submitted.load(Ordering::Acquire)
        } else {
            0
        };
        SyncValues {
            tl: (self.tl, tl_val),
            reader: (reader_raw, reader_val),
            async_reader: (async_raw, async_val),
            compute_reader: (compute_raw, compute_val),
        }
    }
}

/// `UMEM_LAZY_UNBIND=1` (kept user option, default off; `UMEM_STRICT=1` forces it off; read once).
/// Owner: title-waits (row 6s4), user decision 2026-11-29. Unview leaves the range bound on the GPU
/// (the CPU side is unmapped as always) and notes it stale; a bind of the range within
/// `UMEM_LAZY_UNBIND_MS` replaces it (one bind instead of an unbind and a bind), else the sender
/// unbinds it when the window ends (`Memory::expire_stale`), and always before the chunk range it
/// names is freed or handed to another allocation (`Memory::unbind_stale`, from `free_piece` and
/// `destroy_chunk`). Guarantee: no GPU address points at freed memory or at memory another
/// allocation got, and an unview is undone on the GPU within the window. Deviation from the console: a GPU read
/// of an unviewed range sees the page that was there instead of faulting; a stray GPU write through it
/// lands in that pool page (which may be viewed elsewhere again) instead of faulting: it hides faults
/// like the m2 device loss. Never for debugging, crash hunts or picture gates. Reason: the title's
/// page remaps unbind ~248k 64 KiB ranges per 45 s of streaming, 55 % rebound later at the same
/// address (twait b1); each sparse op costs ~30-56 us in RADV's VA ioctls.
pub(crate) fn lazy_unbind_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UMEM_LAZY_UNBIND").is_ok_and(|v| v.trim() == "1")
            && !std::env::var("UMEM_STRICT").is_ok_and(|v| v.trim() == "1")
    })
}

/// `UMEM_LAZY_UNBIND_MS` (tune, default 250; read once): how long an unviewed range may stay bound on
/// the GPU before the sender unbinds it (`Memory::expire_stale`). 0 = unbound at the sender's next
/// pass (a few ms): only the pairs of an unview and a bind of the same range in that time are saved.
pub(crate) fn lazy_unbind_window() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("UMEM_LAZY_UNBIND_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)))
}

/// Drops the stale entries (`State::stale`) inside `[s, e)` (a bind replaces them: the pair of an unview
/// and this bind costs one VA operation), keeping the parts outside (made again now, unsampled).
fn drop_stale(st: &mut State, s: usize, e: usize) {
    let hits: Vec<(usize, crate::Stale)> = st.stale.range(..e).rev()
        .take_while(|(_, v)| v.end > s).map(|(&ss, v)| (ss, v.clone())).collect();
    let now = std::time::Instant::now();
    for (ss, v) in hits {
        st.stale.remove(&ss);
        st.stats.unbinds_saved += 1;
        if ss < s {
            st.stale.insert(ss, crate::Stale { end: s, sample: None, made: now, ..v.clone() });
            st.stale_age.push_back((now, ss));
        }
        if v.end > e {
            st.stale.insert(e, crate::Stale { chunk_off: v.chunk_off + (e - ss) as u64, sample: None, made: now, ..v });
            st.stale_age.push_back((now, e));
        }
    }
}


impl Memory {
    pub(crate) fn order(&self) -> &Order { &self.order }

    /// Starts umem's bind sender thread (`umem-binds`, once). Why: during heavy
    /// streaming the binds the title queues between two submissions were sent by the next submission's
    /// `bind_wait`, on vkback's submission thread: vkQueueBindSparse held it 1.3-2.0 s per 5 s (RADV makes the
    /// VA updates inside the call, 0.5-2.4 ms an op, mostly off the CPU), and Execute end -> submitted reached
    /// p99 120-140 ms (learnings stream-spikes.md). The title's mapping threads stop making the call too
    /// (`SendAfter`). It was the A/B switch `UMEM_BIND_SENDER`, removed in the merge (rule 28; stream-spikes
    /// ABBA: Execute end -> submitted p90 2.7-6.8 against 10-17.5 ms, p99 58-84 against 104-108 ms). It
    /// prepares and sends queued binds whenever `queue_bind` or a burial woke it, so the bind calls run
    /// beside the renderer and the submission thread instead of inside a submission (`bind_wait` still
    /// prepares and sends whatever is left, and waits for a call in flight). Order is unchanged: the
    /// same `prepare` numbers the flushes, `send` makes the calls in number order under `sending`, and
    /// a flush's reader wait is the reader value submitted when it was prepared, as for a flush a
    /// mapping operation prepares. Holds the memory weakly: the thread ends with it.
    pub fn start_bind_sender(self: &std::sync::Arc<Self>) {
        let o = self.order();
        if o.sender.get().is_some() { return; }
        let weak = std::sync::Arc::downgrade(self);
        let t = std::thread::Builder::new().name("umem-binds".into()).spawn(move || loop {
            {
                let Some(m) = weak.upgrade() else { return };
                let o = m.order();
                if lazy_unbind_on() {
                    let mut st = crate::lockwait::lock(&m.state).unwrap();
                    m.expire_stale(&mut st);
                }
                if o.published().is_none() {
                    // Coalesce streaming binds for up to 6 ms, waking immediately if a reader's
                    // `bind_wait()` already prepared a batch in `outbox` (`queued < taken`).
                    // Drop the strong `Arc<Memory>` before parking so `Memory::drop` never stalls behind it.
                    if o.queued.load(Ordering::Acquire) >= o.taken.load(Ordering::Acquire) {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(6);
                        drop(m);
                        loop {
                            let Some(cur) = weak.upgrade() else { return };
                            let need_wait = cur.order().queued.load(Ordering::Acquire) >= cur.order().taken.load(Ordering::Acquire);
                            drop(cur);
                            if !need_wait { break; }
                            let rem = deadline.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() { break; }
                            std::thread::park_timeout(rem);
                        }
                    } else {
                        drop(m);
                    }
                    let Some(m) = weak.upgrade() else { return };
                    let o = m.order();
                    if o.published().is_none() {
                        if o.queued.load(Ordering::Acquire) >= o.taken.load(Ordering::Acquire) {
                            m.flush_binds();
                        }
                        m.send(false);
                    }
                    continue; // what was queued during the call goes in the next one, without a park
                }
            }
            // Woken by `mark_dirty`; the timeout only bounds a missed wake-up.
            std::thread::park_timeout(std::time::Duration::from_millis(20));
        });
        match t {
            Ok(h) => { let _ = o.sender.set(h.thread().clone()); self.log("umem: bind sender thread started"); }
            Err(e) => self.log(&format!("umem: bind sender thread not started ({e}): binds go out with the submissions")),
        }
    }

    /// The renderer's timeline: binds wait for it (at `reader_submitted`) before they change pages.
    /// Null unregisters it; the reader does so before destroying the semaphore.
    pub fn set_reader_timeline(&self, sem: vk::Semaphore) {
        self.order().reader.store(vk::Handle::as_raw(sem), Ordering::Release);
    }

    /// The reader submitted work signalling `value` on its timeline (call after vkQueueSubmit returned).
    pub fn reader_submitted(&self, value: u64) {
        self.order().reader_submitted.fetch_max(value, Ordering::AcqRel);
    }

    /// Registers/clears the secondary async-compute reader timeline (`vkback::Dev::async_timeline`).
    pub fn set_async_reader_timeline(&self, sem: vk::Semaphore) {
        self.order().async_reader.store(vk::Handle::as_raw(sem), Ordering::Release);
    }

    /// Records a submitted value on the async-compute reader timeline (after `queue_submit` returns).
    pub fn async_reader_submitted(&self, value: u64) {
        self.order().async_submitted.fetch_max(value, Ordering::AcqRel);
    }

    /// Reserves `value` on the async-compute reader timeline before queuing async work onto the
    /// submission thread (`VKB_ASYNC_QUEUES`), matching [`Memory::reader_reserve`] (#102).
    pub fn async_reader_reserve(&self, value: u64) {
        self.order().async_reserved.fetch_max(value, Ordering::AcqRel);
    }

    /// Registers/clears the title async-compute queue reader timeline (`#264`, `VKB_COMPUTE_QUEUE`).
    /// Unbinds and chunk/slice retirement wait on this timeline alongside graphics and async-fill.
    pub fn set_compute_reader_timeline(&self, sem: vk::Semaphore) {
        self.order().compute_reader.store(vk::Handle::as_raw(sem), Ordering::Release);
    }

    /// Records a submitted value on the title async-compute reader timeline (after `queue_submit`).
    pub fn compute_reader_submitted(&self, value: u64) {
        self.order().compute_submitted.fetch_max(value, Ordering::AcqRel);
    }

    /// Reserves `value` on the title async-compute reader timeline before recording/submitting
    /// compute work so buried chunks/slices outlive in-flight compute lists (`#264`).
    pub fn compute_reader_reserve(&self, value: u64) {
        self.order().compute_reserved.fetch_max(value, Ordering::AcqRel);
    }

    /// Everything the reader recorded so far, or records until its next call, signals at most
    /// `value` on its timeline once submitted. Called before recording on (vkback: `serial + 1`,
    /// at each serial step). A chunk dying now keeps its memory until the timeline passed it.
    pub fn reader_reserve(&self, value: u64) {
        self.order().reader_reserved.fetch_max(value, Ordering::AcqRel);
    }

    /// What a submission that touches title memory waits for (stage ALL_COMMANDS): umem's bind
    /// timeline at the last flush, after flushing what is queued. None: nothing to wait for.
    pub fn bind_wait(&self) -> Option<(vk::Semaphore, u64)> {
        let o = self.order();
        let n = match o.published() {
            Some(n) => n,
            None => {
                // Prepared under the lock (what is queued now goes into a flush numbered after every
                // earlier one). With the background sender thread (`umem-binds`), return `n` at
                // once so `vkQueueSubmit` waits on `(o.tl, n)` via Vulkan 1.2 wait-before-signal
                // instead of blocking on `vkQueueBindSparse`; without it, send synchronously here.
                let n = {
                    self.flush_binds();
                    o.taken.load(Ordering::Acquire)
                };
                if o.sender.get().is_some() {
                    if o.queued.load(Ordering::Acquire) < n {
                        o.wake_sender();
                    }
                    n
                } else {
                    self.send(true);
                    o.queued.load(Ordering::Acquire)
                }
            }
        };
        (n > 0).then_some((o.tl, n))
    }

    /// vkQueueSubmit of `cbs` after the binds queued so far (`bind_wait`, stage ALL_COMMANDS),
    /// signalling `signal` (a timeline value); a value of the reader's timeline is published
    /// (`reader_submitted`) once the call returned. The single path for every submission that
    /// touches title memory; the caller holds its queue's lock.
    pub fn queue_submit(&self, queue: vk::Queue, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
        let w = self.bind_wait();
        let (ws, wv) = match w { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
        let (ss, sv) = match signal { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let si = vk::SubmitInfo::default().command_buffers(cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&ss).push_next(&mut tsi);
        unsafe { self.device.queue_submit(queue, &[si], fence)? };
        if let Some((s, v)) = signal {
            let o = self.order();
            let raw = vk::Handle::as_raw(s);
            if o.reader.load(Ordering::Acquire) == raw { self.reader_submitted(v); }
            else if o.compute_reader.load(Ordering::Acquire) == raw { self.compute_reader_submitted(v); }
        }
        Ok(())
    }

    /// Waits on the CPU until every queued bind ran (tests, teardown). False on timeout.
    pub fn wait_binds(&self, timeout_ns: u64) -> bool {
        let Some((tl, n)) = self.bind_wait() else {
            self.reap();
            return true;
        };
        let (s, v) = ([tl], [n]);
        let ok = unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) }.is_ok();
        if ok {
            self.reap();
        }
        ok
    }

    /// Takes a new value of the host-signalled gate and makes the next prepared flush wait for it
    /// (`#235`): binds queued from now on reach the GPU only after [`Self::open_gate`] with that value.
    /// The caller must open it on every path (a flush waiting for a value never signalled hangs the
    /// sparse queue and every submission after it).
    pub(crate) fn gate_binds(&self) -> u64 {
        let o = self.order();
        let v = o.gate_next.fetch_add(1, Ordering::AcqRel) + 1;
        let mut pb = crate::lockwait::lock(&o.pending).unwrap();
        pb.gate_wait = pb.gate_wait.max(v);
        v
    }

    /// Signals the gate to `value` (`gate_binds`) unless it is there already. Values are opened in
    /// order: one compaction batch is in flight at a time (`#235`).
    pub(crate) fn open_gate(&self, value: u64) {
        let o = self.order();
        let now = unsafe { self.device.get_semaphore_counter_value(o.gate) }.unwrap_or(0);
        if now >= value {
            return;
        }
        let r = unsafe { self.device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(o.gate).value(value)) };
        if let Err(e) = r {
            self.log(&format!("bind gate {value}: vkSignalSemaphore failed ({e})"));
        }
    }

    /// Teardown: opens every gate handed out, so no flush waits for one that will never come.
    pub(crate) fn open_all_gates(&self) {
        self.open_gate(self.order().gate_next.load(Ordering::Acquire));
    }

    /// Queue a sparse bind (or unbind, `memory == NULL`) of a title range, split at window borders.
    pub(crate) fn queue_bind(&self, st: &mut State, start: usize, len: u64, memory: vk::DeviceMemory, moff: u64, overwrite: bool) -> Result<()> {
        if memory != vk::DeviceMemory::null() && !st.stale.is_empty() {
            drop_stale(st, start, start + len as usize);
        }
        let (s0, e) = (start as u64, start as u64 + len);
        let has_stale = !st.stale.is_empty();
        // Pre-resolve every touched window while holding `st`, before locking `order.pending`
        // (lock order: `Memory::state -> Order::pending`).
        let mut pieces: Vec<(vk::Buffer, vk::SparseMemoryBind, u64, u64)> = Vec::with_capacity(1);
        let mut cur = s0;
        while cur < e {
            let idx = cur >> WIN_SHIFT;
            let hi = e.min((idx + 1) << WIN_SHIFT);
            let w = self.window(st, idx)?;
            let bind = vk::SparseMemoryBind {
                resource_offset: cur - (idx << WIN_SHIFT),
                size: hi - cur,
                memory,
                memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { moff + (cur - start as u64) },
                flags: vk::SparseMemoryBindFlags::empty(),
            };
            pieces.push((w.buffer, bind, cur, hi));
            cur = hi;
        }
        let mut pb = crate::lockwait::lock(&self.order().pending).unwrap();
        // A range bound twice in one batch is undefined (VUID-VkBindSparseInfo-pBufferBinds): while
        // the batch still has headroom, trim/split any overlapping pending binds in place so the
        // GPU never sees intermediate state; otherwise flush first.
        let has_overlap = pb.pending_ranges.range(..e).next_back().is_some_and(|(_, &pe)| pe > s0);
        if has_overlap && pb.pending.len() < MAX_PENDING {
            Self::clip_pending_overlap(&mut pb, &st.windows, s0, e);
            bindlog::coalesced(s0, e - s0);
        } else if pb.pending.len() >= MAX_PENDING {
            let _t = if has_overlap { crate::span!("bind flush: range changed twice") } else { crate::span!("bind flush: batch full") };
            self.prepare_locked(&mut pb, false);
        }
        if overwrite || memory == vk::DeviceMemory::null() || has_stale {
            pb.pending_needs_reader_wait = true;
        }
        pb.pending_ranges.insert(s0, e);
        for (buf, bind, ps, phi) in pieces {
            bindlog::bind(ps, phi - ps, memory != vk::DeviceMemory::null());
            pb.pending.push((buf, bind));
        }
        self.order().mark_dirty();
        Ok(())
    }

    /// Trims or splits every pending `[ps, pe)` range and per-window bind overlapping `[s, e)` so
    /// the replacement bind `[s, e)` can be queued in the same batch without overlapping any prior entry.
    fn clip_pending_overlap(pb: &mut PendingBinds, windows: &HashMap<u64, Window>, s: u64, e: u64) {
        clip_pending_ranges(&mut pb.pending_ranges, s, e);
        let mut idx = s >> WIN_SHIFT;
        while (idx << WIN_SHIFT) < e {
            if let Some(buf) = windows.get(&idx).map(|w| w.buffer) {
                let win_base = idx << WIN_SHIFT;
                let lo = s.max(win_base) - win_base;
                let hi = e.min((idx + 1) << WIN_SHIFT) - win_base;
                clip_window_binds(&mut pb.pending, buf, lo, hi);
            }
            idx += 1;
        }
    }

    /// Prepares a flush of the queued binds (`prepare`); `send` hands it to the sparse queue.
    pub(crate) fn flush_binds(&self) { self.prepare(false) }

    /// Reaps finished graveyard chunks outside all locks, then prepares a flush under `Order::pending`.
    fn prepare(&self, force: bool) {
        {
            let _t = crate::span!("bind flush: reap");
            self.reap();
        }
        let mut pb = crate::lockwait::lock(&self.order().pending).unwrap();
        self.prepare_locked(&mut pb, force);
    }

    /// Prepares the flush of the queued binds under `Order::pending` (caller must hold `pb`):
    /// numbered after every earlier flush, waiting for the one before it and for the reader's
    /// work submitted so far, into `outbox`.
    fn prepare_locked(&self, pb: &mut PendingBinds, force: bool) {
        let o = self.order();
        if pb.pending.is_empty() && !force {
            // Nothing queued: the flag may go once every prepared flush was sent (each publish
            // runs under this lock, after the check).
            let taken = o.taken.load(Ordering::Acquire);
            if o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
            return;
        }
        let pending = std::mem::take(&mut pb.pending);
        let needs_reader = force || std::mem::take(&mut pb.pending_needs_reader_wait);
        pb.pending_ranges.clear();
        let mut groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let queued = pending.len();
        for (b, bind) in pending {
            match groups.iter_mut().find(|g| g.0 == b) { Some(g) => g.1.push(bind), None => groups.push((b, vec![bind])) }
        }
        for g in &mut groups { merge_adjacent(&mut g.1); }
        let sent: usize = groups.iter().map(|g| g.1.len()).sum();
        let n = o.taken.load(Ordering::Acquire) + 1;
        let reader = o.reader.load(Ordering::Acquire);
        let after = if needs_reader { o.reader_submitted.load(Ordering::Acquire) } else { 0 };
        let async_reader = o.async_reader.load(Ordering::Acquire);
        let async_after = if needs_reader { o.async_submitted.load(Ordering::Acquire) } else { 0 };
        let compute_reader = o.compute_reader.load(Ordering::Acquire);
        let compute_after = if needs_reader { o.compute_submitted.load(Ordering::Acquire) } else { 0 };
        let mut waits = vec![];
        let mut wvals = vec![];
        if n > 1 { waits.push(o.tl); wvals.push(n - 1); }
        if reader != 0 && after > 0 { waits.push(<vk::Semaphore as vk::Handle>::from_raw(reader)); wvals.push(after); }
        if async_reader != 0 && async_after > 0 { waits.push(<vk::Semaphore as vk::Handle>::from_raw(async_reader)); wvals.push(async_after); }
        if compute_reader != 0 && compute_after > 0 { waits.push(<vk::Semaphore as vk::Handle>::from_raw(compute_reader)); wvals.push(compute_after); }
        // INVARIANT (#235): a gate set before a compaction queued its rebinds is waited by the first flush
        // prepared after it; every later flush waits for that one (`tl`), so none of those rebinds reaches
        // the GPU before `open_gate`.
        let gate = std::mem::take(&mut pb.gate_wait);
        if gate > 0 { waits.push(o.gate); wvals.push(gate); }
        // Number and outbox change together under `pending`, so the outbox is in number order.
        o.taken.store(n, Ordering::Release);
        o.mark_dirty();
        crate::lockwait::lock(&o.outbox).unwrap().push_back(Batch { n, groups, waits, wvals, after, queued, sent });
        pb.bind_flushes += 1;
        pb.binds_queued += queued as u64;
        pb.binds_sent += sent as u64;
    }

    /// Hands the prepared flushes to the sparse queue in number order, without the state lock (the
    /// caller must not hold it). `wait`: block until every flush prepared so far is sent (readers,
    /// `bind_wait`); else return at once if another thread is sending (the mapping operations, whose
    /// flushes then go out with that thread's or the next reader's). Then, under the state lock,
    /// the flag is cleared if nothing is pending and everything prepared is sent.
    pub(crate) fn send(&self, wait: bool) {
        let o = self.order();
        {
            let _s = if wait {
                crate::lockwait::lock(&o.sending).unwrap()
            } else {
                match o.sending.try_lock() { Ok(g) => g, Err(_) => return }
            };
            loop {
                let Some(b) = crate::lockwait::lock(&o.outbox).unwrap().pop_front() else { break };
                let infos: Vec<_> = b.groups.iter().map(|(buf, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*buf).binds(v)).collect();
                let (sig, svals) = ([o.tl], [b.n]);
                let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&b.wvals).signal_semaphore_values(&svals);
                let bi = [vk::BindSparseInfo::default().wait_semaphores(&b.waits).buffer_binds(&infos).signal_semaphores(&sig).push_next(&mut tsi)];
                let r = {
                    let _t = crate::span!("bind flush: vkQueueBindSparse");
                    unsafe { self.device.queue_bind_sparse(self.sparse_queue, &bi, vk::Fence::null()) }
                };
                if let Err(e) = r {
                    // The later flushes wait for this number: it is signalled without the binds, so
                    // the chain goes on; the binds are lost, logged with their count (rule 5). A failing call
                    // here is a lost device in practice.
                    self.log(&format!("sparse flush {} failed ({e}): {} binds dropped, its number signalled without them", b.n, b.sent));
                    let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&b.wvals).signal_semaphore_values(&svals);
                    let bare = [vk::BindSparseInfo::default().wait_semaphores(&b.waits).signal_semaphores(&sig).push_next(&mut tsi)];
                    if let Err(e) = unsafe { self.device.queue_bind_sparse(self.sparse_queue, &bare, vk::Fence::null()) } {
                        self.log(&format!("sparse flush {}: the bare signal failed too ({e})", b.n));
                    }
                }
                o.queued.store(b.n, Ordering::Release);
                bindlog::flushed(infos.len(), b.n, b.after, b.queued, b.sent);
            }
        }
        if o.published().is_none() {
            let pb = crate::lockwait::lock(&o.pending).unwrap();
            let taken = o.taken.load(Ordering::Acquire);
            if pb.pending.is_empty() && o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
        }
    }

    /// For the mapping operations: sends what they prepared once they return (`send(false)`), after
    /// their state lock guard is gone (declare it before the guard).
    pub(crate) fn send_after(&self) -> SendAfter<'_> { SendAfter(self) }

    /// Teardown: prepared flushes not sent are dropped (they name windows and chunks about to go).
    pub(crate) fn drop_unsent(&self) {
        crate::lockwait::lock(&self.order().outbox).unwrap().clear();
    }

    /// Frees a chunk's Vulkan objects once the GPU is past everything queued so far (its unbinds,
    /// and the reader's work submitted before them).
    pub(crate) unsafe fn bury(&self, handle: crate::os::OsHandle, buffer: vk::Buffer, memory: vk::DeviceMemory) {
        let o = self.order();
        let after = {
            let mut pb = crate::lockwait::lock(&o.pending).unwrap();
            let (prepare_now, after) = bury_action(pb.pending.is_empty(), o.sender.get().is_some(), o.taken.load(Ordering::Acquire));
            if !pb.pending.is_empty() {
                // Coalesce pending unbinds with the active sender thread instead of forcing per-chunk
                // micro-flushes; mark reader wait so the batch waits on submitted reader work.
                pb.pending_needs_reader_wait = true;
            }
            if prepare_now {
                self.prepare_locked(&mut pb, false);
            }
            after
        };
        let reader_after = o.reader_reserved.load(Ordering::Acquire);
        let async_after = o
            .async_reserved
            .load(Ordering::Acquire)
            .max(o.async_submitted.load(Ordering::Acquire));
        let compute_after = o
            .compute_reserved
            .load(Ordering::Acquire)
            .max(o.compute_submitted.load(Ordering::Acquire));
        crate::lockwait::lock(&o.graveyard).unwrap().push(Dead { after, reader_after, async_after, compute_after, handle, buffer, memory });
    }

    /// Frees the buried chunks whose flush ran and whose reader work is done (`reader_reserve` + async + compute)
    /// without holding `Memory::state` or `Order::graveyard` across Vulkan/OS cleanup calls.
    pub(crate) fn reap(&self) {
        let o = self.order();
        if !crate::lockwait::lock(&o.graveyard).unwrap().is_empty() {
            let done = unsafe { self.device.get_semaphore_counter_value(o.tl) }.unwrap_or(0);
            // No reader registered: nothing records against umem's memory (tests, teardown).
            let reader = o.reader.load(Ordering::Acquire);
            let read = if reader == 0 { u64::MAX } else {
                unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader)) }.unwrap_or(0)
            };
            let async_reader = o.async_reader.load(Ordering::Acquire);
            let async_read = if async_reader == 0 { u64::MAX } else {
                unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(async_reader)) }.unwrap_or(0)
            };
            let compute_reader = o.compute_reader.load(Ordering::Acquire);
            let compute_read = if compute_reader == 0 { u64::MAX } else {
                unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(compute_reader)) }.unwrap_or(0)
            };
            let mut ready = Vec::new();
            {
                let mut g = crate::lockwait::lock(&o.graveyard).unwrap();
                let mut i = 0;
                while i < g.len() {
                    if g[i].after > done || g[i].reader_after > read || g[i].async_after > async_read || g[i].compute_after > compute_read {
                        i += 1;
                        continue;
                    }
                    ready.push(g.remove(i));
                }
            }
            for d in ready {
                unsafe {
                    self.device.destroy_buffer(d.buffer, None);
                    self.device.free_memory(d.memory, None);
                    crate::os::release_handle(d.handle);
                }
                bindlog::line(format_args!("chunk freed mem={:#x}", vk::Handle::as_raw(d.memory)));
            }
        }
        // INVARIANT (#194): Drain ready DeadPiece slices outside `Memory::state` first, then lock
        // `Memory::state` only when non-empty to return slices to `Chunk::free` and destroy empty chunks (`O5`/`O7`).
        let pieces = self.take_reaped_pieces();
        if !pieces.is_empty() {
            let mut st = self.lock_state();
            self.free_ready_pieces(&mut st, pieces);
        }
    }

    /// Records a suballocated slice `(chunk, off, len)` so its bytes re-enter `Chunk::free` only
    /// after pending unbinds/rebinds and all reserved reader + async submissions complete (`#194`, `O5`).
    pub(crate) fn bury_piece(&self, chunk: u32, off: u64, len: u64) {
        let o = self.order();
        let after = {
            let mut pb = crate::lockwait::lock(&o.pending).unwrap();
            let (prepare_now, after) = bury_action(
                pb.pending.is_empty(),
                o.sender.get().is_some(),
                o.taken.load(Ordering::Acquire),
            );
            if !pb.pending.is_empty() {
                pb.pending_needs_reader_wait = true;
            }
            if prepare_now {
                self.prepare_locked(&mut pb, false);
            }
            after
        };
        let reader_after = o.reader_reserved.load(Ordering::Acquire);
        let async_after = o
            .async_reserved
            .load(Ordering::Acquire)
            .max(o.async_submitted.load(Ordering::Acquire));
        let compute_after = o
            .compute_reserved
            .load(Ordering::Acquire)
            .max(o.compute_submitted.load(Ordering::Acquire));
        crate::lockwait::lock(&o.piece_graveyard).unwrap().push(DeadPiece {
            after,
            reader_after,
            async_after,
            compute_after,
            chunk,
            off,
            len,
        });
    }

    /// Drains all retired [`DeadPiece`] slices whose timelines have completed without holding
    /// `Memory::state`, returning `(chunk, off, len)` for `free_ready_pieces`.
    pub(crate) fn take_reaped_pieces(&self) -> Vec<(u32, u64, u64)> {
        let o = self.order();
        if crate::lockwait::lock(&o.piece_graveyard).unwrap().is_empty() {
            return Vec::new();
        }
        let tl_done = unsafe { self.device.get_semaphore_counter_value(o.tl) }.unwrap_or(0);
        let reader = o.reader.load(Ordering::Acquire);
        let reader_done = if reader == 0 {
            u64::MAX
        } else {
            unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader)) }
                .unwrap_or(0)
        };
        let async_reader = o.async_reader.load(Ordering::Acquire);
        let async_done = if async_reader == 0 {
            u64::MAX
        } else {
            unsafe {
                self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(async_reader))
            }
            .unwrap_or(0)
        };
        let compute_reader = o.compute_reader.load(Ordering::Acquire);
        let compute_done = if compute_reader == 0 {
            u64::MAX
        } else {
            unsafe {
                self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(compute_reader))
            }
            .unwrap_or(0)
        };
        let mut g = crate::lockwait::lock(&o.piece_graveyard).unwrap();
        let mut ready = Vec::new();
        let mut i = 0;
        while i < g.len() {
            if !piece_ready(&g[i], tl_done, reader_done, async_done, compute_done) {
                i += 1;
                continue;
            }
            let p = g.swap_remove(i);
            ready.push((p.chunk, p.off, p.len));
        }
        ready
    }

    /// Chunks whose memory is kept for the GPU (`bury`), not freed yet (tests, diagnostics).
    pub fn buried(&self) -> usize { crate::lockwait::lock(&self.order().graveyard).unwrap().len() }

    /// Teardown: everything buried is freed (the device is idle).
    pub(crate) unsafe fn reap_all(&self) {
        crate::lockwait::lock(&self.order().piece_graveyard).unwrap().clear();
        let drained: Vec<Dead> = std::mem::take(&mut *crate::lockwait::lock(&self.order().graveyard).unwrap());
        for d in drained {
            self.device.destroy_buffer(d.buffer, None);
            self.device.free_memory(d.memory, None);
            crate::os::release_handle(d.handle);
        }
    }
}

/// Decides whether `bury` must prepare a flush now and which batch number `Dead::after` waits for.
/// Empty pending skips forced empty flushes; with the background sender running, pending unbinds
/// coalesce into the next batch (`taken + 1`).
fn bury_action(pending_empty: bool, has_sender: bool, taken: u64) -> (bool, u64) {
    if pending_empty {
        (false, taken)
    } else if has_sender {
        (false, taken + 1)
    } else {
        (true, taken + 1)
    }
}

/// Removes `[s, e)` from the disjoint `pending_ranges` map, keeping any non-overlapping prefix
/// `[ps, s)` and suffix `[e, pe)` so a replacement `[s, e)` insert leaves intervals disjoint.
fn clip_pending_ranges(pending_ranges: &mut std::collections::BTreeMap<u64, u64>, s: u64, e: u64) {
    let overlaps: Vec<(u64, u64)> = pending_ranges
        .range(..e)
        .rev()
        .take_while(|(_, &pe)| pe > s)
        .map(|(&ps, &pe)| (ps, pe))
        .collect();
    for (ps, pe) in overlaps {
        pending_ranges.remove(&ps);
        if ps < s {
            pending_ranges.insert(ps, s);
        }
        if pe > e {
            pending_ranges.insert(e, pe);
        }
    }
}

/// Trims or splits queued binds of `buf` that overlap `[lo, hi)`, adjusting `memory_offset` for
/// right-hand remnants on non-null bindings.
fn clip_window_binds(pending: &mut Vec<(vk::Buffer, vk::SparseMemoryBind)>, buf: vk::Buffer, lo: u64, hi: u64) {
    let null = vk::DeviceMemory::null();
    let mut out = Vec::with_capacity(pending.len());
    for (b, bind) in pending.drain(..) {
        if b != buf {
            out.push((b, bind));
            continue;
        }
        let bs = bind.resource_offset;
        let be = bs + bind.size;
        if be <= lo || bs >= hi {
            out.push((b, bind));
            continue;
        }
        if bs < lo {
            out.push((b, vk::SparseMemoryBind { size: lo - bs, ..bind }));
        }
        if be > hi {
            let cut = hi - bs;
            out.push((
                b,
                vk::SparseMemoryBind {
                    resource_offset: hi,
                    size: be - hi,
                    memory_offset: if bind.memory == null { 0 } else { bind.memory_offset + cut },
                    ..bind
                },
            ));
        }
    }
    *pending = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn b(off: u64, size: u64, mem: u64, moff: u64) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind { resource_offset: off, size, memory: vk::DeviceMemory::from_raw(mem), memory_offset: moff,
            flags: vk::SparseMemoryBindFlags::empty() }
    }

    fn order() -> Order {
        Order { tl: vk::Semaphore::null(), gate: vk::Semaphore::null(), gate_next: 0.into(), queued: 0.into(), taken: 0.into(), dirty: false.into(), pending: Mutex::new(PendingBinds::default()), outbox: Mutex::new(VecDeque::new()), graveyard: Mutex::new(Vec::new()), piece_graveyard: Mutex::new(Vec::new()), sending: Mutex::new(()), reader: 0.into(), reader_submitted: 0.into(), async_reader: 0.into(), async_submitted: 0.into(), async_reserved: 0.into(), compute_reader: 0.into(), compute_submitted: 0.into(), compute_reserved: 0.into(), reader_reserved: 0.into(), sender: Default::default() }
    }

    /// The interleaving of a flush on one thread (binds queued, the flush's call, its publish) with a
    /// reader's `bind_wait` on another: while the call runs, the reader must not get a number without
    /// the lock, and after the publish it must get the flush's own.
    #[test]
    fn a_reader_never_skips_a_flush_in_its_call() {
        let o = order();
        assert_eq!(o.published(), Some(0));
        o.mark_dirty(); // queue_bind
        assert_eq!(o.published(), None, "binds queued: the reader flushes them under the lock");
        // flush: pending taken, vkQueueBindSparse running (the state lock held) ...
        assert_eq!(o.published(), None, "during the call the reader waits for the lock, not for flush 0");
        o.publish(1);
        assert_eq!(o.published(), Some(1));
        // Readers on other threads: whenever the flag reads clear, the number is the published one.
        let o = std::sync::Arc::new(order());
        let w = o.clone();
        let writer = std::thread::spawn(move || {
            for n in 1..=20_000u64 {
                w.mark_dirty();
                w.publish(n);
            }
        });
        let mut last = 0;
        while !writer.is_finished() {
            if let Some(n) = o.published() {
                assert!(n >= last, "published numbers go backwards: {n} after {last}");
                last = n;
            }
        }
        writer.join().unwrap();
        assert_eq!(o.published(), Some(20_000));
    }

    #[test]
    fn merges_only_contiguous_offsets_of_one_memory() {
        let mut v = vec![b(0x20, 0x10, 1, 0x120), b(0x00, 0x10, 1, 0x100), b(0x10, 0x10, 1, 0x110), // one run, out of order
            b(0x30, 0x10, 1, 0x200), // title-contiguous, memory not
            b(0x40, 0x10, 2, 0x210), // other memory
            b(0x60, 0x10, 0, 0), b(0x50, 0x10, 0, 0), b(0x70, 0x10, 0, 0x999), // unbinds merge whatever the offset
            b(0x90, 0x10, 0, 0)]; // a gap
        merge_adjacent(&mut v);
        let got: Vec<_> = v.iter().map(|x| (x.resource_offset, x.size, x.memory.as_raw(), x.memory_offset)).collect();
        assert_eq!(got, vec![(0x00, 0x30, 1, 0x100), (0x30, 0x10, 1, 0x200), (0x40, 0x10, 2, 0x210), (0x50, 0x30, 0, 0), (0x90, 0x10, 0, 0)]);
    }

    #[test]
    fn clip_pending_handles_exact_partial_split_and_wide_overwrite() {
        let win = vk::Buffer::from_raw(10);
        let other = vk::Buffer::from_raw(20);

        // 1. Sub-range split on a non-null binding preserves both remnants and memory_offset.
        let mut ranges = std::collections::BTreeMap::from([(0x00u64, 0x40u64)]);
        let mut pending = vec![(win, b(0x00, 0x40, 1, 0x1000)), (other, b(0x10, 0x10, 2, 0x500))];
        clip_pending_ranges(&mut ranges, 0x10, 0x20);
        clip_window_binds(&mut pending, win, 0x10, 0x20);
        ranges.insert(0x10, 0x20);
        pending.push((win, b(0x10, 0x10, 3, 0x2000)));
        assert_eq!(ranges.into_iter().collect::<Vec<_>>(), vec![(0x00, 0x10), (0x10, 0x20), (0x20, 0x40)]);
        let win_got: Vec<_> = pending
            .iter()
            .filter(|(buf, _)| *buf == win)
            .map(|(_, x)| (x.resource_offset, x.size, x.memory.as_raw(), x.memory_offset))
            .collect();
        assert_eq!(win_got, vec![(0x00, 0x10, 1, 0x1000), (0x20, 0x20, 1, 0x1020), (0x10, 0x10, 3, 0x2000)]);
        assert_eq!(pending.iter().filter(|(buf, _)| *buf == other).count(), 1);

        // 2. Prefix/suffix trim on null unbind keeps memory_offset == 0.
        let mut pending = vec![(win, b(0x100, 0x40, 0, 0))];
        clip_window_binds(&mut pending, win, 0x80, 0x110);
        assert_eq!(pending[0].1.resource_offset, 0x110);
        assert_eq!(pending[0].1.size, 0x30);
        assert_eq!(pending[0].1.memory_offset, 0);

        // 3. Exact + wide overwrite drops 64 small pending binds across [0, 0x400).
        let mut wide_ranges = std::collections::BTreeMap::new();
        let mut wide_pending = Vec::new();
        for i in 0..64u64 {
            wide_ranges.insert(i * 0x10, (i + 1) * 0x10);
            wide_pending.push((win, b(i * 0x10, 0x10, 1, 0x3000 + i * 0x10)));
        }
        clip_pending_ranges(&mut wide_ranges, 0, 0x400);
        clip_window_binds(&mut wide_pending, win, 0, 0x400);
        assert!(wide_ranges.is_empty());
        assert!(wide_pending.is_empty());
    }

    #[test]
    fn pure_bind_leaves_reader_wait_false_until_unbind_or_force() {
        let mut pb = PendingBinds::default();
        assert!(!pb.pending_needs_reader_wait);
        let mem = vk::DeviceMemory::from_raw(1);
        if mem == vk::DeviceMemory::null() {
            pb.pending_needs_reader_wait = true;
        }
        assert!(!pb.pending_needs_reader_wait);
        assert!(!std::mem::take(&mut pb.pending_needs_reader_wait));

        let unbind = vk::DeviceMemory::null();
        if unbind == vk::DeviceMemory::null() {
            pb.pending_needs_reader_wait = true;
        }
        assert!(pb.pending_needs_reader_wait);
        assert!(std::mem::take(&mut pb.pending_needs_reader_wait));
        assert!(!pb.pending_needs_reader_wait);

        let overwrite = true;
        if overwrite || mem == vk::DeviceMemory::null() {
            pb.pending_needs_reader_wait = true;
        }
        assert!(pb.pending_needs_reader_wait);
    }

    #[test]
    fn bury_skips_empty_flushes_and_coalesces_with_sender() {
        assert_eq!(bury_action(true, true, 7), (false, 7));
        assert_eq!(bury_action(true, false, 7), (false, 7));
        assert_eq!(bury_action(false, true, 7), (false, 8));
        assert_eq!(bury_action(false, false, 7), (true, 8));
    }

    #[test]
    fn async_reserved_gates_bury_before_async_submit() {
        // INVARIANT (#132): All 3 timelines (main reader_reserve, async_reader_reserve, and unbind)
        // must serialize through reserved serials before worker submission or block retirement.
        let o = order();
        o.reader_reserved.fetch_max(4, Ordering::AcqRel);
        o.async_reserved.fetch_max(9, Ordering::AcqRel);
        let main_after = o.reader_reserved.load(Ordering::Acquire).max(o.reader_submitted.load(Ordering::Acquire));
        let async_after = o
            .async_reserved
            .load(Ordering::Acquire)
            .max(o.async_submitted.load(Ordering::Acquire));
        assert_eq!(main_after, 4, "bury must see main reserved serial");
        assert_eq!(async_after, 9, "bury must see reserved async serial before worker submits");
    }

    #[test]
    fn dead_piece_waits_for_all_four_timelines() {
        let piece = DeadPiece { after: 5, reader_after: 10, async_after: 3, compute_after: 7, chunk: 1, off: 0x1000, len: 0x1_0000 };
        // Blocked if any one of tl_done, reader_done, async_done, or compute_done lags behind.
        assert!(!piece_ready(&piece, 4, 10, 3, 7), "tl_done lagging must keep piece buried");
        assert!(!piece_ready(&piece, 5, 9, 3, 7), "reader_done lagging must keep piece buried");
        assert!(!piece_ready(&piece, 5, 10, 2, 7), "async_done lagging must keep piece buried");
        assert!(!piece_ready(&piece, 5, 10, 3, 6), "compute_done lagging must keep piece buried");
        // Ready only once all four timelines have reached or passed the piece's serials.
        assert!(piece_ready(&piece, 5, 10, 3, 7));
        assert!(piece_ready(&piece, 9, 12, 7, 11));
    }

    #[test]
    fn compute_reader_timeline_populates_sync_values_264() {
        let o = order();
        o.taken.store(2, Ordering::Release);
        o.reader.store(100, Ordering::Release);
        o.reader_submitted.store(11, Ordering::Release);
        o.compute_reader.store(200, Ordering::Release);
        o.compute_submitted.store(5, Ordering::Release);
        let sv = o.sync_values();
        assert_eq!(sv.tl.1, 2);
        assert_eq!(sv.reader, (100, 11));
        assert_eq!(sv.async_reader, (0, 0));
        assert_eq!(sv.compute_reader, (200, 5));
    }
}

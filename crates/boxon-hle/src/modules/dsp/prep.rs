//! Impulse-response preparation off the title's threads (#219, U27).
//!
//! Why: a title's convolution IR lives in title memory that `umem` places in VRAM or
//! write-combined GTT (every IR of the `series-x` `outside` run: `cpu_read_slow=true`), where a
//! CPU read runs at `1.2-12.6 MB/s` (measured live: `40-690 ms` per 0.6-0.8 MB pass, all user
//! CPU time, no kernel time, so neither a lock wait nor page faults). Reading it in place on the
//! activating thread, as the layout probe's scan did (about ten passes) plus the decode's own
//! pass, held the title's audio thread for `6-15 s` per activation; the title stopped
//! presenting and later crashed. The same work on an owned copy costs under 1.5 ms.
//!
//! Ownership and threading:
//! * `XDspActivate` (the title's thread) only builds a [`Job`] (the IR's address and shape) and
//!   an [`Arc<Handoff>`], pushes the job onto the process-wide bounded FIFO ([`MAX_QUEUED`]) and
//!   returns. It never reads the IR.
//! * One worker thread (`boxon-xdsp-ir`, started at the first convolution activation) pops jobs
//!   in order and runs [`run`]: one copy of the IR out of title memory in [`CHUNK_FLOATS`] chunks
//!   (fault-safe on Windows: a page the title has unmapped or freed fails the read instead of
//!   faulting), the layout probe's summary and the partition decode on that owned copy, then the
//!   [`Convolver`] is published in the hand-off slot.
//! * `XDspSubmitCommand` (the stream's submitter) checks the hand-off with one atomic load per
//!   block until it is published, then takes the engine with `try_lock` (never waits) and
//!   convolves from that block on. Until then the stream is dry: its wet output is silence, the
//!   title's input is not read, and the ticket completes inline exactly as for any block.
//! * `XDspDeactivate` (any title thread) marks the hand-off cancelled and never waits; the worker
//!   skips a cancelled job, stops copying a cancelled one at the next chunk, and drops a result
//!   that arrives after cancellation.
//!
//! Bounds: the queue holds at most [`MAX_QUEUED`] jobs (a connection allows 256 streams); a job
//! that does not fit leaves its stream dry with a guard line, it never blocks or grows the queue.
//! A full queue first drops its cancelled jobs (streams already deactivated), so activate /
//! deactivate churn behind one slow copy cannot keep a live stream out. A panic in a preparation
//! fails that stream's hand-off ([`run_caught`]); the worker goes on with the next job.
//! The title's thread holds the queue lock only for an O(1) push; the worker holds it only for an
//! O(1) pop. One job's owned copy (at most `MAX_IR_FLOATS` floats) exists at a time.
//!
//! Drift probe (U27, read-only; no behaviour change): the worker copies the IR up to
//! `handoff_us` after activation, so a title that frees or rewrites it in between would get a
//! reverb from whatever is there. `XDspActivate` therefore keeps the first and last
//! [`EDGE_BYTES`] bytes of the IR ([`Edges`], two fault-safe reads, never retried; a failed read
//! is "unknown"), and the worker compares them with the same bytes of its copy ([`drift`]) and
//! appends `ir_drift=same|changed|unknown` and the activation-to-copy delay to the IR summary
//! line. `changed` still uses the copy.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::conv::{Convolver, Ir, IrLayout};
use super::fft::RealFft;
use super::{SAMPLE_RATE, probe};

/// Jobs the worker's FIFO holds at most: one per stream activation not yet prepared.
pub const MAX_QUEUED: usize = 256;
/// Floats the worker copies out of title memory between two cancellation checks (64 KiB).
pub const CHUNK_FLOATS: usize = 16 << 10;

/// Bytes of the IR's start and of its end kept at activation for the drift probe.
pub const EDGE_BYTES: usize = 16;

const PENDING: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;

/// The meeting point of one stream and its preparation.
///
/// INVARIANT (#219): the worker stores the engine in `slot`, releases the lock, and only then
/// stores `READY` (release); the submitter takes it only after loading `READY` (acquire), with
/// `try_lock`, so it never waits on the worker and never sees a half-built engine. Asserted by
/// `tests::activation_returns_before_preparation_and_blocks_stay_dry_until_the_handoff`.
pub struct Handoff {
    state: AtomicU8,
    cancelled: AtomicBool,
    slot: Mutex<Option<Box<Convolver>>>,
    /// When `XDspActivate` queued the job.
    pub queued_at: Instant,
}

impl Handoff {
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(PENDING),
            cancelled: AtomicBool::new(false),
            slot: Mutex::new(None),
            queued_at: Instant::now(),
        }
    }

    /// The stream no longer wants the engine (deactivated). Never waits.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Whether preparation ended without an engine: the stream stays dry.
    pub fn failed(&self) -> bool {
        self.state.load(Ordering::Acquire) == FAILED
    }

    /// The published engine, once: `None` while it is not ready (or already taken). Never waits.
    pub fn take(&self) -> Option<Box<Convolver>> {
        if self.state.load(Ordering::Acquire) != READY {
            return None;
        }
        self.slot.try_lock().ok()?.take()
    }

    /// Publishes `conv` unless the stream was deactivated meanwhile (then it is dropped).
    pub(super) fn publish(&self, conv: Box<Convolver>) -> bool {
        {
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if self.cancelled() {
                return false;
            }
            *slot = Some(conv);
        }
        self.state.store(READY, Ordering::Release);
        true
    }

    /// Ends a pending preparation without an engine; a published one stays published.
    pub(super) fn fail(&self) {
        let _ = self
            .state
            .compare_exchange(PENDING, FAILED, Ordering::Release, Ordering::Relaxed);
    }
}

impl Default for Handoff {
    fn default() -> Self {
        Self::new()
    }
}

/// The first and last [`EDGE_BYTES`] bytes of a title's IR as `XDspActivate` saw them (fewer when
/// the IR is shorter; both ends then overlap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edges {
    len: usize,
    first: [u8; EDGE_BYTES],
    last: [u8; EDGE_BYTES],
}

/// Whether the IR's edges at the worker's copy equal the activation-time ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drift {
    Same,
    Changed,
    /// An edge read failed at activation (nothing to compare with).
    Unknown,
}

impl Drift {
    pub fn name(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Changed => "changed",
            Self::Unknown => "unknown",
        }
    }
}

/// The IR's edges, read with `read` (`(address, destination) -> readable`); `None` if either
/// read fails. Two reads of at most [`EDGE_BYTES`], never retried, never waiting.
pub(super) fn snapshot_with(ir: usize, ir_floats: usize, mut read: impl FnMut(usize, &mut [u8]) -> bool) -> Option<Box<Edges>> {
    let len = EDGE_BYTES.min(ir_floats * 4);
    let mut edges = Box::new(Edges {
        len,
        first: [0; EDGE_BYTES],
        last: [0; EDGE_BYTES],
    });
    let end = ir + ir_floats * 4;
    (read(ir, &mut edges.first[..len]) && read(end - len, &mut edges.last[..len])).then_some(edges)
}

/// The IR's edges now: `XDspActivate`'s whole cost of the drift probe (two tiny reads out of
/// memory the CPU reads slowly, microseconds). Never faults; `None` if a read fails.
pub fn snapshot(ir: usize, ir_floats: usize) -> Option<Box<Edges>> {
    snapshot_with(ir, ir_floats, read_title)
}

/// Compares the activation-time `edges` with the same bytes of the worker's `copy`.
pub fn drift(edges: Option<&Edges>, copy: &[f32]) -> Drift {
    let Some(e) = edges else {
        return Drift::Unknown;
    };
    let bytes = |i: usize| copy[i / 4].to_ne_bytes()[i % 4];
    let end = copy.len() * 4;
    let same = (0..e.len).all(|i| bytes(i) == e.first[i] && bytes(end - e.len + i) == e.last[i]);
    if same { Drift::Same } else { Drift::Changed }
}

/// The drift fields appended to the IR summary line: `ir_drift=` and the delay in ms from
/// `XDspActivate` to the end of the worker's copy.
pub fn drift_fields(d: Drift, delay: Duration) -> String {
    format!("ir_drift={} drift_delay_ms={}", d.name(), delay.as_millis())
}

/// What the worker needs to prepare one stream's engine.
pub struct Job {
    /// Address of the title's IR (`ir_floats` floats).
    pub ir: usize,
    pub ir_floats: usize,
    pub ir_channels: usize,
    pub frames: usize,
    pub channels: usize,
    pub layout: IrLayout,
    pub desc: probe::Desc,
    /// The IR's edges at activation (`None`: unknown, or not taken for a repeated descriptor).
    pub edges: Option<Box<Edges>>,
    /// Time `XDspActivate` spent reading them.
    pub edge_us: u64,
    pub handoff: Arc<Handoff>,
}

/// A bounded FIFO of jobs.
pub struct Queue {
    jobs: Mutex<VecDeque<Job>>,
    wake: Condvar,
    capacity: usize,
}

impl Queue {
    pub fn new(capacity: usize) -> Self {
        Self {
            jobs: Mutex::new(VecDeque::with_capacity(capacity)),
            wake: Condvar::new(),
            capacity,
        }
    }

    /// Queues `job`; gives it back when the queue is full of jobs still wanted. O(1), or
    /// O([`MAX_QUEUED`]) when full; never waits on a job.
    pub fn push(&self, job: Job) -> Result<(), Job> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.len() >= self.capacity {
            // INVARIANT (#219): a cancelled job (its stream deactivated) holds no place. While the
            // worker copies one IR out of slow memory (up to seconds), deactivated streams' jobs
            // would otherwise fill the queue and leave every new stream dry for good. Asserted
            // by `tests::a_full_queue_makes_room_by_dropping_cancelled_jobs`.
            jobs.retain(|j| !j.handoff.cancelled());
            if jobs.len() >= self.capacity {
                return Err(job);
            }
        }
        jobs.push_back(job);
        drop(jobs);
        self.wake.notify_one();
        Ok(())
    }

    /// The oldest job, if any.
    pub fn try_pop(&self) -> Option<Job> {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front()
    }

    /// Jobs waiting.
    pub fn len(&self) -> usize {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The oldest job, waiting for one (the worker only).
    fn pop(&self) -> Job {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = jobs.pop_front() {
                return job;
            }
            jobs = self.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Where a connection's jobs go.
#[derive(Clone)]
pub enum Sink {
    /// The process-wide worker thread.
    Worker,
    /// A queue nobody drains on its own: tests run its jobs with [`run`] when they choose.
    #[cfg(test)]
    Manual(Arc<Queue>),
}

impl Sink {
    /// Queues `job`; gives it back when it cannot be queued (full, or no worker thread).
    pub fn submit(&self, job: Job) -> Result<(), Job> {
        match self {
            Self::Worker => match worker() {
                Some(queue) => queue.push(job),
                None => Err(job),
            },
            #[cfg(test)]
            Self::Manual(queue) => queue.push(job),
        }
    }
}

/// The worker's queue, starting its thread at the first call; `None` if the thread could not
/// be started (then convolution streams stay dry, with a guard line).
fn worker() -> Option<&'static Queue> {
    static WORKER: OnceLock<Option<&'static Queue>> = OnceLock::new();
    *WORKER.get_or_init(|| {
        let queue: &'static Queue = Box::leak(Box::new(Queue::new(MAX_QUEUED)));
        std::thread::Builder::new()
            .name("boxon-xdsp-ir".to_owned())
            .spawn(move || {
                loop {
                    run_caught(queue.pop());
                }
            })
            .ok()
            .map(|_| queue)
    })
}

/// Copies `dst.len()` floats of title memory at `src` into `dst`, a chunk at a time; false if a
/// page could not be read or the hand-off was cancelled meanwhile.
fn copy_out(src: usize, dst: &mut [f32], handoff: &Handoff) -> bool {
    for (k, chunk) in dst.chunks_mut(CHUNK_FLOATS).enumerate() {
        if handoff.cancelled() {
            return false;
        }
        let at = src + k * CHUNK_FLOATS * 4;
        // SAFETY: `chunk` is our own memory of `chunk.len() * 4` bytes; viewed as bytes it has no
        // alignment requirement.
        let bytes = unsafe { std::slice::from_raw_parts_mut(chunk.as_mut_ptr().cast::<u8>(), chunk.len() * 4) };
        if !read_title(at, bytes) {
            return false;
        }
    }
    true
}

#[cfg(windows)]
pub(super) fn read_title(src: usize, dst: &mut [u8]) -> bool {
    boxon_gpu_vk::read_title_memory(src as *const u8, dst)
}

/// Off Windows there is no title (tests): the IR is our own memory, alive for the job.
#[cfg(not(windows))]
pub(super) fn read_title(src: usize, dst: &mut [u8]) -> bool {
    // SAFETY: tests keep the IR alive until its job has run.
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst.as_mut_ptr(), dst.len()) };
    true
}

/// Whether `umem` backs the IR with memory slow for the CPU to read (VRAM, write-combined GTT).
pub(super) fn cpu_read_slow(at: usize, len: usize) -> bool {
    #[cfg(windows)]
    {
        crate::modules::vk_hle::umem::is_cpu_read_slow(at, len)
    }
    #[cfg(not(windows))]
    {
        let _ = (at, len);
        false
    }
}

fn us(d: Duration) -> u64 {
    d.as_micros() as u64
}

/// [`run`], with a panic in it failing the job's hand-off (one guard line; the stream stays dry)
/// instead of ending the worker thread, which would leave this and every later stream pending
/// for good, with no line saying why.
pub fn run_caught(job: Job) {
    let (handoff, desc) = (Arc::clone(&job.handoff), job.desc);
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(job))).is_err() {
        probe::log_guard(
            "IR preparation panicked",
            "the stream stays dry; the worker goes on",
            &format!("{desc:?}"),
        );
        handoff.fail();
    }
}

/// Prepares one job (the worker's whole work for a stream): copy, summary, decode, publish.
///
/// Postcondition: the hand-off is ready (holding the engine), failed (the stream stays dry, with
/// a guard line saying why), or cancelled (nothing published).
pub fn run(job: Job) {
    let Job {
        ir,
        ir_floats,
        ir_channels,
        frames,
        channels,
        layout,
        desc,
        edges,
        edge_us,
        handoff,
    } = job;
    let started = Instant::now();
    if handoff.cancelled() {
        return;
    }
    let mut floats = Vec::new();
    if floats.try_reserve_exact(ir_floats).is_err() {
        probe::log_guard(
            "IR copy out of memory",
            "the stream stays dry",
            &format!("{desc:?}"),
        );
        handoff.fail();
        return;
    }
    floats.resize(ir_floats, 0.0f32);
    let slow = cpu_read_slow(ir, ir_floats * 4);
    if !copy_out(ir, &mut floats, &handoff) {
        if !handoff.cancelled() {
            probe::log_guard(
                "IR unreadable",
                "the stream stays dry (a page of the title's IR could not be read)",
                &format!("{desc:?}"),
            );
            handoff.fail();
        }
        return;
    }
    let copied = Instant::now();
    if probe::wants_summary(desc) {
        let s = probe::summarize(&floats, ir_channels, frames);
        // Diagnostics only: `changed` still uses the copy.
        let drift = drift_fields(drift(edges.as_deref(), &floats), copied - handoff.queued_at);
        tracing::info!(
            "audio DSP impulse response summary (U27): {} | {drift}",
            probe::line(desc, layout, SAMPLE_RATE, &s)
        );
        for (reason, outcome) in probe::summary_guards(&s, layout, frames) {
            probe::log_guard(reason, &outcome, &format!("{desc:?}"));
        }
    }
    let summarized = Instant::now();
    let fft = RealFft::new(2 * frames);
    let Ok(ir_spectra) = Ir::decode(&fft, layout, &floats, ir_channels) else {
        probe::log_guard(
            "IR decode out of memory",
            "the stream stays dry",
            &format!("{desc:?}"),
        );
        handoff.fail();
        return;
    };
    drop(floats);
    let partitions = ir_spectra.partitions();
    let Ok(conv) = Convolver::new(fft, ir_spectra, channels) else {
        probe::log_guard(
            "convolver out of memory",
            "the stream stays dry",
            &format!("{desc:?}"),
        );
        handoff.fail();
        return;
    };
    let decoded = Instant::now();
    let published = handoff.publish(Box::new(conv));
    tracing::info!(
        partitions,
        ir_channels,
        ir_len_ms = (partitions as u64 * frames as u64 * 1000) / u64::from(SAMPLE_RATE),
        cpu_read_slow = slow,
        edge_us,
        queued_us = us(started - handoff.queued_at),
        copy_us = us(copied - started),
        summary_us = us(summarized - copied),
        decode_us = us(decoded - summarized),
        handoff_us = us(decoded - handoff.queued_at),
        published,
        "audio DSP impulse response decoded (off the title's thread)"
    );
}

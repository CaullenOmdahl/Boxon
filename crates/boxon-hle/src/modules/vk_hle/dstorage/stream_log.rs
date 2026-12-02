//! The streaming log (`BOXON_DSTORAGE_LOG=<file>`): a line for every
//! request (`R`: queue, number, file, offset, source bytes, destination
//! bytes, options, when enqueued, submitted, started, done, result, then the
//! worker's stages, [`Stages`]), every status entry written (`S`: array,
//! number, when enqueued, when written), the title's first look at it after
//! (`P`: array, when written, when seen), every file opened (`F`), each
//! second what the title's mapping calls cost (`M`, `xmem::map_costs`) and
//! the scheduler's state (`L`, [`scheduler_line`]), and lines dropped
//! (`D`). Times are milliseconds since the Unix epoch, stage times
//! microseconds.
//!
//! Written by a thread of its own (AGENTS.md rule 31): a caller (the
//! title's `is_complete` poll and submit among them) only formats its line
//! and hands it over; when the writer falls behind, lines are dropped and
//! counted, the caller never waits for the disk.

use super::*;
use std::cell::Cell;
use std::io::Write;
use std::sync::mpsc::{RecvTimeoutError, SyncSender, TrySendError};

/// Lines the writer may hold before callers' lines are dropped.
const BACKLOG: usize = 1 << 16;

/// Lines dropped because the writer fell behind, since the start.
static DROPPED: AtomicU64 = AtomicU64::new(0);

fn log() -> Option<&'static SyncSender<String>> {
    static LOG: OnceLock<Option<SyncSender<String>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = boxon_core::env::var_os("BOXON_DSTORAGE_LOG")?;
        let file = std::fs::File::create(&path).ok()?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<String>(BACKLOG);
        std::thread::Builder::new()
            .name("dstorage log".into())
            .spawn(move || {
                let mut out = std::io::BufWriter::with_capacity(1 << 20, file);
                let mut second = std::time::Instant::now();
                let mut dropped = 0;
                loop {
                    match rx.recv_timeout(std::time::Duration::from_millis(200)) {
                        Ok(line) => {
                            let _ = out.write_all(line.as_bytes());
                            let _ = out.write_all(b"\n");
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    if second.elapsed().as_secs() >= 1 {
                        second = std::time::Instant::now();
                        let now = now();
                        if let Some(costs) = super::super::xmem::map_costs() {
                            let _ = writeln!(out, "M\t{now}\t{costs}");
                        }
                        let _ = writeln!(out, "L\t{now}\t{}", scheduler_line());
                        let total = DROPPED.load(Ordering::Relaxed);
                        if total != dropped {
                            let _ = writeln!(out, "D\t{now}\t{}", total - dropped);
                            dropped = total;
                        }
                        let _ = out.flush();
                    }
                }
            })
            .ok()?;
        Some(tx)
    })
    .as_ref()
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_DSTORAGE_LOG").is_some())
}

/// Milliseconds since the Unix epoch.
pub(crate) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |t| t.as_millis() as u64)
}

/// Hands a line to the writer; dropped and counted if it is behind.
pub(crate) fn line(text: std::fmt::Arguments) {
    if let Some(log) = log() {
        match log.try_send(text.to_string()) {
            Ok(()) => {}
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// What a worker spent on one request, by stage, in nanoseconds (counted
/// only while the log is on). `read`: in the host's file reads (pread,
/// including faults on the destination when the bytes go straight there);
/// `decode`: zlib and BCPack; `list`: waiting for a page list the title has
/// not filled in yet; `map`: making and dropping a view of the destination
/// pages; `copy`: from our buffer into the destination; `notice`: telling
/// the GPU side the bytes changed (guards opened, pages noted); `lock`:
/// waiting for the scheduler's lock to report the request finished; `look`,
/// `guard wait`, `live wait`: parts of `notice` ([`Stage::Look`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct Stages {
    pub(crate) ns: [u64; STAGES],
    /// File reads made, and the most reads in flight (all workers) at the
    /// start of one of them.
    pub(crate) reads: u32,
    pub(crate) in_flight: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Read,
    Decode,
    List,
    Map,
    Copy,
    Notice,
    Lock,
    /// Parts of `Notice`: looking up where the title shows the pages written, and
    /// waiting for the GPU side's guards' lock and its live guards' lock.
    Look,
    GuardWait,
    LiveWait,
}
const STAGES: usize = 10;

thread_local! {
    static CURRENT: Cell<Stages> = const { Cell::new(Stages { ns: [0; STAGES], reads: 0, in_flight: 0 }) };
}

/// File reads in flight over all workers.
pub(crate) static READS: AtomicU32 = AtomicU32::new(0);

/// Runs `f` and adds its time to this worker's `stage` (when the log is on).
pub(crate) fn timed<T>(stage: Stage, f: impl FnOnce() -> T) -> T {
    if !on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    let ns = started.elapsed().as_nanos() as u64;
    CURRENT.with(|c| {
        let mut s = c.get();
        s.ns[stage as usize] += ns;
        c.set(s);
    });
    done
}

/// Runs `f`, a file read, counting it as one in flight.
pub(crate) fn file_read<T>(f: impl FnOnce() -> T) -> T {
    if !on() {
        return f();
    }
    let in_flight = READS.fetch_add(1, Ordering::Relaxed) + 1;
    let done = timed(Stage::Read, f);
    READS.fetch_sub(1, Ordering::Relaxed);
    CURRENT.with(|c| {
        let mut s = c.get();
        s.reads += 1;
        s.in_flight = s.in_flight.max(in_flight);
        c.set(s);
    });
    done
}

/// This worker's stages since the last call, which starts them again;
/// `waits_before`: [`boxon_gpu_vk::lock_waits`] when the request started.
pub(crate) fn take_stages(waits_before: [u64; 2]) -> Stages {
    let mut stages = CURRENT.with(|c| c.replace(Stages::default()));
    let waits = boxon_gpu_vk::lock_waits();
    stages.ns[Stage::GuardWait as usize] = waits[0] - waits_before[0];
    stages.ns[Stage::LiveWait as usize] = waits[1] - waits_before[1];
    stages
}

/// The scheduler's state for the `L` line: workers running a request,
/// reads submitted and not started, staging bytes held, starts refused for
/// staging since the last line, file reads in flight.
fn scheduler_line() -> String {
    format!(
        "{}\t{}\t{}\t{}\t{}",
        RUNNING.load(Ordering::Relaxed),
        WAITING.load(Ordering::Relaxed),
        STAGED.load(Ordering::Relaxed),
        REFUSED.swap(0, Ordering::Relaxed),
        READS.load(Ordering::Relaxed)
    )
}

/// Mirrors of the scheduler's counts for the `L` line, kept under its lock.
pub(crate) static RUNNING: AtomicU32 = AtomicU32::new(0);
pub(crate) static WAITING: AtomicU32 = AtomicU32::new(0);
pub(crate) static STAGED: AtomicU64 = AtomicU64::new(0);
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The `R` line of a finished request: its times, then its stages
/// (microseconds: read, decode, list, map, copy, notice, lock; reads made,
/// most in flight), the workers running and reads waiting when it started,
/// then the parts of notice (microseconds: look, guard wait, live wait).
pub(super) fn request(job: &Job, started: std::time::Instant, result: &Result<(), HRESULT>, stages: &Stages) {
    if !on() {
        return;
    }
    let now = now();
    let ago = |t: Option<std::time::Instant>| now - t.map_or(0, |t| t.elapsed().as_millis() as u64);
    let r = &job.request;
    let us = |s: Stage| stages.ns[s as usize] / 1000;
    line(format_args!(
        "R\t{}\t{}\t{:x}\t{}\t{}\t{}\t{:x}\t{}\t{}\t{}\t{now}\t{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        job.lane,
        job.seq,
        r.source as usize,
        r.offset,
        r.source_size,
        r.destination_size,
        r.options,
        ago(job.note.enqueued),
        ago(job.note.submitted),
        ago(Some(started)),
        result.err().unwrap_or(0),
        started.elapsed().as_micros(),
        us(Stage::Read),
        us(Stage::Decode),
        us(Stage::List),
        us(Stage::Map),
        us(Stage::Copy),
        us(Stage::Notice),
        us(Stage::Lock),
        stages.reads,
        stages.in_flight,
        job.running,
        job.waiting,
        us(Stage::Look),
        us(Stage::GuardWait),
        us(Stage::LiveWait),
    ));
}

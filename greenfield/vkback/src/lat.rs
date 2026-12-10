//! Latency trace (`VKB_LAT=<file>`): timestamped events along the chain from the title's
//! submission to the fence it waits for: batch received, renderer start/end, Execute, queue
//! signal, vkQueueSubmit, GPU start/end (timestamp queries), timeline reached, fences handed to
//! the title, present. One text line per event: `ns kind a b` (CLOCK_MONOTONIC). Off: one
//! relaxed load per call site.
//!
//! Owner: the live-CPU work (live3-cpu). Reason: the per-frame chart of the chain
//! (`tools/latchart.py`). Remove when the world holds 30 fps and the chain is no longer studied.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static INIT: std::sync::Once = std::sync::Once::new();
static BUF: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn init() {
    INIT.call_once(|| {
        if std::env::var_os("VKB_LAT").is_some() {
            ON.store(true, Relaxed);
        }
    });
}

#[inline]
pub fn on() -> bool {
    init();
    ON.load(Relaxed)
}

pub fn now_ns() -> u64 {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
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
        ((qpc as u128 * 1_000_000_000) / freq as u128) as u64
    }
}

/// One event now.
#[inline]
pub fn ev(kind: &str, a: u64, b: u64) {
    if !on() {
        return;
    }
    ev_at(now_ns(), kind, a, b);
}

/// One event at `t` (ns, CLOCK_MONOTONIC).
pub fn ev_at(t: u64, kind: &str, a: u64, b: u64) {
    let mut g = umem::lockwait::lock(&BUF).unwrap_or_else(|p| p.into_inner());
    let _ = writeln!(g, "{t} {kind} {a} {b}");
    if g.len() > 1 << 20 {
        flush_locked(&mut g);
    }
}

/// Hands what is buffered to the writer thread: a file append on the renderer stalled it for up to
/// 580 ms when the disk was busy (greenfield/main-cpu g26), which the trace then showed as spikes.
fn flush_locked(g: &mut Vec<u8>) {
    static TX: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Vec<u8>>>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let path = std::env::var_os("VKB_LAT")?;
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        std::thread::Builder::new()
            .name("vkback-lat".into())
            .spawn(move || {
                let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
                while let Ok(b) = rx.recv() {
                    let _ = f.write_all(&b);
                }
            })
            .ok()?;
        Some(Mutex::new(tx))
    });
    if let Some(tx) = tx {
        let _ = umem::lockwait::lock(tx).unwrap_or_else(|p| p.into_inner()).send(std::mem::take(g));
    } else {
        g.clear();
    }
}

/// A free-text event (`ns kind text...`), for the split of a slow batch.
pub fn ev_text(kind: &str, text: &str) {
    if !on() {
        return;
    }
    let mut g = umem::lockwait::lock(&BUF).unwrap_or_else(|p| p.into_inner());
    let _ = writeln!(g, "{} {kind} {text}", now_ns());
}

/// The calling thread's CPU time (ns) and rusage counters: voluntary and involuntary switches, minor and major
/// faults (`split_line`).
pub fn thread_usage() -> (u64, [i64; 4]) {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut ru) };
        (ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64, [ru.ru_nvcsw, ru.ru_nivcsw, ru.ru_minflt, ru.ru_majflt])
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let (mut cr, mut ex, mut k, mut u): (FILETIME, FILETIME, FILETIME, FILETIME) = unsafe { std::mem::zeroed() };
        let cpu_ns = if unsafe { GetThreadTimes(GetCurrentThread(), &mut cr, &mut ex, &mut k, &mut u) } != 0 {
            let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
            (ft(k) + ft(u)) * 100
        } else {
            0
        };
        (cpu_ns, [0; 4])
    }
}

/// One label of the renderer's CPU time profile (`VulkanBackend::pf`).
#[derive(Clone, Copy, Debug)]
pub struct Label {
    pub k: &'static str,
    /// Time inside the label, inner labels included.
    pub t: std::time::Duration,
    pub n: u64,
    /// The label's own time: `t` without the labels timed inside it (`pf_span`). Zero for labels
    /// added with a duration from elsewhere (`pf_add`: other threads' time, GPU time, sums).
    pub own: std::time::Duration,
}

/// A profile snapshot (`VulkanBackend::prof_snap`).
pub type Snap = Vec<Label>;

/// Lock-free / zero-borrow counters for the highest-frequency count-only profile labels
/// (`be: write_view`, `rec: pre_op`, `live: call other`), flushed into [`Snap`] when read.
#[derive(Default)]
pub struct HotCounts {
    write_view: std::cell::Cell<u64>,
    pre_op: std::cell::Cell<u64>,
    call_other: std::cell::Cell<u64>,
    lists_parallel: std::cell::Cell<u64>,
    not_a_view_window: std::cell::Cell<u64>,
    not_a_view_extra: std::cell::Cell<u64>,
    addr_zero_window: std::cell::Cell<u64>,
    addr_zero_extra: std::cell::Cell<u64>,
    last_view_heap: std::cell::Cell<(u64, u64, u32)>,
}

impl HotCounts {
    pub const WRITE_VIEW: &'static str = "be: write_view (descriptor writes; count only)";
    pub const PRE_OP: &'static str = "rec: pre_op (descriptor staging; count only)";
    pub const CALL_OTHER: &'static str = "live: call other (queue, device; count only)";
    pub const LISTS_PARALLEL: &'static str = "execpar: lists parallel (count only)";

    #[inline(always)]
    pub fn view_heap_cached(&self) -> (u64, u64, u32) {
        self.last_view_heap.get()
    }

    #[inline]
    pub fn set_view_heap(&self, h: (u64, u64, u32)) {
        self.last_view_heap.set(h);
    }

    #[inline]
    pub fn clear_view_heap(&self) {
        self.last_view_heap.set((0, 0, 0));
    }

    /// Samples the first `notes::DENSE` `NotAView` hits per window and batches the remaining count.
    #[inline(always)]
    pub fn record_not_a_view(&self) -> bool {
        let w = self.not_a_view_window.get();
        self.not_a_view_window.set(w + 1);
        if w < crate::notes::DENSE {
            true
        } else {
            self.not_a_view_extra.set(self.not_a_view_extra.get() + 1);
            false
        }
    }

    #[inline(always)]
    pub fn not_a_view_sampling(&self) -> bool {
        self.not_a_view_window.get() < crate::notes::DENSE
    }

    #[inline]
    pub fn add_not_a_view_extra(&self, n: u64) {
        self.not_a_view_window.set(self.not_a_view_window.get() + n);
        self.not_a_view_extra.set(self.not_a_view_extra.get() + n);
    }

    /// Drains batched `NotAView` hits and resets the per-window sample counter.
    pub fn take_not_a_view_extra(&self) -> u64 {
        self.not_a_view_window.set(0);
        self.not_a_view_extra.replace(0)
    }

    #[inline(always)]
    pub fn record_addr_zero(&self) -> bool {
        let w = self.addr_zero_window.get();
        self.addr_zero_window.set(w + 1);
        if w < crate::notes::DENSE {
            true
        } else {
            self.addr_zero_extra.set(self.addr_zero_extra.get() + 1);
            false
        }
    }

    #[inline(always)]
    pub fn addr_zero_sampling(&self) -> bool {
        self.addr_zero_window.get() < crate::notes::DENSE
    }

    #[inline]
    pub fn add_addr_zero_extra(&self, n: u64) {
        self.addr_zero_window.set(self.addr_zero_window.get() + n);
        self.addr_zero_extra.set(self.addr_zero_extra.get() + n);
    }

    pub fn take_addr_zero_extra(&self) -> u64 {
        self.addr_zero_window.set(0);
        self.addr_zero_extra.replace(0)
    }

    #[inline]
    pub fn add_lists_parallel(&self, n: u64) {
        self.lists_parallel.set(self.lists_parallel.get() + n);
    }

    #[inline]
    pub fn inc_write_view(&self) {
        self.write_view.set(self.write_view.get() + 1);
    }

    #[inline]
    pub fn add_write_view(&self, n: u64) {
        self.write_view.set(self.write_view.get() + n);
    }

    #[inline]
    pub fn inc_pre_op(&self) {
        self.pre_op.set(self.pre_op.get() + 1);
    }

    #[inline]
    pub fn add_pre_op(&self, n: u64) {
        self.pre_op.set(self.pre_op.get() + n);
    }

    #[inline]
    pub fn inc_call_other(&self) {
        self.call_other.set(self.call_other.get() + 1);
    }

    /// Drains any accumulated counts into `prof` without reordering existing entries.
    pub fn flush_into(&self, prof: &mut Snap) {
        for (k, cell) in [
            (Self::WRITE_VIEW, &self.write_view),
            (Self::PRE_OP, &self.pre_op),
            (Self::CALL_OTHER, &self.call_other),
            (Self::LISTS_PARALLEL, &self.lists_parallel),
        ] {
            let n = cell.replace(0);
            if n == 0 {
                continue;
            }
            if let Some(e) = prof.iter_mut().find(|e| std::ptr::eq(e.k, k)) {
                e.n += n;
            } else {
                prof.push(Label { k, t: std::time::Duration::ZERO, n, own: std::time::Duration::ZERO });
            }
        }
    }
}

/// The own time of a span of length `d` that ends at `end` (ns on the profile clock, `tick::Tick::ns`).
/// Labels nest (an Execute holds its slot reads, which hold image creation): every span in `open` (spans
/// no enclosing label has claimed yet, oldest first) that started inside this one is an inner label;
/// they are claimed (popped) and the own time is `d` without them. Then this span joins `open`. A stack,
/// so one pop per inner span: the ~35,000 timed sections of a frame cost a few ns each. Added by
/// added (2026-11-29): frames.py had counted nested "of which" labels twice.
pub fn own_time(open: &mut Vec<(u64, u64)>, end: u64, d: std::time::Duration) -> std::time::Duration {
    /// Unclaimed spans kept at most (16 MiB): spans outside any enclosing label pile up only until a batch's
    /// "all events" label claims them; an Execute's index slots leave tens of thousands of per-slot spans
    /// unclaimed until "slot_reads at Execute" ends (4,096 was too few: b2-b1's slot reads kept inner time
    /// as their own). The cap only bounds a run that no label ever claims.
    const OPEN_CAP: usize = 1 << 20;
    let dn = d.as_nanos() as u64;
    let start = end.saturating_sub(dn);
    let mut inner = 0u64;
    while let Some(&(s, len)) = open.last() {
        if s < start {
            break;
        }
        inner += len;
        open.pop();
    }
    if open.len() >= OPEN_CAP {
        open.drain(..OPEN_CAP / 2);
    }
    open.push((start, dn));
    std::time::Duration::from_nanos(dn.saturating_sub(inner))
}

/// What moved between two profile snapshots: (ms, label, count), largest first. Labels are matched by
/// address, as `pf_add` keys them. A plain copy and a scan: the per-batch split built two text-keyed
/// BTreeMaps (`prof_map`), ~30 % of the renderer's samples in image-create m1 once it ran per slot pass.
pub fn prof_delta(before: &Snap, after: &Snap) -> Vec<(f64, &'static str, u64)> {
    let mut v: Vec<(f64, &'static str, u64)> = after
        .iter()
        .filter_map(|&Label { k, t, n, .. }| {
            let (t0, n0) = before.iter().find(|e| std::ptr::eq(e.k, k)).map_or((std::time::Duration::ZERO, 0), |e| (e.t, e.n));
            (n > n0).then(|| (t.saturating_sub(t0).as_secs_f64() * 1e3, k, n - n0))
        })
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    v
}

/// A `kind` line splitting one pass of the renderer by profile label (`after` - `before`), when label `key` was
/// counted at least `min` times in it: `ms(wall) cpu=ms sw=voluntary/involuntary flt=minor/major items=N |
/// label=ms/n ...` (every label that moved; image-create: what placed image creation is made of, per Execute).
/// Owner: image-create. Remove with the latency trace.
// reason: one trace line over the already-gathered snapshots; no natural grouping.
#[allow(clippy::too_many_arguments)]
pub fn split_line(kind: &str, key: &str, min: u64, items: usize, before: &Snap, after: &Snap, wall: std::time::Duration, use0: (u64, [i64; 4])) {
    let n_of = |m: &Snap| m.iter().filter(|e| e.k == key).map(|e| e.n).sum::<u64>();
    if n_of(after).saturating_sub(n_of(before)) < min {
        return;
    }
    let (cpu1, ru1) = thread_usage();
    let text: Vec<String> = prof_delta(before, after).iter().map(|(ms, k, n)| format!("{k}={ms:.2}ms/{n}")).collect();
    ev_text(
        kind,
        &format!(
            "{:.2}ms cpu={:.2}ms sw={}/{} flt={}/{} items={items} | {}",
            wall.as_secs_f64() * 1e3,
            cpu1.saturating_sub(use0.0) as f64 / 1e6,
            ru1[0] - use0.1[0],
            ru1[1] - use0.1[1],
            ru1[2] - use0.1[2],
            ru1[3] - use0.1[3],
            text.join(" | ")
        ),
    );
}

/// Writes what is buffered (at each present).
pub fn flush() {
    if !on() {
        return;
    }
    let mut g = umem::lockwait::lock(&BUF).unwrap_or_else(|p| p.into_inner());
    flush_locked(&mut g);
}

/// The calling thread's (the renderer's) lines for the 60-present profile: its on-CPU time since
/// the last call against the profile's wall time (the rest is off the CPU: locks, the submission
/// thread, the kernel, which a user-space perf sample can't see), its sleeps (voluntary switches)
/// and page faults (a block that is no lock wait is a system call or a fault), and mutex waits
/// by call site (umem::lockwait): the renderer's, then every thread's; then umem's operations and the
/// system calls inside them, all threads (`umem::lockwait::span`).
pub fn thread_lines() -> Vec<String> {
    static CPU_LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static RU_LAST: Mutex<[i64; 4]> = Mutex::new([0; 4]);
    let (cpu_ns, now) = thread_usage();
    let last = CPU_LAST.swap(cpu_ns, Relaxed);
    let was = std::mem::replace(&mut *RU_LAST.lock().unwrap_or_else(|p| p.into_inner()), now);
    let mine = umem::lockwait::take_thread().into_iter().map(|(s, d, n)| (String::new(), s, d, n));
    let mut v = vec![
        format!(
            "  renderer thread on CPU {} ms since the last line; sleeps {}, preempted {}, page faults {} minor {} major",
            (cpu_ns - last) / 1_000_000,
            now[0] - was[0],
            now[1] - was[1],
            now[2] - was[2],
            now[3] - was[3]
        ),
        format!("  lock waits of the renderer since the last line: {}", umem::lockwait::report(mine, 8)),
        format!("  lock waits of all threads since the last line: {}", umem::lockwait::report(umem::lockwait::take_all().into_iter(), 10)),
        format!("  umem ops and system calls since the last line (all threads): {}", umem::lockwait::take_spans()),
    ];
    v.push(stall_line());
    v
}

/// Where the renderer's off-CPU time may go besides locks, since the last call (streaming-4, to test
/// whether its major faults are swap-ins: zram with swappiness 150 here, and ~13 GB of GTT the kernel
/// can't reclaim): its run-queue wait (`/proc/thread-self/schedstat`), the system's memory and IO
/// stall time (PSI `some`), swap-ins and swap-outs (`/proc/vmstat`, pages) and the process's swapped-out
/// memory (`VmSwap`). Reads four small proc files once per profile line.
fn stall_line() -> String {
    #[cfg(unix)]
    {
        static LAST: Mutex<[u64; 5]> = Mutex::new([0; 5]);
        let read = |p: &str| std::fs::read_to_string(p).unwrap_or_default();
        let run_delay = read("/proc/thread-self/schedstat").split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let psi = |p: &str| {
            read(p).lines().find(|l| l.starts_with("some")).and_then(|l| l.rsplit("total=").next().and_then(|t| t.trim().parse::<u64>().ok())).unwrap_or(0)
        };
        let (mem_us, io_us) = (psi("/proc/pressure/memory"), psi("/proc/pressure/io"));
        let vmstat = read("/proc/vmstat");
        let vm = |k: &str| vmstat.lines().find_map(|l| l.strip_prefix(k).and_then(|r| r.trim().parse::<u64>().ok())).unwrap_or(0);
        let now = [run_delay, mem_us, io_us, vm("pswpin "), vm("pswpout ")];
        let was = std::mem::replace(&mut *umem::lockwait::lock(&LAST).unwrap_or_else(|p| p.into_inner()), now);
        let swapped = read("/proc/self/status").lines().find_map(|l| l.strip_prefix("VmSwap:").map(|r| r.trim().to_string())).unwrap_or_default();
        format!(
            "  stalls since the last line: renderer waited for a CPU {} ms; system memory stalls (PSI some) {} ms, IO {} ms; swap-ins {} pages, swap-outs {} (system); this process swapped out {swapped}",
            now[0].wrapping_sub(was[0]) / 1_000_000,
            now[1].wrapping_sub(was[1]) / 1000,
            now[2].wrapping_sub(was[2]) / 1000,
            now[3].wrapping_sub(was[3]),
            now[4].wrapping_sub(was[4]),
        )
    }
    #[cfg(windows)]
    {
        "  stalls: (unavailable on Windows)".into()
    }
}

#[cfg(all(test, unix))]
mod stall_tests {
    #[test]
    fn stall_line_reads_the_proc_files() {
        let _ = super::stall_line();
        // A second call reports deltas; this thread waited for a CPU at most the test's run time.
        let l = super::stall_line();
        assert!(l.starts_with("  stalls since the last line: renderer waited for a CPU "), "{l}");
        assert!(l.contains("this process swapped out ") && l.contains(" kB"), "{l}");
    }
}

#[cfg(test)]
mod tests {
    use super::own_time;
    use std::time::Duration;

    #[test]
    fn nested_labels_keep_only_their_own_time() {
        let ms = Duration::from_millis;
        let mut open = Vec::new();
        // An Execute 0..100 ms holds slot reads 10..60, which hold image creation 20..50; a sibling
        // label 70..80 follows inside the Execute.
        assert_eq!(own_time(&mut open, 50_000_000, ms(30)), ms(30));
        assert_eq!(own_time(&mut open, 60_000_000, ms(50)), ms(20));
        assert_eq!(own_time(&mut open, 80_000_000, ms(10)), ms(10));
        assert_eq!(own_time(&mut open, 100_000_000, ms(100)), ms(40));
        // A later top-level label holds nothing of the earlier ones.
        assert_eq!(own_time(&mut open, 130_000_000, ms(20)), ms(20));
        assert_eq!(open, vec![(0, 100_000_000), (110_000_000, 20_000_000)]);
    }
}

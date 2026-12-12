//! Host memory footprint telemetry (#275): how much RAM the process holds and how much of it
//! Boxon can name.
//!
//! **Ownership / threading.** Off unless `BOXON_FOOTPRINT=<seconds>` is set (opt-in: Linux's
//! `smaps_rollup` walks the page tables, milliseconds for a multi-GB process, so it never runs on
//! the renderer's thread). When on, one thread of its own (`vkback-footprint`) wakes every
//! `<seconds>`, reads the process's memory through a [`MemSource`], adds the buckets Boxon owns
//! ([`Buckets`]: shader containers, unwritten SPIR-V, SQLite, the writer's queue, the pipeline cache
//! file, the staging buffer) and leaves one log line in [`Sampler`]'s queue; the renderer drains the
//! queue at its 5-second window (`Store::footprint_lines`) and writes the lines to `vk.log`. The
//! thread ends when the last `Arc<Sampler>` goes.
//!
//! **Dataflow.** `MemSource::sample` (system: `/proc/self/smaps_rollup` + `/proc/self/status` on
//! Linux, which is also what runs under Wine's unix library; `K32GetProcessMemoryInfo` on Windows) ->
//! [`Footprint::observe`] (peaks, the first sample, the sample at the end of warm-up, deltas) ->
//! [`Footprint::line`]. [`MemSource`] is injectable: the tests feed synthetic samples, so counter
//! math and the parsers need no process and no GPU.
//!
//! **Reading the line.** `rss`/`pss`/`private` are the process (Linux `private` is
//! `Private_Clean + Private_Dirty`, Windows `PrivateUsage` is private commit). `named` is the sum of
//! the buckets that live in the process heap; `unnamed = private - named` is what no bucket
//! explains yet (title memory, umem host shadows, tapes, driver and allocator slack are not
//! bucketed here: the remainder is the work list, not an error). `staging` is the *configured* size
//! of the host-visible staging buffer, not what is resident, and is left out of `named`.
//!
//! Live measurement (a steady `outside` run, with and without the container release) is pending:
//! see docs/wiki/unknowns.md (`U-TBD(#275)`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Size of the pipeline cache the last `vkback-pcache` save wrote (bytes; 0 before the first save).
/// Set by `pipewait.rs` after `pipejob::save_cache`.
pub static PIPELINE_CACHE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Configured size of the host-visible staging buffer (`backend_init.rs`; 0 until it exists).
pub static STAGING_BYTES: AtomicU64 = AtomicU64::new(0);

/// The `Sampler`'s queue holds this many lines at most (the renderer drains it every 5 s).
const QUEUE_LINES: usize = 64;

/// One reading of the process's memory, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcMem {
    /// Resident set (Linux `Rss`, Windows working set).
    pub rss: u64,
    /// Proportional set size (Linux `Pss`; `None` where the OS has none).
    pub pss: Option<u64>,
    /// Private memory: Linux `Private_Clean + Private_Dirty`, Windows `PrivateUsage` (private commit).
    pub private: u64,
    /// The process's peak resident set (Linux `VmHWM`, Windows `PeakWorkingSetSize`).
    pub peak_rss: u64,
}

/// Where [`Footprint`] reads the process's memory: injectable, so the math is testable.
pub trait MemSource: Send {
    fn sample(&mut self) -> Result<ProcMem, String>;
}

/// What Boxon owns of the footprint, in bytes (counts beside them). See the module text for what
/// is summed into `named`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Buckets {
    /// Console shader containers held in memory (not committed to the store yet, or a run without one).
    pub containers: u64,
    pub containers_n: u64,
    /// SPIR-V translated in this run and not committed yet.
    pub code_unwritten: u64,
    pub code_unwritten_n: u64,
    /// Translations' interfaces kept for the renderer's lookups (a count: they are small, not measured).
    pub interfaces_n: u64,
    /// SQLite's own heap (page caches of every thread's connections: `sqlite3_memory_used`).
    pub sqlite: u64,
    /// Bytes waiting in the shader database writer's queue that no other bucket holds
    /// (`Writer::queued_own_bytes`: a queued container or SPIR-V is in `containers` /
    /// `code_unwritten` already, the same `Arc`).
    pub writer_queue: u64,
    /// The pipeline cache as last saved.
    pub pipeline_cache: u64,
    /// The staging buffer's configured size (not resident; not summed).
    pub staging: u64,
}

impl Buckets {
    /// What the buckets that live in the process heap add up to.
    pub fn named(&self) -> u64 {
        self.containers
            + self.code_unwritten
            + self.sqlite
            + self.writer_queue
            + self.pipeline_cache
    }
}

/// One sample: the process and Boxon's buckets at the same moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    pub proc: ProcMem,
    pub buckets: Buckets,
}

/// The counters of a run's samples: peaks, the first sample and the sample at the end of warm-up.
pub struct Footprint {
    source: Box<dyn MemSource>,
    first: Option<Sample>,
    warm: Option<Sample>,
    last: Option<Sample>,
    peak_rss: u64,
    peak_private: u64,
    samples: u64,
    errors: u64,
    first_error: Option<String>,
}

fn mb(b: u64) -> String {
    format!("{:.1} MB", b as f64 / (1 << 20) as f64)
}

/// `after - before` as a signed MB figure (`+3.0 MB`, `-120.5 MB`).
pub fn delta_mb(after: u64, before: u64) -> String {
    let d = after as i128 - before as i128;
    format!(
        "{}{:.1} MB",
        if d < 0 { "-" } else { "+" },
        d.unsigned_abs() as f64 / (1 << 20) as f64
    )
}

impl Footprint {
    pub fn new(source: Box<dyn MemSource>) -> Footprint {
        Footprint {
            source,
            first: None,
            warm: None,
            last: None,
            peak_rss: 0,
            peak_private: 0,
            samples: 0,
            errors: 0,
            first_error: None,
        }
    }

    /// Reads the process and pairs it with `buckets`: updates the peaks and the first sample.
    /// A failing source is counted (the first error kept) and returns `None`.
    pub fn observe(&mut self, buckets: Buckets) -> Option<Sample> {
        let proc = match self.source.sample() {
            Ok(p) => p,
            Err(e) => {
                self.errors += 1;
                self.first_error.get_or_insert(e);
                return None;
            }
        };
        let s = Sample { proc, buckets };
        self.samples += 1;
        self.peak_rss = self.peak_rss.max(proc.rss).max(proc.peak_rss);
        self.peak_private = self.peak_private.max(proc.private);
        self.first.get_or_insert(s);
        self.last = Some(s);
        Some(s)
    }

    /// Warm-up ended: `s` is the baseline later deltas are read against (the first call wins).
    pub fn mark_warm(&mut self, s: Sample) {
        self.warm.get_or_insert(s);
    }

    pub fn samples(&self) -> u64 {
        self.samples
    }

    pub fn errors(&self) -> u64 {
        self.errors
    }

    pub fn peak_rss(&self) -> u64 {
        self.peak_rss
    }

    pub fn peak_private(&self) -> u64 {
        self.peak_private
    }

    /// The log line for sample `s` (`observe`'s result).
    pub fn line(&self, s: &Sample) -> String {
        let (p, b) = (&s.proc, &s.buckets);
        let pss = p.pss.map_or_else(|| "n/a".into(), mb);
        let since = |label: &str, base: Option<&Sample>| {
            base.map_or_else(String::new, |f| {
                format!(
                    "; since {label}: rss {}, private {}, containers {}",
                    delta_mb(p.rss, f.proc.rss),
                    delta_mb(p.private, f.proc.private),
                    delta_mb(b.containers, f.buckets.containers)
                )
            })
        };
        format!(
            "  footprint: rss {} (peak {}), pss {pss}, private {} (peak {}); named {} (containers {} in {}, unwritten SPIR-V {} in {}, sqlite {}, writer queue {}, pipeline cache {}), unnamed {}; {} interfaces; staging {} configured{}{}",
            mb(p.rss),
            mb(self.peak_rss),
            mb(p.private),
            mb(self.peak_private),
            mb(b.named()),
            mb(b.containers),
            b.containers_n,
            mb(b.code_unwritten),
            b.code_unwritten_n,
            mb(b.sqlite),
            mb(b.writer_queue),
            mb(b.pipeline_cache),
            mb(p.private.saturating_sub(b.named())),
            b.interfaces_n,
            mb(b.staging),
            since("start", self.first.as_ref().filter(|f| **f != *s)),
            since("warm-up end", self.warm.as_ref().filter(|f| **f != *s)),
        )
    }

    /// Why samples are missing, for the log (empty while the source works).
    pub fn problems(&self) -> String {
        match &self.first_error {
            Some(e) => format!("  footprint: {} samples failed (first: {e})", self.errors),
            None => String::new(),
        }
    }
}

/// `BOXON_FOOTPRINT`: the seconds between samples (`1..=3600`); unset, empty, `0` or not a number
/// is off. Pure: the caller reads the environment.
pub fn interval_from(value: Option<&str>) -> Option<Duration> {
    let n: u64 = value?.trim().parse().ok()?;
    (1..=3600).contains(&n).then(|| Duration::from_secs(n))
}

struct State {
    foot: Footprint,
    warm_pending: bool,
}

/// The sampling thread's handle: the renderer marks the end of warm-up and drains the lines.
pub struct Sampler {
    state: Mutex<State>,
    buckets: Box<dyn Fn() -> Buckets + Send + Sync>,
    lines: Mutex<Vec<String>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Sampler {
    /// A sampler over `source` and the bucket reader `buckets`, without a thread (`tick` runs a
    /// sample by hand: the tests).
    pub fn new(
        source: Box<dyn MemSource>,
        buckets: Box<dyn Fn() -> Buckets + Send + Sync>,
    ) -> Arc<Sampler> {
        Arc::new(Sampler {
            state: Mutex::new(State {
                foot: Footprint::new(source),
                warm_pending: false,
            }),
            buckets,
            lines: Mutex::new(vec![]),
        })
    }

    /// Starts the thread: a sample every `every`, until the last `Arc` of the sampler is gone.
    pub fn spawn(
        every: Duration,
        source: Box<dyn MemSource>,
        buckets: Box<dyn Fn() -> Buckets + Send + Sync>,
    ) -> Arc<Sampler> {
        let s = Sampler::new(source, buckets);
        let weak = Arc::downgrade(&s);
        let _ = std::thread::Builder::new()
            .name("vkback-footprint".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(every);
                    let Some(s) = weak.upgrade() else { break };
                    s.tick();
                }
            });
        s
    }

    /// One sample now: its line is queued for the renderer. The first sample after
    /// `mark_warm_done` becomes the warm-up baseline.
    pub fn tick(&self) {
        let b = (self.buckets)();
        let mut st = lock(&self.state);
        let line = match st.foot.observe(b) {
            Some(s) => {
                if std::mem::take(&mut st.warm_pending) {
                    st.foot.mark_warm(s);
                    format!("{} (warm-up ended: baseline taken)", st.foot.line(&s))
                } else {
                    st.foot.line(&s)
                }
            }
            None => st.foot.problems(),
        };
        drop(st);
        let mut q = lock(&self.lines);
        if q.len() >= QUEUE_LINES {
            q.remove(0);
        }
        q.push(line);
    }

    /// The store's warm-up is over: the next sample is the baseline later ones are read against.
    pub fn mark_warm_done(&self) {
        lock(&self.state).warm_pending = true;
    }

    /// The lines waiting for the log (the renderer's, at its 5-second window).
    pub fn drain(&self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.lines))
    }

    /// Process peaks so far: (RSS, private).
    pub fn peaks(&self) -> (u64, u64) {
        let st = lock(&self.state);
        (st.foot.peak_rss(), st.foot.peak_private())
    }
}

/// Starts the sampler if `BOXON_FOOTPRINT` asks for one: the system's memory source and `tools`'
/// buckets. `None` when it is off (the default).
pub fn start(tools: &crate::shader::Tools) -> Option<Arc<Sampler>> {
    let every = interval_from(std::env::var("BOXON_FOOTPRINT").ok().as_deref())?;
    let t = tools.clone();
    Some(Sampler::spawn(
        every,
        Box::new(SystemSource),
        Box::new(move || t.footprint_buckets()),
    ))
}

/// The gauges that are plain statics (`PIPELINE_CACHE_BYTES`, `STAGING_BYTES`) and SQLite's heap,
/// for a bucket reader.
pub fn static_gauges(b: &mut Buckets) {
    b.pipeline_cache = PIPELINE_CACHE_BYTES.load(Relaxed);
    b.staging = STAGING_BYTES.load(Relaxed);
    // SAFETY: `sqlite3_memory_used` reads a global counter and has no preconditions.
    b.sqlite = u64::try_from(unsafe { rusqlite::ffi::sqlite3_memory_used() }).unwrap_or(0);
}

// ---- The system source ----

/// The system's reading of this process.
pub struct SystemSource;

/// `kB` figure of `key` in a `/proc` text (`Rss:   1234 kB`), in bytes.
fn kb_of(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        let n: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(n * 1024)
    })
}

/// Parses `/proc/<pid>/smaps_rollup` (`rollup`; `None` when the kernel has none) and
/// `/proc/<pid>/status` into a [`ProcMem`]. Without the rollup, `RssAnon` stands for the private
/// memory and there is no PSS. Pure: the tests feed it text.
pub fn parse_linux(rollup: Option<&str>, status: &str) -> Result<ProcMem, String> {
    let peak_rss = kb_of(status, "VmHWM").unwrap_or(0);
    if let Some(r) = rollup
        && let Some(rss) = kb_of(r, "Rss")
    {
        let private =
            kb_of(r, "Private_Clean").unwrap_or(0) + kb_of(r, "Private_Dirty").unwrap_or(0);
        return Ok(ProcMem {
            rss,
            pss: kb_of(r, "Pss"),
            private,
            peak_rss,
        });
    }
    let rss = kb_of(status, "VmRSS")
        .ok_or_else(|| "no Rss in smaps_rollup and no VmRSS in status".to_string())?;
    Ok(ProcMem {
        rss,
        pss: None,
        private: kb_of(status, "RssAnon").unwrap_or(0),
        peak_rss,
    })
}

#[cfg(not(windows))]
impl MemSource for SystemSource {
    fn sample(&mut self) -> Result<ProcMem, String> {
        let status = std::fs::read_to_string("/proc/self/status")
            .map_err(|e| format!("/proc/self/status: {e}"))?;
        let rollup = std::fs::read_to_string("/proc/self/smaps_rollup").ok();
        parse_linux(rollup.as_deref(), &status)
    }
}

#[cfg(windows)]
impl MemSource for SystemSource {
    fn sample(&mut self) -> Result<ProcMem, String> {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a zeroed counters struct with `cb` set is what the call fills; the pseudo-handle needs no close.
        unsafe {
            let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
            c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
            if K32GetProcessMemoryInfo(
                GetCurrentProcess(),
                (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                c.cb,
            ) == 0
            {
                return Err(format!(
                    "K32GetProcessMemoryInfo: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(ProcMem {
                rss: c.WorkingSetSize as u64,
                pss: None,
                private: c.PrivateUsage as u64,
                peak_rss: c.PeakWorkingSetSize as u64,
            })
        }
    }
}

#[cfg(test)]
mod tests;

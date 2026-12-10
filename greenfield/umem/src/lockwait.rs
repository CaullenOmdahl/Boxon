//! Lock wait timers (diagnostics): how long threads waited for a mutex, by call site.
//!
//! perf can't see blocked time here (perf_event_paranoid 2: user-space task-clock only) and
//! eu-stack can't attach (yama ptrace scope 1), so the renderer's off-CPU time is attributed
//! from the inside: every instrumented `lock` tries first and times only the waits. Uncontended,
//! it costs what `Mutex::lock` costs; a wait adds two clock reads and a table update.
//!
//! Two tables: the calling thread's own (`take_thread`, the renderer reads it at its profile
//! line) and all threads' together (`take_all`, keyed by thread name and site).

use std::cell::RefCell;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LockResult, Mutex, MutexGuard, Once, TryLockError};
use std::time::{Duration, Instant};

/// (site, waited, waits)
pub type Waits = Vec<(&'static Location<'static>, Duration, u64)>;

thread_local! {
    static MINE: RefCell<Waits> = const { RefCell::new(Vec::new()) };
}

/// All threads: (thread name, site) -> (waited, waits). Taken only after a wait.
static ALL: Mutex<Vec<(String, &'static Location<'static>, Duration, u64)>> = Mutex::new(Vec::new());

/// `m.lock()`, timing the wait when the lock is held by another thread.
#[track_caller]
pub fn lock<T>(m: &Mutex<T>) -> LockResult<MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => return Ok(g),
        Err(TryLockError::Poisoned(p)) => return Err(p),
        Err(TryLockError::WouldBlock) => {}
    }
    let site = Location::caller();
    let t0 = Instant::now();
    let r = m.lock();
    note(site, t0.elapsed());
    r
}

/// Adds a wait timed elsewhere (a condvar or a channel the caller waited on) to the tables.
#[track_caller]
pub fn add(d: Duration) {
    note(Location::caller(), d);
}

fn note(site: &'static Location<'static>, d: Duration) {
    MINE.with(|w| {
        let mut w = w.borrow_mut();
        match w.iter_mut().find(|e| std::ptr::eq(e.0, site)) {
            Some(e) => {
                e.1 += d;
                e.2 += 1;
            }
            None => w.push((site, d, 1)),
        }
    });
    let t = std::thread::current();
    let name = t.name().unwrap_or("?");
    let mut all = ALL.lock().unwrap_or_else(|p| p.into_inner());
    match all.iter_mut().find(|e| std::ptr::eq(e.1, site) && e.0 == name) {
        Some(e) => {
            e.2 += d;
            e.3 += 1;
        }
        None => all.push((name.to_string(), site, d, 1)),
    }
}

/// The calling thread's waits since the last call, longest first.
pub fn take_thread() -> Waits {
    let mut v = MINE.with(|w| std::mem::take(&mut *w.borrow_mut()));
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    v
}

/// All threads' waits since the last call, longest first: (thread, site, waited, waits).
pub fn take_all() -> Vec<(String, &'static Location<'static>, Duration, u64)> {
    let mut v = std::mem::take(&mut *ALL.lock().unwrap_or_else(|p| p.into_inner()));
    v.sort_by_key(|e| std::cmp::Reverse(e.2));
    v
}

/// One line: `file:line ms (n)`, the `top` longest, the rest summed.
pub fn report<'a>(v: impl Iterator<Item = (String, &'a Location<'a>, Duration, u64)>, top: usize) -> String {
    let mut out = String::new();
    let (mut rest_d, mut rest_n, mut total) = (Duration::ZERO, 0u64, Duration::ZERO);
    for (i, (who, site, d, n)) in v.enumerate() {
        total += d;
        if i < top {
            // Workspace-relative, `../` or absolute by how the crate was built: from the crate dir on.
            let f = site.file();
            let file = f.rsplit_once("greenfield/").map_or(f.trim_start_matches("../"), |(_, b)| b);
            if !out.is_empty() {
                out.push_str(", ");
            }
            if !who.is_empty() {
                out.push_str(&who);
                out.push(' ');
            }
            out.push_str(&format!("{file}:{} {:.1} ms ({n})", site.line(), d.as_secs_f64() * 1e3));
        } else {
            rest_d += d;
            rest_n += n;
        }
    }
    if rest_n > 0 {
        out.push_str(&format!(", rest {:.1} ms ({rest_n})", rest_d.as_secs_f64() * 1e3));
    }
    format!("{:.1} ms: {out}", total.as_secs_f64() * 1e3)
}

/// Time spent in umem operations and in the system calls inside them, by name (diagnostics,
/// streaming-3): what the state lock is held through, apart from what threads waited for it.
/// One static per call site (`span!`), added to with atomics: the title's mapping threads pass
/// through these some 15,000 times a second, and a shared table's mutex would be a lock of its own.
pub struct SpanSite {
    name: &'static str,
    ns: AtomicU64,
    n: AtomicU64,
    reg: Once,
}

static SITES: Mutex<Vec<&'static SpanSite>> = Mutex::new(Vec::new());

impl SpanSite {
    pub const fn new(name: &'static str) -> SpanSite {
        SpanSite { name, ns: AtomicU64::new(0), n: AtomicU64::new(0), reg: Once::new() }
    }

    pub fn start(&'static self) -> Span {
        self.reg.call_once(|| SITES.lock().unwrap_or_else(|p| p.into_inner()).push(self));
        Span { site: self, t0: Instant::now() }
    }
}

/// Times from now until it is dropped, into its site.
pub struct Span {
    site: &'static SpanSite,
    t0: Instant,
}

impl Drop for Span {
    fn drop(&mut self) {
        self.site.ns.fetch_add(self.t0.elapsed().as_nanos() as u64, Relaxed);
        self.site.n.fetch_add(1, Relaxed);
    }
}

/// `let _t = span!("name");` times the rest of the scope under `name`.
#[macro_export]
macro_rules! span {
    ($name:literal) => {{
        static SITE: $crate::lockwait::SpanSite = $crate::lockwait::SpanSite::new($name);
        SITE.start()
    }};
}

/// One line of the spans since the last call (sites of one name summed), longest first: `name ms (n)`.
pub fn take_spans() -> String {
    let mut v: Vec<(&'static str, u64, u64)> = Vec::new();
    for s in SITES.lock().unwrap_or_else(|p| p.into_inner()).iter() {
        let (ns, n) = (s.ns.swap(0, Relaxed), s.n.swap(0, Relaxed));
        match v.iter_mut().find(|e| e.0 == s.name) {
            Some(e) => {
                e.1 += ns;
                e.2 += n;
            }
            None => v.push((s.name, ns, n)),
        }
    }
    v.retain(|e| e.2 > 0);
    v.sort_by_key(|e| std::cmp::Reverse(e.1));
    v.iter().map(|(w, ns, n)| format!("{w} {:.1} ms ({n})", *ns as f64 / 1e6)).collect::<Vec<_>>().join(", ")
}

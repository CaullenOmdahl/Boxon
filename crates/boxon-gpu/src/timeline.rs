//! The title's queues: each runs its work in submission order, and holds it
//! back behind a wait (for a fence, or for a value a list waits for in
//! memory) until that is met.
//!
//! Work runs on the thread that submits it, as long as nothing holds the
//! queue back; else the submission returns, and the work runs on the thread
//! that meets the wait. One title thread submits to all queues, waits before
//! what they wait for, so a submission never blocks.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::fence::Held;

/// Lists of one submission still to run.
pub(crate) trait Lists: Send {
    /// How many of the first may run now: those that wait for nothing (what
    /// an earlier one writes counts once that ran).
    fn ready(&self) -> usize;
    fn len(&self) -> usize;
    /// Whether background list translation is still running (`BOXON_THIN=1`)
    /// so no ready lists are available yet without blocking.
    fn translating(&self) -> bool {
        false
    }
    /// Writes what the first, not ready, writes before its wait, if it does
    /// no work before that; whether it wrote anything. Two queues may meet
    /// this way halfway through a list each.
    fn early(&mut self) -> bool {
        false
    }
    /// Takes the first `n`, to be run.
    fn take(&mut self, n: usize) -> Box<dyn FnOnce()>;
    /// Runs the first `n` directly without boxing when `n == len`.
    fn run(&mut self, n: usize) {
        (self.take(n))();
    }
    /// What the first waits for (for the log).
    fn waits(&self) -> String;
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
    fn merge(&mut self, _other: &mut dyn Lists) -> bool {
        false
    }
}

/// One step of a queue's work.
pub(crate) enum Op {
    /// Holds back what follows until the fence reaches the value.
    Wait(Held, u64),
    Signal(Held, u64),
    Lists(Box<dyn Lists>),
    Work(Box<dyn FnOnce() + Send>),
    Present(Box<dyn FnOnce() + Send>),
}

#[derive(Default)]
pub(crate) struct Timeline {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    ops: VecDeque<Op>,
    /// A thread runs the queue's work.
    busy: bool,
    /// Since when the first op is held back.
    held: Option<Instant>,
}

/// Every queue with a timeline.
static QUEUES: Mutex<Vec<Arc<Timeline>>> = Mutex::new(Vec::new());
/// How many queues are held back.
static HELD: AtomicU64 = AtomicU64::new(0);

/// How long queues may be held back while none of them moves. A wait whose
/// value only comes from later work of the same list, or from work that was
/// dropped, is never met: past this its list runs all the same.
const LIMIT: Duration = Duration::from_secs(2);

/// Whether an unwaited host submission is still to be finished.
fn finishing() -> bool {
    #[cfg(windows)]
    return crate::host::has_in_flight();
    #[cfg(not(windows))]
    false
}

/// Waits for the unwaited host submissions and finishes them.
fn finish() {
    #[cfg(windows)]
    crate::host::wait_in_flight_if_ready();
}

/// Whether a title fence signalled behind an unwaited host submission is
/// signalled when finished (`BOXON_LATE_SIGNALS=1`, off by default).
fn late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(windows)
        && !cfg!(test)
        && *ON.get_or_init(|| boxon_core::env::var_os("BOXON_LATE_SIGNALS").is_some_and(|v| v == "1"))
}

fn async_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    late()
        && *ON.get_or_init(|| boxon_core::env::var_os("BOXON_ASYNC_WAIT").is_some_and(|v| v == "1"))
}

static LATE: Mutex<VecDeque<(u64, Held, u64)>> = Mutex::new(VecDeque::new());

fn signal_late(fence: Held, value: u64) {
    #[cfg(windows)]
    let target = crate::host::in_flight_fence();
    #[cfg(not(windows))]
    let target = 0;
    {
        let mut owed = LATE.lock().unwrap_or_else(|e| e.into_inner());
        if target != 0 || !owed.is_empty() {
            owed.push_back((target, fence, value));
            drop(owed);
            #[cfg(windows)]
            if crate::host::finished_fence() >= target {
                deliver(crate::host::finished_fence());
            }
            finisher::ask();
            return;
        }
    }
    fence.signal(value);
}

pub(crate) fn deliver(finished: u64) {
    let mut due = Vec::new();
    {
        let mut owed = LATE.lock().unwrap_or_else(|e| e.into_inner());
        while owed.front().is_some_and(|(target, ..)| *target <= finished) {
            due.extend(owed.pop_front());
        }
    }
    if due.is_empty() {
        return;
    }
    for (_, fence, value) in due {
        fence.signal(value);
    }
    crate::fence::wake();
    finisher::ask();
}

mod finisher {
    use std::sync::{Condvar, Mutex, Once};

    static ASKED: Mutex<bool> = Mutex::new(false);
    static MORE: Condvar = Condvar::new();

    pub(super) fn ask() {
        static START: Once = Once::new();
        START.call_once(|| {
            if let Err(error) = std::thread::Builder::new().name("boxon-finish".into()).spawn(run) {
                tracing::warn!(%error, "no thread to finish host submissions");
            }
        });
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = true;
        MORE.notify_one();
    }

    fn run() {
        loop {
            {
                let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
                while !*asked {
                    asked = MORE.wait(asked).unwrap_or_else(|e| e.into_inner());
                }
                *asked = false;
            }
            super::pump();
            #[cfg(windows)]
            {
                crate::host::finish_in_flight_apart();
                super::deliver(crate::host::finished_fence());
            }
            super::pump();
        }
    }
}

/// Whether any queue is held back.
pub(crate) fn held() -> bool {
    HELD.load(Ordering::SeqCst) > 0
}

/// Whether any queue has work still to run.
pub(crate) fn active() -> bool {
    queues().iter().any(|q| !q.idle())
        || !LATE.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || {
            #[cfg(windows)]
            {
                crate::host::has_in_flight()
            }
            #[cfg(not(windows))]
            {
                false
            }
        }
}

/// Submissions and presents queued for the `boxon-submit` worker thread.
static SUBMIT_ASKED: AtomicU64 = AtomicU64::new(0);
static SUBMIT_SERVED: AtomicU64 = AtomicU64::new(0);
static PENDING_RUNS: AtomicUsize = AtomicUsize::new(0);
static PENDING_PRESENTS: AtomicUsize = AtomicUsize::new(0);
static SUBMIT_WAITERS: AtomicUsize = AtomicUsize::new(0);
static SUBMIT_SLEEPING: AtomicBool = AtomicBool::new(false);
static SUBMIT_WOKE: AtomicBool = AtomicBool::new(false);
static SUBMIT_WAKE_LOCK: Mutex<()> = Mutex::new(());
static SUBMIT_MOVED_LOCK: Mutex<()> = Mutex::new(());
static SUBMIT_WAKE: std::sync::Condvar = std::sync::Condvar::new();
static SUBMIT_MOVED: std::sync::Condvar = std::sync::Condvar::new();

thread_local! {
    static ON_SUBMIT_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn submit_depth() -> usize {
    static DEPTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        boxon_core::env::var_result("BOXON_SUBMIT_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(1)
    })
}

fn submit_frames() -> usize {
    static FRAMES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FRAMES.get_or_init(|| {
        boxon_core::env::var_result("BOXON_SUBMIT_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// Whether timeline work runs on a dedicated `boxon-submit` worker thread
/// so title recording overlaps host submission `preparing` (`BOXON_SUBMIT_THREAD=0` disables).
pub(crate) fn submit_off_thread() -> bool {
    if cfg!(test) {
        return false;
    }
    #[cfg(windows)]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            if !crate::host::relay() {
                return false;
            }
            let enabled = boxon_core::env::var_os("BOXON_SUBMIT_THREAD").is_none_or(|v| v != "0");
            if enabled {
                start_submit_worker()
            } else {
                false
            }
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn start_submit_worker() -> bool {
    static STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STARTED.get_or_init(|| {
        let worker = || {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
            };
            // SAFETY: sets priority on this newly spawned worker thread only.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            ON_SUBMIT_THREAD.with(|c| c.set(true));
            let mut all: Vec<Arc<Timeline>> = Vec::new();
            loop {
                let served = SUBMIT_SERVED.load(Ordering::Acquire);
                if SUBMIT_ASKED.load(Ordering::Acquire) == served
                    && !SUBMIT_WOKE.load(Ordering::Acquire)
                {
                    let mut spins = 0u32;
                    let spin_deadline = Instant::now() + Duration::from_micros(40);
                    while SUBMIT_ASKED.load(Ordering::Acquire) == served
                        && !SUBMIT_WOKE.load(Ordering::Acquire)
                    {
                        for _ in 0..32 {
                            std::hint::spin_loop();
                        }
                        spins += 1;
                        if (spins & 15) == 0 && Instant::now() >= spin_deadline {
                            break;
                        }
                    }
                    if SUBMIT_ASKED.load(Ordering::Acquire) == served
                        && !SUBMIT_WOKE.load(Ordering::Acquire)
                    {
                        let mut g = SUBMIT_WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        SUBMIT_SLEEPING.store(true, Ordering::SeqCst);
                        while SUBMIT_ASKED.load(Ordering::SeqCst) == served
                            && !SUBMIT_WOKE.load(Ordering::SeqCst)
                        {
                            if !held() {
                                g = SUBMIT_WAKE.wait(g).unwrap_or_else(|e| e.into_inner());
                            } else {
                                let (next_g, out) = SUBMIT_WAKE
                                    .wait_timeout(g, Duration::from_micros(500))
                                    .unwrap_or_else(|e| e.into_inner());
                                g = next_g;
                                if out.timed_out() {
                                    break;
                                }
                            }
                        }
                        SUBMIT_SLEEPING.store(false, Ordering::Relaxed);
                    }
                }
                SUBMIT_WOKE.store(false, Ordering::Release);
                let asked = SUBMIT_ASKED.load(Ordering::Acquire);
                let moved = with_pump_lock(|| {
                    let mut moved = false;
                    loop {
                        let was_held = held();
                        all.clear();
                        {
                            let mut q = queues();
                            q.retain(|q| Arc::strong_count(q) > 1 || !q.idle());
                            all.extend(q.iter().cloned());
                        }
                        let mut step_moved = false;
                        for queue in &all {
                            step_moved |= queue.step(false);
                        }
                        let multi = all.len() > 1;
                        all.clear();
                        if !step_moved {
                            break;
                        }
                        moved = true;
                        crate::fence::wake();
                        if !multi || (!was_held && !held()) {
                            break;
                        }
                    }
                    if !moved && held() {
                        force();
                    }
                    moved
                });
                let _ = moved;
                SUBMIT_SERVED.fetch_max(asked, Ordering::SeqCst);
                if SUBMIT_WAITERS.load(Ordering::SeqCst) > 0 {
                    {
                        let _g = SUBMIT_MOVED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    }
                    SUBMIT_MOVED.notify_all();
                }
            }
        };
        match std::thread::Builder::new()
            .name("boxon-submit".into())
            .spawn(worker)
        {
            Ok(_) => {
                tracing::info!(
                    depth = submit_depth(),
                    frames = submit_frames(),
                    "submissions prepared on dedicated boxon-submit thread (BOXON_SUBMIT_THREAD=1)"
                );
                true
            }
            Err(error) => {
                tracing::warn!(%error, "could not spawn boxon-submit thread; falling back to inline submit");
                false
            }
        }
    })
}

pub(crate) fn wake_submit() {
    if ON_SUBMIT_THREAD.with(|c| c.get()) {
        return;
    }
    SUBMIT_WOKE.store(true, Ordering::SeqCst);
    if SUBMIT_SLEEPING.load(Ordering::SeqCst) {
        {
            let _g = SUBMIT_WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        }
        SUBMIT_WAKE.notify_one();
    }
}

impl Timeline {
    pub(crate) fn new() -> Arc<Timeline> {
        let timeline = Arc::new(Timeline::default());
        queues().push(timeline.clone());
        timeline
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Adds work to the queue and runs what can run, on every queue (or
    /// wakes `boxon-submit` when off-thread submission is active).
    pub(crate) fn submit(&self, op: Op) {
        let is_run = matches!(op, Op::Lists(_));
        let is_present = matches!(op, Op::Present(_));
        if submit_off_thread() {
            {
                let mut st = self.lock();
                if let Op::Lists(mut next) = op {
                    if let Some(Op::Lists(prev)) = st.ops.back_mut()
                        && prev.merge(&mut *next)
                    {
                    } else {
                        PENDING_RUNS.fetch_add(1, Ordering::Release);
                        st.ops.push_back(Op::Lists(next));
                    }
                } else {
                    if is_present {
                        PENDING_PRESENTS.fetch_add(1, Ordering::Release);
                    }
                    st.ops.push_back(op);
                }
            }
            let on_worker = ON_SUBMIT_THREAD.with(|c| c.get());
            let asked = SUBMIT_ASKED.fetch_add(1, Ordering::SeqCst) + 1;
            if !on_worker {
                if SUBMIT_SLEEPING.load(Ordering::SeqCst) {
                    {
                        let _g = SUBMIT_WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    }
                    SUBMIT_WAKE.notify_one();
                }
                if is_run {
                    let depth = submit_depth();
                    if PENDING_RUNS.load(Ordering::Acquire) > depth
                        && SUBMIT_SERVED.load(Ordering::Acquire) < asked
                    {
                        let mut g = SUBMIT_MOVED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        SUBMIT_WAITERS.fetch_add(1, Ordering::SeqCst);
                        while PENDING_RUNS.load(Ordering::SeqCst) > depth
                            && SUBMIT_SERVED.load(Ordering::SeqCst) < asked
                        {
                            g = SUBMIT_MOVED.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        SUBMIT_WAITERS.fetch_sub(1, Ordering::Relaxed);
                    }
                } else if is_present {
                    let frames = submit_frames();
                    if PENDING_PRESENTS.load(Ordering::Acquire) > frames
                        && (!held() || SUBMIT_SERVED.load(Ordering::Acquire) < asked)
                    {
                        let mut g = SUBMIT_MOVED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        SUBMIT_WAITERS.fetch_add(1, Ordering::SeqCst);
                        while PENDING_PRESENTS.load(Ordering::SeqCst) > frames
                            && (!held() || SUBMIT_SERVED.load(Ordering::SeqCst) < asked)
                        {
                            g = SUBMIT_MOVED.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        SUBMIT_WAITERS.fetch_sub(1, Ordering::Relaxed);
                    }
                }
            }
            return;
        }
        self.lock().ops.push_back(op);
        pump();
    }

    /// Whether work submitted now would run at once.
    pub(crate) fn idle(&self) -> bool {
        let s = self.lock();
        s.ops.is_empty() && !s.busy
    }

    /// Runs what can run on this queue; whether anything did. `force`: the
    /// first op runs whether or not its wait is met.
    fn step(&self, mut force: bool) -> bool {
        enum StepWork {
            Finish,
            Signal(Held, u64),
            Fn(Box<dyn FnOnce() + Send>),
            Taken(Box<dyn FnOnce()>),
            ListsAll(Box<dyn Lists>, usize),
        }
        fn run_signal(fence: Held, value: u64) {
            #[cfg(windows)]
            if crate::host::relay() {
                match crate::host::late_signal(fence, value) {
                    Ok(()) => return,
                    Err((fence, value)) => {
                        crate::host::wait_in_flight_if_ready();
                        fence.signal(value);
                        return;
                    }
                }
            }
            if late() {
                return signal_late(fence, value);
            }
            #[cfg(windows)]
            crate::host::wait_in_flight_if_ready();
            fence.signal(value);
        }
        let mut moved = false;
        loop {
            let mut s = self.lock();
            if s.busy {
                return moved;
            }
            let (popped_lists, is_present_op, work): (usize, bool, StepWork) =
                match s.ops.front_mut() {
                    None => {
                        s.hold(false);
                        return moved;
                    }
                    Some(Op::Wait(fence, value)) => {
                        let met = fence.reached(*value) || {
                            #[cfg(windows)]
                            {
                                crate::host::relay() && fence.queued_reached(*value)
                            }
                            #[cfg(not(windows))]
                            {
                                false
                            }
                        };
                        if !met && !force {
                            // What it waits for may be what an unwaited
                            // submission still owes (its bottom-of-pipe writes):
                            // that one is finished first, then this is looked
                            // at again. Without this the queue stood until the
                            // wait was forced, two seconds a frame.
                            if !finishing() {
                                s.hold(true);
                                return moved;
                            }
                            #[cfg(windows)]
                            if crate::host::relay() {
                                s.hold(true);
                                return moved;
                            }
                            if async_wait() {
                                s.hold(true);
                                drop(s);
                                finisher::ask();
                                return moved;
                            }
                            (0, false, StepWork::Finish)
                        } else {
                            let op = s.ops.pop_front();
                            s.hold(false);
                            drop(s);
                            drop(op);
                            progress();
                            (moved, force) = (true, false);
                            continue;
                        }
                    }
                    Some(Op::Lists(lists)) => {
                        let (ready, len, translating) =
                            (lists.ready(), lists.len(), lists.translating());
                        let n = if force && !translating {
                            ready.max(1)
                        } else {
                            ready
                        }
                        .min(len);
                        if n == 0 && len > 0 {
                            if translating {
                                return moved;
                            }
                            if lists.early() {
                                progress();
                                moved = true;
                                continue;
                            }
                            // As for a fence above.
                            if !finishing() {
                                s.hold(true);
                                return moved;
                            }
                            #[cfg(windows)]
                            if crate::host::relay() {
                                s.hold(true);
                                return moved;
                            }
                            if async_wait() {
                                s.hold(true);
                                drop(s);
                                finisher::ask();
                                return moved;
                            }
                            (0, false, StepWork::Finish)
                        } else if n < len {
                            let work = lists.take(n);
                            (0, false, StepWork::Taken(work))
                        } else {
                            let Some(Op::Lists(mut first)) = s.ops.pop_front() else {
                                unreachable!();
                            };
                            let mut popped = 1usize;
                            loop {
                                match s.ops.front_mut() {
                                    Some(Op::Wait(fence, value))
                                        if fence.reached(*value)
                                            || {
                                                #[cfg(windows)]
                                                {
                                                    crate::host::relay()
                                                        && fence.queued_reached(*value)
                                                }
                                                #[cfg(not(windows))]
                                                {
                                                    false
                                                }
                                            } =>
                                    {
                                        s.ops.pop_front();
                                    }
                                    Some(Op::Lists(_)) => {
                                        if let Some(Op::Lists(next)) = s.ops.front_mut()
                                            && next.ready() == next.len()
                                            && first.merge(&mut **next)
                                        {
                                            s.ops.pop_front();
                                            popped += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                    _ => break,
                                }
                            }
                            let total = first.len();
                            (popped, false, StepWork::ListsAll(first, total))
                        }
                    }
                    Some(Op::Signal(..) | Op::Work(_) | Op::Present(_)) => {
                        match s.ops.pop_front() {
                            Some(Op::Signal(fence, value)) => {
                                (0, false, StepWork::Signal(fence, value))
                            }
                            Some(Op::Work(work)) => (0, false, StepWork::Fn(work)),
                            Some(Op::Present(work)) => (0, true, StepWork::Fn(work)),
                            _ => return moved,
                        }
                    }
                };
            s.hold(false);
            s.busy = true;
            drop(s);
            match work {
                StepWork::Finish => finish(),
                StepWork::Signal(fence, value) => run_signal(fence, value),
                StepWork::Fn(work) => {
                    #[cfg(windows)]
                    if !crate::host::relay() {
                        crate::host::wait_in_flight_if_ready();
                    }
                    work();
                }
                StepWork::Taken(work) => work(),
                StepWork::ListsAll(mut lists, total) => lists.run(total),
            }
            self.lock().busy = false;
            if (popped_lists > 0 || is_present_op) && submit_off_thread() {
                if popped_lists > 0 {
                    PENDING_RUNS.fetch_sub(popped_lists, Ordering::SeqCst);
                }
                if is_present_op {
                    PENDING_PRESENTS.fetch_sub(1, Ordering::SeqCst);
                }
                if SUBMIT_WAITERS.load(Ordering::SeqCst) > 0 {
                    {
                        let _g = SUBMIT_MOVED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    }
                    SUBMIT_MOVED.notify_all();
                }
            }
            progress();
            (moved, force) = (true, false);
        }
    }
}

impl State {
    fn hold(&mut self, hold: bool) {
        match (hold, self.held) {
            (true, None) => {
                self.held = Some(Instant::now());
                HELD.fetch_add(1, Ordering::SeqCst);
                watch();
            }
            (false, Some(since)) => {
                self.held = None;
                HELD.fetch_sub(1, Ordering::SeqCst);
                static COUNT: AtomicU64 = AtomicU64::new(0);
                let count = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                if count <= 8 || count.is_power_of_two() {
                    let ms = since.elapsed().as_millis();
                    tracing::info!(count, ms, "a queue waited for another's work");
                }
            }
            _ => {}
        }
    }
}

fn queues() -> MutexGuard<'static, Vec<Arc<Timeline>>> {
    QUEUES.lock().unwrap_or_else(|e| e.into_inner())
}

static PUMP_LOCK: Mutex<()> = Mutex::new(());
thread_local! {
    static IN_PUMP: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn with_pump_lock<R>(f: impl FnOnce() -> R) -> R {
    if IN_PUMP.with(|c| c.get()) > 0 {
        return f();
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            IN_PUMP.with(|c| c.set(c.get().saturating_sub(1)));
        }
    }
    let _lock = PUMP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_PUMP.with(|c| c.set(c.get() + 1));
    let _guard = Guard;
    f()
}

/// Runs what can run on every queue, until none moves: what one ran may be
/// what another waits for.
pub(crate) fn pump() {
    if IN_PUMP.with(|c| c.get()) > 0 {
        return;
    }
    with_pump_lock(|| loop {
        // Queues the title released go once they have run everything.
        let all = {
            let mut queues = queues();
            queues.retain(|q| Arc::strong_count(q) > 1 || !q.idle());
            queues.clone()
        };
        let mut moved = false;
        for queue in &all {
            moved |= queue.step(false);
        }
        if !moved {
            return;
        }
        crate::fence::wake();
    });
}

/// When a queue last ran something.
static MOVED_SEQ: AtomicU64 = AtomicU64::new(0);
static FORCE_OBSERVED: Mutex<Option<(u64, Instant)>> = Mutex::new(None);

fn progress() {
    MOVED_SEQ.fetch_add(1, Ordering::Relaxed);
}

static WAKE_LOCK: Mutex<bool> = Mutex::new(false);
static WAKE_CV: std::sync::Condvar = std::sync::Condvar::new();

pub(crate) fn wake() {
    if submit_off_thread() {
        wake_submit();
        return;
    }
    if held() {
        *WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner()) = true;
        WAKE_CV.notify_one();
    }
}

/// Starts the thread that looks at what holds queues back: values the CPU
/// writes to memory wake nothing.
fn watch() {
    if submit_off_thread() {
        return;
    }
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Ordering::Relaxed) {
        let started = std::thread::Builder::new()
            .name("boxon-queues".into())
            .spawn(|| {
                loop {
                    {
                        let mut woke = WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        if !*woke {
                            if held() {
                                let (g, _) = WAKE_CV
                                    .wait_timeout(woke, Duration::from_micros(500))
                                    .unwrap_or_else(|e| e.into_inner());
                                woke = g;
                            } else {
                                woke = WAKE_CV.wait(woke).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                        *woke = false;
                    }
                    if held() {
                        with_pump_lock(|| {
                            pump();
                            force();
                        });
                    }
                }
            });
        if let Err(error) = started {
            tracing::warn!(%error, "no thread for held back queues");
        }
    }
    *WAKE_LOCK.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WAKE_CV.notify_one();
}

/// Runs the op held back longest, if nothing moved for `LIMIT`.
fn force() {
    let seq = MOVED_SEQ.load(Ordering::Acquire);
    let quiet = {
        let mut obs = FORCE_OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
        match *obs {
            Some((last_seq, at)) if last_seq == seq => at.elapsed() > LIMIT,
            _ => {
                *obs = Some((seq, Instant::now()));
                false
            }
        }
    };
    let all = queues().clone();
    if !quiet || all.iter().any(|q| q.lock().busy) {
        return;
    }
    let oldest = all
        .iter()
        .filter_map(|q| Some((q.lock().held?, q)))
        .min_by_key(|(since, _)| *since);
    let Some((since, queue)) = oldest.filter(|(since, _)| since.elapsed() > LIMIT) else {
        return;
    };
    static FORCED: AtomicU64 = AtomicU64::new(0);
    let forced = FORCED.fetch_add(1, Ordering::Relaxed) + 1;
    if forced <= 32 || forced.is_power_of_two() {
        let waits = match queue.lock().ops.front() {
            Some(Op::Lists(lists)) => lists.waits(),
            Some(Op::Wait(_, value)) => format!("a fence to reach {value}"),
            _ => String::new(),
        };
        for (i, q) in all.iter().enumerate() {
            let s = q.lock();
            for (k, op) in s.ops.iter().enumerate().take(12) {
                let text = match op {
                    Op::Lists(lists) => lists.waits(),
                    Op::Wait(_, v) => format!("fence wait {v}"),
                    Op::Signal(_, v) => format!("signal {v}"),
                    Op::Work(_) => "work".into(),
                    Op::Present(_) => "present".into(),
                };
                tracing::info!("queue {i} op {k}: {text}");
            }
        }
        tracing::warn!(
            forced,
            ms = since.elapsed().as_millis(),
            waits,
            "a wait was never met: its work runs all the same"
        );
    }
    queue.step(true);
    crate::fence::wake();
}

#[cfg(test)]
mod tests {
    use super::*;

    type Log = Arc<Mutex<Vec<(u64, u64)>>>;

    /// Lists as (value to wait for at the address, value to write there).
    struct Fake {
        at: Arc<AtomicU64>,
        lists: VecDeque<(u64, u64)>,
        log: Log,
    }

    impl Lists for Fake {
        fn ready(&self) -> usize {
            let value = self.at.load(Ordering::Acquire);
            self.lists.iter().take_while(|l| value >= l.0).count()
        }
        fn len(&self) -> usize {
            self.lists.len()
        }
        fn take(&mut self, n: usize) -> Box<dyn FnOnce()> {
            let run: Vec<_> = self.lists.drain(..n).collect();
            let (at, log) = (self.at.clone(), self.log.clone());
            Box::new(move || {
                for l in run {
                    log.lock().unwrap().push(l);
                    at.fetch_max(l.1, Ordering::AcqRel);
                }
            })
        }
        fn waits(&self) -> String {
            String::new()
        }
    }

    fn op(at: &Arc<AtomicU64>, log: &Log, lists: &[(u64, u64)]) -> Op {
        Op::Lists(Box::new(Fake {
            at: at.clone(),
            lists: lists.iter().copied().collect(),
            log: log.clone(),
        }))
    }

    fn until(what: impl Fn() -> bool) {
        let started = Instant::now();
        while !what() {
            assert!(started.elapsed() < Duration::from_secs(20), "still held back");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Compute submitted before the graphics it waits for, in two parts
    /// that wait for one another.
    #[test]
    fn work_runs_once_its_wait_is_met() {
        let (compute, graphics) = (Timeline::new(), Timeline::new());
        let at = Arc::new(AtomicU64::new(0));
        let log = Log::default();
        compute.submit(op(&at, &log, &[(1, 2), (3, 4)]));
        let done = Arc::new(AtomicBool::new(false));
        let mark = done.clone();
        compute.submit(Op::Work(Box::new(move || mark.store(true, Ordering::Release))));
        assert!(log.lock().unwrap().is_empty() && !compute.idle());
        graphics.submit(op(&at, &log, &[(0, 1), (2, 3)]));
        // The watching thread may run some of it.
        until(|| compute.idle() && graphics.idle());
        let order = log.lock().unwrap().clone();
        assert_eq!(order, [(0, 1), (1, 2), (2, 3), (3, 4)]);
        assert!(done.load(Ordering::Acquire));
    }

    /// A value the CPU writes wakes the queue, and a wait never met does not
    /// hold it back for good.
    #[test]
    fn queues_move_without_another_submission() {
        let queue = Timeline::new();
        let at = Arc::new(AtomicU64::new(0));
        let log = Log::default();
        queue.submit(op(&at, &log, &[(5, 0)]));
        assert!(log.lock().unwrap().is_empty());
        at.store(5, Ordering::Release);
        until(|| log.lock().unwrap().len() == 1);
        queue.submit(op(&at, &log, &[(6, 0)]));
        until(|| log.lock().unwrap().len() == 2);
        assert_eq!(at.load(Ordering::Acquire), 5);
    }
}

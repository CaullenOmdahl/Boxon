//! The translation pool (live): shader translations and rectangle geometry stages are made on
//! background threads (translate-dir and dxil-spirv are processes, 0.1-1 s each;
//! `VKB_TRANSLATE_THREADS`, 4), and what a pipeline still waits for of them.
//!
//! **The pool's threads are where the shader databases are read** (shaderdb.rs; hard rule, user
//! 2026-11-28: no file IO on the renderer). The renderer asks memory (`shader::Mem`) whether a
//! shader is translated; when memory does not know, a job here looks in the translator key's
//! database and translates only what is not there (`Tools::obtain`), and leaves the interface in
//! memory. The run's start read is a job here too (`shaderstore::read_start`).
//!
//! **A job has a typed state and a deadline** (audit A26). `Jobs` holds a keyed job's state
//! ([`Job`]: queued, running since, failed) until memory has its result. Before 2026-11-28 the
//! map held `Ok(())` for "queued or on a thread" and the pool ran jobs bare:
//! - a job that panicked (a cache meta of another shape, a poisoned lock) ended its thread and
//!   left its key `Ok(())`: its pipelines were "being made" for the rest of the run, and four
//!   panics ended all translation. Now the job runs under `catch_unwind` ([`start`]): the key
//!   becomes `Failed("translation job panicked: ..")`, counted ([`PANICS`]) and noted, and the
//!   thread goes on. The map's lock is taken poison-tolerant (`lock`): its entries are single
//!   inserts and removes, valid whatever panicked beside them.
//! - a job that hangs (translate-dir or dxil-probe not returning) had no deadline of its own:
//!   every draw of every pipeline that needs it waited `pipewait::STUCK` anew. A job running
//!   longer than that is stuck (`translations_pending`, `rect_stage`): its pipelines are not waited
//!   for (pipewait.rs `Being::Stuck`), counted ([`STUCK_JOBS`], once per job) and noted.
//!
//! Reference (rule 9): boxon-gpu-vk translates on the worker that makes the pipeline
//! (pipeline/host.rs `HostPipeline::new`, `s.translated()?`) and runs that make under
//! `catch_unwind` twice: pipeline/make.rs:87-98 ("a panic in a translation or in the host's
//! compiler is this pipeline's failure, not the worker's ... whoever waits for it is woken") and
//! the worker loop at 778-789 ("so that the worker lives on, the pipeline counts as failed").
//! vkback's pipeline workers had the guard (pipejob.rs `Workers::new`), the translation pool did
//! not. The reference's draws stop waiting at `wait_budget` (make.rs:281, 436) and are left out;
//! vkback waits where the reference drops (pipewait.rs says why), so its deadline is `STUCK`.
//!
//! Why a fixed pool: as boxon-gpu-vk translates on its fixed set of `boxon-pipelines` threads. A
//! thread (and so a translate-dir and a dxil-probe process) per shader made 1,000 and more
//! processes at once at the world switch, about 6 GB of RAM within seconds (live4-w6..w9: memguard
//! ended the runs).
//!
//! Left as it was: a translation that failed stays failed for the run (`Job::Failed`), also for
//! causes that pass (a full disk, a fork that failed under load). Not retried: nothing says
//! which failures pass; counted by the pipelines' own failure notes.

use crate::fx::HashMap;
use crate::pipewait::{Being, NotMade, STUCK};
use crate::{PipelineInfo, VulkanBackend};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// A keyed job that is not done (a done job has no entry: the cache has its result).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Job {
    /// Waiting for a thread.
    Queued,
    /// On a thread since then.
    Running(Instant),
    /// Ended with an error or a panic: its result will not come in this run.
    Failed(String),
}

/// Live: the jobs not done, by key (a shader's hash, `rectgs-<vs>-<ps>`).
pub(crate) type Jobs = Arc<Mutex<HashMap<String, Job>>>;

/// Jobs that panicked, and running jobs found past `STUCK` (each counted once), since the start.
pub static PANICS: AtomicU64 = AtomicU64::new(0);
pub static STUCK_JOBS: AtomicU64 = AtomicU64::new(0);
static FIRST_PANIC: OnceLock<String> = OnceLock::new();

/// "background jobs panicked N (first: ..), translation jobs found running past 60 s M" for the
/// periodic line.
pub fn report() -> String {
    let first = FIRST_PANIC.get().map(|f| format!(" (first: {f})")).unwrap_or_default();
    format!("background jobs panicked {}{first}, translation jobs found running past {} s {}", PANICS.load(Relaxed), STUCK.as_secs(), STUCK_JOBS.load(Relaxed))
}

/// The jobs' map, whatever panicked while holding it (see the module text).
#[track_caller]
fn lock(jobs: &Jobs) -> MutexGuard<'_, HashMap<String, Job>> {
    umem::lockwait::lock(jobs).unwrap_or_else(|e| e.into_inner())
}

/// The state of job `key`, if it is not done.
#[track_caller]
pub(crate) fn state(jobs: &Jobs, key: &str) -> Option<Job> {
    lock(jobs).get(key).cloned()
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| (*s).to_owned()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "no message".into())
}

fn count_panic(key: &str, msg: &str) {
    PANICS.fetch_add(1, Relaxed);
    if FIRST_PANIC.set(format!("{key}: {msg}")).is_ok() {
        eprintln!("vkback: ERROR background job {key} panicked ({msg}); what waited for it fails, its thread goes on");
    }
}

/// Runs a background thread's `job` so that a panic in it does not end the thread: counted
/// ([`PANICS`]) and said once. For threads that serve a queue others wait on (this pool, live's
/// container writer): one panic class, guarded at each of them (audit A26, rule 21).
pub(crate) fn guarded(what: &str, job: impl FnOnce()) {
    if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        count_panic(what, &panic_text(&*e));
    }
}

/// A queued translation job: its name and the closure to run.
type Task = (String, Box<dyn FnOnce() + Send>);

struct Pool {
    q: Mutex<std::collections::VecDeque<Task>>,
    queued: Condvar,
    done: (Mutex<u64>, Condvar),
}

fn pool() -> &'static Pool {
    static P: OnceLock<&'static Pool> = OnceLock::new();
    P.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool { q: Default::default(), queued: Default::default(), done: Default::default() }));
        let n = crate::envc!("VKB_TRANSLATE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| ccd::parallelism(ccd::Group::Offload).map_or(4, |n| (n / 3).clamp(4, 8)))
            .max(1);
        for i in 0..n {
            // INVARIANT (#268): `placed` pins first, before any work, so the thread never runs on its creator's mask.
            let _ = std::thread::Builder::new().name(format!("vkback-xlate{i}")).spawn(ccd::placed(ccd::Group::Offload, move || loop {
                let (key, job) = {
                    let mut g = umem::lockwait::lock(&p.q).unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(j) = g.pop_front() {
                            break j;
                        }
                        g = p.queued.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                };
                // A panic must not end the thread. Keyed jobs catch their own (`start`, which also
                // sets their state); this one is for the unkeyed ones (`queue`).
                guarded(if key.is_empty() { "(unkeyed job)" } else { &key }, job);
                *umem::lockwait::lock(&p.done.0).unwrap_or_else(|e| e.into_inner()) += 1;
                p.done.1.notify_all();
            }));
        }
        p
    })
}

/// Queues `job` (known by `key`, "" for none) on the pool: at the back, or first in line when a
/// draw waits for it (`front`), as boxon-gpu-vk pipeline/make.rs queues requested pipelines before
/// early ones (`start(p, REQUESTED)` against `start(p, EARLY)`).
pub(crate) fn queue(key: String, front: bool, job: Box<dyn FnOnce() + Send>) {
    let p = pool();
    let mut q = umem::lockwait::lock(&p.q).unwrap_or_else(|e| e.into_inner());
    if front {
        q.push_front((key, job));
    } else {
        q.push_back((key, job));
    }
    drop(q);
    p.queued.notify_one();
}

/// Starts `work` as job `key` unless a job of that key is not done yet: `Queued` now, `Running`
/// on its thread, then gone (Ok), `Failed` (Err) or `Failed` and counted (a panic).
pub(crate) fn start(jobs: &Jobs, key: String, front: bool, work: impl FnOnce() -> Result<(), String> + Send + 'static) {
    {
        let mut st = lock(jobs);
        if st.contains_key(&key) {
            return;
        }
        st.insert(key.clone(), Job::Queued);
    }
    let jobs = jobs.clone();
    queue(key.clone(), front, Box::new(move || run(&jobs, &key, work)));
}

/// A keyed job on its thread (`start`).
fn run(jobs: &Jobs, key: &str, work: impl FnOnce() -> Result<(), String>) {
    let t0 = Instant::now();
    lock(jobs).insert(key.to_owned(), Job::Running(t0));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
    crate::frec::add(crate::frec::C::XlateN, 1);
    crate::frec::add(crate::frec::C::XlateUs, t0.elapsed().as_micros() as u64);
    let mut st = lock(jobs);
    match r {
        Ok(Ok(())) => {
            st.remove(key);
        }
        Ok(Err(e)) => {
            st.insert(key.to_owned(), Job::Failed(e));
        }
        Err(p) => {
            let msg = panic_text(&*p);
            count_panic(key, &msg);
            st.insert(key.to_owned(), Job::Failed(format!("translation job panicked: {msg}")));
        }
    }
}

/// A queued job `key` (queued by the warm-up) is first in line now; nothing if a thread has it.
pub(crate) fn promote(key: &str) {
    let p = pool();
    let mut q = umem::lockwait::lock(&p.q).unwrap_or_else(|e| e.into_inner());
    if let Some(i) = q.iter().position(|(k, _)| k == key)
        && i > 0 {
            let j = q.remove(i).unwrap();
            q.push_front(j);
        }
}

/// Sleeps until a job ends or `timeout` passes.
pub(crate) fn wait(timeout: Duration) {
    let p = pool();
    let g = umem::lockwait::lock(&p.done.0).unwrap_or_else(|e| e.into_inner());
    let seen = *g;
    let _ = p.done.1.wait_timeout_while(g, timeout, |n| *n == seen);
}

/// What a waiter does about job `key` in state `job`: `Err` when its result will not come (failed)
/// or is not waited for (running past `STUCK`: said once per job through `first_seen_stuck`).
fn judge(job: &Job, now: Instant) -> Result<(), JobErr> {
    match job {
        Job::Failed(e) => Err(JobErr::Failed(e.clone())),
        Job::Running(since) if now.saturating_duration_since(*since) >= STUCK => Err(JobErr::Stuck(now.saturating_duration_since(*since))),
        Job::Queued | Job::Running(_) => Ok(()),
    }
}

#[derive(Debug, PartialEq)]
enum JobErr {
    Failed(String),
    Stuck(Duration),
}

impl VulkanBackend {
    /// A job found running past `STUCK`: counted and noted once per job, and its pipeline is not
    /// waited for.
    fn job_stuck(&mut self, key: &str, running: Duration) -> NotMade {
        if self.pipes.hold.stuck_jobs.insert(key.to_owned()) {
            STUCK_JOBS.fetch_add(1, Relaxed);
            self.note("translation job running past 60 s (its pipelines are not waited for; their draws are dropped, counted)", || format!("{key}: {:.0} s", running.as_secs_f64()));
        }
        NotMade::Being(Being::Stuck)
    }

    /// Live: queues a job for each of `info`'s shaders memory does not have translated (first in
    /// line when a draw waits, `front`): it reads the database or translates (`Tools::obtain`).
    /// Whether any is not done yet. A shader whose container is not known yet
    /// (`live::container_queue` hashes them) counts as pending. Asks memory only: no file or
    /// database is touched here. `Err`: a translation failed, or runs past `STUCK`.
    pub(crate) fn translations_pending(&mut self, info: &PipelineInfo, front: bool) -> Result<bool, NotMade> {
        let mut pending = false;
        for (_, idx) in &info.shaders {
            let (cstage, hash) = self.cfg.shaders[*idx as usize].clone();
            if self.cfg.tools.ready(&cstage, &hash).is_some() {
                continue;
            }
            if !self.cfg.tools.container_written(&cstage, &hash) {
                pending = true;
                continue;
            }
            match state(&self.pipes.translating, &hash) {
                Some(job) => match judge(&job, Instant::now()) {
                    Err(JobErr::Failed(e)) => return Err(NotMade::Failed(format!("{cstage} {hash}: {e}"))),
                    Err(JobErr::Stuck(t)) => return Err(self.job_stuck(&hash, t)),
                    Ok(()) => {
                        if front {
                            promote(&hash);
                        }
                    }
                },
                None => {
                    // Done meanwhile (the job's entry goes once memory has it).
                    if self.cfg.tools.ready(&cstage, &hash).is_some() {
                        continue;
                    }
                    let tools = self.cfg.tools.clone();
                    start(&self.pipes.translating, hash.clone(), front, move || tools.obtain(&cstage, &hash).map(|_| ()));
                }
            }
            pending = true;
        }
        Ok(pending)
    }

    /// The geometry stage of a pipeline made for rectangle lists (topology type 19), as boxon-gpu-vk's
    /// pipeline/host.rs gives one (`rect_gs`, from `boxon_vkshader::emit::rect_list_gs`): it
    /// completes each rectangle from the three vertices the vertex shader made, so direct, indexed
    /// and indirect rectangles all draw whole. `Ok(None)`: no rectangle pipeline, or the stage
    /// could not be made (the draws fall back as boxon-gpu-vk's `draw` does without one, noted).
    /// Live: read from the database or made on the translation threads (the renderer asks memory,
    /// `Tools::rect_ready`); a draw (`wait`) waits for it as for the pipeline, as
    /// boxon-gpu-vk makes it inside the pipeline make its draw waits for (pipeline/host.rs:756-763
    /// in `HostPipeline::new`, waited in pipeline/make.rs `ready`); without a wait, or past it,
    /// the pipeline is being made (`Being::RectStage`).
    pub(crate) fn rect_stage(&mut self, info: &PipelineInfo, wait: bool) -> Result<Option<Arc<Vec<u32>>>, NotMade> {
        // The console's primitive topology type of rectangle pipelines (boxon-gpu-vk pipeline/host.rs
        // `const RECTANGLES: i32 = 19`, its guard `g.topology.0 == RECTANGLES`); their draws use
        // primitive topology 17.
        const RECT_PIPELINE: u32 = 19;
        if info.graphics.as_ref().is_none_or(|g| g.topology != RECT_PIPELINE) {
            return Ok(None);
        }
        let of = |want: &str| info.shaders.iter().find(|(st, _)| st == want).map(|(_, i)| self.cfg.shaders[*i as usize].clone());
        let Some(vs) = of("vertex") else { return Ok(None) };
        let ps = of("pixel");
        let ready = |be: &Self| be.cfg.tools.rect_ready(&vs.1, ps.as_ref().map(|p| p.1.as_str()));
        if let Some(code) = ready(self) {
            return Ok(Some(code));
        }
        let key = format!("rectgs-{}-{}", vs.1, ps.as_ref().map_or("none", |p| p.1.as_str()));
        if !self.live {
            return match self.cfg.tools.rect_gs((&vs.0, &vs.1), ps.as_ref().map(|p| (p.0.as_str(), p.1.as_str()))) {
                Ok(p) => Ok(Some(p)),
                Err(e) => {
                    self.note("rectangle geometry stage not made (rectangles fall back)", || e);
                    Ok(None)
                }
            };
        }
        loop {
            if let Some(code) = ready(self) {
                return Ok(Some(code));
            }
            match state(&self.pipes.translating, &key) {
                Some(job) => match judge(&job, Instant::now()) {
                    Err(JobErr::Failed(e)) => {
                        self.note("rectangle geometry stage not made (rectangles fall back)", || e);
                        return Ok(None);
                    }
                    Err(JobErr::Stuck(t)) => return Err(self.job_stuck(&key, t)),
                    Ok(()) => {
                        if wait {
                            promote(&key);
                        }
                    }
                },
                None => {
                    let (tools, vs, ps) = (self.cfg.tools.clone(), vs.clone(), ps.clone());
                    start(&self.pipes.translating, key.clone(), wait, move || tools.rect_gs((&vs.0, &vs.1), ps.as_ref().map(|p| (p.0.as_str(), p.1.as_str()))).map(|_| ()));
                }
            }
            if !wait || !self.wait_translation("wait: rectangle geometry stage") {
                return Err(NotMade::Being(Being::RectStage));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for(jobs: &Jobs, key: &str, want: impl Fn(Option<&Job>) -> bool) -> Option<Job> {
        for _ in 0..2000 {
            let s = state(jobs, key);
            if want(s.as_ref()) {
                return s;
            }
            wait(Duration::from_millis(5));
        }
        panic!("job {key} stayed {:?}", state(jobs, key));
    }

    /// Audit A26: a job that panics fails its key (counted) instead of leaving it "being made",
    /// and the pool's threads go on: more panics than threads, then a job that works.
    #[test]
    fn a_panicking_job_fails_its_key_and_the_pool_goes_on() {
        let jobs = Jobs::default();
        let before = PANICS.load(Relaxed);
        for i in 0..9 {
            start(&jobs, format!("panics-{i}"), false, move || panic!("meta of another shape {i}"));
        }
        for i in 0..9 {
            let s = wait_for(&jobs, &format!("panics-{i}"), |s| matches!(s, Some(Job::Failed(_))));
            assert_eq!(s, Some(Job::Failed(format!("translation job panicked: meta of another shape {i}"))));
        }
        assert!(PANICS.load(Relaxed) >= before + 9);
        assert!(report().contains("first: "));
        // Every thread is still there.
        start(&jobs, "works".into(), false, || Ok(()));
        assert_eq!(wait_for(&jobs, "works", |s| s.is_none()), None);
        start(&jobs, "fails".into(), true, || Err("translate-dir: no".into()));
        assert_eq!(wait_for(&jobs, "fails", |s| matches!(s, Some(Job::Failed(_)))), Some(Job::Failed("translate-dir: no".into())));
        // A failed key is not started again (`start` leaves a job that is not done alone).
        start(&jobs, "fails".into(), true, || Ok(()));
        assert_eq!(state(&jobs, "fails"), Some(Job::Failed("translate-dir: no".into())));
    }

    /// A panic while the map is locked must not take the renderer with it.
    #[test]
    fn a_poisoned_map_is_still_read() {
        let jobs = Jobs::default();
        lock(&jobs).insert("a".into(), Job::Queued);
        let j2 = jobs.clone();
        let _ = std::thread::spawn(move || {
            let _g = umem::lockwait::lock(&j2).unwrap();
            panic!("poison");
        })
        .join();
        assert!(jobs.is_poisoned());
        assert_eq!(state(&jobs, "a"), Some(Job::Queued));
    }

    #[test]
    fn a_job_has_a_deadline() {
        let t0 = Instant::now();
        assert_eq!(judge(&Job::Queued, t0 + STUCK * 2), Ok(()));
        assert_eq!(judge(&Job::Running(t0), t0 + STUCK - Duration::from_secs(1)), Ok(()));
        assert_eq!(judge(&Job::Running(t0), t0 + STUCK), Err(JobErr::Stuck(STUCK)));
        assert_eq!(judge(&Job::Failed("x".into()), t0), Err(JobErr::Failed("x".into())));
    }
}

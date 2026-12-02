//! Persistent spin-then-park worker pool for `live/execpar.rs`.

use super::*;

pub(super) struct ParJob {
    pub(super) kind: u8,
    pub(super) snap_ptr: usize,
    pub(super) specs_ptr: usize,
    pub(super) outs_ptr: usize,
    pub(super) order_ptr: usize,
    pub(super) len: usize,
    pub(super) next: AtomicUsize,
}

#[derive(Default)]
pub(super) struct PoolSync {
    pub(super) round: u64,
    pub(super) active_workers: usize,
    pub(super) claimed: usize,
    pub(super) running: usize,
    pub(super) parked: usize,
    pub(super) caller_waiting: bool,
    pub(super) job: Option<Arc<ParJob>>,
}

pub(super) struct ListPool {
    pub(super) round_atom: AtomicU64,
    pub(super) running_atom: AtomicUsize,
    pub(super) mu: Mutex<PoolSync>,
    pub(super) work_cv: Condvar,
    pub(super) done_cv: Condvar,
    spawned: Mutex<usize>,
}

pub(super) fn list_pool() -> &'static Arc<ListPool> {
    static POOL: OnceLock<Arc<ListPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        Arc::new(ListPool {
            round_atom: AtomicU64::new(0),
            running_atom: AtomicUsize::new(0),
            mu: Mutex::new(PoolSync::default()),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            spawned: Mutex::new(0),
        })
    })
}

pub(super) fn ensure_workers(pool: &Arc<ListPool>, want_helpers: usize) -> usize {
    let mut sp = umem::lockwait::lock(&pool.spawned).unwrap_or_else(|e| e.into_inner());
    while *sp < want_helpers {
        let idx = *sp + 1;
        let p = pool.clone();
        match std::thread::Builder::new()
            .name(format!("vkback-list{idx}"))
            .spawn(move || worker_main(p, idx))
        {
            Ok(_) => *sp += 1,
            Err(_) => break,
        }
    }
    (*sp).min(want_helpers)
}

fn worker_main(pool: Arc<ListPool>, _worker_idx: usize) {
    let mut rec = ListRec::new();
    let mut att_written = HashSet::default();
    let mut seen = 0u64;
    loop {
        for _ in 0..64 {
            if pool.round_atom.load(Ordering::Acquire) != seen {
                break;
            }
            std::hint::spin_loop();
        }
        let job = {
            let mut g = umem::lockwait::lock(&pool.mu).unwrap_or_else(|e| e.into_inner());
            loop {
                while g.round == seen || g.claimed >= g.active_workers || g.job.is_none() {
                    if g.round != seen {
                        seen = g.round;
                    }
                    g.parked += 1;
                    g = pool.work_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    g.parked -= 1;
                }
                seen = g.round;
                let j = g.job.as_ref().expect("ParJob checked above");
                if j.next.load(Ordering::Relaxed) >= j.len {
                    continue;
                }
                let j = j.clone();
                g.claimed += 1;
                g.running += 1;
                pool.running_atom.store(g.running, Ordering::Release);
                break j;
            }
        };
        drain_job(&job, &mut rec, &mut att_written);
        let mut g = umem::lockwait::lock(&pool.mu).unwrap_or_else(|e| e.into_inner());
        g.running -= 1;
        pool.running_atom.store(g.running, Ordering::Release);
        if g.running == 0 && g.caller_waiting {
            pool.done_cv.notify_one();
        }
    }
}

pub(super) struct PoolWait<'a>(pub(super) &'a ListPool);

impl Drop for PoolWait<'_> {
    fn drop(&mut self) {
        {
            let mut g = umem::lockwait::lock(&self.0.mu).unwrap_or_else(|e| e.into_inner());
            g.job = None;
            if g.running == 0 {
                return;
            }
        }
        for _ in 0..16384 {
            if self.0.running_atom.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = umem::lockwait::lock(&self.0.mu).unwrap_or_else(|e| e.into_inner());
        while g.running > 0 {
            g.caller_waiting = true;
            g = self.0.done_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            g.caller_waiting = false;
        }
    }
}

pub(super) fn drain_job(job: &ParJob, rec: &mut ListRec, att_written: &mut HashSet<u64>) {
    let _ = job.kind;
    let snap = unsafe { &*(job.snap_ptr as *const BackendSnap<'_>) };
    let specs = unsafe { std::slice::from_raw_parts(job.specs_ptr as *const TaskSpec<'_>, job.len) };
    let order = unsafe { std::slice::from_raw_parts(job.order_ptr as *const u32, job.len) };
    let outs_base = job.outs_ptr as *mut ListOut;
    loop {
        let slot = job.next.fetch_add(1, Ordering::Relaxed);
        if slot >= job.len {
            break;
        }
        let idx = order[slot] as usize;
        let out = unsafe { &mut *outs_base.add(idx) };
        record_one_list(snap, &specs[idx], rec, att_written, out);
    }
}

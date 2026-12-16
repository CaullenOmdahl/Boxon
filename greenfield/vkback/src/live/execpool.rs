//! Persistent spin-then-park worker pool for `live/execpar.rs`.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct ResolvedAtt {
    pub(super) view: vk::ImageView,
    pub(super) image: vk::Image,
    pub(super) opt_layout: bool,
    pub(super) ext: vk::Extent2D,
    pub(super) layers: u32,
    pub(super) has_stencil: bool,
}

pub(super) struct PreTargetCall {
    pub(super) call_idx: u32,
    pub(super) rts: [TargetRef; 8],
    pub(super) rt_views: [Option<ResolvedAtt>; 8],
    pub(super) rt_fmts: [vk::Format; 8],
    pub(super) n_rts: u8,
    pub(super) depth: Option<(TargetRef, ResolvedAtt)>,
    pub(super) depth_fmt: vk::Format,
}

/// A `RSSetShadingRateImage` (#214) resolved by Stage 1 (`VulkanBackend::vrs_attachment`): the worker
/// cannot create views. Never a reason for the serial path: an image the device cannot use is `att: None`
/// (counted), so the list runs in parallel with full rate on its draws.
pub(super) struct PreVrsImage {
    pub(super) call_idx: u32,
    pub(super) att: Option<crate::dev::vrs::VrsAtt>,
}

pub(super) struct PreClearCall {
    pub(super) call_idx: u32,
    pub(super) target: TargetRef,
    pub(super) att: Option<ResolvedAtt>,
    /// A UAV clear (`ClearUavUint` / `ClearUavFloat`, #213), resolved by Stage 1
    /// (`VulkanBackend::plan_uav_clear`); `target` and `att` are unused for it. It shares the clears'
    /// slab and cursor: each clear call, of either kind, owns one entry in stream order.
    pub(super) uav: Option<crate::uavclear::UavPlan>,
}

pub(super) enum PreparedTexCopy {
    BufToImg { call_idx: u32, src_buf: vk::Buffer, dst_img: vk::Image, dst_opt: bool, region: vk::BufferImageCopy },
    ImgToImg { call_idx: u32, src_img: vk::Image, src_opt: bool, dst_img: vk::Image, dst_opt: bool, region: vk::ImageCopy },
    Resolve { call_idx: u32, src_img: vk::Image, src_opt: bool, dst_img: vk::Image, dst_opt: bool, region: vk::ImageResolve },
}

impl PreparedTexCopy {
    #[inline]
    pub(super) fn call_idx(&self) -> u32 {
        match *self {
            Self::BufToImg { call_idx, .. } | Self::ImgToImg { call_idx, .. } | Self::Resolve { call_idx, .. } => call_idx,
        }
    }
}

pub(super) struct TaskSpec<'a> {
    pub(super) list_id: u64,
    pub(super) calls: &'a [Rec],
    pub(super) args_buf: &'a [u8],
    pub(super) entry_sync: SyncCarry,
    pub(super) scratch_base: u64,
    pub(super) clamp_head_base: u64,
    pub(super) targets: std::ops::Range<usize>,
    pub(super) clears: std::ops::Range<usize>,
    pub(super) vrs_imgs: std::ops::Range<usize>,
    pub(super) tex_copies: std::ops::Range<usize>,
    pub(super) exact_reads: std::ops::Range<usize>,
    pub(super) texback_ids: std::ops::Range<usize>,
}

#[derive(Default)]
pub(super) struct WorkerScratch {
    pub(super) pro_root_uavs: Vec<u64>,
    pub(super) epoch_clamps: Vec<[u8; 32]>,
    /// The open clamp window's site in the body tape (`clampbatch.rs`); None in the prologue-CB layout.
    pub(super) clamp_site: Option<crate::clampbatch::Site>,
    pub(super) exact_due: Vec<(crate::exact::Key, u64)>,
    pub(super) exact_copied: Vec<(crate::exact::Key, u64)>,
    /// Per-worker contiguous DGC token-stream sub-chunk (`#468`).
    pub(super) dgc_chunk: super::dgc::WorkerStreamChunk,
    /// Reusable buffered sequence list for open DGC runs (`#468`, zero steady-state allocs).
    pub(super) dgc_seqs: Vec<super::dgc::PendingSeq>,
}

#[derive(Default)]
pub(super) struct Stage1Slabs {
    pub(super) targets: Vec<PreTargetCall>,
    pub(super) clears: Vec<PreClearCall>,
    pub(super) vrs_imgs: Vec<PreVrsImage>,
    pub(super) tex_copies: Vec<PreparedTexCopy>,
    pub(super) exact_reads: Vec<(u32, crate::exact::Key, u64)>,
    pub(super) texback_ids: Vec<u64>,
    pub(super) exact_slots: Vec<(u32, u32, crate::exact::Key, u64)>,
    pub(super) miss_calls: Vec<u32>,
    /// Time in `precheck_one_list_slots` and deduplicated slot reads it checked, this `Execute` batch (#269).
    pub(super) precheck: std::time::Duration,
    pub(super) slots_checked: u64,
}

impl Stage1Slabs {
    #[inline]
    pub(super) fn marks(&self) -> (usize, usize, usize, usize, usize, usize) {
        (self.targets.len(), self.clears.len(), self.tex_copies.len(), self.exact_reads.len(), self.texback_ids.len(), self.vrs_imgs.len())
    }

    #[inline]
    pub(super) fn rollback(&mut self, m: (usize, usize, usize, usize, usize, usize)) {
        self.targets.truncate(m.0);
        self.clears.truncate(m.1);
        self.tex_copies.truncate(m.2);
        self.exact_reads.truncate(m.3);
        self.texback_ids.truncate(m.4);
        self.vrs_imgs.truncate(m.5);
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.targets.clear();
        self.clears.clear();
        self.tex_copies.clear();
        self.exact_reads.clear();
        self.texback_ids.clear();
        self.vrs_imgs.clear();
    }
}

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
    ccd::pin(ccd::Group::Renderer);
    let mut rec = ListRec::new();
    let mut att_written = HashSet::default();
    let mut ws = WorkerScratch::default();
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
        drain_job(&job, &mut rec, &mut att_written, &mut ws);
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

pub(super) fn drain_job(job: &ParJob, rec: &mut ListRec, att_written: &mut HashSet<u64>, ws: &mut WorkerScratch) {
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
        record_one_list(snap, &specs[idx], rec, att_written, ws, out);
    }
}

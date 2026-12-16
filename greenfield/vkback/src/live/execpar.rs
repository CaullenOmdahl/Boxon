//! Multi-threaded command-list frontend (`VKB_LIST_THREADS`, Issue #4 / Tier B): translates closed
//! `Execute` command lists into virtual [`crate::tape::TapeData`] command buffers concurrently
//! across a persistent worker pool, then merges virtual handles and backend counters in exact
//! D3D12 submission order before handing the tapes to `tape.rs` (`vkback-rec*`).
//!
//! Architecture (3 stages per contiguous run of eligible lists):
//! 1. **Sequential Pre-Pass (`vkback-live`):** Runs per-call `c.slots` in stream order (unless a
//!    list touches `read_hooks`/twins/texback/exact, in which case that list stays serial), ensures
//!    referenced objects, pipelines (`built`), and attachment `VkImageView`s (`attach_cache`),
//!    reserves disjoint `scratch` / `clamp_tags.job_head` slices for `ExecuteIndirect`, and computes
//!    exact entry `(since, pending_cs_to_other, after_barrier)` synchronization carry per list.
//! 2. **Parallel Recording (`vkback-list1..k` + caller):** Each worker reuses a thread-local
//!    [`crate::listrec::ListRec`] and translates assigned lists into owned `Vec<TapeData>` +
//!    `ListOut` deltas against an immutable `&BackendSnap`.
//! 3. **Ordered Merge (`vkback-live`):** Adopts each list's `TapeData` into `Tape::store` in exact
//!    list order, merges `ListStatus`, sync/pipeline-state counters, `clamp_tags`, and `touched`
//!    targets, and runs any copy/clear/hooked list serially at its exact submission index.

use super::*;
use crate::fx::HashSet;
use crate::listrec::ListRec;
use crate::tape::{Op, TapeData};
use crate::{DrawCall, INDIRECT_CLASS, MK_CAP, SCRATCH_SLOTS, TS_CAP, aspect_of, fmt, pipejob, pipestate, viewdesc, viewport};
use ash::vk;
use frame::indirect::IndirectKind;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use umem::switches::{Kind as SwKind, Switch};

/// Runtime switch (`<shot>.toggle`): worker count for parallel list translation (`1` = serial).
pub static LIST_THREADS: Switch = Switch::new("VKB_LIST_THREADS", SwKind::Num, 4);
const MAX_LIST_THREADS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SyncCarry {
    pub since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    pub pending: crate::sync::SyncScopes,
    pub after_barrier: bool,
}

#[inline]
fn class_scope(class: &str) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    crate::VulkanBackend::class_scope(class)
}

#[inline]
fn sim_op(carry: &mut SyncCarry, need_barrier: &mut bool, class: &'static str) {
    let is_copy = class == "op: copy";
    if is_copy || std::mem::take(&mut carry.after_barrier) {
        *need_barrier = true;
    }
    if *need_barrier {
        // INVARIANT (#196): Must stay identical to `WorkerCtx::inline_epoch` and `pre_op_precise`:
        // route `INDIRECT_CLASS` to `step_to_cs` (for `clamp_pro`) instead of `ALL_COMMANDS`.
        match class {
            "op: dispatch" | INDIRECT_CLASS => {
                let _ = carry.pending.step_to_cs(&mut carry.since);
            }
            "op: draw" => {
                let _ = carry.pending.step_to_gfx(&mut carry.since);
            }
            _ if !carry.since.0.is_empty() || carry.pending.any() => {
                let _ = carry.pending.take_all(&mut carry.since);
            }
            _ => {}
        }
        *need_barrier = false;
    }
    match class {
        "op: dispatch" | INDIRECT_CLASS if !carry.pending.to_cs.0.is_empty() => {
            let _ = carry.pending.step_to_cs(&mut carry.since);
        }
        "op: draw" if !carry.pending.to_gfx.0.is_empty() => {
            let _ = carry.pending.step_to_gfx(&mut carry.since);
        }
        "op: dispatch" | "op: draw" | INDIRECT_CLASS => {}
        _ if carry.pending.any() => {
            let _ = carry.pending.take_all(&mut carry.since);
        }
        _ => {}
    }
    let (st, acc) = class_scope(class);
    carry.since.0 |= st;
    carry.since.1 |= acc;
    if is_copy {
        carry.after_barrier = true;
    }
}

#[derive(Clone, Copy)]
#[derive(Default)]
struct SyncDelta {
    epochs: u64,
    barriers: u64,
    title_barriers: u64,
    title_barriers_skipped: u64,
    war_barriers: u64,
    title_syncs: u64,
    copy_barriers: u64,
    merged_draws: u64,
    attachment_barriers: u64,
    narrow_barriers: u64,
    ops: u64,
    clamp_prologues: u64,
    clamps: u64,
    clamp_dispatches: u64,
}

#[derive(Default)]
struct ListOut {
    cbs: Vec<TapeData>,
    draws: u64,
    dispatches: u64,
    indirects: u64,
    exact_copies: u64,
    ev_calls: u64,
    prev_pipe: u64,
    dirty: bool,
    exit_sync: SyncCarry,
    sync: SyncDelta,
    pstate: pipestate::Counts,
    clamp_tags: Vec<(u64, u64)>,
    note_agg: Vec<(&'static str, u64, String)>,
    fails: Vec<(&'static str, String)>,
    pinned: Vec<(u64, u64)>,
}

impl ListOut {
    fn clear_for_reuse(&mut self) {
        self.cbs.clear();
        self.draws = 0; self.dispatches = 0; self.indirects = 0; self.exact_copies = 0;
        self.ev_calls = 0; self.prev_pipe = 0; self.dirty = false;
        self.exit_sync = SyncCarry::default(); self.sync = SyncDelta::default();
        self.pstate = pipestate::Counts::default();
        self.clamp_tags.clear(); self.note_agg.clear(); self.fails.clear(); self.pinned.clear();
    }
}

pub(super) enum SlotPre {
    Unchecked,
    Impure,
    HasMissOrSlow,
    AllHits,
}

pub(super) struct SlotScanSnap<'a> {
    fast_start: u64,
    fast_bytes: u64,
    fast: &'a [crate::slotcache::FastSlot<[u32; 3]>],
    be: &'a crate::VulkanBackend,
}

unsafe impl Sync for SlotScanSnap<'_> {}

/// A Stage 1 hit: the exact-cache key and value (if any) and the pooled twin (if any).
type Stage1Hit = Option<(Option<(crate::exact::Key, u64)>, Option<u64>)>;

#[inline]
fn be_idx_hit_for_stage1(be: &crate::VulkanBackend, idx: u32) -> Stage1Hit {
    if idx >= be.slot_cap() {
        return None;
    }
    if !be.desc.read_hooks.contains(idx) {
        return Some((None, None));
    }
    let tb = be.texback.slot_image(idx);
    if be.desc.twin_slots.contains_key(&idx) && !be.slot_hook_is_clean_depth_srv(idx) {
        return None;
    }
    if let Some((key, off)) = be.desc.exact.home_of(idx) {
        if key.kind == crate::exact::ExactKind::Unordered || be.desc.exact_buf.is_none() {
            return None;
        }
        return Some((Some((key, off)), tb));
    }
    Some((None, tb))
}

pub(super) fn precheck_one_list_slots(
    snap: &SlotScanSnap<'_>,
    cl: &ClosedList,
    exact_slots: &mut Vec<(u32, u32, crate::exact::Key, u64)>,
    texback_ids: &mut Vec<u64>,
    tb_base: usize,
) -> SlotPre {
    if cl.par_fb != 0 {
        return SlotPre::Unchecked;
    }
    if cl.has_deduped_slot {
        return SlotPre::HasMissOrSlow;
    }
    let slots = cl.dedup_slots.as_slice();
    if slots.is_empty() {
        return SlotPre::AllHits;
    }
    let (fstart, fbytes, fslice) = (snap.fast_start, snap.fast_bytes, snap.fast);
    let sn = slots.len();
    let mut has_exact = false;
    for i in 0..sn {
        if i + 12 < sn {
            let na = unsafe { slots.get_unchecked(i + 12).addr };
            let noff = na.wrapping_sub(fstart);
            if noff < fbytes {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        fslice.as_ptr().add((noff >> 5) as usize).cast(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        let r = unsafe { slots.get_unchecked(i) };
        let off = r.addr.wrapping_sub(fstart);
        if off < fbytes && (off & 31) == 0 {
            let sidx = (off >> 5) as u32;
            let e = unsafe { *fslice.get_unchecked(sidx as usize) };
            if e.set && e.val == super::slots::cache_words_for(r.words) {
                match be_idx_hit_for_stage1(snap.be, sidx) {
                    Some((ex, tb)) => {
                        if ex.is_some() { has_exact = true; }
                        if let Some(id) = tb && !texback_ids[tb_base..].contains(&id) { texback_ids.push(id); }
                    }
                    None => return SlotPre::Impure,
                }
                continue;
            }
        }
        exact_slots.clear();
        texback_ids.truncate(tb_base);
        return SlotPre::HasMissOrSlow;
    }
    if !has_exact {
        return SlotPre::AllHits;
    }
    let calls = cl.calls.as_slice();
    for &cidx in &cl.slot_calls {
        for r in cl.slots(&calls[cidx as usize]) {
            let sidx = ((r.addr - fstart) >> 5) as u32;
            if let Some((Some((key, koff)), _)) = be_idx_hit_for_stage1(snap.be, sidx) {
                exact_slots.push((cidx, sidx, key, koff));
            }
        }
    }
    SlotPre::AllHits
}

impl Default for SyncCarry {
    fn default() -> Self {
        Self {
            since: (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
            pending: crate::sync::SyncScopes::default(),
            after_barrier: false,
        }
    }
}

struct BackendSnap<'a> {
    built: &'a HashMap<u64, crate::Pipe>,
    pipelines: &'a HashMap<u64, frame::objects::PipelineInfo>,
    heaps: &'a HashMap<u64, crate::Heap>,
    signatures: &'a HashMap<u64, IndirectKind>,
    buffers: &'a HashMap<u64, (u64, u64)>,
    images: &'a HashMap<u64, crate::Img>,
    /// `mode == 3` (`#313` Phase 3): active optimal-layout resources for stateless D3D12 UAV barrier
    /// transitions, keyed by resource id. Empty unless `optlayout::mode() == 3`.
    opt_images: &'a HashMap<u64, crate::optlayout::OptImg>,
    tm: Option<&'a crate::tmem::TitleMemory>,
    /// Opt-in stable-SRV mirror (#312): copies into title memory also refresh its slices.
    srv_shadow: Option<&'a crate::srvshadow::SrvShadowCache>,
    view_addr: &'a crate::slotcache::Paged<u64>,
    strides_addr: Option<u64>,
    zero_buf: Option<(vk::Buffer, u64, u64)>,
    scratch: Option<(vk::Buffer, *mut u8, u64)>,
    exact_buf: Option<vk::Buffer>,
    clamp: (vk::Pipeline, vk::PipelineLayout),
    dbuf_addrs: [vk::DeviceAddress; 2],
    mem_base: u32,
    has_m5: bool,
    skip_rr: bool,
    debug_labels: bool,
    slab_targets: &'a [PreTargetCall],
    slab_clears: &'a [PreClearCall],
    slab_vrs: &'a [PreVrsImage],
    vrs: crate::dev::vrs::VrsCaps,
    slab_tex_copies: &'a [PreparedTexCopy],
    slab_exact_reads: &'a [(u32, crate::exact::Key, u64)],
    /// Opt-in `VK_EXT_device_generated_commands` snapshot (`VKB_DGC=1`, `#468`).
    dgc: Option<crate::dgc::DgcSnap<'a>>,
}

pub(super) fn snap_target_sub(
    images: &HashMap<u64, crate::Img>,
    t: &TargetRef,
) -> Option<(vk::Image, vk::Format, u32, u32, u32, vk::Extent2D)> {
    let img = images.get(&t.resource)?;
    let (mut mip, mut layer, mut layers) = (0, 0, 1);
    let mut fmt = img.fmt;
    if let Some(d) = t.desc {
        (mip, layer, layers) = viewdesc::target(t.depth, &d);
        if d[0] != 0 && !img.depth {
            let pcf = match d[0] {
                118 => 45,
                119 => 46,
                120 => 47,
                other => other,
            };
            if let Some((f, bpp)) = fmt::dxgi(pcf, false)
                && bpp == img.bpp {
                    fmt = f;
                }
        }
    }
    let mip = mip.min(img.mips.saturating_sub(1));
    let total = if img.desc.dimension == 4 { u32::from(img.desc.depth_or_array).max(1) >> mip } else { img.layers }.max(1);
    let layer = layer.min(total - 1);
    let layers = if layers == 0 || layers == u32::MAX { total - layer } else { layers.min(total - layer) }.max(1);
    let ext = vk::Extent2D { width: ((img.desc.width as u32) >> mip).max(1), height: (img.desc.height >> mip).max(1) };
    Some((img.image, fmt, mip, layer, layers, ext))
}

pub(super) fn target_fmt(images: &HashMap<u64, crate::Img>, t: &TargetRef) -> vk::Format {
    let Some(img) = images.get(&t.resource) else {
        return vk::Format::UNDEFINED;
    };
    let mut fmt = img.fmt;
    if let Some(d) = t.desc
        && d[0] != 0 && !img.depth {
            let pcf = match d[0] {
                118 => 45,
                119 => 46,
                120 => 47,
                other => other,
            };
            if let Some((f, bpp)) = fmt::dxgi(pcf, false)
                && bpp == img.bpp {
                    fmt = f;
                }
        }
    fmt
}

// SAFETY: Every pointer/reference inside `BackendSnap` is either immutable during Stage 2 (`WaitGuard`
// blocks `vkback-live` until all workers finish) or writes to disjoint pre-reserved `[clamp_head_base..]`
// ranges in `scratch.ptr`.
unsafe impl Sync for BackendSnap<'_> {}


#[path = "execpool.rs"]
mod pool;
use pool::*;

#[path = "execworker.rs"]
mod worker;
use worker::*;
#[path = "execpar_run.rs"]
mod execpar_run;

fn debug_env_active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        crate::envc!("VKB_TRACE").is_ok()
            || crate::envc!("VKB_WATCH_SHADER").is_ok()
            || crate::envc!("VKB_COVER").is_ok()
            || crate::envc!("VKB_DIFFBUF").is_ok()
            || crate::envc!("VKB_CLAMP_VERIFY").is_ok_and(|v| v == "1")
            || crate::envc!("VKB_MSDEBUG").is_ok()
    })
}

fn skip_rr_setting() -> bool {
    crate::sync::skip_rr_enabled()
}

impl Live {
    fn can_parallel_lists(&self, count: usize, allow_singleton: bool) -> bool {
        let want = (LIST_THREADS.get() as usize).clamp(1, MAX_LIST_THREADS);
        (count >= 2 || allow_singleton)
            && want > 1
            && self.trace.is_none()
            && self.be.live
            && self.be.sync.direct
            && self.be.sync.precise
            && self.be.sync.batch
            && !self.be.qstats
            && self.be.sync.submitter.is_some()
            && crate::tape::REC_THREADS.get() > 1
            // INVARIANT (#258, #265, #226): a `gpuprof` frame records serially (workers write no marks
            // and feed no census), so nothing it reports about host gaps carries over to steady frames.
            && (!self.be.marks_on || self.be.marks.len() >= MK_CAP as usize)
            // INVARIANT (#276): the census window (lead, profiled and ahead frames) records serially
            // too, so the draw/clear/copy/fill/BLAS hooks see every op.
            && !self.be.prof_tags.unread.serial()
            && self.be.ts_n >= TS_CAP
            && self.be.watch.is_none()
            && self.be.msdebug.is_none()
            && self.be.probe.is_none()
            && self.be.desc.pending.is_empty()
            && self.be.sync.epoch_copies.is_empty()
            && self.be.sync.epoch_clamps.is_empty()
            && self.be.sync.clamp_pro.is_none()
            && self.be.sync.pass_open.is_none()
            && !self.be.sync.conflict
            && self.be.pipes.scratch.is_some()
            && !debug_env_active()
    }

    #[inline]
    fn image_pure_for_stage1(&self, id: u64, srv: bool) -> bool {
        if id == 0 {
            return true;
        }
        let Some(img) = self.be.res.images.get(&id) else {
            return false;
        };
        if self.be.res.texw.deferred.contains(&id) {
            return false;
        }
        if srv {
            !self.be.twin_newer_any(id)
        } else {
            !img.depth && !self.be.has_twin(id)
        }
    }

    #[inline]
    fn idx_pure_for_stage1(&self, idx: u32) -> bool {
        idx < self.be.slot_cap()
            && (!self.be.desc.read_hooks.contains(idx) || self.be.slot_hook_is_clean_depth_srv(idx))
    }

    #[inline]
    fn idx_hit_for_stage1(&self, idx: u32) -> Stage1Hit {
        be_idx_hit_for_stage1(&self.be, idx)
    }

    /// Checks `slots` for Stage 1 purity (`Some(true)` = has >=1 cache miss, `Some(false)` = 100%
    /// cache hits, `None` = impure, must run serially).
    #[inline]
    fn slot_slice_pure(
        &mut self,
        call_idx: u32,
        slots: &[SlotRead],
        view_align: u64,
        texel_align: u64,
        exact_slots: &mut Vec<(u32, u32, crate::exact::Key, u64)>,
        texback_ids: &mut Vec<u64>,
    ) -> Option<bool> {
        let tb_start = texback_ids.len();
        let mut any_miss = false;
        let plan_input = crate::slotplan::PurePlanInput {
            table: &self.table,
            buffers: &self.be.res.buffers,
            gone_ids: &self.be.res.gone_ids,
            known: &self.known,
            placed_ids: &self.be.res.placed_ids,
            targets_at: &self.be.res.targets_at,
            held_from: &self.be.res.held_from,
            images: &self.be.res.images,
            sampler_heaps: &self.be.desc.heaps,
            view_align,
            texel_align,
            pacing: Some(crate::slotplan::PacingSnap {
                lazy: &self.be.res.lazy,
                texw: &self.be.res.texw,
                frame_no: self.be.res.frame_no,
                index_slots: self.be.desc.index_slots,
                watch_sh_tex_off: crate::slotplan::watch_sh_tex_off(self.be.watch.is_some()),
            }),
        };
        for r in slots {
            if r.addr & DEDUPED != 0 {
                return None;
            }
            if !self.stale_words.is_empty() && self.stale_words.contains_key(&r.addr) {
                return None;
            }
            let (hit, fidx) = self.slot_cache.fast_holds(r.addr, super::slots::cache_words_for(r.words));
            if hit {
                if let Some(idx) = fidx.or_else(|| self.be.slot_index(r.addr)) {
                    let (ex, tb) = self.idx_hit_for_stage1(idx)?;
                    if let Some((key, off)) = ex { exact_slots.push((call_idx, idx, key, off)); }
                    if let Some(id) = tb && !texback_ids[tb_start..].contains(&id) { texback_ids.push(id); }
                }
                continue;
            }
            any_miss = true;
            if !crate::slotplan::classify_pure(
                &plan_input,
                r.addr,
                fidx.or_else(|| self.be.slot_index(r.addr)),
                r.words,
                |idx| self.idx_pure_for_stage1(idx),
                |id, srv| self.image_pure_for_stage1(id, srv),
            )
            .unwrap_or(false)
            {
                return None;
            }
        }
        Some(any_miss)
    }

    /// Validates `cl` using decoder-precomputed metadata without scanning every `Rec` on
    /// `vkback-live`, preparing pipelines, targets, and `SyncCarry` for Stage 2 parallel recording.
    fn prepare_list_spec<'a>(&mut self, list_id: u64, cl: &'a ClosedList, carry: &mut SyncCarry, slabs: &mut Stage1Slabs) -> Option<TaskSpec<'a>> {
        match cl.par_fb {
            0 => {}
            255 => return None,
            1 => {
                self.be.pf_count("execpar: fallback: entry (count only)");
                return None;
            }
            2 => {
                self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                return None;
            }
            3 => {
                self.be.pf_count("execpar: fb: resolve (count only)");
                return None;
            }
            _ => {
                self.be.pf_count("execpar: fallback: res/pipe (count only)");
                return None;
            }
        }
        if !cl.slot_calls.is_empty() && self.be.desc.exact.any_unordered_due() {
            self.be.pf_count("execpar: fb: slots (exact_due, count only)");
            return None;
        }
        if self.be.tm.as_ref().is_some_and(|t| t.pending_until(cl.max_seq)) {
            self.be.pf_count("execpar: fallback: res/pipe (count only)");
            return None;
        }
        for &(p, pseq, flags) in &cl.pipes {
            self.obj(p, pseq);
            if self.be.skip_listed(p) || self.be.pipes.builders.contains(&p) || self.be.build_pipeline(p).is_err() {
                self.be.pf_count("execpar: fallback: res/pipe (count only)");
                return None;
            }
            if let Some(dgc) = self.be.dgc.as_ref()
                && !dgc.queried_pipes.contains(&p)
                && let Some(built) = self.be.pipes.built.get(&p)
                && let Some(pinfo) = self.be.pipes.pipelines.get(&p)
                && pinfo.graphics.is_some()
            {
                let is_mesh = built.trs.iter().any(|t| t.stage == "mesh");
                let pipeline = built.pipeline;
                let dev = &self.be.d;
                if let Some(dgc) = self.be.dgc.as_mut() {
                    dgc.ensure_pipeline_reqs(dev, p, pipeline, is_mesh);
                }
            }
            if flags != 0 {
                let Some(built) = self.be.pipes.built.get(&p) else {
                    self.be.pf_count("execpar: fallback: res/pipe (count only)");
                    return None;
                };
                if flags & 2 != 0 && !built.rect_gs {
                    self.be.pf_count("execpar: fallback: entry (count only)");
                    return None;
                }
                if flags & 4 != 0 && built.trs.first().and_then(|t| t.threads).is_none() {
                    self.be.pf_count("execpar: fallback: res/pipe (count only)");
                    return None;
                }
            }
        }
        for &(oid, oseq) in &cl.objs {
            self.obj(oid, oseq);
        }
        for &(sig, pipe, topo17) in &cl.ind_sigs {
            let Some(&kind) = self.be.pipes.signatures.get(&sig) else {
                self.be.pf_count("execpar: fallback: res/pipe (count only)");
                return None;
            };
            if matches!(kind, IndirectKind::Other(_)) {
                self.be.pf_count("execpar: fallback: entry (count only)");
                return None;
            }
            if topo17 && matches!(kind, IndirectKind::Draw | IndirectKind::DrawIndexed) && !self.be.pipes.built[&pipe].rect_gs {
                self.be.pf_count("execpar: fallback: entry (count only)");
                return None;
            }
        }

        let calls = cl.calls.as_slice();
        slabs.exact_slots.clear();
        slabs.miss_calls.clear();
        let tb_base = slabs.texback_ids.len();
        let t_pre = crate::tick::Tick::now();
        let slot_pre = {
            let (fast_start, fast_bytes, fast) = self.slot_cache.fast_view();
            let snap = SlotScanSnap { fast_start, fast_bytes, fast, be: &self.be };
            precheck_one_list_slots(&snap, cl, &mut slabs.exact_slots, &mut slabs.texback_ids, tb_base)
        };
        slabs.precheck += t_pre.elapsed();
        slabs.slots_checked += cl.dedup_slots.len() as u64;
        match slot_pre {
            SlotPre::Impure => {
                self.be.pf_count("execpar: fb: slots (precheck, count only)");
                return None;
            }
            SlotPre::AllHits => {}
            SlotPre::Unchecked | SlotPre::HasMissOrSlow => {
                let view_align = self.be.view_align();
                let texel_align = self.be.texel_align();
                for &cidx in &cl.slot_calls {
                    let Some(miss) = self.slot_slice_pure(cidx, cl.slots(&calls[cidx as usize]), view_align, texel_align, &mut slabs.exact_slots, &mut slabs.texback_ids) else {
                        self.be.pf_count("execpar: fb: slots (slice, count only)");
                        return None;
                    };
                    if miss {
                        slabs.miss_calls.push(cidx);
                    }
                }
            }
        }

        // Dry-validate only the sparse `special_calls` (targets, clears, copies).
        for &cidx in &cl.special_calls {
            let c = &calls[cidx as usize];
            let e = Entry::from_u16(c.entry).unwrap();
            match e {
                Entry::Targets => {
                    let wt = super::cmdstream::parse_targets_wire(cl.args(c));
                    let targets = cl.targets(c);
                    let ensure_res = |me: &mut Self, h: u64| -> bool {
                        let Some(r) = targets.iter().find(|(th, _)| *th == h).and_then(|(_, rec)| TargetRecord::parse(rec)) else {
                            return false;
                        };
                        if r.resource == 0 {
                            return false;
                        }
                        me.obj(r.resource, c.seq);
                        me.be.res.images.contains_key(&r.resource) && !me.be.twin_newer_any(r.resource)
                    };
                    for i in 0..wt.n {
                        if !ensure_res(self, wt.rt_handle(i)) {
                            self.be.pf_count("execpar: fallback: res/pipe (count only)");
                            return None;
                        }
                    }
                    if let Some(dh) = wt.depth
                        && !ensure_res(self, dh) {
                            self.be.pf_count("execpar: fallback: res/pipe (count only)");
                            return None;
                        }
                }
                // #214: the shading-rate image never makes the list serial: an image the device cannot use is
                // resolved to `None` in the second pass (counted), and the draws run at the pipeline rate.
                Entry::SetShadingRateImage => {
                    let resource = frame::rd::Rd::new(cl.args(c)).u64();
                    if resource != 0 {
                        self.obj(resource, c.seq);
                    }
                }
                Entry::ClearRtv | Entry::ClearDsv => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let handle = a.u64();
                    let Some(r) = cl.targets(c).iter().find(|(th, _)| *th == handle).and_then(|(_, rec)| TargetRecord::parse(rec)) else {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    };
                    if r.resource == 0 {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    }
                    self.obj(r.resource, c.seq);
                    if !self.be.res.images.contains_key(&r.resource) || self.be.twin_newer_any(r.resource) {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    }
                }
                Entry::CopyBufferRegion => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, _doff, src, _soff, _len) = (a.u64(), a.u64(), a.u64(), a.u64(), a.u64());
                    self.obj(dst, c.seq);
                    self.obj(src, c.seq);
                    if !self.be.res.buffers.contains_key(&dst) || !self.be.res.buffers.contains_key(&src) {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    }
                }
                Entry::CopyResource => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, src) = (a.u64(), a.u64());
                    self.obj(dst, c.seq);
                    self.obj(src, c.seq);
                    let buf_ok = self.be.res.buffers.contains_key(&dst) && self.be.res.buffers.contains_key(&src);
                    let img_ok = !buf_ok
                        && match (self.be.res.images.get(&dst), self.be.res.images.get(&src)) {
                            (Some(d), Some(s)) => {
                                d.depth == s.depth
                                    && !self.be.twin_newer_any(dst)
                                    && !self.be.twin_newer_any(src)
                                    && !self.be.res.texw.deferred.contains(&src)
                            }
                            _ => false,
                        };
                    if !buf_ok && !img_ok {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    }
                }
                Entry::CopyTextureRegion => {
                    let (dst, _x, _y, _z, src, src_box) = super::cmdstream::parse_copy_texture_region_wire(cl.args(c));
                    let (Some(dst), Some(src)) = (dst, src) else {
                        self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                        return None;
                    };
                    if src_box.is_some_and(|bx| matches!(crate::copysub::box_extent(&bx), (0, _, _) | (_, 0, _) | (_, _, 0))) {
                        self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                        return None;
                    }
                    self.obj(dst.resource, c.seq);
                    self.obj(src.resource, c.seq);
                    match (dst.what, src.what) {
                        (TexLocKind::Subresource(_), TexLocKind::Placed { offset, width, height, depth, row_pitch, format }) => {
                            let dst_ok = self.be.res.images.contains_key(&dst.resource)
                                && !self.be.twin_newer_any(dst.resource)
                                && !self.be.res.texw.deferred.contains(&dst.resource);
                            let src_buf = self.be.res.buffers.get(&src.resource).copied();
                            let box_ok = src_box.is_none_or(|b| b.right <= width && b.bottom <= height && b.back <= depth.max(1));
                            let foot_len = crate::copysub::footprint_len(format, width, height, depth, row_pitch);
                            let span_ok = src_buf.is_some_and(|(base, _)| {
                                self.be
                                    .tm
                                    .as_ref()
                                    .and_then(|t| t.locate_span(base + offset, foot_len))
                                    .is_some_and(|l| l.remaining >= foot_len)
                            });
                            if !dst_ok || row_pitch == 0 || !box_ok || !span_ok {
                                self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                                return None;
                            }
                        }
                        (TexLocKind::Subresource(_), TexLocKind::Subresource(_)) => {
                            let ok = match (self.be.res.images.get(&dst.resource), self.be.res.images.get(&src.resource)) {
                                (Some(d), Some(s)) => {
                                    d.depth == s.depth
                                        && !self.be.twin_newer_any(dst.resource)
                                        && !self.be.twin_newer_any(src.resource)
                                        && !self.be.res.texw.deferred.contains(&dst.resource)
                                        && !self.be.res.texw.deferred.contains(&src.resource)
                                }
                                _ => false,
                            };
                            if !ok {
                                self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                                return None;
                            }
                        }
                        _ => {
                            self.be.pf_count("execpar: fb: copy_tex_reg (count only)");
                            return None;
                        }
                    }
                }
                Entry::Resolve => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, _ds, src, _ss, fmt) = (a.u64(), a.u32(), a.u64(), a.u32(), a.u32());
                    self.obj(dst, c.seq);
                    self.obj(src, c.seq);
                    if !resolve_dry_ok(&self.be, dst, src, fmt) {
                        self.be.pf_count("execpar: fb: resolve (count only)");
                        return None;
                    }
                }
                Entry::ResolveQueries => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (_heap, kind, _first, count, buffer, offset) = (a.u64(), a.u32(), a.u32(), a.u32(), a.u64(), a.u64());
                    self.obj(buffer, c.seq);
                    let Some(&(base, size)) = self.be.res.buffers.get(&buffer) else {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    };
                    let bytes = super::cmdstream::query_result_bytes(kind);
                    let total = u64::from(count) * bytes;
                    if count > 0 && offset + total <= size {
                        let address = base + offset;
                        let ok = self
                            .be
                            .tm
                            .as_ref()
                            .and_then(|t| t.locate_span(address, total))
                            .is_some_and(|d| d.remaining >= total && d.offset % 4 == 0 && total.is_multiple_of(4));
                        if !ok {
                            self.be.pf_count("execpar: fallback: res/pipe (count only)");
                            return None;
                        }
                    }
                }
                Entry::Write32 | Entry::Write64 => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let addr = a.u64();
                    let need = if e == Entry::Write64 { 8 } else { 4 };
                    let ok = self
                        .be
                        .tm
                        .as_ref()
                        .and_then(|t| t.locate_span(addr, need))
                        .is_some_and(|d| d.remaining >= need && d.offset % 4 == 0);
                    if !ok {
                        self.be.pf_count("execpar: fallback: res/pipe (count only)");
                        return None;
                    }
                }
                _ => {}
            }
        }

        // Passed all dry checks! Commit Stage 1 sequential state for `list_id` in exact stream order.
        let er_base = slabs.exact_reads.len();
        if self.be.desc.exact.any_due() && cl.last_op_idx.is_some() {
            self.be.desc.exact.stale_all();
            for (k, off) in self.be.desc.exact.take_due(0) {
                slabs.exact_reads.push((0, k, off));
            }
        }
        self.be.desc.exact.stale_all();
        self.be.tick(cl.max_seq);
        let total_slots = cl.total_slots;
        if slabs.miss_calls.is_empty() {
            if total_slots > 0 {
                self.ev_counts[4] += total_slots;
                self.ev_counts[6] += total_slots;
            }
        } else {
            let t_slots = crate::tick::Tick::now();
            self.ev_counts[4] += total_slots;
            let mut accounted = 0u64;
            for &cidx in &slabs.miss_calls {
                let c = &calls[cidx as usize];
                let slots = cl.slots(c);
                accounted += slots.len() as u64;
                for r in slots {
                    self.slot_read_one(r, c.seq);
                }
            }
            self.ev_counts[6] += total_slots - accounted;
            self.be.desc.exact.clear_due();
            for id in self.be.texback.take_written() {
                if !slabs.texback_ids[tb_base..].contains(&id) { slabs.texback_ids.push(id); }
            }
            self.be.pf("live: slot_reads in lists (resolve, cache, write_view)", t_slots);
        }
        for &(cidx, sidx, key, off) in &slabs.exact_slots {
            if cl.last_op_idx.is_some_and(|lo| cidx <= lo) {
                slabs.exact_reads.push((cidx, key, off));
            } else {
                self.be.desc.exact.read(sidx);
            }
        }

        let skip_rr = skip_rr_setting();
        let entry_sync = *carry;
        let mut sim_carry = entry_sync;
        let mut sim_need_barrier = true;
        let n_indirects = u64::from(cl.n_indirects);
        for &step in &cl.sync_steps {
            match step {
                SyncStep::Draw => sim_op(&mut sim_carry, &mut sim_need_barrier, "op: draw"),
                SyncStep::Dispatch => sim_op(&mut sim_carry, &mut sim_need_barrier, "op: dispatch"),
                SyncStep::Clear => sim_op(&mut sim_carry, &mut sim_need_barrier, "op: clear"),
                SyncStep::Copy => sim_op(&mut sim_carry, &mut sim_need_barrier, "op: copy"),
                SyncStep::BarrierAlways => sim_need_barrier = true,
                SyncStep::BarrierRrOnly => {
                    if !skip_rr {
                        sim_need_barrier = true;
                    }
                }
                SyncStep::Indirect { sig } => {
                    let kind = self.be.pipes.signatures[&sig];
                    sim_op(&mut sim_carry, &mut sim_need_barrier, INDIRECT_CLASS);
                    match kind {
                        IndirectKind::Dispatch | IndirectKind::DispatchSingle => {
                            sim_op(&mut sim_carry, &mut sim_need_barrier, "op: dispatch");
                        }
                        _ => sim_op(&mut sim_carry, &mut sim_need_barrier, "op: draw"),
                    }
                }
                SyncStep::IndirectMesh => {
                    // INVARIANT (#278): matches `execworker::record_mesh_indirect` (clamp + mesh draw).
                    sim_op(&mut sim_carry, &mut sim_need_barrier, INDIRECT_CLASS);
                    sim_op(&mut sim_carry, &mut sim_need_barrier, "op: draw");
                }
                SyncStep::CondResolve { call_idx } => {
                    let c = &calls[call_idx as usize];
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (_heap, kind, _first, count, buffer, offset) = (a.u64(), a.u32(), a.u32(), a.u32(), a.u64(), a.u64());
                    let size = self.be.res.buffers[&buffer].1;
                    let bytes = super::cmdstream::query_result_bytes(kind);
                    if count > 0 && offset + u64::from(count) * bytes <= size {
                        sim_op(&mut sim_carry, &mut sim_need_barrier, "op: copy");
                    }
                }
            }
        }

        let t_base = slabs.targets.len();
        let c_base = slabs.clears.len();
        let v_base = slabs.vrs_imgs.len();
        let tc_base = slabs.tex_copies.len();
        for &cidx in &cl.special_calls {
            let c = &calls[cidx as usize];
            let seq = c.seq;
            let e = Entry::from_u16(c.entry).unwrap();
            match e {
                Entry::BarrierGroupsFull => {
                    let _ = crate::sync::scan_ebarrier_groups_raw(cl.args(c), |resource, is_present| {
                        if is_present {
                            self.present_hint = Some(resource);
                            if !self.present_planes.contains(&resource) {
                                self.present_planes.push(resource);
                            }
                        }
                    });
                }
                Entry::Targets => {
                    let wt = super::cmdstream::parse_targets_wire(cl.args(c));
                    let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
                    let mut rt_views = [None; 8];
                    let mut rt_fmts = [vk::Format::UNDEFINED; 8];
                    let targets = cl.targets(c);
                    for i in 0..wt.n {
                        let tr = self.target(targets, wt.rt_handle(i), false, seq);
                        let (view, ext, layers) = self.be.attach_view(&tr).ok()?;
                        if !self.be.touched.contains(&tr.resource) {
                            self.be.touched.push(tr.resource);
                        }
                        rt_fmts[i] = target_fmt(&self.be.res.images, &tr);
                        rts[i] = tr;
                        let (image, opt_layout) = self
                            .be
                            .res
                            .images
                            .get(&tr.resource)
                            .map_or((vk::Image::null(), false), |im| (im.image, im.opt_layout));
                        rt_views[i] = Some(ResolvedAtt { view, image, opt_layout, ext, layers, has_stencil: false });
                    }
                    let mut depth_fmt = vk::Format::UNDEFINED;
                    let depth = match wt.depth {
                        Some(dh) => {
                            let tr = self.target(targets, dh, true, seq);
                            let (view, ext, layers) = self.be.attach_view(&tr).ok()?;
                            let has_stencil = self.be.res.images.get(&tr.resource).is_some_and(|im| fmt::has_stencil(im.fmt));
                            if !self.be.touched.contains(&tr.resource) {
                                self.be.touched.push(tr.resource);
                            }
                            let ro = tr.desc.map_or((false, false), |w| viewdesc::dsv_read_only(&w));
                            self.be.depth_written(tr.resource, [!ro.0, !ro.1]);
                            depth_fmt = target_fmt(&self.be.res.images, &tr);
                            let image = self.be.res.images.get(&tr.resource).map_or(vk::Image::null(), |im| im.image);
                            Some((tr, ResolvedAtt { view, image, opt_layout: false, ext, layers, has_stencil }))
                        }
                        None => None,
                    };
                    slabs.targets.push(PreTargetCall {
                        call_idx: cidx,
                        rts,
                        rt_views,
                        rt_fmts,
                        n_rts: wt.n as u8,
                        depth,
                        depth_fmt,
                    });
                }
                Entry::SetShadingRateImage => {
                    let resource = frame::rd::Rd::new(cl.args(c)).u64();
                    let att = self.be.vrs_attachment(resource);
                    slabs.vrs_imgs.push(PreVrsImage { call_idx: cidx, att });
                }
                Entry::ClearRtv | Entry::ClearDsv => {
                    let is_dsv = e == Entry::ClearDsv;
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let handle = a.u64();
                    let mut dsv_flags = 0u32;
                    let has_rects = if is_dsv {
                        let (flags, _depth, _stencil, _n) = (a.u32(), a.f32(), a.u8(), a.u32());
                        dsv_flags = flags;
                        !a.bytes().unwrap_or(&[]).is_empty()
                    } else {
                        let _color = a.bytes();
                        let _n = a.u32();
                        !a.bytes().unwrap_or(&[]).is_empty()
                    };
                    let tr = self.target(cl.targets(c), handle, is_dsv, seq);
                    if is_dsv {
                        self.be.depth_written(tr.resource, [dsv_flags & 1 != 0, dsv_flags & 2 != 0]);
                    }
                    let att = if has_rects {
                        let (view, ext, layers) = self.be.attach_view(&tr).ok()?;
                        let (image, opt_layout, has_stencil) = self.be.res.images.get(&tr.resource).map_or(
                            (vk::Image::null(), false, false),
                            |im| (im.image, !is_dsv && im.opt_layout, is_dsv && fmt::has_stencil(im.fmt)),
                        );
                        Some(ResolvedAtt { view, image, opt_layout, ext, layers, has_stencil })
                    } else {
                        None
                    };
                    if !self.be.touched.contains(&tr.resource) {
                        self.be.touched.push(tr.resource);
                    }
                    slabs.clears.push(PreClearCall {
                        call_idx: cidx,
                        target: tr,
                        att,
                        uav: None,
                    });
                }
                Entry::ClearUavUint | Entry::ClearUavFloat => {
                    let w = super::cmdstream::parse_clear_uav_wire(cl.args(c))?;
                    let rects: Vec<Rect> = (0..w.rects.len() / Rect::SIZE).map(|i| Rect::parse_one(&w.rects[i * Rect::SIZE..])).collect();
                    let uav = self.uav(w.handle, w.words, w.resource, seq);
                    let plan = self.be.plan_uav_clear(&uav, w.values, e == Entry::ClearUavFloat, &rects);
                    if let crate::uavclear::UavPlan::Skip(why) = &plan {
                        self.be.note("uav clear: not cleared", || format!("{why}: {:#x}", w.handle));
                    }
                    self.be.uav_clear_written(&plan);
                    for id in self.be.texback.take_written() {
                        if !slabs.texback_ids[tb_base..].contains(&id) {
                            slabs.texback_ids.push(id);
                        }
                    }
                    slabs.clears.push(PreClearCall {
                        call_idx: cidx,
                        target: TargetRef { handle: w.handle, resource: 0, desc: None, depth: false },
                        att: None,
                        uav: Some(plan),
                    });
                }
                Entry::CopyBufferRegion => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, doff, src, soff, len) = (a.u64(), a.u64(), a.u64(), a.u64(), a.u64());
                    let (db, sb) = (self.be.res.buffers[&dst].0, self.be.res.buffers[&src].0);
                    self.be.res.pins.pin_transient(db + doff, len);
                    self.be.res.pins.pin_transient(sb + soff, len);
                    crate::rtcheck::copy(db + doff, sb + soff, len);
                    crate::maporder::check(sb + soff, len);
                    crate::maporder::check(db + doff, len);
                }
                Entry::CopyResource => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, src) = (a.u64(), a.u64());
                    if let (Some(&(db, dsz)), Some(&(sb, ssz))) = (self.be.res.buffers.get(&dst), self.be.res.buffers.get(&src)) {
                        let n = dsz.min(ssz);
                        self.be.res.pins.pin_transient(db, n);
                        self.be.res.pins.pin_transient(sb, n);
                        crate::rtcheck::copy(db, sb, n);
                        crate::maporder::check(sb, n);
                        crate::maporder::check(db, n);
                    } else {
                        self.be.used_now(src);
                        self.be.census_copy_dst(dst);
                        self.be.gpu_wrote(dst);
                        self.be.twin_copy_use(dst, src);
                    }
                }
                Entry::CopyTextureRegion => {
                    let (dst, x, y, z, src, src_box) = super::cmdstream::parse_copy_texture_region_wire(cl.args(c));
                    let (dst, src) = (dst.unwrap(), src.unwrap());
                    self.be.twin_copy_use(dst.resource, src.resource);
                    self.be.used_now(src.resource);
                    self.be.census_copy_dst(dst.resource);
                    self.be.gpu_wrote(dst.resource);
                    match (dst.what, src.what) {
                        (TexLocKind::Subresource(n), TexLocKind::Placed { offset, width, height, depth, row_pitch, format }) => {
                            let img = self.be.res.images[&dst.resource];
                            let sub = crate::copysub::sub_layers(img.fmt, img.mips, img.layers, n);
                            let bpp = crate::copysub::plane_texel_bytes(img.fmt, sub.aspect_mask)
                                .or(fmt::dxgi(format, false).map(|f| f.1))
                                .unwrap_or(img.bpp)
                                .max(1);
                            let (w, h, d) = src_box.map_or((width, height, depth), |b| crate::copysub::box_extent(&b));
                            let mut corner = 0;
                            if let Some(b) = src_box
                                && (b.left, b.top, b.front) != (0, 0, 0)
                            {
                                let (fbc, fbytes) = fmt::dxgi(format, false).map_or((fmt::is_bc(img.fmt), bpp), |f| (fmt::is_bc(f.0), f.1));
                                corner = crate::copysub::footprint_corner(fbc, fbytes, row_pitch, height, (b.left, b.top, b.front));
                            }
                            let base = self.be.res.buffers[&src.resource].0;
                            let foot_len = crate::copysub::footprint_len(format, width, height, depth, row_pitch);
                            self.be.res.pins.pin_transient(base + offset, foot_len);
                            let loc = self.be.tm.as_ref().unwrap().locate_span(base + offset, foot_len).unwrap();
                            let region = vk::BufferImageCopy::default()
                                .buffer_offset(loc.offset + corner)
                                .buffer_row_length(if fmt::is_bc(img.fmt) { row_pitch / bpp * 4 } else { row_pitch / bpp })
                                .buffer_image_height(height)
                                .image_subresource(sub)
                                .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                                .image_extent(vk::Extent3D { width: w, height: h, depth: d.max(1) });
                            slabs.tex_copies.push(PreparedTexCopy::BufToImg {
                                call_idx: cidx,
                                src_buf: loc.buffer,
                                dst_img: img.image,
                                dst_opt: img.opt_layout,
                                region,
                            });
                        }
                        (TexLocKind::Subresource(dn), TexLocKind::Subresource(sn)) => {
                            let (d, s) = (self.be.res.images[&dst.resource], self.be.res.images[&src.resource]);
                            if d.depth { self.be.depth_written(dst.resource, [true, true]); }
                            let e = |v: u32| (v >> (sn % s.mips)).max(1);
                            let (w, h, dp) = match s.desc.dimension {
                                4 => (e(s.desc.width as u32), e(s.desc.height), e(u32::from(s.desc.depth_or_array))),
                                _ => (e(s.desc.width as u32), e(s.desc.height), 1),
                            };
                            let (bx, by, bz) = src_box.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                            let (bw, bh, bd) = src_box.map_or((w, h, dp), |b| crate::copysub::box_extent(&b));
                            let region = vk::ImageCopy::default()
                                .src_subresource(crate::copysub::sub_layers(s.fmt, s.mips, s.layers, sn))
                                .src_offset(vk::Offset3D { x: bx as i32, y: by as i32, z: bz as i32 })
                                .dst_subresource(crate::copysub::sub_layers(d.fmt, d.mips, d.layers, dn))
                                .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                                .extent(vk::Extent3D { width: bw, height: bh, depth: bd.max(1) });
                            slabs.tex_copies.push(PreparedTexCopy::ImgToImg {
                                call_idx: cidx,
                                src_img: s.image,
                                src_opt: s.opt_layout,
                                dst_img: d.image,
                                dst_opt: d.opt_layout,
                                region,
                            });
                        }
                        _ => unreachable!("validated in dry check"),
                    }
                }
                Entry::Resolve => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, ds, src, ss, fmt) = (a.u64(), a.u32(), a.u64(), a.u32(), a.u32());
                    slabs.tex_copies.push(prepare_resolve_call(&mut self.be, cidx, dst, ds, src, ss, fmt)?);
                }
                Entry::ResolveQueries => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (_heap, kind, _first, count, buffer, offset) = (a.u64(), a.u32(), a.u32(), a.u32(), a.u64(), a.u64());
                    let (base, size) = self.be.res.buffers[&buffer];
                    let bytes = super::cmdstream::query_result_bytes(kind);
                    let total = u64::from(count) * bytes;
                    if count > 0 && offset + total <= size && kind == 2 {
                        self.be.stamps.push((base + offset, 1, count, bytes));
                    }
                }
                Entry::CopyMemory => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (dst, src, len) = (a.u64(), a.u64(), a.u64());
                    crate::rtcheck::copy(dst, src, len);
                    self.be.res.pins.pin_transient(dst, len);
                    self.be.res.pins.pin_transient(src, len);
                    crate::maporder::check(src, len);
                    crate::maporder::check(dst, len);
                }
                Entry::Write64 => {
                    let mut a = frame::rd::Rd::new(cl.args(c));
                    let (addr, _val, _a, flags) = (a.u64(), a.u64(), a.u32(), a.u32());
                    self.be.res.pins.pin_transient(addr, 8);
                    if flags == 1 || flags == 2 {
                        self.be.stamps.push((addr, flags as u8, 1, 8));
                    }
                }
                _ => {}
            }
        }

        // INVARIANT (#313): a UAV clear planned above may have asked to demote a Phase 2
        // optimal-layout image. The one-way `SHADER_READ_ONLY_OPTIMAL -> GENERAL` barrier must be
        // recorded in Execute order (after earlier lists, before later ones), which the setup
        // stream cannot provide, so replay this list serially: `run_list_inner` re-plans the clear
        // with an open command buffer and `demote_opt_layout_on_uav` emits the barrier there.
        if std::mem::take(&mut self.be.sync.opt_demote_deferred) {
            self.be.pf_count("execpar: fallback: opt_layout demotion (count only)");
            return None;
        }

        let scratch_base = self.be.pipes.scratch_next;
        self.be.pipes.scratch_next += n_indirects;
        let mut clamp_head_base = self.be.pipes.clamp_tags.job_head;
        if n_indirects > 1 {
            if clamp_head_base + n_indirects > SCRATCH_SLOTS {
                clamp_head_base = 0;
            }
            self.be.pipes.clamp_tags.job_head = clamp_head_base + n_indirects;
        }
        *carry = sim_carry;
        self.be.hot_counts.add_lists_parallel(1);

        Some(TaskSpec {
            list_id,
            calls,
            args_buf: &cl.args_buf,
            entry_sync,
            scratch_base,
            clamp_head_base,
            targets: t_base..slabs.targets.len(),
            clears: c_base..slabs.clears.len(),
            vrs_imgs: v_base..slabs.vrs_imgs.len(),
            tex_copies: tc_base..slabs.tex_copies.len(),
            exact_reads: er_base..slabs.exact_reads.len(),
            texback_ids: tb_base..slabs.texback_ids.len(),
        })
    }
}


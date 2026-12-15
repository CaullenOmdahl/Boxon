//! Live GPU profile of one frame by title pipeline (`<shot>.gpuprof` next to the run's shot path):
//! the op-class or pass-boundary timestamp marks (`mark`) are cleared at one present, recorded for
//! the next frame and read at the present after it, then logged alongside single-frame sync/barrier,
//! indirect and title-queue (`queuecensus.rs`, `#264`) censuses.
//!
//! Two profiling modes are supported (#226):
//! - [`GpuProfMode::Op`] (default / `VKB_GPUPROF_MODE=op`): emits `ALL_COMMANDS` timestamps around
//!   every op (`<shot>.gpuprof` -> `attr.py` compatibility); serializes the GPU for per-op ranking.
//! - [`GpuProfMode::Pass`] (`VKB_GPUPROF_MODE=pass` or `<shot>.gpuprof` containing `pass`): emits
//!   `BOTTOM_OF_PIPE` timestamps only at pass/command-buffer boundaries, collapsing consecutive
//!   draws/dispatches inside a pass while tracking op counts and top pipelines without GPU stall.
//!
//! Both modes also report the render-pass split census ([`passsplit`], `#265`), the setup command
//! buffers' time by kind ([`setupsplit`]) and, one present after the profiled frame's report, the
//! census of work nothing reads ([`unread`], `#276`).

mod passsplit;
mod setupsplit;
pub(crate) mod unread;

pub(crate) use setupsplit::{is_setup_class, SETUP_BLAS, SETUP_FILLS, SETUP_OTHER, SETUP_TLAS, SETUP_UPLOADS};

use crate::fx::{FxNew, HashMap};
use std::collections::BTreeMap;
use crate::{VulkanBackend, MK_CAP};
use ash::vk;

/// Timestamp granularity mode for `gpuprof` captures (#226).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GpuProfMode {
    /// Emit `ALL_COMMANDS` timestamps around every op (`attr.py` full trace).
    #[default]
    Op,
    /// Emit `BOTTOM_OF_PIPE` timestamps only at pass / command-buffer boundaries.
    Pass,
}

/// Single-frame synchronization, barrier transition, and `ExecuteIndirect` census captured while
/// `marks_on` is active (#226).
#[derive(Default)]
pub(crate) struct ProfCensus {
    pub(crate) sync_start: crate::SyncStats,
    pub(crate) barrier_pairs: HashMap<(u32, u32), u64>,
    pub(crate) barrier_uav: u64,
    pub(crate) barrier_alias: u64,
    pub(crate) barrier_other: u64,
    pub(crate) barrier_groups: u64,
    pub(crate) barrier_sync: u64,
    pub(crate) indirect_kinds: HashMap<(u32, bool), u64>,
    pub(crate) ebarrier_items: u64,
    pub(crate) ebarrier_sync_none: u64,
    pub(crate) ebarrier_read_to_read: u64,
    pub(crate) ebarrier_war_only: u64,
    pub(crate) ebarrier_write_before: u64,
    pub(crate) ebarrier_skippable_groups: u64,
    pub(crate) ebarrier_war_only_groups: u64,
    pub(crate) ebarrier_sigs: HashMap<(u8, u32, u32, u32, u32), u64>,
    /// Title-queue traffic of the frame (`#264`).
    pub(crate) queues: crate::queuecensus::QueueCensus,
}

/// The profiled frame's list and pass numbering. A pass is a render pass instance, or a run of
/// compute or copy ops of one kind between them. `lists[n - 1]` is list n's title id, `passes[n]`
/// pass n's description (targets with format and size, or the op kind).
#[derive(Default)]
pub(crate) struct ProfTags {
    list: u32,
    pass: u32,
    last: &'static str,
    lists: Vec<u64>,
    passes: HashMap<u32, String>,
    pub(crate) mode: GpuProfMode,
    pub(crate) census: ProfCensus,
    last_mark_gen: u64,
    last_mark_label: &'static str,
    pass_ops: HashMap<u32, (u64, HashMap<u64, u64>)>,
    split: passsplit::PassSplit,
    /// Census of work nothing reads (`#276`): its window outlives this frame's tags.
    pub(crate) unread: unread::Unread,
}

impl ProfTags {
    /// Reads `VKB_GPUPROF_MODE` (`"pass"` -> [`GpuProfMode::Pass`], default [`GpuProfMode::Op`]).
    pub(crate) fn env_mode() -> GpuProfMode {
        if crate::envc!("VKB_GPUPROF_MODE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("pass")) {
            GpuProfMode::Pass
        } else {
            GpuProfMode::Op
        }
    }

    /// Lists numbered so far in this frame (the last one's number).
    pub(crate) fn lists_recorded(&self) -> u32 {
        self.list
    }

    pub(crate) fn list_start(&mut self, list: u64) {
        self.list += 1;
        self.lists.push(list);
        self.last = "";
        self.split.list_start();
    }

    /// Clears the last pass-boundary label when a dynamic render pass closes so an adjacent
    /// render pass without an intervening barrier still opens a fresh boundary timestamp (#226).
    #[inline]
    pub(crate) fn notify_end_pass(&mut self) {
        self.last_mark_label = "";
    }

    #[inline]
    fn record_pass_op_for(&mut self, pass: u32, pipeline: u64) {
        let entry = self.pass_ops.entry(pass).or_insert_with(|| (0, HashMap::default()));
        entry.0 += 1;
        *entry.1.entry(pipeline).or_insert(0) += 1;
    }

    /// Records a draw into the active render pass's op/pipeline census after `prof_render_pass`
    /// has finalized `self.pass`.
    #[inline]
    pub(crate) fn record_draw_op(&mut self, pipeline: u64) {
        self.record_pass_op_for(self.pass, pipeline);
    }

    /// (list, pass) for a mark. Draws get their pass number at their render pass's begin
    /// (`prof_render_pass`), which comes after the draw's op mark.
    pub(crate) fn tag(&mut self, label: &'static str) -> (u32, u32) {
        if let Some(kind) = label.strip_prefix("op: ") {
            if label != self.last && label != "op: draw" {
                self.pass += 1;
                self.passes.insert(self.pass, kind.to_string());
            }
            self.last = label;
        }
        (self.list, self.pass)
    }

    /// Advances pass tagging and decides whether `label` at `cb_gen` should emit a Vulkan GPU
    /// timestamp in the active [`GpuProfMode`].
    pub(crate) fn prepare_mark(
        &mut self,
        cb_gen: u64,
        label: &'static str,
        pipeline: u64,
    ) -> Option<(u32, u32, vk::PipelineStageFlags2)> {
        // Before the pass-mode skip: the census sees every label in both modes.
        self.split.label(label);
        if self.mode == GpuProfMode::Pass
            && (label == "sync: barriers + descriptor copies" || label == crate::INDIRECT_CLASS)
        {
            return None;
        }
        let (list, pass) = self.tag(label);
        match self.mode {
            GpuProfMode::Op => Some((list, pass, vk::PipelineStageFlags2::ALL_COMMANDS)),
            GpuProfMode::Pass => {
                if label.starts_with("op: ") && label != "op: draw" {
                    self.record_pass_op_for(pass, pipeline);
                }
                let boundary = cb_gen != self.last_mark_gen
                    || matches!(
                        label,
                        "end" | "sync: clamp_prologue" | "other (list start, non-op commands)"
                    )
                    || label != self.last_mark_label;
                if boundary {
                    self.last_mark_gen = cb_gen;
                    self.last_mark_label = label;
                    Some((list, pass, vk::PipelineStageFlags2::BOTTOM_OF_PIPE))
                } else {
                    None
                }
            }
        }
    }

    /// Records D3D12 Enhanced Barrier (`D3D12_BARRIER_GROUP`) items and `(kind, sync, access)`
    /// transition signatures for the current profiled frame census (#226).
    pub(crate) fn record_barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        self.split.barrier_groups(groups);
        let mut has_write_before = false;
        let mut has_war_only = false;
        for g in groups {
            for b in &g.barriers {
                let (kind, sync, access) = match *b {
                    frame::d3d::GroupBarrier::Global { sync, access } => (0u8, sync, access),
                    frame::d3d::GroupBarrier::Texture { sync, access, .. } => (1u8, sync, access),
                    frame::d3d::GroupBarrier::Buffer { sync, access, .. } => (2u8, sync, access),
                };
                self.census.ebarrier_items += 1;
                match crate::sync::classify_ebarrier_item(sync, access) {
                    crate::sync::EBarrierItemKind::SyncNone => self.census.ebarrier_sync_none += 1,
                    crate::sync::EBarrierItemKind::ReadToRead => self.census.ebarrier_read_to_read += 1,
                    crate::sync::EBarrierItemKind::WarOnly => {
                        self.census.ebarrier_war_only += 1;
                        has_war_only = true;
                    }
                    crate::sync::EBarrierItemKind::WriteBefore => {
                        self.census.ebarrier_write_before += 1;
                        has_write_before = true;
                    }
                }
                *self
                    .census
                    .ebarrier_sigs
                    .entry((kind, sync[0], sync[1], access[0], access[1]))
                    .or_insert(0) += 1;
            }
        }
        if !groups.is_empty() && !has_write_before {
            if has_war_only {
                self.census.ebarrier_war_only_groups += 1;
            } else {
                self.census.ebarrier_skippable_groups += 1;
            }
        }
    }

    /// Records D3D12 resource barrier variants & `(before, after)` state pairs for the current
    /// profiled frame census (#226).
    pub(crate) fn record_barriers(&mut self, barriers: &[frame::d3d::ResBarrier]) {
        self.split.barriers(barriers);
        for b in barriers {
            match *b {
                frame::d3d::ResBarrier::Transition { before, after, .. } => {
                    *self.census.barrier_pairs.entry((before, after)).or_insert(0) += 1;
                }
                frame::d3d::ResBarrier::Uav { .. } => self.census.barrier_uav += 1,
                frame::d3d::ResBarrier::Aliasing { .. } => self.census.barrier_alias += 1,
                frame::d3d::ResBarrier::Other(_) => self.census.barrier_other += 1,
            }
        }
    }

    /// Records an `ExecuteIndirect` call's argument kind (`0..=3`) and whether a count buffer was
    /// provided (`count != 0`) for the current profiled frame census (#226).
    #[inline]
    pub(crate) fn record_indirect(&mut self, code: u32, has_count: bool) {
        *self.census.indirect_kinds.entry((code, has_count)).or_insert(0) += 1;
    }
}

/// The span generation of the next setup command buffer after `last`. The top bit keeps these
/// apart from `SyncState::cb_gen`, which must not move while a list is being recorded (`#258`).
pub(crate) fn next_setup_gen(last: u64) -> u64 {
    (last | (1 << 63)) + 1
}

/// Pairs adjacent mark indices sharing the same command-buffer generation (`cb_gen`) in
/// recording order, so interleaved CBs (such as `clamp_pro` opened before a body CB and closed at
/// `close_clamps`) measure their true start-to-end GPU duration (#226).
fn span_pairs(marks: &[(u32, &'static str, u64)]) -> Vec<(usize, usize)> {
    let mut by_gen: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (idx, &(_, _, cb_gen)) in marks.iter().enumerate() {
        by_gen.entry(cb_gen).or_default().push(idx);
    }
    let mut pairs = Vec::with_capacity(marks.len());
    for indices in by_gen.into_values() {
        for w in indices.windows(2) {
            pairs.push((w[0], w[1]));
        }
    }
    pairs
}

/// Formats a single render-pass target description (`#484`), preserving the exact unnamed format
/// string when no `SetName` label is present.
fn format_target_desc(fmt: &str, name: Option<&str>) -> String {
    match name.filter(|s| !s.is_empty()) {
        Some(label) => format!("{fmt}({label})"),
        None => fmt.to_owned(),
    }
}

/// Optional suffix appended to human-readable `gpuprof pipeline`/`gpuprof list` lines (`#484`).
/// Returns an empty string when unnamed so unnamed `gpuprof` output stays byte-identical.
fn format_name_suffix(name: Option<&str>) -> String {
    match name.filter(|s| !s.is_empty()) {
        Some(label) => format!(" [{label}]"),
        None => String::new(),
    }
}

/// Formats an additive `gpuprof pipename <pipe> <label>` line in `GpuProfMode::Op` (`#484`),
/// escaping line breaks so `frames.py`/`attr.py` parsers remain unaffected.
fn format_pipename_line(pipe: u64, name: Option<&str>) -> Option<String> {
    let label = name.filter(|s| !s.is_empty())?;
    let escaped: String = label
        .chars()
        .map(|c| if c == '\r' || c == '\n' { ' ' } else { c })
        .collect();
    Some(format!("gpuprof pipename {pipe:#x} {escaped}"))
}

impl VulkanBackend {
    /// A render pass began: the op mark just made (the draw's) gets a new pass number, described
    /// by its targets (format and size).
    pub(crate) fn prof_render_pass(&mut self, ext: vk::Extent2D) {
        if !self.marks_on || self.marks.len() >= MK_CAP as usize {
            return;
        }
        let p = &mut self.prof_tags;
        p.pass += 1;
        let d = |t: &frame::backend::TargetRef| {
            let fmt = self.res.images.get(&t.resource).map_or("?".to_string(), |i| format!("{:?}", i.fmt));
            format_target_desc(&fmt, self.object_names.get(&t.resource).map(|s| s.as_ref()))
        };
        let cols: Vec<String> = self.rec.targets.iter().map(d).collect();
        let dep = self.rec.depth_target.as_ref().map(d);
        p.passes.insert(p.pass, format!("render {}x{} color {cols:?} depth {dep:?}", ext.width, ext.height));
        if let Some(t) = self.mark_tags.last_mut() {
            t.2 = p.pass;
        }
        let first = self.rec.targets.first().or(self.rec.depth_target.as_ref()).copied();
        let samples = first.and_then(|t| self.res.images.get(&t.resource)).map_or(1, |i| i.desc.samples.max(1));
        let layers = self.rec.targets.iter().chain(self.rec.depth_target.iter()).filter_map(|t| self.target_sub(t).ok().map(|s| s.4)).min().unwrap_or(1);
        let shape = passsplit::PassShape {
            pass: self.prof_tags.pass,
            colors: self.rec.targets.clone(),
            depth: self.rec.depth_target,
            extent: (ext.width, ext.height),
            samples,
            layers,
        };
        if self.prof_tags.split.pass_begin(shape) {
            self.prof_tags.split.note_sync_marks(&self.marks);
        }
    }

    /// Dispatch GPU time by duration bucket and the costliest pipelines (after `finish`).
    pub fn gpu_dispatch_report(&self) -> Vec<String> {
        let n = self.marks.len();
        if n < 2 {
            return vec![];
        }
        let mut r = vec![0u64; n];
        if unsafe { self.d.dev.get_query_pool_results(self.mk_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) }.is_err() {
            return vec![];
        }
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        let mut buckets = [(0u64, 0f64); 5];
        let mut by_pipe: HashMap<u64, (f64, u64)> = HashMap::new();
        for i in 0..n - 1 {
            let (a, b) = (self.marks[i], self.marks[i + 1]);
            if a.2 != b.2 || a.1 != "op: dispatch" {
                continue;
            }
            let us = r[i + 1].saturating_sub(r[i]) as f64 * period * 1e-3;
            let k = if us < 5.0 { 0 } else if us < 20.0 { 1 } else if us < 100.0 { 2 } else if us < 1000.0 { 3 } else { 4 };
            buckets[k].0 += 1;
            buckets[k].1 += us;
            let e = by_pipe.entry(self.mark_tags[i].0).or_insert((0.0, 0));
            e.0 += us;
            e.1 += 1;
        }
        let mut out = vec![];
        for (k, name) in ["<5us", "5-20us", "20-100us", "0.1-1ms", ">1ms"].iter().enumerate() {
            out.push(format!("dispatch {name:>9}: {:>5} dispatches, {:>8.2} ms", buckets[k].0, buckets[k].1 / 1e3));
        }
        let mut v: Vec<_> = by_pipe.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for (p, (us, c)) in v.into_iter().take(8) {
            let sh: Vec<String> = self.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", self.cfg.shaders[*x as usize].1)).collect()).unwrap_or_default();
            out.push(format!("pipeline {p:#x}: {c:>4} dispatches, {:>7.2} ms  {sh:?}", us / 1e3));
        }
        out
    }

    /// GPU seconds per op class (after `finish`).
    pub fn gpu_classes(&self) -> Vec<(&'static str, f64, u64)> {
        let n = self.marks.len();
        if n < 2 {
            return vec![];
        }
        let mut r = vec![0u64; n];
        if unsafe { self.d.dev.get_query_pool_results(self.mk_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) }.is_err() {
            return vec![];
        }
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        let mut acc: BTreeMap<&'static str, (f64, u64)> = BTreeMap::new();
        for (i, j) in span_pairs(&self.marks) {
            let a = self.marks[i];
            let e = acc.entry(a.1).or_insert((0.0, 0));
            e.0 += r[j].saturating_sub(r[i]) as f64 * period * 1e-9;
            e.1 += 1;
        }
        let mut v: Vec<_> = acc.into_iter().map(|(k, (t, c))| (k, t, c)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// Starts a profiled frame using `VKB_GPUPROF_MODE` (`Op` or `Pass`): clears the marks and
    /// their pool (host reset).
    pub fn gpu_prof_start(&mut self) {
        self.gpu_prof_start_mode(ProfTags::env_mode());
    }

    /// Starts a profiled frame in explicit `mode` (`Op` or `Pass`): waits for idle, resets
    /// `mk_pool`, and snapshots `SyncStats` for the single-frame sync/barrier census (#226).
    pub(crate) fn gpu_prof_start_mode(&mut self, mode: GpuProfMode) {
        // INVARIANT (#258): the profiled frame starts on a drained queue (the host pool reset needs
        // it), and `can_parallel_lists` keeps it serial: its `inter_cb_gap` is not what steady
        // frames do. `QueueIdle` (submitgap.rs) measures those.
        self.wait_gpu();
        unsafe { self.d.dev.reset_query_pool(self.mk_pool, 0, MK_CAP) };
        self.marks.clear();
        self.mark_tags.clear();
        self.prof_indirect.clear();
        // INVARIANT (#276): the census window opened a frame ahead of the profiled frame (its lead
        // frame hashed BLAS inputs) and closes one frame after it: the reset keeps it.
        let mut unread = std::mem::take(&mut self.prof_tags.unread);
        if unread.phase == unread::Phase::Lead {
            unread.phase = unread::Phase::Profile;
        }
        self.prof_tags = ProfTags {
            unread,
            mode,
            census: ProfCensus {
                sync_start: self.sync.sync_stats.clone(),
                ..Default::default()
            },
            ..Default::default()
        };
        self.marks_on = true;
    }

    /// Ends the profiled frame: waits for the GPU and reports. Marks stay off afterwards.
    pub fn gpu_prof_report(&mut self) -> Vec<String> {
        // INVARIANT (#258): setup work still open holds a timestamp that was never submitted,
        // which would leave the whole pool "not ready".
        self.flush_setup();
        self.wait_gpu();
        self.marks_on = false;
        let mode = self.prof_tags.mode;
        let n = self.marks.len();
        if n < 2 {
            self.prof_tags.unread.phase = unread::Phase::Off;
            return vec!["gpuprof: no marks recorded".into()];
        }
        let mut r = vec![0u64; n];
        let ok = unsafe { self.d.dev.get_query_pool_results(self.mk_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) };
        if ok.is_err() {
            self.prof_tags.unread.phase = unread::Phase::Off;
            return vec![format!("gpuprof: query results not ready ({n} marks)")];
        }
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        let valid_ts: Vec<u64> = r.iter().copied().filter(|&v| v != 0).collect();
        let wall_ms = if valid_ts.len() >= 2 {
            let min_ts = *valid_ts.iter().min().unwrap_or(&0);
            let max_ts = *valid_ts.iter().max().unwrap_or(&0);
            max_ts.saturating_sub(min_ts) as f64 * period * 1e-6
        } else {
            0.0
        };
        let mut by_class: HashMap<&'static str, (f64, u64)> = HashMap::default();
        let mut by_pipe: HashMap<(u64, &'static str), (f64, u64, f64)> = HashMap::default();
        // Per pass: (list, GPU us, ops, us-or-op-count weight per pipeline).
        let mut by_pass: HashMap<u32, (u32, f64, u64, HashMap<u64, f64>)> = HashMap::default();
        let mut by_list: HashMap<u32, (f64, u64)> = HashMap::default();
        let pairs = span_pairs(&self.marks);
        let spans = pairs.len() as u64;
        for (i, j) in pairs.iter().copied() {
            let a = self.marks[i];
            let us = r[j].saturating_sub(r[i]) as f64 * period * 1e-3;
            let c = by_class.entry(a.1).or_insert((0.0, 0));
            c.0 += us;
            c.1 += 1;
            let (pipe, list, pass) = self.mark_tags[i];
            let l = by_list.entry(list).or_insert((0.0, 0));
            // A setup buffer is submitted ahead of the lists, whichever was recording when it opened.
            if !is_setup_class(a.1) {
                l.0 += us;
            }
            if a.1.starts_with("op: ") {
                if mode == GpuProfMode::Op {
                    l.1 += 1;
                }
                let e = by_pass.entry(pass).or_insert((list, 0.0, 0, HashMap::default()));
                e.1 += us;
                if mode == GpuProfMode::Op {
                    e.2 += 1;
                    *e.3.entry(pipe).or_insert(0.0) += us;
                }
            }
            if a.1 == "op: draw" || a.1 == "op: dispatch" || a.1 == crate::INDIRECT_CLASS {
                let e = by_pipe.entry((pipe, a.1)).or_insert((0.0, 0, 0.0));
                e.0 += us;
                e.1 += 1;
                e.2 = e.2.max(us);
            }
        }
        if mode == GpuProfMode::Pass {
            for (&pass, (ops, pipes)) in &self.prof_tags.pass_ops {
                let e = by_pass.entry(pass).or_insert((0, 0.0, 0, HashMap::default()));
                e.2 = *ops;
                if e.3.is_empty() {
                    for (&p, &cnt) in pipes {
                        e.3.insert(p, cnt as f64);
                    }
                }
            }
        }
        let marked_sum_ms: f64 = by_class.values().map(|v| v.0).sum::<f64>() / 1e3;
        let inter_cb_gap_ms = (wall_ms - marked_sum_ms).max(0.0);
        let mode_str = match mode {
            GpuProfMode::Op => "op",
            GpuProfMode::Pass => "pass",
        };
        let mut out = vec![format!(
            "gpuprof: mode={mode_str} {n} marks ({spans} spans), wall={wall_ms:.2} ms, active={marked_sum_ms:.2} ms, inter_cb_gap={inter_cb_gap_ms:.2} ms"
        )];
        out.push("gpuprof gap_note: inter_cb_gap is of one frame started on a drained queue with serial list recording (plus the unstamped present blit and other queues' work); steady-frame queue idle is the `gpu queue` line (VKB_LAT)".into());
        let s0 = &self.prof_tags.census.sync_start;
        let s1 = &self.sync.sync_stats;
        out.push(format!(
            "gpuprof sync_frame: ops={} epochs={} conflict_epochs={} skipped_prologues={} merged_draws={} barriers={} (narrow={} war={} title={} skipped={} att={} copy={}) syncs={} clamps={} prologues={}",
            s1.ops.saturating_sub(s0.ops),
            s1.epochs.saturating_sub(s0.epochs),
            s1.conflict_epochs.saturating_sub(s0.conflict_epochs),
            s1.skipped_prologues.saturating_sub(s0.skipped_prologues),
            s1.merged_draws.saturating_sub(s0.merged_draws),
            s1.barriers.saturating_sub(s0.barriers),
            s1.narrow_barriers.saturating_sub(s0.narrow_barriers),
            s1.war_barriers.saturating_sub(s0.war_barriers),
            s1.title_barriers.saturating_sub(s0.title_barriers),
            s1.title_barriers_skipped.saturating_sub(s0.title_barriers_skipped),
            s1.attachment_barriers.saturating_sub(s0.attachment_barriers),
            s1.copy_barriers.saturating_sub(s0.copy_barriers),
            s1.title_syncs.saturating_sub(s0.title_syncs),
            s1.clamps.saturating_sub(s0.clamps),
            s1.clamp_prologues.saturating_sub(s0.clamp_prologues),
        ));
        let mut bp: Vec<_> = self.prof_tags.census.barrier_pairs.iter().map(|(&k, &v)| (k, v)).collect();
        bp.sort_by_key(|e| std::cmp::Reverse(e.1));
        for ((before, after), count) in bp.into_iter().take(15) {
            out.push(format!("gpuprof barrier_pair before={before:#x} after={after:#x}: {count}"));
        }
        out.push(format!(
            "gpuprof barrier_extras: uav={} alias={} groups={} sync={} other={}",
            self.prof_tags.census.barrier_uav,
            self.prof_tags.census.barrier_alias,
            self.prof_tags.census.barrier_groups,
            self.prof_tags.census.barrier_sync,
            self.prof_tags.census.barrier_other,
        ));
        out.push(format!(
            "gpuprof ebarrier_summary: groups={} skippable_groups={} war_only_groups={} total_items={} sync_none={} read_to_read={} war_only={} write_before={}",
            self.prof_tags.census.barrier_groups,
            self.prof_tags.census.ebarrier_skippable_groups,
            self.prof_tags.census.ebarrier_war_only_groups,
            self.prof_tags.census.ebarrier_items,
            self.prof_tags.census.ebarrier_sync_none,
            self.prof_tags.census.ebarrier_read_to_read,
            self.prof_tags.census.ebarrier_war_only,
            self.prof_tags.census.ebarrier_write_before,
        ));
        let mut eb: Vec<_> = self.prof_tags.census.ebarrier_sigs.iter().map(|(&k, &v)| (k, v)).collect();
        eb.sort_by_key(|e| std::cmp::Reverse(e.1));
        for ((kind, sb, sa, ab, aa), count) in eb.into_iter().take(15) {
            let kch = match kind {
                0 => 'g',
                1 => 't',
                _ => 'b',
            };
            out.push(format!("gpuprof ebarrier_sig kind={kch} sync={sb:#x}->{sa:#x} acc={ab:#x}->{aa:#x}: {count}"));
        }
        if self.prof_tags.unread.phase == unread::Phase::Profile {
            let us_at: HashMap<usize, f64> = pairs.iter().map(|&(i, j)| (i, r[j].saturating_sub(r[i]) as f64 * period * 1e-3)).collect();
            let op_us = self.prof_tags.unread.profile_marks().into_iter().map(|m| if mode == GpuProfMode::Op { us_at.get(&m).copied() } else { None }).collect();
            self.prof_tags.unread.set_timing(op_us, |label| by_class.get(label).map_or(0.0, |v| v.0 / 1e3));
            self.prof_tags.unread.phase = unread::Phase::Ahead;
        }
        let split = &self.prof_tags.split;
        let sync_ms = (mode == GpuProfMode::Op).then(|| {
            let at: std::collections::HashSet<usize> = split.candidate_sync_marks.iter().copied().collect();
            pairs.iter().filter(|(i, _)| at.contains(i)).map(|&(i, j)| r[j].saturating_sub(r[i]) as f64 * period * 1e-6).sum()
        });
        out.extend(split.report(sync_ms));
        let ic = &self.prof_tags.census.indirect_kinds;
        let cnt_pair = |code: u32| -> (u64, u64) {
            (ic.get(&(code, false)).copied().unwrap_or(0), ic.get(&(code, true)).copied().unwrap_or(0))
        };
        let (d0, d1) = cnt_pair(0);
        let (di0, di1) = cnt_pair(1);
        let (cs0, cs1) = cnt_pair(2);
        let (ms0, ms1) = cnt_pair(3);
        out.push(format!(
            "gpuprof indirect_census: draw(cnt0/1)={d0}/{d1} draw_idx(cnt0/1)={di0}/{di1} dispatch(cnt0/1)={cs0}/{cs1} mesh(cnt0/1)={ms0}/{ms1}"
        ));
        let list_us: HashMap<u32, f64> = by_list.iter().map(|(&l, &(us, _))| (l, us)).collect();
        out.extend(self.prof_tags.census.queues.report(&list_us, n >= MK_CAP as usize));
        out.extend(setupsplit::report(|label| by_class.get(label).copied().unwrap_or((0.0, 0))));
        let mut cl: Vec<_> = by_class.into_iter().collect();
        cl.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for (k, (us, c)) in cl {
            out.push(format!("gpuprof class {k}: {:.2} ms, {c} spans", us / 1e3));
        }
        let mut v: Vec<_> = by_pipe.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for ((p, k), (us, c, max)) in v.into_iter().take(25) {
            let sh: Vec<String> = self.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", self.cfg.shaders.get(*x as usize).map_or("?", |s| s.1.as_str()))).collect()).unwrap_or_default();
            let suffix = format_name_suffix(self.object_names.get(&p).map(|s| s.as_ref()));
            out.push(format!("gpuprof pipeline {p:#x} {k}: {:.2} ms in {c} spans (longest {:.0} us) {sh:?}{suffix}", us / 1e3, max));
        }
        // Per pass (render pass instance, or a run of one op kind): list, ops, its top pipelines with
        // their shader hashes (first 8 hex digits), in GPU time order.
        let short = |be: &Self, p: u64| -> String {
            be.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", be.cfg.shaders.get(*x as usize).map_or("?", |s| &s.1[..8.min(s.1.len())]))).collect::<Vec<_>>().join("+")).unwrap_or_else(|| "?".into())
        };
        let mut v: Vec<_> = by_pass.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        for (pass, (list, us, ops, pipes)) in v.into_iter().take(40) {
            let mut pp: Vec<_> = pipes.into_iter().collect();
            pp.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<String> = pp.iter().take(3).map(|(p, u)| {
                if mode == GpuProfMode::Op {
                    format!("{p:#x} {:.2} ms [{}]", u / 1e3, short(self, *p))
                } else {
                    format!("{p:#x} {} ops [{}]", *u as u64, short(self, *p))
                }
            }).collect();
            let title = self.prof_tags.lists.get(list.wrapping_sub(1) as usize).copied().unwrap_or(0);
            let what = self.prof_tags.passes.get(&pass).map_or("?", |s| s.as_str());
            out.push(format!("gpuprof pass {pass} list {list} ({title:#x}): {:.2} ms in {ops} ops, {} pipelines; {what}; top {}", us / 1e3, pp.len(), top.join(", ")));
        }
        if mode == GpuProfMode::Op {
            // Every op of the frame in recording order (`gpuprof op <i> <kind> <list> <pass> <pipeline> <us>`)
            // and every pipeline's full shader hashes once (`gpuprof pipe`): for offline attribution by the
            // title's shader names (greenfield/tools/gpuprof/attr.py). Lines go to the log writer thread.
            let mut seen: HashMap<u64, ()> = HashMap::default();
            let mut seen_pass: HashMap<u32, ()> = HashMap::default();
            for (i, j) in pairs.iter().copied() {
                let a = self.marks[i];
                let Some(kind) = a.1.strip_prefix("op: ") else { continue };
                let us = r[j].saturating_sub(r[i]) as f64 * period * 1e-3;
                let (pipe, list, pass) = self.mark_tags[i];
                let kind = kind.split(' ').next().unwrap_or(kind);
                if seen_pass.insert(pass, ()).is_none() {
                    out.push(format!("gpuprof passdesc {pass} {list} {}", self.prof_tags.passes.get(&pass).map_or("?", |s| s.as_str())));
                }
                out.push(format!("gpuprof op {i} {kind} {list} {pass} {pipe:#x} {us:.2}"));
                if seen.insert(pipe, ()).is_none() {
                    let sh: Vec<String> = self.pipes.pipelines.get(&pipe).map(|p| p.shaders.iter().map(|(st, x)| format!("{st}:{}", self.cfg.shaders.get(*x as usize).map_or("?", |s| s.1.as_str()))).collect()).unwrap_or_default();
                    out.push(format!("gpuprof pipe {pipe:#x} {}", sh.join(" ")));
                    if let Some(line) = format_pipename_line(pipe, self.object_names.get(&pipe).map(|s| s.as_ref())) {
                        out.push(line);
                    }
                }
            }
        }
        let mut v: Vec<_> = by_list.into_iter().collect();
        v.sort_by_key(|a| a.0);
        for (list, (us, ops)) in v {
            let title = self.prof_tags.lists.get(list.wrapping_sub(1) as usize).copied().unwrap_or(0);
            let suffix = format_name_suffix(self.object_names.get(&title).map(|s| s.as_ref()));
            out.push(format!("gpuprof list {list} ({title:#x}): {:.2} ms in {ops} ops{suffix}", us / 1e3));
        }
        // The indirect ops' arguments as the clamp left them (scratch slots, read after the frame):
        // per pipeline, the ops, the sum and largest of groups (dispatches) or vertices x instances (draws).
        if let Some(sc) = &self.pipes.scratch {
            type IndirectStat = (u64, u64, u64, [u32; 3]);
            let mut ind: HashMap<(u64, u32), IndirectStat> = HashMap::default();
            for &(p, off, code) in &self.prof_indirect {
                let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile((sc.ptr.add(off as usize) as *const u32).add(i)) }).collect();
                let size = match code {
                    0 | 1 => u64::from(w[0]) * u64::from(w[1]),
                    2 => u64::from(w[0]) * u64::from(w[1]) * u64::from(w[2]),
                    _ => u64::from(w[0]),
                };
                let e = ind.entry((p, code)).or_insert((0, 0, 0, [0; 3]));
                e.0 += 1;
                e.1 += size;
                if size >= e.2 {
                    e.2 = size;
                    e.3 = [w[0], w[1], w[2]];
                }
            }
            let mut v: Vec<_> = ind.into_iter().collect();
            v.sort_by_key(|e| std::cmp::Reverse(e.1 .1));
            out.push(format!("gpuprof indirect: {} ops", self.prof_indirect.len()));
            for ((p, code), (n, sum, max, w)) in v.into_iter() {
                let sh: Vec<String> = self.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", self.cfg.shaders.get(*x as usize).map_or("?", |s| &s.1[..8.min(s.1.len())]))).collect()).unwrap_or_default();
                out.push(format!("gpuprof indirect {p:#x} kind {code}: {n} ops, size sum {sum} largest {max} {w:?} {sh:?}"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_mode_thins_marks_under_500_while_preserving_op_counts() {
        let mut tags = ProfTags { mode: GpuProfMode::Pass, ..Default::default() };
        let mut emitted = 0usize;
        for list_idx in 0..10u64 {
            let cb_gen = list_idx + 1;
            tags.list_start(0x1000 + list_idx);
            assert!(tags.prepare_mark(cb_gen, "other (list start, non-op commands)", 0).is_some());
            emitted += 1;
            // Simulate 800 draws in one dynamic render pass with interleaved sync/indirect marks.
            for d in 0..800u64 {
                assert!(tags.prepare_mark(cb_gen, "sync: barriers + descriptor copies", 0).is_none());
                if d % 3 == 0 {
                    assert!(tags.prepare_mark(cb_gen, crate::INDIRECT_CLASS, 0).is_none());
                }
                if let Some((_, _, st)) = tags.prepare_mark(cb_gen, "op: draw", 0xdead00 + (d % 4)) {
                    assert_eq!(st, vk::PipelineStageFlags2::BOTTOM_OF_PIPE);
                    emitted += 1;
                }
                tags.record_draw_op(0xdead00 + (d % 4));
            }
            tags.notify_end_pass();
            // Simulate 360 consecutive compute dispatches with interleaved sync/indirect marks.
            for c in 0..360u64 {
                assert!(tags.prepare_mark(cb_gen, "sync: barriers + descriptor copies", 0).is_none());
                if c % 2 == 0 {
                    assert!(tags.prepare_mark(cb_gen, crate::INDIRECT_CLASS, 0).is_none());
                }
                if let Some((_, _, st)) = tags.prepare_mark(cb_gen, "op: dispatch", 0xbeef00 + (c % 2)) {
                    assert_eq!(st, vk::PipelineStageFlags2::BOTTOM_OF_PIPE);
                    emitted += 1;
                }
            }
            assert!(tags.prepare_mark(cb_gen, "end", 0).is_some());
            emitted += 1;
        }
        assert!(emitted < 500, "Pass mode emitted {emitted} marks, expected < 500");
        let total_ops: u64 = tags.pass_ops.values().map(|(n, _)| *n).sum();
        assert_eq!(total_ops, 10 * (800 + 360));
    }

    #[test]
    fn setup_spans_pair_apart_from_list_command_buffers_258() {
        let first = next_setup_gen(0);
        let second = next_setup_gen(first);
        assert!(first > u64::from(u32::MAX) && second == first + 1);
        // A setup buffer opened while list buffer 7 is recording, submitted ahead of it.
        let marks = [(0, "op: dispatch", 7), (1, SETUP_OTHER, first), (2, "end", first), (3, "end", 7), (4, "end", second)];
        let mut pairs = span_pairs(&marks);
        pairs.sort_unstable();
        // The lone "end" of a setup buffer opened before the profiled frame pairs with nothing.
        assert_eq!(pairs, vec![(0, 3), (1, 2)]);
    }

    #[test]
    fn interleaved_cb_gen_pairs_clamp_prologue_across_body_marks() {
        let marks = vec![
            (0, "sync: clamp_prologue", 10),
            (1, "other (list start, non-op commands)", 11),
            (2, "op: draw", 11),
            (3, "end", 11),
            (4, "end", 10),
        ];
        assert_eq!(span_pairs(&marks), vec![(0, 4), (1, 2), (2, 3)]);
    }

    #[test]
    fn record_barrier_groups_classifies_items_and_group_rollups() {
        let mut tags = ProfTags { mode: GpuProfMode::Pass, ..Default::default() };
        // Call 1: SyncNone + ReadToRead only -> skippable group.
        tags.record_barrier_groups(&[
            frame::d3d::BarrierGroup {
                kind: 1,
                barriers: vec![
                    // SYNC_NONE -> ALL_SHADING, NO_ACCESS -> UAV (SyncNone)
                    frame::d3d::GroupBarrier::Texture {
                        resource: 1,
                        sync: [0x0, 0x1000],
                        access: [0x8000_0000, 0x10],
                        layout: [0, 3],
                        subresources: [0; 6],
                    },
                    // SRV (0x80) -> COPY_SOURCE (0x800) (ReadToRead)
                    frame::d3d::GroupBarrier::Texture {
                        resource: 2,
                        sync: [0x1000, 0x200],
                        access: [0x80, 0x800],
                        layout: [1, 2],
                        subresources: [0; 6],
                    },
                ],
            },
        ]);
        // Call 2: SRV -> UAV + SyncNone -> war_only group.
        tags.record_barrier_groups(&[
            frame::d3d::BarrierGroup {
                kind: 2,
                barriers: vec![
                    frame::d3d::GroupBarrier::Buffer {
                        resource: 3,
                        sync: [0x1000, 0x80],
                        access: [0x80, 0x10],
                        offset: 0,
                        size: 64,
                    },
                ],
            },
        ]);
        // Call 3: UAV->UAV (WriteBefore), UAV->SRV (WriteBefore), COMMON->SRV (WriteBefore) -> full memory barrier group.
        tags.record_barrier_groups(&[
            frame::d3d::BarrierGroup {
                kind: 2,
                barriers: vec![
                    frame::d3d::GroupBarrier::Buffer {
                        resource: 4,
                        sync: [0x1000, 0x1000],
                        access: [0x10, 0x10],
                        offset: 0,
                        size: 64,
                    },
                    frame::d3d::GroupBarrier::Buffer {
                        resource: 5,
                        sync: [0x1000, 0x1000],
                        access: [0x10, 0x80],
                        offset: 0,
                        size: 64,
                    },
                    frame::d3d::GroupBarrier::Buffer {
                        resource: 6,
                        sync: [0x80, 0x1000],
                        access: [0x0, 0x80],
                        offset: 0,
                        size: 64,
                    },
                ],
            },
        ]);
        assert_eq!(tags.census.ebarrier_items, 6);
        assert_eq!(tags.census.ebarrier_sync_none, 1);
        assert_eq!(tags.census.ebarrier_read_to_read, 1);
        assert_eq!(tags.census.ebarrier_war_only, 1);
        assert_eq!(tags.census.ebarrier_write_before, 3);
        assert_eq!(tags.census.ebarrier_skippable_groups, 1);
        assert_eq!(tags.census.ebarrier_war_only_groups, 1);
        assert_eq!(tags.census.ebarrier_sigs.get(&(1, 0x0, 0x1000, 0x8000_0000, 0x10)), Some(&1));
        assert_eq!(tags.census.ebarrier_sigs.get(&(2, 0x1000, 0x1000, 0x10, 0x10)), Some(&1));
    }

    #[test]
    fn census_tracks_barriers_indirects_and_sync_delta() {
        let mut tags = ProfTags { mode: GpuProfMode::Pass, ..Default::default() };
        tags.record_barriers(&[
            frame::d3d::ResBarrier::Transition { resource: 1, subresource: 0, before: 0x8, after: 0x40, flags: 0 },
            frame::d3d::ResBarrier::Transition { resource: 2, subresource: 0, before: 0x8, after: 0x40, flags: 0 },
            frame::d3d::ResBarrier::Uav { resource: 3 },
            frame::d3d::ResBarrier::Aliasing { before: 4, after: 5 },
        ]);
        tags.record_indirect(0, false);
        tags.record_indirect(1, true);
        tags.record_indirect(2, false);
        assert_eq!(tags.census.barrier_pairs.get(&(0x8, 0x40)), Some(&2));
        assert_eq!(tags.census.barrier_uav, 1);
        assert_eq!(tags.census.barrier_alias, 1);
        assert_eq!(tags.census.indirect_kinds.get(&(0, false)), Some(&1));
        assert_eq!(tags.census.indirect_kinds.get(&(1, true)), Some(&1));
        assert_eq!(tags.census.indirect_kinds.get(&(2, false)), Some(&1));
    }

    #[test]
    fn pass_split_census_is_fed_by_the_marks_and_barriers_of_both_modes() {
        let shape = |n, r| passsplit::PassShape {
            pass: n,
            colors: vec![frame::backend::TargetRef { handle: 0, resource: r, desc: None, depth: false }],
            depth: None,
            extent: (8, 8),
            samples: 1,
            layers: 1,
        };
        let read = |resource| [frame::d3d::ResBarrier::Transition { resource, subresource: 0, before: 0x4, after: 0x80, flags: 0 }];
        for mode in [GpuProfMode::Op, GpuProfMode::Pass] {
            let mut tags = ProfTags { mode, ..Default::default() };
            tags.list_start(1);
            tags.split.pass_begin(shape(1, 1));
            tags.record_barriers(&read(1));
            // Pass mode writes no timestamp for an indirect op, and it must not exclude the read.
            tags.prepare_mark(1, crate::INDIRECT_CLASS, 0);
            tags.prepare_mark(1, "op: draw", 0);
            assert!(tags.split.pass_begin(shape(2, 2)), "{mode:?}");
            tags.record_barriers(&read(2));
            tags.prepare_mark(1, "op: dispatch", 0);
            assert!(!tags.split.pass_begin(shape(3, 3)), "{mode:?}");
            tags.record_barriers(&read(3));
            tags.list_start(2);
            assert!(!tags.split.pass_begin(shape(4, 4)), "{mode:?}");
            assert_eq!((tags.split.attachment_reads, tags.split.candidates), (3, 1), "{mode:?}");
        }
    }

    #[test]
    fn dev_debug_labels_off_by_default() {
        assert!(!crate::envc!("VKB_DEBUG_LABELS").is_ok_and(|v| v == "1"));
    }

    #[test]
    fn gpuprof_name_enrichment_preserves_unnamed_output_484() {
        assert_eq!(format_target_desc("R16G16B16A16_SFLOAT", None), "R16G16B16A16_SFLOAT");
        assert_eq!(format_target_desc("R16G16B16A16_SFLOAT", Some("")), "R16G16B16A16_SFLOAT");
        assert_eq!(
            format_target_desc("R16G16B16A16_SFLOAT", Some("SceneColor")),
            "R16G16B16A16_SFLOAT(SceneColor)"
        );
        assert_eq!(format_name_suffix(None), "");
        assert_eq!(format_name_suffix(Some("")), "");
        assert_eq!(format_name_suffix(Some("ShadowPass")), " [ShadowPass]");
        assert_eq!(format_pipename_line(0x1234, None), None);
        assert_eq!(format_pipename_line(0x1234, Some("")), None);
        assert_eq!(
            format_pipename_line(0x1234, Some("GBuffer\nPass\r")),
            Some("gpuprof pipename 0x1234 GBuffer Pass ".to_string())
        );
    }
}

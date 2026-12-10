//! Live GPU profile of one frame by title pipeline (`<shot>.gpuprof` next to the run's shot path):
//! the op-class timestamp marks (`mark`) are cleared at one present, recorded for the next frame and
//! read at the present after it, then logged as GPU time per op class and the costliest title
//! pipelines with their shader hashes.
//!
//! Why home-made (rule 19): RGP shows per-event durations but only RADV's pipeline hashes, and the
//! title has no PIX markers (running-the-game.md), so it cannot say which title shader is slow. The
//! marks are ALL_COMMANDS timestamps: each waits for the work before it, so the profiled frame runs
//! serialised and its sums are upper bounds of the overlapped frame; good for ranking, not totals.

use crate::fx::{FxNew, HashMap};
use std::collections::BTreeMap;
use crate::{VulkanBackend, MK_CAP};
use ash::vk;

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
}

impl ProfTags {
    pub(crate) fn list_start(&mut self, list: u64) {
        self.list += 1;
        self.lists.push(list);
        self.last = "";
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
        let d = |t: &frame::backend::TargetRef| self.res.images.get(&t.resource).map_or("?".to_string(), |i| format!("{:?}", i.fmt));
        let cols: Vec<String> = self.rec.targets.iter().map(d).collect();
        let dep = self.rec.depth_target.as_ref().map(d);
        p.passes.insert(p.pass, format!("render {}x{} color {cols:?} depth {dep:?}", ext.width, ext.height));
        if let Some(t) = self.mark_tags.last_mut() {
            t.2 = p.pass;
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
        for i in 0..n - 1 {
            let (a, b) = (self.marks[i], self.marks[i + 1]);
            if a.2 != b.2 {
                continue;
            }
            let e = acc.entry(a.1).or_insert((0.0, 0));
            e.0 += r[i + 1].saturating_sub(r[i]) as f64 * period * 1e-9;
            e.1 += 1;
        }
        let mut v: Vec<_> = acc.into_iter().map(|(k, (t, c))| (k, t, c)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// Starts a profiled frame: clears the marks and their pool (host reset).
    pub fn gpu_prof_start(&mut self) {
        self.wait_gpu();
        unsafe { self.d.dev.reset_query_pool(self.mk_pool, 0, MK_CAP) };
        self.marks.clear();
        self.mark_tags.clear();
        self.prof_indirect.clear();
        self.prof_tags = ProfTags::default();
        self.marks_on = true;
    }

    /// Ends the profiled frame: waits for the GPU and reports. Marks stay off afterwards.
    pub fn gpu_prof_report(&mut self) -> Vec<String> {
        self.wait_gpu();
        self.marks_on = false;
        let n = self.marks.len();
        if n < 2 {
            return vec!["gpuprof: no marks recorded".into()];
        }
        let mut r = vec![0u64; n];
        let ok = unsafe { self.d.dev.get_query_pool_results(self.mk_pool, 0, &mut r, vk::QueryResultFlags::TYPE_64) };
        if ok.is_err() {
            return vec![format!("gpuprof: query results not ready ({n} marks)")];
        }
        let period = unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period as f64;
        let mut by_class: HashMap<&'static str, (f64, u64)> = HashMap::default();
        let mut by_pipe: HashMap<(u64, &'static str), (f64, u64, f64)> = HashMap::default();
        // Per pass: (list, GPU us, ops, us per pipeline).
        let mut by_pass: HashMap<u32, (u32, f64, u64, HashMap<u64, f64>)> = HashMap::default();
        let mut by_list: HashMap<u32, (f64, u64)> = HashMap::default();
        for i in 0..n - 1 {
            let (a, b) = (self.marks[i], self.marks[i + 1]);
            if a.2 != b.2 {
                continue;
            }
            let us = r[i + 1].saturating_sub(r[i]) as f64 * period * 1e-3;
            let c = by_class.entry(a.1).or_insert((0.0, 0));
            c.0 += us;
            c.1 += 1;
            let (pipe, list, pass) = self.mark_tags[i];
            let l = by_list.entry(list).or_insert((0.0, 0));
            l.0 += us;
            if a.1.starts_with("op: ") {
                l.1 += 1;
                let e = by_pass.entry(pass).or_insert((list, 0.0, 0, HashMap::default()));
                e.1 += us;
                e.2 += 1;
                *e.3.entry(pipe).or_insert(0.0) += us;
            }
            if a.1 == "op: draw" || a.1 == "op: dispatch" || a.1 == crate::INDIRECT_CLASS {
                let e = by_pipe.entry((pipe, a.1)).or_insert((0.0, 0, 0.0));
                e.0 += us;
                e.1 += 1;
                e.2 = e.2.max(us);
            }
        }
        let total: f64 = by_class.values().map(|v| v.0).sum();
        let mut out = vec![format!("gpuprof: {n} marks, {:.2} ms serialised GPU time in marked spans", total / 1e3)];
        let mut cl: Vec<_> = by_class.into_iter().collect();
        cl.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for (k, (us, c)) in cl {
            out.push(format!("gpuprof class {k}: {:.2} ms, {c} spans", us / 1e3));
        }
        let mut v: Vec<_> = by_pipe.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        for ((p, k), (us, c, max)) in v.into_iter().take(25) {
            let sh: Vec<String> = self.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", self.cfg.shaders.get(*x as usize).map_or("?", |s| s.1.as_str()))).collect()).unwrap_or_default();
            out.push(format!("gpuprof pipeline {p:#x} {k}: {:.2} ms in {c} ops (longest {:.0} us) {sh:?}", us / 1e3, max));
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
            let top: Vec<String> = pp.iter().take(3).map(|(p, u)| format!("{p:#x} {:.2} ms [{}]", u / 1e3, short(self, *p))).collect();
            let title = self.prof_tags.lists.get(list.wrapping_sub(1) as usize).copied().unwrap_or(0);
            let what = self.prof_tags.passes.get(&pass).map_or("?", |s| s.as_str());
            out.push(format!("gpuprof pass {pass} list {list} ({title:#x}): {:.2} ms in {ops} ops, {} pipelines; {what}; top {}", us / 1e3, pp.len(), top.join(", ")));
        }
        // Every op of the frame in recording order (`gpuprof op <i> <kind> <list> <pass> <pipeline> <us>`)
        // and every pipeline's full shader hashes once (`gpuprof pipe`): for offline attribution by the
        // title's shader names (greenfield/tools/gpuprof/attr.py). Lines go to the log writer thread.
        let mut seen: HashMap<u64, ()> = HashMap::default();
        let mut seen_pass: HashMap<u32, ()> = HashMap::default();
        for i in 0..n - 1 {
            let (a, b) = (self.marks[i], self.marks[i + 1]);
            if a.2 != b.2 {
                continue;
            }
            let Some(kind) = a.1.strip_prefix("op: ") else { continue };
            let us = r[i + 1].saturating_sub(r[i]) as f64 * period * 1e-3;
            let (pipe, list, pass) = self.mark_tags[i];
            let kind = kind.split(' ').next().unwrap_or(kind);
            if seen_pass.insert(pass, ()).is_none() {
                out.push(format!("gpuprof passdesc {pass} {list} {}", self.prof_tags.passes.get(&pass).map_or("?", |s| s.as_str())));
            }
            out.push(format!("gpuprof op {i} {kind} {list} {pass} {pipe:#x} {us:.2}"));
            if seen.insert(pipe, ()).is_none() {
                let sh: Vec<String> = self.pipes.pipelines.get(&pipe).map(|p| p.shaders.iter().map(|(st, x)| format!("{st}:{}", self.cfg.shaders.get(*x as usize).map_or("?", |s| s.1.as_str()))).collect()).unwrap_or_default();
                out.push(format!("gpuprof pipe {pipe:#x} {}", sh.join(" ")));
            }
        }
        let mut v: Vec<_> = by_list.into_iter().collect();
        v.sort_by_key(|a| a.0);
        for (list, (us, ops)) in v {
            let title = self.prof_tags.lists.get(list.wrapping_sub(1) as usize).copied().unwrap_or(0);
            out.push(format!("gpuprof list {list} ({title:#x}): {:.2} ms in {ops} ops", us / 1e3));
        }
        // The indirect ops' arguments as the clamp left them (scratch slots, read after the frame):
        // per pipeline, the ops, the sum and largest of groups (dispatches) or vertices x instances (draws).
        if let Some(sc) = &self.pipes.scratch {
            let mut ind: HashMap<(u64, u32), (u64, u64, u64, [u32; 3])> = HashMap::default();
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
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            out.push(format!("gpuprof indirect: {} ops", self.prof_indirect.len()));
            for ((p, code), (n, sum, max, w)) in v.into_iter() {
                let sh: Vec<String> = self.pipes.pipelines.get(&p).map(|i| i.shaders.iter().map(|(st, x)| format!("{st} {}", self.cfg.shaders.get(*x as usize).map_or("?", |s| &s.1[..8.min(s.1.len())]))).collect()).unwrap_or_default();
                out.push(format!("gpuprof indirect {p:#x} kind {code}: {n} ops, size sum {sum} largest {max} {w:?} {sh:?}"));
            }
        }
        out
    }
}

//! The pass graph of a replayed present: a planning tool for widening a
//! backend pass by pass.
//!
//! [`PassBuilder`] is a [`Backend`] that watches the replay and cuts the
//! executed lists into passes:
//! - raster: draws (and mesh dispatches) sharing the same render targets;
//! - compute: dispatches and indirect executions of a compute pipeline up to
//!   the next barrier;
//! - copy: copies and resolves up to the next barrier;
//! - clear: render target and depth clears.
//!
//! Per pass it records the pipelines, the resources read and written and the
//! work counts. Reads and writes come from the descriptor slots the GPU layer
//! read for the pass's calls (shader views read; unordered views written),
//! the bound targets (written), copy and clear destinations (written), root
//! view and vertex/index buffer addresses (read). Addresses are mapped to
//! resource objects where one covers them (`AddrIndex`), else to 4 KiB pages.
//!
//! Limit: a call whose slot reads exceed [`BINDLESS`] reads the whole
//! descriptor heap (bindless shaders); its views are not added to the pass's
//! sets (`bindless_calls` counts them), so dependencies through bindless
//! reads are not drawn.

use crate::addr::{AddrClass, AddrIndex};
use crate::backend::*;
use crate::d3d::*;
use crate::objects::Kind;
use crate::scan::Scan;
use crate::texture::{TexKey, TextureInfo};
use crate::views::{Resolved, View};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Slot reads of one call above which it counts as bindless.
pub const BINDLESS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Res {
    /// A resource object (texture or buffer).
    Obj(u64),
    /// A texture the title placed in memory without an object (its address).
    Placed(u64),
    /// Memory no resource covers (4 KiB page address).
    Mem(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Compute,
    Raster,
    Copy,
    Clear,
}

impl PassKind {
    pub fn name(self) -> &'static str {
        match self {
            PassKind::Compute => "compute",
            PassKind::Raster => "raster",
            PassKind::Copy => "copy",
            PassKind::Clear => "clear",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pass {
    pub id: usize,
    pub kind: PassKind,
    pub list: u64,
    /// Indices into `CallLog::calls` (state calls since the previous pass of
    /// the list through the last work call).
    pub first_call: usize,
    pub last_call: usize,
    pub pipelines: BTreeSet<u64>,
    pub draws: u32,
    pub dispatches: u32,
    pub indirects: u32,
    pub copies: u32,
    pub clears: u32,
    pub targets: Vec<Res>,
    pub depth: Option<Res>,
    pub reads: BTreeSet<Res>,
    pub writes: BTreeSet<Res>,
    pub bindless_calls: u32,
    /// Draws geometry from vertex/index buffers or mesh shaders.
    pub geometry: bool,
    /// Order of the queue `Execute` that ran the pass.
    pub submit: usize,
}

struct Cur {
    pass: Pass,
    targets_key: Vec<u64>,
}

pub struct PassBuilder<'a> {
    scan: &'a Scan,
    addr: &'a AddrIndex,
    seq: u64,
    idx: usize,
    pub passes: Vec<Pass>,
    cur: Option<Cur>,
    list: u64,
    cursor: usize,
    pending: Vec<(Res, bool)>,
    pending_n: usize,
    pipeline: u64,
    targets: Vec<TargetRef>,
    depth: Option<TargetRef>,
    root: BTreeMap<(Stage, u32), u64>,
    vertex: Vec<u64>,
    index: Option<u64>,
    submits: usize,
    /// Placed textures seen, by `Res::Placed` address.
    pub placed: HashMap<Res, TexKey>,
    /// Resources the present calls named.
    pub presented: Vec<Res>,
}

impl<'a> PassBuilder<'a> {
    pub fn new(scan: &'a Scan, addr: &'a AddrIndex) -> Self {
        PassBuilder {
            scan,
            addr,
            seq: 0,
            idx: 0,
            passes: Vec::new(),
            cur: None,
            list: 0,
            cursor: 0,
            pending: Vec::new(),
            pending_n: 0,
            pipeline: 0,
            targets: Vec::new(),
            depth: None,
            root: BTreeMap::new(),
            vertex: Vec::new(),
            index: None,
            submits: 0,
            placed: HashMap::new(),
            presented: Vec::new(),
        }
    }

    fn res_of_addr(&self, address: u64) -> Res {
        match self.addr.classify(address, 1, self.seq) {
            AddrClass::Resource(id) | AddrClass::ResourceEstimate(id) => Res::Obj(id),
            _ => Res::Mem(address & !0xfff),
        }
    }

    fn finish(&mut self) {
        if let Some(c) = self.cur.take() {
            let mut p = c.pass;
            p.id = self.passes.len();
            self.cursor = p.last_call + 1;
            self.passes.push(p);
        }
    }

    /// The current pass, started (and the previous one finished) when the kind or targets differ.
    fn pass(&mut self, kind: PassKind) -> &mut Pass {
        let key: Vec<u64> = if kind == PassKind::Raster {
            self.targets.iter().chain(self.depth.iter()).map(|t| t.resource).collect()
        } else {
            vec![]
        };
        let same = self.cur.as_ref().is_some_and(|c| c.pass.kind == kind && c.targets_key == key);
        if !same {
            self.finish();
            let res = |t: &TargetRef| Res::Obj(t.resource);
            self.cur = Some(Cur {
                targets_key: key,
                pass: Pass {
                    id: 0,
                    kind,
                    list: self.list,
                    first_call: self.cursor.min(self.idx),
                    last_call: self.idx,
                    pipelines: BTreeSet::new(),
                    draws: 0,
                    dispatches: 0,
                    indirects: 0,
                    copies: 0,
                    clears: 0,
                    targets: if kind == PassKind::Raster { self.targets.iter().map(res).collect() } else { vec![] },
                    depth: if kind == PassKind::Raster { self.depth.as_ref().map(res) } else { None },
                    reads: BTreeSet::new(),
                    writes: BTreeSet::new(),
                    bindless_calls: 0,
                    geometry: false,
                    submit: self.submits,
                },
            });
        }
        let idx = self.idx;
        let p = &mut self.cur.as_mut().unwrap().pass;
        p.last_call = idx;
        p
    }

    /// Adds the call's slot reads and bound addresses to the pass.
    fn attach_reads(&mut self, stage: Stage) {
        let pending = std::mem::take(&mut self.pending);
        let big = self.pending_n > BINDLESS;
        let roots: Vec<u64> = self.root.iter().filter(|((s, _), _)| *s == stage).map(|(_, a)| *a).collect();
        let root_res: Vec<Res> = roots.iter().filter(|&&a| a != 0).map(|&a| self.res_of_addr(a)).collect();
        let geo: Vec<Res> = if stage == Stage::Graphics {
            self.vertex.iter().copied().chain(self.index).filter(|&a| a != 0).map(|a| self.res_of_addr(a)).collect()
        } else {
            vec![]
        };
        let has_geo = !geo.is_empty();
        let pipe = self.pipeline;
        let p = &mut self.cur.as_mut().unwrap().pass;
        if pipe != 0 {
            p.pipelines.insert(pipe);
        }
        if big {
            p.bindless_calls += 1;
        } else {
            for (r, w) in pending {
                p.reads.insert(r);
                if w {
                    p.writes.insert(r);
                }
            }
        }
        p.reads.extend(root_res);
        p.reads.extend(geo);
        p.geometry |= has_geo;
    }

    fn pipeline_is_compute(&self) -> Option<bool> {
        match &self.scan.objects.get(self.pipeline, self.seq)?.kind {
            Kind::Pipeline(p) => Some(p.shaders.iter().all(|(s, _)| s == "compute")),
            _ => None,
        }
    }

    fn tex_res(&mut self, resource: u64) -> Res {
        Res::Obj(resource)
    }
}

impl Backend for PassBuilder<'_> {
    fn tick(&mut self, seq: u64) {
        self.seq = seq;
        self.idx = self.scan.log.calls.partition_point(|c| c.seq < seq);
        self.pending.clear();
        self.pending_n = 0;
    }
    fn begin_list(&mut self, list: Id, _a: Id, _p: Id) {
        self.finish();
        self.list = list;
        self.cursor = self.idx;
        self.pipeline = 0;
        self.targets.clear();
        self.depth = None;
        self.root.clear();
        self.vertex.clear();
        self.index = None;
    }
    fn end_list(&mut self, _l: Id) {
        self.finish();
    }
    fn submit(&mut self, _q: Id, _l: &[Id]) {
        self.finish();
        self.submits += 1;
    }
    fn present(&mut self, _q: Id, r: &[Id]) {
        self.presented.extend(r.iter().map(|&x| Res::Obj(x)));
    }
    fn slot_read(&mut self, v: &SlotView) {
        self.pending_n += 1;
        if self.pending_n > BINDLESS {
            return;
        }
        let Resolved::View(view) = &v.resolved else { return };
        match view {
            View::Shader { resource, .. } if *resource != 0 => self.pending.push((Res::Obj(*resource), false)),
            View::Unordered { resource, .. } if *resource != 0 => self.pending.push((Res::Obj(*resource), true)),
            View::Constant { address, .. } => {
                let r = self.res_of_addr(*address);
                self.pending.push((r, false))
            }
            View::Placed { unordered, resource, desc } => {
                let address = view.placed_address().unwrap_or(0);
                if address == 0 {
                    return;
                }
                let _ = desc;
                let r = if resource[0] == 1 {
                    self.res_of_addr(address)
                } else {
                    match self.addr.classify(address, 1, self.seq) {
                        AddrClass::Resource(id) | AddrClass::ResourceEstimate(id) => Res::Obj(id),
                        _ => {
                            let r = Res::Placed(address);
                            self.placed.entry(r).or_insert(TexKey::Placed { address, desc: *resource });
                            r
                        }
                    }
                };
                self.pending.push((r, *unordered));
            }
            _ => {}
        }
    }
    fn set_pipeline(&mut self, p: Id) {
        self.pipeline = p;
    }
    fn set_root_view(&mut self, s: Stage, slot: u32, a: u64) {
        self.root.insert((s, slot), a);
    }
    fn set_vertex_buffers(&mut self, first: u32, v: &[VertexView]) {
        let need = first as usize + v.len();
        if self.vertex.len() < need {
            self.vertex.resize(need, 0);
        }
        for (i, x) in v.iter().enumerate() {
            self.vertex[first as usize + i] = x.address;
        }
    }
    fn set_index_buffer(&mut self, v: Option<IndexView>) {
        self.index = v.map(|v| v.address);
    }
    fn set_targets(&mut self, t: &[TargetRef], d: Option<TargetRef>) {
        self.targets = t.to_vec();
        self.depth = d;
    }
    fn draw(&mut self, _a: u32, _b: u32, _c: u32, _d: u32) {
        self.raster_work(false);
    }
    fn dispatch(&mut self, _x: u32, _y: u32, _z: u32) {
        self.pass(PassKind::Compute);
        self.attach_reads(Stage::Compute);
        self.cur.as_mut().unwrap().pass.dispatches += 1;
    }
    fn dispatch_mesh(&mut self, _x: u32, _y: u32, _z: u32) {
        self.raster_work(true);
    }
    fn execute_indirect(&mut self, _s: Id, _m: u32, args: Id, _ao: u64, count: Id, _co: u64) {
        let compute = self.pipeline_is_compute().unwrap_or(true);
        if compute {
            self.pass(PassKind::Compute);
            self.attach_reads(Stage::Compute);
        } else {
            self.pass(PassKind::Raster);
            self.attach_reads(Stage::Graphics);
        }
        let p = &mut self.cur.as_mut().unwrap().pass;
        p.indirects += 1;
        p.reads.insert(Res::Obj(args));
        if count != 0 {
            p.reads.insert(Res::Obj(count));
        }
    }
    fn clear_uav(&mut self, u: &UavRef, _v: [u32; 4], _f: bool, _r: &[Rect]) {
        let p = self.pass(PassKind::Clear);
        p.clears += 1;
        if let Resolved::View(View::Unordered { resource, .. }) = &u.resolved {
            p.writes.insert(Res::Obj(*resource));
        } else if u.resource != 0 {
            p.writes.insert(Res::Obj(u.resource));
        }
    }
    fn clear_rtv(&mut self, t: TargetRef, _c: [f32; 4], _r: &[Rect]) {
        let p = self.pass(PassKind::Clear);
        p.clears += 1;
        p.writes.insert(Res::Obj(t.resource));
    }
    fn clear_dsv(&mut self, t: TargetRef, _f: u32, _d: f32, _s: u8, _r: &[Rect]) {
        let p = self.pass(PassKind::Clear);
        p.clears += 1;
        p.writes.insert(Res::Obj(t.resource));
    }
    fn copy_buffer_region(&mut self, d: Id, _do: u64, s: Id, _so: u64, _l: u64) {
        let (dr, sr) = (self.tex_res(d), self.tex_res(s));
        let p = self.pass(PassKind::Copy);
        p.copies += 1;
        p.writes.insert(dr);
        p.reads.insert(sr);
    }
    fn copy_texture_region(&mut self, d: Option<TexLoc>, _x: u32, _y: u32, _z: u32, s: Option<TexLoc>, _b: Option<Box3>) {
        let p = self.pass(PassKind::Copy);
        p.copies += 1;
        if let Some(d) = d {
            p.writes.insert(Res::Obj(d.resource));
        }
        if let Some(s) = s {
            p.reads.insert(Res::Obj(s.resource));
        }
    }
    fn copy_resource(&mut self, d: Id, s: Id) {
        let p = self.pass(PassKind::Copy);
        p.copies += 1;
        p.writes.insert(Res::Obj(d));
        p.reads.insert(Res::Obj(s));
    }
    fn resolve(&mut self, d: Id, _ds: u32, s: Id, _ss: u32, _f: u32) {
        let p = self.pass(PassKind::Copy);
        p.copies += 1;
        p.writes.insert(Res::Obj(d));
        p.reads.insert(Res::Obj(s));
    }
    fn barrier(&mut self, _b: &[ResBarrier]) {
        self.barrier_cut();
    }
    fn barrier_groups(&mut self, _g: &[BarrierGroup]) {
        self.barrier_cut();
    }
    fn draw_indexed(&mut self, _a: u32, _b: u32, _c: u32, _d: i32, _e: u32) {
        self.raster_work(false);
    }
}

impl PassBuilder<'_> {
    fn raster_work(&mut self, mesh: bool) {
        self.pass(PassKind::Raster);
        self.attach_reads(Stage::Graphics);
        let p = &mut self.cur.as_mut().unwrap().pass;
        p.draws += 1;
        if mesh {
            p.geometry = true;
        }
        // Targets are written.
        let t: Vec<Res> = p.targets.iter().copied().chain(p.depth).collect();
        p.writes.extend(t);
    }

    /// A barrier ends a compute, copy or clear run.
    fn barrier_cut(&mut self) {
        if self.cur.as_ref().is_some_and(|c| c.pass.kind != PassKind::Raster) {
            self.finish();
        }
    }
}

/// How an input of a pass is available when nothing in the present made it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    /// `host.bin` window-start contents.
    HostBin,
    /// Console-tiled title memory (texture or restored buffer memory).
    Memory,
    /// Nothing recorded (render target never read before written, GPU-made).
    None(String),
}

#[derive(Debug, Clone)]
pub struct PassDeps {
    /// Earlier passes that wrote something this pass reads: (pass, resources).
    pub from: BTreeMap<usize, Vec<Res>>,
    /// Reads nothing in the present wrote.
    pub external: Vec<(Res, Input)>,
}

pub struct Graph {
    pub passes: Vec<Pass>,
    pub deps: Vec<PassDeps>,
    /// Suggested widening order (pass ids).
    pub order: Vec<usize>,
    /// The first raster pass that draws real geometry into depth plus colour.
    pub first_geometry: Option<usize>,
    /// Passes the presented resource depends on (through the drawn edges).
    pub contributes: Vec<bool>,
    pub reference: Vec<RefPair>,
    pub presented: Vec<Res>,
}

#[derive(Clone, Debug)]
pub struct RefPair {
    pub res: Res,
    pub writers: Vec<usize>,
    pub readers_after: Vec<usize>,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub read_before_write: bool,
    pub presented: bool,
}

fn n_passes(p: &[Pass]) -> usize {
    p.len()
}

fn info_of<'t>(r: Res, placed: &HashMap<Res, TexKey>, textures: &'t BTreeMap<TexKey, TextureInfo>) -> Option<&'t TextureInfo> {
    match r {
        Res::Obj(id) => textures.get(&TexKey::Object(id)),
        Res::Placed(_) => placed.get(&r).and_then(|k| textures.get(k)),
        Res::Mem(_) => None,
    }
}

impl Graph {
    /// The passes `target` depends on (itself included), in widening order.
    pub fn closure(&self, target: usize) -> Vec<usize> {
        let mut seen = vec![false; self.passes.len()];
        let mut stack = vec![target];
        while let Some(i) = stack.pop() {
            if !std::mem::replace(&mut seen[i], true) {
                stack.extend(self.deps[i].from.keys().copied());
            }
        }
        self.order.iter().copied().filter(|&i| seen[i]).collect()
    }
    pub fn build(b: PassBuilder<'_>, textures: &BTreeMap<TexKey, TextureInfo>) -> Graph {
        let PassBuilder { passes, placed, presented, scan, addr, .. } = b;
        let mut last_writer: HashMap<Res, usize> = HashMap::new();
        let mut writers: HashMap<Res, Vec<usize>> = HashMap::new();
        let mut deps = Vec::new();
        let mut readers: HashMap<Res, Vec<usize>> = HashMap::new();
        let mut rbw: BTreeSet<Res> = BTreeSet::new();
        for p in &passes {
            let mut d = PassDeps { from: BTreeMap::new(), external: Vec::new() };
            for &r in &p.reads {
                readers.entry(r).or_default().push(p.id);
                match last_writer.get(&r) {
                    Some(&w) => d.from.entry(w).or_default().push(r),
                    None => {
                        d.external.push((r, external_input(r, &placed, textures, scan, addr)));
                        if p.writes.contains(&r) {
                            // read-modify-write of an external resource
                        }
                        if !writers.contains_key(&r) {
                            rbw.insert(r);
                        }
                    }
                }
            }
            for &w in &p.writes {
                last_writer.insert(w, p.id);
                writers.entry(w).or_default().push(p.id);
            }
            deps.push(d);
        }
        // Widening order: greedy over passes whose producers are done; fewest
        // unusable external inputs first, then smallest.
        let n = passes.len();
        let mut done = vec![false; n];
        let mut order = Vec::new();
        // Passes the presented image depends on, by walking dependencies back.
        let presented_set: BTreeSet<Res> = presented.iter().copied().collect();
        let mut contributes = vec![false; n_passes(&passes)];
        let mut stack: Vec<usize> = passes.iter().filter(|p| p.writes.iter().any(|w| presented_set.contains(w))).map(|p| p.id).collect();
        while let Some(i) = stack.pop() {
            if std::mem::replace(&mut contributes[i], true) {
                continue;
            }
            stack.extend(deps[i].from.keys().copied());
        }
        let missing = |i: usize| deps[i].external.iter().filter(|(_, k)| matches!(k, Input::None(_))).count();
        let size = |i: usize| (passes[i].draws + passes[i].dispatches + passes[i].indirects + passes[i].copies + passes[i].clears) as usize;
        while order.len() < n {
            let pick = (0..n)
                .filter(|&i| !done[i] && deps[i].from.keys().all(|&w| done[w]))
                .min_by_key(|&i| (!contributes[i], missing(i), size(i), passes[i].reads.len(), i));
            let i = pick.unwrap_or_else(|| (0..n).find(|&i| !done[i]).unwrap());
            done[i] = true;
            order.push(i);
        }
        // Real geometry into the G-buffer: several colour targets plus depth
        // and more than a handful of draws or indirect executions (the title
        // draws GPU-driven through ExecuteIndirect).
        let first_geometry = passes.iter().position(|p| {
            p.kind == PassKind::Raster && p.targets.len() >= 2 && p.depth.is_some() && p.draws + p.indirects >= 2
        });
        let mut reference = Vec::new();
        for (&r, w) in &writers {
            let Some(info) = info_of(r, &placed, textures) else { continue };
            if !matches!(info.source, crate::texture::Source::HostBin { .. }) {
                continue;
            }
            reference.push(RefPair {
                res: r,
                writers: w.clone(),
                readers_after: readers.get(&r).map(|v| v.iter().copied().filter(|x| *x > w[0]).collect()).unwrap_or_default(),
                format: info.format,
                width: info.width,
                height: info.height,
                read_before_write: rbw.contains(&r),
                presented: presented_set.contains(&r),
            });
        }
        reference.sort_by_key(|r| (std::cmp::Reverse(r.presented), r.read_before_write, std::cmp::Reverse(r.width * r.height), r.writers[0]));
        Graph { passes, deps, order, first_geometry, contributes, reference, presented }
    }
}

fn external_input(r: Res, placed: &HashMap<Res, TexKey>, textures: &BTreeMap<TexKey, TextureInfo>, scan: &Scan, addr: &AddrIndex) -> Input {
    use crate::texture::Source;
    if let Some(t) = info_of(r, placed, textures) {
        return match t.source {
            Source::HostBin { .. } => Input::HostBin,
            Source::TitleMemory { .. } => Input::Memory,
            Source::None(why) => Input::None(why.to_string()),
        };
    }
    match r {
        Res::Obj(id) => match scan.objects.latest(id).map(|o| (&o.kind, o)) {
            Some((Kind::Resource(ri), o)) => match ri.address.or(o.addresses.first().copied()) {
                Some(a) if addr.is_restored(a, ri.size.min(1 << 20)) => Input::Memory,
                Some(_) => Input::None("buffer memory not restored (zero or GPU-made)".into()),
                None => Input::None("buffer without address".into()),
            },
            _ => Input::None("not a resource".into()),
        },
        Res::Mem(a) => {
            if addr.is_restored(a, 4096) {
                Input::Memory
            } else {
                Input::None("memory not restored (zero or GPU-made)".into())
            }
        }
        Res::Placed(_) => Input::None("placed texture without info".into()),
    }
}

/// Graphviz of the pass graph.
pub fn dot(g: &Graph) -> String {
    use std::fmt::Write;
    let mut s = String::from("digraph passes {\n  rankdir=LR; node [shape=box,fontname=monospace,fontsize=9];\n");
    for p in &g.passes {
        let color = match p.kind {
            PassKind::Raster => "lightsalmon",
            PassKind::Compute => "lightblue",
            PassKind::Copy => "lightgrey",
            PassKind::Clear => "khaki",
        };
        let work = p.draws + p.dispatches + p.indirects + p.copies + p.clears;
        let _ = writeln!(
            s,
            "  p{} [style=filled,fillcolor={color},label=\"#{} {} L{:x}\\n{}..{}\\nwork {}{}\"];",
            p.id,
            p.id,
            p.kind.name(),
            p.list & 0xfffff,
            p.first_call,
            p.last_call,
            work,
            if Some(p.id) == g.first_geometry { "\\nFIRST GEOMETRY" } else { "" }
        );
    }
    for (i, d) in g.deps.iter().enumerate() {
        for (w, rs) in &d.from {
            let _ = writeln!(s, "  p{w} -> p{i} [label=\"{}\"];", rs.len());
        }
    }
    s.push_str("}\n");
    s
}

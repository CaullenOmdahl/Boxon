//! `StatsBackend`: counts every call it is given and validates what the
//! calls reference: objects exist (the replayer reports the missing ones),
//! pipelines resolve (every stage has a shader, graphics state parses),
//! descriptor slots resolve through `views.bin`, root tables fall into
//! bound descriptor heaps, and every GPU address a call uses is inside a
//! resource, restored memory or at least a reserved title region.

use crate::addr::{AddrClass, AddrIndex};
use crate::backend::*;
use crate::d3d::*;
use crate::issues::Issues;
use crate::objects::{Kind, Object};
use crate::scan::Scan;
use crate::views::{Resolved, View};
use std::collections::BTreeMap;

pub struct StatsBackend<'a> {
    scan: &'a Scan,
    addr: &'a AddrIndex,
    seq: u64,
    pub counts: BTreeMap<String, u64>,
    pub issues: Issues,
    /// (use site, class) -> count.
    pub addr_use: BTreeMap<(String, &'static str), u64>,
    pub pipelines_used: BTreeMap<u64, u64>,
    pipeline: Option<u64>,
    bound_heaps: Vec<u64>,
    targets: Option<(usize, bool)>,
    vertex_slots_set: u32,
    index_set: bool,
    pub shape_counts: BTreeMap<String, u64>,
    pub resolved_views: BTreeMap<&'static str, u64>,
    pub tables_ok: u64,
    pub tables_bad: u64,
}

fn class_name(c: AddrClass) -> &'static str {
    match c {
        AddrClass::Resource(_) => "in a resource",
        AddrClass::Upload => "in an upload allocation",
        AddrClass::ResourceEstimate(_) => "in a texture resource (size estimated)",
        AddrClass::RestoredMemory => "in restored/recorded memory",
        AddrClass::RegionOnly => "reserved region only (nothing restored)",
        AddrClass::Outside => "outside every region",
    }
}

impl<'a> StatsBackend<'a> {
    pub fn new(scan: &'a Scan, addr: &'a AddrIndex) -> Self {
        StatsBackend {
            scan,
            addr,
            seq: 0,
            counts: BTreeMap::new(),
            issues: Issues::default(),
            addr_use: BTreeMap::new(),
            pipelines_used: BTreeMap::new(),
            pipeline: None,
            bound_heaps: Vec::new(),
            targets: None,
            vertex_slots_set: 0,
            index_set: false,
            shape_counts: BTreeMap::new(),
            resolved_views: BTreeMap::new(),
            tables_ok: 0,
            tables_bad: 0,
        }
    }

    fn n(&mut self, what: &str) {
        *self.counts.entry(what.to_owned()).or_default() += 1;
    }

    /// Classifies a GPU address a call uses.
    fn address(&mut self, site: &str, address: u64, len: u64) {
        if address == 0 {
            *self.addr_use.entry((site.to_owned(), "null")).or_default() += 1;
            return;
        }
        let c = self.addr.classify(address, len, self.seq);
        *self.addr_use.entry((site.to_owned(), class_name(c))).or_default() += 1;
        match c {
            AddrClass::RegionOnly | AddrClass::Outside => {
                let seq = self.seq;
                self.issues.note(&format!("address {} ({site})", class_name(c)), || format!("{address:#x}+{len:#x} at seq {seq}"));
            }
            _ => {}
        }
    }

    fn pipeline_info(&self) -> Option<(&'a Object, &'a crate::objects::PipelineInfo)> {
        let o = self.scan.objects.get(self.pipeline?, self.seq)?;
        match &o.kind {
            Kind::Pipeline(p) => Some((o, p)),
            _ => None,
        }
    }

    fn stages(p: &crate::objects::PipelineInfo) -> String {
        let mut s: Vec<&str> = p.shaders.iter().map(|(n, _)| n.as_str()).collect();
        s.sort();
        s.join("+")
    }

    fn check_draw_state(&mut self, what: &str, indexed: bool) {
        let Some((_, p)) = self.pipeline_info() else {
            self.issues.note(&format!("{what} without a resolvable pipeline"), || format!("pipeline {:?}", self.pipeline));
            return;
        };
        let is_graphics = p.shaders.iter().any(|(s, _)| s == "vertex" || s == "pixel" || s == "mesh");
        if !is_graphics {
            self.issues.note(&format!("{what} with a compute pipeline"), || Self::stages(p));
        } else if p.graphics.is_none() {
            self.issues.note(&format!("{what}: graphics pipeline without state"), || Self::stages(p));
        }
        if self.targets.is_none() {
            self.issues.note(&format!("{what} without render targets set in this list"), String::new);
        }
        if indexed && !self.index_set {
            self.issues.note("indexed draw without an index buffer set in this list", String::new);
        }
        if let Some(g) = &p.graphics {
            let need = g.inputs.iter().map(|i| i.slot + 1).max().unwrap_or(0);
            if need > 0 && self.vertex_slots_set < need {
                self.issues.note("draw: pipeline input slots exceed the vertex buffers set", || format!("need {need}, set {}", self.vertex_slots_set));
            }
        }
    }

    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(s, "backend calls:");
        for (k, v) in &self.counts {
            let _ = writeln!(s, "  {k:<28} {v}");
        }
        let _ = writeln!(s, "descriptor slots resolved by kind:");
        for (k, v) in &self.resolved_views {
            let _ = writeln!(s, "  {k:<28} {v}");
        }
        let _ = writeln!(s, "root tables in bound view heaps: {} ok, {} not", self.tables_ok, self.tables_bad);
        let (mut whole, mut total) = (0, 0);
        for &id in self.pipelines_used.keys() {
            total += 1;
            if let Some(Kind::Pipeline(p)) = self.scan.objects.latest(id).map(|o| &o.kind) {
                let gfx = p.shaders.iter().any(|(s, _)| s != "compute");
                if !p.shaders.is_empty() && (!gfx || p.graphics.is_some()) {
                    whole += 1;
                }
            }
        }
        let _ = writeln!(s, "pipelines named by set_pipeline: {total} unique, {whole} resolve (shaders hashed, graphics state parsed)");
        let _ = writeln!(s, "pipeline shapes used (by draw/dispatch):");
        for (k, v) in &self.shape_counts {
            let _ = writeln!(s, "  {k:<28} {v}");
        }
        let _ = writeln!(s, "GPU addresses by use site:");
        for ((site, class), v) in &self.addr_use {
            let _ = writeln!(s, "  {site:<22} {class:<44} {v}");
        }
        s
    }

    fn shape_of_pipeline(&mut self) {
        if let Some((_, p)) = self.pipeline_info() {
            let k = Self::stages(p);
            *self.shape_counts.entry(k).or_default() += 1;
        }
    }
}

impl Backend for StatsBackend<'_> {
    fn tick(&mut self, seq: u64) {
        self.seq = seq;
    }
    fn begin_present(&mut self, _p: &PresentInfo) {
        self.n("begin_present");
    }
    fn end_present(&mut self, _p: &PresentInfo) {
        self.n("end_present");
    }
    fn create_object(&mut self, o: &Object) {
        self.n(&format!("create_object({})", o.kind.name()));
        if let Kind::Pipeline(p) = &o.kind {
            if p.shaders.is_empty() {
                self.issues.note("pipeline without shaders", || format!("{:#x}", o.id));
            }
            for (st, i) in &p.shaders {
                let sh = &self.scan.objects.shaders[*i as usize];
                if sh.len == 0 {
                    self.issues.note("pipeline stage with an empty shader container", || format!("{:#x} {st}", o.id));
                }
            }
            let gfx = p.shaders.iter().any(|(s, _)| s != "compute");
            if gfx && p.graphics.is_none() {
                self.issues.note("graphics pipeline without a state blob", || format!("{:#x}", o.id));
            }
            if p.graphics_bad {
                self.issues.note("graphics-state blob does not parse", || format!("{:#x}", o.id));
            }
        }
    }
    fn destroy_object(&mut self, _id: Id) {
        self.n("destroy_object");
    }
    fn write_view(&mut self, v: &SlotView) {
        self.n("write_view");
        match &v.resolved {
            Resolved::View(view) => {
                let k = match view {
                    View::Constant { .. } => "constant buffer view",
                    View::Shader { .. } => "shader resource view",
                    View::Unordered { .. } => "unordered view",
                    View::Sampler(_) | View::ConsoleSampler(_) => "sampler",
                    View::Placed { unordered: false, .. } => "placed shader view",
                    View::Placed { unordered: true, .. } => "placed unordered view",
                };
                *self.resolved_views.entry(k).or_default() += 1;
                match view {
                    View::Constant { address, size } => self.address("cbv", *address, u64::from(*size)),
                    View::Placed { .. } => {
                        let a = view.placed_address().unwrap_or(0);
                        self.address("placed view", a, 1)
                    }
                    View::Shader { resource, .. } | View::Unordered { resource, .. } => {
                        let r = *resource;
                        if r == 0 {
                            self.n("null-resource view");
                        } else {
                            match self.scan.objects.get(r, self.seq).map(|o| &o.kind) {
                                Some(Kind::Resource(_)) => {}
                                Some(_) => self.issues.note("view names an object that is no resource", || format!("{r:#x}")),
                                None => self.issues.note("view of a resource released before the read (stale in the live run too)", || format!("{r:#x}")),
                            }
                        }
                    }
                    _ => {}
                }
            }
            Resolved::NotAView(0) => {
                *self.resolved_views.entry("empty slot (null descriptor)").or_default() += 1;
            }
            Resolved::NotAView(t) => {
                let t = *t;
                *self.resolved_views.entry("other content (see raw slots)").or_default() += 1;
                let _ = t;
            }
            other => {
                *self.resolved_views.entry("unresolved").or_default() += 1;
                self.issues.note(&format!("slot read does not resolve ({other:?})"), || format!("slot {:#x} words {:x?}", v.addr, v.words));
            }
        }
    }
    fn write_raw_slot(&mut self, r: &RawSlot) {
        let k = match r.class {
            RawClass::IndirectArguments { .. } => "raw slot: indirect arguments in a buffer",
            RawClass::BufferData { .. } => "raw slot: data in a buffer",
            RawClass::Memory => "raw slot: restored memory",
            RawClass::Unknown => "raw slot: unknown",
        };
        *self.resolved_views.entry(k).or_default() += 1;
        if r.class == RawClass::Unknown {
            self.issues.note("slot content of no known kind (no view record, no buffer)", || format!("slot {:#x} words {:x?}", r.addr, r.words));
        }
    }
    fn begin_list(&mut self, _list: Id, _a: Id, p: Id) {
        self.n("begin_list");
        self.pipeline = (p != 0).then_some(p);
        self.targets = None;
        self.vertex_slots_set = 0;
        self.index_set = false;
    }
    fn end_list(&mut self, _l: Id) {
        self.n("end_list");
    }
    fn submit(&mut self, _q: Id, lists: &[Id]) {
        self.n("submit");
        *self.counts.entry("submitted lists".into()).or_default() += lists.len() as u64;
    }
    fn signal(&mut self, _q: Id, _f: Id, _v: u64) {
        self.n("signal");
    }
    fn wait(&mut self, _q: Id, _f: Id, _v: u64) {
        self.n("wait");
    }
    fn fence_signal(&mut self, _f: Id, _v: u64) {
        self.n("fence_signal");
    }
    fn present(&mut self, _q: Id, r: &[Id]) {
        self.n("present");
        if r.is_empty() {
            self.issues.note("present without a resource", String::new);
        }
    }
    fn copy_page_mappings(&mut self, _q: Id, _c: u32, _p: u64, _pp: u32) {
        self.n("copy_page_mappings");
    }
    fn set_pipeline(&mut self, p: Id) {
        self.n("set_pipeline");
        self.pipeline = Some(p);
        *self.pipelines_used.entry(p).or_default() += 1;
        match self.scan.objects.get(p, self.seq).map(|o| &o.kind) {
            Some(Kind::Pipeline(_)) => {}
            Some(k) => {
                let name = k.name();
                self.issues.note("set_pipeline names a non-pipeline", || format!("{p:#x} is a {name}"))
            }
            None => {}
        }
    }
    fn set_heaps(&mut self, h: &[Id]) {
        self.n("set_heaps");
        self.bound_heaps = h.to_vec();
    }
    fn set_root_constants(&mut self, _s: Stage, _slot: u32, _o: u32, v: &[u32]) {
        self.n("set_root_constants");
        *self.counts.entry("root constant dwords".into()).or_default() += v.len() as u64;
    }
    fn set_root_table(&mut self, _s: Stage, _slot: u32, handle: u64) {
        self.n("set_root_table");
        let mut hit = false;
        for &h in &self.bound_heaps {
            if let Some(o) = self.scan.objects.get(h, self.seq)
                && let Kind::DescriptorHeap { kind, count, start: Some(st), .. } = &o.kind
            {
                let step = [32u64, 16, 128, 128].get(*kind as usize).copied().unwrap_or(32);
                if handle >= *st && handle < st + step * u64::from(*count) {
                    hit = true;
                }
            }
        }
        if hit {
            self.tables_ok += 1;
        } else {
            self.tables_bad += 1;
            self.issues.note("root table handle outside every bound heap with a known start", || format!("{handle:#x}"));
        }
    }
    fn set_root_view(&mut self, _s: Stage, _slot: u32, a: u64) {
        self.n("set_root_view");
        self.address("root view", a, 1);
    }
    fn set_vertex_buffers(&mut self, first: u32, v: &[VertexView]) {
        self.n("set_vertex_buffers");
        for x in v {
            if x.address != 0 {
                self.address("vertex buffer", x.address, u64::from(x.size));
            }
        }
        self.vertex_slots_set = self.vertex_slots_set.max(first + v.len() as u32);
    }
    fn set_index_buffer(&mut self, v: Option<IndexView>) {
        self.n("set_index_buffer");
        if let Some(v) = v {
            self.index_set = true;
            self.address("index buffer", v.address, u64::from(v.size));
        }
    }
    fn set_targets(&mut self, t: &[TargetRef], d: Option<TargetRef>) {
        self.n("set_targets");
        self.targets = Some((t.len(), d.is_some()));
        for x in t.iter().chain(d.iter()) {
            if x.resource == 0 {
                let h = x.handle;
                self.issues.note("target without a resolved resource", || format!("{h:#x}"));
            } else if self.scan.objects.get(x.resource, self.seq).is_none_or(|o| !matches!(o.kind, Kind::Resource(_))) {
                let r = x.resource;
                self.issues.note("target names a non-resource", || format!("{r:#x}"));
            }
        }
    }
    fn set_viewports(&mut self, _v: &[Viewport]) {
        self.n("set_viewports");
    }
    fn set_scissors(&mut self, _r: &[Rect]) {
        self.n("set_scissors");
    }
    fn set_topology(&mut self, _t: u32) {
        self.n("set_topology");
    }
    fn set_blend_factor(&mut self, _f: Option<[f32; 4]>) {
        self.n("set_blend_factor");
    }
    fn set_stencil_ref(&mut self, _r: u32) {
        self.n("set_stencil_ref");
    }
    fn set_shading_rate(&mut self, _r: u32, _c0: u32, _c1: u32) {
        self.n("set_shading_rate");
    }
    fn set_shading_rate_image(&mut self, _i: u64) {
        self.n("set_shading_rate_image");
    }
    fn set_quad_sample_mask(&mut self, _m: u64) {
        self.n("set_quad_sample_mask");
    }
    fn set_depth_bounds(&mut self, _a: f32, _b: f32) {
        self.n("set_depth_bounds");
    }
    fn draw(&mut self, _a: u32, _b: u32, _c: u32, _d: u32) {
        self.n("draw");
        self.check_draw_state("draw", false);
        self.shape_of_pipeline();
    }
    fn draw_indexed(&mut self, _a: u32, _b: u32, _c: u32, _d: i32, _e: u32) {
        self.n("draw_indexed");
        self.check_draw_state("draw_indexed", true);
        self.shape_of_pipeline();
    }
    fn dispatch(&mut self, _x: u32, _y: u32, _z: u32) {
        self.n("dispatch");
        self.check_compute("dispatch");
    }
    fn dispatch_mesh(&mut self, _x: u32, _y: u32, _z: u32) {
        self.n("dispatch_mesh");
        self.check_draw_state("dispatch_mesh", false);
        self.shape_of_pipeline();
    }
    fn dispatch_mesh_x(&mut self, _g: u32, _a: u64, _b: u64, _c: u64) {
        self.n("dispatch_mesh_x");
    }
    fn execute_indirect(&mut self, sig: Id, _max: u32, args: Id, _ao: u64, _count: Id, _co: u64) {
        self.n("execute_indirect");
        match self.scan.objects.get(sig, self.seq).map(|o| &o.kind) {
            Some(Kind::Signature { args: a, .. }) => {
                if a.is_empty() {
                    self.issues.note("command signature without arguments", || format!("{sig:#x}"));
                }
            }
            Some(_) => self.issues.note("execute_indirect signature is not a signature", || format!("{sig:#x}")),
            None => {}
        }
        if self.scan.objects.get(args, self.seq).is_none() {
            self.issues.note("execute_indirect args resource missing", || format!("{args:#x}"));
        }
        self.shape_of_pipeline();
    }
    fn clear_uav(&mut self, u: &UavRef, _v: [u32; 4], _f: bool, _r: &[Rect]) {
        self.n("clear_uav");
        if !matches!(u.resolved, Resolved::View(_)) {
            self.issues.note("clear of an unresolved unordered access view", || format!("{:#x}", u.handle));
        }
    }
    fn clear_rtv(&mut self, t: TargetRef, _c: [f32; 4], _r: &[Rect]) {
        self.n("clear_rtv");
        if t.resource == 0 {
            self.issues.note("clear of an unresolved target", || format!("{:#x}", t.handle));
        }
    }
    fn clear_dsv(&mut self, t: TargetRef, _f: u32, _d: f32, _s: u8, _r: &[Rect]) {
        self.n("clear_dsv");
        if t.resource == 0 {
            self.issues.note("clear of an unresolved target", || format!("{:#x}", t.handle));
        }
    }
    fn copy_buffer_region(&mut self, _d: Id, _do: u64, _s: Id, _so: u64, _l: u64) {
        self.n("copy_buffer_region");
    }
    fn copy_texture_region(&mut self, _d: Option<TexLoc>, _x: u32, _y: u32, _z: u32, _s: Option<TexLoc>, _b: Option<Box3>) {
        self.n("copy_texture_region");
    }
    fn copy_resource(&mut self, _d: Id, _s: Id) {
        self.n("copy_resource");
    }
    fn resolve(&mut self, _d: Id, _ds: u32, _s: Id, _ss: u32, _f: u32) {
        self.n("resolve");
    }
    fn barrier(&mut self, b: &[ResBarrier]) {
        self.n("barrier");
        *self.counts.entry("barrier entries".into()).or_default() += b.len() as u64;
    }
    fn barrier_groups(&mut self, g: &[BarrierGroup]) {
        self.n("barrier_groups");
        *self.counts.entry("enhanced barriers".into()).or_default() += g.iter().map(|g| g.barriers.len() as u64).sum::<u64>();
    }
    fn write_value(&mut self, a: u64, _v: u64, _bits: u8) {
        self.n("write_value");
        self.address("write value", a, 4);
    }
    fn wait_value(&mut self, a: u64, _op: u32, _v: u64, _bits: u8) {
        self.n("wait_value");
        self.address("wait value", a, 4);
    }
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _f: u32) {
        self.n("copy_memory");
        self.address("copy memory dst", dst, len);
        self.address("copy memory src", src, len);
    }
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {
        self.n("sync");
    }
    fn query_mark(&mut self, _h: Id, _a: u32, _b: u32) {
        self.n("query_mark");
    }
    fn resolve_queries(&mut self, _h: Id, _k: u32, _f: u32, _c: u32, _b: Id, _o: u64) {
        self.n("resolve_queries");
    }
    fn allocate_upload(&mut self, size: u64, _al: u64, a: u64) {
        self.n("allocate_upload");
        self.address("upload allocation", a, size);
    }
}

impl StatsBackend<'_> {
    fn check_compute(&mut self, what: &str) {
        match self.pipeline_info() {
            None => {
                let p = self.pipeline;
                self.issues.note(&format!("{what} without a resolvable pipeline"), || format!("pipeline {p:?}"))
            }
            Some((_, p)) => {
                if !p.shaders.iter().any(|(s, _)| s == "compute") {
                    self.issues.note(&format!("{what} with a graphics pipeline"), || Self::stages(p));
                }
            }
        }
        self.shape_of_pipeline();
    }
}

//! A dry run of the replayer that gathers which title memory the selected
//! lists use (root views, buffer/constant views, vertex/index/indirect
//! buffers, copies), so it can be committed and restored before the real run.
use frame::addr::{AddrClass, AddrIndex};
use frame::backend::*;
use frame::d3d::*;
use frame::objects::Kind;
use frame::scan::Scan;
use frame::views::{Resolved, View};

pub struct Collector<'a> {
    pub scan: &'a Scan,
    pub addr: &'a AddrIndex,
    seq: u64,
    pub ranges: Vec<(u64, u64)>,
    pub first_submit_seq: Option<u64>,
    pub unsized_addresses: u64,
    pub pipelines: Vec<frame::objects::PipelineInfo>,
}

impl<'a> Collector<'a> {
    pub fn new(scan: &'a Scan, addr: &'a AddrIndex) -> Self {
        Collector { scan, addr, seq: 0, ranges: vec![], first_submit_seq: None, unsized_addresses: 0, pipelines: vec![] }
    }

    fn resource(&mut self, id: u64) {
        if let Some(o) = self.scan.objects.get(id, self.seq).or_else(|| self.scan.objects.latest(id)) {
            if let Kind::Resource(r) = &o.kind {
                let a = r.address.or_else(|| r.heap.and_then(|(h, off)| self.scan.objects.latest(h).and_then(|ho| ho.addresses.first().map(|b| b + off))));
                if let (Some(a), true) = (a.filter(|a| *a >= 1 << 20), r.desc.is_none_or(|d| d.is_buffer())) {
                    self.ranges.push((a, r.size));
                }
            }
        }
    }

    /// A root view or vertex address of unknown size: the covering resource, else a window.
    fn address(&mut self, a: u64, len: u64) {
        if a < (1 << 20) {
            return;
        }
        match self.addr.classify(a, 1, self.seq) {
            AddrClass::Resource(id) | AddrClass::ResourceEstimate(id) => {
                self.resource(id);
                self.ranges.push((a, len.max(1)));
            }
            _ => {
                self.unsized_addresses += 1;
                self.ranges.push((a, len.max(std::env::var("VKB_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))));
            }
        }
    }
}

impl Backend for Collector<'_> {
    fn create_object(&mut self, obj: &frame::objects::Object) {
        if let Kind::Pipeline(p) = &obj.kind {
            self.pipelines.push(p.clone());
        }
    }
    fn tick(&mut self, seq: u64) {
        self.seq = seq;
    }
    fn submit(&mut self, _q: Id, lists: &[Id]) {
        if !lists.is_empty() && self.first_submit_seq.is_none() {
            self.first_submit_seq = Some(self.seq);
        }
    }
    fn slot_read(&mut self, v: &SlotView) {
        self.write_view(v);
    }
    fn write_view(&mut self, v: &SlotView) {
        let Resolved::View(view) = &v.resolved else { return };
        match view {
            View::Constant { address, size } => self.address(*address, u64::from(*size)),
            View::Shader { resource, .. } | View::Unordered { resource, .. } => self.resource(*resource),
            View::Placed { resource, desc, .. } if resource[0] == 1 => {
                let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if base >= 1 << 20 {
                    self.ranges.push((base, u64::from(resource[4]) | u64::from(resource[5]) << 32));
                }
            }
            _ => {}
        }
        if let View::Unordered { counter, .. } = view {
            if *counter != 0 {
                self.resource(*counter);
            }
        }
    }
    fn set_root_view(&mut self, _s: Stage, _slot: u32, a: u64) {
        self.address(a, 0);
    }
    fn set_vertex_buffers(&mut self, _f: u32, v: &[VertexView]) {
        for x in v {
            self.address(x.address, u64::from(x.size));
        }
    }
    fn set_index_buffer(&mut self, v: Option<IndexView>) {
        if let Some(x) = v {
            self.address(x.address, u64::from(x.size));
        }
    }
    fn execute_indirect(&mut self, _sig: Id, _max: u32, args: Id, _o: u64, count: Id, _c: u64) {
        self.resource(args);
        if count != 0 {
            self.resource(count);
        }
    }
    fn copy_buffer_region(&mut self, dst: Id, _d: u64, src: Id, _s: u64, _l: u64) {
        self.resource(dst);
        self.resource(src);
    }
    fn resolve_queries(&mut self, _h: Id, _k: u32, _f: u32, _c: u32, buffer: Id, _o: u64) {
        self.resource(buffer);
    }
    fn write_value(&mut self, a: u64, _v: u64, _b: u8) {
        self.address(a, 8);
    }
    fn wait_value(&mut self, a: u64, _o: u32, _v: u64, _b: u8) {
        self.address(a, 8);
    }
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _f: u32) {
        self.address(dst, len);
        self.address(src, len);
    }
}

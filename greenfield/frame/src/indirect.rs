//! ExecuteIndirect: command signatures, a log of the indirect calls of a
//! replayed present, and the argument records they read.
//!
//! Every signature in rec5-v2 has exactly one argument (see
//! `frame/INDIRECT.md`): a plain draw, indexed draw, dispatch, mesh dispatch
//! or the console's single dispatch (type 105). There are no root constant,
//! root view or vertex-buffer arguments; per-draw state comes from ordinary
//! state calls between the `ExecuteIndirect` calls.

use crate::backend::*;
use crate::d3d::*;
use crate::objects::Kind;
use crate::scan::Scan;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndirectKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    /// Console type 105: one dispatch record (same 12-byte layout).
    DispatchSingle,
    /// Another argument type (D3D12_INDIRECT_ARGUMENT_TYPE number).
    Other(u32),
}

impl IndirectKind {
    pub fn from_type(t: u32) -> IndirectKind {
        match t {
            0 => IndirectKind::Draw,
            1 => IndirectKind::DrawIndexed,
            2 => IndirectKind::Dispatch,
            10 => IndirectKind::DispatchMesh,
            105 => IndirectKind::DispatchSingle,
            o => IndirectKind::Other(o),
        }
    }
    /// Bytes of one record, as the signatures' strides have them.
    pub fn record_bytes(self) -> u32 {
        match self {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        }
    }
    pub fn is_dispatch(self) -> bool {
        matches!(self, IndirectKind::Dispatch | IndirectKind::DispatchSingle)
    }
}

/// A command signature of the capture.
#[derive(Clone, Debug)]
pub struct SignatureInfo {
    pub id: u64,
    pub stride: u32,
    /// Argument types in order (all signatures here have one).
    pub types: Vec<u32>,
    pub kinds: Vec<IndirectKind>,
    pub root: u64,
}

/// Every signature in the object table.
pub fn signatures(scan: &Scan) -> Vec<SignatureInfo> {
    let mut v: Vec<SignatureInfo> = scan
        .objects
        .iter()
        .filter_map(|o| match &o.kind {
            Kind::Signature { stride, args, root } => Some(SignatureInfo {
                id: o.id,
                stride: *stride,
                types: args.clone(),
                kinds: args.iter().map(|&t| IndirectKind::from_type(t)).collect(),
                root: *root,
            }),
            _ => None,
        })
        .collect();
    v.sort_by_key(|s| s.id);
    v
}

/// One replayed `ExecuteIndirect`.
#[derive(Clone, Debug)]
pub struct IndirectCall {
    pub seq: u64,
    pub signature: u64,
    pub kind: IndirectKind,
    pub stride: u32,
    pub max: u32,
    pub args: u64,
    pub args_offset: u64,
    /// Title address of the first record (resource address + offset).
    pub args_address: Option<u64>,
    pub count: u64,
    pub count_offset: u64,
    pub count_address: Option<u64>,
    pub pipeline: u64,
    pub raster: bool,
    /// State calls since the previous indirect call of the list.
    pub changes: StateChanges,
    pub list: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateChanges {
    pub pipeline: u32,
    pub constants: u32,
    pub tables: u32,
    pub views: u32,
    pub vertex_index: u32,
    pub targets: u32,
}

/// A backend that logs the indirect calls with their state changes.
pub struct IndirectLog<'a> {
    scan: &'a Scan,
    seq: u64,
    pub calls: Vec<IndirectCall>,
    pipeline: u64,
    list: u64,
    changes: StateChanges,
}

impl<'a> IndirectLog<'a> {
    pub fn new(scan: &'a Scan) -> Self {
        IndirectLog { scan, seq: 0, calls: Vec::new(), pipeline: 0, list: 0, changes: StateChanges::default() }
    }
    fn address(&self, id: u64, off: u64) -> Option<u64> {
        let o = self.scan.objects.get(id, self.seq)?;
        match &o.kind {
            Kind::Resource(r) => Some(r.address.or(o.addresses.first().copied())? + off),
            _ => None,
        }
    }
}

impl Backend for IndirectLog<'_> {
    fn tick(&mut self, seq: u64) {
        self.seq = seq;
    }
    fn begin_list(&mut self, list: Id, _a: Id, p: Id) {
        self.list = list;
        self.pipeline = p;
        self.changes = StateChanges::default();
    }
    fn set_pipeline(&mut self, p: Id) {
        self.pipeline = p;
        self.changes.pipeline += 1;
    }
    fn set_root_constants(&mut self, _s: Stage, _slot: u32, _o: u32, _v: &[u32]) {
        self.changes.constants += 1;
    }
    fn set_root_table(&mut self, _s: Stage, _slot: u32, _h: u64) {
        self.changes.tables += 1;
    }
    fn set_root_view(&mut self, _s: Stage, _slot: u32, _a: u64) {
        self.changes.views += 1;
    }
    fn set_vertex_buffers(&mut self, _f: u32, _v: &[VertexView]) {
        self.changes.vertex_index += 1;
    }
    fn set_index_buffer(&mut self, _v: Option<IndexView>) {
        self.changes.vertex_index += 1;
    }
    fn set_targets(&mut self, _t: &[TargetRef], _d: Option<TargetRef>) {
        self.changes.targets += 1;
    }
    fn execute_indirect(&mut self, sig: Id, max: u32, args: Id, args_offset: u64, count: Id, count_offset: u64) {
        let (stride, kind) = match self.scan.objects.get(sig, self.seq).map(|o| &o.kind) {
            Some(Kind::Signature { stride, args, .. }) => (*stride, args.first().map_or(IndirectKind::Other(u32::MAX), |&t| IndirectKind::from_type(t))),
            _ => (0, IndirectKind::Other(u32::MAX)),
        };
        let raster = match self.scan.objects.get(self.pipeline, self.seq).map(|o| &o.kind) {
            Some(Kind::Pipeline(p)) => p.shaders.iter().any(|(s, _)| s != "compute"),
            _ => !kind.is_dispatch(),
        };
        let c = IndirectCall {
            seq: self.seq,
            signature: sig,
            kind,
            stride,
            max,
            args,
            args_offset,
            args_address: self.address(args, args_offset),
            count,
            count_offset,
            count_address: if count != 0 { self.address(count, count_offset) } else { None },
            pipeline: self.pipeline,
            raster,
            changes: std::mem::take(&mut self.changes),
            list: self.list,
        };
        self.calls.push(c);
    }
}

/// A decoded argument record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Record {
    Draw { vertices: u32, instances: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexed { indices: u32, instances: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Groups { x: u32, y: u32, z: u32 },
}

impl Record {
    pub fn parse(kind: IndirectKind, b: &[u8]) -> Option<Record> {
        use crate::rd::{i32_at, u32_at};
        Some(match kind {
            IndirectKind::Draw if b.len() >= 16 => Record::Draw { vertices: u32_at(b, 0), instances: u32_at(b, 4), start_vertex: u32_at(b, 8), start_instance: u32_at(b, 12) },
            IndirectKind::DrawIndexed if b.len() >= 20 => Record::DrawIndexed { indices: u32_at(b, 0), instances: u32_at(b, 4), start_index: u32_at(b, 8), base_vertex: i32_at(b, 12), start_instance: u32_at(b, 16) },
            IndirectKind::Dispatch | IndirectKind::DispatchSingle | IndirectKind::DispatchMesh if b.len() >= 12 => Record::Groups { x: u32_at(b, 0), y: u32_at(b, 4), z: u32_at(b, 8) },
            _ => return None,
        })
    }
}

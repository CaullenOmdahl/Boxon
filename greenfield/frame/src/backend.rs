//! The `Backend` the replayer drives (adjusted from `frame-route.md` §5 to
//! what the capture's calls really carry).
//!
//! Differences to the route note, all from the data:
//! - There is no `create_shader`/`create_pipeline` split: the capture's
//!   pipelines are CREATE events (shader containers + a graphics-state
//!   blob); the replayer hands the backend an [`Object`] (with its
//!   [`PipelineInfo`](crate::objects::PipelineInfo)) the first time it is
//!   used, and the container bytes stay in `events.bin` (re-read by offset
//!   later; here they are not kept in RAM).
//! - Descriptors are not copied by calls the backend must mirror: the
//!   replayer resolves each descriptor slot the GPU layer read (the 12-byte
//!   MEMORY events before a call) through `views.bin` and tells the backend
//!   [`Backend::write_view`] when a slot's content changes. Root tables are
//!   then plain slot addresses (`set_root_table`).
//! - `ExecuteIndirect` names resource objects, not addresses.
//! - Render targets resolve through the 40-byte target records in descriptor
//!   memory (restored sparsely from `memory.bin`).
//! - There is no root-signature call: shader user data arrives as root
//!   constants/tables/views by slot number.

use crate::d3d::*;
use crate::objects::Object;
use crate::views::Resolved;

pub type Id = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Graphics,
    Compute,
}

/// A render target or depth view, resolved through its descriptor record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetRef {
    /// The descriptor slot address named by the title.
    pub handle: u64,
    /// The texture (0 when the record could not be resolved).
    pub resource: Id,
    /// The view description words (`described` records only).
    pub desc: Option<[u32; 6]>,
    pub depth: bool,
}

/// An unordered access view named by a clear, resolved through the descriptor slot's words as the
/// title held them at the call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UavRef {
    /// The descriptor handle named by the title (a slot address; 0: none).
    pub handle: u64,
    /// The slot's three words at the call (`[0; 3]` when `handle` is 0).
    pub words: [u32; 3],
    /// The resource object the title passed (0 for views of placed memory).
    pub resource: Id,
    /// What `words` name in the view table (`NotAView` for a null handle).
    pub resolved: Resolved,
}

/// A descriptor slot's content as the GPU layer read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotView {
    pub addr: u64,
    pub words: [u32; 3],
    pub resolved: Resolved,
}

/// What a 12-byte slot read that is not a host view record turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawClass {
    /// Read by an `ExecuteIndirect`, inside a buffer resource: indirect
    /// argument data (draw/dispatch arguments, root constants).
    IndirectArguments { buffer: Id },
    /// Inside a buffer resource, not read for an indirect call.
    BufferData { buffer: Id },
    /// In restored/recorded memory that no resource covers.
    Memory,
    /// Nothing known covers the address.
    Unknown,
}

/// A slot read whose words are no host view record. In rec5-v2 none of these
/// is a GFX10 descriptor: the view heap's memory range is also covered by a
/// 182 MB buffer, and the title keeps indirect arguments there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSlot {
    pub addr: u64,
    /// The three words read.
    pub words: [u32; 3],
    /// The whole 32-byte slot after the read (sparse restore of the view
    /// heap from `memory.bin` + MEMORY/SAME events), when available.
    pub full: Option<[u8; 32]>,
    pub class: RawClass,
}

/// Where a present starts.
#[derive(Clone, Copy, Debug)]
pub struct PresentInfo {
    /// 0-based index of the present inside the window.
    pub index: u32,
    /// The title's frame number.
    pub frame: u64,
    pub calls: usize,
}

pub trait Backend {
    /// Event sequence number of what comes next (a clock for validation).
    fn tick(&mut self, _seq: u64) {}

    // --- frame and objects -------------------------------------------------
    fn begin_present(&mut self, _p: &PresentInfo) {}
    fn end_present(&mut self, _p: &PresentInfo) {}
    /// An object is used for the first time (pipelines lazily, the others as
    /// they are referenced).
    fn create_object(&mut self, _obj: &Object) {}
    /// An object's last reference went (its GONE event).
    fn destroy_object(&mut self, _id: Id) {}
    /// `ID3D12Object::SetName`: optional debug label for `id` (`None` clears). Debug-only; must
    /// never affect rendering semantics (#484).
    fn set_name(&mut self, _id: Id, _name: Option<&str>) {}
    /// A descriptor slot now holds this view (a slot read resolved through
    /// `views.bin`, or a descriptor-creating call of the window).
    fn write_view(&mut self, _v: &SlotView) {}
    /// Added: every descriptor slot a draw/dispatch/indirect call read, also
    /// those unchanged since the last `write_view` (called right before the
    /// call's own method).
    fn slot_read(&mut self, _v: &SlotView) {}
    /// Added: classification of slot reads that are no host view record
    /// (`write_view` still sees them as `Resolved::NotAView`).
    fn write_raw_slot(&mut self, _r: &RawSlot) {}

    // --- lists and queues -------------------------------------------------
    fn begin_list(&mut self, _list: Id, _allocator: Id, _pipeline: Id) {}
    fn end_list(&mut self, _list: Id) {}
    fn submit(&mut self, _queue: Id, _lists: &[Id]) {}
    fn signal(&mut self, _queue: Id, _fence: Id, _value: u64) {}
    fn wait(&mut self, _queue: Id, _fence: Id, _value: u64) {}
    /// CPU-side fence signal (entry `FenceSignal`).
    fn fence_signal(&mut self, _fence: Id, _value: u64) {}
    fn present(&mut self, _queue: Id, _resources: &[Id]) {}
    fn copy_page_mappings(&mut self, _queue: Id, _count: u32, _pool: u64, _pool_pages: u32) {}

    // --- state ------------------------------------------------------------
    fn set_pipeline(&mut self, _pipeline: Id) {}
    fn set_heaps(&mut self, _heaps: &[Id]) {}
    fn set_root_constants(&mut self, _stage: Stage, _slot: u32, _offset: u32, _values: &[u32]) {}
    fn set_root_table(&mut self, _stage: Stage, _slot: u32, _handle: u64) {}
    fn set_root_view(&mut self, _stage: Stage, _slot: u32, _address: u64) {}
    fn set_vertex_buffers(&mut self, _first: u32, _views: &[VertexView]) {}
    fn set_index_buffer(&mut self, _view: Option<IndexView>) {}
    fn set_targets(&mut self, _targets: &[TargetRef], _depth: Option<TargetRef>) {}
    fn set_viewports(&mut self, _v: &[Viewport]) {}
    fn set_scissors(&mut self, _r: &[Rect]) {}
    fn set_topology(&mut self, _t: u32) {}
    fn set_blend_factor(&mut self, _f: Option<[f32; 4]>) {}
    fn set_stencil_ref(&mut self, _r: u32) {}
    fn set_depth_bounds(&mut self, _min: f32, _max: f32) {}

    // --- work -------------------------------------------------------------
    fn draw(&mut self, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) {}
    fn draw_indexed(&mut self, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) {}
    fn dispatch(&mut self, _x: u32, _y: u32, _z: u32) {}
    fn dispatch_mesh(&mut self, _x: u32, _y: u32, _z: u32) {}
    /// Console mesh dispatch (`DispatchMeshX`): arguments not decoded further.
    fn dispatch_mesh_x(&mut self, _groups: u32, _a: u64, _b: u64, _c: u64) {}
    /// `RSSetShadingRate`: the D3D12 rate and its two combiner enums.
    fn set_shading_rate(&mut self, _rate: u32, _comb0: u32, _comb1: u32) {}
    /// `RSSetShadingRateImage`: the shading-rate image object (0: none).
    fn set_shading_rate_image(&mut self, _resource: u64) {}
    /// `OMSetSampleMaskX`: the 2x2 quad sample mask, four 16-bit pixel lanes (#215); all ones is
    /// every sample of every pixel. State of the list: a `Reset` returns to all ones.
    fn set_quad_sample_mask(&mut self, _mask: u64) {}
    fn execute_indirect(&mut self, _sig: Id, _max: u32, _args: Id, _args_offset: u64, _count: Id, _count_offset: u64) {}
    fn clear_rtv(&mut self, _target: TargetRef, _color: [f32; 4], _rects: &[Rect]) {}
    fn clear_dsv(&mut self, _target: TargetRef, _flags: u32, _depth: f32, _stencil: u8, _rects: &[Rect]) {}
    /// `ClearUnorderedAccessView{Uint,Float}`: `values` are the four words the title passed
    /// (`float`: `f32` bits).
    fn clear_uav(&mut self, _uav: &UavRef, _values: [u32; 4], _float: bool, _rects: &[Rect]) {}
    fn copy_buffer_region(&mut self, _dst: Id, _dst_offset: u64, _src: Id, _src_offset: u64, _len: u64) {}
    fn copy_texture_region(&mut self, _dst: Option<TexLoc>, _x: u32, _y: u32, _z: u32, _src: Option<TexLoc>, _b: Option<Box3>) {}
    fn copy_resource(&mut self, _dst: Id, _src: Id) {}
    fn resolve(&mut self, _dst: Id, _dst_sub: u32, _src: Id, _src_sub: u32, _format: u32) {}
    fn barrier(&mut self, _b: &[ResBarrier]) {}
    fn barrier_groups(&mut self, _g: &[BarrierGroup]) {}
    /// `Write32`/`Write64`: the value goes to a GPU address when the GPU gets there.
    fn write_value(&mut self, _address: u64, _value: u64, _bits: u8) {}
    fn wait_value(&mut self, _address: u64, _op: u32, _value: u64, _bits: u8) {}
    fn copy_memory(&mut self, _dst: u64, _src: u64, _len: u64, _flags: u32) {}
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {}
    fn query_mark(&mut self, _heap: Id, _a: u32, _b: u32) {}
    fn resolve_queries(&mut self, _heap: Id, _kind: u32, _first: u32, _count: u32, _buffer: Id, _offset: u64) {}
    fn allocate_upload(&mut self, _size: u64, _alignment: u64, _address: u64) {}
}

/// Where title memory lives for a backend (route note §5), as far as a
/// CPU-only replay can answer.
pub trait GpuMemory {
    /// Classifies `[va, va+len)`.
    fn classify(&self, va: u64, len: u64, seq: u64) -> crate::addr::AddrClass;
    /// Bytes at `va` when held (sparse restore); false otherwise.
    fn read(&self, va: u64, out: &mut [u8]) -> bool;
}

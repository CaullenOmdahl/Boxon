//! Typed decoders for every CALL and CREATE entry.
//!
//! Argument layouts are ported from the user's own capture branch
//! (`<capture checkout>`, `capture/step1-probes`,
//! `crates/boxon-gpu-vk/src/record.rs`, `call()` and `create()`): the order
//! the replayer reads them in is the order the recorder wrote them. Object
//! pointers are the recorded object ids (`u64`, 0 = null); pointers to
//! structures are decoded to console-shaped Rust values where the layout is
//! a D3D12 one (`crate::d3d`), and kept as borrowed bytes otherwise.

use crate::d3d::*;
use crate::rd::*;
use boxrec::event::Entry;

pub type Obj = u64;

/// Why an entry did not decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    UnknownEntry(u16),
    /// A call entry number in the create range, or the other way round.
    WrongKind(Entry),
    /// The arguments ended before the layout did.
    Truncated(Entry),
}

/// A decoded list, queue or device call.
#[derive(Clone, Debug, PartialEq)]
pub enum Call<'a> {
    ListClose,
    ListReset { allocator: Obj, pipeline: Obj },
    Draw { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    /// The extended (console) variants are recorded next to the plain
    /// method's own record, which carries everything a replay runs; their
    /// extra words are kept raw (DispatchX: 4 words, ListResetX: 20 bytes,
    /// CopyResourceX: 20, CopyTextureRegionX: 124).
    DispatchX(&'a [u8]),
    DispatchMesh { x: u32, y: u32, z: u32 },
    /// Console mesh dispatch with address arguments (meaning not decoded).
    DispatchMeshX { groups: u32, a: u64, b: u64, c: u64 },
    CopyBufferRegion { dst: Obj, dst_offset: u64, src: Obj, src_offset: u64, len: u64 },
    CopyTextureRegion { dst: Option<TexLoc>, x: u32, y: u32, z: u32, src: Option<TexLoc>, src_box: Option<Box3> },
    CopyTextureRegionX(&'a [u8]),
    CopyResource { dst: Obj, src: Obj },
    CopyResourceX(&'a [u8]),
    Resolve { dst: Obj, dst_sub: u32, src: Obj, src_sub: u32, format: u32 },
    Topology(u32),
    Viewports(Vec<Viewport>),
    Scissors(Vec<Rect>),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    /// `OMSetSampleMaskX`: the 64-bit 2x2 quad sample mask (four 16-bit pixel lanes, #215).
    /// `RSSetShadingRate(rate, combiner 0, combiner 1)` (#214).
    SetShadingRate(u32, u32, u32),
    /// `RSSetShadingRateImage(resource)` (#214; 0: none).
    SetShadingRateImage(u64),
    SetQuadSampleMask(u64),
    SetPipeline(Obj),
    Barrier(Vec<ResBarrier>),
    Heaps(Vec<Obj>),
    ComputeTable { slot: u32, handle: u64 },
    GraphicsTable { slot: u32, handle: u64 },
    ComputeConstant { slot: u32, value: u32, offset: u32 },
    GraphicsConstant { slot: u32, value: u32, offset: u32 },
    ComputeConstants { slot: u32, count: u32, values: &'a [u8], offset: u32 },
    GraphicsConstants { slot: u32, count: u32, values: &'a [u8], offset: u32 },
    ComputeView { slot: u32, address: u64 },
    GraphicsView { slot: u32, address: u64 },
    IndexBuffer(Option<IndexView>),
    VertexBuffers { start: u32, count: u32, views: Vec<VertexView> },
    /// Render target handles (descriptor slot addresses); `single` is the
    /// `RTsSingleHandleToDescriptorRange` flag; `depth` the depth handle.
    Targets { count: u32, handles: Vec<u64>, single: bool, depth: Option<u64> },
    ClearDsv { handle: u64, flags: u32, depth: f32, stencil: u8, rects: Vec<Rect> },
    ClearRtv { handle: u64, color: [f32; 4], rects: Vec<Rect> },
    /// `ClearUnorderedAccessView{Uint,Float}`: the descriptor handle named, the slot's three words
    /// at the call (`None`: the handle was null), the resource object (0 for a placed view) and
    /// the four values (`float`: their bits are `f32`s).
    ClearUav { float: bool, handle: u64, words: Option<[u32; 3]>, resource: Obj, values: [u32; 4], rects: Vec<Rect> },
    /// `args` and `count` are resource objects, not addresses.
    ExecuteIndirect { signature: Obj, max: u32, args: Obj, offset: u64, count: Obj, count_offset: u64 },
    CopyMemory { dst: u64, src: u64, len: u64, flags: u32 },
    DepthBounds { min: f32, max: f32 },
    Write32 { address: u64, value: u32, a: u32, b: u32 },
    Write64 { address: u64, value: u64, a: u32, b: u32 },
    WaitValue { address: u64, op: u32, value: u64 },
    WaitValue64 { address: u64, op: u32, value: u64 },
    QueryMark { heap: Obj, a: u32, b: u32 },
    ResolveQueries { heap: Obj, kind: u32, first: u32, count: u32, buffer: Obj, offset: u64 },
    Sync { a: u32, b: u32, c: u64, d: u64 },
    /// Older recordings: the count only.
    BarrierGroups { count: u32 },
    BarrierGroupsFull { groups: Vec<BarrierGroup> },
    AllocateUpload { size: u64, alignment: u64, address: u64 },
    ListResetX(&'a [u8]),
    Execute { lists: Vec<Obj> },
    Signal { fence: Obj, value: u64 },
    Wait { fence: Obj, value: u64 },
    /// `PresentX(planes, plane parameters, present parameters)`: the plane count, the planes' first
    /// structure bytes as recorded, plane 0's resources, and (#216; recordings since then) every
    /// plane's parameters decoded from the bridge's blob (`crate::present`; empty for older ones).
    Present { planes: u32, params: Option<&'a [u8]>, resources: Vec<Obj>, plane_params: Option<crate::present::PresentPlanes> },
    CopyPageMappings,
    CopyPageMappingsRanges { count: u32, batches: Option<&'a [u8]>, ranges: Vec<Option<&'a [u8]>>, pool: u64, pool_pages: u32, flags: u32 },
    CreateCbv { desc: Option<&'a [u8]>, handle: u64 },
    CreateSrv { resource: Obj, desc: Option<&'a [u8]>, handle: u64 },
    CreateUav { resource: Obj, counter: Obj, desc: Option<&'a [u8]>, handle: u64 },
    CreateRtv { resource: Obj, desc: Option<&'a [u8]>, handle: u64 },
    CreateDsv { resource: Obj, desc: Option<&'a [u8]>, handle: u64 },
    CreateSampler { desc: Option<&'a [u8]>, handle: u64 },
    CreateSamplerX { desc: Option<&'a [u8]>, handle: u64 },
    /// Views of placed memory: the resource words (14) and the view words (16).
    CreatePlacedSrv { resource: Option<&'a [u8]>, desc: Option<&'a [u8]>, handle: u64 },
    CreatePlacedUav { resource: Option<&'a [u8]>, desc: Option<&'a [u8]>, handle: u64 },
    CopyDescriptorsSimple { count: u32, dst: u64, src: u64, kind: u32 },
    CopyDescriptors {
        dst_count: u32,
        dst_starts: Vec<u64>,
        dst_sizes: Vec<u32>,
        src_count: u32,
        src_starts: Vec<u64>,
        src_sizes: Vec<u32>,
        kind: u32,
    },
    FenceSignal { value: u64 },
    UnregisterPagePool { handle: u64 },
    /// Live only: the view table's changes as boxon-gpu-vk makes them, under its lock
    /// (`descriptor.rs` `Views`). A new or reused entry: its number, generation and view
    /// (`views.bin` encoding of one view, [`crate::views`]).
    ViewEntry { i: u32, generation: u32, view: Option<&'a [u8]> },
    /// A new placed-view shape and its number (unordered u8, then 28 words).
    ViewShape { number: u32, shape: Option<&'a [u8]> },
    /// An entry freed with its resource: its new generation.
    ViewForget { i: u32, generation: u32 },
    /// Live: boxon-gpu-vk's builder decision for a pipeline (`pipeline::of_builder`).
    /// boxon-gpu-vk's decisions at a pipeline's creation (`pipeline.rs` `hand_out`): a stage of the
    /// structure builder; its programs can store by address; the root parameters they read as root
    /// UAVs (a bit per slot). Records from before the last two read as (builder, builder, 0).
    PipelineBuilder { pipeline: u64, builder: bool },
    /// Live (`bvh_hook`): guest ray-tracing acceleration structure build/rehydrate call.
    RtasBuild {
        cmd_list: u64,
        kind: u8,
        dst_va: u64,
        src_va: u64,
        scratch_va: u64,
        as_type: u32,
        flags: u32,
        num_descs: u32,
        descs_layout: u32,
        instances_va: u64,
        geoms: Vec<u8>,
    },
    /// Live (`bvh_hook`): guest ray-tracing acceleration structure copy call.
    RtasCopy { cmd_list: u64, dst_va: u64, src_va: u64, mode: u32 },
    /// `ID3D12Object::SetName(name)`: raw UTF-16LE bytes (NUL excluded); `None` or empty clears (#484).
    SetName { utf16: Option<&'a [u8]> },
}

/// Decodes an optional little-endian UTF-16 byte slice from [`Call::SetName`] into a lossy Rust
/// string, returning `None` for `None` or empty input. Safely ignores any trailing odd byte.
pub fn decode_utf16le(bytes: Option<&[u8]>) -> Option<String> {
    let b = bytes.filter(|s| s.len() >= 2)?;
    let units: Vec<u16> = b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    if units.is_empty() {
        return None;
    }
    Some(String::from_utf16_lossy(&units))
}

/// A decoded object creation's arguments.
#[derive(Clone, Debug, PartialEq)]
pub enum Create<'a> {
    Queue { desc: Option<&'a [u8]>, extended: bool },
    Allocator { kind: u32 },
    List { nodes: u32, kind: u32, allocator: Obj, pipeline: Obj },
    ListX { desc: Option<&'a [u8]>, allocator: Obj, pipeline: Obj },
    Fence { initial: u64, flags: u32 },
    QueryHeap { desc: Option<&'a [u8]> },
    Signature { desc: Option<&'a [u8]>, args: Option<&'a [u8]>, root: Obj },
    Root { nodes: u32, blob: Option<&'a [u8]> },
    DescriptorHeap { desc: Option<&'a [u8]> },
    Heap { desc: Option<&'a [u8]> },
    Committed { heap: Option<&'a [u8]>, flags: u32, desc: Option<ResourceDesc>, state: u32, clear: Option<&'a [u8]> },
    Committed3 {
        heap: Option<&'a [u8]>,
        flags: u32,
        desc: Option<ResourceDesc>,
        layout: u32,
        clear: Option<&'a [u8]>,
        protected: Obj,
        castable: u32,
    },
    Placed { heap: Obj, offset: u64, desc: Option<ResourceDesc>, state: u32, clear: Option<&'a [u8]> },
    AtAddress { address: u64, desc: Option<ResourceDesc>, layout: u32, clear: Option<&'a [u8]> },
    RegisterPagePool { address: u64, pages: u32 },
    Pipeline { shaders: Vec<(&'a str, &'a [u8])>, graphics: Option<&'a [u8]> },
}

/// A decoded CREATE event.
#[derive(Clone, Debug, PartialEq)]
pub struct CreateRec<'a> {
    pub entry: Entry,
    /// The device the creation was called on.
    pub this: Obj,
    /// The object it made (0 when none).
    pub made: Obj,
    /// Addresses handed out meanwhile (title allocator / arena).
    pub addresses: Vec<u64>,
    pub create: Create<'a>,
    /// Bytes of arguments left after decoding (0 when the layout is whole).
    pub leftover: usize,
}

/// A decoded CALL event.
#[derive(Clone, Debug, PartialEq)]
pub struct CallRec<'a> {
    pub entry: Entry,
    pub this: Obj,
    pub call: Call<'a>,
    pub leftover: usize,
}

fn u64s(b: Option<&[u8]>) -> Vec<u64> {
    b.map(|b| b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect()).unwrap_or_default()
}

fn u32s(b: Option<&[u8]>) -> Vec<u32> {
    b.map(|b| b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()).unwrap_or_default()
}

fn rects(b: Option<&[u8]>) -> Vec<Rect> {
    b.map(Rect::parse).unwrap_or_default()
}

/// Decodes a CALL event's `entry`, `this` and `args`.
pub fn decode_call<'a>(entry: u16, this: u64, args: &'a [u8]) -> Result<CallRec<'a>, DecodeError> {
    use Entry::*;
    let e = Entry::from_u16(entry).ok_or(DecodeError::UnknownEntry(entry))?;
    let mut a = Rd::new(args);
    let call = match e {
        ListClose => Call::ListClose,
        ListReset => Call::ListReset { allocator: a.u64(), pipeline: a.u64() },
        ListResetX => Call::ListResetX(a.raw()),
        CopyResourceX => Call::CopyResourceX(a.raw()),
        CopyTextureRegionX => Call::CopyTextureRegionX(a.raw()),
        DispatchX => Call::DispatchX(a.raw()),
        Draw => Call::Draw { vertex_count: a.u32(), instance_count: a.u32(), start_vertex: a.u32(), start_instance: a.u32() },
        DrawIndexed => Call::DrawIndexed {
            index_count: a.u32(),
            instance_count: a.u32(),
            start_index: a.u32(),
            base_vertex: a.i32(),
            start_instance: a.u32(),
        },
        Dispatch => Call::Dispatch { x: a.u32(), y: a.u32(), z: a.u32() },
        DispatchMesh => Call::DispatchMesh { x: a.u32(), y: a.u32(), z: a.u32() },
        DispatchMeshX => Call::DispatchMeshX { groups: a.u32(), a: a.u64(), b: a.u64(), c: a.u64() },
        CopyBufferRegion => Call::CopyBufferRegion {
            dst: a.u64(),
            dst_offset: a.u64(),
            src: a.u64(),
            src_offset: a.u64(),
            len: a.u64(),
        },
        CopyTextureRegion => {
            let dst = a.bytes().and_then(TexLoc::parse);
            let (x, y, z) = (a.u32(), a.u32(), a.u32());
            let src = a.bytes().and_then(TexLoc::parse);
            let src_box = a.bytes().and_then(Box3::parse);
            Call::CopyTextureRegion { dst, x, y, z, src, src_box }
        }
        CopyResource => Call::CopyResource { dst: a.u64(), src: a.u64() },
        Resolve => Call::Resolve { dst: a.u64(), dst_sub: a.u32(), src: a.u64(), src_sub: a.u32(), format: a.u32() },
        Topology => Call::Topology(a.u32()),
        Viewports => {
            let _n = a.u32();
            Call::Viewports(a.bytes().map(crate::d3d::Viewport::parse).unwrap_or_default())
        }
        Scissors => {
            let _n = a.u32();
            Call::Scissors(rects(a.bytes()))
        }
        BlendFactor => Call::BlendFactor(a.bytes().filter(|b| b.len() >= 16).map(|b| {
            [f32_at(b, 0), f32_at(b, 4), f32_at(b, 8), f32_at(b, 12)]
        })),
        StencilRef => Call::StencilRef(a.u32()),
        SetShadingRate => Call::SetShadingRate(a.u32(), a.u32(), a.u32()),
        SetShadingRateImage => Call::SetShadingRateImage(a.u64()),
        SetQuadSampleMask => Call::SetQuadSampleMask(a.u64()),
        SetPipeline => Call::SetPipeline(a.u64()),
        Entry::Barrier => {
            let _n = a.u32();
            Call::Barrier(a.bytes().map(ResBarrier::parse).unwrap_or_default())
        }
        Heaps => {
            let _n = a.u32();
            Call::Heaps(u64s(a.bytes()))
        }
        ComputeTable => Call::ComputeTable { slot: a.u32(), handle: a.u64() },
        GraphicsTable => Call::GraphicsTable { slot: a.u32(), handle: a.u64() },
        ComputeConstant => Call::ComputeConstant { slot: a.u32(), value: a.u32(), offset: a.u32() },
        GraphicsConstant => Call::GraphicsConstant { slot: a.u32(), value: a.u32(), offset: a.u32() },
        ComputeConstants => {
            let (slot, count) = (a.u32(), a.u32());
            let values = a.bytes().unwrap_or(&[]);
            Call::ComputeConstants { slot, count, values, offset: a.u32() }
        }
        GraphicsConstants => {
            let (slot, count) = (a.u32(), a.u32());
            let values = a.bytes().unwrap_or(&[]);
            Call::GraphicsConstants { slot, count, values, offset: a.u32() }
        }
        ComputeView => Call::ComputeView { slot: a.u32(), address: a.u64() },
        GraphicsView => Call::GraphicsView { slot: a.u32(), address: a.u64() },
        IndexBuffer => Call::IndexBuffer(a.bytes().and_then(IndexView::parse)),
        VertexBuffers => {
            let (start, count) = (a.u32(), a.u32());
            Call::VertexBuffers { start, count, views: a.bytes().map(VertexView::parse).unwrap_or_default() }
        }
        Targets => {
            let count = a.u32();
            let handles = u64s(a.bytes());
            let single = a.i32() != 0;
            let depth = a.bytes().filter(|b| b.len() >= 8).map(|b| u64_at(b, 0));
            Call::Targets { count, handles, single, depth }
        }
        ClearDsv => {
            let handle = a.u64();
            let flags = a.u32();
            let depth = a.f32();
            let stencil = a.u8();
            let _n = a.u32();
            Call::ClearDsv { handle, flags, depth, stencil, rects: rects(a.bytes()) }
        }
        ClearRtv => {
            let handle = a.u64();
            let c = a.bytes().unwrap_or(&[]);
            let color = [f32_at(c, 0), f32_at(c, 4), f32_at(c, 8), f32_at(c, 12)];
            let _n = a.u32();
            Call::ClearRtv { handle, color, rects: rects(a.bytes()) }
        }
        ClearUavUint | ClearUavFloat => {
            let handle = a.u64();
            let words = a.bytes().filter(|b| b.len() >= 12).map(|b| [u32_at(b, 0), u32_at(b, 4), u32_at(b, 8)]);
            let resource = a.u64();
            let v = a.bytes().unwrap_or(&[]);
            let values = [u32_at(v, 0), u32_at(v, 4), u32_at(v, 8), u32_at(v, 12)];
            let _n = a.u32();
            Call::ClearUav { float: e == ClearUavFloat, handle, words, resource, values, rects: rects(a.bytes()) }
        }
        ExecuteIndirect => Call::ExecuteIndirect {
            signature: a.u64(),
            max: a.u32(),
            args: a.u64(),
            offset: a.u64(),
            count: a.u64(),
            count_offset: a.u64(),
        },
        CopyMemory => Call::CopyMemory { dst: a.u64(), src: a.u64(), len: a.u64(), flags: a.u32() },
        DepthBounds => Call::DepthBounds { min: a.f32(), max: a.f32() },
        Write32 => Call::Write32 { address: a.u64(), value: a.u32(), a: a.u32(), b: a.u32() },
        Write64 => Call::Write64 { address: a.u64(), value: a.u64(), a: a.u32(), b: a.u32() },
        WaitValue => Call::WaitValue { address: a.u64(), op: a.u32(), value: a.u64() },
        WaitValue64 => Call::WaitValue64 { address: a.u64(), op: a.u32(), value: a.u64() },
        QueryMark => Call::QueryMark { heap: a.u64(), a: a.u32(), b: a.u32() },
        ResolveQueries => Call::ResolveQueries {
            heap: a.u64(),
            kind: a.u32(),
            first: a.u32(),
            count: a.u32(),
            buffer: a.u64(),
            offset: a.u64(),
        },
        Sync => Call::Sync { a: a.u32(), b: a.u32(), c: a.u64(), d: a.u64() },
        BarrierGroups => Call::BarrierGroups { count: a.u32() },
        BarrierGroupsFull => {
            let count = a.u32();
            let groups = a.bytes().unwrap_or(&[]);
            let n = (groups.len() / 16).min(count as usize);
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let kind = u32_at(groups, i * 16);
                let barriers = a.bytes().map(|b| GroupBarrier::parse(kind, b)).unwrap_or_default();
                out.push(BarrierGroup { kind, barriers });
            }
            Call::BarrierGroupsFull { groups: out }
        }
        AllocateUpload => Call::AllocateUpload { size: a.u64(), alignment: a.u64(), address: a.u64() },
        Execute => {
            let _n = a.u32();
            Call::Execute { lists: u64s(a.bytes()) }
        }
        Signal => Call::Signal { fence: a.u64(), value: a.u64() },
        Wait => Call::Wait { fence: a.u64(), value: a.u64() },
        Present => {
            let planes = a.u32();
            let params = a.bytes();
            let resources = u64s(a.bytes());
            // #216: the plane blob is a trailing argument; older recordings end before it.
            let plane_params = if a.rest() > 0 { a.bytes().and_then(crate::present::parse) } else { None };
            Call::Present { planes, params, resources, plane_params }
        }
        CopyPageMappings => Call::CopyPageMappings,
        CopyPageMappingsRanges => {
            let count = a.u32();
            let batches = a.bytes();
            let (pool, pool_pages, flags) = (a.u64(), a.u32(), a.u32());
            let n = (batches.map_or(0, |b| b.len()) / 24).min(count as usize);
            let ranges = (0..n).map(|_| a.bytes()).collect();
            Call::CopyPageMappingsRanges { count, batches, ranges, pool, pool_pages, flags }
        }
        CreateCbv => Call::CreateCbv { desc: a.bytes(), handle: a.u64() },
        CreateSrv => Call::CreateSrv { resource: a.u64(), desc: a.bytes(), handle: a.u64() },
        CreateUav => Call::CreateUav { resource: a.u64(), counter: a.u64(), desc: a.bytes(), handle: a.u64() },
        CreateRtv => Call::CreateRtv { resource: a.u64(), desc: a.bytes(), handle: a.u64() },
        CreateDsv => Call::CreateDsv { resource: a.u64(), desc: a.bytes(), handle: a.u64() },
        CreateSampler => Call::CreateSampler { desc: a.bytes(), handle: a.u64() },
        CreateSamplerX => Call::CreateSamplerX { desc: a.bytes(), handle: a.u64() },
        CreatePlacedSrv => Call::CreatePlacedSrv { resource: a.bytes(), desc: a.bytes(), handle: a.u64() },
        CreatePlacedUav => Call::CreatePlacedUav { resource: a.bytes(), desc: a.bytes(), handle: a.u64() },
        CopyDescriptorsSimple => Call::CopyDescriptorsSimple { count: a.u32(), dst: a.u64(), src: a.u64(), kind: a.u32() },
        CopyDescriptors => {
            let dst_count = a.u32();
            let dst_starts = u64s(a.bytes());
            let dst_sizes = u32s(a.bytes());
            let src_count = a.u32();
            let src_starts = u64s(a.bytes());
            let src_sizes = u32s(a.bytes());
            Call::CopyDescriptors { dst_count, dst_starts, dst_sizes, src_count, src_starts, src_sizes, kind: a.u32() }
        }
        FenceSignal => Call::FenceSignal { value: a.u64() },
        UnregisterPagePool => Call::UnregisterPagePool { handle: a.u64() },
        ViewEntry => Call::ViewEntry { i: a.u32(), generation: a.u32(), view: a.bytes() },
        ViewShape => Call::ViewShape { number: a.u32(), shape: a.bytes() },
        ViewForget => Call::ViewForget { i: a.u32(), generation: a.u32() },
        PipelineBuilder => {
            let (pipeline, flags) = (a.u64(), a.u32());
            Call::PipelineBuilder { pipeline, builder: flags & 1 != 0 }
        }
        RtasBuild => {
            let cmd_list = a.u64();
            let kind = a.u8();
            let dst_va = a.u64();
            let src_va = a.u64();
            let scratch_va = a.u64();
            let as_type = a.u32();
            let flags = a.u32();
            let num_descs = a.u32();
            let descs_layout = a.u32();
            let instances_va = a.u64();
            let geoms = a.bytes().unwrap_or(&[]).to_vec();
            Call::RtasBuild {
                cmd_list,
                kind,
                dst_va,
                src_va,
                scratch_va,
                as_type,
                flags,
                num_descs,
                descs_layout,
                instances_va,
                geoms,
            }
        }
        RtasCopy => {
            let cmd_list = a.u64();
            let dst_va = a.u64();
            let src_va = a.u64();
            let mode = a.u32();
            Call::RtasCopy { cmd_list, dst_va, src_va, mode }
        }
        SetName => Call::SetName { utf16: a.bytes() },
        other => return Err(DecodeError::WrongKind(other)),
    };
    if a.over {
        return Err(DecodeError::Truncated(e));
    }
    Ok(CallRec { entry: e, this, call, leftover: a.rest() })
}

/// Decodes a CREATE event (`Parsed::Create` fields).
pub fn decode_create<'a>(
    entry: u16,
    this: u64,
    made: u64,
    addresses: &'a [u8],
    args: &'a [u8],
) -> Result<CreateRec<'a>, DecodeError> {
    use Entry::*;
    let e = Entry::from_u16(entry).ok_or(DecodeError::UnknownEntry(entry))?;
    let mut a = Rd::new(args);
    let desc = |b: Option<&[u8]>| b.and_then(ResourceDesc::parse);
    let create = match e {
        CreateQueue | CreateQueueX => {
            let d = a.bytes();
            let _iid = a.bytes();
            Create::Queue { desc: d, extended: e == CreateQueueX }
        }
        CreateAllocator => {
            let kind = a.u32();
            let _iid = a.bytes();
            Create::Allocator { kind }
        }
        CreateList => {
            let (nodes, kind) = (a.u32(), a.u32());
            let (allocator, pipeline) = (a.u64(), a.u64());
            let _iid = a.bytes();
            Create::List { nodes, kind, allocator, pipeline }
        }
        CreateListX => {
            let d = a.bytes();
            let (allocator, pipeline) = (a.u64(), a.u64());
            let _iid = a.bytes();
            Create::ListX { desc: d, allocator, pipeline }
        }
        CreateFence => {
            let (initial, flags) = (a.u64(), a.u32());
            let _iid = a.bytes();
            Create::Fence { initial, flags }
        }
        CreateQueryHeap => {
            let d = a.bytes();
            let _iid = a.bytes();
            Create::QueryHeap { desc: d }
        }
        CreateSignature => {
            let d = a.bytes();
            let args = a.bytes();
            let root = a.u64();
            let _iid = a.bytes();
            Create::Signature { desc: d, args, root }
        }
        CreateRoot => {
            let nodes = a.u32();
            let blob = a.bytes();
            let _iid = a.bytes();
            Create::Root { nodes, blob }
        }
        CreateDescriptorHeap => {
            let d = a.bytes();
            let _iid = a.bytes();
            Create::DescriptorHeap { desc: d }
        }
        CreateHeap => {
            let d = a.bytes();
            let _iid = a.bytes();
            Create::Heap { desc: d }
        }
        CreateCommitted => {
            let heap = a.bytes();
            let flags = a.u32();
            let d = desc(a.bytes());
            let state = a.u32();
            let clear = a.bytes();
            let _iid = a.bytes();
            Create::Committed { heap, flags, desc: d, state, clear }
        }
        CreateCommitted3 => {
            let heap = a.bytes();
            let flags = a.u32();
            let d = desc(a.bytes());
            let layout = a.u32();
            let clear = a.bytes();
            let protected = a.u64();
            let castable = a.u32();
            let _castable_list = a.bytes();
            let _iid = a.bytes();
            Create::Committed3 { heap, flags, desc: d, layout, clear, protected, castable }
        }
        CreatePlaced => {
            let heap = a.u64();
            let offset = a.u64();
            let d = desc(a.bytes());
            let state = a.u32();
            let clear = a.bytes();
            let _iid = a.bytes();
            Create::Placed { heap, offset, desc: d, state, clear }
        }
        CreateAtAddress => {
            let address = a.u64();
            let d = desc(a.bytes());
            let layout = a.u32();
            let clear = a.bytes();
            let _iid = a.bytes();
            Create::AtAddress { address, desc: d, layout, clear }
        }
        RegisterPagePool => Create::RegisterPagePool { address: a.u64(), pages: a.u32() },
        CreatePipeline => {
            let n = a.u32();
            let mut shaders = Vec::new();
            for _ in 0..n.min(64) {
                let stage = a.bytes().and_then(|s| std::str::from_utf8(s).ok()).unwrap_or("?");
                let code = a.bytes().unwrap_or(&[]);
                shaders.push((stage, code));
            }
            let graphics = if a.u8() != 0 { a.bytes() } else { None };
            let _iid = a.bytes();
            Create::Pipeline { shaders, graphics }
        }
        other => return Err(DecodeError::WrongKind(other)),
    };
    if a.over {
        return Err(DecodeError::Truncated(e));
    }
    let addresses = addresses.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
    Ok(CreateRec { entry: e, this, made, addresses, create, leftover: a.rest() })
}

#[cfg(test)]
mod pipeline_builder_tests {
    use super::*;

    /// boxon-gpu-vk `pipeline.rs` `hand_out` writes pipeline (u64), flags (u32: bit 0 a builder stage).
    #[test]
    fn reads_the_builder_flag() {
        let mut a = 0x5b09_d440u64.to_le_bytes().to_vec();
        a.extend_from_slice(&1u32.to_le_bytes());
        let r = decode_call(Entry::PipelineBuilder as u16, 0, &a).unwrap();
        assert_eq!(r.call, Call::PipelineBuilder { pipeline: 0x5b09_d440, builder: true });
        assert_eq!(r.leftover, 0);
    }

    #[test]
    fn reads_rtas_build_and_copy() {
        let mut build = Vec::new();
        build.extend_from_slice(&0x1111u64.to_le_bytes());
        build.push(1);
        build.extend_from_slice(&0x2222u64.to_le_bytes());
        build.extend_from_slice(&0x3333u64.to_le_bytes());
        build.extend_from_slice(&0x4444u64.to_le_bytes());
        build.extend_from_slice(&1u32.to_le_bytes());
        build.extend_from_slice(&4u32.to_le_bytes());
        build.extend_from_slice(&2u32.to_le_bytes());
        build.extend_from_slice(&0u32.to_le_bytes());
        build.extend_from_slice(&0u64.to_le_bytes());
        let g = [7u8; 48];
        build.extend_from_slice(&(g.len() as u32).to_le_bytes());
        build.extend_from_slice(&g);
        let rb = decode_call(Entry::RtasBuild as u16, 0, &build).unwrap();
        assert_eq!(
            rb.call,
            Call::RtasBuild {
                cmd_list: 0x1111,
                kind: 1,
                dst_va: 0x2222,
                src_va: 0x3333,
                scratch_va: 0x4444,
                as_type: 1,
                flags: 4,
                num_descs: 2,
                descs_layout: 0,
                instances_va: 0,
                geoms: g.to_vec(),
            }
        );
        assert_eq!(rb.leftover, 0);

        let mut copy = Vec::new();
        copy.extend_from_slice(&0x5555u64.to_le_bytes());
        copy.extend_from_slice(&0x6666u64.to_le_bytes());
        copy.extend_from_slice(&0x7777u64.to_le_bytes());
        copy.extend_from_slice(&2u32.to_le_bytes());
        let rc = decode_call(Entry::RtasCopy as u16, 0, &copy).unwrap();
        assert_eq!(
            rc.call,
            Call::RtasCopy { cmd_list: 0x5555, dst_va: 0x6666, src_va: 0x7777, mode: 2 }
        );
        assert_eq!(rc.leftover, 0);
    }
}

#[cfg(test)]
mod clear_uav_tests {
    use super::*;

    fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }

    /// The wire boxon-gpu-vk `list.rs` `clear_uav` records: handle, slot words, resource, values, count, rects.
    fn wire(words: Option<[u32; 3]>, values: [u32; 4], rects: &[[i32; 4]]) -> Vec<u8> {
        let mut a = 0x7000u64.to_le_bytes().to_vec();
        match words {
            Some(w) => put_bytes(&mut a, &w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()),
            None => a.extend_from_slice(&u32::MAX.to_le_bytes()),
        }
        a.extend_from_slice(&0x55u64.to_le_bytes());
        put_bytes(&mut a, &values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        a.extend_from_slice(&(rects.len() as u32).to_le_bytes());
        if rects.is_empty() {
            a.extend_from_slice(&u32::MAX.to_le_bytes());
        } else {
            put_bytes(&mut a, &rects.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        }
        a
    }

    #[test]
    fn reads_both_clears_with_and_without_rects() {
        let v = [1, 2, 3, 0x3f80_0000];
        for (entry, float) in [(Entry::ClearUavUint, false), (Entry::ClearUavFloat, true)] {
            let w = wire(Some([9, 8, 7]), v, &[]);
            let r = decode_call(entry as u16, 0, &w).unwrap();
            assert_eq!(r.call, Call::ClearUav { float, handle: 0x7000, words: Some([9, 8, 7]), resource: 0x55, values: v, rects: vec![] });
            assert_eq!(r.leftover, 0);
            let w = wire(None, v, &[[0, 1, 4, 5], [2, 2, 3, 3]]);
            let r = decode_call(entry as u16, 0, &w).unwrap();
            let Call::ClearUav { words, rects, .. } = r.call else { panic!("not a clear") };
            assert_eq!((words, rects.len()), (None, 2));
            assert_eq!((rects[0].left, rects[0].top, rects[0].right, rects[0].bottom), (0, 1, 4, 5));
        }
    }
}

#[cfg(test)]
mod present_tests {
    use super::*;
    use crate::present::{encode, PresentPlane};

    fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }

    /// boxon-gpu-vk `queue::present`: planes, the planes' first 24 bytes each, plane 0's resources,
    /// and (#216) the plane blob; recordings made before #216 stop after the resources.
    fn wire(blob: Option<&[u8]>) -> Vec<u8> {
        let mut a = 2u32.to_le_bytes().to_vec();
        put_bytes(&mut a, &[0u8; 48]);
        put_bytes(&mut a, &0xA000u64.to_le_bytes());
        if let Some(b) = blob {
            put_bytes(&mut a, b);
        }
        a
    }

    #[test]
    fn present_plane_params_round_trip_and_old_recordings_still_decode() {
        let old_wire = wire(None);
        let old = decode_call(Entry::Present as u16, 0, &old_wire).unwrap();
        let Call::Present { planes, resources, plane_params, .. } = old.call else { panic!("not a present") };
        assert_eq!((planes, resources, plane_params), (2, vec![0xA000], None));

        let src = Rect { left: 0, top: 0, right: 3840, bottom: 2160 };
        let dst = [0.25f32, 0.0, 0.75, 1.0].map(f32::to_bits);
        let ps = vec![
            PresentPlane { token: 9, resources: vec![0xA000], color_space: 0, flags: 0, src_rects: None, dst_rects: Some(vec![dst]) },
            PresentPlane { token: 9, resources: vec![0xB000], color_space: 0, flags: 2, src_rects: Some(vec![src]), dst_rects: None },
        ];
        let blob = encode(72, &[], &ps);
        let new_wire = wire(Some(&blob));
        let r = decode_call(Entry::Present as u16, 0, &new_wire).unwrap();
        assert_eq!(r.leftover, 0);
        let Call::Present { plane_params: Some(pp), .. } = r.call else { panic!("no plane params") };
        assert_eq!(pp.planes, ps);
        assert_eq!(pp.planes[1].src_rects.as_ref().unwrap()[0], src);
        assert_eq!(pp.planes[0].dst_rects.as_ref().unwrap()[0].map(f32::from_bits), [0.25, 0.0, 0.75, 1.0]);
        assert_eq!(pp.planes[1].flags, 2, "the alpha-mode word round-trips");
    }

    #[test]
    fn decode_set_name_utf16le_and_clear_484() {
        // Valid UTF-16LE with ASCII + non-BMP surrogate pair.
        let utf16: Vec<u8> = "Pass\u{1F600}"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut args = Vec::new();
        put_bytes(&mut args, &utf16);
        let rec = decode_call(Entry::SetName as u16, 0x42, &args).unwrap();
        assert_eq!(rec.leftover, 0);
        let Call::SetName { utf16: raw } = rec.call else { panic!("expected SetName") };
        assert_eq!(decode_utf16le(raw).as_deref(), Some("Pass\u{1F600}"));

        // Odd trailing byte is safely ignored.
        let mut odd = utf16.clone();
        odd.push(0xFF);
        assert_eq!(decode_utf16le(Some(&odd)).as_deref(), Some("Pass\u{1F600}"));

        // Empty slice and u32::MAX (null) both decode as None (clear).
        let mut empty_args = Vec::new();
        put_bytes(&mut empty_args, &[]);
        let rec_empty = decode_call(Entry::SetName as u16, 0x42, &empty_args).unwrap();
        let Call::SetName { utf16: raw_empty } = rec_empty.call else { panic!("expected SetName") };
        assert_eq!(decode_utf16le(raw_empty), None);

        let null_args = u32::MAX.to_le_bytes();
        let rec_null = decode_call(Entry::SetName as u16, 0x42, &null_args).unwrap();
        let Call::SetName { utf16: raw_null } = rec_null.call else { panic!("expected SetName") };
        assert_eq!(decode_utf16le(raw_null), None);
    }
}

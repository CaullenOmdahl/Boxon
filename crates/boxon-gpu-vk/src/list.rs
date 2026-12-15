//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each call is recorded for vkback (`crate::record`), which runs the lists; the draw state that
//! decides a draw's descriptor slot reads lives in `crate::draw`. Methods not written yet log once
//! with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

mod uploads;
use uploads::Upload;
pub(crate) use uploads::allocate_upload;
#[cfg(all(windows, feature = "vklive"))]
pub(crate) use uploads::uploads_run_by;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the state flush
    /// copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by [`allocate_upload`], kept until the
    /// list is reset, and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    /// The queue that ran the list since its last reset (0: none), whose next signal the
    /// uploads wait for after the reset (`crate::upload::retire`).
    upload_queue: std::sync::atomic::AtomicUsize,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Something a repeated table read depends on changed in the list (`draw::State::changed`): a
/// barrier, copy, clear, resolve or sync. Conservative: such calls moved host textures and
/// refreshed host copies on the D3D12 path (`HostList::changed_something`), which the dedupe
/// keyed on.
fn changed(this: This) {
    #[cfg(windows)]
    with_state(this, |state| state.changed());
    #[cfg(not(windows))]
    let _ = this;
}

/// Runs `f` with the draw state of a title list (what its draws read, for vkback's slot reads).
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(&mut state.lock().unwrap_or_else(|e| e.into_inner()));
}

pub(crate) extern "system" fn create_allocator(
    _this: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    let _creation = crate::record::creation!(crate::record::Entry::CreateAllocator, _this, out, kind, crate::record::Bytes::of(iid, 1));
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}
/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _this: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    let _creation = crate::record::creation!(crate::record::Entry::CreateList, _this, out, _nodes, kind, allocator, pipeline, crate::record::Bytes::of(iid, 1));
    new_list(kind, allocator, pipeline, iid, out)
}
/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}
pub(crate) extern "system" fn create_list_x(
    _this: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    let _creation = crate::record::creation!(crate::record::Entry::CreateListX, _this, out, crate::record::Bytes::of(desc, 1), allocator, pipeline, crate::record::Bytes::of(iid, 1));
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() { Object::new(&NEWER_LIST_FUNCTIONS) } else { Object::new(&LIST_FUNCTIONS) },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        upload_queue: Default::default(),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}
extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
pub(crate) extern "system" fn close(this: This) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ListClose, this);
    let _ = this;
    S_OK
}
pub(crate) extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ListReset, this, allocator, pipeline);
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    uploads::reset(this);
    #[cfg(windows)]
    with_state(this, |state| state.reset(pipeline));
    crate::pipeline::bound(pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// Returns the console's barrier "actions" (none).
pub(crate) extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Barrier, this, count, crate::record::Bytes::of(barriers, count as usize));
    if count > 0 && !barriers.is_null() {
        changed(this);
    }
    0
}

/// Buffer to buffer (vkback copies).
pub(crate) extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyBufferRegion, this, dst, dst_offset, src, src_offset, len);
    let _ = (dst, dst_offset, src, src_offset, len);
    changed(this);
}

pub(crate) extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyResource, this, dst, src);
    let _ = (dst, src);
    changed(this);
}

pub(crate) extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyResourceX, this, dst, src, _flags);
    copy_resource(this, dst, src);
}
/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture, buffer to texture and texture to buffer (vkback copies; readbacks are written
/// by the GPU in place, umem backs their title memory).
pub(crate) extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyTextureRegion, this, crate::record::Bytes::of(dst, 1), x, y, z, crate::record::Bytes::of(src, 1), crate::record::Bytes::of(source_box, 1));
    let _ = (dst, x, y, z, src, source_box);
    changed(this);
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyTextureRegionX, this, crate::record::Bytes::of(dst, 1), x, y, z, crate::record::Bytes::of(src, 1), crate::record::Bytes::of(source_box, 1), _flags);
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

pub(crate) extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Resolve, this, dst, dst_sub, src, src_sub, format);
    let _ = (dst, dst_sub, src, src_sub, format);
    changed(this);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

pub(crate) extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ClearRtv, this, handle, crate::record::Bytes::of(color, 1), count, crate::record::Bytes::of(rects, count as usize));
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::target(handle);
    let _ = (handle, color, count, rects);
    changed(this);
}

/// List method 0x1a8, `ClearUnorderedAccessViewUint(gpu handle, cpu handle, resource, values,
/// rect count, rects)`. Void, as the other list calls here. See [`clear_uav`].
pub(crate) extern "system" fn clear_uav_uint(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const Rect,
) {
    clear_uav(this, UavClear::Uint, gpu, cpu, resource, values.cast(), count, rects);
}

/// List method 0x1b0, `ClearUnorderedAccessViewFloat`: as [`clear_uav_uint`] with `f32` values.
pub(crate) extern "system" fn clear_uav_float(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    clear_uav(this, UavClear::Float, gpu, cpu, resource, values.cast(), count, rects);
}

/// Which value type a UAV clear carries.
#[derive(Clone, Copy)]
enum UavClear {
    Uint,
    Float,
}

/// Records a UAV clear for vkback (live builds; nothing else runs it, as `clear_rtv`). The view is
/// named by the descriptor slot at `cpu` (the slot's words are sent with the call, so no slot read is
/// needed and a CPU-only heap works; on the console the CPU and GPU handles of a shader-visible heap
/// are one address), `gpu` when `cpu` is null. `resource` is 0 for views of placed memory.
// INVARIANT (#213): the view's words travel inside the call (`ClearUavUint`/`ClearUavFloat`), never
// as a slot read: a clear's handle may lie in a heap no table binds, and vkback resolves the words
// through its view table at replay, as for a dispatch's slots.
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn clear_uav(this: This, kind: UavClear, gpu: u64, cpu: u64, resource: This, values: *const [u32; 4], count: u32, rects: *const Rect) {
    #[cfg(all(windows, feature = "vklive"))]
    {
        let entry = match kind {
            UavClear::Uint => crate::record::Entry::ClearUavUint,
            UavClear::Float => crate::record::Entry::ClearUavFloat,
        };
        let handle = if cpu != 0 { cpu } else { gpu };
        let words = handle as *const [u32; 3];
        crate::record::call!(entry, this, handle, crate::record::Bytes::of(words, 1), resource, crate::record::Bytes::of(values, 1), count, crate::record::Bytes::of(rects, count as usize));
    }
    let _ = (kind, gpu, cpu, resource, values, count, rects);
    changed(this);
}

pub(crate) extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ClearDsv, this, handle, flags, depth, stencil, count, crate::record::Bytes::of(rects, count as usize));
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::target(handle);
    let _ = (handle, flags, depth, stencil, count, rects);
    changed(this);
}

pub(crate) extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::CopyMemory, this, dst, src, len, _flags);
    let _ = (dst, src, len);
    changed(this);
}

/// `DriverHintX(feature, value)`: no hints for the host (censused in diagnostics builds, `#484`).
extern "system" fn driver_hint(_: This, feature: u64, value: u64) -> u64 {
    #[cfg(feature = "diagnostics")]
    crate::census::driver_hint(feature, value);
    let _ = (feature, value);
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags (the counts may be threads, not
/// groups: the ray-tracing structure builder dispatches this way; vkback reads the flags).
pub(crate) extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::DispatchX, this, x, y, z, flags);
    count_dispatch();
    let _ = (this, x, y, z, flags);
    #[cfg(windows)]
    with_state(this, |s| s.dispatch());
}

/// `BeginQuery`/`EndQuery(heap, type, index)` (vkback answers queries).
pub(crate) extern "system" fn query_mark(_this: This, _heap: This, _kind: u32, _index: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::QueryMark, _this, _heap, _kind, _index);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: vkback writes each query's
/// result into the buffer once the list has run.
pub(crate) extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ResolveQueries, this, _heap, kind, _first, count, buffer, offset);
    let _ = (this, kind, count, buffer, offset);
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};
const _: () = assert!(object::slots(&ALLOCATOR_FUNCTIONS) >= object::console_slots::ALLOCATOR);

pub(crate) extern "system" fn set_pipeline(this: This, pipeline: This) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::SetPipeline, this, pipeline);
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or bottom of the pipe
/// `(flags, control, address, size)` (vkback orders the work).
pub(crate) extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Sync, this, flags, control, address, size);
    let _ = (flags, control, address, size);
    changed(this);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
pub(crate) extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ListResetX, this, allocator, pipeline, _flags);
    reset(this, allocator, pipeline)
}

/// Draw state that decides no slot read: any arguments, nothing returned.
#[cfg_attr(windows, allow(dead_code))]
extern "system" fn ignored_state(_: This) {}

/// Root signature binds (slots 33/34, `0x108`/`0x110`): the pipeline's translation already says
/// what a draw reads; censused in diagnostics builds (`#484`).
extern "system" fn ignored_root_signature(_: This, root: This) {
    #[cfg(feature = "diagnostics")]
    crate::census::root_signature(!root.is_null());
    let _ = root;
}

/// Pixel-shader depth-order hint (old slot 73 `0x248`, newer slot 75 `0x258`): censused in
/// diagnostics builds (`#484`).
extern "system" fn pixel_depth_order(_: This, value: u64) {
    #[cfg(feature = "diagnostics")]
    crate::census::pixel_depth_order(value);
    let _ = value;
}

/// `RSSetShadingRate(rate, combiners)` (slot 124 / `0x3e0`, newer `0x3f0`). Validates the D3D12
/// rate enum (`0x0, 0x1, 0x4, 0x5, 0x6, 0x9, 0xA`) and safely ignores null combiner pointers.
extern "system" fn shading_rate(this: This, rate: u32, combiners: *const u32) {
    let _ = this;
    let valid_rate = matches!(rate, 0x0 | 0x1 | 0x4 | 0x5 | 0x6 | 0x9 | 0xA);
    if !valid_rate {
        tracing::debug!(rate, "RSSetShadingRate: unrecognized shading rate enum");
    }
    let ops = (!combiners.is_null()).then(|| {
        // SAFETY: D3D12 passes an array of two D3D12_SHADING_RATE_COMBINER values when non-null.
        unsafe { std::slice::from_raw_parts(combiners, 2) }
    });
    if let Some(ops) = ops {
        tracing::trace!(rate, combiners = ?ops, "RSSetShadingRate");
    }
    let (c0, c1) = ops.map_or((u32::MAX, u32::MAX), |o| (o[0], o[1]));
    #[cfg(feature = "diagnostics")]
    vrs_census::rate(rate, (c0, c1));
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::SetShadingRate, this, rate, c0, c1);
    // Read only by the recording and census paths above, which not every build compiles.
    let _ = (this, c0, c1);
}

/// `RSSetShadingRateImage(resource)` (slot 125 / `0x3e8`, newer `0x3f8`):
/// recorded for the backend; execution (Tier-2 attachment) lands with #214.
extern "system" fn shading_rate_image(this: This, image: This) {
    #[cfg(feature = "diagnostics")]
    vrs_census::image(image as usize as u64);
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::SetShadingRateImage, this, image);
    let _ = (this, image);
}

/// Diagnostics-only census for `#214`: which VRS calls the title makes before any
/// execution path exists. Values and call counts, totals at every power of two.
#[cfg(feature = "diagnostics")]
mod vrs_census {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// `(rate, combiner 0, combiner 1)` and how many calls set it.
    type RateCount = ((u32, u32, u32), u64);

    static RATE_CALLS: AtomicU64 = AtomicU64::new(0);
    static RATES: Mutex<Vec<RateCount>> = Mutex::new(Vec::new());
    static IMAGE_CALLS: AtomicU64 = AtomicU64::new(0);
    static IMAGES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

    pub(super) fn rate(rate: u32, (c0, c1): (u32, u32)) {
        let calls = RATE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seen = RATES.lock().unwrap_or_else(|e| e.into_inner());
        let key = (rate, c0, c1);
        if let Some((_, n)) = seen.iter_mut().find(|(v, _)| *v == key) {
            *n += 1;
        } else if seen.len() < 32 {
            seen.push((key, 1));
            tracing::warn!(rate, c0, c1, calls, distinct = seen.len(), "list slot 0x3e0/0x3f0 (RSSetShadingRate): a new value");
        }
        if calls.is_power_of_two() && calls >= 1024 {
            let counts: Vec<String> = seen
                .iter()
                .map(|((r, a, b), n)| format!("{r:#x}/{a:#x}/{b:#x}:{n}"))
                .collect();
            tracing::warn!(calls, values = %counts.join(" "), "list slot 0x3e0/0x3f0 (RSSetShadingRate): totals");
        }
    }

    pub(super) fn image(image: u64) {
        let calls = IMAGE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seen = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, n)) = seen.iter_mut().find(|(v, _)| *v == image) {
            *n += 1;
        } else if seen.len() < 16 {
            seen.push((image, 1));
            tracing::warn!(image = format_args!("{image:#x}"), calls, distinct = seen.len(), "list slot 0x3e8/0x3f8 (RSSetShadingRateImage): a new value");
        }
        if calls.is_power_of_two() && calls >= 1024 {
            let counts: Vec<String> = seen.iter().map(|(v, n)| format!("{v:#x}:{n}")).collect();
            tracing::warn!(calls, values = %counts.join(" "), "list slot 0x3e8/0x3f8 (RSSetShadingRateImage): totals");
        }
    }
}

/// Newer list slot 142 (0x470, `(u64)`): `OMSetSampleMaskX`, the 2x2 quad sample mask the title
/// sets for LOD and proximity dither fades (#215). The 64 bits are four 16-bit pixel lanes
/// (`vkback::spv_pass::quadmask::decode`: lane = `(y & 1) * 2 + (x & 1)`, bit = sample), as the
/// `PA_SC_AA_MASK_X0Y0_X1Y0` / `X0Y1_X1Y1` register pair.
///
/// Recorded as `Entry::SetQuadSampleMask` only when the value differs from the list's current
/// one (a list starts at all ones). Diagnostics builds also count it for the census: calls, each
/// new distinct value (the first 32) with the call count, then the totals at every power-of-two
/// call.
extern "system" fn slot_470(this: This, value: u64) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CALLS: AtomicU64 = AtomicU64::new(0);
        static SEEN: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
        let calls = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, n)) = seen.iter_mut().find(|(v, _)| *v == value) {
            *n += 1;
        } else if seen.len() < 32 {
            seen.push((value, 1));
            tracing::warn!(value = format_args!("{value:#018x}"), calls, distinct = seen.len(), "list slot 0x470 (OMSetSampleMaskX): a new value");
        }
        if calls.is_power_of_two() && calls >= 1024 {
            let counts: Vec<String> = seen.iter().map(|(v, n)| format!("{v:#x}:{n}")).collect();
            tracing::warn!(calls, values = %counts.join(" "), "list slot 0x470 (OMSetSampleMaskX): totals");
        }
    }
    #[cfg(windows)]
    {
        let mut _changed = false;
        with_state(this, |state| _changed = state.set_quad_sample_mask(value));
        #[cfg(feature = "vklive")]
        if _changed {
            crate::record::call!(crate::record::Entry::SetQuadSampleMask, this, value);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, value);
}

// The vtable entries must exist without vkback live (`vklive`), where their recording call (and with
// it the use of their arguments) is configured out.
#[cfg(windows)]
#[cfg_attr(not(feature = "vklive"), allow(unused_variables))]
pub(crate) mod state {
    use super::{This, with_state};
    use windows::Win32::Foundation::RECT;

    /// ABI-compatible `D3D12_VIEWPORT` (24 bytes).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Viewport {
        top_left_x: f32,
        top_left_y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    }
    const _: () = assert!(size_of::<Viewport>() == 24);

    /// The console's index buffer view (address, size, format), as recorded.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(crate) struct IndexView {
        address: u64,
        size: u32,
        format: u32,
    }

    /// The console's vertex buffer view (address, size, stride), as recorded.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(crate) struct VertexView {
        address: u64,
        size: u32,
        stride: u32,
    }

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(crate) extern "system" fn topology(this: This, topology: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Topology, this, topology);
        with_state(this, |s| s.set_topology(topology));
    }
    pub(crate) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const Viewport,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Viewports, this, count, crate::record::Bytes::of(viewports, count as usize));

    }
    pub(crate) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Scissors, this, count, crate::record::Bytes::of(rects, count as usize));
    }
    pub(crate) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::BlendFactor, this, crate::record::Bytes::of(factor, 1));
    }
    pub(crate) extern "system" fn stencil_ref(this: This, reference: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::StencilRef, this, reference);
    }
    pub(crate) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        #[cfg(all(windows, feature = "vklive"))]
        crate::record::call!(crate::record::Entry::DepthBounds, this, min, max);
    }
    pub(crate) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Heaps, this, count, crate::record::Bytes::of(heaps, count as usize));
        with_state(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(crate) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ComputeTable, this, slot, handle);
        with_state(this, |s| s.set_table(true, slot, handle));
    }
    pub(crate) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::GraphicsTable, this, slot, handle);
        with_state(this, |s| s.set_table(false, slot, handle));
    }
    pub(crate) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ComputeConstant, this, slot, value, offset);
        with_state(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(crate) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::GraphicsConstant, this, slot, value, offset);
        with_state(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(crate) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ComputeConstants, this, slot, count, crate::record::Bytes::of(values, count as usize), offset);
        with_state(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(crate) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::GraphicsConstants, this, slot, count, crate::record::Bytes::of(values, count as usize), offset);
        with_state(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(crate) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "vklive"))]
        crate::record::call!(crate::record::Entry::ComputeView, this, slot, address);
        with_state(this, |s| s.set_view(true, slot, address));
    }
    pub(crate) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "vklive"))]
        crate::record::call!(crate::record::Entry::GraphicsView, this, slot, address);
        with_state(this, |s| s.set_view(false, slot, address));
    }
    pub(crate) extern "system" fn index_buffer(this: This, view: *const IndexView) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::IndexBuffer, this, crate::record::Bytes::of(view, 1));
    }
    pub(crate) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::VertexBuffers, this, start, count, crate::record::Bytes::of(views, count as usize));
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(crate) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Targets, this, count, crate::record::Bytes::of(handles, if one_range != 0 { usize::from(count > 0) } else { count as usize }), one_range, crate::record::Bytes::of(depth, 1));
        // (On the stack: a list has eight targets at most, and a call more
        // than that is cut there as the host would refuse it.)
        let mut room = [0u64; 8];
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            let n = (count as usize).min(room.len());
            for (i, h) in room[..n].iter_mut().enumerate() {
                *h = first + 128 * i as u64;
            }
            &room[..n]
        } else {
            items(handles, count)
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        #[cfg(all(windows, feature = "vklive"))]
        for &h in handles.iter().chain([depth].iter()) {
            crate::record::target(h);
        }
    }
    pub(crate) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Draw, this, vertices, instances, first, first_instance);
        super::count_draw();
        let _ = (vertices, instances, first, first_instance);
        with_state(this, |s| s.draw());
    }
    pub(crate) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Dispatch, this, x, y, z);
        super::count_dispatch();
        let _ = (x, y, z);
        with_state(this, |s| s.dispatch());
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(crate) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::DispatchMesh, this, x, y, z);
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |s| s.dispatch_mesh());
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(crate) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::DispatchMeshX, this, x, _flags, indirect, _payload);
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |s| s.dispatch_mesh());
    }
    pub(crate) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::DrawIndexed, this, indices, instances, first, base, first_instance);
        super::count_draw();
        let _ = (indices, instances, first, base, first_instance);
        with_state(this, |s| s.draw_indexed());
    }
}

/// Without Windows every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Without Windows: draws and dispatches only counted.
#[cfg(not(windows))]
pub(crate) extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. Modern D3D12.X command signatures
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), read as a plain dispatch. vkback runs them; here they
/// decide the slot reads (`State::execute_indirect`).
/// shortcut: signatures that change root arguments read no slots (logged once per signature).
pub(crate) extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::ExecuteIndirect, this, signature, max, arguments, offset, count, count_offset);
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    #[cfg(windows)]
    let ran = {
        let mut ran = false;
        if let ([[kind, ..]], Some(_)) = (args, address)
            && (count.is_null() || counter.is_some())
        {
            const DISPATCH: u32 = 2;
            const DISPATCH_SINGLE: u32 = 105;
            let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
            with_state(this, |s| ran = s.execute_indirect(kind));
        }
        ran
    };
    #[cfg(not(windows))]
    let ran = {
        let _ = (this, counter);
        false
    };
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution without slot reads (first time for this signature)"
        );
    }
}

static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
pub(crate) extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// GPU waits for a memory value: the list's commands after it run when the 32 or 64 bits at
/// `address` compare as asked with `reference` (vkback waits).
pub(crate) extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::WaitValue, this, address, comparison, reference);
    let _ = (this, address, comparison, reference);
}
pub(crate) extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::WaitValue64, this, address, comparison, reference);
    let _ = (this, address, comparison, reference);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and global barriers with
/// layouts instead of states (recorded with their groups; vkback orders the work).
pub(crate) extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(feature = "diagnostics")]
    crate::census::barrier_groups(count, groups);
    #[cfg(all(windows, feature = "vklive"))]
    if crate::record::taking() {
        crate::record::barrier_groups(this as *const (), count, groups);
    }
    let _ = groups;
    if count > 0 {
        changed(this);
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and 64 bits: vkback
/// writes them when the list has run, as the GPU would. Flag 1 writes the GPU timestamp instead
/// (64-bit form), flag 2 the system timestamp.
pub(crate) extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Write32, this, address, value, _flush, _flags);
    let _ = (this, address, value);
}
pub(crate) extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::Write64, this, address, value, _flush, flags);
    let _ = (this, address, value, flags);
}

/// INVARIANT (legacy-vtable): Both the title's primary/secondary D3D12 command-list vtable
/// layout and extended `ID3D12GraphicsCommandList6` slot table must remain consistent (`dispatch_mesh_and_dispatch_mesh_x_vtable_and_recording`).
/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 54] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_root_signature as *const ()),    // 0x108 compute root signature
    (34, ignored_root_signature as *const ()),    // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (53, clear_uav_uint as *const ()),            // 0x1a8
    (54, clear_uav_float as *const ()),           // 0x1b0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, pixel_depth_order as *const ()),         // 0x248 pixel shader depth order (newer 0x258)
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, shading_rate as *const ()),             // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers. 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// 0x470 is `OMSetSampleMaskX` (2x2 quad pixel masks for LOD fades, 17 % of its calls
/// non-trivial in the census): [`slot_470`] records it for vkback (#215).
const NEWER_METHODS: [(usize, *const ()); 4] = [
    (127, shading_rate_image as *const ()), // 0x3f8 shading-rate image
    (142, slot_470 as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }

    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
const _: () = assert!(object::slots(&LIST_FUNCTIONS) >= object::console_slots::LIST);
const _: () = assert!(object::slots(&NEWER_LIST_FUNCTIONS) >= object::console_slots::LIST);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn diagnostics_wires_the_shading_rate_image_slot() {
        assert!(!list_table(true)[newer_slot(125)].is_null());
    }

    #[test]
    fn list_table_wires_depth_order_and_root_sig_slots_484() {
        let old = list_table(false);
        let newer = list_table(true);
        assert_eq!(old[33], ignored_root_signature as *const ());
        assert_eq!(old[34], ignored_root_signature as *const ());
        assert_eq!(newer[33], ignored_root_signature as *const ());
        assert_eq!(newer[34], ignored_root_signature as *const ());
        assert_eq!(old[73], pixel_depth_order as *const ());
        assert_eq!(newer[newer_slot(73)], pixel_depth_order as *const ());
        assert_eq!(newer_slot(73), 75);
        assert_eq!(old[99], driver_hint as *const ());
        assert_eq!(newer[newer_slot(99)], driver_hint as *const ());
        assert_eq!(newer_slot(99), 101);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// `ClearUnorderedAccessView{Uint,Float}` sit at 0x1a8 and 0x1b0 (below the shifted slots, so
    /// the same on every list layout), run without a view or rects.
    #[test]
    fn clear_unordered_access_view_slots_are_wired() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        type Uint = extern "system" fn(This, u64, u64, This, *const [u32; 4], u32, *const Rect);
        type Float = extern "system" fn(This, u64, u64, This, *const [f32; 4], u32, *const Rect);
        let (uint, float) = (slot::<Uint>(list, 0x1a8), slot::<Float>(list, 0x1b0));
        assert_eq!(uint as usize, clear_uav_uint as Uint as usize);
        assert_eq!(float as usize, clear_uav_float as Float as usize);
        // Neither handle names a slot: nothing to read, nothing recorded, nothing faults.
        uint(list, 0, 0, null, &[0; 4], 0, std::ptr::null());
        float(list, 0, 0, null, &[1.0; 4], 0, std::ptr::null());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// The recorded entries' numbers are the file format shared with boxrec (`event.rs`).
    #[cfg(all(windows, feature = "vklive"))]
    #[test]
    fn clear_unordered_access_view_entries_are_50_and_51() {
        assert_eq!(crate::record::Entry::from_u16(50), Some(crate::record::Entry::ClearUavUint));
        assert_eq!(crate::record::Entry::from_u16(51), Some(crate::record::Entry::ClearUavFloat));
    }

    /// `OMSetSampleMaskX` (#215): the newer slot 142 is wired, a list starts at all ones, and only a
    /// change from the list's current mask is recorded; `Reset` returns to all ones.
    #[test]
    fn quad_sample_mask_slot_is_wired() {
        assert!(!list_table(true)[newer_slot(142)].is_null());
        assert_eq!(list_table(true)[142], slot_470 as *const ());
    }

    /// The list-state half of the above: only the guest's Windows build has `draw::State`.
    #[cfg(windows)]
    #[test]
    fn quad_sample_mask_state_records_changes_only() {
        let mut state = crate::draw::State::default();
        assert!(!state.set_quad_sample_mask(u64::MAX), "a fresh list is all ones");
        assert!(state.set_quad_sample_mask(0xffff_ffff_0000));
        assert!(!state.set_quad_sample_mask(0xffff_ffff_0000), "unchanged");
        assert!(state.set_quad_sample_mask(0xffff_0000_0000_ffff));
        state.reset(std::ptr::null());
        assert!(!state.set_quad_sample_mask(u64::MAX), "Reset returns to all ones");
        assert!(state.set_quad_sample_mask(0));
    }

    /// The recorded entry's number is the file format shared with boxrec (`event.rs`).
    #[cfg(all(windows, feature = "vklive"))]
    #[test]
    fn quad_sample_mask_entry_is_54() {
        assert_eq!(crate::record::Entry::from_u16(54), Some(crate::record::Entry::SetQuadSampleMask));
    }

    #[cfg(all(windows, feature = "vklive"))]
    #[test]
    fn dispatch_mesh_and_dispatch_mesh_x_vtable_and_recording() {
        let _ = take_counts();
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[7], &mut list),
            S_OK
        );

        assert_eq!(
            crate::record::Entry::from_u16(40),
            Some(crate::record::Entry::DispatchMesh)
        );
        assert_eq!(
            crate::record::Entry::from_u16(44),
            Some(crate::record::Entry::DispatchMeshX)
        );

        let slot_offset = |s: usize| {
            let effective = if crate::device::newer() {
                newer_slot(s)
            } else {
                s
            };
            effective * 8
        };

        type DispatchMeshFn = extern "system" fn(This, u32, u32, u32);
        type DispatchMeshXFn = extern "system" fn(This, u32, u64, u64, u64);
        slot::<DispatchMeshFn>(list, slot_offset(127))(list, 4, 2, 1);
        slot::<DispatchMeshXFn>(list, slot_offset(98))(list, 8, 0, 0, 0x1000);
        // Indirect DispatchMeshX logs and returns safely without panicking.
        slot::<DispatchMeshXFn>(list, slot_offset(98))(list, 8, 0, 0x2000, 0x1000);
        // Shading rate slot accepts null or two combiners safely.
        let combiners = [1u32, 3u32];
        type ShadingRateFn = extern "system" fn(This, u32, *const u32);
        slot::<ShadingRateFn>(list, slot_offset(124))(list, 0x5, combiners.as_ptr());
        slot::<ShadingRateFn>(list, slot_offset(124))(list, 0x0, std::ptr::null());

        let (draws, _) = take_counts();
        assert_eq!(draws, 3);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }
}

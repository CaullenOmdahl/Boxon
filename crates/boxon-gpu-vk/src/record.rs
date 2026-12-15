//! The title's GPU calls as events for vkback live (diagnostics builds only; `crate::vklive`
//! hands them to the unix side). The format is boxrec's (`greenfield/boxrec`, magic `BOXREC03`): an
//! event is its kind (u8), its sequence number (u64: one order across all threads), the length
//! of its payload (u32) and the payload. Little-endian throughout. A call's payload is the entry
//! it called (u16), the object it was called on (u64), then its arguments in order: integers
//! and floats at their own size, an object or an address as u64, memory as its length (u32) and
//! bytes (a null pointer is length `u32::MAX`).
//!
//! A list call and the descriptor slots it reads are one unit: the slots' words (one `SLOTS`
//! event, 20 bytes a slot) come right before the call, with no other thread's event between. A
//! list call that names render targets or depth (Targets, ClearRtv, ClearDsv) also carries their
//! 40-byte records (MEMORY events) as it read them, between the slots and the call. Slots read
//! outside a list call (made by index: at creations and when the heaps catch up before a
//! submission) go right before the next Execute, the latest words of each slot.
//! (Captures to a file, `BOXON_RECORD`, and their replay on the D3D12 path went on 2026-11-29;
//! vk-replay reads the captures made before.)

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Event kinds.
pub const CALL: u8 = 1;
/// A present: the frame number (u64) that ends.
pub const FRAME: u8 = 2;
/// The window starts (payload: the frame number it starts at (u64), then
/// whether the device has the newer list and queue layouts (u8)).
pub const START: u8 = 3;
/// The window ends (payload: the last frame number).
pub const END: u8 = 4;
/// An object made: the entry (u16), the object called on (u64), the object
/// made (u64; 0 for none), the addresses handed out meanwhile (u32 count,
/// u64 each), then the arguments as for a call. Recorded from the start.
pub const CREATE: u8 = 5;
/// An object's last reference went: the object (u64).
pub const GONE: u8 = 6;
/// Title memory as the GPU layer is about to read it: the address (u64),
/// then the bytes. Replaying writes them in place first.
pub const MEMORY: u8 = 7;
/// Title memory as the GPU layer is about to read it that the replay
/// already holds as recorded (its bytes are those of the starting state,
/// `crate::snapshot`, or of an earlier `MEMORY` event): the address (u64)
/// and the length (u32). Written in place of such a `MEMORY` event by
/// `cargo xtask capture-slim`; a replay counts it as written.
pub const SAME: u8 = 8;

/// Live only (`boxrec::event::SLOTS`): a unit's slot reads, 20 bytes each, in one event.
pub const SLOTS: u8 = 10;

// INVARIANT (#267): the capture file's magic is an on-disk format identifier, `BOXREC03` (format
// `03`), the same literal as `MAGIC` in `greenfield/boxrec/src/event.rs` (the reader, which also
// still accepts the pre-rename `02` magic with an identical body: read-compat window, wiki
// `U-TBD(#267)`). A writer emits only this constant, never `02`. This crate is Windows-only, so
// `xtask` test `capture_magic_sites_agree` (and the reader's `magic_is_the_v03_name`) compare the
// two literals from the source text.
/// The magic of an `events.bin` written now (format `03`).
pub const MAGIC: &[u8; 8] = b"BOXREC03";

/// The entry points a call can name. The numbers are the file format:
/// append, never renumber.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Entry {
    // Lists.
    ListClose = 1,
    ListReset = 2,
    Draw = 3,
    DrawIndexed = 4,
    Dispatch = 5,
    CopyBufferRegion = 6,
    CopyTextureRegion = 7,
    CopyResource = 8,
    Resolve = 9,
    Topology = 10,
    Viewports = 11,
    Scissors = 12,
    BlendFactor = 13,
    StencilRef = 14,
    SetPipeline = 15,
    Barrier = 16,
    Heaps = 17,
    ComputeTable = 18,
    GraphicsTable = 19,
    ComputeConstant = 20,
    GraphicsConstant = 21,
    ComputeConstants = 22,
    GraphicsConstants = 23,
    ComputeView = 24,
    GraphicsView = 25,
    IndexBuffer = 26,
    VertexBuffers = 27,
    Targets = 28,
    ClearDsv = 29,
    ClearRtv = 30,
    ExecuteIndirect = 31,
    CopyMemory = 32,
    DepthBounds = 33,
    Write32 = 34,
    Write64 = 35,
    WaitValue = 36,
    WaitValue64 = 37,
    CopyTextureRegionX = 38,
    CopyResourceX = 39,
    DispatchMesh = 40,
    QueryMark = 41,
    ResolveQueries = 42,
    DispatchX = 43,
    DispatchMeshX = 44,
    Sync = 45,
    ListResetX = 46,
    BarrierGroups = 47,
    AllocateUpload = 48,
    /// `BarrierGroups` with the groups and their barriers as memory
    /// (`barrier_groups`); `BarrierGroups` recordings hold the pointer only.
    BarrierGroupsFull = 49,
    /// `ClearUnorderedAccessViewUint(gpu handle, cpu handle, resource, values, rects)`, recorded as
    /// the descriptor handle read (cpu, else gpu), the slot's three words as the title holds them
    /// (the view named at the call, no slot read needed), the resource object (0 for a placed
    /// view), the four values as memory and the rectangles as for `ClearRtv`.
    ClearUavUint = 50,
    /// `ClearUnorderedAccessViewFloat`: as [`Entry::ClearUavUint`] with `f32` values.
    ClearUavFloat = 51,
    /// `RSSetShadingRate(rate, combiners)`: the D3D12 rate and two combiner enums
    /// (`u32::MAX` for a null combiner pointer).
    SetShadingRate = 52,
    /// `RSSetShadingRateImage(resource)`: the shading-rate image object.
    SetShadingRateImage = 53,
    /// `OMSetSampleMaskX(mask)` (list slot `0x470`): the 64-bit 2x2 quad sample mask, four 16-bit
    /// pixel lanes; recorded when it changes (#215).
    SetQuadSampleMask = 54,
    // Queues.
    Execute = 100,
    Signal = 101,
    Wait = 102,
    Present = 103,
    CopyPageMappings = 104,
    /// `CopyPageMappings` with each batch's ranges after the arguments
    /// (count, batches, pool, pool pages, flags, then each batch's ranges
    /// as memory); `CopyPageMappings` recordings lack the ranges.
    CopyPageMappingsRanges = 105,
    // Creations (CREATE events, recorded from the start).
    CreateQueue = 200,
    CreateQueueX = 201,
    CreateAllocator = 202,
    CreateList = 203,
    CreateListX = 204,
    CreateFence = 205,
    CreateQueryHeap = 206,
    CreateSignature = 207,
    CreateRoot = 208,
    CreateDescriptorHeap = 209,
    CreateHeap = 210,
    CreateCommitted = 211,
    CreateCommitted3 = 212,
    CreatePlaced = 213,
    CreateAtAddress = 214,
    RegisterPagePool = 215,
    CreatePipeline = 216,
    // Device calls inside the window (CALL events).
    CreateCbv = 300,
    CreateSrv = 301,
    CreateUav = 302,
    CreateRtv = 303,
    CreateDsv = 304,
    CreateSampler = 305,
    CreateSamplerX = 306,
    CreatePlacedSrv = 307,
    CreatePlacedUav = 308,
    CopyDescriptorsSimple = 309,
    CopyDescriptors = 310,
    FenceSignal = 311,
    UnregisterPagePool = 312,
    // The view table's changes, live only ([`view_table`]).
    /// A new or reused entry: number (u32), generation (u32), the view as memory
    /// (`descriptor::views_bytes` encoding of one view).
    ViewEntry = 313,
    /// A new shape of placed views: number (u32), the shape as memory (u8, 28 words).
    ViewShape = 314,
    /// An entry freed with its resource: number (u32), new generation (u32).
    ViewForget = 315,
    /// Live: whether a pipeline is a stage of the ray-tracing structure builder, as
    /// `pipeline::of_builder` decided at its creation, and what it does with title memory by address
    /// (`pipeline::memory_use`): pipeline (u64), flags (u32: 1 builder, 2 stores by address), root
    /// UAV slots (u64, a bit per root parameter).
    PipelineBuilder = 316,
    /// Live (`bvh_hook`): guest ray-tracing acceleration structure build/rehydrate call.
    RtasBuild = 317,
    /// Live (`bvh_hook`): guest ray-tracing acceleration structure copy call.
    RtasCopy = 318,
    /// `ID3D12Object::SetName(name)`: optional debug label for `this` as raw UTF-16LE bytes
    /// (NUL excluded; empty/null clears a previously named object).
    ///
    /// // INVARIANT (#484): Append-only non-list entry `319` (`>= 100`) under `BOXREC03`
    /// // (`O-TBD(#267)-4`). Must stay lockstep with `boxrec::event::Entry::SetName = 319`,
    /// // never enter list-recording fast paths (`liststage`/`cmdstream`), and never affect
    /// // rendering semantics.
    SetName = 319,
}

impl Entry {
    /// The entry with the number `n`, for readers of the file.
    pub fn from_u16(n: u16) -> Option<Entry> {
        use Entry::*;
        const ALL: [Entry; 97] = [
            ListClose, ListReset, Draw, DrawIndexed, Dispatch, CopyBufferRegion, CopyTextureRegion,
            CopyResource, Resolve, Topology, Viewports, Scissors, BlendFactor, StencilRef,
            SetPipeline, Barrier, Heaps, ComputeTable, GraphicsTable, ComputeConstant,
            GraphicsConstant, ComputeConstants, GraphicsConstants, ComputeView, GraphicsView,
            IndexBuffer, VertexBuffers, Targets, ClearDsv, ClearRtv, ExecuteIndirect, CopyMemory,
            DepthBounds, Write32, Write64, WaitValue, WaitValue64, CopyTextureRegionX,
            CopyResourceX, DispatchMesh, QueryMark, ResolveQueries, DispatchX, DispatchMeshX, Sync,
            ListResetX, BarrierGroups, AllocateUpload, BarrierGroupsFull, ClearUavUint, ClearUavFloat, Execute, Signal, Wait, Present,
            CopyPageMappings, CopyPageMappingsRanges, CreateQueue, CreateQueueX, CreateAllocator,
            CreateList, CreateListX,
            CreateFence, CreateQueryHeap, CreateSignature, CreateRoot, CreateDescriptorHeap,
            CreateHeap, CreateCommitted, CreateCommitted3, CreatePlaced, CreateAtAddress,
            RegisterPagePool, CreatePipeline, CreateCbv, CreateSrv, CreateUav, CreateRtv, CreateDsv,
            CreateSampler, CreateSamplerX, CreatePlacedSrv, CreatePlacedUav, CopyDescriptorsSimple,
            CopyDescriptors, FenceSignal, UnregisterPagePool, ViewEntry, ViewShape, ViewForget,
            PipelineBuilder, RtasBuild, RtasCopy, SetShadingRate, SetShadingRateImage, SetQuadSampleMask,
            SetName,
        ];
        ALL.into_iter().find(|e| *e as u16 == n)
    }
}

/// One argument as it goes into the file.
pub(crate) trait Arg {
    fn put(&self, out: &mut Vec<u8>);
}

macro_rules! plain_arg {
    ($($t:ty),*) => {$(
        impl Arg for $t {
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
plain_arg!(u8, u16, u32, i32, u64, i64, usize, f32);

impl<T> Arg for *const T {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
}

impl<T> Arg for *mut T {
    fn put(&self, out: &mut Vec<u8>) {
        (*self as u64).put(out);
    }
}

/// Memory a pointer argument names: `len` bytes at `ptr` (null: none).
pub(crate) struct Bytes(pub *const u8, pub usize);

impl Bytes {
    /// `count` elements of `T` at `ptr`.
    pub(crate) fn of<T>(ptr: *const T, count: usize) -> Bytes {
        Bytes(ptr.cast(), count * size_of::<T>())
    }
}

impl Arg for Bytes {
    fn put(&self, out: &mut Vec<u8>) {
        if self.0.is_null() {
            u32::MAX.put(out);
            return;
        }
        let len = u32::try_from(self.1).unwrap_or(u32::MAX - 1);
        len.put(out);
        // SAFETY: the title passes `len` readable bytes with the pointer
        // (the method itself reads them right after).
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.0, len as usize) });
    }
}



static SEQUENCE: AtomicU64 = AtomicU64::new(0);




/// Whether calls are taken (always: they go to vkback live).
pub(crate) fn taking() -> bool {
    true
}

const TLS_FLUSH_AT: usize = 32 * 1024;

#[derive(Default)]
struct TlsList {
    bytes: Vec<u8>,
    count: usize,
}

impl TlsList {
    #[inline]
    fn push(&mut self, kind: u8, payload: &[u8]) {
        self.bytes.push(kind);
        self.bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        self.bytes.extend_from_slice(payload);
        self.count += 1;
    }

    #[inline]
    fn flush(&mut self) {
        if self.count == 0 {
            return;
        }
        crate::vklive::write_packed(&self.bytes, self.count, &SEQUENCE);
        self.bytes.clear();
        self.count = 0;
    }
}

impl Drop for TlsList {
    fn drop(&mut self) {
        self.flush();
    }
}

#[inline]
fn flush_tls_list() {
    let _ = TLS_LIST.try_with(|t| t.borrow_mut().flush());
}

fn write(kind: u8, payload: &[u8]) {
    write_all(&[(kind, payload)]);
}

/// Events written together: no other thread's event comes between them.
fn write_all(events: &[(u8, &[u8])]) {
    flush_tls_list();
    crate::vklive::write(events, &SEQUENCE);
}

/// A queue call (not a list's) recorded; `then` gets its sequence number under the event buffer's
/// lock, before the renderer can see it (`crate::maporder`).
pub(crate) fn record_queue_call_then(entry: Entry, this: *const (), args: &[&dyn Arg], then: &mut dyn FnMut(u64)) {
    debug_assert!(entry as u16 >= Entry::Execute as u16 && entry != Entry::Execute);
    let mut payload = Vec::with_capacity(64);
    (entry as u16).put(&mut payload);
    (this as u64).put(&mut payload);
    for a in args {
        a.put(&mut payload);
    }
    flush_tls_list();
    crate::vklive::write_then(&[(CALL, &payload)], &SEQUENCE, Some(then));
}

#[derive(Default)]
struct U64Hasher(u64);

impl std::hash::Hasher for U64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<U64Hasher>>;

/// The list calls open on this thread: the slots they read go with them.
#[derive(Default)]
struct Open {
    depth: u32,
    call_bytes: Vec<u8>,
    calls: Vec<(Entry, u64, usize, usize)>,
    slots: Vec<u8>,
    /// Live: target records the calls read ([`target`]), 48-byte MEMORY payloads.
    targets: Vec<u8>,
}

thread_local! {
    static OPEN: std::cell::RefCell<Open> = std::cell::RefCell::new(Open::default());
    static TLS_LIST: std::cell::RefCell<TlsList> = std::cell::RefCell::new(TlsList::default());
    /// Live slot-read dedupe: the list this thread records and the words of the dedupable slots
    /// it has sent for it since (cleared when the thread records another list, a reset or a
    /// close). Within one list vkback replays the calls in this order, so a repeat changes
    /// nothing there.
    static SENT: std::cell::RefCell<(u64, FastMap<u64, [u32; 3]>)> = std::cell::RefCell::new((0, FastMap::default()));
}

pub(crate) fn add_deduped_reads(n: u64) {
    if n > 0 {
        DEDUPED_READS.fetch_add(n, Relaxed);
    }
}

/// Slot reads left out by the dedupe (counted, rule 5; logged with vklive's frame line).
pub(crate) static DEDUPED_READS: AtomicU64 = AtomicU64::new(0);

/// A list call running (made by [`call!`]): when the outermost on the
/// thread returns, it and the slots read meanwhile are written (or kept)
/// as one unit.
pub(crate) struct Unit(());

impl Drop for Unit {
    fn drop(&mut self) {
        OPEN.with(|o| {
            let mut o = o.borrow_mut();
            o.depth -= 1;
            if o.depth != 0 {
                return;
            }
            if o.slots.len() > 20 {
                coalesce_slot_bytes(&mut o.slots);
            }
            TLS_LIST.with(|t| {
                let mut tls = t.borrow_mut();
                if !o.slots.is_empty() {
                    tls.push(SLOTS, &o.slots);
                }
                for chunk in o.targets.as_chunks::<48>().0 {
                    tls.push(MEMORY, chunk);
                }
                let mut is_close = false;
                for &(entry, _, start, end) in &o.calls {
                    if entry == Entry::ListClose {
                        is_close = true;
                    }
                    tls.push(CALL, &o.call_bytes[start..end]);
                }
                if is_close || tls.bytes.len() >= TLS_FLUSH_AT {
                    tls.flush();
                }
            });
            o.call_bytes.clear();
            o.calls.clear();
            o.slots.clear();
            o.targets.clear();
        });
    }
}

/// Records a call of `entry` on `this` with `args` (built by [`call!`]).
/// A list call opens a [`Unit`], written when it drops; queue and device
/// calls are written at once.
pub(crate) fn record_call(entry: Entry, this: *const (), args: &[&dyn Arg]) -> Option<Unit> {
    if matches!(
        entry,
        Entry::CreateCbv
            | Entry::CreatePlacedSrv
            | Entry::CreatePlacedUav
            | Entry::CreateSampler
            | Entry::CreateSamplerX
            | Entry::CopyDescriptorsSimple
            | Entry::CopyDescriptors
    ) {
        return None;
    }
    let list = (entry as u16) < Entry::Execute as u16;
    if !list {
        if matches!(entry, Entry::CreateSrv | Entry::CreateUav | Entry::CreateRtv | Entry::CreateDsv) {
            TLS_LIST.with(|t| {
                let mut tls = t.borrow_mut();
                let hdr = tls.bytes.len();
                tls.bytes.push(CALL);
                tls.bytes.extend_from_slice(&0u32.to_le_bytes());
                let pstart = tls.bytes.len();
                (entry as u16).put(&mut tls.bytes);
                (this as u64).put(&mut tls.bytes);
                for a in args {
                    a.put(&mut tls.bytes);
                }
                let plen = (tls.bytes.len() - pstart) as u32;
                tls.bytes[hdr + 1..hdr + 5].copy_from_slice(&plen.to_le_bytes());
                tls.count += 1;
                if tls.bytes.len() >= TLS_FLUSH_AT {
                    tls.flush();
                }
            });
            return None;
        }
        let mut payload = Vec::with_capacity(64);
        (entry as u16).put(&mut payload);
        (this as u64).put(&mut payload);
        for a in args {
            a.put(&mut payload);
        }
        if entry == Entry::Execute {
            // The slots made by index since the last submission, right before it (one SLOTS event).
            let loose = take_loose();
            if loose.is_empty() {
                write_all(&[(CALL, &payload)]);
            } else {
                write_all(&[(SLOTS, &loose), (CALL, &payload)]);
            }
            return None;
        }
        write(CALL, &payload);
        return None;
    }
    if matches!(entry, Entry::ListReset | Entry::ListClose) {
        SENT.with(|m| {
            let mut m = m.borrow_mut();
            if m.0 == this as u64 {
                m.0 = 0;
                m.1.clear();
            }
        });
    }
    OPEN.with(|o| {
        let mut o = o.borrow_mut();
        o.depth += 1;
        let start = o.call_bytes.len();
        (entry as u16).put(&mut o.call_bytes);
        (this as u64).put(&mut o.call_bytes);
        for a in args {
            a.put(&mut o.call_bytes);
        }
        let end = o.call_bytes.len();
        o.calls.push((entry, this as u64, start, end));
    });
    Some(Unit(()))
}

/// Live (`BOXON_VKBACK`): a change of boxon-gpu-vk's view table, sent while the caller holds
/// the table's lock, so the event stream's order is the table's: the renderer applies them in
/// order and resolves a slot's words as `descriptor::view_at` does at that point.
pub(crate) fn view_table(entry: Entry, args: &[&dyn Arg]) {
    let _ = record_call(entry, std::ptr::null(), args);
}

/// Records a call when recording (or keeps it for the window's start, the
/// frame before): `record::call!(Entry::Draw, this, a, b)`.
/// The unit lives to the end of the calling function, so the slots the
/// call reads go with it.
macro_rules! call {
    ($entry:expr, $this:expr $(, $arg:expr)* $(,)?) => {
        let _record_unit = if $crate::record::taking() {
            $crate::record::record_call($entry, $this as *const (), &[$(&$arg as &dyn $crate::record::Arg),*])
        } else {
            None
        };
    };
}
pub(crate) use call;

/// At each present, after the frame count went up: marks the frame's end and hands the
/// buffered events to vkback.
pub(crate) fn at_present(frame: u64) {
    write(FRAME, &frame.to_le_bytes());
    crate::vklive::flush();
}



/// Recording a creation: made at the start of a creation method, written
/// when it returns (dropped), with the object it handed out through `out`.
/// Only the outermost creation on a thread is recorded: methods that forward
/// to another creation method (`create_committed3` to `create_committed`,
/// queue `create_x` to `create`) would otherwise write the inner record with
/// the noted addresses and then the outer one, for the same object, with
/// none; readers keep the last record, so the object lost its address
/// (textures-5: the hair's width table, a 64x320 R32_FLOAT texture
/// uploaded from a `CreateCommittedResource3` buffer every frame, stayed
/// zero in vkback).
pub(crate) struct Creation {
    payload: Vec<u8>,
    out: *const *const (),
}

thread_local! {
    /// Whether a recorded creation is open on this thread ([`Creation`]).
    static CREATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Creation {
    pub(crate) fn new(entry: Entry, this: *const (), args: &[&dyn Arg], out: *const *const ()) -> Option<Creation> {
        if CREATING.with(|c| c.replace(true)) {
            return None;
        }
        // Addresses left from a creation that recorded nothing.
        let _ = take_noted();
        let mut payload = Vec::with_capacity(96);
        (entry as u16).put(&mut payload);
        (this as u64).put(&mut payload);
        for a in args {
            a.put(&mut payload);
        }
        Some(Creation { payload, out })
    }
}

impl Drop for Creation {
    fn drop(&mut self) {
        CREATING.with(|c| c.set(false));
        // SAFETY: the method's own out pointer, written before it returned.
        let made = if self.out.is_null() { 0 } else { (unsafe { self.out.read() }) as u64 };
        let addresses = take_noted();
        let mut full = Vec::with_capacity(self.payload.len() + 16 + 8 * addresses.len());
        full.extend_from_slice(&self.payload[..10]);
        made.put(&mut full);
        (addresses.len() as u32).put(&mut full);
        for a in &addresses {
            a.put(&mut full);
        }
        full.extend_from_slice(&self.payload[10..]);
        write(CREATE, &full);
    }
}

/// Records a creation: `let _c = record::creation!(Entry::X, this, out, args...)`.
macro_rules! creation {
    ($entry:expr, $this:expr, $out:expr $(, $arg:expr)* $(,)?) => {
        $crate::record::Creation::new($entry, $this as *const (), &[$(&$arg as &dyn $crate::record::Arg),*], $out as *const *const ())
    };
}
pub(crate) use creation;

/// An object's last reference went.
pub(crate) fn gone(object: *const ()) {
    crate::object::forget_name(object);
    write(GONE, &(object as u64).to_le_bytes());
}

/// Bytes of a D3D12 barrier by its group's type (global, texture, buffer);
/// the console's layouts are taken to be the PC's. A group is its type
/// (u32), its barrier count (u32) and a pointer to its barriers. Texture
/// barriers name their resource at byte 24, buffer barriers at byte 16.
pub(crate) const BARRIER_SIZES: [usize; 3] = [16, 64, 40];

/// Records `BarrierGroups(count, groups)` with the groups and each group's
/// barriers (`Entry::BarrierGroupsFull`; a group of an unknown type is
/// recorded without its barriers).
pub(crate) fn barrier_groups(list: *const (), count: u32, groups: *const u8) {
    const GROUP: usize = 16;
    let n = if groups.is_null() { 0 } else { count as usize };
    let groups_bytes = Bytes(groups, n * GROUP);
    let inner: Vec<Bytes> = (0..n)
        .map(|i| {
            // SAFETY: the title passes `count` groups.
            let (kind, barriers, at) = unsafe {
                let g = groups.add(i * GROUP);
                (g.cast::<u32>().read_unaligned(), g.add(4).cast::<u32>().read_unaligned(), g.add(8).cast::<*const u8>().read_unaligned())
            };
            match BARRIER_SIZES.get(kind as usize) {
                Some(&size) if barriers < 1 << 16 && !at.is_null() => Bytes(at, size * barriers as usize),
                _ => Bytes(std::ptr::null(), 0),
            }
        })
        .collect();
    let mut args: Vec<&dyn Arg> = vec![&count, &groups_bytes];
    args.extend(inner.iter().map(|b| b as &dyn Arg));
    record_call(Entry::BarrierGroupsFull, list, &args);
}

/// An upload block handed to a list while recording: the call, with the
/// address it returned.
pub(crate) fn upload_given(list: *const (), size: u64, alignment: u64, at: u64) {
    call!(Entry::AllocateUpload, list, size, alignment, at);
}



// Memory the title sees addresses of, at the same addresses in record and
// replay: an arena at a fixed base (below 1 TiB, which views of placed
// memory need, and far above where the title's reservations start), used
// only when recording or replaying. Recording notes each address handed
// out (`noted`); a replay hands out exactly those (`placing`).











thread_local! {
    /// Recording: addresses handed out during the creation call being made
    /// on this thread. Replaying: the addresses to hand out.
    static ADDRESSES: std::cell::RefCell<std::collections::VecDeque<u64>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Recording: notes an address handed out for the current creation.
pub(crate) fn noted(at: u64) {
    ADDRESSES.with(|a| a.borrow_mut().push_back(at));
}

/// Recording: the addresses noted since the last call (taken).
pub(crate) fn take_noted() -> Vec<u64> {
    ADDRESSES.with(|a| a.borrow_mut().drain(..).collect())
}





#[inline(always)]
fn push_open_slot(
    o: &mut Open,
    sent: &mut (u64, FastMap<u64, [u32; 3]>),
    deduped: &mut u64,
    handle: u64,
    words: [u32; 3],
    was_sent: bool,
) {
    let list = o.calls.first().map_or(0, |c| c.1);
    const NON_VIEW_SENT: [u32; 3] = [1, 0, 0];
    // Sentinel for non-dedupable views so subsequent `!is_view` writes in the same list know
    // this slot previously emitted a view while never suppressing repeated live-view reads.
    const NON_DEDUP_VIEW_SENT: [u32; 3] = [0, 0, 0];
    if sent.0 != list {
        sent.0 = list;
        sent.1.clear();
    }
    let is_view = crate::descriptor::plausible_view_words(words);
    if !is_view {
        let prev = sent.1.get(&handle);
        // INVARIANT (#197): Elide non-view scratch slots only when neither the open command list
        // nor `SentSlots` ever emitted a live view for `handle`, preserving view -> non-view clears.
        if prev == Some(&NON_VIEW_SENT) || (prev.is_none() && !was_sent) {
            if prev.is_none() {
                sent.1.insert(handle, NON_VIEW_SENT);
            }
            *deduped += 1;
            return;
        }
    } else if sent.1.get(&handle) == Some(&words) {
        *deduped += 1;
        return;
    }
    let key = if !is_view {
        NON_VIEW_SENT
    } else if crate::descriptor::slot_dedupable(words) {
        words
    } else {
        NON_DEDUP_VIEW_SENT
    };
    sent.1.insert(handle, key);
    let mut payload = [0u8; 20];
    payload[..8].copy_from_slice(&handle.to_le_bytes());
    for (k, w) in words.iter().enumerate() {
        payload[8 + 4 * k..12 + 4 * k].copy_from_slice(&w.to_le_bytes());
    }
    if o.slots.len() >= 20
        && o.slots[o.slots.len() - 20..o.slots.len() - 12] == payload[..8]
    {
        let start = o.slots.len() - 12;
        o.slots[start..].copy_from_slice(&payload[8..]);
    } else {
        o.slots.extend_from_slice(&payload);
    }
}

/// Records the words of a batch of descriptor slot handles while a command is open, skipping
/// never-sent non-view slots via `was_sent` while always emitting view-to-non-view clears.
///
/// # Safety
/// Every handle in `handles` must point to at least 12 readable bytes of a title descriptor slot.
pub(crate) unsafe fn slot_handles_batch_filtered(
    handles: &[u64],
    was_sent: impl Fn(u64) -> bool,
) {
    if handles.is_empty() {
        return;
    }
    let mut deduped = 0u64;
    let held = OPEN.with(|o| {
        let mut o = o.borrow_mut();
        if o.depth == 0 {
            return false;
        }
        o.slots.reserve(handles.len() * 20);
        SENT.with(|m| {
            let mut m = m.borrow_mut();
            for &handle in handles {
                // SAFETY: caller guarantees `handle` is a readable descriptor slot.
                let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                let sent_before = crate::descriptor::plausible_view_words(words) || was_sent(handle);
                push_open_slot(&mut o, &mut m, &mut deduped, handle, words, sent_before);
            }
        });
        true
    });
    if deduped > 0 {
        DEDUPED_READS.fetch_add(deduped, Relaxed);
    }
    if !held {
        for &handle in handles {
            // SAFETY: caller guarantees `handle` is a readable descriptor slot.
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            slot(handle, words);
        }
    }
}

/// Records the words of a batch of descriptor slot handles while a command is open, entering
/// thread-local state (`OPEN`, `SENT`) and updating [`DEDUPED_READS`] once per batch.
///
/// # Safety
/// Every handle in `handles` must point to at least 12 readable bytes of a title descriptor slot.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn slot_handles_batch(handles: &[u64]) {
    // SAFETY: caller guarantees every handle is a readable descriptor slot.
    unsafe { slot_handles_batch_filtered(handles, |_| true) };
}

/// Records the words of a descriptor slot read while a command is being
/// recorded (`draw::State::bind`, `descriptor` mirrors): with the list call open on this
/// thread (before the window too), else at once inside the window.
pub(crate) fn slot(handle: u64, words: [u32; 3]) {
    let mut deduped = 0u64;
    let held = OPEN.with(|o| {
        let mut o = o.borrow_mut();
        if o.depth == 0 {
            return false;
        }
        SENT.with(|m| {
            let mut m = m.borrow_mut();
            push_open_slot(&mut o, &mut m, &mut deduped, handle, words, true);
        });
        true
    });
    if deduped > 0 {
        DEDUPED_READS.fetch_add(deduped, Relaxed);
    }
    if held {
        return;
    }
    // Slots read outside a list call (made by index: creations, the heaps' resync before a
    // submission) go with the next Execute, the latest words of each.
    // (Numbered here, so "the latest" is the last read whichever way it got into the list.)
    let entry = (handle, LOOSE_READS.fetch_add(1, std::sync::atomic::Ordering::AcqRel), words);
    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).push(entry);
}

/// Live: the render target or depth record at `handle` (40 bytes, `descriptor::RtvRecord`) as
/// the list call open on this thread reads it, sent with the call: the D3D12 path reads it at
/// the call, and the title writes other records into the slot by the time vkback runs the list.
pub(crate) fn target(handle: u64) {
    if handle == 0 {
        return;
    }
    let mut payload = [0u8; 48];
    payload[..8].copy_from_slice(&handle.to_le_bytes());
    // SAFETY: the handle is a render target or depth slot the title passes (128 bytes).
    let record = unsafe { (handle as *const [u8; 40]).read_unaligned() };
    payload[8..].copy_from_slice(&record);
    OPEN.with(|o| {
        let mut o = o.borrow_mut();
        if o.depth > 0 {
            o.targets.extend_from_slice(&payload);
        }
    });
}

/// Live: slots read outside a list call since the last Execute ([`slot`]): (handle, the read's
/// number, words). [`take_loose`] sorts them by handle and keeps the latest words of each.
///
/// A list, not a map by handle as it was: the heap sync's jobs (`descriptor::sync_heaps`, on the
/// submitting thread and the `boxon-records` threads) put ~96,000 slots a frame in here, one
/// lock and one tree insert each from four threads at once. That was the "making" of the sync
/// line, 27.6 ms a frame of the title's submitting thread before its Executes went out
/// (cpu-perf-1, 2026-11-28; heapsync-loose.patch, 2026-11-29). Appending is a
/// copy; the order and the latest-wins rule are made once, where the slots are taken.
static LOOSE: Mutex<Vec<Loose>> = Mutex::new(Vec::new());
type Loose = (u64, u64, [u32; 3]);
/// Loose slot reads so far: each one's number says which of two reads of a slot came last.
static LOOSE_READS: AtomicU64 = AtomicU64::new(0);

/// Reserves `n` contiguous sequence numbers for loose slot reads (`SentSlots::send_batch`)
/// or a pass sequence number (`sync_heaps`) with acquire-release ordering so earlier `mirror`
/// writes happen-before the pass's reads.
pub(crate) fn reserve_loose_seqs(n: u64) -> u64 {
    LOOSE_READS.fetch_add(n, std::sync::atomic::Ordering::AcqRel)
}

/// Appends pre-numbered loose-slot chunks in a single `LOOSE` lock acquisition.
pub(crate) fn extend_loose(chunks: &[Vec<Loose>]) {
    let total: usize = chunks.iter().map(Vec::len).sum();
    if total == 0 {
        return;
    }
    let mut g = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    g.reserve(total);
    for chunk in chunks {
        if !chunk.is_empty() {
            g.extend_from_slice(chunk);
        }
    }
}

/// The loose slots in the order they are sent: by handle, the latest words of each.
#[cfg(test)]
fn latest_by_handle(mut slots: Vec<Loose>) -> Vec<(u64, [u32; 3])> {
    slots.sort_unstable_by_key(|s| (s.0, s.1));
    let mut kept: Vec<(u64, [u32; 3])> = Vec::with_capacity(slots.len());
    for (handle, _, words) in slots {
        match kept.last_mut() {
            Some(last) if last.0 == handle => last.1 = words,
            _ => kept.push((handle, words)),
        }
    }
    kept
}

/// Coalesces duplicate handles in a packed 20-byte `SLOTS` buffer, keeping only the final
/// `(handle, words)` for each handle in order.
fn coalesce_slot_bytes(slots: &mut Vec<u8>) {
    let count = slots.len() / 20;
    if count <= 1 {
        return;
    }
    if count <= 16 {
        let mut write = count;
        for i in (0..count).rev() {
            let h = &slots[i * 20..i * 20 + 8];
            let seen = (write..count).any(|k| &slots[k * 20..k * 20 + 8] == h);
            if !seen {
                write -= 1;
                if write != i {
                    slots.copy_within(i * 20..i * 20 + 20, write * 20);
                }
            }
        }
        if write > 0 {
            let kept = count - write;
            slots.copy_within(write * 20..count * 20, 0);
            slots.truncate(kept * 20);
        }
        return;
    }
    let mut seen: std::collections::HashSet<u64, std::hash::BuildHasherDefault<U64Hasher>> =
        std::collections::HashSet::with_capacity_and_hasher(count, Default::default());
    let mut write = count;
    for i in (0..count).rev() {
        let h = u64::from_le_bytes(slots[i * 20..i * 20 + 8].try_into().unwrap());
        if seen.insert(h) {
            write -= 1;
            if write != i {
                slots.copy_within(i * 20..i * 20 + 20, write * 20);
            }
        }
    }
    if write > 0 {
        let kept = count - write;
        slots.copy_within(write * 20..count * 20, 0);
        slots.truncate(kept * 20);
    }
}

fn pack_loose(mut taken: Vec<Loose>) -> Vec<u8> {
    if taken.is_empty() {
        return Vec::new();
    }
    if !taken.windows(2).all(|w| w[0].0 < w[1].0) {
        taken.sort_unstable_by_key(|s| (s.0, s.1));
    }
    let mut out = Vec::with_capacity(taken.len() * 20);
    for i in 0..taken.len() {
        if i + 1 < taken.len() && taken[i + 1].0 == taken[i].0 {
            continue;
        }
        let (handle, _, words) = taken[i];
        out.extend_from_slice(&handle.to_le_bytes());
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// Live: the slots of [`LOOSE`] packed into one `SLOTS` payload (20 bytes per slot, taken).
fn take_loose() -> Vec<u8> {
    let taken = std::mem::take(&mut *LOOSE.lock().unwrap_or_else(|e| e.into_inner()));
    pack_loose(taken)
}








#[cfg(test)]
mod loose_tests {
    use super::{coalesce_slot_bytes, latest_by_handle, pack_loose};

    /// The loose slots go out by handle, each with the words of its last read, whatever order the
    /// jobs' buffers landed in.
    #[test]
    fn the_latest_read_of_a_slot_wins_whatever_the_landing_order() {
        let a = [1, 0, 0];
        let b = [2, 0, 0];
        let c = [3, 0, 0];
        // Read 7 of slot 0x20 came after read 3, but its buffer landed first.
        let landed = vec![(0x20, 7, b), (0x40, 5, c), (0x20, 3, a), (0x10, 9, a)];
        assert_eq!(latest_by_handle(landed), vec![(0x10, a), (0x20, b), (0x40, c)]);
        assert_eq!(latest_by_handle(vec![]), vec![]);
    }

    #[test]
    fn coalesce_slot_bytes_and_pack_loose_keep_final_writes() {
        let mut raw = Vec::new();
        for (h, w) in [(0x10u64, [1u32, 0, 0]), (0x20, [2, 0, 0]), (0x10, [3, 0, 0]), (0x30, [4, 0, 0]), (0x20, [5, 0, 0])] {
            raw.extend_from_slice(&h.to_le_bytes());
            for x in w {
                raw.extend_from_slice(&x.to_le_bytes());
            }
        }
        coalesce_slot_bytes(&mut raw);
        let decoded: Vec<(u64, [u32; 3])> = raw
            .as_chunks::<20>()
            .0
            .iter()
            .map(|c| (
                u64::from_le_bytes(c[..8].try_into().unwrap()),
                [
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    u32::from_le_bytes(c[12..16].try_into().unwrap()),
                    u32::from_le_bytes(c[16..20].try_into().unwrap()),
                ],
            ))
            .collect();
        assert_eq!(decoded, vec![(0x10, [3, 0, 0]), (0x30, [4, 0, 0]), (0x20, [5, 0, 0])]);

        let packed = pack_loose(vec![(0x10, 1, [1, 0, 0]), (0x10, 2, [9, 0, 0]), (0x20, 3, [8, 0, 0])]);
        assert_eq!(packed.len(), 40);
        assert_eq!(u32::from_le_bytes(packed[8..12].try_into().unwrap()), 9);
    }

    #[test]
    fn slot_handles_batch_matches_scalar_slot_bytes_and_dedupe_count() {
        let backing: [[u32; 3]; 4] = [
            [10, 0, 0],                                // non-view
            [crate::descriptor::VIEW_TAG, 1, 2],       // view (unpacked twin check won't dedupe if non-dedupable or will dedupe)
            [20, 0, 0],                                // non-view repeat (different words)
            [crate::descriptor::VIEW_TAG, 3, 4],
        ];
        let handles: [u64; 5] = [
            backing.as_ptr() as u64,
            // SAFETY: an in-bounds element of `backing`.
            unsafe { backing.as_ptr().add(1) as u64 },
            backing.as_ptr() as u64, // repeat non-view same handle
            // SAFETY: an in-bounds element of `backing`.
            unsafe { backing.as_ptr().add(2) as u64 },
            // SAFETY: an in-bounds element of `backing`.
            unsafe { backing.as_ptr().add(3) as u64 },
        ];
        let run_scalar = || {
            let mut open = super::Open::default();
            open.calls.push((super::Entry::Draw, 777, 0, 0));
            let mut sent = (0u64, super::FastMap::default());
            let mut deduped = 0u64;
            for &h in &handles {
                // SAFETY: `h` points at one `[u32; 3]` element of `backing`.
                let w = unsafe { (h as *const [u32; 3]).read_unaligned() };
                super::push_open_slot(&mut open, &mut sent, &mut deduped, h, w, true);
            }
            (open.slots, deduped)
        };
        let (scalar_bytes, scalar_deduped) = run_scalar();

        super::OPEN.with(|o| {
            let mut o = o.borrow_mut();
            *o = super::Open::default();
            o.depth = 1;
            o.calls.push((super::Entry::Draw, 777, 0, 0));
        });
        let before = super::DEDUPED_READS.load(super::Relaxed);
        // SAFETY: every handle points at three readable `u32` words of `backing`.
        unsafe { super::slot_handles_batch(&handles) };
        let batch_deduped = super::DEDUPED_READS.load(super::Relaxed) - before;
        let batch_bytes = super::OPEN.with(|o| {
            let mut o = o.borrow_mut();
            let bytes = std::mem::take(&mut o.slots);
            *o = super::Open::default();
            bytes
        });
        assert_eq!(batch_bytes, scalar_bytes);
        assert_eq!(batch_deduped, scalar_deduped);
        assert!(batch_deduped >= 1);
    }

    #[test]
    fn filtered_batch_elides_never_sent_non_views_while_preserving_clears() {
        let mut backing = Box::new([
            [0x3f80_0000, 0, 0], // slot 0: non-view never sent
            [0x4040_0000, 1, 2], // slot 1: non-view previously sent in SentSlots
            [crate::descriptor::VIEW_TAG, 0x1000, 1 << 30], // slot 2: constant view -> cleared to non-view
        ]);
        let ptr = backing.as_mut_ptr();
        let handles: [u64; 3] = [
            ptr as u64,
            // SAFETY: an in-bounds element of `backing`.
            unsafe { ptr.add(1) as u64 },
            // SAFETY: an in-bounds element of `backing`.
            unsafe { ptr.add(2) as u64 },
        ];
        super::OPEN.with(|o| {
            let mut o = o.borrow_mut();
            *o = super::Open::default();
            o.depth = 1;
            o.calls.push((super::Entry::Draw, 888, 0, 0));
        });
        let before = super::DEDUPED_READS.load(super::Relaxed);
        // SAFETY: every handle points into `backing`, which outlives the call.
        unsafe {
            super::slot_handles_batch_filtered(&handles, |h| h == handles[1]);
        }
        // Slot 2 now transitions from view -> non-view within the same open list.
        // SAFETY: `ptr.add(2)` is the third element of `backing`.
        unsafe { ptr.add(2).write([0x1111_2222, 0, 0]) };
        // SAFETY: every handle points into `backing`, which outlives the call.
        unsafe {
            super::slot_handles_batch_filtered(&[handles[2]], |_| false);
        }
        let deduped = super::DEDUPED_READS.load(super::Relaxed) - before;
        let bytes = super::OPEN.with(|o| {
            let mut o = o.borrow_mut();
            let bytes = std::mem::take(&mut o.slots);
            *o = super::Open::default();
            bytes
        });
        let emitted_handles: Vec<u64> = bytes
            .as_chunks::<20>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(c[..8].try_into().unwrap()))
            .collect();
        // Slot 0 was elided; slot 1 (was_sent), slot 2 (view), and slot 2 (non-view clear) were emitted.
        assert_eq!(deduped, 1);
        assert_eq!(emitted_handles, vec![handles[1], handles[2], handles[2]]);
    }
}

#[cfg(test)]
mod entry_table_tests {
    use super::Entry;

    /// `from_u16` is how file readers (`vk-replay`, `frame::decode`) name an entry: one missing
    /// from its table is silently dropped on replay (#214, #215).
    #[test]
    fn list_state_entries_round_trip_through_from_u16() {
        for e in [Entry::SetShadingRate, Entry::SetShadingRateImage, Entry::SetQuadSampleMask, Entry::RtasCopy, Entry::SetName] {
            assert_eq!(Entry::from_u16(e as u16), Some(e), "{e:?}");
        }
    }
}
